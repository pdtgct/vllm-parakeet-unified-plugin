# SPDX-License-Identifier: Apache-2.0
"""The compiled arm's encoder frames on the CPU: one single-row frame and one
row-dynamic frame per captured geometry, no compilation after the seal, and
outputs equal to the eager arm's. Dynamo compiles with its ``eager`` backend
here (the frames, no Inductor), except in the test of Inductor's cache on
disk, which compiles for the CPU."""

from __future__ import annotations

import os
import shutil

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from parakeet_unified.test_buffered_units import _model  # noqa: E402
from support import parakeet_graph_rig as R  # noqa: E402
from vllm_nemotron_asr_streaming import capture_sizes  # noqa: E402

from vllm_parakeet_unified import buffered as B  # noqa: E402
from vllm_parakeet_unified import (  # noqa: E402
    compiled_encoder as C,
)
from vllm_parakeet_unified import graphs  # noqa: E402
from vllm_parakeet_unified.serving_config import (  # noqa: E402
    GEOMETRY_TABLE,
)

pytestmark = pytest.mark.engine

NARROW = GEOMETRY_TABLE.index((70, 1, 1))
WIDE = GEOMETRY_TABLE.index((70, 2, 2))
G = {i: B.Geometry(*GEOMETRY_TABLE[i]) for i in (NARROW, WIDE)}


@pytest.fixture(autouse=True)
def fresh_dynamo():
    """Dynamo caps the compilations of one code object per process; every
    test starts from an empty cache."""
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.fixture
def no_nnpack():
    """NNPACK, a convolution library for CPUs, takes batches of 16 rows or
    more. The two-row example would bind a frame to fewer than 16 rows."""
    was = torch.backends.nnpack.set_flags(False)
    yield
    torch.backends.nnpack.set_flags(*was)


@pytest.fixture(scope="module")
def model():
    return _model()


def _rows(geometry: int, n: int, *, first: bool, seed: int) -> list[R.Row]:
    count = G[geometry].first_call_samples if first else G[geometry].chunk_samples
    gen = torch.Generator().manual_seed(seed)
    return [
        R.Row(f"r{i}", i + 1, geometry, torch.randn(count, generator=gen) * 0.1)
        for i in range(n)
    ]


def test_each_geometry_compiles_a_singleton_and_a_dynamic_frame(model):
    rig = R.Rig(
        model,
        captured=(NARROW, WIDE),
        arm=graphs.ARM_COMPILED,
        backend="eager",
    )
    assert set(rig.graphs._encoders) == {NARROW, WIDE}
    for encoder in rig.graphs._encoders.values():
        assert sorted(encoder.frames) == ["dynamic", "singleton"]
        encoder.verify()


def test_one_row_serving_needs_only_the_singleton_frame(model):
    rig = R.Rig(
        model,
        rows=1,
        sizes=(1,),
        captured=(NARROW,),
        arm=graphs.ARM_COMPILED,
        backend="eager",
    )
    (encoder,) = rig.graphs._encoders.values()
    assert encoder.frames == ["singleton"]
    encoder.verify()


def test_a_compilation_after_the_seal_raises(model):
    rig = R.Rig(
        model,
        captured=(NARROW,),
        arm=graphs.ARM_COMPILED,
        backend="eager",
    )
    (encoder,) = rig.graphs._encoders.values()
    encoder.seal()
    window = G[NARROW].window_samples
    wave = torch.zeros(2, window)
    feats, lengths = model.featurizer(wave, torch.full((2,), window))
    # Dynamo wraps the backend's refusal; the refusal's text is kept
    with pytest.raises(Exception, match="after the frames were sealed") as error:
        # two rows were never warmed: a recompilation of the dynamic frame
        encoder._dynamic(feats[:, :, :-1].contiguous(), lengths)
    assert "RecompilationError" in str(error.value)


def test_verify_names_a_missing_frame():
    encoder = object.__new__(C.CompiledEncoder)
    encoder._context = (70, 1, 1)
    encoder._max_rows = 4
    encoder.frames = ["singleton"]
    with pytest.raises(ValueError, match="expected .*dynamic.*TORCHDYNAMO_DISABLE"):
        encoder.verify()


def test_the_compiled_arm_equals_the_eager_arm(model):
    rig = R.Rig(
        model,
        captured=(NARROW, WIDE),
        arm=graphs.ARM_COMPILED,
        backend="eager",
    )
    rig.install_cells()
    for n in (1, 3):
        for geometry in (NARROW, WIDE):
            out = rig.step(_rows(geometry, n, first=True, seed=n))
            R.assert_outputs_equal(out)
    out = rig.step(_rows(NARROW, 2, first=False, seed=9))
    R.assert_outputs_equal(out)
    rig.assert_pages_equal()


@pytest.mark.parametrize("rows", [8, 64, 128, 256])
def test_a_server_of_many_rows_compiles_and_serves(model, no_nnpack, rows):
    """The default capture sizes at row limits up to 256, vLLM's default on
    most GPUs: every cell runs a compiled frame, a full step included."""
    rig = R.Rig(
        model,
        rows=rows,
        sizes=capture_sizes.encoder_capture_sizes(rows, "vllm"),
        captured=(NARROW,),
        arm=graphs.ARM_COMPILED,
        backend="eager",
    )
    (encoder,) = rig.graphs._encoders.values()
    encoder.verify()
    rig.install_cells()
    for step, n in enumerate((rows, 5)):
        out = rig.step(_rows(NARROW, n, first=step == 0, seed=n))
        R.assert_outputs_equal(out, atol=1e-5)
    rig.assert_pages_equal(atol=1e-5)


@pytest.mark.skipif(
    shutil.which(os.environ.get("CXX", "g++")) is None, reason="needs a C++ compiler"
)
def test_a_server_starts_beside_the_cache_of_one_with_fewer_rows(
    model, no_nnpack, tmp_path, monkeypatch
):
    """Inductor's cache on disk outlives a server. An entry of a lower row
    limit must not narrow the frame of a higher one, and the frame then
    equals the uncompiled encoder on both sides of the lower limit."""
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    window, context = G[NARROW].window_samples, G[NARROW].as_context()

    def features(rows: int):
        gen = torch.Generator().manual_seed(rows)
        wave = torch.randn(rows, window, generator=gen) * 0.1
        return model.featurizer(wave, torch.full((rows,), window))

    for limit in (4, 128):
        torch._dynamo.reset()
        encoder = C.CompiledEncoder(model.encoder, context, limit)
        encoder.warm(features)
        encoder.verify()
        encoder.seal()
        for rows in (2, 4, 5, 128)[: 2 if limit == 4 else 4]:
            inputs = features(rows)
            with torch.no_grad():
                got, lengths = encoder(*inputs)
                want, want_lengths = model.encoder(*inputs, context)
            torch.testing.assert_close(got, want, rtol=0, atol=1e-4)
            assert torch.equal(lengths, want_lengths)


def test_many_geometries_keep_the_seal_and_the_raised_limit(model):
    """More frames than Dynamo's default cap: the cap stays raised after the
    compile, so a later recompilation reaches the sealed backend and is
    refused by name, not by the cap."""
    import torch._dynamo.config as dynamo_config

    saved = (dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit)
    try:
        captured = tuple(range(6))
        rig = R.Rig(model, captured=captured, arm=graphs.ARM_COMPILED, backend="eager")
        frames = 2 * len(captured)
        assert frames > saved[0]
        assert dynamo_config.recompile_limit >= frames
        assert set(rig.graphs._encoders) == set(captured)
        for encoder in rig.graphs._encoders.values():
            assert sorted(encoder.frames) == ["dynamic", "singleton"]
        encoder = rig.graphs._encoders[0]
        encoder.seal()
        window = rig.graphs.geometries[0].window_samples
        feats, lengths = model.featurizer(
            torch.zeros(2, window), torch.full((2,), window)
        )
        with pytest.raises(Exception, match="after the frames were sealed") as error:
            encoder._dynamic(feats[:, :, :-1].contiguous(), lengths)
        assert "recompile_limit" not in str(error.value)
    finally:
        dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit = saved
