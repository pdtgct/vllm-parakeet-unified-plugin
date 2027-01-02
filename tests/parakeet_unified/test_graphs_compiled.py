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
def no_cpu_libraries():
    """To choose a library for a CPU convolution, PyTorch compares the rows with
    16. That would bind the frame of the two-row example to fewer than 16 rows.
    Without NNPACK and oneDNN there is no comparison. A GPU uses neither."""
    nnpack = torch.backends.nnpack.set_flags(False)
    onednn = torch.backends.mkldnn.set_flags(False)
    yield
    torch.backends.mkldnn.set_flags(*onednn)
    torch.backends.nnpack.set_flags(*nnpack)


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
def test_a_server_of_many_rows_compiles_and_serves(model, no_cpu_libraries, rows):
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


needs_compiler = pytest.mark.skipif(
    shutil.which(os.environ.get("CXX", "g++")) is None, reason="needs a C++ compiler"
)


@pytest.fixture
def disk_cache(no_cpu_libraries, tmp_path, monkeypatch):
    """Inductor's and AOTAutograd's caches on, in an empty directory."""
    import torch._functorch.config
    import torch._inductor.config

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    with (
        torch.compiler.config.patch(force_disable_caches=False),
        torch._inductor.config.patch(fx_graph_cache=True),
        torch._functorch.config.patch(enable_autograd_cache=True),
    ):
        yield


def _features(model, rows: int):
    window = G[NARROW].window_samples
    gen = torch.Generator().manual_seed(rows)
    wave = torch.randn(rows, window, generator=gen) * 0.1
    return model.featurizer(wave, torch.full((rows,), window))


def _start(model, limit: int) -> tuple[C.CompiledEncoder, int]:
    """Compile with Inductor as a new process does, with the disk caches the
    only memory of earlier starts. Returns the encoder and the cache hits."""
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    encoder = C.CompiledEncoder(model.encoder, G[NARROW].as_context(), limit)
    encoder.warm(lambda rows: _features(model, rows))
    encoder.verify()
    encoder.seal()
    return encoder, (
        counters["aot_autograd"]["autograd_cache_hit"]
        + counters["inductor"]["fxgraph_cache_hit"]
    )


@needs_compiler
def test_a_server_starts_beside_the_cache_of_one_with_fewer_rows(model, disk_cache):
    """An entry of a lower row limit must not narrow the frame of a higher
    one, and the frame then equals the uncompiled encoder on both sides of the
    lower limit."""
    assert _start(model, 4)[1] == 0
    assert _start(model, 4)[1] > 0  # its entries are there to hit
    encoder, hits = _start(model, 128)
    assert hits == 0
    for rows in (2, 4, 5, 128):
        inputs = _features(model, rows)
        with torch.no_grad():
            got, lengths = encoder(*inputs)
            want, want_lengths = model.encoder(*inputs, G[NARROW].as_context())
        torch.testing.assert_close(got, want, rtol=0, atol=1e-4)
        assert torch.equal(lengths, want_lengths)


@needs_compiler
def test_without_the_row_limit_in_the_key_the_start_fails(
    model, disk_cache, monkeypatch
):
    """The control: with one key for every row limit, the entry of the
    four-row start binds the frame of the 128-row start."""
    backend_for = C.backend_for
    monkeypatch.setattr(
        C, "backend_for", lambda backend, _rows, dtype: backend_for(backend, 0, dtype)
    )
    _start(model, 4)
    with pytest.raises(Exception, match=r"<= 128 satisfy .* <= 4"):
        _start(model, 128)


@pytest.mark.parametrize("name", ["float16", "float32"])
def test_a_configured_cache_tag_is_kept(monkeypatch, name):
    """TORCH_COMPILE_CACHE_KEY_TAG sets ``cache_key_tag``; the row limit and
    the encoder's dtype are added to it for the compile only."""
    from torch._dynamo.backends import registry

    config = torch.compiler.config
    monkeypatch.setattr(
        registry, "lookup_backend", lambda _name: lambda *_: config.cache_key_tag
    )
    with config.patch(cache_key_tag="mine"):
        tag = C.backend_for(None, 8, getattr(torch, name))(None, None)
        assert tag == f"mine|parakeet-unified-rows:8|parakeet-unified-encoder:{name}"
        assert config.cache_key_tag == "mine"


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
