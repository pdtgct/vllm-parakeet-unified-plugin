# SPDX-License-Identifier: Apache-2.0
"""The opt-in float16 encoder on the CPU: what is float16 and what stays
float32, the unchanged default, and the matrix-product setting. Then the check
at every captured size (OR-17) on a small model, with the stand-in graph
driver."""

from __future__ import annotations

import logging
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from parakeet_unified.test_serving_engine import _audio, _reference, _run  # noqa: E402
from support import parakeet_harness as ph  # noqa: E402
from support import parakeet_size_check as S  # noqa: E402
from support.parakeet_graph_env import build_graphed  # noqa: E402

from vllm_parakeet_unified import buffered as B  # noqa: E402
from vllm_parakeet_unified import encoder as E  # noqa: E402
from vllm_parakeet_unified import graphs  # noqa: E402
from vllm_parakeet_unified.compiled_encoder import CompiledEncoder  # noqa: E402
from vllm_parakeet_unified.serving_config import GEOMETRY_TABLE  # noqa: E402

pytestmark = pytest.mark.engine

KEY = "experimental_encoder_compute_dtype"
DEFAULT = GEOMETRY_TABLE.index((70, 7, 7))
CONTEXT = GEOMETRY_TABLE[DEFAULT]


@pytest.fixture(autouse=True)
def reductions():
    """The process-wide setting, at PyTorch's default before each test."""
    matmul = torch.backends.cuda.matmul
    saved = matmul.allow_fp16_reduced_precision_reduction
    matmul.allow_fp16_reduced_precision_reduction = True
    yield matmul
    matmul.allow_fp16_reduced_precision_reduction = saved


def _served(tmp_path, dtype=None, **settings):
    directory = tmp_path / "parakeet"
    if not directory.exists():
        ph.write_parakeet_dir(directory)
    overrides = {} if dtype is None else {KEY: dtype}
    return ph.build_model(
        ph.build_vllm_config(directory, overrides=overrides, **settings)
    )


def _inputs(core, rows=2):
    width = B.Geometry(*CONTEXT).window_samples
    wave = torch.randn(rows, width, generator=torch.Generator().manual_seed(1)) * 0.1
    return core.featurizer(wave, torch.full((rows,), width))


def test_the_default_encoder_is_unchanged(tmp_path):
    """Absent and ``"float32"`` give float32 parameters and, bit for bit, the
    output of the modules composed without a cast."""
    models = [_served(tmp_path, dtype) for dtype in (None, "float32")]
    feats, lengths = _inputs(models[0].core)
    for model in models:
        encoder = model.core.encoder
        assert {p.dtype for p in model.core.parameters()} == {torch.float32}
        with torch.no_grad():
            x, valid = encoder.pre_encode(feats, lengths)
            x = x * encoder.xscale
            pos = E.relative_positions(x.size(1), encoder.cfg.d_model, x.device)
            pad, att = E.encoder_masks(valid, x.size(1), CONTEXT)
            for layer in encoder.layers:
                x = layer(x, pos, att, pad)
            got, got_valid = encoder(feats, lengths, CONTEXT)
        assert torch.equal(got, x.transpose(1, 2))
        assert torch.equal(got_valid, valid)


def test_only_the_encoder_is_float16(tmp_path):
    """The weights are the checkpoint's, rounded; features enter and frames
    leave at float32; the state page is the same."""
    wide, narrow = _served(tmp_path), _served(tmp_path, "float16")
    want = wide.core.state_dict()
    for name, value in narrow.core.state_dict().items():
        expected = want[name]
        if name.startswith("encoder.") and expected.is_floating_point():
            expected = expected.to(torch.float16)
        assert value.dtype == expected.dtype, name
        assert torch.equal(value, expected), name
    encoder = narrow.core.encoder
    seen = {}
    encoder.pre_encode.register_forward_pre_hook(
        lambda _m, args: seen.update(features=args[0].dtype)
    )
    encoder.layers[-1].register_forward_hook(
        lambda _m, args, out: seen.update(
            hidden=args[0].dtype, positions=args[1].dtype, out=out.dtype
        )
    )
    feats, lengths = _inputs(narrow.core)
    with torch.no_grad():
        got, valid = encoder(feats, lengths, CONTEXT)
        reference, reference_valid = wide.core.encoder(feats, lengths, CONTEXT)
    assert set(seen.values()) == {torch.float16} and len(seen) == 4
    assert feats.dtype == got.dtype == torch.float32
    assert torch.equal(valid, reference_valid)
    assert not torch.equal(got, reference)
    torch.testing.assert_close(got, reference, rtol=0, atol=0.05)
    pages = [
        [(d.name, d.dtype, d.shape, d.offset_bytes) for d in m._state_spec.descriptors]
        for m in (wide, narrow)
    ]
    assert pages[0] == pages[1]


def test_the_compiled_float16_frames_equal_the_uncompiled_encoder(tmp_path):
    torch._dynamo.reset()
    core = _served(tmp_path, "float16").core
    encoder = CompiledEncoder(core.encoder, CONTEXT, 4, backend="eager")
    encoder.warm(lambda rows: _inputs(core, rows))
    encoder.verify()
    encoder.seal()
    for rows in (1, 2, 3, 4):
        with torch.no_grad():
            got, _ = encoder(*_inputs(core, rows))
            want, _ = core.encoder(*_inputs(core, rows), CONTEXT)
        assert got.dtype == torch.float32
        torch.testing.assert_close(got, want, rtol=0, atol=1e-2)
    torch._dynamo.reset()


@pytest.mark.parametrize("allowed", [True, False])
@pytest.mark.parametrize("dtype", [None, "float32", "float16"])
def test_float16_reductions_are_forbidden_before_a_compile(
    tmp_path, monkeypatch, reductions, dtype, allowed
):
    """False when the encoder is float16, whatever it was; unchanged at
    float32. ``sizes_report`` shows it."""
    reductions.allow_fp16_reduced_precision_reduction = allowed
    model = _served(tmp_path, dtype)
    runner = model._graphs
    seen = []
    # the compiled arm's first compile, without compiling
    monkeypatch.setattr(runner, "arm", graphs.ARM_COMPILED)
    monkeypatch.setattr(
        runner,
        "compile_encoders",
        lambda _device: seen.append(reductions.allow_fp16_reduced_precision_reduction),
    )
    runner.allocate(torch.device("cpu"), 2)
    want = allowed if dtype != "float16" else False
    assert seen == [want]
    report = runner.sizes_report()
    assert report["fp16_reductions"] is want
    assert report["encoder_dtype"] == (dtype or "float32")


def test_a_float16_engine_serves_streams_and_logs_its_numerics(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.INFO)
    env = build_graphed(
        monkeypatch, tmp_path, keys={KEY: "float16", "captured_geometries": [DEFAULT]}
    )
    env.core.startup(warmup=True)
    (line,) = [m for m in caplog.messages if "serving capture captured" in m]
    assert line.endswith("encoder float16, fp16 reductions forbidden"), line
    audio = _audio(3.0, 1)
    served = _run(env, {"a": (1, DEFAULT, audio)})["a"]
    reference = _reference(env, audio, B.Geometry(*CONTEXT))
    assert [s[0] for s in served] == [r[0] for r in reference]
    assert env.graphs.counters["eager-steps"] == 0


# ------------------------------------------------------------- OR-17, on the CPU


def _size_env(tmp_path, monkeypatch, *, rows, dtype=None, cuts=8):
    """A graphed small model and a reference made from it at float32."""
    env = build_graphed(
        monkeypatch,
        tmp_path,
        max_num_seqs=rows,
        keys={KEY: dtype, "captured_geometries": [DEFAULT]},
        capacity=rows + 4,
    )
    core = _served(tmp_path).core
    audio = torch.from_numpy((_audio(20.0, 3) * 32767).clip(-32768, 32767))
    path = tmp_path / "sizes.safetensors"
    digest = S.write_reference(
        core, audio.to(torch.int16), path, sources={"test": "seed 3"}, cuts=cuts
    )
    env.core.startup(warmup=True)
    reference = S.read_reference(path)
    assert reference["content_sha256"] == digest
    return env, reference, path


def test_the_size_check_passes_on_the_stand_in_driver(tmp_path, monkeypatch):
    env, reference, _ = _size_env(tmp_path, monkeypatch, rows=8)
    before = dict(env.graphs.counters), set(env.graphs._cells)
    result = S.size_check(env.model, reference)
    assert S.evaluate_sizes(result, (1, 2, 4, 8)) == []
    assert [run["size"] for run in result["runs"]] == [1, 1, 1, 1, 2, 2, 4, 8]
    assert S.summary(result) == {"1": [0, 4], "2": [0, 4], "4": [0, 4], "8": [0, 5]}
    # the reference is not empty, so equal token IDs mean something
    assert all(run["labels"] > 0 for run in result["runs"])
    assert result["numerics"] == {"encoder_dtype": "float32", "fp16_reductions": True}
    assert (dict(env.graphs.counters), set(env.graphs._cells)) == before


def test_the_size_check_runs_a_float16_engine(tmp_path, monkeypatch):
    """Everything but the token IDs: a random model's may differ."""
    env, reference, _ = _size_env(tmp_path, monkeypatch, rows=4, dtype="float16")
    result = S.size_check(env.model, reference)
    assert result["problems"] == [] and result["sizes"] == [1, 2, 4]
    assert result["numerics"] == {"encoder_dtype": "float16", "fp16_reductions": False}


def test_the_size_check_names_the_size_the_field_and_the_row(tmp_path, monkeypatch):
    """A replay that alters one row's staged confidence, and an encoder that
    returns a value that is not finite for one row."""
    from support import parakeet_graph_checks as checks

    env, reference, _ = _size_env(tmp_path, monkeypatch, rows=4)

    class Altering(graphs.StandInGraphDriver):
        buf = None

        def replay(self, graph):
            super().replay(graph)
            self.buf.confidence[1] += 1.0

    driver = Altering()
    scratch = checks.scratch_graphs

    def scratch_graphs(model, arm, captured, given, frames):
        sg = scratch(model, arm, captured, given, frames)
        if given is driver:
            driver.buf = sg.buf
        return sg

    with monkeypatch.context() as patch:
        patch.setattr(checks, "own_pool_driver", lambda _device: driver)
        patch.setattr(checks, "scratch_graphs", scratch_graphs)
        result = S.size_check(env.model, reference)
    assert any(
        "size 2, call 0, staged confidence: the replay differs" in p
        and p.endswith("rows [1]")
        for p in result["problems"]
    ), result["problems"]
    assert S.evaluate_sizes(result, (1, 2, 4)) != []

    core = env.graphs._cores[DEFAULT]
    encoder = core.encoder

    def bad(feats, lengths, context):
        out, valid = encoder(feats, lengths, context)
        if len(out) == 4:
            out = out.clone()
            out[2] = float("inf")
        return out, valid

    broken = types.SimpleNamespace(
        featurizer=core.featurizer,
        encoder=bad,
        predictor=core.predictor,
        joint=core.joint,
        cfg=core.cfg,
    )
    monkeypatch.setitem(env.graphs._cores, DEFAULT, broken)
    result = S.size_check(env.model, reference)
    assert any(
        p.startswith("size 4, call 0, cut 2: status ") for p in result["problems"]
    ), result["problems"]
    assert all(p.startswith("size 4") for p in result["problems"])


def test_a_changed_reference_is_refused(tmp_path, monkeypatch):
    from safetensors import safe_open
    from safetensors.torch import save_file

    _, _, path = _size_env(tmp_path, monkeypatch, rows=2)
    with safe_open(str(path), framework="pt") as f:
        metadata = f.metadata()
        tensors = {name: f.get_tensor(name) for name in f.keys()}
    tensors["labels"][0] += 1
    save_file(tensors, str(path), metadata=metadata)
    with pytest.raises(ValueError, match="content"):
        S.read_reference(path)


def test_a_reference_without_token_ids_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "reference_labels", lambda _core, cuts: [[1]] + [[]] * 3)
    audio = torch.zeros(16000 * 10, dtype=torch.int16)
    with pytest.raises(ValueError, match=r"no token IDs for the cuts \[1, 2, 3\]"):
        S.write_reference(None, audio, tmp_path / "x", sources={}, cuts=4)


def test_the_plan_gives_small_sizes_other_cuts():
    from vllm_nemotron_asr_streaming import capture_sizes

    sizes = capture_sizes.encoder_capture_sizes(128, "vllm")
    runs = S.plan_runs(sizes, S.CUTS)
    assert len(sizes) == 19 and {size for size, _, _ in runs} == set(sizes)
    for size, chosen, edges in runs:
        assert len(chosen) + edges == size
        assert len(set(chosen)) == len(chosen)
        assert edges == (3 if size >= 8 else 0)
    for size in (1, 2, 4):
        chosen = [cut for n, cuts, _ in runs if n == size for cut in cuts]
        assert len(chosen) == len(set(chosen)) == 4


def _result(sizes=(1, 8), wrong=None, **changes):
    wrong = wrong or {}
    speech = {1: 4, 8: 40}
    runs = [
        {"size": n, "speech": speech[n], "steps": S.CALLS, "labels": 1}
        | {"differing": [{}] * wrong.get(n, 0)}
        for n in sizes
    ]
    result = {"problems": [], "problem_count": 0, "sizes": list(sizes), "runs": runs}
    return result | changes


@pytest.mark.parametrize(
    "result, text",
    [
        (_result(), None),
        (_result(wrong={1: 1}), None),  # a quarter of its four
        (_result(wrong={1: 2}), "size 1: 2 of 4"),
        (_result(wrong={8: 2}), None),
        (_result(wrong={8: 3}), "3 of 44 speech streams"),  # above 5%
        (_result(wrong={8: 11}), "size 8: 11 of 40"),
        (_result(problems=["p"], problem_count=1), "p"),
        (_result(problems=["p"], problem_count=9), "9 problems in all"),
        (_result(sizes=(1,)), "sizes [1]"),
        (_result(runs=[r | {"labels": 0} for r in _result()["runs"]]), "no token IDs"),
        (_result(sizes=(1,)), "size 8: 0 speech streams"),
    ],
)
def test_the_verdict_on_token_ids_and_problems(result, text):
    problems = S.evaluate_sizes(result, (1, 8))
    if text is None:
        assert problems == []
    else:
        assert any(text in p for p in problems), problems
