# SPDX-License-Identifier: Apache-2.0
"""OR-23's gates on the CPU: each passes on a sound run and fails on the defect
it is there for. ``test_whole_file_gpu`` applies them to the GPU's engines."""

from __future__ import annotations

import copy
from unittest import mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from support import whole_file_checks as checks  # noqa: E402
from support import whole_file_engine as e  # noqa: E402
from support import whole_file_steps  # noqa: E402
from support.whole_file_checks import ARMS  # noqa: E402

from vllm_parakeet_unified import whole_file_config as W  # noqa: E402

CLIPS = [{"id": f"c{n}", "audio": f"/clips/c{n}.wav"} for n in range(22)]
FULLEST = [[376, 65]]


def _expected():
    """The steps of the files, the clips at 10 s each."""
    return [
        step
        for phase in checks.phases(CLIPS)
        for step in checks.steps([s.get("samples", 160_000) for s in phase])
    ]


# ------------------------------------------------------------------- files


def test_the_files_reach_every_bucket_and_the_largest_batches():
    steps = _expected()
    batches = [tuple(batch) for step in steps for batch in step]
    assert {bucket for bucket, _ in batches} == set(W.BUCKETS)
    # The fullest batch runs alone in its step, and the next step is ready.
    assert steps[steps.index(FULLEST) + 1] == [[7501, 1]]
    assert (3751, 4) in batches and W.max_batch_rows(3751) == 4
    assert [[7501, 1]] * 3 in steps
    names = [spec["id"] for phase in checks.phases(CLIPS) for spec in phase]
    assert len(names) == len(set(names))
    assert set(checks.ALONE) <= set(names)
    assert all(len(phase) <= checks.ROWS for phase in checks.phases(CLIPS))


def test_the_same_audio_runs_in_batches_of_different_sizes():
    phases = checks.phases(CLIPS)
    rows = {}
    for phase in phases:
        sizes = [spec.get("samples", 160_000) for spec in phase]
        for bucket, members in W.encoder_batches(sizes):
            rows |= {phase[i]["id"]: (bucket, len(members)) for i in members}
    groups = checks.same_audio([spec for phase in phases for spec in phase])
    compared = {}
    for names in groups:
        for name in names:
            compared.setdefault(rows[name][0], set()).add(rows[name][1])
    assert compared == {
        126: {1, 22},
        251: {1, 11},
        376: {1, 11, 65},
        751: {1, 11},
        1501: {1, 6},
        3751: {1, 4},
        7501: {1},
    }
    assert len({(tuple(s["audio"]), s["start"]) for s in phases[2][:65]}) == 65


@pytest.mark.parametrize("arm", ARMS)
def test_core_accepts_the_settings(tmp_path_factory, monkeypatch, arm):
    from support.whole_file_server import _on_the_cpu
    from vllm.config import DeviceConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm_nemotron_asr_streaming import engine_flags

    from vllm_parakeet_unified import register

    monkeypatch.setattr(engine_flags, "_cuda_platform", lambda: True)
    register()
    model_dir = e.write_model_dir(tmp_path_factory.mktemp("model") / "model")
    with mock.patch.object(DeviceConfig, "__post_init__", _on_the_cpu):
        config = AsyncEngineArgs(
            **checks.settings(model_dir, arm)
        ).create_engine_config()
    assert config.scheduler_config.max_num_batched_tokens == checks.STEP_TOKENS
    dtype = getattr(
        config.model_config.hf_config, "experimental_encoder_compute_dtype", None
    )
    assert (dtype or "float32") == ARMS[arm].encoder_dtype


# ------------------------------------------------------------- transcripts


def _labels(count, start=0):
    return [(start + 7 * n) % 1000 + 1 for n in range(count)]


REFERENCE = {f"f{n}": _labels(100, n) for n in range(30)} | {"short": _labels(20)}


def _changed(names, count=1):
    got = copy.deepcopy(REFERENCE)
    for name in names:
        for at in range(count):
            got[name][10 * at] += 5000
    return got


def test_a_sound_run_has_no_transcript_problem():
    for tolerance in (None, 2):
        assert checks.transcript_problems(REFERENCE, REFERENCE, tolerance) == []
    # 3,020 labels: six may differ.
    assert checks.transcript_problems(_changed(["f1", "f2"], 2), REFERENCE, 2) == []


@pytest.mark.parametrize("tolerance", [None, 2, float("inf")])
@pytest.mark.parametrize("lost", ["empty", "absent"])
def test_a_lost_transcript_fails_whatever_the_tolerance(tolerance, lost):
    got = dict(REFERENCE)
    if lost == "empty":
        got["short"] = []
    else:
        del got["short"]
    (problem, *_) = checks.transcript_problems(got, REFERENCE, tolerance)
    assert problem == "short: no transcript, the reference has 20"


def test_a_file_beyond_its_own_allowance_fails_within_the_total():
    # 20 of 20,020 labels is 1 in 1,000.
    want = {"long": _labels(20_000), "short": _labels(20)}
    got = {**want, "short": [label + 5000 for label in want["short"]]}
    assert checks.transcript_problems(got, want, 2) == [
        "short: 20 of 20 labels differ, more than 2"
    ]
    got["short"] = want["short"][:15]
    assert checks.transcript_problems(got, want, 2) == [
        "short: 5 of 20 labels differ, more than 2"
    ]


def test_the_total_fails_with_every_file_within_its_allowance():
    got = _changed([f"f{n}" for n in range(7)])
    assert checks.transcript_problems(got, REFERENCE, 2) == [
        "7 of 3020 labels differ, more than 2 in 1,000"
    ]


def test_one_label_fails_where_none_may_differ():
    problems = checks.transcript_problems(_changed(["f3"]), REFERENCE, None)
    assert problems[0] == "f3: 1 of 100 labels differ, more than 0"


def test_a_reference_without_labels_is_no_reference():
    assert checks.transcript_problems({"a": []}, {"a": []}, 2) == [
        "a: the reference has no label"
    ]


def test_another_batch_size_may_change_no_label():
    got = {"a": [1, 2, 3], "b": [1, 2, 3], "c": [1, 2, 4]}
    assert checks.batch_size_problems(got, [["a", "b"]]) == []
    assert checks.batch_size_problems(got, [["a", "b", "c"]]) == [
        "c: 1 labels differ from a, which has the same audio"
    ]


@pytest.mark.parametrize(
    ("got", "want", "count"),
    [([], [1, 2], 2), ([1, 3], [1, 2, 3], 1), ([1, 9, 3], [1, 2, 3], 1), ([], [], 0)],
)
def test_edits(got, want, count):
    assert checks.edits(got, want) == count


# ----------------------------------------------------------------- worker


def _report(arm):
    """What a sound GPU worker reports."""
    from vllm_parakeet_unified.graphs import ARM_COMPILED, SERVING_CAPTURE

    graphed = not arm.enforce_eager
    steps = [
        {"batches": copy.deepcopy(step), "peak_bytes": 6 << 30} for step in _expected()
    ]
    return {
        "torch": "2.14.0+cu130",
        "arm": ARM_COMPILED if graphed else None,
        "captured": SERVING_CAPTURE if graphed else None,
        "repeated_on_the_device": True,
        "encoder_dtype": f"torch.{arm.encoder_dtype}",
        "frames": {
            str(b): ["singleton"] if b == 7501 else ["singleton", "dynamic"]
            for b in W.BUCKETS
        }
        if graphed
        else {},
        "idle_bytes": 4 << 30,
        "core": {
            "total_consumed": 4 << 30,
            "peak_activation_memory": (6 << 30) + (100 << 20) * arm.estimates_graphs,
            "cudagraph_memory_estimate": (100 << 20) * arm.estimates_graphs,
        },
        "steps": steps,
        "decoder": {
            "steps": len(steps),
            "slice_trips": 32,
            "served": [],
            "slice": [],
        }
        if graphed
        else None,
        "tf32": {"NVIDIA_TF32_OVERRIDE": "0", "matmul_allow_tf32": False},
    }


def _problems(report, arm):
    return [
        *checks.step_problems(report, _expected()),
        *checks.compile_problems(report, arm),
        *checks.decoder_problems(report, arm),
        *checks.memory_problems(report, arm),
    ]


@pytest.mark.parametrize("arm", ARMS)
def test_a_sound_worker_has_no_problem(arm):
    assert _problems(_report(ARMS[arm]), ARMS[arm]) == []


def _split_the_fullest(report):
    at = [step["batches"] for step in report["steps"]].index(FULLEST)
    report["steps"][at]["batches"] = [[376, 64]]


def _split_the_300_s_batch(report):
    for step in report["steps"]:
        step["batches"] = [b for b in step["batches"] if b != [3751, 4]]


def _no_while_node(report):
    report["repeated_on_the_device"] = False


def _unexpected_while_node(report):
    report["torch"] = "2.13.1"


def _wrong_label(report):
    report["decoder"]["served"] = [[2, "labels"]]


def _wrong_state_of_the_slice(report):
    report["decoder"]["slice"] = [[4, "h"]]


def _an_unchecked_step(report):
    report["decoder"]["steps"] -= 1


def _no_slice(report):
    report["decoder"]["slice_trips"] = 0


def _no_decoder_check(report):
    report["decoder"] = None


def _a_step_above_the_charge(report):
    report["steps"][2]["peak_bytes"] += 1


def _no_peak(report):
    report["steps"][2]["peak_bytes"] = None


def _no_charge(report):
    report["core"] = dict.fromkeys(report["core"], 0)


def _an_uncompiled_length(report):
    del report["frames"]["3751"]


def _wrong_dtype(report):
    report["encoder_dtype"] = "torch.bfloat16"


def _tf32(report):
    report["tf32"]["matmul_allow_tf32"] = True


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        (_split_the_fullest, r"not .*\[376, 65\]"),
        (_split_the_300_s_batch, r"not .*\[3751, 4\]"),
        (_no_while_node, "2.14.0.*is False"),
        (_unexpected_while_node, "2.13.1.*is True"),
        (_wrong_label, "step 2: the served graph's labels differs"),
        (_wrong_state_of_the_slice, "step 4: the slice graph's h differs"),
        (_an_unchecked_step, "steps were compared"),
        (_no_slice, "fixed number of trips did not run"),
        (_no_decoder_check, "None of"),
        (_a_step_above_the_charge, "step 2 used"),
        (_no_peak, "no figures"),
        (_no_charge, "no figures"),
        (_an_uncompiled_length, "frames is"),
        (_wrong_dtype, "encoder_dtype is"),
        (_tf32, "TF32 is not off"),
    ],
)
def test_each_defect_of_a_worker_is_found(defect, message):
    import re

    for arm in (ARMS["compiled"], ARMS["compiled-float16"]):
        report = _report(arm)
        defect(report)
        problems = _problems(report, arm)
        assert any(re.search(message, problem) for problem in problems), problems


def test_memory_that_core_did_not_charge_is_found():
    """Buffers or compiled code allocated after the profile, and a graph that
    core did not count."""
    arm = ARMS["compiled"]
    report = _report(arm)
    report["idle_bytes"] += (100 << 20) + checks.DRIVER_SLACK
    assert checks.memory_problems(report, arm) == []
    report["idle_bytes"] += 1
    (problem,) = checks.memory_problems(report, arm)
    assert "the engine and its largest step use" in problem
    report = _report(arm)
    report["core"]["cudagraph_memory_estimate"] = 0
    assert "core did not charge the decoder's graph" in checks.memory_problems(
        report, arm
    )


# ------------------------------------------------------- the decoder's check


def _worker(core, *, captured):
    """A worker whose steps are recorded and whose model decodes on the CPU."""
    from types import SimpleNamespace

    from parakeet_unified.test_whole_file_graphs import _audios, _graphs

    from vllm_parakeet_unified import whole_file as F
    from vllm_parakeet_unified import whole_file_graphs as G

    graphs = _graphs(core, arm=G.ARM_EAGER if captured else None)
    graphs.allocate(torch.device("cpu"))
    if captured:
        graphs.capture(None, None, profile_only=False)

    def decode_step(audios):
        frames, offsets = F.pack(F.encode_files(core, audios))
        lengths = [W.valid_frames(int(a.shape[0])) for a in audios]
        return graphs.decode(frames, torch.tensor(offsets), torch.tensor(lengths))

    model = SimpleNamespace(
        core=core,
        _graphs=graphs,
        _run_files=None,
        _decode_step=decode_step,
        embed_multimodal=lambda audio: audio,
    )
    worker = SimpleNamespace(model=model)
    whole_file_steps.install(worker)
    for audios in (_audios(), _audios()[2:4]):
        model.embed_multimodal(audio=audios)
        model._decode_step(audios)
    return worker


@pytest.fixture
def core(monkeypatch):
    from parakeet_unified.test_buffered_units import _model

    monkeypatch.setattr(whole_file_steps, "STEPS", [])
    monkeypatch.setattr(whole_file_steps, "DECODED", [])
    core = _model()
    with torch.no_grad():
        core.joint.joint_net[-1].weight.mul_(3.0)
        core.joint.enc.weight.mul_(20.0)
        generator = torch.Generator().manual_seed(2)
        core.joint.enc.bias.normal_(generator=generator)
    return core


def test_the_recorded_steps_are_decoded_again(core):
    worker = _worker(core, captured=True)
    assert [step["batches"] for step in whole_file_steps.STEPS] == [
        [[126, 5]],
        [[126, 2]],
    ]
    assert any(served["count"].any() for _, served in whole_file_steps.DECODED)
    found = whole_file_steps.report(worker)["decoder"]
    assert found == {"steps": 2, "slice_trips": 32, "served": [], "slice": []}


def test_a_captured_decoder_that_differs_is_found(core, monkeypatch):
    """One label of one served step, and a slice graph that skips a frame."""
    from vllm_parakeet_unified.whole_file import FileDecoder

    worker = _worker(core, captured=True)
    served = whole_file_steps.DECODED[1][1]
    row = int(served["count"].argmax())
    served["labels"][row, 0] += 1
    trip, run = FileDecoder.trip, FileDecoder.run
    eager = []

    def skipping(self):
        if not eager:
            self.frame.add_((self.frame == 1).long())
        trip(self)

    def whole(self):
        eager.append(1)
        run(self)
        eager.clear()

    monkeypatch.setattr(FileDecoder, "trip", skipping)
    monkeypatch.setattr(FileDecoder, "run", whole)
    found = whole_file_steps.check_decoder(worker)
    assert found["served"] == [[1, "labels"]]
    assert {step for step, _ in found["slice"]} == {0, 1}


def test_an_eager_decoder_has_nothing_to_compare(core):
    worker = _worker(core, captured=False)
    assert whole_file_steps.report(worker)["decoder"] is None
