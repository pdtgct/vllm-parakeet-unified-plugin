# SPDX-License-Identifier: Apache-2.0
"""OR-23's gates on the CPU: each passes on a sound run and fails on the defect
it is there for. ``test_whole_file_gpu`` applies them to the GPU's engines."""

from __future__ import annotations

import copy
import math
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
        376: {1, 4, 11, 65},
        751: {1, 11},
        1501: {1, 3, 6},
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


TOTAL = {"changed_per_thousand": 2}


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
    for tolerance in ({}, TOTAL, {"exact": True}):
        assert checks.transcript_problems(REFERENCE, REFERENCE, **tolerance) == []
    # 3,020 labels: six may differ.
    got = _changed(["f1", "f2"], 2)
    assert checks.transcript_problems(got, REFERENCE, **TOTAL) == []


def test_a_window_that_keeps_all_its_labels_is_found():
    whole = _labels(300)
    head, tail = {"window-head-0": whole[:140]}, {"window-tail-0": whole[140:]}
    got = {"window-whole-0": whole} | head | tail
    assert checks.transcript_problems(got, checks.joined_windows(got)) == []
    got["window-tail-0"] = whole
    assert checks.transcript_problems(got, checks.joined_windows(got))


@pytest.mark.parametrize("tolerance", [{}, TOTAL, {"exact": True}])
@pytest.mark.parametrize("lost", ["empty", "absent"])
def test_a_lost_transcript_fails_whatever_the_tolerance(tolerance, lost):
    got = dict(REFERENCE)
    if lost == "empty":
        got["short"] = []
    else:
        del got["short"]
    (problem, *_) = checks.transcript_problems(got, REFERENCE, **tolerance)
    assert problem == "short: no transcript, the reference has 20"


def test_a_file_beyond_its_own_allowance_fails_within_the_total():
    # 20 of 20,020 labels is 1 in 1,000.
    want = {"long": _labels(20_000), "short": _labels(20)}
    got = {**want, "short": [label + 5000 for label in want["short"]]}
    assert checks.transcript_problems(got, want, **TOTAL) == [
        "short: 20 of 20 labels differ, more than 2"
    ]
    got["short"] = want["short"][:15]
    assert checks.transcript_problems(got, want, **TOTAL) == [
        "short: 5 of 20 labels differ, more than 2"
    ]


def test_the_total_fails_with_every_file_within_its_allowance():
    got = _changed([f"f{n}" for n in range(7)])
    assert checks.transcript_problems(got, REFERENCE, **TOTAL) == [
        "7 of 3020 labels differ, more than 2 in 1,000"
    ]
    assert checks.transcript_problems(got, REFERENCE) == []


def test_one_label_fails_where_none_may_differ():
    problems = checks.transcript_problems(_changed(["f3"]), REFERENCE, exact=True)
    assert problems == ["f3: 1 of 100 labels differ, more than 0"]


#: A label for each word or mark, as the model's tokenizer has them.
SPOKEN = (
    "a measure of actual grace | well | now | Ennis | I declare you have a head"
    " | he tried to think how it could be | but the dusk covered his thoughts | "
)


def _marked(text):
    """``text`` as labels, with a comma at every bar."""
    return text.replace("|", ",").split()


def _text(labels):
    return " ".join(labels).replace(" ,", ",")


def test_plain_words_drops_marks_and_capitals_and_keeps_the_words():
    text = "Well now, Ennis. It's top-heavy: isn't it?"
    want = ["well", "now", "ennis", "it's", "top", "heavy", "isn't", "it"]
    assert checks.plain_words(text) == want
    assert checks.plain_words(" , . ") == []


def test_changed_marks_count_in_the_total_and_not_against_the_file():
    plain = _marked(SPOKEN.replace("|", ""))
    marked = _marked(SPOKEN)
    marked[marked.index("well")] = "Well"
    want = {"long": plain, **{f"f{n}": plain * 30 for n in range(5)}}
    got = {**want, "long": marked}
    assert checks.transcript_problems(got, want) == [
        f"long: 8 of {len(plain)} labels differ, more than 2"
    ]
    assert checks.transcript_problems(got, want, decode=_text, **TOTAL) == []
    # Each file within its own allowance, the total above its own.
    few = _marked(SPOKEN.replace("|", "", 4))
    everywhere = {name: few * (len(w) // len(plain)) for name, w in want.items()}
    (problem,) = checks.transcript_problems(everywhere, want, decode=_text, **TOTAL)
    assert problem.endswith("labels differ, more than 2 in 1,000")


def test_a_symbol_is_no_mark_and_an_exact_comparison_takes_no_decoder():
    assert checks.longest_mark_run("It costs, $5: that is 5%, then.") == 1
    assert checks.longest_mark_run("a top-heavy hat.") == 1
    for mark in '-,.?!:"':
        assert checks.longest_mark_run(f"Well{mark}{mark} {mark} now") == 3
    with pytest.raises(ValueError, match="exact"):
        checks.transcript_problems({}, {}, exact=True, decode=_text)


@pytest.mark.parametrize(
    ("wrong", "said"),
    [
        (lambda w: [*w, *[","] * 30], "30 marks follow each other"),
        (lambda w: [*w[:5], ",", ",", *w[5:]], "2 marks follow each other"),
        (lambda w: [x for word in w for x in (word, ",")], "labels differ"),
        (lambda w: [word.title() for word in w], "labels differ"),
    ],
    ids=["thirty-commas", "two-commas", "a-comma-after-each-word", "capitals"],
)
def test_wrong_marks_fail_in_one_file_within_the_total(wrong, said):
    plain = _marked(SPOKEN.replace("|", ""))
    want = {"long": plain, "others": plain * 1_000}
    got = {**want, "long": wrong(plain)}
    problems = checks.transcript_problems(got, want, decode=_text, **TOTAL)
    assert problems and all(p.startswith("long: ") for p in problems)
    assert said in "; ".join(problems)


@pytest.mark.parametrize(
    "wrong",
    [
        lambda w: w[3:],
        lambda w: w[:-3],
        lambda w: [*w[:5], *w[8:]],
        lambda w: [*w[:5], *w[2:]],
        lambda w: [*w[:5], "three", "other", "words", *w[8:]],
        lambda w: w[::-1],
        lambda w: [x for word in w[:4] for x in (word, ",")],
    ],
    ids=["head", "tail", "lost", "repeated", "replaced", "order", "marks"],
)
def test_wrong_words_fail_where_marks_may_differ(wrong):
    want = {"long": _marked(SPOKEN.replace("|", ""))}
    got = {"long": wrong(want["long"])}
    problem, *_ = checks.transcript_problems(got, want, decode=_text)
    assert problem.startswith("long: ")
    assert problem.endswith("words differ, more than 2")


def test_a_reference_without_labels_is_no_reference():
    assert checks.transcript_problems({"a": []}, {"a": []}) == [
        "a: the reference has no label"
    ]


def test_another_batch_size_may_change_a_near_tie_and_no_more():
    first = _labels(20)
    tie, wrong = list(first), list(first)
    tie[4:6] = [5001, 5002]
    wrong[4:7] = [5001, 5002, 5003]
    got = {"a": first, "b": tie, "c": wrong, "d": []}
    references = checks.batch_size_references(got, [["a", "b", "c", "d"]])
    assert references == {"b": first, "c": first, "d": first}
    assert checks.transcript_problems(got, references) == [
        "c: 3 of 20 labels differ, more than 2",
        "d: no transcript, the reference has 20",
    ]


def test_a_near_tie_that_returns_is_recorded_alike():
    clip = _labels(30)
    want = {"long": clip * 3, "same": clip, "lost": clip[:2]}
    changed = [*clip[:9], 5001, *clip[10:]]
    got = {"long": [*changed, *clip, *changed], "same": clip}
    found = checks.differences(got, want)
    assert set(found) == {"long", "lost"}
    first, second = found["long"]
    assert (first.pop("at"), second.pop("at")) == (9, 69)
    assert (
        first
        == second
        == {
            "after": clip[6:9],
            "want": [clip[9]],
            "got": [5001],
        }
    )
    assert found["lost"] == [{"at": 0, "after": [], "want": clip[:2], "got": []}]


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
        {"batches": copy.deepcopy(step), "peak_bytes": 6 << 30, "outside_bytes": 0}
        for step in _expected()
    ]
    sound = {"worst": 1e-5, "at": 48, "last": 1e-6, "file": 1e-6}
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
        "encoder": [
            {
                "bucket": bucket,
                "rows": max(n for step in _expected() for b, n in step if b == bucket),
                "batch and alone": dict(sound),
                "batch and unpadded": dict(sound),
                "alone and unpadded": dict(sound),
            }
            for bucket in W.BUCKETS
        ],
        "tf32": {"NVIDIA_TF32_OVERRIDE": "0", "matmul_allow_tf32": False},
    }


def _problems(report, arm):
    return [
        *checks.step_problems(report, _expected()),
        *checks.compile_problems(report, arm),
        *checks.decoder_problems(report, arm),
        *checks.encoder_problems(report, arm),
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


def _taken_outside_pytorch(report):
    report["steps"][3]["outside_bytes"] = 512 << 20


def _an_encoder_difference(report):
    report["encoder"][6]["alone and unpadded"].update(worst=9e-2, last=9e-2)


def _an_encoder_difference_inside_the_file(report):
    report["encoder"][4]["batch and unpadded"].update(worst=1.0)


def _a_value_that_is_not_a_number(report):
    report["encoder"][2]["batch and alone"].update(worst=math.nan)


def _an_uncompared_length(report):
    del report["encoder"][3]


def _a_smaller_batch_compared(report):
    report["encoder"][5]["rows"] = 3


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
        (_taken_outside_pytorch, "536870912 bytes were taken outside PyTorch"),
        (_an_encoder_difference, "alone and unpadded at 7501: the .* 9.00e-02"),
        (_an_encoder_difference_inside_the_file, "unpadded at 1501: the worst .* 1.0"),
        (_a_value_that_is_not_a_number, "batch and alone at 376: .* nan"),
        (_an_uncompared_length, "batch and alone at 751 were not compared"),
        (_a_smaller_batch_compared, "no file of the largest batch at 3751"),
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


def _worker(core, *, captured, steps=None):
    """A worker whose steps are recorded and whose model runs on the CPU."""
    from types import SimpleNamespace

    from parakeet_unified.test_whole_file_graphs import _audios, _graphs

    from vllm_parakeet_unified import whole_file as F
    from vllm_parakeet_unified import whole_file_graphs as G

    graphs = _graphs(core, arm=G.ARM_EAGER if captured else None)
    graphs.allocate(torch.device("cpu"))
    if captured:
        graphs.capture(None, None, profile_only=False)

    def decode_step(encoded, audios):
        frames, offsets = F.pack(encoded)
        lengths = [W.valid_frames(int(a.shape[0])) for a in audios]
        return graphs.decode(frames, torch.tensor(offsets), torch.tensor(lengths))

    model = SimpleNamespace(
        core=core,
        _graphs=graphs,
        _run_files=None,
        _decode_step=decode_step,
        embed_multimodal=lambda audio: F.encode_files(core, audio),
    )
    worker = SimpleNamespace(model=model)
    whole_file_steps.install(worker)
    for audios in steps or (_audios(), _audios()[2:4]):
        model._decode_step(model.embed_multimodal(audio=audios), audios)
    return worker


@pytest.fixture
def core(monkeypatch):
    from parakeet_unified.test_buffered_units import _model

    monkeypatch.setattr(whole_file_steps, "STEPS", [])
    monkeypatch.setattr(whole_file_steps, "DECODED", [])
    monkeypatch.setattr(whole_file_steps, "ENCODED", [])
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


# ------------------------------------------------------- the encoder's check


@pytest.fixture
def ten_seconds():
    """A 10 s file, which ends one frame before its bucket does, in a batch of
    three and alone."""
    generator = torch.Generator().manual_seed(7)
    audios = [torch.randn(160_000, generator=generator) * 0.1 for _ in range(3)]
    return audios, audios[:1]


def _encoder_problems(worker, arm="eager"):
    """The gate's problems at the length that ran."""
    report = {
        "steps": whole_file_steps.STEPS,
        "encoder": whole_file_steps.check_encoder(worker),
    }
    found = checks.encoder_problems(report, ARMS[arm])
    return [problem for problem in found if " at 126" in problem]


def test_padding_and_batching_change_the_encoder_output_by_rounding(core, ten_seconds):
    worker = _worker(core, captured=False, steps=ten_seconds)
    (record,) = whole_file_steps.check_encoder(worker)
    assert (record["bucket"], record["rows"]) == (126, 3)
    assert record["batch and unpadded"]["worst"] < 1e-4
    assert _encoder_problems(worker) == []


def test_a_mask_one_frame_too_long_is_found(core, ten_seconds, monkeypatch):
    """Every row reads the padded frame at its bucket's end, in a batch and alone
    alike, so only the unpadded output shows it. ``test_whole_file_parity`` has
    the float16 bound, which holds for the real checkpoint."""
    from vllm_parakeet_unified import encoder

    masks = encoder.encoder_masks
    monkeypatch.setattr(
        encoder, "encoder_masks", lambda valid, *rest: masks(valid + 1, *rest)
    )
    problems = _encoder_problems(_worker(core, captured=False, steps=ten_seconds))
    assert [p.split(" at ")[0] for p in problems] == [
        "batch and unpadded",
        "alone and unpadded",
    ]


def test_a_row_that_reads_its_batch_is_found(core, ten_seconds, monkeypatch):
    encode = type(core.encoder).forward

    def mixed(self, features, valid):
        encoded, frames = encode(self, features, valid)
        return encoded + 0.05 * (encoded.mean(0, keepdim=True) - encoded), frames

    monkeypatch.setattr(type(core.encoder), "forward", mixed)
    problems = _encoder_problems(_worker(core, captured=False, steps=ten_seconds))
    assert [p.split(" at ")[0] for p in problems] == [
        "batch and alone",
        "batch and unpadded",
    ]


@pytest.mark.parametrize("value", [0.0, math.nan, math.inf])
@pytest.mark.parametrize("arm", ["compiled", "compiled-float16"])
def test_a_wrong_frame_inside_the_file_is_found(
    core, ten_seconds, monkeypatch, arm, value
):
    """In a batch only, with the last frame intact."""
    encode = type(core.encoder).forward

    def lost(self, features, valid):
        encoded, frames = encode(self, features, valid)
        if len(encoded) > 1:
            encoded = encoded.clone()
            encoded[:, :, 40] = value
        return encoded, frames

    monkeypatch.setattr(type(core.encoder), "forward", lost)
    worker = _worker(core, captured=False, steps=ten_seconds)
    problems = _encoder_problems(worker, arm)
    assert [p.split(" at ")[0] for p in problems] == [
        "batch and alone",
        "batch and unpadded",
    ]
    assert all("'at': 40" in problem for problem in problems)


# -------------------------------------------------- memory outside PyTorch


@pytest.mark.parametrize("taken", [0, 512 << 20])
def test_memory_taken_outside_pytorch_during_a_step_is_recorded(monkeypatch, taken):
    """The driver's free memory falls in the second step, and PyTorch holds no
    more than before."""
    from types import SimpleNamespace

    cuda = {"free": 40 << 30, "reserved": 4 << 30}
    for name, value in {
        "synchronize": lambda device: None,
        "empty_cache": lambda: None,
        "reset_peak_memory_stats": lambda device: None,
        "memory_allocated": lambda device: 3 << 30,
        "max_memory_allocated": lambda device: 9 << 30,
        "memory_reserved": lambda device: cuda["reserved"],
        "mem_get_info": lambda device: (cuda["free"], 48 << 30),
    }.items():
        monkeypatch.setattr(torch.cuda, name, value)
    for name in ("STEPS", "DECODED", "ENCODED"):
        monkeypatch.setattr(whole_file_steps, name, [])
    parameter = SimpleNamespace(device=torch.device("cuda"))

    def decode_step(step):
        # PyTorch's own growth is not outside it.
        cuda["free"] -= 1 << 30
        cuda["reserved"] += 1 << 30
        if step == 1:
            cuda["free"] -= taken

    model = SimpleNamespace(
        core=SimpleNamespace(parameters=lambda: iter([parameter])),
        _graphs=SimpleNamespace(decode=None),
        _run_files=None,
        _decode_step=decode_step,
        embed_multimodal=lambda audio: audio,
    )
    snapshot = SimpleNamespace(free_memory=44 << 30)
    whole_file_steps.install(SimpleNamespace(model=model, init_snapshot=snapshot))
    for step in range(3):
        model.embed_multimodal(audio=[torch.zeros(16_000)])
        model._decode_step(step)
    recorded = [step["outside_bytes"] for step in whole_file_steps.STEPS]
    assert recorded == [0, taken, taken]
    arm = ARMS["compiled"]
    report = _report(arm)
    report["idle_bytes"] = model._idle_bytes
    report["steps"] = whole_file_steps.STEPS
    problems = checks.memory_problems(report, arm)
    assert len(problems) == (2 if taken else 0), problems
