# SPDX-License-Identifier: Apache-2.0
"""OR-23's engines, files and gates. ``test_whole_file_gpu`` runs them on CUDA
and ``test_whole_file_checks`` shows on the CPU that each gate fails when it
should. A gate returns its problems as text, and none when it passes."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

ROWS = 66
RATE = 16_000
STEP_TOKENS = 24_576


@dataclass(frozen=True)
class Arm:
    enforce_eager: bool
    encoder_dtype: str
    #: Core estimates the graph's memory before it sizes the KV cache. The
    #: default is an extensible KV cache, sized from the memory left afterwards.
    estimates_graphs: bool
    #: The measure of :func:`whole_file_steps.difference` that the encoder gate
    #: bounds, and its bound (:func:`encoder_problems`).
    encoder_measure: str
    encoder_bound: float


#: The bounds of the encoder's output lie between two figures of the real
#: checkpoint on the CPU: what padding and batching change in one file, and what
#: masks that are one frame too long change at the file's end. Each is a frame's
#: relative L2 difference. The mask error changes the last frame by at least
#: 0.2, and by at least 8e-2 where only the attention's mask has it.
#:
#: * float32: padding and batching change the worst frame by at most 1e-5. The
#:   bound, 1e-3, leaves a factor of 100 for the GPU's kernels.
#: * float16: they change the worst frame by up to 2.2e-2, too near the mask
#:   error for a close bound: :data:`WORST_FRAME` is its bound. The last frame,
#:   where a padding or mask error is largest, changes by at most 1.7e-3. Its
#:   bound, 2e-2, leaves a factor of 10.
ARMS = {
    "eager": Arm(True, "float32", False, "worst", 1e-3),
    "compiled": Arm(False, "float32", True, "worst", 1e-3),
    "compiled-float16": Arm(False, "float16", False, "last", 2e-2),
}

#: The bound of every frame in each arm, for an error inside the file that leaves
#: the last frame intact. It is more than ten times float16's worst frame, which
#: did not grow from 7.44 s to 30 s. A lost frame differs by 1. A frame from
#: another part of the same file differs by 1.2 in the median and by at least
#: 0.46 (30 s).
WORST_FRAME = 0.3

#: The most labels in 1,000 of a compiled arm that may differ from the eager arm
#: over all files. A label whose two best scores are nearly equal can change with
#: the last digits of the encoder's output. In the live mode 766 of 768 float16
#: transcripts equalled the float32 ones and two differed in one mark, under 1
#: label in 10,000, and compiled float32 output differed from eager by less than
#: 1e-6. But the files are cut from about 200 s of distinct speech, so one such
#: label returns in up to 40 places, and a changed mark can change the next
#: word's capital: 2 in 1,000 is one such label in every place it returns.
#:
#: The decoder has no allowance: it runs in float32 in each arm, and
#: :func:`decoder_problems` compares it on the same encoder output.
CHANGED_PER_THOUSAND = 2


def allowance(labels: int) -> int:
    """The most labels one file may have changed: a near tie and the capital
    after it, and as much again for each 500 labels (about 150 s), because the
    clips return about every 200 s. The float16 arm allows as many changed
    words (:func:`plain_words`), and more marks (:func:`mark_allowance`)."""
    return 2 + labels // 500 * 2


def mark_allowance(labels: int, words: int) -> int:
    """The most labels one file may have changed where its marks may change: one
    for each four words more. A transcript of the files has one mark or capital
    for each seven words, and a changed style can add some and lose others."""
    return allowance(labels) + words // 4


def longest_mark_run(text: str) -> int:
    """The most punctuation marks with no word between them. None of the 169
    transcripts of a run on an A40 had two. These are the marks of the model's
    tokenizer, without the apostrophe. A symbol such as ``$`` or ``%`` is none."""
    runs = re.findall(r"(?:[-,.?!:\"]\s*)+", text)
    return max((len("".join(run.split())) for run in runs), default=0)


def plain_words(text: str) -> list[str]:
    """The words of a transcript without capitals and punctuation marks.

    The model writes some stretches with marks and capitals and some without,
    and what it has written decides how it goes on. One near tie, such as
    ``well`` or ``Well`` where two clips meet, can so change the marks of the
    next 20 clips. On an A40 the float16 arm changed 14 places (19 labels) of a
    300 s file in this way. Its float32 scores of that first label were 0.0026
    apart, the closest in the file, and the float32 decoder returned the float16
    transcript, label for label, when that one label was forced. No word
    differed. Each file's words therefore have the allowance, and its marks the
    wider :func:`mark_allowance`. They count in the total of all files too
    (:data:`CHANGED_PER_THOUSAND`)."""
    return re.sub(r"[^\w']+", " ", text.lower()).split()


def settings(model_dir: Path, name: str) -> dict[str, Any]:
    from vllm_parakeet_unified.identity import WHOLE_FILE_ARCHITECTURE

    arm = ARMS[name]
    overrides: dict[str, Any] = {"architectures": [WHOLE_FILE_ARCHITECTURE]}
    if arm.encoder_dtype != "float32":
        overrides["experimental_encoder_compute_dtype"] = arm.encoder_dtype
    built = {
        "model": str(model_dir),
        "config_format": "parakeet_unified",
        "tokenizer_mode": "parakeet_unified",
        "dtype": "float32",
        "hf_overrides": overrides,
        "enforce_eager": arm.enforce_eager,
        "async_scheduling": True,
        "enable_chunked_prefill": False,
        "enable_prefix_caching": False,
        "max_num_batched_tokens": STEP_TOKENS,
        "max_model_len": 7_600,
        "max_num_seqs": ROWS,
        "num_gpu_blocks_override": ROWS + 1,
        "gpu_memory_utilization": 0.9,
        "worker_extension_cls": "support.whole_file_steps.WholeFileSteps",
    }
    if arm.estimates_graphs:
        built["enable_extensible_kv_cache"] = False
    return built


# ------------------------------------------------------------------- files


def phases(clips: Sequence[Mapping[str, str]]) -> list[list[dict[str, Any]]]:
    """The files, phase by phase. A phase is held in core's queue until it is
    complete, so its steps are known (:func:`steps`).

    A longer file is the clips one after another, from a different clip for each
    file, cut to the length. Files with the same number have the same audio, and
    the phases put them in batches of different sizes."""
    from vllm_parakeet_unified.whole_file_windows import KEPT_FRAMES_KEY

    audio = [clip["audio"] for clip in clips]

    def cut(name: str, count: int, seconds: float, first: int = 0) -> list[dict]:
        return [
            {
                "id": f"{name}-{n}",
                "audio": audio[n % len(audio) :] + audio[: n % len(audio)],
                # Past the last clip, the same order from a later start.
                "start": n // len(audio) * 3 * RATE // 2,
                "samples": round(seconds * RATE),
            }
            for n in range(first, first + count)
        ]

    # 7.44, 18, 30, 54.4, 120, 300 and 600 s: one length for each bucket.
    built = [
        [{"id": f"clip-{clip['id']}", "audio": clip["audio"]} for clip in clips],
        [
            *cut("mixed-7", 22, 7.44),
            *cut("mixed-18", 11, 18),
            *cut("mixed-30", 11, 30),
            *cut("mixed-54", 11, 54.4),
        ],
        # The batch with the most padded frames, then the longest file.
        [*cut("full-30", ROWS - 1, 30), *cut("full-600", 1, 600)],
        [*cut("long-300", 4, 300), *cut("long-120", 6, 120)],
        [
            spec
            for seconds in (7.44, 18, 30, 54.4, 120, 300)
            for spec in cut(f"alone-{int(seconds)}", 1, seconds)
        ],
        cut("longest-600", 3, 600),
        # A file as one ordinary request and as two that keep a part each.
        [
            *cut("window-30", 4, 30),
            *cut("window-whole", 1, 120),
            *(
                {**spec, "extra_args": {KEPT_FRAMES_KEY: kept}}
                for name, kept in WINDOW_PARTS.items()
                for spec in cut(name, 1, 120)
            ),
        ],
    ]
    return [
        [{**spec, "whole_file": True, "held": True} for spec in phase]
        for phase in built
    ]


#: The frames that each of the two windows keeps of the 1,500 of 120 s.
WINDOW_PARTS = {
    "window-head": {"first": 0, "end": 700},
    "window-tail": {"first": 700, "end": 1_500},
}

#: A 300 s and a 600 s file, also transcribed outside the engine.
ALONE = ("long-300-0", "full-600-0")


def steps(sizes: Sequence[int]) -> list[list[list[int]]]:
    """The encoder batches, ``[bucket, files]``, of each step of a held phase of
    files of ``sizes`` samples: core takes files in order while their
    placeholders fit the step."""
    from vllm_parakeet_unified.whole_file_config import (
        encoder_batches,
        physical_frames,
    )

    taken: list[list[int]] = [[]]
    room = STEP_TOKENS
    for samples in sizes:
        frames = physical_frames(samples)
        if frames > room:
            taken.append([])
            room = STEP_TOKENS
        taken[-1].append(samples)
        room -= frames
    return [
        [[bucket, len(files)] for bucket, files in encoder_batches(step)]
        for step in taken
    ]


def same_audio(files: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    """The names of the files that have the same audio and return all of its
    labels, where more than one does."""
    groups: dict[tuple, list[str]] = {}
    for spec in files:
        if "samples" in spec and "extra_args" not in spec:
            key = (tuple(spec["audio"]), spec["start"], spec["samples"])
            groups.setdefault(key, []).append(spec["id"])
    return [names for names in groups.values() if len(names) > 1]


# ------------------------------------------------------------- transcripts


def edits(got: Sequence[Any], want: Sequence[Any]) -> int:
    """The Levenshtein distance of two sequences of labels or of words."""
    if list(got) == list(want):
        return 0
    row = list(range(len(want) + 1))
    for i, label in enumerate(got, start=1):
        above, row[0] = row[0], i
        for j, other in enumerate(want, start=1):
            above, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, above + (label != other)),
            )
    return row[-1]


def differences(
    got: Mapping[str, Sequence[int]], want: Mapping[str, Sequence[int]]
) -> dict[str, list[dict[str, Any]]]:
    """Where each file of ``want`` that differs does so: the first label's
    position in ``want``, the labels on both sides and the three before them. A
    near tie that returns with its clip has the same labels each time."""
    found = {}
    for name, labels in want.items():
        other = list(got.get(name, ()))
        if other != list(labels):
            changes = SequenceMatcher(None, labels, other, autojunk=False)
            found[name] = [
                {
                    "at": i,
                    "after": list(labels[max(i - 3, 0) : i]),
                    "want": list(labels[i:j]),
                    "got": other[k:m],
                }
                for change, i, j, k, m in changes.get_opcodes()
                if change != "equal"
            ]
    return found


def transcript_problems(
    got: Mapping[str, Sequence[int]],
    want: Mapping[str, Sequence[int]],
    *,
    changed_per_thousand: float | None = None,
    exact: bool = False,
    decode: Callable[[Sequence[int]], str] | None = None,
) -> list[str]:
    """``want``'s files in ``got``: each has a transcript, each is within its own
    allowance, and all are within ``changed_per_thousand`` if given. ``exact``
    allows no difference. With ``decode``, the tokenizer, each file's allowance
    is for its words, its marks may change within :func:`mark_allowance`, and no
    two marks may follow each other that do not in the reference. It has no
    meaning together with ``exact``."""
    if exact and decode is not None:
        raise ValueError("exact compares labels, decode words")
    problems, changed = [], 0
    for name, labels in want.items():
        if not labels:
            problems.append(f"{name}: the reference has no label")
        elif not got.get(name):
            problems.append(f"{name}: no transcript, the reference has {len(labels)}")
        else:
            count = edits(got[name], labels)
            changed += count
            allowed = 0 if exact else allowance(len(labels))
            if decode is not None:
                text, reference = decode(got[name]), decode(labels)
                words = plain_words(reference)
                wrong = edits(plain_words(text), words)
                if wrong > allowance(len(words)):
                    problems.append(
                        f"{name}: {wrong} of {len(words)} words differ, more than "
                        f"{allowance(len(words))}"
                    )
                run = longest_mark_run(text)
                if run > max(longest_mark_run(reference), 1):
                    problems.append(f"{name}: {run} marks follow each other")
                allowed = mark_allowance(len(labels), len(words))
            if count > allowed:
                problems.append(
                    f"{name}: {count} of {len(labels)} labels differ, more than "
                    f"{allowed}"
                )
    total = sum(map(len, want.values()))
    if (
        changed_per_thousand is not None
        and 1000 * changed > changed_per_thousand * total
    ):
        problems.append(
            f"{changed} of {total} labels differ, more than "
            f"{changed_per_thousand} in 1,000"
        )
    return problems


def batch_size_references(
    got: Mapping[str, Sequence[int]], groups: Sequence[Sequence[str]]
) -> dict[str, Sequence[int]]:
    """For :func:`transcript_problems`: the labels of each group's first file as
    the reference of the others, which have the same audio in other batches.
    Another batch size rounds the encoder's output differently, so each file has
    its allowance. :func:`encoder_problems` bounds the output itself."""
    return {name: got[first] for first, *others in groups for name in others}


def joined_windows(got: Mapping[str, Sequence[int]]) -> dict[str, list[int]]:
    """The labels of the two windows end to end, which are those of the ordinary
    request in the same step."""
    parts = [label for name in WINDOW_PARTS for label in got[f"{name}-0"]]
    return {"window-whole-0": parts}


# ----------------------------------------------------------------- worker


def step_problems(
    report: Mapping[str, Any], expected: Sequence[Sequence[Sequence[int]]]
) -> list[str]:
    """Every step ran the encoder batches its phase implies: each bucket, the
    batch of 65 files of 30 s, four files of 300 s and three steps' worth of
    600 s files among them."""
    got = [step["batches"] for step in report["steps"]]
    want = [[list(batch) for batch in step] for step in expected]
    if got == want:
        return []
    return [f"the steps ran the encoder batches {got}, not {want}"]


def compile_problems(report: Mapping[str, Any], arm: Arm) -> list[str]:
    """The arm that runs, and each encoder frame compiled once. A later
    compilation raises and fails its files."""
    from vllm_parakeet_unified.graphs import ARM_COMPILED, SERVING_CAPTURE
    from vllm_parakeet_unified.whole_file_config import BUCKETS, max_batch_rows

    want: dict[str, Any] = {
        "encoder_dtype": f"torch.{arm.encoder_dtype}",
        "arm": None,
        "captured": None,
        "frames": {},
    }
    if not arm.enforce_eager:
        want["arm"], want["captured"] = ARM_COMPILED, SERVING_CAPTURE
        want["frames"] = {
            str(b): ["singleton", "dynamic"][: min(max_batch_rows(b), 2)]
            for b in BUCKETS
        }
    problems = [
        f"{key} is {report[key]!r}, not {value!r}"
        for key, value in want.items()
        if report[key] != value
    ]
    if report["tf32"] != {"NVIDIA_TF32_OVERRIDE": "0", "matmul_allow_tf32": False}:
        problems.append(f"TF32 is not off: {report['tf32']}")
    return problems


def decoder_problems(report: Mapping[str, Any], arm: Arm) -> list[str]:
    """The captured decoder's result of every step equals the eager decoder's on
    the same encoder output, bit for bit. So does the graph of a PyTorch without
    a WHILE node. PyTorch 2.14 and later run the WHILE node."""
    if arm.enforce_eager:
        return []
    problems = []
    release = re.match(r"(\d+)\.(\d+)", report["torch"])
    assert release is not None, report["torch"]
    loops = tuple(map(int, release.groups())) >= (2, 14)
    if report["repeated_on_the_device"] is not loops:
        problems.append(
            f"PyTorch {report['torch']} and a decoder graph whose repetition on "
            f"the device is {report['repeated_on_the_device']}"
        )
    decoder = report["decoder"] or {}
    if decoder.get("steps") != len(report["steps"]):
        problems.append(
            f"{decoder.get('steps')} of {len(report['steps'])} steps were compared "
            "with the eager decoder"
        )
    if not decoder.get("slice_trips"):
        problems.append("the graph of a fixed number of trips did not run")
    for graph in ("served", "slice"):
        problems += [
            f"step {step}: the {graph} graph's {name} differs from the eager decoder"
            for step, name in decoder.get(graph, ())
        ]
    return problems


def encoder_problems(report: Mapping[str, Any], arm: Arm) -> list[str]:
    """At each length, one file's encoder output in the largest batch, alone and
    from the eager encoder without padding is the same up to rounding. This
    tells rounding, which may change a label, from a padding or batching error."""
    from vllm_parakeet_unified.whole_file_config import BUCKETS

    largest: dict[int, int] = {}
    for step in report["steps"]:
        for bucket, rows in step["batches"]:
            largest[bucket] = max(rows, largest.get(bucket, 0))
    records = {record["bucket"]: record for record in report["encoder"]}
    problems = []
    for bucket in BUCKETS:
        record = records.get(bucket, {})
        if record.get("rows") != largest.get(bucket):
            problems.append(f"no file of the largest batch at {bucket} was compared")
        for pair in ("batch and alone", "batch and unpadded", "alone and unpadded"):
            if pair not in record:
                problems.append(f"{pair} at {bucket} were not compared")
                continue
            bounds = {"worst": WORST_FRAME, arm.encoder_measure: arm.encoder_bound}
            for measure, bound in bounds.items():
                value = record[pair][measure]
                # Not a number fails too: it is always the worst frame.
                if not value <= bound:
                    problems.append(
                        f"{pair} at {bucket}: the {measure} frame differs by "
                        f"{value:.2e}, more than {bound:.0e}: {record[pair]}"
                    )
    return problems


#: Memory the driver may give out after core's profile, for the code of kernels
#: that run for the first time.
DRIVER_SLACK = 256 << 20


def memory_problems(report: Mapping[str, Any], arm: Arm) -> list[str]:
    """Core charged every step at the start.

    Core's activation charge is the allocator's peak during its profile above
    what stayed allocated. Each step's peak above the idle engine is at most
    that. Where core also charged the graph (or there is none), the idle engine
    and the largest step together stay within everything it charged, the
    weights, buffers and compiled code included. Memory that something other than
    PyTorch takes during the steps counts too, in every arm."""
    core = report["core"]
    activation = core["peak_activation_memory"] - core["cudagraph_memory_estimate"]
    peaks = [step["peak_bytes"] for step in report["steps"]]
    if activation <= 0 or not peaks or not all(peaks):
        return [f"no figures to compare: core charged {activation}, peaks {peaks}"]
    problems = [
        f"step {n} used {peak} bytes, more than the {activation} core charged"
        for n, peak in enumerate(peaks)
        if peak > activation
    ]
    if arm.estimates_graphs and core["cudagraph_memory_estimate"] <= 0:
        problems.append("core did not charge the decoder's graph")
    outside = max(step["outside_bytes"] for step in report["steps"])
    if outside > DRIVER_SLACK:
        problems.append(
            f"{outside} bytes were taken outside PyTorch after the start, more than "
            f"{DRIVER_SLACK}"
        )
    if arm.estimates_graphs or arm.enforce_eager:
        used = report["idle_bytes"] + max(peaks) + max(outside, 0)
        charged = core["total_consumed"] + core["peak_activation_memory"]
        if used > charged + DRIVER_SLACK:
            problems.append(
                f"the engine and its largest step use {used} bytes, more than the "
                f"{charged} core charged and {DRIVER_SLACK}"
            )
    return problems
