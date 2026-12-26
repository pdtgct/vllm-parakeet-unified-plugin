# SPDX-License-Identifier: Apache-2.0
"""OR-23: whole files served by the installed engine on CUDA.

One engine of 66 rows in a child process for each arm: ``--enforce-eager``, the
default (compiled encoders and the decoder's captured graph) and the default
with the float16 encoder. Each serves the same files:

* every clip of the saved NeMo offline references, sent together,
* 7.44 s, 30 s and 54.4 s files together,
* a 600 s file, then 65 files of 30 s, the largest batch the memory profile
  runs, sent while the first is encoded,
* eight 600 s files, of which one step holds three.

The longer files are clips repeated to the length, so they have no NeMo
reference and are compared with the eager arm.

Needs CUDA, ``PARAKEET_UNIFIED_CKPT``, ``PARAKEET_UNIFIED_CLIPS`` and
``PARAKEET_UNIFIED_REF`` (as ``test_offline_parity``). With
``PARAKEET_UNIFIED_EVIDENCE`` set, each engine's request, reply and log and the
label differences are written to that directory. Not a performance figure."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.gpu, pytest.mark.engine]

CKPT = os.environ.get("PARAKEET_UNIFIED_CKPT")
CLIPS = os.environ.get("PARAKEET_UNIFIED_CLIPS")
REF = os.environ.get("PARAKEET_UNIFIED_REF")

ROWS = 66
RATE = 16_000
#: Each arm's ``enforce_eager``, encoder dtype and the most labels in a thousand
#: that differ from the eager arm. A label whose two best scores are nearly
#: equal can differ between two compilations of one encoder.
ARMS = {
    "eager": (True, "float32", 0),
    "compiled": (False, "float32", 2),
    "compiled-float16": (False, "float16", 10),
}


def settings(model_dir: Path, arm: str) -> dict:
    from vllm_parakeet_unified.identity import WHOLE_FILE_ARCHITECTURE

    enforce_eager, dtype, _ = ARMS[arm]
    overrides: dict = {"architectures": [WHOLE_FILE_ARCHITECTURE]}
    if dtype != "float32":
        overrides["experimental_encoder_compute_dtype"] = dtype
    return {
        "model": str(model_dir),
        "config_format": "parakeet_unified",
        "tokenizer_mode": "parakeet_unified",
        "dtype": "float32",
        "hf_overrides": overrides,
        "enforce_eager": enforce_eager,
        "async_scheduling": True,
        "enable_chunked_prefill": False,
        "enable_prefix_caching": False,
        "max_num_batched_tokens": 24_576,
        "max_model_len": 7_600,
        "max_num_seqs": ROWS,
        "num_gpu_blocks_override": ROWS + 1,
        "gpu_memory_utilization": 0.9,
        "worker_extension_cls": "support.whole_file_steps.WholeFileSteps",
    }


def clips() -> list[dict]:
    """The manifest's clips, each at its file in this machine's directory."""
    listed = json.loads((Path(CLIPS) / "manifest.json").read_text())["clips"]
    return [
        {"id": c["id"], "audio": str(Path(CLIPS) / f"{c['id']}.wav")} for c in listed
    ]


def phases(files: list[dict]) -> list[list[dict]]:
    from vllm_parakeet_unified.whole_file_config import MAX_SECONDS

    def cut(name: str, count: int, seconds: float, delay: float = 0) -> list[dict]:
        return [
            {
                "id": f"{name}-{n}",
                "audio": files[n % len(files)]["audio"],
                "samples": round(seconds * RATE),
                "delay": delay,
            }
            for n in range(count)
        ]

    built = [
        [{**clip, "id": f"clip-{clip['id']}"} for clip in files],
        [*cut("s7", 22, 7.44), *cut("s30", 11, 30), *cut("s54", 11, 54.4)],
        [*cut("first", 1, MAX_SECONDS), *cut("full", ROWS - 1, 30, delay=0.3)],
        cut("longest", 8, MAX_SECONDS),
    ]
    return [[{**spec, "whole_file": True} for spec in phase] for phase in built]


def request(model_dir: Path, arm: str, files: list[dict]) -> dict:
    return {
        "mode": "async",
        "settings": settings(model_dir, arm),
        "env": {"NVIDIA_TF32_OVERRIDE": "0"},
        "reads": ["whole_file_record_steps"],
        "streams": phases(files),
        "after_reads": ["whole_file_report"],
    }


def edits(got: list[int], want: list[int]) -> int:
    """The Levenshtein distance of two label sequences."""
    row = list(range(len(want) + 1))
    for i, label in enumerate(got, start=1):
        above, row[0] = row[0], i
        for j, other in enumerate(want, start=1):
            above, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, above + (label != other)),
            )
    return row[-1]


def differences(reply: dict, wanted: dict[str, list[int]]) -> dict[str, list[int]]:
    """``{file: [labels that differ, reference labels]}`` of the files that
    differ from ``wanted``."""
    got = reply["reads"]["streams"]
    found = {
        name: [edits(got[name]["token_ids"], labels), len(labels)]
        for name, labels in wanted.items()
    }
    return {name: counts for name, counts in found.items() if counts[0]}


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """``served(arm)`` runs an arm's engine once and returns its reply."""
    from support.engine_child import run_engine

    from vllm_parakeet_unified.convert import convert

    directory = tmp_path_factory.mktemp("whole-file")
    evidence = Path(os.environ.get("PARAKEET_UNIFIED_EVIDENCE") or directory)
    model_dir = convert(CKPT, directory / "converted")
    replies: dict[str, dict] = {}

    def run(arm: str) -> dict:
        if arm not in replies:
            replies[arm] = run_engine(
                evidence / f"whole-file-{arm}", request(model_dir, arm, clips())
            )
        reply = replies[arm]
        assert reply["ok"], reply.get("error")
        return reply

    run.evidence = evidence
    return run


needs = pytest.mark.skipif(
    not (torch.cuda.is_available() and CKPT and CLIPS and REF),
    reason="needs CUDA, PARAKEET_UNIFIED_CKPT, _CLIPS and _REF",
)


def write(served, name: str, value: object) -> None:
    (served.evidence / f"whole-file-{name}.json").write_text(json.dumps(value))


@needs
@pytest.mark.parametrize("arm", ARMS)
def test_every_file_equals_its_reference(served, arm):
    reply = served(arm)
    streams = reply["reads"]["streams"]
    assert set(streams) == {s["id"] for phase in phases(clips()) for s in phase}
    assert {r["finish_reason"] for r in streams.values()} == {"stop"}
    references = {
        f"clip-{clip['id']}": [
            int(i)
            for i in torch.load(
                Path(REF) / f"{clip['id']}.pt", map_location="cpu", weights_only=True
            )["ids"]
        ]
        for clip in clips()
    }
    against_nemo = differences(reply, references)
    eager = {
        name: result["token_ids"]
        for name, result in served("eager")["reads"]["streams"].items()
    }
    against_eager = differences(reply, eager)
    write(served, f"{arm}-differences", {"nemo": against_nemo, "eager": against_eager})
    assert all(eager.values())
    allowed = ARMS[arm][2]
    changed = sum(edited for edited, _ in against_eager.values())
    assert 1000 * changed <= allowed * sum(map(len, eager.values())), against_eager
    if ARMS[arm][1] == "float32":
        assert against_nemo == {}
    else:
        changed = sum(edited for edited, _ in against_nemo.values())
        assert 1000 * changed <= allowed * sum(map(len, references.values()))


@needs
@pytest.mark.parametrize("arm", ARMS)
def test_the_profile_covers_every_step_and_nothing_compiles_later(served, arm):
    from vllm_parakeet_unified.graphs import ARM_COMPILED, SERVING_CAPTURE
    from vllm_parakeet_unified.whole_file_config import BUCKETS, max_batch_rows

    reply = served(arm)
    (report,) = reply["reads"]["whole_file_report"]
    enforce_eager, dtype, _ = ARMS[arm]
    write(
        served,
        f"{arm}-start",
        {
            "start_seconds": reply["start_seconds"],
            "compile_seconds": report["compile_seconds"],
            "repeated_on_the_device": report["repeated_on_the_device"],
            "profile": report["profile"],
            "steps": report["steps"],
        },
    )
    assert report["encoder_dtype"] == f"torch.{dtype}"
    assert report["tf32"]["NVIDIA_TF32_OVERRIDE"] == "0"
    if enforce_eager:
        assert (report["arm"], report["captured"], report["frames"]) == (None, None, {})
    else:
        assert (report["arm"], report["captured"]) == (ARM_COMPILED, SERVING_CAPTURE)
        # Each frame compiled once. A later compilation raises and would have
        # failed its files.
        assert report["frames"] == {
            str(bucket): ["singleton", "dynamic"][: min(max_batch_rows(bucket), 2)]
            for bucket in BUCKETS
        }
    steps = report["steps"]
    assert sum(step["files"] for step in steps) == len(reply["reads"]["streams"])
    # The queued 600 s files run three a step, each encoded alone, and some batch
    # has at least half the frames of the profile's fullest.
    longest = [[b for b in step["batches"] if b[0] == BUCKETS[-1]] for step in steps]
    assert max(longest, key=len) == [[BUCKETS[-1], 1]] * 3
    frames = [bucket * rows for step in steps for bucket, rows in step["batches"]]
    fullest = max(p["bucket"] * p["rows"] for p in report["profile"])
    assert max(frames) >= fullest // 2, sorted(frames)[-3:]
    profile = max(p["peak_bytes"] for p in report["profile"])
    peaks = [step["peak_bytes"] for step in steps]
    assert 0 < max(peaks) <= profile, (max(peaks), profile)
