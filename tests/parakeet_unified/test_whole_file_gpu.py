# SPDX-License-Identifier: Apache-2.0
"""OR-23: whole files served by the installed engine on CUDA.

One engine of 66 rows in a child process for each arm: ``--enforce-eager``, the
default (compiled encoders and the decoder's captured graph) and the default
with the float16 encoder. Each serves the same files, in steps the test fixes:
every clip of the saved NeMo offline references, and files of 7 to 600 s in
batches of different sizes, the fullest batch among them
(``support.whole_file_checks`` holds the files, the gates and the tolerances).

* The clips equal NeMo's transcripts, and the longer files the eager arm's.
* A 300 s and a 600 s file equal the offline model's, one file at a time,
  outside the engine and without padding.
* One file at each length has the same encoder output in the largest batch, alone
  and without padding, up to rounding, and files with the same audio the same
  transcript in every batch, up to near ties.
* In the float16 arm a file longer than a clip is held to its words, and its
  capitals and punctuation marks to a total over all files: one near tie can
  change them over a long stretch.
* Two windows of a file, which keep a part of its labels each, return together
  what an ordinary request in the same step returns.
* Each step's captured decoder equals the eager decoder on the same frames.
* Each step's memory is within what core charged at the start.

Needs CUDA, ``PARAKEET_UNIFIED_CKPT``, ``PARAKEET_UNIFIED_CLIPS`` and
``PARAKEET_UNIFIED_REF`` (as ``test_offline_parity``). With
``PARAKEET_UNIFIED_EVIDENCE`` set, each engine's request, reply and log and the
label differences are written to that directory. ``PARAKEET_UNIFIED_ENGINE_SECONDS``
(3600) bounds each engine, whose start compiles 13 encoder frames. Not a
performance figure."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from support import whole_file_checks as checks  # noqa: E402
from support.whole_file_checks import ARMS  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.engine]

CKPT = os.environ.get("PARAKEET_UNIFIED_CKPT")
CLIPS = os.environ.get("PARAKEET_UNIFIED_CLIPS")
REF = os.environ.get("PARAKEET_UNIFIED_REF")
ENGINE_SECONDS = float(os.environ.get("PARAKEET_UNIFIED_ENGINE_SECONDS") or 3600)

needs = pytest.mark.skipif(
    not (torch.cuda.is_available() and CKPT and CLIPS and REF),
    reason="needs CUDA, PARAKEET_UNIFIED_CKPT, _CLIPS and _REF",
)


def clips() -> list[dict]:
    """The manifest's clips, each at its file in this machine's directory."""
    listed = json.loads((Path(CLIPS) / "manifest.json").read_text())["clips"]
    return [
        {"id": c["id"], "audio": str(Path(CLIPS) / f"{c['id']}.wav")} for c in listed
    ]


def files() -> list[dict]:
    return [spec for phase in checks.phases(clips()) for spec in phase]


def request(model_dir: Path, arm: str) -> dict:
    env = {"NVIDIA_TF32_OVERRIDE": "0"}
    if ARMS[arm].estimates_graphs:
        env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "1"
    return {
        "mode": "async",
        "settings": checks.settings(model_dir, arm),
        "env": env,
        "reads": ["whole_file_record_steps"],
        "streams": checks.phases(clips()),
        "after_reads": ["whole_file_report"],
    }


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
                evidence / f"whole-file-{arm}",
                request(model_dir, arm),
                timeout=ENGINE_SECONDS,
            )
        reply = replies[arm]
        assert reply["ok"], reply.get("error")
        return reply

    run.evidence = evidence
    run.model_dir = model_dir
    return run


def labels(reply: dict) -> dict[str, list[int]]:
    return {n: r["token_ids"] for n, r in reply["reads"]["streams"].items()}


def label_words(model_dir: Path):
    """``checks.plain_words`` of a label sequence, by the served tokenizer."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    return lambda ids: checks.plain_words(tokenizer.decode(list(ids)))


def nemo() -> dict[str, list[int]]:
    """The references' token IDs, by file."""
    return {
        f"clip-{clip['id']}": [
            int(i)
            for i in torch.load(
                Path(REF) / f"{clip['id']}.pt", map_location="cpu", weights_only=True
            )["ids"]
        ]
        for clip in clips()
    }


@pytest.fixture(scope="module")
def offline():
    """``checks.ALONE`` by the float32 offline model in this process, one file
    at a time, at its own length and with the single-row decoder."""
    from support.served_clients import file_audio

    from vllm_parakeet_unified.compiled_encoder import disable_tf32
    from vllm_parakeet_unified.model import ParakeetUnifiedOffline

    disable_tf32()
    model = ParakeetUnifiedOffline.from_nemo(CKPT).cuda()
    wanted = {spec["id"]: spec for spec in files() if spec["id"] in checks.ALONE}
    with torch.device("cuda"):
        found = {
            name: model.transcribe(torch.from_numpy(file_audio(spec)).cuda()).ids
            for name, spec in wanted.items()
        }
    del model
    torch.cuda.empty_cache()
    return found


@needs
@pytest.mark.parametrize("arm", ARMS)
def test_every_file_equals_its_references(served, offline, arm):
    reply = served(arm)
    streams = reply["reads"]["streams"]
    assert set(streams) == {spec["id"] for spec in files()}
    assert {r["finish_reason"] for r in streams.values()} == {"stop"}
    got = labels(reply)
    references = {
        "nemo": nemo(),
        # Another padding gives the encoder's matrix products other shapes, so its
        # output is equal up to rounding, not bit for bit.
        "offline": offline,
        "batch sizes": checks.batch_size_references(got, checks.same_audio(files())),
        "windows": checks.joined_windows(got),
    }
    tolerance: dict[str, dict] = {
        # The clips are too few for a figure in 1,000. "eager" counts them too.
        "nemo": {"exact": ARMS[arm].encoder_dtype == "float32"},
    }
    if arm != "eager":
        references["eager"] = labels(served("eager"))
        tolerance["eager"] = {"changed_per_thousand": checks.CHANGED_PER_THOUSAND}
    if ARMS[arm].encoder_dtype == "float16":
        # A near tie can change the marks of a long stretch (``plain_words``).
        # "eager" holds every file, so its total bounds the marks of them all.
        words = label_words(served.model_dir)
        for name in references.keys() - {"nemo"}:
            tolerance.setdefault(name, {})["words"] = words
    problems = {
        name: checks.transcript_problems(got, want, **tolerance.get(name, {}))
        for name, want in references.items()
    }
    changes = {name: checks.differences(got, w) for name, w in references.items()}
    (served.evidence / f"whole-file-{arm}-transcripts.json").write_text(
        json.dumps({"problems": problems, "differences": changes})
    )
    assert not any(problems.values()), problems


@needs
@pytest.mark.parametrize("arm", ARMS)
def test_every_step_was_charged_compiled_and_decoded_as_eager(served, arm):
    from support.served_clients import file_audio

    (report,) = served(arm)["reads"]["whole_file_report"]
    expected = [
        step
        for phase in checks.phases(clips())
        for step in checks.steps([len(file_audio(spec)) for spec in phase])
    ]
    problems = {
        "steps": checks.step_problems(report, expected),
        "compilation": checks.compile_problems(report, ARMS[arm]),
        "decoder": checks.decoder_problems(report, ARMS[arm]),
        "encoder": checks.encoder_problems(report, ARMS[arm]),
        "memory": checks.memory_problems(report, ARMS[arm]),
    }
    (served.evidence / f"whole-file-{arm}-steps.json").write_text(
        json.dumps(
            {
                "start_seconds": served(arm)["start_seconds"],
                "problems": problems,
                "report": report,
            }
        )
    )
    assert not any(problems.values()), problems
