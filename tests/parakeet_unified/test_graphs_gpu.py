# SPDX-License-Identifier: Apache-2.0
"""OR-9c/9e: the graphed runner on CUDA.

One engine in a child process per arm (``compiled-graphed``, the default, and
``eager-graphed``), core's graph capture on (not ``--enforce-eager``), TF32
off. The streams of ``test_serving_gpu`` (three clips at two geometries
together, each alone, four full-window streams, one realtime stream) must give
the references' labels, as the eager runner does. The worker's report then
shows the cells captured are the cells expected, that steps replayed them,
and that no step ran eagerly or at an uncaptured geometry. OR-9f starts an engine
of four rows and then one of 128 on the same compile cache. OR-17 runs speech
at every captured size of a 128-row engine whose encoder is float16. OR-9e is the
engine of OR-9c under the configuration where core sizes the KV cache from the memory
left after the captures (extensible KV cache off, no fixed KV-cache bytes,
graph memory estimated by core).

The step recorder of ``test_serving_gpu`` wraps ``batched.stage`` with host
reads, which a capture cannot contain, so this test reads only the runner's
own dispatch records. Needs CUDA, ``PARAKEET_UNIFIED_CKPT`` and
``PARAKEET_UNIFIED_FRAMES``. Not a performance figure."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.gpu, pytest.mark.engine]

CKPT = os.environ.get("PARAKEET_UNIFIED_CKPT")
FRAMES = os.environ.get("PARAKEET_UNIFIED_FRAMES")
SIZE_REFERENCE = os.environ.get("PARAKEET_UNIFIED_SIZE_REFERENCE")
GEOMETRIES = ("70_7_7", "70_13_13")
#: Another admitted geometry with the default's chunk: the failure stream's
#: second call names it, the host takes it and the device's stamp check fails it.
CHANGED = "70_7_13"


def geometry_indexes() -> list[int]:
    from vllm_parakeet_unified.serving_config import (
        GEOMETRY_TABLE,
    )

    return [
        GEOMETRY_TABLE.index(tuple(int(v) for v in name.split("_")))
        for name in (*GEOMETRIES, CHANGED)
    ]


def narrow_index() -> int:
    """A geometry that ``geometry_indexes`` does not capture."""
    from vllm_parakeet_unified.serving_config import (
        GEOMETRY_TABLE,
    )

    index = GEOMETRY_TABLE.index((70, 1, 1))
    assert index not in geometry_indexes()
    return index


def settings(model_dir: Path, arm: str | None, *, measured: bool) -> dict:
    from parakeet_unified.test_serving_gpu import settings as eager_settings

    config = eager_settings(model_dir)
    config["enforce_eager"] = False
    overrides = {"captured_geometries": geometry_indexes()}
    if arm is not None:
        overrides["parakeet_execution_arm"] = arm
    config["hf_overrides"] = overrides
    if measured:
        # OR-9e: core charges the graphs to a profiled budget: the extensible
        # KV cache off and no fixed KV-cache bytes, so that core runs its
        # graph-memory estimate (a profiling capture) and sizes the KV cache
        # from the budget left after it
        config["enable_extensible_kv_cache"] = False
        config.pop("kv_cache_memory_bytes", None)
        config["gpu_memory_utilization"] = 0.5
    return config


def request(model_dir: Path, clips: list[dict], arm: str | None, measured: bool):
    from parakeet_unified.test_serving_gpu import request as eager_request

    built = eager_request(model_dir, clips)
    built["settings"] = settings(model_dir, arm, measured=measured)
    default, _, changed = geometry_indexes()
    narrow = narrow_index()
    # OR-9c: three streams at the captured default geometry, so that a
    # three-row group replays the cell above it
    three = [
        {"id": f"three{n}-{c['id']}", "audio": c["path"], "geometry": default}
        for n, c in enumerate(clips)
    ]
    # OR-9c: the failure stream beside two streams whose tokens stay unchanged
    failure = [
        {
            "id": "fail",
            "audio": clips[0]["path"],
            "geometry": default,
            "failure": {"changed_call": 2, "geometry": changed, "calls": 3},
        },
        *[
            {"id": f"tok{n}-{c['id']}", "audio": c["path"], "geometry": default}
            for n, c in enumerate(clips[1:])
        ],
    ]
    # OR-9c: a stream at a geometry that is not captured runs its group eagerly
    uncaptured = [
        {"id": f"uncap-{clips[0]['id']}", "audio": clips[0]["path"], "geometry": narrow}
    ]
    built["streams"] = [*built["streams"], three, failure, uncaptured]
    built["reads"] = [
        "parakeet_record_graph_history",
        "parakeet_block_zero_snapshot",
    ]
    built["after_reads"] = [
        "parakeet_graph_report",
        "parakeet_graph_history",
        "parakeet_block_zero_check",
        "parakeet_graph_replay_check",
        "parakeet_estimate",
    ]
    # OR-9d: the opted-in scratch streams carry a real speech excerpt, which a
    # trained model emits labels for
    env = {"NVIDIA_TF32_OVERRIDE": "0", "PARAKEET_REPLAY_SPEECH": clips[0]["path"]}
    if measured:
        env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "1"
    built["env"] = env
    return built


def expected_sizes() -> tuple[int, ...]:
    """The capture sizes the engine's configuration implies (four rows)."""
    from vllm_nemotron_asr_streaming import capture_sizes

    from vllm_parakeet_unified.serving_config import (
        ParakeetUnifiedServingConfig,
    )

    config = ParakeetUnifiedServingConfig()
    sizes = capture_sizes.encoder_capture_sizes(4, capture_sizes.served_mode(config))
    assert sizes == (1, 2, 4), sizes  # three real rows replay at size 4
    return sizes


def check_report(report: dict, arm: str | None) -> None:
    assert report["arm"] == (arm or "compiled-graphed")
    assert report["captured"] == geometry_indexes()
    from support import parakeet_graph_checks as checks

    assert checks.evaluate_dispatch(report, expected_sizes()) == []


def run(tmp_path, arm: str | None, measured: bool) -> None:
    from parakeet_unified.test_serving_gpu import (
        clips_and_references,
    )
    from support.engine_child import run_engine

    from vllm_parakeet_unified.convert import convert

    model_dir = convert(CKPT, tmp_path / "converted")
    clips, references = clips_and_references()
    evidence = Path(os.environ.get("PARAKEET_UNIFIED_EVIDENCE") or tmp_path)
    reply = run_engine(
        evidence / f"engine-{arm}-{measured}", request(model_dir, clips, arm, measured)
    )
    (evidence / f"reply-{arm}-{measured}.json").write_text(json.dumps(reply, indent=1))
    assert reply["ok"], reply.get("error")
    built = request(model_dir, clips, arm, measured)
    check_inventory(built, reply)
    check_streams(reply, model_dir, clips, references)
    check_realtime(reply, model_dir, clips, references)
    (report,) = reply["reads"]["parakeet_graph_report"]
    check_report(report, arm)
    check_failure_stream(reply)
    (replay,) = reply["reads"]["parakeet_graph_replay_check"]
    assert replay["ok"], replay["problems"]
    assert replay["observed"]["arm"] == report["arm"]
    # the opted-in rows emitted labels with nonzero confidence, so the
    # confidence column was compared on real values on both sides
    assert replay["observed"]["opted_labels"] > 0, replay["observed"]
    assert replay["observed"]["confidence_abs_max"] > 0.0, replay["observed"]
    # block 0 of every serving pool is what it was before the streams
    (zero,) = reply["reads"]["parakeet_block_zero_check"]
    assert zero["snapshot"] and zero["pools"] and zero["changed"] == [], zero
    if measured:
        from support import parakeet_graph_checks as checks

        (history,) = reply["reads"]["parakeet_graph_history"]
        problems = checks.evaluate_memory(
            report, history, reply["reads"]["parakeet_estimate"][0]
        )
        assert problems == [], (problems, report["memory"])


def check_failure_stream(reply: dict) -> None:
    """OR-9c: call 2 has the geometry status, call 3 the failed-stream status,
    and call 3 directly follows call 2 on the other ring slot (the driver sent
    the stream up to three times to show it)."""
    sequence = reply["reads"]["failure_sequence"]
    assert not sequence["problems"], sequence
    assert sequence["shown"], sequence
    assert len(sequence["attempts"]) <= 3


def check_inventory(built: dict, reply: dict) -> None:
    """Every stream of the request has a result: a missing stream cannot pass
    by not being compared."""
    expected = {spec["id"] for phase in built["streams"] for spec in phase}
    got = set(reply["reads"]["streams"])
    assert expected <= got, sorted(expected - got)


def check_realtime(reply: dict, model_dir: Path, clips: list[dict], references: dict):
    """OR-15's realtime check: the default geometry, live framing; the token
    IDs equal the reference's labels and the text its detokenization."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    labels = [
        label
        for call in references[(clips[0]["id"], GEOMETRIES[0])]["calls"]
        for label in call["labels"]
    ]
    realtime = reply["reads"]["streams"]["realtime"]
    # live framing equals file framing unless the clip ends on a call boundary
    import soundfile

    length = soundfile.info(clips[0]["path"]).frames
    first, chunk = (7 + 7) * 1280, 7 * 1280
    assert length > first and (length - first) % chunk != 0, length
    assert realtime["finish_reason"] == "stop", realtime
    assert realtime["token_ids"] == labels
    assert " ".join(realtime["text"].split()) == " ".join(
        tokenizer.decode(labels).split()
    )


def check_streams(reply: dict, model_dir: Path, clips: list[dict], references: dict):
    """The label equality of ``test_serving_gpu.check``, without its step
    recorder's reads."""
    streams = reply["reads"]["streams"]
    for stream_id, result in streams.items():
        if stream_id == "realtime" or stream_id.startswith(("mem", "uncap")):
            assert result["finish_reason"] == "stop", (stream_id, result)
            continue
        if stream_id.startswith("fail"):
            continue  # judged by check_failure_stream
        if stream_id.startswith(("three", "tok")):
            name, clip_id = GEOMETRIES[0], stream_id.split("-", 1)[1]
            expected = [c["labels"] for c in references[(clip_id, name)]["calls"]]
            assert [ids for ids, _ in result["reports"]] == expected, stream_id
            assert result["finish_reason"] == "stop", (stream_id, result)
            continue
        if stream_id.startswith("alone-"):
            _, name, clip_id = stream_id.split("-", 2)
        elif stream_id.startswith("wide"):
            name, clip_id = GEOMETRIES[1], stream_id.split("-", 1)[1]
        else:
            clip_id = stream_id[len("together-") :]
            position = [c["id"] for c in clips].index(clip_id)
            name = (GEOMETRIES[0], GEOMETRIES[1], GEOMETRIES[0])[position]
        expected = [call["labels"] for call in references[(clip_id, name)]["calls"]]
        served = [ids for ids, _ in result["reports"]]
        assert served == expected, stream_id
        assert result["finish_reason"] == "stop", (stream_id, result)
        assert result["terminal"] == [], stream_id


def needs(test):
    """Skip without CUDA, the checkpoint or the references."""
    test = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")(test)
    return pytest.mark.skipif(
        not (CKPT and FRAMES), reason="needs the checkpoint and refs"
    )(test)


@needs
@pytest.mark.parametrize("arm", [None, "eager-graphed"])
def test_graphed_streams_equal_the_references(tmp_path, arm):
    run(tmp_path, arm, measured=False)


@needs
def test_a_server_of_128_rows_starts_after_one_of_four(tmp_path):
    """OR-9f: Inductor's cache on disk outlives a server, and an entry of the
    four-row engine must not bind the 128-row one."""
    from parakeet_unified.test_serving_gpu import (
        clips_and_references,
    )
    from parakeet_unified.test_serving_gpu import request as eager_request
    from support.engine_child import run_engine

    from vllm_parakeet_unified.convert import convert

    model_dir = convert(CKPT, tmp_path / "converted")
    clips, references = clips_and_references()
    evidence = Path(os.environ.get("PARAKEET_UNIFIED_EVIDENCE") or tmp_path)
    cache = tmp_path / "inductor"
    for rows in (4, 128):
        built = eager_request(model_dir, clips)
        built["settings"].update(
            enforce_eager=False, max_num_seqs=rows, gpu_memory_utilization=0.9
        )
        built["env"].update(
            TORCHINDUCTOR_CACHE_DIR=str(cache),
            TORCHINDUCTOR_FX_GRAPH_CACHE="1",
            TORCHINDUCTOR_AUTOGRAD_CACHE="1",
        )
        built["reads"], built["after_reads"] = [], ["parakeet_graph_report"]
        reply = run_engine(evidence / f"engine-rows-{rows}", built)
        assert reply["ok"], (rows, reply.get("error"))
        check_inventory(built, reply)
        check_streams(reply, model_dir, clips, references)
        (report,) = reply["reads"]["parakeet_graph_report"]
        assert report["arm"] == "compiled-graphed"
        assert report["sizes"]["rows"] == rows
        assert cache.is_dir() and any(cache.iterdir())


def size_request(model_dir: Path, rows: int) -> dict:
    """OR-17: one float16 engine that runs only the check on its worker."""
    from parakeet_unified.test_serving_gpu import settings as eager_settings

    # half the GPU's memory is left for the check's own graphs and pools
    config = eager_settings(model_dir)
    config.update(
        enforce_eager=False,
        max_num_seqs=rows,
        hf_overrides={"experimental_encoder_compute_dtype": "float16"},
    )
    return {
        "mode": "async",
        "settings": config,
        "env": {
            "NVIDIA_TF32_OVERRIDE": "0",
            "PARAKEET_UNIFIED_SIZE_REFERENCE": str(SIZE_REFERENCE),
        },
        "reads": [],
        "streams": [],
        "after_reads": ["parakeet_graph_report", "parakeet_size_check"],
    }


def check_sizes(reply: dict, rows: int) -> None:
    from support.parakeet_size_check import evaluate_sizes
    from vllm_nemotron_asr_streaming import capture_sizes

    (report,) = reply["reads"]["parakeet_graph_report"]
    assert report["arm"] == "compiled-graphed"
    assert report["cells"] == report["expected_cells"]
    assert report["sizes"]["rows"] == rows
    (result,) = reply["reads"]["parakeet_size_check"]
    for numerics in (report["sizes"], result["numerics"]):
        assert numerics["encoder_dtype"] == "float16"
        assert numerics["fp16_reductions"] is False
    sizes = capture_sizes.encoder_capture_sizes(rows, "vllm")
    assert evaluate_sizes(result, sizes) == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.skipif(
    not (CKPT and SIZE_REFERENCE), reason="needs the checkpoint and size reference"
)
def test_fp16_encoder_at_every_captured_size(tmp_path):
    """OR-17."""
    from support.engine_child import run_engine
    from support.parakeet_size_check import summary

    from vllm_parakeet_unified.convert import convert

    model_dir = convert(CKPT, tmp_path / "converted")
    evidence = Path(os.environ.get("PARAKEET_UNIFIED_EVIDENCE") or tmp_path)
    reply = run_engine(evidence / "engine-fp16-sizes", size_request(model_dir, 128))
    (evidence / "reply-fp16-sizes.json").write_text(json.dumps(reply, indent=1))
    assert reply["ok"], reply.get("error")
    differing = summary(reply["reads"]["parakeet_size_check"][0])
    print("speech streams that differ, and that ran, by size:", json.dumps(differing))
    check_sizes(reply, 128)


@needs
def test_graphed_streams_with_measured_graph_memory(tmp_path):
    run(tmp_path, None, measured=True)
