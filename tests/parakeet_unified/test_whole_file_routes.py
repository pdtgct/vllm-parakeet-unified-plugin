# SPDX-License-Identifier: Apache-2.0
"""The entries of the whole-file mode on the CPU (OR-22): core's
``POST /v1/audio/transcriptions``, the frontend's ``Recognize`` and its file
route.

``support.whole_file_server`` starts core's API server with the frontend as
``VLLM_PLUGINS`` loads it; core's task gate is not bypassed. The tests need the
frontend commit of ``pyproject.toml``'s ``test`` group, or a later one."""

from __future__ import annotations

import asyncio
import io
import json
import math
import os
import shlex
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("vllm_riva_frontend")
sf = pytest.importorskip("soundfile")

import grpc  # noqa: E402
from support import whole_file_engine as e  # noqa: E402
from support import whole_file_server as s  # noqa: E402
from vllm_nemotron_asr_streaming.session.errors import SessionRefused  # noqa: E402
from vllm_riva_frontend.lifecycle import RivaFrontendPlugin  # noqa: E402

from vllm_parakeet_unified import whole_file_config as W  # noqa: E402
from vllm_parakeet_unified import whole_file_session as session  # noqa: E402
from vllm_parakeet_unified.whole_file_serving import (  # noqa: E402
    ParakeetUnifiedWholeFileForRNNT as Model,
)
from vllm_parakeet_unified.whole_file_windows import windows  # noqa: E402

try:
    import vllm.entrypoints.openai.responses.protocol  # noqa: F401
except TypeError as error:  # Python 3.11.5's typing
    pytest.skip(f"core's API server does not import: {error}", allow_module_level=True)

pytestmark = pytest.mark.skipif(
    "transcription" not in RivaFrontendPlugin.required_tasks,
    reason="this vllm-riva-frontend serves no model without live streams",
)

PLUGINS = "parakeet_unified,riva_frontend"
CORE = "/v1/audio/transcriptions"
FRONTEND = f"{s.PREFIX}/audio/transcriptions"
SAMPLES = (16_000, 40_000, 90_000, 161_120, 12_345)


def _pcm(samples: int, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).standard_normal(samples) * 0.1
    return (noise.clip(-1, 1) * 32767).astype(np.int16)


def _wav(pcm: np.ndarray) -> bytes:
    out = io.BytesIO()
    sf.write(out, pcm, W.SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return out.getvalue()


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    return e.write_model_dir(tmp_path_factory.mktemp("whole-file"))


@pytest.fixture(scope="module")
def server(model_dir):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_PLUGINS", PLUGINS)
        # The engine core's process; a forked one inherits PyTorch's threads.
        patch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        options = {
            "max_concurrent_files": 3,
            "max_file_owners": 12,
            "long_file_min_free_bytes": 1,  # The test machine's disk may be full.
        }
        started = s.Server(model_dir, frontend=options)
        yield started
        started.close()


@pytest.fixture(scope="module")
def expected(model_dir, server):
    """The text of a file: its labels alone, through the server's tokenizer."""
    labels = e.reference(model_dir)
    tokenizer = server.engine.renderer.get_tokenizer()

    def text(pcm: np.ndarray) -> str:
        audio = pcm.astype(np.float32) / 32768.0
        return tokenizer.decode(labels(audio), skip_special_tokens=True).strip()

    return text


def _post(server, path: str, pcm: np.ndarray, **fields):
    return server.request(
        "POST",
        path,
        files={"file": ("a.wav", _wav(pcm), "audio/wav")},
        data={"model": s.MODEL, **fields},
    )


def _windows_alone(server, model_dir, audio: np.ndarray) -> list[str]:
    """The text of the kept labels of each window of a long file, each alone."""
    alone = e.reference(model_dir)
    tokenizer = server.engine.renderer.get_tokenizer()
    return [
        tokenizer.decode(
            alone(audio[w.start : w.stop], w.first, w.end), skip_special_tokens=True
        )
        for w in windows(audio)
    ]


def _assert_windows(text: str, alone: list[str]) -> None:
    """``text`` is the windows' texts in order, but for near ties.

    The engine encodes windows in batches, which changes the last digits of some
    CPUs' sums. Of the 66,000 decisions of the random model in a file of 1,050 s,
    a few are within 1e-5 of a tie. So at most two windows may differ, each in at
    most 1% of its labels, and the window after one of them must be exact."""
    words, at, changed = text.split(), 0, []
    assert text.strip() == " ".join(words)
    parts = [part.split() for part in alone]
    assert all(parts)
    for index, part in enumerate(parts):
        end, slack = at + len(part), len(part) // 100
        if words[at:end] != part:
            changed.append(index)
            if index + 1 == len(parts):
                end = len(words)
            else:
                after = parts[index + 1]
                near = sorted(
                    range(end - slack, end + slack + 1), key=lambda n: abs(n - end)
                )
                found = [n for n in near if words[n : n + len(after)] == after]
                assert found, f"windows {index} and {index + 1} differ"
                end = found[0]
            edits = _edits(words[at:end], part)
            assert edits <= slack, f"window {index} differs in {edits} labels"
        at = end
    assert at == len(words)
    assert len(changed) <= 2, f"windows {changed} differ"


def _edits(got: list[str], want: list[str]) -> int:
    """Labels inserted, lost or replaced between the first and the last change."""
    head = len(os.path.commonprefix([got, want]))
    got, want = got[head:][::-1], want[head:][::-1]
    tail = len(os.path.commonprefix([got, want]))
    return max(len(got), len(want)) - tail


def _new(part: list[str]) -> list[str]:
    return [*part[:40], "new", *part[41:]]


# @spec OR-24
@pytest.mark.parametrize(
    ("change", "accepted"),
    [
        (lambda w: w, True),
        (lambda w: [w[0], _new(w[1]), *w[2:]], True),
        (lambda w: [*w[:-1], w[-1][:40] + w[-1][41:]], True),
        (lambda w: [_new(p) if n in (0, 2) else p for n, p in enumerate(w)], True),
        (lambda w: [_new(p) if n in (0, 2, 4) else p for n, p in enumerate(w)], False),
        (lambda w: [w[0], _new(w[1]), _new(w[2]), *w[3:]], False),
        (lambda w: w[:-1], False),
        (lambda w: w[1:], False),
        (lambda w: [*w[:2], *w[3:]], False),
        (lambda w: [*w[:3], *w[2:]], False),
        (lambda w: [w[4], *w[1:4], w[0], *w[5:]], False),
        (lambda w: [*w[:2], w[4], *w[3:]], False),
        (lambda w: [[w[0][0]] * len(w[0]), *w[1:]], False),
        (lambda w: [*w[:-1], [w[-1][0]] * len(w[-1])], False),
        (lambda w: [part[:-1] for part in w], False),
        (lambda w: [part[1:] for part in w], False),
    ],
    ids=[
        "same",
        "one-label",
        "one-label-of-the-last",
        "two-windows",
        "three-windows",
        "two-in-a-row",
        "last-lost",
        "first-lost",
        "lost",
        "repeated",
        "swapped",
        "replaced",
        "first-constant",
        "last-constant",
        "ends-short",
        "starts-short",
    ],
)
def test_the_comparison_of_windows_finds_a_wrong_file(change, accepted):
    rng = np.random.default_rng(0)
    parts = [[f"x{n}" for n in rng.integers(0, 9, 900)] for _ in range(6)]
    text = " ".join(word for part in change(parts) for word in part)
    alone = [" ".join(part) for part in parts]
    if accepted:
        _assert_windows(text, alone)
    else:
        with pytest.raises(AssertionError):
            _assert_windows(text, alone)


def _recognize(server, pcm: np.ndarray, **fields):
    import riva.client.proto.riva_asr_pb2 as rasr
    import riva.client.proto.riva_asr_pb2_grpc as rasr_grpc
    from riva.client.proto.riva_audio_pb2 import AudioEncoding

    config = rasr.RecognitionConfig(
        encoding=AudioEncoding.LINEAR_PCM,
        sample_rate_hertz=W.SAMPLE_RATE,
        language_code="en-US",
        max_alternatives=1,
        audio_channel_count=1,
        **fields,
    )
    with grpc.insecure_channel(server.address) as channel:
        reply = rasr_grpc.RivaSpeechRecognitionStub(channel).Recognize(
            rasr.RecognizeRequest(config=config, audio=pcm.tobytes()), timeout=120
        )
    return "".join(r.alternatives[0].transcript for r in reply.results).strip()


# ------------------------------------------------------------------- start


# @spec OR-22
def test_the_server_starts_with_the_frontend(server):
    assert list(server.tasks) == ["transcription"]
    assert server.plugins == ["riva_frontend"]
    assert server.request("GET", "/ready").status_code == 200
    ready = server.request("GET", f"{s.PREFIX}/health/ready")
    assert ready.json()["status"] == "ready"


# @spec OR-22
def test_a_frontend_that_declares_the_realtime_task_only_is_skipped(monkeypatch):
    """Frontend releases up to v0.5.0rc2: core's gate leaves them out."""
    from vllm.plugins import load_endpoint_plugins

    monkeypatch.setenv("VLLM_PLUGINS", PLUGINS)
    names = [plugin.name for plugin in load_endpoint_plugins(("transcription",))]
    assert names == ["riva_frontend"]
    monkeypatch.setattr(RivaFrontendPlugin, "required_tasks", ("realtime",))
    assert load_endpoint_plugins(("transcription",)) == []


# @spec OR-22
def test_the_documented_command_is_accepted(model_dir):
    """The quick start's command, on the CPU, through core's parser and
    configuration and the frontend's own checks of its options."""
    from unittest import mock

    from vllm.config import DeviceConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm_riva_frontend import config as frontend

    page = Path(__file__).parents[2] / "docs" / "quickstart.md"
    (command,) = [
        block
        for block in page.read_text().split("```")
        if "vllm serve" in block and "ParakeetUnifiedWholeFileForRNNT" in block
    ]
    words = shlex.split(command.removeprefix("bash").replace("\\\n", ""))
    assert words[:3] == [f"VLLM_PLUGINS={PLUGINS}", "vllm", "serve"]
    args = s.parse_args(model_dir, *words[4:], "--enforce-eager")
    with mock.patch.object(DeviceConfig, "__post_init__", s._on_the_cpu):
        config = AsyncEngineArgs.from_cli_args(args).create_engine_config()
    scheduler = config.scheduler_config
    assert not scheduler.enable_chunked_prefill
    options = frontend.parse_config(config.additional_config)
    slots = config.cache_config.num_gpu_blocks_override - 1
    capacity = frontend.Capacity(slots=slots, active_limit=scheduler.max_num_seqs)
    assert frontend.derive_file_caps(options, capacity, True) == (64, 74, True)
    # The files, two groups of windows and two slots for core's route.
    assert scheduler.max_num_seqs == slots == 64 + math.prod(session.ALONE) + 2
    assert options.long_files


# ------------------------------------------------------------------- files


# @spec OR-22
@pytest.mark.parametrize("samples", SAMPLES)
def test_the_three_entries_return_the_file_s_transcript(server, expected, samples):
    pcm = _pcm(samples, seed=samples)
    text = expected(pcm)
    assert text
    core = _post(server, CORE, pcm)
    assert core.status_code == 200, core.text
    assert core.json()["text"].strip() == text
    frontend = _post(server, FRONTEND, pcm)
    assert frontend.status_code == 200, frontend.text
    assert frontend.json()["text"].strip() == text
    assert _recognize(server, pcm) == text


# @spec OR-22
def test_a_completion_limit_does_not_shorten_the_transcript(server, expected):
    """Core ignores a token limit for an input-driven stream."""
    pcm = _pcm(90_000, seed=3)
    reply = _post(server, CORE, pcm, max_completion_tokens="1")
    assert reply.status_code == 200, reply.text
    assert reply.json()["text"].strip() == expected(pcm)


# @spec OR-22
@pytest.mark.parametrize("path", [CORE, FRONTEND])
def test_an_event_stream_carries_the_whole_transcript(server, expected, path):
    pcm = _pcm(40_000, seed=4)
    reply = _post(server, path, pcm, stream="true")
    assert reply.status_code == 200, reply.text
    events = [
        json.loads(line[6:])
        for line in reply.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    parts = [
        choice["delta"].get("content") or ""
        for event in events
        for choice in event["choices"]
    ]
    assert "".join(parts).strip() == expected(pcm)


# @spec OR-22
def test_files_sent_at_once_keep_their_own_transcripts(server, expected):
    clips = [_pcm(8_000 + 3_000 * i, seed=20 + i) for i in range(9)]
    sends = [
        _recognize,
        lambda *a: _post(*a[:1], FRONTEND, a[1]).json()["text"].strip(),
    ]
    with ThreadPoolExecutor(len(clips)) as pool:
        texts = list(
            pool.map(lambda i: sends[i % 2](server, clips[i]), range(len(clips)))
        )
    assert texts == [expected(clip) for clip in clips]


# ---------------------------------------------------------------- refusals


# @spec OR-22
@pytest.mark.parametrize(
    "fields, words",
    [
        ({"language": "de"}, "language"),
        ({"prompt": "names"}, "prompt"),
        ({"hotwords": "names"}, "hotwords"),
        ({"response_format": "verbose_json"}, "verbose_json"),
        ({"vllm_xargs": '{"kept_frames": [0, 4]}'}, "kept_frames"),
        ({"vllm_xargs": '{"kept_frames": {"first": 0, "end": 4}}'}, "kept_frames"),
    ],
    ids=["language", "prompt", "hotwords", "timestamps", "cuts", "cuts-mapping"],
)
def test_core_s_route_refuses_what_the_model_lacks(server, fields, words):
    reply = _post(server, CORE, _pcm(16_000), **fields)
    assert reply.status_code == 400, reply.text
    assert words in reply.text


# @spec OR-22
def test_recognize_refuses_word_times(server):
    with pytest.raises(grpc.RpcError) as refused:
        _recognize(server, _pcm(16_000), enable_word_time_offsets=True)
    assert refused.value.code() is grpc.StatusCode.INVALID_ARGUMENT
    assert "enable_word_time_offsets" in refused.value.details()


# @spec OR-22
def test_core_s_route_refuses_a_file_above_the_limit(server):
    reply = _post(server, CORE, np.zeros(W.MAX_SAMPLES + 1_600, np.int16))
    assert reply.status_code == 400, reply.text
    assert _post(server, CORE, _pcm(16_000)).status_code == 200


# @spec OR-24
def test_the_frontend_s_route_takes_a_file_above_the_limit(server, model_dir):
    pcm = _pcm(W.MAX_SAMPLES + 1_600, seed=10)
    reply = _post(server, FRONTEND, pcm)
    assert reply.status_code == 200, reply.text
    audio = pcm.astype(np.float32) / 32768.0
    # Exact: no machine has shown a near tie in this file (_assert_windows).
    text = " ".join(_windows_alone(server, model_dir, audio))
    assert reply.json()["text"].strip() == text.strip() != ""


# @spec OR-22
def test_live_streams_are_refused_and_files_still_served(server, expected):
    import riva.client.proto.riva_asr_pb2 as rasr
    import riva.client.proto.riva_asr_pb2_grpc as rasr_grpc
    from riva.client.proto.riva_audio_pb2 import AudioEncoding

    config = rasr.StreamingRecognitionConfig(
        config=rasr.RecognitionConfig(
            encoding=AudioEncoding.LINEAR_PCM,
            sample_rate_hertz=W.SAMPLE_RATE,
            language_code="en-US",
        )
    )
    first = rasr.StreamingRecognizeRequest(streaming_config=config)
    with grpc.insecure_channel(server.address) as channel:
        stub = rasr_grpc.RivaSpeechRecognitionStub(channel)
        with pytest.raises(grpc.RpcError) as info:
            list(stub.StreamingRecognize(iter([first]), timeout=30))
    assert info.value.code() is grpc.StatusCode.UNIMPLEMENTED
    assert "live streams are not served" in info.value.details()

    sent = server.websocket(f"{s.PREFIX}/realtime?intent=transcription")
    assert [message["type"] for message in sent] == [
        "websocket.accept",
        "websocket.send",
        "websocket.close",
    ]
    assert json.loads(sent[1]["text"])["error"]["code"] == "unsupported_capability"
    # Core mounts its live route for the ``realtime`` task alone.
    assert server.websocket("/v1/realtime")[-1]["type"] == "websocket.close"

    pcm = _pcm(16_000, seed=5)
    assert _recognize(server, pcm) == expected(pcm)


# @spec OR-22
def test_the_session_factory_opens_no_live_stream(server):
    from vllm_nemotron_asr_streaming.session.errors import SessionRefused

    factory = _factory(server)
    assert factory.locales == {"en-US"}
    assert factory.default_locale == "en-US"
    assert getattr(factory, "supports_transcribe_file", False) is False
    with pytest.raises(SessionRefused, match="is not supported for this model"):
        server.run(factory.open(locale="en-US"))


def _factory(server):
    from vllm_parakeet_unified import create_session_factory

    return create_session_factory(server.engine, server.engine.model_config)


# @spec OR-24
def test_an_ordinary_file_of_every_route_is_recorded(server, monkeypatch):
    """The session factory reads the time in the same process. A refused file and
    a window of a long one do not count."""
    pcm = _pcm(16_000)
    for send in (
        lambda: _post(server, CORE, pcm).raise_for_status(),
        lambda: _post(server, FRONTEND, pcm).raise_for_status(),
        lambda: _recognize(server, pcm),
    ):
        monkeypatch.setattr(Model, "last_file_at", -math.inf)
        before = time.monotonic()
        send()
        assert before <= Model.last_file_at <= time.monotonic()
    monkeypatch.setattr(Model, "last_file_at", -math.inf)
    assert _post(server, CORE, pcm, language="de").status_code == 400
    audio = pcm.astype(np.float32) / 32768.0
    server.run(_factory(server).transcribe_file(audio, locale="en-US"))
    assert Model.last_file_at == -math.inf


# @spec OR-24
def test_a_long_file_is_transcribed_beside_short_ones(
    server, model_dir, expected, monkeypatch
):
    """Core's engine has four slots: it queues some of the eight windows of a
    group."""
    long = _pcm(1_050 * W.SAMPLE_RATE + 777, seed=8).astype(np.float32) / 32768.0
    short = _pcm(16_000, seed=9)
    factory = _factory(server)
    assert factory.supports_long_files
    monkeypatch.setattr(Model, "last_file_at", -math.inf)
    in_flight: list[int] = []

    def generate(prompt, params, name):
        in_flight.append(len(factory._requests))
        return server.engine.generate(prompt, params, name)

    factory._engine = SimpleNamespace(generate=generate, abort=server.engine.abort)

    async def both():
        call = asyncio.ensure_future(factory.transcribe_file(long, locale="en-US"))
        audio = short.astype(np.float32) / 32768.0
        done = await factory.transcribe_file(audio, locale="en-US")
        return done.text, (await call)

    text, done = server.run(both(), timeout=600)
    assert text.strip() == expected(short)
    assert len(list(windows(long))) == 11
    assert len(in_flight) == 11 + 1, "each window is sent once"
    assert max(in_flight) >= 8, "no window was queued"
    _assert_windows(done.text, _windows_alone(server, model_dir, long))
    assert done.processed_samples == len(long)


# @spec OR-24
def test_a_cancelled_long_file_leaves_the_engine_s_slots(server, expected, monkeypatch):
    factory = _factory(server)
    long = np.zeros(1_050 * W.SAMPLE_RATE, np.float32)
    monkeypatch.setattr(Model, "last_file_at", -math.inf)

    async def cancelled():
        call = asyncio.ensure_future(factory.transcribe_file(long, locale="en-US"))
        await asyncio.sleep(1)
        for _ in range(3):
            call.cancel()
            await asyncio.sleep(0)
        await asyncio.wait({call})
        assert call.cancelled() and not factory._requests
        assert await factory.drain(0) == []
        assert server.engine.output_processor.get_num_unfinished_requests() == 0
        # Every slot takes a file again.
        pcm = _pcm(16_000, seed=5)
        audio = pcm.astype(np.float32) / 32768.0
        calls = [factory.transcribe_file(audio, locale="en-US") for _ in range(4)]
        return pcm, await asyncio.gather(*calls)

    pcm, done = server.run(cancelled())
    assert {d.text.strip() for d in done} == {expected(pcm)}


# @spec OR-24
def test_an_abort_that_fails_reaches_drain(server, expected, monkeypatch):
    """Core's own cancellation path. The abort is sent here before it fails, so
    that the server of the other tests keeps its slots."""
    factory, abort = _factory(server), server.engine.abort
    failed = RuntimeError("the abort was not sent")

    async def fails(*args, **kwargs):
        await abort(*args, **kwargs)
        raise failed

    async def cancelled():
        long = np.zeros(1_050 * W.SAMPLE_RATE, np.float32)
        call = asyncio.ensure_future(factory.transcribe_file(long, locale="en-US"))
        await asyncio.sleep(1)
        monkeypatch.setattr(server.engine, "abort", fails)
        call.cancel()
        await asyncio.wait({call})
        monkeypatch.undo()
        assert call.cancelled()
        faults = await factory.drain(0)
        assert faults and set(faults) == {failed}
        with pytest.raises(SessionRefused) as refused:
            await factory.transcribe_file(long[:16_000], locale="en-US")
        assert refused.value.reason == "retirement_failed"

    server.run(cancelled())
    pcm = _pcm(16_000, seed=7)
    assert _recognize(server, pcm) == expected(pcm)


# @spec OR-22
def test_a_second_input_ends_the_request_in_an_error(server, expected):
    """A request is one file; the server serves the next one."""
    from vllm.engine.protocol import StreamingInput
    from vllm.exceptions import GenerationError
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    pcm = _pcm(16_000, seed=6)
    audio = pcm.astype(np.float32) / 32768.0
    params = SamplingParams(
        temperature=0, max_tokens=W.ROW_BOUND, output_kind=RequestOutputKind.DELTA
    )

    async def send(files: int, name: str) -> list[str | None]:
        async def inputs():
            for _ in range(files):
                yield StreamingInput(prompt=e.file_prompt(server.config, audio))

        outputs = server.engine.generate(inputs(), params, name)
        return [output.outputs[0].finish_reason async for output in outputs]

    assert "error" not in server.run(send(1, "one"))
    with pytest.raises(GenerationError, match="could not advance"):
        server.run(send(2, "two"))
    assert _recognize(server, pcm) == expected(pcm)


class HeldServer(s.Server):
    """A server whose engine holds its next step until ``release``."""

    def hold(self, flag: Path) -> None:
        """Start a request; the engine holds the step that runs it."""
        self._flag = flag
        flag.touch()
        self.running = asyncio.run_coroutine_threadsafe(self._run(), self._loop)
        self.wait_for("1 0")

    async def _run(self) -> str | None:
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        await self.engine.collective_rpc("hold_steps", args=(str(self._flag),))
        prompt = e.file_prompt(self.config, np.zeros(16_000, np.float32))
        params = SamplingParams(
            temperature=0, max_tokens=W.ROW_BOUND, output_kind=RequestOutputKind.DELTA
        )
        async for output in self.engine.generate(prompt, params, "running"):
            reason = output.outputs[0].finish_reason
        return reason

    def release(self) -> None:
        self._flag.unlink(missing_ok=True)

    def wait_for(self, arrivals: str) -> None:
        """Wait until the engine has received these requests and calls."""
        arrived = self._flag.with_suffix(".arrived")
        deadline = time.monotonic() + 60
        found = ""
        while found != arrivals:
            assert time.monotonic() < deadline, f"{found!r} arrived, not {arrivals!r}"
            time.sleep(0.01)
            found = arrived.read_text() if arrived.exists() else ""

    @property
    def process(self) -> Any:
        [process] = self.engine.engine_core.resources.engine_manager.processes
        return process


@pytest.fixture
def held_server(model_dir, monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_PLUGINS", PLUGINS)
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # The long file's groups have one size, whatever else the server has had.
    monkeypatch.setattr(session, "QUIET_SECONDS", math.inf)
    options = {"max_concurrent_files": 3, "long_file_min_free_bytes": 1}
    started = HeldServer(model_dir, frontend=options)
    try:
        started.hold(tmp_path / "held")
        yield started
    finally:
        started.release()
        started.close()


LONG = np.zeros(W.MAX_SAMPLES + 1_600, np.int16)
ORDINARY = LONG[: W.SAMPLE_RATE]


def _refused(answer, detail: str) -> None:
    assert answer.status_code == 503, answer.text
    assert answer.json()["error"]["message"] == f"service_unavailable: {detail}"


def _unavailable(error: BaseException | None, detail: str) -> None:
    """The frontend refused the call: a lost connection is UNAVAILABLE too."""
    assert isinstance(error, grpc.RpcError)
    assert error.code() is grpc.StatusCode.UNAVAILABLE, error.details()
    assert error.details() == f"service_unavailable: {detail}"


# @spec OR-22, OR-24
def test_a_file_refused_during_shutdown_can_be_sent_again(held_server):
    """The engine still works on a request when it is told to shut down, and
    refuses what has arrived by the time that step ends."""
    with ThreadPoolExecutor(3) as threads:
        try:
            held_server.process.terminate()
            files = [
                threads.submit(_post, held_server, FRONTEND, pcm)
                for pcm in (LONG, ORDINARY)
            ]
            recognize = threads.submit(_recognize, held_server, ORDINARY)
            # A request for each window of the long file's first group, and a
            # call for each of the two others.
            held_server.wait_for(f"{1 + session.SHARED[0]} 2")
        finally:
            held_server.release()
        assert held_server.running.result(60) == "stop", "the engine ends what it has"
        for file in files:
            _refused(file.result(), "the server is shutting down")
        _unavailable(recognize.exception(), "the server is shutting down")


# @spec OR-22
def test_a_file_that_the_exited_engine_left_waiting_can_be_sent_again(held_server):
    """Core ends no call that waits for an engine that exits. No long file is
    sent: its failure would close the frontend to files by itself."""
    from vllm.v1.engine.exceptions import EngineDeadError

    with ThreadPoolExecutor(3) as threads:
        waiting = [
            threads.submit(_post, held_server, FRONTEND, ORDINARY, stream=stream)
            for stream in ("false", "true")
        ]
        recognize = threads.submit(_recognize, held_server, ORDINARY)
        held_server.wait_for("1 3")
        held_server.process.kill()
        start = time.monotonic()
        for file in waiting:
            _refused(file.result(), "the engine is dead")
        _unavailable(recognize.exception(), "the engine is dead")
        assert time.monotonic() - start < 15
        with pytest.raises(EngineDeadError):
            held_server.running.result(60)
    start = time.monotonic()
    for pcm in (ORDINARY, LONG):
        _refused(_post(held_server, FRONTEND, pcm), "the frontend is not serving")
    with pytest.raises(grpc.RpcError) as refused:
        _recognize(held_server, ORDINARY)
    _unavailable(refused.value, "the frontend is not serving")
    assert time.monotonic() - start < 15
