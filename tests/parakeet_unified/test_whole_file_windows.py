# SPDX-License-Identifier: Apache-2.0
"""Files longer than one input (OR-24): the windows and their cuts, the check of
a request's cuts, and ``transcribe_file`` over a stand-in engine whose labels
are the numbers of the kept frames. ``test_whole_file_engine`` and
``test_whole_file_routes`` run the same over core's engine."""

from __future__ import annotations

import asyncio
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("vllm")

from vllm.exceptions import (  # noqa: E402
    EngineFaultedError,
    GenerationError,
    QueueOverflowError,
)
from vllm.v1.engine.exceptions import (  # noqa: E402
    EngineDeadError,
    EngineGenerateError,
    StreamAdmissionError,
)
from vllm_nemotron_asr_streaming.session.errors import (  # noqa: E402
    SessionFailed,
    SessionRefused,
)

from vllm_parakeet_unified import whole_file_config as W  # noqa: E402
from vllm_parakeet_unified import whole_file_session as session  # noqa: E402
from vllm_parakeet_unified import whole_file_windows as V  # noqa: E402

FRAME = 1_280
RATE = 16_000
#: Just above 600 s; every kind of remainder of a frame and of a window; hours.
SIZES = [
    W.MAX_SAMPLES + 1,
    W.MAX_SAMPLES + 159,
    W.MAX_SAMPLES + 160,
    W.MAX_SAMPLES + FRAME,
    *(W.MAX_SAMPLES + s * RATE + r for s in (9, 10, 11, 99, 100, 101) for r in (0, 7)),
    *(FRAME * (1_375 + 1_250 * n + 125 + more) for n in (6, 7) for more in (0, 1)),
    3 * 3_600 * RATE + 12_345,
]


# --------------------------------------------------------------- geometry


def _plain(samples: int) -> np.ndarray:
    """Silence of one address: every cut stays where it is."""
    return np.broadcast_to(np.float32(0), (samples,))


@pytest.mark.parametrize("samples", SIZES)
def test_the_windows_keep_each_frame_of_the_file_once(samples):
    found = list(V.windows(_plain(samples)))
    kept = []
    for window in found:
        size = window.stop - window.start
        valid = W.valid_frames(size)
        assert window.start % FRAME == 0
        assert W.physical_frames(size) <= 1_501, "the bucket of 120 s"
        assert 0 <= window.first < window.end <= valid
        origin = window.start // FRAME
        kept.append((origin + window.first, origin + window.end))
    total = W.valid_frames(samples)
    assert [a for a, _ in kept] == [0, *(b for _, b in kept[:-1])]
    assert kept[-1][1] == total
    first, *middle, last = found
    assert (first.start, first.first, first.end) == (0, 0, 1_375)
    assert last.stop == samples and last.first == 125
    assert last.end == W.valid_frames(last.stop - last.start)
    assert {(w.first, w.end, w.stop - w.start) for w in middle} == {
        (125, 1_375, 1_500 * FRAME)
    }
    # The shortest last window: what remains is never less than the context.
    assert last.end - last.first > 125


@pytest.mark.parametrize("samples", [1, 1_280, 30 * RATE, W.MAX_SAMPLES])
def test_a_file_of_at_most_600_s_is_one_window(samples):
    (window,) = V.windows(_plain(samples))
    assert window == V.Window(0, samples, 0, W.valid_frames(samples))


def _reference_cuts(samples: np.ndarray) -> list[int]:
    """The cuts by their definition, from the power of the whole file."""
    total = W.valid_frames(len(samples))
    cuts = [1_375]
    while total - cuts[-1] > 1_375:
        cuts.append(cuts[-1] + 1_250)
    whole = samples[: len(samples) // FRAME * FRAME].astype(np.float64)
    power = (whole.reshape(-1, FRAME) ** 2).sum(axis=1)
    around = np.convolve(power, np.ones(3), mode="same")
    return [
        min(range(c - 12, c + 13), key=lambda f: (around[f], abs(f - c))) for c in cuts
    ]


def test_each_cut_moves_to_the_quietest_place():
    rng = np.random.default_rng(3)
    samples = (rng.standard_normal(700 * RATE) * 3_000).astype(np.int16)
    for at, quiet in ((1_375, 1_363), (2_625, 2_637), (3_875, 3_870), (3_875, 3_880)):
        samples[(quiet - 1) * FRAME : (quiet + 2) * FRAME] = 0
        assert abs(at - quiet) <= 12
    samples = samples.astype(np.float32) / 32_768
    found = list(V.windows(samples))
    cuts = [w.start // FRAME + w.end for w in found[:-1]]
    assert cuts == _reference_cuts(samples)
    assert cuts[:2] == [1_363, 2_637]
    assert cuts[2] == 3_870, "the first of two equally quiet and near"
    # The windows themselves do not move.
    assert [w.start for w in found[:4]] == [0, 1_250 * FRAME, 2_500 * FRAME, 4_800_000]


@pytest.mark.parametrize(
    "value, expected",
    [
        ({"first": 0, "end": 10}, (0, 10)),
        ({"first": 3, "end": 4}, (3, 4)),
        ({"first": 4, "end": 4}, None),
        ({"first": -1, "end": 4}, None),
        ({"first": 0, "end": 11}, None),
        ({"first": 0.0, "end": 4}, None),
        ({"first": False, "end": 4}, None),
        ({"first": 0}, None),
        ({"first": 0, "end": 4, "more": 1}, None),
        ([0, 4], None),
        (None, None),
    ],
)
def test_a_request_s_cuts_are_checked(value, expected):
    assert V.kept_frames({V.KEPT_FRAMES_KEY: value}, 10) == expected


def test_a_request_without_cuts_keeps_every_frame():
    assert V.kept_frames(None, 10) == V.kept_frames({"other": 1}, 10) == (0, 10)
    # Under 10 ms a file has no frame.
    (window,) = V.windows(_plain(159))
    assert V.kept_frames(window.extra_args, 0) == (0, 0)


# ----------------------------------------------------------------- session


def _numbered(samples: int) -> np.ndarray:
    """Audio whose every frame starts with its number."""
    audio = np.zeros(samples, np.float32)
    audio[::FRAME] = np.arange(len(audio[::FRAME]))
    return audio


class Engine:
    """``generate`` as core's: it admits or refuses at the first read, reads its
    one input after that, returns the labels, then the finish. When it is
    cancelled or closed it submits an abort, which takes a few turns of the
    event loop."""

    def __init__(self) -> None:
        #: What the next submissions raise before their admission.
        self.refusals: list[Exception] = []
        #: ``answer(number of the admitted request)``: its finish reason, or an
        #: exception it raises.
        self.answer = lambda number: "stop"
        #: What a request waits for before it returns; one that raises does not.
        self.hold: asyncio.Event | None = None
        #: What the submission of an abort raises.
        self.abort_error: Exception | None = None
        self.names: list[str] = []
        self.running: set[str] = set()
        self.most = 0
        self.starts: list[int] = []
        self.sizes: list[int] = []
        self.aborts: list[str] = []

    async def generate(self, inputs, params, name):
        assert name not in self.names
        self.names.append(name)
        if self.refusals:
            raise self.refusals.pop(0)
        self.running.add(name)
        self.most = max(self.most, len(self.running))
        try:
            await asyncio.sleep(0)
            prompt = (await anext(inputs)).prompt
            audio = prompt["multi_modal_data"]["audio"]
            assert type(audio) is np.ndarray and audio.flags.owndata
            assert prompt["prompt_token_ids"] == [7] * W.physical_frames(len(audio))
            with pytest.raises(StopAsyncIteration):
                await anext(inputs)
            number = len(self.starts)
            self.starts.append(int(audio[0]))
            self.sizes.append(len(audio))
            answer = self.answer(number)
            if self.hold is not None and not isinstance(answer, Exception):
                await self.hold.wait()
            await asyncio.sleep(0)
            if isinstance(answer, Exception):
                raise answer
            kept = params.extra_args[V.KEPT_FRAMES_KEY]
            labels = audio[::FRAME][kept["first"] : kept["end"]].astype(int).tolist()
            for ids, reason in ((labels, None), ([], answer)):
                output = SimpleNamespace(token_ids=ids, finish_reason=reason)
                yield SimpleNamespace(outputs=[output], finished=reason is not None)
        except (asyncio.CancelledError, GeneratorExit):
            for _ in range(5):
                await asyncio.sleep(0)
            self.aborts.append(name)
            if self.abort_error is not None:
                raise self.abort_error
            raise
        finally:
            self.running.discard(name)


class Tokenizer:
    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        self.ids = list(ids)
        return f"{len(self.ids)} labels" if self.ids else ""


@pytest.fixture
def factory(monkeypatch):
    monkeypatch.setattr(session, "FIRST_RETRY_SECONDS", 0.001)
    config = SimpleNamespace(
        prompt_dictionary={"en-US": 0},
        audio_chunk_token_id=7,
    )
    made = session.WholeFileSessionFactory(Engine(), SimpleNamespace(hf_config=config))
    tokenizer = Tokenizer()
    made._tokenizer = lambda: tokenizer
    return made


def _transcribe(factory, samples):
    return factory.transcribe_file(samples, locale="en-US")


def _windows(samples: int) -> int:
    return len(list(V.windows(_plain(samples))))


def _is_idle(factory) -> bool:
    return not (factory._requests or factory._engine.running) and (
        factory._places._value == session.MAX_WINDOWS
    )


@pytest.mark.parametrize("samples", [160, 30 * RATE + 5, W.MAX_SAMPLES, *SIZES[:-1]])
def test_the_kept_labels_of_every_window_are_joined_in_order(factory, samples):
    done = asyncio.run(_transcribe(factory, _numbered(samples)))
    total = W.valid_frames(samples)
    # The numbered audio is quietest at its start, so the cuts move.
    assert factory._tokenizer().ids == list(range(total))
    assert (done.text, done.words) == (f"{total} labels", None)
    assert done.processed_samples == samples
    (final,) = done.finals
    assert (final.text, final.reason) == (done.text, "terminal")
    assert final.processed_samples == samples
    assert len(factory._engine.names) == _windows(samples)
    assert _is_idle(factory) and not factory._engine.aborts


def test_a_file_without_a_label_has_an_empty_transcript(factory):
    done = asyncio.run(_transcribe(factory, _numbered(1)))
    assert (done.finals, done.text) == ((), "")


def test_at_most_eight_windows_of_all_files_are_in_the_engine(factory):
    long, engine = 3_000 * RATE, factory._engine
    assert _windows(long) == 30

    async def run():
        engine.hold = asyncio.Event()
        files = [asyncio.ensure_future(_transcribe(factory, _numbered(long)))]
        await asyncio.sleep(0.05)
        assert len(engine.running) == 8
        files += [
            asyncio.ensure_future(_transcribe(factory, _numbered(n)))
            for n in (long, 16_000)
        ]
        await asyncio.sleep(0.05)
        assert len(engine.running) == len(engine.names) == 8
        engine.hold.set()
        return await asyncio.gather(*files)

    done = asyncio.run(run())
    assert [d.processed_samples for d in done] == [long, long, 16_000]
    assert engine.most == 8
    assert len(engine.names) == 61
    # First come, first served: the short file waits for the 8 windows in the
    # engine and the 8 queued for each earlier file, not for whole files.
    assert engine.sizes.index(16_000) < 8 + 16 + 8
    assert _is_idle(factory)


# --------------------------------------------------------------- admission


def _refused(count, reason="active_limit"):
    return [StreamAdmissionError(reason) for _ in range(count)]


def test_a_window_without_a_slot_is_submitted_again(factory, monkeypatch):
    engine, waits = factory._engine, []
    sleep = asyncio.sleep

    async def recorded(delay):
        if delay:
            waits.append(delay)
        await sleep(0)

    monkeypatch.setattr(session, "FIRST_RETRY_SECONDS", 0.1)
    monkeypatch.setattr(session.asyncio, "sleep", recorded)
    engine.refusals = _refused(6)
    asyncio.run(_transcribe(factory, _numbered(16_000)))
    assert waits == [0.1, 0.2, 0.4, 0.8, 1.0, 1.0]
    # Each try is a new request, and only the admitted one read the audio.
    assert len(engine.names) == 7
    assert engine.sizes == [16_000]


@pytest.mark.parametrize(
    "error, reason",
    [
        (StreamAdmissionError("engine_paused"), "engine_paused"),
        (QueueOverflowError(), "capacity"),
    ],
)
def test_another_refusal_is_not_retried(factory, error, reason):
    factory._engine.refusals = [error]
    with pytest.raises(SessionRefused) as caught:
        asyncio.run(_transcribe(factory, _numbered(16_000)))
    assert caught.value.reason == reason
    assert len(factory._engine.names) == 1
    assert _is_idle(factory)


def test_the_deadline_counts_from_the_first_submission(factory, monkeypatch):
    monkeypatch.setattr(session, "WINDOW_SECONDS", 0.2)
    monkeypatch.setattr(session, "LONGEST_RETRY_SECONDS", 0.02)
    factory._engine.refusals = _refused(1_000)

    async def run():
        started = asyncio.get_running_loop().time()
        with pytest.raises(SessionRefused) as caught:
            await _transcribe(factory, _numbered(16_000))
        assert caught.value.reason == "active_limit"
        return asyncio.get_running_loop().time() - started

    assert 0.15 < asyncio.run(run()) < 1
    assert 5 < len(factory._engine.names) < 100
    assert _is_idle(factory)


def test_a_late_window_fails_its_file_and_is_closed(factory, monkeypatch):
    monkeypatch.setattr(session, "WINDOW_SECONDS", 0.1)
    engine = factory._engine

    async def run():
        engine.hold = asyncio.Event()
        with pytest.raises(SessionFailed, match="did not end within"):
            await _transcribe(factory, _numbered(700 * RATE))
        assert sorted(engine.aborts) == sorted(engine.names)
        assert _is_idle(factory)
        engine.hold = None
        return await _transcribe(factory, _numbered(16_000))

    assert asyncio.run(run()).processed_samples == 16_000


# ------------------------------------------------------------------ ending


@pytest.mark.parametrize("cancellations", [1, 5])
@pytest.mark.parametrize("stage", ["admission", "engine"])
def test_a_cancelled_file_closes_every_request(factory, stage, cancellations):
    """Later cancellations arrive while the aborts are being submitted."""
    engine = factory._engine

    async def run():
        engine.hold = asyncio.Event()
        if stage == "admission":
            engine.refusals = _refused(10_000)
        call = asyncio.ensure_future(_transcribe(factory, _numbered(1_000 * RATE)))
        await asyncio.sleep(0.02)
        for _ in range(cancellations):
            call.cancel()
            await asyncio.sleep(0)
        assert not call.done() or stage == "admission"
        await asyncio.wait({call})
        assert call.cancelled()
        assert _is_idle(factory)
        if stage == "engine":
            assert sorted(engine.aborts) == sorted(engine.names)
            assert len(engine.names) == 8

    asyncio.run(run())


def test_a_cancellation_comes_before_a_window_s_error(factory):
    engine = factory._engine
    engine.answer = lambda number: GenerationError("no") if number == 0 else "stop"

    async def run():
        engine.hold = asyncio.Event()
        call = asyncio.ensure_future(_transcribe(factory, _numbered(1_000 * RATE)))
        while len(engine.starts) < 8 or len(engine.running) == 8:
            await asyncio.sleep(0)
        # One window has failed, and the others' aborts are being submitted.
        while not any(task.cancelling() for task in factory._requests):
            await asyncio.sleep(0)
        assert not call.done()
        call.cancel()
        await asyncio.wait({call})
        assert call.cancelled()
        assert _is_idle(factory)

    asyncio.run(run())


def test_a_failed_file_leaves_no_cancellation_on_its_caller(factory):
    factory._engine.answer = lambda number: GenerationError("no")

    async def run():
        with pytest.raises(SessionFailed):
            await _transcribe(factory, _numbered(1_000 * RATE))
        assert asyncio.current_task().cancelling() == 0

    asyncio.run(run())


def test_an_earlier_cancellation_of_the_caller_does_not_hide_an_error(factory):
    factory._engine.answer = lambda number: GenerationError("no")

    async def cleanup():
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            with pytest.raises(SessionFailed):
                await _transcribe(factory, _numbered(16_000))
            raise

    async def run():
        task = asyncio.ensure_future(cleanup())
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.wait({task})
        assert task.cancelled()

    asyncio.run(run())


@pytest.mark.parametrize("ending", ["cancelled", "failed", "late"])
def test_an_abort_that_fails_is_reported_once_and_ends_admission(
    factory, monkeypatch, caplog, ending
):
    engine, broken = factory._engine, RuntimeError("the abort was not sent")
    engine.abort_error = broken
    if ending == "failed":
        engine.answer = lambda number: GenerationError("no") if number == 0 else "stop"
    if ending == "late":
        monkeypatch.setattr(session, "WINDOW_SECONDS", 0.1)

    async def run():
        engine.hold = asyncio.Event()
        call = asyncio.ensure_future(_transcribe(factory, _numbered(1_000 * RATE)))
        if ending == "cancelled":
            await asyncio.sleep(0.02)
            call.cancel()
        await asyncio.wait({call})
        # The caller's own result stands.
        if ending == "cancelled":
            assert call.cancelled()
        else:
            assert isinstance(call.exception(), SessionFailed)
        assert _is_idle(factory)
        aborts = 7 if ending == "failed" else 8
        assert len(engine.aborts) == aborts and len(engine.names) == 8
        assert caplog.text.count("ended with a fault") == aborts
        engine.hold = engine.abort_error = None
        with pytest.raises(SessionRefused) as refused:
            await _transcribe(factory, _numbered(16_000))
        assert refused.value.reason == "retirement_failed"
        assert len(engine.names) == 8, "no request reached the engine"
        assert await factory.drain(0) == [broken] * aborts
        assert await factory.drain(0) == []

    asyncio.run(run())


def test_a_dead_engine_s_abort_is_reported_and_admission_stays(factory):
    """No slot is in doubt, but no caller has received the error."""
    engine = factory._engine
    engine.abort_error = EngineDeadError()

    async def run():
        engine.hold = asyncio.Event()
        call = asyncio.ensure_future(_transcribe(factory, _numbered(16_000)))
        await asyncio.sleep(0.02)
        call.cancel()
        await asyncio.wait({call})
        assert call.cancelled()
        assert await factory.drain(0) == [engine.abort_error]
        engine.hold = engine.abort_error = None
        assert (await _transcribe(factory, _numbered(16_000))).text

    asyncio.run(run())


def test_the_end_of_a_request_shows_whether_its_slot_is_free():
    interrupted = asyncio.CancelledError()
    interrupted.__context__ = asyncio.CancelledError()
    for error, before, after in (
        (asyncio.CancelledError(), True, True),
        (interrupted, False, False),
        (EngineDeadError(), True, True),
        (GenerationError("no"), True, True),
        (EngineGenerateError(), False, True),
        (StreamAdmissionError("active_limit"), True, False),
        (EngineFaultedError(), True, False),
        (RuntimeError(), False, False),
    ):
        found = [session._has_retired(error, admitted) for admitted in (False, True)]
        assert found == [before, after], repr(error)


def test_an_admitted_window_is_not_submitted_again(factory):
    engine = factory._engine
    engine.answer = lambda number: StreamAdmissionError("active_limit")
    with pytest.raises(SessionRefused) as refused:
        asyncio.run(_transcribe(factory, _numbered(16_000)))
    assert refused.value.reason == "active_limit", "a second try was refused"
    assert len(engine.names) == 1


@pytest.mark.parametrize(
    "answer, reason",
    [
        ("error", "abnormal_end"),
        ("abort", "abnormal_end"),
        ("length", "abnormal_end"),
        (GenerationError("Internal server error"), "rejected_input"),
        (EngineDeadError(), "engine_dead"),
        (EngineGenerateError(), "abnormal_end"),
        (RuntimeError("a defect"), "abnormal_end"),
    ],
)
def test_a_failed_window_fails_the_file(factory, answer, reason):
    engine = factory._engine
    engine.answer = lambda number: answer if number == 5 else "stop"
    with pytest.raises(SessionFailed) as caught:
        asyncio.run(_transcribe(factory, _numbered(3_000 * RATE)))
    assert caught.value.reason == reason
    # No window is submitted afterwards, and none is left.
    assert len(engine.names) < 30
    assert _is_idle(factory)
    if isinstance(answer, RuntimeError):
        return  # ``generate`` raises nothing like it unless an abort failed.
    # The next file is served, and the caller has the only report.
    engine.answer = lambda number: "stop"
    assert asyncio.run(_transcribe(factory, _numbered(16_000))).text
    assert asyncio.run(factory.drain(0)) == []


def test_a_window_that_ends_without_a_result_fails_the_file(factory, monkeypatch):
    """Not a transcript with a gap."""
    transcribe = factory._transcribe

    async def lost(samples, window):
        if window.start == 1_250 * FRAME:
            raise asyncio.CancelledError
        return await transcribe(samples, window)

    monkeypatch.setattr(factory, "_transcribe", lost)
    with pytest.raises(SessionFailed, match="no transcript"):
        asyncio.run(_transcribe(factory, _numbered(700 * RATE)))


def test_a_drain_while_serving_does_not_stop_a_file(factory):
    """The frontend collects faults this way every few seconds."""

    async def run():
        call = asyncio.ensure_future(_transcribe(factory, _numbered(3_000 * RATE)))
        while not call.done():
            assert await factory.drain(0) == []
            await asyncio.sleep(0)
        assert len(factory._engine.names) == 30
        return call.result()

    assert asyncio.run(run()).processed_samples == 3_000 * RATE


def test_drain_waits_for_the_windows_and_teardown_cancels_them(factory):
    import time

    engine = factory._engine

    async def run():
        assert await factory.drain(time.monotonic()) == []
        engine.hold = asyncio.Event()
        call = asyncio.ensure_future(_transcribe(factory, _numbered(3_000 * RATE)))
        await asyncio.sleep(0.02)
        assert await factory.drain(time.monotonic()) == []
        assert await factory.drain(time.monotonic() + 0.05) == []
        assert len(engine.running) == 8
        tasks = factory.teardown_all()
        assert len(tasks) == 8
        with pytest.raises(SessionFailed) as caught:
            await call
        assert caught.value.reason == "cancelled"
        assert all(task.done() for task in tasks)
        assert len(engine.aborts) == len(engine.names) == 8
        assert _is_idle(factory)
        with pytest.raises(SessionFailed, match="closed"):
            await _transcribe(factory, _numbered(16_000))

    asyncio.run(run())


# ------------------------------------------------------------------- input


def test_only_float32_samples_of_a_served_locale_are_taken(factory):
    async def refused(samples, error, match, locale="en-US"):
        with pytest.raises(error, match=match):
            await factory.transcribe_file(samples, locale=locale)

    async def run():
        good = np.zeros(16_000, np.float32)
        await refused(good, SessionRefused, "not served", "de-DE")
        await refused(good.astype(np.float64), ValueError, "float32")
        await refused(good.reshape(2, -1), ValueError, "one-dimensional")
        await refused(good.tolist(), ValueError, "one-dimensional")
        await refused(good[:0], ValueError, "without samples")

    asyncio.run(run())
    assert not factory._engine.names


def test_the_memory_does_not_grow_with_the_file(factory, tmp_path):
    """A memory map of one and of eight hours. NumPy reports its arrays to
    ``tracemalloc``; mapped pages are the kernel's to reclaim."""

    def peak(hours: int) -> int:
        size = hours * 3_600 * RATE
        path = tmp_path / f"{hours}.pcm"
        with path.open("wb") as out:
            out.truncate(4 * size)
        samples = np.memmap(path, np.float32, "r")
        path.unlink()
        assert len(samples) == size
        factory._engine.answer = lambda number: "stop"
        tracemalloc.start()
        try:
            done = asyncio.run(_transcribe(factory, samples))
            assert done.processed_samples == size
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    window = 4 * 120 * RATE
    short, long = peak(1), peak(8)
    assert short < 10 * window
    # What grows is the transcript: here one label for each frame.
    assert long - short < window
