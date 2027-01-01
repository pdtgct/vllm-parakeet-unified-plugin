# SPDX-License-Identifier: Apache-2.0
"""Files longer than one input (OR-24): the windows and their cuts, the check of
a request's cuts, and ``transcribe_file`` over a stand-in engine whose labels
are the numbers of the kept frames. ``test_whole_file_engine`` and
``test_whole_file_routes`` run the same over core's engine."""

from __future__ import annotations

import asyncio
import math
import selectors
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("vllm")

from vllm.exceptions import (  # noqa: E402
    EngineFaultedError,
    GenerationError,
    QueueOverflowError,
    RetryableRequestError,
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
from vllm_parakeet_unified.whole_file_serving import (  # noqa: E402
    ParakeetUnifiedWholeFileForRNNT as Model,
)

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


class _Selector(selectors.DefaultSelector):
    """Instead of waiting, moves the clock to the loop's next timer."""

    now = 0.0

    def select(self, timeout=None):
        assert timeout is not None, "nothing will ever happen"
        self.now += max(timeout, 0)
        return super().select(0)


def _loop() -> asyncio.AbstractEventLoop:
    selector = _Selector()
    loop = asyncio.SelectorEventLoop(selector)
    loop.time = lambda: selector.now
    return loop


def _run(coroutine):
    """``asyncio.run`` on a clock that starts at 0 and costs nothing."""
    with asyncio.Runner(loop_factory=_loop) as runner:
        return runner.run(coroutine)


def _now() -> float:
    return asyncio.get_running_loop().time()


class Engine:
    """``generate`` and ``abort`` as core's, over one step at a time: a step takes
    every request that waits when it starts, and the first request starts one.

    ``generate`` registers the request, sends it, returns the labels, then the
    finish. Cancelled after it has sent the request, it forgets it and submits an
    abort, which takes a few turns of the event loop. ``abort`` does the same, and
    nothing for a request that is not registered."""

    def __init__(self) -> None:
        #: How long a step takes, and what its end waits for.
        self.step = 1.0
        self.hold: asyncio.Event | None = None
        #: What ``generate`` raises before it registers the request.
        self.refusal: Exception | None = None
        #: What the sending of a request waits for.
        self.sending: asyncio.Event | None = None
        #: ``answer(first sample)``: the window's finish reason, or an exception.
        self.answer = lambda first: "stop"
        #: What a call of ``abort`` waits for, and what each sent abort raises.
        self.abort_hold: asyncio.Event | None = None
        self.abort_error: Exception | None = None
        self.names: list[str] = []
        #: Time and first sample of each submission.
        self.submitted: list[tuple[float, int]] = []
        #: First samples of the windows of each step.
        self.steps: list[list[int]] = []
        self.sizes: list[int] = []
        self._known: set[str] = set()
        self._waiting: dict[str, tuple[int, asyncio.Future]] = {}
        self._stepping: asyncio.Task | None = None
        #: The requests whose slot, or place in the queue, is not free.
        self.running: set[str] = set()
        self.most = 0
        #: The calls of ``abort``, and the aborts sent.
        self.asked: list[str] = []
        self.aborts: list[str] = []

    async def generate(self, prompt, params, name):
        assert name not in self.names
        self.names.append(name)
        if self.refusal is not None:
            raise self.refusal
        audio = prompt["multi_modal_data"]["audio"]
        assert type(audio) is np.ndarray and audio.flags.owndata
        assert prompt["prompt_token_ids"] == [7] * W.physical_frames(len(audio))
        first = int(audio[0])
        self.submitted.append((_now(), first))
        self.sizes.append(len(audio))
        self._known.add(name)
        self.running.add(name)
        self.most = max(self.most, len(self.running))
        if self.sending is not None:
            await self.sending.wait()
        try:
            done = asyncio.get_running_loop().create_future()
            self._waiting[name] = (first, done)
            self._next_step()
            await done
            answer = self.answer(first)
            if isinstance(answer, Exception):
                self._forget(name)
                raise answer
            kept = params.extra_args[V.KEPT_FRAMES_KEY]
            labels = audio[::FRAME][kept["first"] : kept["end"]].astype(int).tolist()
            for ids, reason in ((labels, None), ([], answer)):
                if reason is not None:
                    self._forget(name)
                output = SimpleNamespace(token_ids=ids, finish_reason=reason)
                yield SimpleNamespace(outputs=[output], finished=reason is not None)
        except (asyncio.CancelledError, GeneratorExit):
            await self._send_abort(name)
            raise

    async def abort(self, name):
        self.asked.append(name)
        if self.abort_hold is not None:
            await self.abort_hold.wait()
        if name in self._known:
            await self._send_abort(name)

    async def _send_abort(self, name):
        self._known.discard(name)
        for _ in range(5):
            await asyncio.sleep(0)
        self.aborts.append(name)
        if self.abort_error is not None:
            raise self.abort_error
        self._forget(name)

    def _forget(self, name):
        self._known.discard(name)
        self._waiting.pop(name, None)
        self.running.discard(name)

    def _next_step(self):
        if self._stepping is None and self._waiting:
            batch, self._waiting = list(self._waiting.values()), {}
            self.steps.append([first for first, _ in batch])
            self._stepping = asyncio.ensure_future(self._run_step(batch))

    async def _run_step(self, batch):
        await asyncio.sleep(self.step)
        if self.hold is not None:
            await self.hold.wait()
        for _, done in batch:
            if not done.done():
                done.set_result(None)
        self._stepping = None
        self._next_step()

    def groups(self) -> list[tuple[float, int]]:
        """The time and the number of windows of each group submitted."""
        times = [round(at, 6) for at, _ in self.submitted]
        return [(at, times.count(at)) for at in sorted(set(times))]


class Tokenizer:
    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        self.ids = list(ids)
        return f"{len(self.ids)} labels" if self.ids else ""


@pytest.fixture
def factory(monkeypatch):
    monkeypatch.setattr(session, "time", SimpleNamespace(monotonic=_now))
    monkeypatch.setattr(Model, "last_file_at", -math.inf)
    config = SimpleNamespace(
        prompt_dictionary={"en-US": 0},
        audio_chunk_token_id=7,
    )
    made = session.WholeFileSessionFactory(Engine(), SimpleNamespace(hf_config=config))
    tokenizer = Tokenizer()
    made._tokenizer = lambda: tokenizer
    return made


@pytest.fixture
def shared(factory, monkeypatch):
    """The factory beside a steady flow of ordinary files."""
    monkeypatch.setattr(Model, "last_file_at", math.inf)
    return factory


def _transcribe(factory, samples):
    return factory.transcribe_file(samples, locale="en-US")


def _start(factory, samples):
    return asyncio.ensure_future(_transcribe(factory, samples))


def _windows(samples: int) -> int:
    return len(list(V.windows(_plain(samples))))


def _is_idle(factory) -> bool:
    return not (
        factory._requests
        or factory._turns
        or factory._engine.running
        or any(group.live for group in factory._groups)
    )


@pytest.mark.parametrize("samples", [160, 30 * RATE + 5, W.MAX_SAMPLES, *SIZES[:-1]])
def test_the_kept_labels_of_every_window_are_joined_in_order(factory, samples):
    done = _run(_transcribe(factory, _numbered(samples)))
    total = W.valid_frames(samples)
    # The numbered audio is quietest at its start, so the cuts move.
    assert factory._tokenizer().ids == list(range(total))
    assert (done.text, done.words) == (f"{total} labels", None)
    assert done.processed_samples == samples
    (final,) = done.finals
    assert (final.text, final.reason) == (done.text, "terminal")
    assert final.processed_samples == samples
    assert len(factory._engine.names) == _windows(samples)
    assert _is_idle(factory)
    assert not factory._engine.asked and not factory._engine.aborts


def test_a_file_without_a_label_has_an_empty_transcript(factory):
    done = _run(_transcribe(factory, _numbered(1)))
    assert (done.finals, done.text) == ((), "")


# ------------------------------------------------------------------ groups

#: The number of the windows' first frames of file ``k`` starts at ``k * FILE``.
FILE = 100_000


def _file(number: int, windows: int) -> np.ndarray:
    """Audio of ``windows`` windows whose frames count from ``number * FILE``."""
    if windows == 1:
        samples = 16_000
    else:
        assert windows >= 7, "a file above 600 s has at least seven windows"
        samples = (windows * 100 - 1) * RATE
    assert _windows(samples) == windows
    audio = _numbered(samples)
    audio[::FRAME] += number * FILE
    return audio


def _turns(engine) -> list[list[int]]:
    """The numbers of the files in each group, in the order of submission."""
    groups: dict[float, list[int]] = {}
    for at, first in engine.submitted:
        groups.setdefault(round(at, 6), []).append(first // FILE)
    return list(groups.values())


def test_two_groups_of_eight_take_turns(factory):
    """At the cold start the engine takes the first window alone. The second group
    waits for its end and 0.3 s, and later groups are whole in one step."""
    engine = factory._engine
    done = _run(_transcribe(factory, _file(0, 30)))
    assert done.processed_samples == 2_999 * RATE
    assert engine.groups() == [(0, 8), (1.3, 8), (2.3, 8), (3.3, 6)]
    assert [len(step) for step in engine.steps] == [1, 7, 8, 8, 6]
    assert engine.most == 16
    assert _is_idle(factory)


def test_a_cold_start_holds_every_further_window(factory):
    """Files that arrive do not split the second group."""
    engine = factory._engine

    async def run():
        files = [_start(factory, _file(0, 7))]
        for number in (1, 2, 3):
            await asyncio.sleep(0.3)
            files.append(_start(factory, _file(number, 7)))
        await asyncio.wait(files)

    _run(run())
    assert engine.groups()[:2] == [(0, 7), (1.3, 8)]
    assert _turns(engine)[1] == [1, 2, 3, 1, 2, 3, 1, 2]


def test_one_group_of_four_beside_ordinary_files(shared):
    """A group counts until 0.3 s after its last window ended."""
    engine = shared._engine
    _run(_transcribe(shared, _file(0, 11)))
    assert engine.groups() == [(0, 4), (2.3, 4), (4.6, 3)]
    assert engine.most == 4


def test_a_file_that_arrives_starts_a_group_at_once(factory):
    engine = factory._engine

    async def run():
        first = _start(factory, _file(0, 9))
        await asyncio.sleep(1.5)
        # The groups of 8 and 1 count, so this one waits for the first of them.
        second = _start(factory, _file(1, 1))
        await asyncio.wait([first, second])
        await asyncio.sleep(1)
        assert not factory._groups
        began = _now()
        await _transcribe(factory, _file(2, 1))
        assert engine.submitted[-1] == (began, 2 * FILE)

    _run(run())
    assert engine.groups()[:3] == [(0, 8), (1.3, 1), (2.3, 1)]


@pytest.mark.parametrize("last, size", [(2.4, 8), (2.6, 4)])
def test_ordinary_files_wait_for_no_more_than_the_groups_in_the_engine(
    factory, monkeypatch, last, size
):
    """From alone to shared and back. No group is withdrawn, the first small one
    waits for both large ones, and the 10 s count from the last ordinary file."""
    engine = factory._engine

    async def run():
        call = _start(factory, _file(0, 60))
        for at in (1.5, last):
            await asyncio.sleep(at - _now())
            monkeypatch.setattr(Model, "last_file_at", _now())
        await call

    _run(run())
    # The large groups end at 2 and at 3.
    small = [(3.3, 4), (5.6, 4), (7.9, 4), (10.2, 4)]
    assert engine.groups()[:7] == [(0, 8), (1.3, 8), *small, (12.5, size)]
    assert engine.most == 16


def test_at_most_sixteen_windows_are_in_the_engine(factory):
    engine = factory._engine

    async def run():
        engine.hold = asyncio.Event()
        files = [_start(factory, _file(number, 30)) for number in range(3)]
        await asyncio.sleep(1)
        engine.hold.set()
        await asyncio.sleep(1.5)
        engine.hold.clear()
        # The step in the engine does not end. No timer submits a third group.
        await asyncio.sleep(60)
        assert len(engine.running) <= 16 and len(factory._groups) == 2
        engine.hold.set()
        await asyncio.wait(files)
        assert all(f.result().processed_samples for f in files)

    _run(run())
    assert engine.most <= 16
    assert len(engine.names) == 90


def test_files_take_turns_across_the_groups(shared):
    """Six files share groups of four; a file with one window waits for its turn,
    not for whole files."""
    engine = shared._engine

    async def run():
        files = [_start(shared, _file(n, 7)) for n in range(5)]
        files.append(_start(shared, _file(5, 1)))
        await asyncio.wait(files)
        return [f.result().text for f in files]

    texts = _run(run())
    assert _turns(engine)[:6] == [
        [0, 0, 0, 0],
        [0, 1, 2, 3],
        [4, 5, 0, 1],
        [2, 3, 4, 0],
        [1, 2, 3, 4],
        [1, 2, 3, 4],
    ]
    assert len(set(texts[:5])) == 1 and texts[5] == "13 labels"


@pytest.mark.parametrize("ending", ["failed", "cancelled"])
def test_a_file_that_ends_early_leaves_the_others_of_its_group(shared, ending):
    """Files 1 and 2 share the second group. File 1 ends early and gets no other
    turn. The group counts until the windows of file 2 have ended."""
    engine = shared._engine
    if ending == "failed":
        engine.answer = lambda first: GenerationError("no") if first == FILE else "stop"

    async def run():
        files = [_start(shared, _file(0, 1))]
        await asyncio.sleep(0)
        files += [_start(shared, _file(n, 7)) for n in (1, 2)]
        await asyncio.sleep(1.8)
        if ending == "cancelled":
            files[1].cancel()
        await asyncio.wait(files[1:2])
        assert _now() == (1.8 if ending == "cancelled" else 2.3)
        if ending == "cancelled":
            assert files[1].cancelled()
        else:
            assert isinstance(files[1].exception(), SessionFailed)
        assert not files[2].done()
        return (await files[2]).text

    assert _run(run()) == f"{W.valid_frames(699 * RATE)} labels"
    # The second group: its first window alone in a step, then those of file 2.
    assert engine.groups() == [(0, 1), (1.3, 4), (3.6, 4), (5.9, 1)]
    assert _turns(engine) == [[0], [1, 2, 1, 2], [2, 2, 2, 2], [2]]


@pytest.mark.parametrize("ending", ["failed", "cancelled", "late", "teardown"])
def test_a_group_is_free_however_its_windows_end(shared, monkeypatch, ending):
    engine = shared._engine
    if ending == "failed":
        engine.answer = lambda first: GenerationError("no") if first == 0 else "stop"
    if ending == "late":
        monkeypatch.setattr(session, "WINDOW_SECONDS", 5.0)

    async def run():
        if ending == "late":
            engine.hold = asyncio.Event()
        call = _start(shared, _file(0, 11))
        await asyncio.sleep(0.5)
        if ending == "cancelled":
            call.cancel()
        if ending == "teardown":
            assert len(shared.teardown_all()) == 4
        await asyncio.wait({call})
        ended = _now()
        assert ended == {"failed": 1, "late": 5}.get(ending, 0.5)
        assert _is_idle(shared) and len(shared._groups) == 1
        if ending == "teardown":
            assert call.exception().reason == "cancelled"
            await asyncio.sleep(0.4)
        else:
            # A file that arrives now waits for the 0.3 s alone.
            if engine.hold is not None:
                engine.hold.set()
            await _transcribe(shared, _file(1, 1))
            assert engine.groups() == [(0, 4), (ended + 0.3, 1)]
            await asyncio.sleep(0.4)
        assert not shared._groups

    _run(run())


# -------------------------------------------------------------- admission


@pytest.mark.parametrize(
    "error, reason",
    [
        # Core's answer to a plain request while it is paused.
        (RetryableRequestError("Generation is paused."), "engine_paused"),
        (QueueOverflowError(), "capacity"),
    ],
)
def test_a_refusal_is_not_retried(factory, error, reason):
    factory._engine.refusal = error
    with pytest.raises(SessionRefused) as caught:
        _run(_transcribe(factory, _numbered(16_000)))
    assert caught.value.reason == reason
    assert len(factory._engine.names) == 1
    assert _is_idle(factory) and not factory._engine.aborts


def test_the_deadline_counts_from_the_submission_of_each_window(factory):
    """The file takes longer, and its later windows wait for their turn."""
    factory._engine.step = 50.0

    async def run():
        await _transcribe(factory, _file(0, 30))
        assert _now() == 250

    _run(run())


def test_a_late_window_fails_its_file_and_is_aborted(factory):
    """A window that core still queues has the same deadline."""
    engine = factory._engine
    engine.step = 70.0

    async def run():
        with pytest.raises(SessionFailed, match="did not end within 120 s"):
            await _transcribe(factory, _file(0, 7))
        assert _now() == 120
        assert sorted(engine.aborts) == sorted(engine.names[1:])
        assert _is_idle(factory)
        engine.step = 1.0
        return await _transcribe(factory, _numbered(16_000))

    assert _run(run()).processed_samples == 16_000


# ------------------------------------------------------------------ ending


@pytest.mark.parametrize("cancellations", [1, 5])
@pytest.mark.parametrize("stage", ["sending", "engine"])
def test_a_cancelled_file_aborts_every_request(factory, stage, cancellations):
    """More cancellations and a teardown arrive while the aborts are being
    submitted. Core does not abort a request that it is still sending."""
    engine = factory._engine

    async def run():
        engine.hold = asyncio.Event()
        if stage == "sending":
            engine.sending = asyncio.Event()
        call = _start(factory, _file(0, 11))
        await asyncio.sleep(0.02)
        assert len(engine.running) == 8
        for _ in range(cancellations):
            call.cancel()
            await asyncio.sleep(0)
        assert not call.done()
        if cancellations > 1:
            factory.teardown_all()  # It cancels no request a second time.
        await asyncio.wait({call})
        assert call.cancelled()
        assert _is_idle(factory)
        assert sorted(engine.aborts) == sorted(engine.names)
        assert len(engine.names) == 8
        assert await factory.drain(_now()) == []

    _run(run())


def test_a_cancellation_does_not_interrupt_an_abort(shared):
    """A window's error has started its abort when the file is cancelled for the
    first time. The group counts until the abort is submitted."""
    engine = shared._engine
    engine.answer = lambda first: GenerationError("no") if first == 0 else "stop"

    async def run():
        engine.abort_hold = asyncio.Event()
        call = _start(shared, _file(0, 1))
        other = _start(shared, _file(1, 1))
        await asyncio.sleep(2)
        (name,) = engine.asked
        (group,) = shared._groups
        call.cancel()
        await asyncio.sleep(5)
        assert not call.done() and group.live == 1
        assert group in shared._groups and len(engine.names) == 1
        released = _now()
        engine.abort_hold.set()
        await asyncio.wait({call})
        assert call.cancelled() and _now() == released
        assert engine.asked == [name] and group.live == 0
        assert (await other).text
        assert engine.submitted[-1] == (pytest.approx(released + 0.3), FILE)
        assert await shared.drain(_now()) == []

    _run(run())


def test_a_cancellation_comes_before_a_window_s_error(factory):
    engine = factory._engine
    engine.answer = lambda first: GenerationError("no") if first == 0 else "stop"

    async def run():
        call = _start(factory, _file(0, 11))
        await asyncio.sleep(1)
        # One window has failed, and the others' aborts are being submitted.
        while not any(task.cancelling() for task in factory._requests):
            await asyncio.sleep(0)
        assert not call.done()
        call.cancel()
        await asyncio.wait({call})
        assert call.cancelled()
        assert _is_idle(factory)

    _run(run())


def test_a_failed_file_leaves_no_cancellation_on_its_caller(factory):
    factory._engine.answer = lambda first: GenerationError("no")

    async def run():
        with pytest.raises(SessionFailed):
            await _transcribe(factory, _file(0, 11))
        assert asyncio.current_task().cancelling() == 0

    _run(run())


def test_an_earlier_cancellation_of_the_caller_does_not_hide_an_error(factory):
    factory._engine.answer = lambda first: GenerationError("no")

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

    _run(run())


@pytest.mark.parametrize("ending", ["sending", "cancelled", "failed", "late"])
def test_an_abort_that_fails_is_reported_once_and_ends_admission(
    factory, caplog, ending
):
    engine, broken = factory._engine, RuntimeError("the abort was not sent")
    engine.abort_error = broken
    if ending == "failed":
        engine.answer = lambda first: GenerationError("no") if first == 0 else "stop"

    async def run():
        if ending == "sending":
            engine.sending = asyncio.Event()
        if ending == "late":
            engine.hold = asyncio.Event()
        call = _start(factory, _file(0, 11))
        waiting = _start(factory, _file(1, 11))
        await asyncio.sleep(0.02)
        if ending in ("sending", "cancelled"):
            call.cancel()
        await asyncio.wait({call})
        # The caller's own result stands.
        if ending in ("sending", "cancelled"):
            assert call.cancelled()
        else:
            assert isinstance(call.exception(), SessionFailed)
        aborts = 7 if ending == "failed" else 8
        assert len(engine.aborts) == aborts and len(engine.names) == 8
        assert caplog.text.count("ended with a fault") == aborts
        assert not factory._requests
        engine.abort_error = None
        # A file that waited is refused as one that arrives later.
        for file in (waiting, _start(factory, _numbered(16_000))):
            with pytest.raises(SessionRefused) as refused:
                await file
            assert refused.value.reason == "retirement_failed"
        await asyncio.sleep(1)
        assert len(engine.names) == 8, "no request reached the engine"
        assert not factory._groups
        assert await factory.drain(0) == [broken] * aborts
        assert await factory.drain(0) == []

    _run(run())


def test_a_dead_engine_s_abort_is_reported_and_admission_stays(factory):
    """No slot is in doubt, but no caller has received the error."""
    engine = factory._engine
    engine.abort_error = EngineDeadError()

    async def run():
        call = _start(factory, _numbered(16_000))
        await asyncio.sleep(0.02)
        call.cancel()
        await asyncio.wait({call})
        assert call.cancelled()
        assert await factory.drain(0) == [engine.abort_error]
        assert not engine.asked, "there is nothing to abort"
        engine.abort_error = None
        assert (await _transcribe(factory, _numbered(16_000))).text

    _run(run())


def test_the_end_of_a_request_shows_whether_its_own_abort_failed():
    interrupted = asyncio.CancelledError()
    interrupted.__context__ = asyncio.CancelledError()
    for error, failed in (
        (asyncio.CancelledError(), False),
        (interrupted, True),
        (GenerationError("no"), False),
        (EngineGenerateError(), False),
        (StreamAdmissionError("active_limit"), False),
        (EngineFaultedError(), False),
        (RuntimeError(), True),
    ):
        found = session._failed_abort("window", error)
        assert (found is not None) == failed, repr(error)


@pytest.mark.parametrize(
    "answer, reason",
    [
        ("error", "abnormal_end"),
        ("abort", "engine_shutting_down"),
        ("length", "abnormal_end"),
        (GenerationError("Internal server error"), "rejected_input"),
        (EngineDeadError(), "engine_dead"),
        (EngineGenerateError(), "abnormal_end"),
        (RuntimeError("a defect"), "abnormal_end"),
    ],
)
def test_a_failed_window_fails_the_file(factory, answer, reason):
    engine = factory._engine
    engine.answer = lambda first: answer if first // 1_250 == 5 else "stop"

    async def run():
        refused = reason == "engine_shutting_down"
        with pytest.raises(SessionRefused if refused else SessionFailed) as caught:
            await _transcribe(factory, _file(0, 30))
        assert caught.value.reason == reason
        assert _is_idle(factory)
        # No window of the file is submitted afterwards.
        submitted = len(engine.names)
        await asyncio.sleep(1)
        assert len(engine.names) == submitted < 30
        if isinstance(answer, RuntimeError):
            return  # ``generate`` raises nothing like it unless an abort failed.
        # The next file is served, and the caller has the only report.
        engine.answer = lambda first: "stop"
        assert (await _transcribe(factory, _numbered(16_000))).text
        assert await factory.drain(0) == []

    _run(run())


@pytest.mark.parametrize(
    "second, third, reason",
    [
        (GenerationError("no"), "abort", "rejected_input"),
        ("abort", GenerationError("no"), "engine_shutting_down"),
        ("length", GenerationError("no"), "abnormal_end"),
        (GenerationError("no"), EngineDeadError(), "engine_dead"),
        (EngineDeadError(), GenerationError("no"), "engine_dead"),
    ],
)
def test_a_file_reports_the_first_failure_of_its_windows(
    factory, second, third, reason
):
    """Both windows fail in one step, and a request that raised ends only after
    its abort. The death of the engine comes before any other error."""
    answers = {1_250: second, 2_500: third}
    factory._engine.answer = lambda first: answers.get(first, "stop")

    async def run():
        with pytest.raises((SessionFailed, SessionRefused)) as caught:
            await _transcribe(factory, _file(0, 7))
        assert caught.value.reason == reason
        assert _is_idle(factory)
        assert await factory.drain(0) == [], "the caller has the only report"

    _run(run())


@pytest.mark.parametrize("when", ["before", "after"])
def test_an_engine_death_reaches_drain_if_its_file_is_cancelled(factory, when):
    """The caller leaves just before the engine's death is seen, or after it, while
    another window's request is still being aborted."""
    engine = factory._engine
    engine.abort_hold = asyncio.Event()
    dead = EngineDeadError()

    async def run():
        call = _start(factory, _file(0, 7))

        def answer(first):
            if first == 2_500 and when == "before":
                call.cancel()
            return {1_250: GenerationError("no"), 2_500: dead}.get(first, "stop")

        engine.answer = answer
        await asyncio.sleep(5)  # The steps take one second each.
        assert not call.done(), "it waits for the abort"
        call.cancel()
        await asyncio.sleep(1)
        assert not call.done()
        engine.abort_hold.set()
        await asyncio.wait({call})
        assert call.cancelled()
        assert await factory.drain(0) == [dead]
        assert await factory.drain(0) == []
        assert _is_idle(factory)

    _run(run())


def test_an_engine_death_after_the_end_of_its_file_reaches_drain(factory):
    """The file has reported another error, so its caller does not learn of it."""
    dead = EngineDeadError()

    async def run():
        file = session._File(_file(0, 7))
        file.end(SessionFailed("abnormal_end"))
        await factory._retire(file, "window", dead)
        assert await factory.drain(0) == [dead]

    _run(run())


def test_a_window_that_ends_without_a_result_fails_the_file(factory, monkeypatch):
    """Not a transcript with a gap."""
    request = factory._request

    async def lost(file, window):
        if window.start == 1_250 * FRAME:
            raise asyncio.CancelledError
        return await request(file, window)

    monkeypatch.setattr(factory, "_request", lost)
    with pytest.raises(SessionFailed) as caught:
        _run(_transcribe(factory, _file(0, 7)))
    assert caught.value.reason == "abnormal_end"


def test_a_drain_while_serving_does_not_stop_a_file(factory):
    """The frontend collects faults this way every few seconds."""

    async def run():
        call = _start(factory, _file(0, 30))
        while not call.done():
            assert await factory.drain(0) == []
            await asyncio.sleep(0.1)
        assert len(factory._engine.names) == 30
        return call.result()

    assert _run(run()).text


def test_drain_waits_for_the_windows_and_teardown_cancels_them(factory):
    engine = factory._engine

    async def run():
        assert await factory.drain(_now()) == []
        engine.hold = asyncio.Event()
        call = _start(factory, _file(0, 30))
        waiting = _start(factory, _file(1, 30))
        await asyncio.sleep(0.5)
        assert await factory.drain(_now()) == []
        assert _now() == 0.5
        assert await factory.drain(_now() + 2) == []
        assert _now() == 2.5
        assert len(engine.running) == 8
        tasks = factory.teardown_all()
        assert len(tasks) == 8
        for file in (call, waiting):
            with pytest.raises(SessionFailed) as caught:
                await file
            assert caught.value.reason == "cancelled"
        assert _now() == 2.5
        assert all(task.done() for task in tasks)
        assert len(engine.aborts) == len(engine.names) == 8
        assert _is_idle(factory)
        with pytest.raises(SessionFailed, match="closed"):
            await _transcribe(factory, _numbered(16_000))

    _run(run())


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

    _run(run())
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
        factory._groups.clear()  # The timers ended with the event loop.
        tracemalloc.start()
        try:
            done = _run(_transcribe(factory, samples))
            assert done.processed_samples == size
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    window = 4 * 120 * RATE
    short, long = peak(1), peak(8)
    assert short < 18 * window
    # What grows is the transcript: here one label for each frame.
    assert long - short < window
