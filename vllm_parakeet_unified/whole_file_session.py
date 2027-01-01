# SPDX-License-Identifier: Apache-2.0
"""The session factory of the whole-file mode: files only.

The frontend serves nothing without a session factory. This one names the
served locales and refuses every live stream. It declares no
``supports_transcribe_file``, so the frontend runs both of its file entries on
core's transcription service, which returns text without word times.

``supports_long_files`` declares :meth:`WholeFileSessionFactory.transcribe_file`,
which takes the files that service refuses: a file of any length, as the
overlapping windows of ``whole_file_windows``, each one engine request.

The windows of all files reach the engine in groups. A step has a large fixed
cost, so windows that enter one step together cost much less than one by one, and
a short file waits for the steps of windows that are already in the engine.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import numpy as np
from vllm.exceptions import (
    GenerationError,
    GracefulHTTPError,
    MaxQueuedTokensError,
    QueueOverflowError,
    RetryableRequestError,
    VLLMClientError,
)
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.exceptions import EngineDeadError, EngineGenerateError
from vllm_nemotron_asr_streaming.locales import default_locale
from vllm_nemotron_asr_streaming.session.errors import SessionFailed, SessionRefused
from vllm_nemotron_asr_streaming.session.factory import (
    REQUEST_ERRORS,
    RetirementUnestablishedError,
)
from vllm_nemotron_asr_streaming.session.segments import FileTranscript, SegmentReport

from vllm_parakeet_unified.whole_file_config import (
    ROW_BOUND,
    file_prompt,
    length_fault,
)
from vllm_parakeet_unified.whole_file_serving import ParakeetUnifiedWholeFileForRNNT
from vllm_parakeet_unified.whole_file_windows import Window, windows

logger = logging.getLogger(__name__)

NO_LIVE_STREAMS = (
    "a live stream is not supported for this model: the server transcribes "
    "whole files; serve the model without the architectures override for live "
    "streams"
)

#: The windows of a group and the groups that may count at once: while the server
#: has only long files, and while it also has ordinary ones, which then wait for
#: at most one small group.
ALONE, SHARED = (8, 2), (4, 1)
#: The server has only long files this long after the last ordinary one.
QUIET_SECONDS = 10.0
#: A group counts this long after its last window ended, so that files which wait
#: for the same step reach the engine before the next group.
SETTLE_SECONDS = 0.3
#: From a window's submission to its last label.
WINDOW_SECONDS = 120.0


@dataclass(eq=False)
class _Group:
    """Windows submitted together."""

    #: The engine held no window before it, and none of its own has ended: its
    #: first window runs alone, and a second group would be split between steps.
    cold: bool
    #: Its windows that have not ended.
    live: int = 0


class _File:
    """One call of ``transcribe_file``: its windows and what they returned."""

    def __init__(self, samples: np.ndarray) -> None:
        self.samples = samples
        self._windows = windows(samples)
        #: The window to submit next. Only its cut has been read.
        self.next = next(self._windows, None)
        #: The labels of each submitted window.
        self.parts: list[list[int]] = []
        self.requests: set[asyncio.Task[list[int]]] = set()
        self.error: BaseException | None = None
        #: What :meth:`fail` kept.
        self.failure: BaseException | None = None
        #: The engine's death, if ``failure`` reports it.
        self.death: EngineDeadError | None = None
        #: Every window has its labels, or ``error`` is set. A cancellation of the
        #: caller, which awaits this, cancels it at once.
        self.ended: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    def take(self) -> Window:
        window = self.next
        assert window is not None
        self.next = next(self._windows, None)
        return window

    def fail(self, error: BaseException) -> bool:
        """Keep ``error``, which the engine returned for a window, as the one to
        report, unless an earlier one is kept. The window's request ends later, once
        it is aborted, and another window can fail meanwhile. The engine's death
        replaces any other error, because the frontend acts on it. Returns whether
        the file reports ``error``."""
        if self.ended.done():
            return False
        if self.failure is None or isinstance(error, EngineDeadError):
            self.failure = _reported(error)
            return True
        return False

    def end(self, error: BaseException | None = None) -> None:
        """End the file, with the error that :meth:`fail` kept instead of
        ``error`` if there is one."""
        if not self.ended.done():
            self.error = error if self.failure is None else self.failure
            self.ended.set_result(None)


class WholeFileSessionFactory:
    """The frontend's view of a server that transcribes files."""

    supports_long_files = True

    def __init__(self, engine_client: Any, model_config: Any) -> None:
        self._engine = engine_client
        self._model_config = model_config
        locales = dict(model_config.hf_config.prompt_dictionary)
        self.locales: frozenset[str] = frozenset(locales)
        self.default_locale: str | None = default_locale(locales)
        self.closed = False
        #: The files with windows to submit. They take turns, a window each.
        self._turns: deque[_File] = deque()
        #: The groups that count.
        self._groups: set[_Group] = set()
        #: The engine requests that have not ended, one a window.
        self._requests: set[asyncio.Task[list[int]]] = set()
        #: A request ended and may still hold its slot (:meth:`_retire`).
        self._retirement_failed = False
        #: What the next ``drain`` returns.
        self._faults: list[BaseException] = []

    async def open(self, *, locale: str, **options: Any) -> Any:
        """Refuse the stream: no request reaches the engine."""
        del locale, options
        raise SessionRefused("live_stream", NO_LIVE_STREAMS)

    async def transcribe_file(
        self, samples: np.ndarray, *, locale: str
    ) -> FileTranscript:
        """Transcribe one-dimensional float32 ``samples`` at 16 kHz, an array or
        a memory map of any length: the whole transcript in one final, or an
        error. When it returns or raises, every engine request of the file has
        ended and the abort of each unfinished one has been submitted."""
        if locale not in self.locales:
            raise SessionRefused("locale", f"locale {locale!r} is not served")
        if (
            not isinstance(samples, np.ndarray)
            or samples.dtype != np.float32
            or samples.ndim != 1
        ):
            raise ValueError("samples is not a one-dimensional float32 array")
        if not len(samples):
            raise ValueError(length_fault(0))
        file = _File(samples)
        self._turns.append(file)
        self._submit_groups()
        try:
            try:
                await file.ended
            finally:
                if file in self._turns:
                    self._turns.remove(file)
                for request in file.requests:
                    _cancel(request)
                await _wait(file.requests)
        except asyncio.CancelledError:
            if file.death is not None and not self.closed:
                self._keep_fault("a cancelled file", file.death)
            raise
        if file.error is not None:
            raise file.error
        # Decoded once: a word can continue over a cut.
        labels = [label for part in file.parts for label in part]
        text = self._tokenizer().decode(labels, skip_special_tokens=True)
        final = SegmentReport(0, text, "terminal", len(samples))
        return FileTranscript((final,) if text else (), text, None, len(samples))

    def _tokenizer(self) -> Any:
        from vllm.tokenizers import cached_tokenizer_from_config

        return cached_tokenizer_from_config(self._model_config)

    # ---------------------------------------------------------------- groups

    def _submit_groups(self) -> None:
        """Submit the groups that may start now: the one place that decides which
        windows go next. It runs when a file arrives, :data:`SETTLE_SECONDS` after
        each window's end, and at a teardown. After a teardown or a failed abort it
        ends the files that wait instead."""
        while self._turns:
            if (refusal := self._refusal()) is not None:
                self._turns.popleft().end(refusal)
                continue
            quiet = time.monotonic() - ParakeetUnifiedWholeFileForRNNT.last_file_at
            size, most = ALONE if quiet > QUIET_SECONDS else SHARED
            if len(self._groups) >= most or any(g.cold for g in self._groups):
                return
            group = _Group(cold=not any(g.live for g in self._groups))
            while group.live < size and self._turns:
                file = self._turns.popleft()
                self._submit(file, file.take(), group)
                if file.next is not None:
                    self._turns.append(file)
            self._groups.add(group)

    def _refusal(self) -> BaseException | None:
        """Why no window may start, if so."""
        if self.closed:
            return SessionFailed("cancelled", "the session factory is closed")
        if self._retirement_failed:
            return SessionRefused(
                "retirement_failed",
                "an earlier request may still hold its slot; the server takes no "
                "long file until it restarts",
            )
        return None

    def _submit(self, file: _File, window: Window, group: _Group) -> None:
        """Start the request of ``window``, in a task of its own."""
        index = len(file.parts)
        file.parts.append([])
        group.live += 1
        request = asyncio.ensure_future(self._request(file, window))
        self._requests.add(request)
        file.requests.add(request)
        loop = asyncio.get_running_loop()
        deadline = loop.call_later(WINDOW_SECONDS, _cancel, request)

        def ended(request: asyncio.Task[list[int]]) -> None:
            deadline.cancel()
            self._requests.discard(request)
            file.requests.discard(request)
            if (error := self._window_error(request)) is not None:
                file.end(error)
            else:
                file.parts[index] = request.result()
                if file.next is None and not file.requests:
                    file.end()
            group.live -= 1
            loop.call_later(SETTLE_SECONDS, self._settled, group, not group.live)

        request.add_done_callback(ended)

    def _settled(self, group: _Group, ended: bool) -> None:
        group.cold = False
        if ended:
            self._groups.discard(group)
        self._submit_groups()

    def _window_error(self, request: asyncio.Task[list[int]]) -> BaseException | None:
        """What the end of ``request`` means for a file that waits for it."""
        if request.cancelled():
            # Nothing else cancels a window of a file that has not ended.
            if self.closed:
                return SessionFailed("cancelled", "a window's request was cancelled")
            return SessionFailed(
                "abnormal_end", f"a window did not end within {WINDOW_SECONDS:.0f} s"
            )
        if (error := request.exception()) is None:
            return None
        return _reported(error)

    # --------------------------------------------------------------- requests

    async def _request(self, file: _File, window: Window) -> list[int]:
        """The kept labels of ``window``, by one engine request. Core queues it
        while no slot is free, so it is sent once."""
        params = SamplingParams(
            temperature=0,
            max_tokens=ROW_BOUND,
            output_kind=RequestOutputKind.DELTA,
            detokenize=False,
            extra_args=window.extra_args,
        )
        token = int(self._model_config.hf_config.audio_chunk_token_id)
        prompt = file_prompt(np.array(file.samples[window.start : window.stop]), token)
        name = f"window-{uuid.uuid4()}"
        labels: list[int] = []
        reason, finished = None, False
        try:
            async for output in self._engine.generate(prompt, params, name):
                finished = output.finished
                for completion in output.outputs:
                    labels += completion.token_ids
                    reason = completion.finish_reason
            if not finished:
                raise SessionFailed("abnormal_end", "a window did not finish")
        except BaseException as error:
            if isinstance(error, Exception):
                file.fail(error)
            await self._retire(file, name, error)
            raise
        if reason == "stop":
            return labels
        if reason == "abort":
            # Nothing here aborts a request whose output is still read, so the
            # engine did. While it shuts down it ends every new request so, and
            # without a shutdown timeout the running ones too.
            failure: Exception = SessionRefused(
                "engine_shutting_down", "the engine aborted a window's request"
            )
        else:
            failure = SessionFailed("abnormal_end", f"a window ended with {reason!r}")
        file.fail(failure)
        raise failure

    async def _retire(self, file: _File, name: str, error: BaseException) -> None:
        """Abort a request of ``file`` that ended with ``error`` before it finished, and
        return when the abort has been submitted or has failed.

        ``generate`` aborts too, but not where a cancellation reaches it while it
        still sends the request. The abort runs in a task of its own, because this
        one can be cancelled at any time.

        After a failed abort core may keep the slot. The fault is then logged and
        kept for ``drain``, and every later window is refused, as the live mode's
        factory does. Nothing here can free that slot. The frontend answers a fault
        from ``drain`` with an orderly restart, which does, and until then each
        failed abort would take another slot from the files that core's own route
        still serves."""
        if isinstance(error, EngineDeadError):
            fault: BaseException | None = error
        else:
            abort = asyncio.ensure_future(self._abort(name))
            with suppress(asyncio.CancelledError):  # ``error`` is raised instead.
                await _wait([abort])
            fault = abort.result() or _failed_abort(name, error)
        if fault is None or self.closed:
            return
        if not isinstance(fault, EngineDeadError):
            self._retirement_failed = True
        elif file.fail(fault):
            file.death = fault  # The caller receives it, unless it is cancelled.
            return
        self._keep_fault(name, fault)

    def _keep_fault(self, name: str, fault: BaseException) -> None:
        """Log ``fault`` and keep it for the next ``drain``."""
        logger.warning("%s ended with a fault: %r", name, fault, exc_info=fault)
        self._faults.append(fault)

    async def _abort(self, name: str) -> BaseException | None:
        """Submit the abort of ``name``; what it raised. Core ignores a request
        that it does not hold."""
        try:
            await self._engine.abort(name)
        except Exception as error:
            return error
        return None

    async def drain(self, deadline: float) -> list[BaseException]:
        """Wait for the windows in flight until ``deadline``, and return each
        fault (:meth:`_retire`) once.

        A file still running can submit further windows meanwhile, and has to: the
        frontend also calls this every few seconds while it serves. At shutdown it
        cancels every file first, and a cancelled file submits none."""
        if self._requests:
            timeout = max(0.0, deadline - time.monotonic())
            await asyncio.wait(self._requests, timeout=timeout)
        faults, self._faults = self._faults, []
        return faults

    def teardown_all(self) -> set[Any]:
        """Submit no more windows and cancel those in flight."""
        self.closed = True
        self._submit_groups()  # It refuses the files that wait.
        tasks = set(self._requests)
        for task in tasks:
            _cancel(task)
        return tasks


def _cancel(task: asyncio.Task[Any]) -> None:
    """Cancel ``task`` unless it is cancelled already: a second cancellation could
    interrupt the abort that ``generate`` submits."""
    if not task.cancelling():
        task.cancel()


async def _wait(tasks: Iterable[asyncio.Task[Any]]) -> None:
    """Wait until every one of ``tasks`` has ended, whatever cancels the waiter
    meanwhile, and raise that cancellation afterwards."""
    cancelled: BaseException | None = None
    while pending := [task for task in tasks if not task.done()]:
        try:
            await asyncio.wait(pending)
        except asyncio.CancelledError as error:
            cancelled = error
    if cancelled is not None:
        raise cancelled


#: What ``generate`` raises once its own abort, if it needed one, is submitted.
_GENERATE_ERRORS = (
    EngineGenerateError,
    GenerationError,
    GracefulHTTPError,
    SessionFailed,
    VLLMClientError,
)


def _failed_abort(name: str, error: BaseException) -> BaseException | None:
    """The failure of ``generate``'s own abort, if ``error`` shows one: core raises
    it in place of the request's error, and a cancellation with a context
    interrupted it. Core forgets the request before it submits the abort, so
    another abort of ``name`` then does nothing and raises nothing."""
    if isinstance(error, asyncio.CancelledError):
        if error.__context__ is None:
            return None
        return RetirementUnestablishedError(
            f"{name}: the abort of the request was interrupted"
        )
    return None if isinstance(error, _GENERATE_ERRORS) else error


def _reported(error: BaseException) -> BaseException:
    """``error`` of a window as its file reports it."""
    reported = _session_error(error)
    if reported is not error:
        reported.__cause__ = error
    return reported


def _session_error(error: BaseException) -> BaseException:
    """``error`` of a window as the session errors that the frontend reads."""
    if isinstance(error, (QueueOverflowError, MaxQueuedTokensError)):
        return SessionRefused("capacity", str(error))
    if isinstance(error, RetryableRequestError):
        # Core's answer to a new request while it is paused.
        return SessionRefused("engine_paused", str(error))
    if isinstance(error, EngineDeadError):
        return SessionFailed("engine_dead")
    if isinstance(error, REQUEST_ERRORS):
        return SessionFailed("rejected_input", str(error))
    if isinstance(error, (SessionFailed, SessionRefused)):
        return error
    return SessionFailed("abnormal_end", f"a window failed: {error!r}")
