# SPDX-License-Identifier: Apache-2.0
"""The session factory of the whole-file mode: files only.

The frontend serves nothing without a session factory. This one names the
served locales and refuses every live stream. It declares no
``supports_transcribe_file``, so the frontend runs both of its file entries on
core's transcription service, which returns text without word times.

``supports_long_files`` declares :meth:`WholeFileSessionFactory.transcribe_file`,
which takes the files that service refuses: a file of any length, as the
overlapping windows of ``whole_file_windows``, each one engine request.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import aclosing
from typing import Any

import numpy as np
from vllm.engine.protocol import StreamingInput
from vllm.exceptions import (
    EngineFaultedError,
    MaxQueuedTokensError,
    QueueOverflowError,
)
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.exceptions import (
    EngineDeadError,
    EngineGenerateError,
    StreamAdmissionError,
)
from vllm_nemotron_asr_streaming.locales import default_locale
from vllm_nemotron_asr_streaming.session.errors import SessionFailed, SessionRefused
from vllm_nemotron_asr_streaming.session.factory import (
    ADMISSION_REFUSALS,
    REQUEST_ERRORS,
    RetirementUnestablishedError,
)
from vllm_nemotron_asr_streaming.session.segments import FileTranscript, SegmentReport

from vllm_parakeet_unified.whole_file_config import (
    ROW_BOUND,
    file_prompt,
    length_fault,
)
from vllm_parakeet_unified.whole_file_windows import Window, windows

logger = logging.getLogger(__name__)

NO_LIVE_STREAMS = (
    "a live stream is not supported for this model: the server transcribes "
    "whole files; serve the model without the architectures override for live "
    "streams"
)

#: Windows in the engine at once, over every file. It bounds the audio in memory
#: and how long a short file waits for a step of windows.
MAX_WINDOWS = 8
#: From a window's first submission to its last label.
WINDOW_SECONDS = 120.0
#: The wait before a refused window is submitted again: doubled each time.
FIRST_RETRY_SECONDS, LONGEST_RETRY_SECONDS = 0.1, 1.0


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
        #: First come, first served.
        self._places = asyncio.Semaphore(MAX_WINDOWS)
        #: The engine requests that have not ended, one a window.
        self._requests: set[asyncio.Task[list[int]]] = set()
        #: A request ended and may still hold its slot (:meth:`_settle`).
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
        been closed and the abort of each unfinished one submitted."""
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
        waiting = windows(samples)
        parts: list[list[int] | None] = []

        # Few workers a file, not one task a window: files then take turns at the
        # places, however long they are.
        async def work() -> None:
            for window in waiting:
                index = len(parts)
                parts.append(None)
                async with self._places:
                    parts[index] = await self._transcribe(samples, window)

        caller = asyncio.current_task()
        assert caller is not None
        cancellations = caller.cancelling()
        failure: BaseException | None = None
        try:
            async with asyncio.TaskGroup() as group:
                # Awaited here: Python 3.12's group cancels its caller when a task
                # fails, and takes that back only if it was still in this block.
                await asyncio.wait(
                    [group.create_task(work()) for _ in range(MAX_WINDOWS)]
                )
        except BaseExceptionGroup as failures:
            failure = failures.exceptions[0]
        if caller.cancelling() > cancellations:
            # The group reports a window's error before the caller's cancellation.
            raise asyncio.CancelledError
        if failure is not None:
            raise failure
        labels: list[int] = []
        for part in parts:
            if part is None:
                raise SessionFailed("abnormal_end", "a window has no transcript")
            labels += part
        # Decoded once: a word can continue over a cut.
        text = self._tokenizer().decode(labels, skip_special_tokens=True)
        final = SegmentReport(0, text, "terminal", len(samples))
        return FileTranscript((final,) if text else (), text, None, len(samples))

    def _tokenizer(self) -> Any:
        from vllm.tokenizers import cached_tokenizer_from_config

        return cached_tokenizer_from_config(self._model_config)

    async def _transcribe(self, samples: np.ndarray, window: Window) -> list[int]:
        """The kept labels of ``window``. The request runs in a task of its own,
        cancelled at most once: a second cancellation could interrupt the abort
        that ``generate`` submits."""
        if self.closed:
            raise SessionFailed("cancelled", "the session factory is closed")
        task = asyncio.ensure_future(self._request(samples, window))
        self._requests.add(task)
        task.add_done_callback(self._requests.discard)
        late = True
        try:
            await asyncio.wait({task}, timeout=WINDOW_SECONDS)
            late = not task.done()
        finally:
            await _end(task)
        if late:
            raise SessionFailed(
                "abnormal_end", f"a window did not end within {WINDOW_SECONDS:.0f} s"
            )
        if task.cancelled():
            raise SessionFailed("cancelled", "a window's request was cancelled")
        error = task.exception()
        if error is not None:
            raise _session_error(error) from error
        return task.result()

    async def _request(self, samples: np.ndarray, window: Window) -> list[int]:
        """One engine request, submitted again while the engine has no free
        slot. Core refuses a request for that reason only before it has admitted
        it, so no admitted window is sent twice."""
        admitted = False
        params = SamplingParams(
            temperature=0,
            max_tokens=ROW_BOUND,
            output_kind=RequestOutputKind.DELTA,
            detokenize=False,
            extra_args=window.extra_args,
        )
        token = int(self._model_config.hf_config.audio_chunk_token_id)

        async def inputs() -> Any:
            # Core reads the input after it has admitted the request, so a
            # refused one copies no audio.
            nonlocal admitted
            admitted = True
            audio = np.array(samples[window.start : window.stop])
            yield StreamingInput(prompt=file_prompt(audio, token))

        clock = asyncio.get_running_loop().time
        deadline, delay = clock() + WINDOW_SECONDS, FIRST_RETRY_SECONDS
        while True:
            if self._retirement_failed:
                raise SessionRefused(
                    "retirement_failed",
                    "an earlier request may still hold its slot; the server takes "
                    "no long file until it restarts",
                )
            labels: list[int] = []
            reason, finished = None, False
            name = f"window-{uuid.uuid4()}"
            try:
                async with aclosing(
                    self._engine.generate(inputs(), params, name)
                ) as outputs:
                    async for output in outputs:
                        finished = output.finished
                        for completion in output.outputs:
                            labels += completion.token_ids
                            reason = completion.finish_reason
                            if reason == "error":
                                raise SessionFailed(
                                    "abnormal_end", "a window failed in the engine"
                                )
                if not finished:
                    raise RetirementUnestablishedError(f"{name} did not finish")
            except BaseException as error:
                self._settle(name, error, finished or _has_retired(error, admitted))
                if (
                    admitted
                    or not isinstance(error, StreamAdmissionError)
                    or error.reason != "active_limit"
                    or clock() + delay >= deadline
                ):
                    raise
            else:
                break
            # Outside the handler, so that a cancellation here has no context.
            await asyncio.sleep(delay)
            delay = min(2 * delay, LONGEST_RETRY_SECONDS)
        if reason != "stop":
            raise SessionFailed("abnormal_end", f"a window ended with {reason!r}")
        return labels

    def _settle(self, name: str, error: BaseException, retired: bool) -> None:
        """Log and keep the fault that a request's end leaves for ``drain``, as
        the live mode's factory does: an error that no caller receives, or an end
        after which core may still hold the slot, because the abort was not
        submitted.

        The second kind also refuses every later window. Nothing here can free
        that slot. The frontend answers a fault from ``drain`` with an orderly
        restart, which does, and until then each failed abort would take another
        slot from the files that core's own route still serves."""
        if self.closed:
            return
        if retired:
            request = asyncio.current_task()
            assert request is not None
            # A request is cancelled only when no caller waits for its result.
            if not request.cancelling() or isinstance(
                error, (asyncio.CancelledError, SessionFailed, *ADMISSION_REFUSALS)
            ):
                return
        else:
            self._retirement_failed = True
            if isinstance(error, asyncio.CancelledError):
                error = RetirementUnestablishedError(
                    f"{name}: the abort of the request was interrupted"
                )
        logger.warning("%s ended with a fault: %r", name, error, exc_info=error)
        self._faults.append(error)

    async def drain(self, deadline: float) -> list[BaseException]:
        """Wait for the windows in flight until ``deadline``, and return each
        fault (:meth:`_settle`) once.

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
        tasks = set(self._requests)
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        return tasks


async def _end(task: asyncio.Task[Any]) -> None:
    """Cancel ``task`` unless it has ended or is cancelled already, and wait
    until it has ended, whatever cancels the waiter meanwhile."""
    if task.done():
        return
    if not task.cancelling():
        task.cancel()
    cancelled: BaseException | None = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as error:
            cancelled = error
    if not task.cancelled():
        task.exception()  # ``_settle`` has kept it.
    if cancelled is not None:
        raise cancelled


def _has_retired(error: BaseException, admitted: bool) -> bool:
    """Whether ``error``, with which ``generate`` ended, shows that core has
    ended the request or has its abort: the rule of the live mode's sessions. A
    cancellation with a context interrupted something, perhaps the abort."""
    if isinstance(error, asyncio.CancelledError):
        return error.__context__ is None
    if isinstance(error, (EngineDeadError, SessionFailed, *REQUEST_ERRORS)):
        return True
    if isinstance(error, EngineGenerateError):
        return admitted
    return not admitted and isinstance(error, (*ADMISSION_REFUSALS, EngineFaultedError))


def _session_error(error: BaseException) -> BaseException:
    """``error`` of a window as the session errors that the frontend reads."""
    if isinstance(error, StreamAdmissionError):
        return SessionRefused(error.reason, str(error))
    if isinstance(error, (QueueOverflowError, MaxQueuedTokensError)):
        return SessionRefused("capacity", str(error))
    if isinstance(error, EngineDeadError):
        return SessionFailed("engine_dead")
    if isinstance(error, REQUEST_ERRORS):
        return SessionFailed("rejected_input", str(error))
    if isinstance(error, (SessionFailed, SessionRefused)):
        return error
    return SessionFailed("abnormal_end", f"a window failed: {error!r}")
