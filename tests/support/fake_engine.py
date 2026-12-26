# SPDX-License-Identifier: Apache-2.0
# Copied from vllm-nemotron-asr-streaming-plugin c201f17,
# tests/support/fake_engine.py, trimmed to what this suite uses
"""An in-process double of the target core's persistent-state stream.

It models what the ``session`` design states about the target core
(``pdtgct/vllm`` at ``9503e3b878``): ``AsyncLLM.generate(input_generator,
sampling_params, request_id)`` on an engine client whose ``persistent_state``
is ``True``. Line references are to that core: ``AL``
``vllm/v1/engine/async_llm.py``, ``OP`` ``vllm/v1/engine/output_processor.py``.

* **Validation and admission before the first read** (AL 670-870): refused
  sampling parameters raise ``VLLMValidationError``; a dead engine raises
  ``EngineDeadError``; ``check_admission`` raises ``EngineFaultedError``,
  ``QueueOverflowError`` or ``MaxQueuedTokensError`` before the stream is
  registered; then the stream is registered and core's admission call runs.
  If that call raises (or is cancelled) the admission awaits a compensating
  abort and re-raises (AL 856-864); a refusal raises
  ``StreamAdmissionError(reason)``. Only then does core's input task start
  reading the input generator.
* **Read-ahead.** The input task advances the generator only with a credit in
  hand, up to ``credits`` (``max_pending_stream_inputs``, default 8); a credit
  returns when the consumer takes a turn end (AL 114-126, OP 115-173).
* **Outputs.** A turn end is an output with ``finished=False`` whose completion
  has a finish reason; a terminal output has ``finished=True``. Core frees a
  stream's slot before it publishes a terminal output, and an error discards
  undelivered outputs (OP 140-142).
* **``generate()``'s handlers** (AL 1001-1052): cancellation awaits the abort
  send, then re-raises; ``EngineDeadError`` re-raises without an abort; a
  request error (``VLLMClientError``, ``GracefulHTTPError``,
  ``GenerationError``) awaits the abort when the stream was registered, then
  re-raises; an input-stream error awaits the abort, then raises its cause;
  anything else awaits the abort, then raises ``EngineGenerateError`` from it.
  ``finally`` cancels the input task (``q.close()``), which core may resume
  inside the session's generator with ``CancelledError``.

A test scripts the engine with *outcomes*, one entry per input read, in read
order (an entry may be a list emitted in order; ``default`` applies after the
list; ``close_outcome`` answers the close):

* ``Park(label_ids, text)``: the unit's completion report: its labels and
  text, finish reason ``stop`` (core's ``INPUT_COMPLETE``), not finished.
* ``TurnEnd(finish_reason, text)``: a non-finished output with another finish
  reason.
* ``Text(label_ids, text)``: output without a finish reason.
* ``Finish(finish_reason, text)``: the terminal output (``finished=True``).
* ``RequestError(exception)``: core refuses the input: the slot is freed and
  ``generate()`` raises the request error after its abort.
* ``Fail(exception)``: the output handler propagates ``exception``; the slot is
  still held, and ``generate()`` raises ``EngineGenerateError`` after its abort.
* ``Die()``: the engine dies; every stream gets ``EngineDeadError``.
* ``Silent()``: no output (the unit stays outstanding).

Controls for tests: ``hold_abort`` / ``fail_abort`` (and the per-request
``abort_gates``, the seam's ``slow_engine_abort`` / ``fail_engine_abort``)
hold or fail the abort send ``generate()`` awaits; ``pause_generation``,
``shutdown``, ``operator_abort`` and ``abort_idle`` end held streams with an
``abort`` finish; ``kill`` kills the engine. ``held`` is the set of caller IDs
whose stream core still holds; ``engine_calls`` and ``events`` record what the
engine did.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from support.card import BLANK

ROW_WIDTH = 17_927

#: The ``token_values`` row the double gives a label a test does not script:
#: ``(confidence, frame)``. A control token's row is ``(0.0, -1.0)``.
DEFAULT_VALUE = (0.5, 0.0)
CONTROL_VALUE = (0.0, -1.0)

#: The label count a fake engine and a fake served configuration use when a
#: test does not name one. The session tests run once per layout (see
#: ``tests/session/conftest.py``) so a session that hard-codes the card's or
#: the default fixture's control-token IDs fails under the other layout.
DEFAULT_BLANK = BLANK


def vx() -> SimpleNamespace:
    """The target core's types the double uses, imported on first use so this
    module imports without vLLM."""
    from vllm import exceptions as ve
    from vllm.engine.protocol import StreamingInput
    from vllm.outputs import CompletionOutput, RequestOutput
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine import exceptions as ee

    return SimpleNamespace(
        VLLMClientError=ve.VLLMClientError,
        VLLMValidationError=ve.VLLMValidationError,
        GracefulHTTPError=ve.GracefulHTTPError,
        GenerationError=ve.GenerationError,
        RetryableRequestError=ve.RetryableRequestError,
        QueueOverflowError=ve.QueueOverflowError,
        MaxQueuedTokensError=ve.MaxQueuedTokensError,
        EngineFaultedError=ve.EngineFaultedError,
        EngineDeadError=ee.EngineDeadError,
        EngineGenerateError=ee.EngineGenerateError,
        StreamAdmissionError=ee.StreamAdmissionError,
        StreamingInput=StreamingInput,
        CompletionOutput=CompletionOutput,
        RequestOutput=RequestOutput,
        RequestOutputKind=RequestOutputKind,
        SamplingParams=SamplingParams,
    )


# ---------------------------------------------------------------- outcomes


@dataclass
class Park:
    """A unit's completion report: its labels and text, finish reason
    ``stop`` (``INPUT_COMPLETE``), not finished."""

    label_ids: tuple[int, ...] = ()
    text: str = ""
    delay: float = 0.0
    #: Emit the labels and text without a finish reason, then the report, as
    #: two outputs (not a completion report: the lease fails).
    split: bool = False
    #: Put a control token (``blank + 1``) at the end of the report's tokens.
    park_token: bool = False
    #: ``token_values`` rows ``(confidence, frame)`` for ``label_ids``;
    #: ``None``: ``DEFAULT_VALUE`` for each label.
    values: tuple[tuple[float, float], ...] | None = None
    #: Give one ``token_values`` row fewer than ``token_ids``.
    misaligned: bool = False


@dataclass
class TurnEnd:
    """A turn end (``finished=False``) with ``finish_reason``."""

    finish_reason: str = "length"
    text: str = ""
    delay: float = 0.0


@dataclass
class Text:
    """Label tokens and delta text without a finish reason."""

    label_ids: tuple[int, ...] = ()
    text: str = ""
    delay: float = 0.0
    values: tuple[tuple[float, float], ...] | None = None


@dataclass
class Finish:
    """The terminal output (``finished=True``)."""

    finish_reason: str = "stop"
    text: str = ""
    delay: float = 0.0


@dataclass
class RequestError:
    """Core refuses the input: it frees the stream and ``generate()`` raises
    ``exception`` (a request error) after its abort."""

    exception: BaseException
    delay: float = 0.0


@dataclass
class Fail:
    """The output handler propagates ``exception`` to the stream; core still
    holds it until ``generate()``'s abort."""

    exception: BaseException
    delay: float = 0.0


@dataclass
class Die:
    delay: float = 0.0


@dataclass
class Silent:
    """The unit's report never arrives; core publishes in input order, so
    nothing scripted after it (later reports, the close's end) arrives
    either."""


# --------------------------------------------------------------- recording


@dataclass
class GenerateCall:
    request_id: str
    prompt: Any
    sampling_params: Any
    kwargs: dict[str, Any]


class _InputStreamError(Exception):
    """Core's ``InputStreamError`` (AL 129-138): wraps an exception from the
    input task so ``generate()`` raises its cause."""

    def __init__(self, cause: Exception) -> None:
        self.cause = cause
        super().__init__(str(cause))


class _Collector:
    """Core's ``StreamingInputOutputCollector`` for an input-driven stream,
    reduced: an exception ends the stream behind the outputs it holds
    (PSTATE-END-011), and nothing is put after it; taking a completion
    report returns a credit."""

    def __init__(self) -> None:
        self.items: deque[Any] = deque()
        self.ready = asyncio.Event()
        self.credits: asyncio.Semaphore | None = None

    def put(self, item: Any) -> None:
        if self.items and isinstance(self.items[-1], BaseException):
            return
        self.items.append(item)
        self.ready.set()

    async def get(self) -> Any:
        while not self.items:
            self.ready.clear()
            await self.ready.wait()
        item = self.items.popleft()
        if isinstance(item, BaseException):
            raise item
        if self.credits is not None and is_turn_end(item):
            self.credits.release()
        return item


@dataclass
class FakeStream:
    request_id: str
    collector: _Collector = field(default_factory=_Collector)
    inputs: list[Any] = field(default_factory=list)
    #: The output processor tracks the stream (AL ``has_request``).
    registered: bool = False
    #: Core holds the stream's slot (counts against its active limit).
    held: bool = False
    admitted: bool = False
    input_exhausted: bool = False
    first_read: bool = False
    input_task: asyncio.Task | None = None
    #: The ``generate()`` body has exited.
    generator_exited: bool = False
    #: The latest emission: core publishes a stream's reports in input
    #: order (PSTATE-REPORT-004), so each emission waits for the one before.
    emit_tail: asyncio.Future | None = None
    #: A ``Silent`` outcome was emitted: later emissions are held.
    stuck: bool = False


def is_turn_end(output: Any) -> bool:
    """OP ``_is_chunk_boundary``: a finish reason on an unfinished output."""
    return not getattr(output, "finished", True) and any(
        c.finish_reason is not None for c in output.outputs
    )


# ------------------------------------------------------------------- gates


@dataclass
class Gate:
    """A parked call: ``park`` waits for ``release()``; ``exc`` then makes the
    call raise. Duck-compatible with ``vllm_riva_frontend_dev.Block``."""

    exc: BaseException | None = None
    entered: asyncio.Event = field(default_factory=asyncio.Event)
    released: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def then(self) -> Any:
        return SimpleNamespace(exc=self.exc)

    async def park(self) -> None:
        self.entered.set()
        await self.released.wait()

    def release(self) -> None:
        self.released.set()


async def perform(block: Any) -> Any:
    """Park on ``block`` (a ``Gate`` or a ``vllm_riva_frontend_dev.Block``,
    duck-typed so this module imports no frontend), then do what it says:
    raise the exception of a ``Raise``, else return the value of a
    ``Return``."""
    await block.park()
    then = getattr(block, "then", None)
    exc = getattr(then, "exc", None)
    if exc is not None:
        raise exc
    return getattr(then, "value", None)


_GENERATE_KEYWORDS = frozenset(
    {
        "prompt_text",
        "lora_request",
        "tokenization_kwargs",
        "trace_headers",
        "priority",
        "data_parallel_rank",
        "session_id",
        "kv_hints",
        "reasoning_ended",
        "reasoning_parser_kwargs",
    }
)


class FakeEngine:
    """The engine double. See the module docstring."""

    def __init__(
        self,
        *,
        blank: int | None = None,
        persistent_state: bool = True,
        outcomes: list[Any] | None = None,
        default: Any = None,
        close_outcome: Any = None,
        admission: Any = None,
        admission_delay: float = 0.0,
        first_read_delay: float = 0.0,
        credits: int = 8,
        max_active: int | None = None,
        refuse_input_at: int | None = None,
        end_at_first_read: Any = None,
    ) -> None:
        blank = DEFAULT_BLANK if blank is None else blank
        self.blank = blank
        self.park_id = blank + 1
        self.persistent_state = persistent_state
        self.outcomes = list(outcomes or [])
        self.default = default if default is not None else Park()
        self.close_outcome = close_outcome if close_outcome is not None else Finish()
        #: None (admit), "hang" (the admission call never returns), "end"
        #: (admitted, then a terminal ``abort`` before the first read), a
        #: refusal reason, or an exception instance. ``EngineFaultedError``,
        #: ``QueueOverflowError``, ``MaxQueuedTokensError``,
        #: ``VLLMValidationError`` and ``EngineDeadError`` are raised before the
        #: stream is registered; any other exception by the admission call.
        self.admission = admission
        self.admission_delay = admission_delay
        self.first_read_delay = first_read_delay
        self.credit_limit = credits
        #: ``--max-num-active-seqs``: refuse with ``active_limit`` at this many
        #: held streams.
        self.max_active = max_active
        #: Core's frontend refuses the input at this read position
        #: (``VLLMValidationError`` from the input task).
        self.refuse_input_at = refuse_input_at
        #: Published just before the first read (the open race, SESS-OPEN-003).
        self.end_at_first_read = end_at_first_read
        self.paused = False
        self.errored = False
        self._dead: asyncio.Event | None = None

        self.generate_calls: list[GenerateCall] = []
        self.streams: dict[str, FakeStream] = {}
        self.inputs: list[Any] = []
        self.sampling_params: list[Any] = []
        #: Caller IDs, once per abort send ``generate()`` or admission began.
        self.aborted: list[str] = []
        #: Abort sends that were interrupted by a cancellation.
        self.interrupted_aborts: list[str] = []
        self.engine_calls: dict[str, list[str]] = {}
        self.events: list[tuple] = []
        self.unexpected: list[str] = []
        #: Gates on the abort send of one request's ``generate()``, and on the
        #: next ones whatever their request.
        self.abort_gates: dict[str, Any] = {}
        self.next_abort_gates: list[Any] = []
        #: Gates on the next admission call (parked while core admits).
        self.open_gates: list[Any] = []
        #: Refusal reasons for the next admissions.
        self.refusals: list[str] = []
        #: Gates on the next unit outcome of one request.
        self.outcome_gates: dict[str, Any] = {}
        #: Outcomes for the next unit reads of one request, before
        #: ``outcomes`` and ``default`` (the seam's ``script_unit``).
        self.scripted: dict[str, deque[Any]] = {}
        #: Tasks currently parked in an abort send.
        self.in_handler: set[asyncio.Task] = set()
        #: Called with the GenerateCall when the generate body starts running.
        self.on_generate_started: Callable[[GenerateCall], None] | None = None

    # ------------------------------------------------------------ plumbing

    def __getattr__(self, name: str) -> Any:
        # The session uses only ``generate`` and ``persistent_state``.
        if name.startswith("__"):
            raise AttributeError(name)
        self.unexpected.append(name)
        raise AttributeError(name)

    @property
    def dead(self) -> asyncio.Event:
        if self._dead is None:
            self._dead = asyncio.Event()
            if self.errored:
                self._dead.set()
        return self._dead

    @property
    def held(self) -> set[str]:
        return {rid for rid, s in self.streams.items() if s.held}

    def only(self) -> FakeStream:
        assert len(self.streams) == 1, list(self.streams)
        return next(iter(self.streams.values()))

    def stream(self, request_id: str | None = None) -> FakeStream:
        return self.streams[request_id] if request_id else self.only()

    def last_id(self) -> str:
        return self.generate_calls[-1].request_id

    def _log(self, *event: Any) -> None:
        self.events.append(event)

    def _call(self, request_id: str, what: str) -> None:
        self.engine_calls.setdefault(request_id, []).append(what)

    # ------------------------------------------------------------- outputs

    def _output(
        self,
        request_id: str,
        *,
        text: str = "",
        token_ids: tuple[int, ...] = (),
        finish_reason: str | None = None,
        finished: bool = False,
        values: tuple[tuple[float, float], ...] | None = None,
        misaligned: bool = False,
    ) -> Any:
        v = vx()
        completion = v.CompletionOutput(
            index=0,
            text=text,
            token_ids=list(token_ids),
            cumulative_logprob=None,
            logprobs=None,
            finish_reason=finish_reason,
        )
        # The core field ``token_values`` (float32 ``[len(token_ids), 2]``):
        # scripted rows for the labels, then the control rows.
        rows = list(values) if values is not None else []
        for token in token_ids[len(rows) :]:
            rows.append(CONTROL_VALUE if token >= self.blank else DEFAULT_VALUE)
        if misaligned:
            rows = rows[:-1]
        completion.token_values = np.asarray(rows, dtype=np.float32).reshape(-1, 2)
        return v.RequestOutput(
            request_id=request_id,
            prompt=None,
            prompt_token_ids=None,
            prompt_logprobs=None,
            outputs=[completion],
            finished=finished,
        )

    def _outputs_for(self, rid: str, outcome: Any) -> list[Any]:
        if isinstance(outcome, Park):
            ids = tuple(outcome.label_ids)
            park = (self.park_id,) if outcome.park_token else ()
            if outcome.split:
                return [
                    self._output(
                        rid,
                        text=outcome.text,
                        token_ids=ids,
                        values=outcome.values,
                        misaligned=outcome.misaligned,
                    ),
                    self._output(rid, token_ids=park, finish_reason="stop"),
                ]
            return [
                self._output(
                    rid,
                    text=outcome.text,
                    token_ids=ids + park,
                    finish_reason="stop",
                    values=outcome.values,
                    misaligned=outcome.misaligned,
                )
            ]
        if isinstance(outcome, TurnEnd):
            return [
                self._output(
                    rid, text=outcome.text, finish_reason=outcome.finish_reason
                )
            ]
        if isinstance(outcome, Text):
            return [
                self._output(
                    rid,
                    text=outcome.text,
                    token_ids=tuple(outcome.label_ids),
                    values=outcome.values,
                )
            ]
        if isinstance(outcome, Finish):
            return [
                self._output(
                    rid,
                    text=outcome.text,
                    finish_reason=outcome.finish_reason,
                    finished=True,
                )
            ]
        raise AssertionError(f"not an output outcome: {outcome!r}")

    def _free(self, s: FakeStream, why: str) -> None:
        if s.held:
            s.held = False
            self._log("freed", s.request_id, why)

    def _publish(self, s: FakeStream, output: Any, position: int, kind: str) -> None:
        """Hand an output to the stream's consumer; a terminal output frees
        the slot first and ends the output processor's tracking."""
        if not s.registered:
            return
        if output.finished:
            self._free(s, "terminal")
            s.registered = False
        self._log("emit", s.request_id, position, kind)
        if is_turn_end(output):
            self._log(
                "turn_end", s.request_id, position, output.outputs[0].finish_reason
            )
        s.collector.put(output)

    def _apply(self, s: FakeStream, position: int, item: Any) -> None:
        v = vx()
        if isinstance(item, Silent):
            s.stuck = True
            return
        if isinstance(item, Die):
            self.kill()
            return
        if isinstance(item, RequestError):
            # Core finishes the request with an error (freeing it) and the
            # output processor raises the request error (OP 812-820).
            if s.registered:
                self._free(s, "request_error")
                s.registered = False
                self._log("request_error", s.request_id, position)
                s.collector.put(item.exception)
            return
        if isinstance(item, Fail):
            if s.registered:
                self._log("fail", s.request_id, position)
                s.collector.put(item.exception)
            return
        if isinstance(item, v.EngineDeadError):
            if s.registered:
                s.registered = False
                self._free(s, "engine_dead")
                s.collector.put(item)
            return
        for out in self._outputs_for(s.request_id, item):
            self._publish(s, out, position, type(item).__name__)

    def _emit_in_order(self, s: FakeStream, position: int, outcome: Any) -> None:
        previous = s.emit_tail

        async def emit() -> None:
            if previous is not None:
                await asyncio.wait({previous})
            await self._emit(s, position, outcome)

        s.emit_tail = asyncio.ensure_future(emit())

    async def _emit(self, s: FakeStream, position: int, outcome: Any) -> None:
        items = outcome if isinstance(outcome, list) else [outcome]
        gate = self.outcome_gates.pop(s.request_id, None)
        if gate is not None:
            try:
                await perform(gate)
            except asyncio.CancelledError:
                raise
            except BaseException as error:  # noqa: BLE001
                self.fail_request(s.request_id, error)
                return
        for item in items:
            await asyncio.sleep(getattr(item, "delay", 0.0))
            if not s.registered or s.stuck:
                return
            self._apply(s, position, item)

    # ------------------------------------------------------------- control

    def kill(self) -> None:
        """The engine dies: every tracked stream gets one ``EngineDeadError``
        (the output handler's ``propagate_error``) and nothing stays held."""
        v = vx()
        self.errored = True
        self.dead.set()
        error = v.EngineDeadError()
        for s in self.streams.values():
            self._free(s, "engine_dead")
            if s.registered:
                s.registered = False
                s.collector.put(error)
        self._log("dead")

    def end_stream(self, outcome: Any, request_id: str | None = None) -> None:
        """End a stream from the engine side with ``outcome`` (``Finish``,
        ``RequestError``, ``Fail`` or an ``EngineDeadError`` instance)."""
        s = self.stream(request_id)
        self._log("engine_end", s.request_id, type(outcome).__name__)
        self._apply(s, -1, outcome)

    def abort_idle(self, request_id: str | None = None) -> None:
        """Core ends a held stream with an ``abort`` finish."""
        self.end_stream(Finish("abort"), request_id)

    def operator_abort(self, request_id: str | None = None) -> None:
        self.abort_idle(request_id)

    def pause_generation(self, mode: str = "abort") -> None:
        """``pause_generation``: refuse admissions with ``engine_paused``; in
        ``abort`` mode, end every held stream with an ``abort`` finish."""
        self.paused = True
        if mode == "abort":
            for s in list(self.streams.values()):
                if s.registered:
                    self._apply(s, -1, Finish("abort"))

    def resume_generation(self) -> None:
        self.paused = False

    def shutdown(self) -> None:
        """Core's default shutdown aborts every held stream."""
        for s in list(self.streams.values()):
            if s.registered:
                self._apply(s, -1, Finish("abort"))

    def fail_request(self, request_id: str, error: BaseException) -> None:
        """End one request with ``error``: a request error or
        ``EngineDeadError`` as core reports them, anything else as the output
        handler propagates it."""
        v = vx()
        s = self.streams[request_id]
        if isinstance(error, (v.VLLMClientError, v.GenerationError)):
            self._apply(s, -1, RequestError(error))
        elif isinstance(error, v.EngineDeadError):
            self._apply(s, -1, error)
        else:
            self._apply(s, -1, Fail(error))

    def hold_abort(self, request_id: str | None = None) -> Gate:
        """Hold the abort send of ``request_id``'s ``generate()`` (else of the
        next one) until the returned gate is released."""
        gate = Gate()
        if request_id is None:
            self.next_abort_gates.append(gate)
        else:
            self.abort_gates[request_id] = gate
        return gate

    def fail_abort(self, exc: BaseException, request_id: str | None = None) -> Gate:
        """Make that abort send raise ``exc`` once the gate is released
        (released already unless ``hold``)."""
        gate = Gate(exc=exc)
        gate.release()
        if request_id is None:
            self.next_abort_gates.append(gate)
        else:
            self.abort_gates[request_id] = gate
        return gate

    # ---------------------------------------------------------- abort send

    async def _abort_send(self, s: FakeStream, origin: str) -> None:
        """``engine_core.abort_requests_async`` for one stream: parked or
        failed by its gate, then core frees the stream. A send that raised
        leaves the stream held: nobody knows whether it arrived."""
        v = vx()
        rid = s.request_id
        s.registered = False
        self._log("abort", rid, origin)
        if origin != "input":
            self.aborted.append(rid)
            self._call(rid, "abort")
        if self.errored:
            self._log("abort_skipped", rid, origin)
            return
        gate = None
        if origin != "input":
            gate = self.abort_gates.pop(rid, None)
            if gate is None and self.next_abort_gates:
                gate = self.next_abort_gates.pop(0)
        if gate is not None:
            task = asyncio.current_task()
            if task is not None:
                self.in_handler.add(task)
            parked = asyncio.ensure_future(gate.park())
            dead = asyncio.ensure_future(self.dead.wait())
            try:
                await asyncio.wait({parked, dead}, return_when=asyncio.FIRST_COMPLETED)
            except asyncio.CancelledError:
                self.interrupted_aborts.append(rid)
                self._log("abort_interrupted", rid, origin)
                raise
            finally:
                parked.cancel()
                dead.cancel()
                if task is not None:
                    self.in_handler.discard(task)
            if self.errored:
                self._log("abort_failed", rid, origin, "EngineDeadError")
                raise v.EngineDeadError()
            exc = getattr(getattr(gate, "then", None), "exc", None)
            if exc is not None:
                self._log("abort_failed", rid, origin, type(exc).__name__)
                raise exc
        self._free(s, "abort")
        self._log("abort_sent", rid, origin)

    # ------------------------------------------------------------ admission

    def _validate(self, params: Any) -> None:
        """AL 871-895 and 903-918: parameters a persistent-state stream
        refuses."""
        v = vx()
        if not isinstance(params, v.SamplingParams):
            raise v.VLLMValidationError("pooling is not supported for this model")
        refused = (
            ("n", params.n > 1),
            ("output_kind", params.output_kind != v.RequestOutputKind.DELTA),
            ("stop", bool(params.stop)),
            ("presence_penalty", params.presence_penalty != 0),
            ("frequency_penalty", params.frequency_penalty != 0),
            ("repetition_penalty", params.repetition_penalty != 1),
            ("bad_words", bool(params.bad_words)),
            ("prompt_logprobs", params.prompt_logprobs is not None),
        )
        for parameter, is_refused in refused:
            if is_refused:
                raise v.VLLMValidationError(
                    f"{parameter} is not supported for this model",
                    parameter=parameter,
                )

    async def _admit(self, inputs: Any, params: Any, rid: str) -> FakeStream:
        """AL ``add_request`` for a persistent-state stream, up to the start
        of the input task."""
        v = vx()
        if self.errored:
            raise v.EngineDeadError()
        self._validate(params)
        admission = self.admission
        pre_registration = (
            v.EngineFaultedError,
            v.QueueOverflowError,
            v.MaxQueuedTokensError,
            v.VLLMValidationError,
            v.EngineDeadError,
        )
        if isinstance(admission, pre_registration):
            # ``check_admission`` (AL 856) and earlier checks.
            raise admission
        s = FakeStream(rid)
        self.streams[rid] = s
        s.registered = True
        # Core may hold the stream from the moment its admission is sent.
        s.held = True
        self._log("admit", rid)
        try:
            await self._admission_call(s, admission)
        except BaseException:
            # AL 858-864: the engine core may hold the stream already.
            await self._abort_send(s, "admission")
            raise
        reason = self._refusal(s, admission)
        if reason is not None:
            s.registered = False
            self._free(s, "refused")
            self._log("refused", rid, reason)
            raise v.StreamAdmissionError(reason)
        s.admitted = True
        self._log("admitted", rid)
        s.collector.credits = asyncio.Semaphore(self.credit_limit)
        if admission == "end":
            self._apply(s, -1, Finish("abort"))
        s.input_task = asyncio.ensure_future(self._handle_inputs(s, inputs))
        return s

    async def _admission_call(self, s: FakeStream, admission: Any) -> None:
        if self.open_gates:
            await perform(self.open_gates.pop(0))
        if self.admission_delay:
            await asyncio.sleep(self.admission_delay)
        if admission == "hang":
            # Core never replies; an engine death ends the call.
            await self.dead.wait()
        if isinstance(admission, BaseException):
            raise admission
        if self.errored:
            raise vx().EngineDeadError()

    def _refusal(self, s: FakeStream, admission: Any) -> str | None:
        if self.refusals:
            return self.refusals.pop(0)
        if isinstance(admission, str) and admission not in ("hang", "end"):
            return admission
        if self.paused:
            return "engine_paused"
        if self.max_active is not None:
            others = len(self.held - {s.request_id})
            if others >= self.max_active:
                return "active_limit"
        return None

    # --------------------------------------------------------- input task

    async def _with_credits(
        self, s: FakeStream, inputs: Any
    ) -> AsyncGenerator[Any, None]:
        """AL 114-126: advance ``inputs`` only with a credit in hand."""
        position = 0
        while True:
            await s.collector.credits.acquire()
            if position == 0 and self.end_at_first_read is not None:
                self._apply(s, -1, self.end_at_first_read)
            self._log("read_wait", s.request_id, position)
            if position == 0:
                s.first_read = True
            try:
                item = await anext(inputs)
            except StopAsyncIteration:
                s.collector.credits.release()
                return
            position += 1
            yield item

    async def _handle_inputs(self, s: FakeStream, inputs: Any) -> None:
        """AL 757-843 ``handle_inputs``."""
        v = vx()
        if self.first_read_delay:
            await asyncio.sleep(self.first_read_delay)
        cancelled = errored = False
        position = 0
        close_outcome = self.close_outcome
        try:
            async for chunk in self._with_credits(s, inputs):
                if not s.registered:
                    break
                if not isinstance(chunk, v.StreamingInput):
                    raise v.VLLMValidationError("input is not a StreamingInput")
                _validate_prompt(chunk.prompt)
                if chunk.sampling_params:
                    self._validate(chunk.sampling_params)
                if self.refuse_input_at == position:
                    raise v.VLLMValidationError(
                        "the engine refused this input", parameter="prompt"
                    )
                s.inputs.append(chunk)
                self.inputs.append(chunk)
                self._log("read", s.request_id, position, time.monotonic())
                scripted = self.scripted.get(s.request_id)
                if scripted:
                    outcome = scripted.popleft()
                elif position < len(self.outcomes):
                    outcome = self.outcomes[position]
                else:
                    outcome = self.default
                self._emit_in_order(s, position, outcome)
                position += 1
        except (asyncio.CancelledError, GeneratorExit):
            cancelled = True
        except Exception as error:  # noqa: BLE001
            if position:
                # AL ``fail_at_close`` (PSTATE-END-013): the read that failed
                # sends nothing and returns its credit; the close follows the
                # inputs sent, and the error takes the place of its terminal
                # output, behind every earlier report.
                s.collector.credits.release()
                close_outcome = Fail(_InputStreamError(error))
            else:
                s.collector.put(_InputStreamError(error))
                errored = True
        finally:
            if cancelled or errored:
                if s.registered:
                    await self._abort_send(s, "input")
            elif s.registered:
                # The close (AL 836-841): the stream's last input.
                s.input_exhausted = True
                self._log("close", s.request_id)
                self._emit_in_order(s, position, close_outcome)

    # ------------------------------------------------------------ generate

    async def generate(
        self,
        prompt: Any,
        sampling_params: Any,
        request_id: str,
        **kwargs: Any,
    ):
        """AL 925-1055 ``generate`` for a persistent-state stream."""
        v = vx()
        unknown = set(kwargs) - _GENERATE_KEYWORDS
        if unknown:
            # The target core's generate takes no such keyword.
            raise TypeError(f"generate() got unexpected keyword(s) {sorted(unknown)}")
        call = GenerateCall(request_id, prompt, sampling_params, dict(kwargs))
        self.generate_calls.append(call)
        self.sampling_params.append(sampling_params)
        self._call(request_id, "generate")
        self._log("generate", request_id)
        if self.on_generate_started is not None:
            self.on_generate_started(call)
        s: FakeStream | None = None
        how = "return"
        try:
            if not self.persistent_state or not isinstance(prompt, AsyncGenerator):
                raise AssertionError("the double models persistent-state streams only")
            s = await self._admit(prompt, sampling_params, request_id)
            finished = False
            while not finished:
                out = await s.collector.get()
                finished = out.finished
                yield out
        except (asyncio.CancelledError, GeneratorExit) as error:
            how = type(error).__name__
            if s is not None:
                await self._abort_send(s, "generate")
            raise
        except v.EngineDeadError:
            how = "EngineDeadError"
            raise
        except (v.VLLMClientError, v.GracefulHTTPError, v.GenerationError) as error:
            how = type(error).__name__
            if s is not None:
                await self._abort_send(s, "generate")
            raise
        except _InputStreamError as error:
            how = f"input:{type(error.cause).__name__}"
            if s is not None:
                await self._abort_send(s, "generate")
            raise error.cause from error
        except Exception as error:
            how = f"EngineGenerateError:{type(error).__name__}"
            if s is not None:
                await self._abort_send(s, "generate")
            raise v.EngineGenerateError() from error
        finally:
            if s is not None:
                s.generator_exited = True
                if s.input_task is not None and not s.input_task.done():
                    s.input_task.cancel()
            self._log("gen_exit", request_id, how)


# -------------------------------------------------------- unit extraction


def _validate_prompt(prompt: Any) -> None:
    """The one prompt shape the model's processor parses: a token prompt of
    one carrier token plus ``multi_modal_data["audio"]``, one float32 row of
    width 17,927. An unparseable prompt is refused by core's frontend (the
    input task raises; ``generate()`` raises the cause)."""
    v = vx()

    def bad(why: str):
        raise v.VLLMValidationError(f"unparseable streaming prompt: {why}")

    if not isinstance(prompt, dict):
        bad("not a dict")
    ids = prompt.get("prompt_token_ids")
    if (
        not isinstance(ids, list)
        or len(ids) != 1
        or not all(isinstance(t, int) for t in ids)
    ):
        bad("prompt_token_ids must be a list with one int")
    mm = prompt.get("multi_modal_data")
    if not isinstance(mm, dict) or set(mm) != {"audio"}:
        bad("multi_modal_data must hold exactly 'audio'")
    row = mm["audio"]
    if hasattr(row, "detach"):
        row = row.detach().cpu().numpy()
    if (
        not isinstance(row, np.ndarray)
        or row.dtype != np.float32
        or row.shape != (ROW_WIDTH,)
    ):
        bad(f"audio must be one float32 row of width {ROW_WIDTH}")
