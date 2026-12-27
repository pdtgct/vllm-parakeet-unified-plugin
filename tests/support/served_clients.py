# SPDX-License-Identifier: Apache-2.0
# Copied from vllm-nemotron-asr-streaming-plugin c201f17,
# tests/support/served_clients.py, trimmed to what this suite uses
"""Streams through an ``AsyncLLM`` engine as core's served routes send them: a
stream as core's ``/v1/realtime`` serving feeds it, a stream's packed units
sent as they are, and a whole file. A client raises nothing a served request
would not raise; the caller decides what the outcome must be.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np


@dataclass
class StreamResult:
    text: str
    token_ids: list[int]
    finish_reason: str | None = None


async def transcribe_stream(
    engine: Any,
    samples: np.ndarray,
    piece: int = 4000,
    opened: asyncio.Event | None = None,
    model_cls: Any = None,
) -> StreamResult:
    """Feed the same samples as one stream on core's ``/v1/realtime`` path.

    The steps are those of core's realtime serving: the model's
    ``buffer_realtime_audio`` packs the audio, fed in pieces of ``piece``
    samples, into units at the server's geometry and default locale
    (SESS-GEOM-001) and closes with the final tail; core's renderer renders
    each prompt; ``AsyncLLM.generate`` receives them as ``StreamingInput``
    under the realtime route's sampling parameters, and each output's token
    IDs go back on the hook's input queue. These are the units a session
    sends for the same samples, with no ``update_locale``. A stream that
    flushes normally ends with ``stop`` after its final tail. ``opened`` is
    set once core has admitted the stream: core reads the input generator
    only after admission. ``model_cls`` is the served model's class (its
    ``buffer_realtime_audio`` and ``realtime_max_tokens``); the default is
    the cache-aware model's.
    """
    from vllm.engine.protocol import StreamingInput
    from vllm.renderers.inputs.preprocess import parse_model_prompt
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm_nemotron_asr_streaming.model import Nemotron3_5AsrStreamingForRNNT

    model_cls = model_cls or Nemotron3_5AsrStreamingForRNNT
    model_config = engine.model_config
    input_stream: asyncio.Queue[list[int]] = asyncio.Queue()

    async def audio():
        for start in range(0, len(samples), piece):
            yield samples[start : start + piece]

    async def inputs():
        if opened is not None:
            opened.set()
        hook = model_cls.buffer_realtime_audio
        async for prompt in hook(audio(), input_stream, model_config):
            parsed = parse_model_prompt(model_config, prompt)
            (engine_input,) = await engine.renderer.render_cmpl_async([parsed])
            yield StreamingInput(prompt=engine_input)

    params = SamplingParams.from_optional(
        temperature=0.0,
        max_tokens=model_cls.realtime_max_tokens,
        output_kind=RequestOutputKind.DELTA,
        skip_clone=True,
    )
    text, token_ids, finish_reason = "", [], None
    async for out in engine.generate(
        prompt=inputs(), sampling_params=params, request_id=f"rt-{uuid.uuid4()}"
    ):
        if out.outputs:
            completion = out.outputs[0]
            text += completion.text
            token_ids.extend(completion.token_ids)  # delta output
            input_stream.put_nowait(list(completion.token_ids))
        if out.finished:
            finish_reason = out.outputs[0].finish_reason if out.outputs else None
    return StreamResult(text, token_ids, finish_reason)


async def stream_units(engine: Any, units: list[Any], request_id: str) -> dict:
    """Feed prepared units (each with a ``prompt``) as one input-driven
    stream, as the session sends them: every unit queued at once, under the
    session's sampling parameters (delta outputs, no detokenization). Every
    output before the terminal one is a completion report, as the session
    reads them. Returns ``reports`` (each report's token IDs and finish
    reason, in order) and ``finish_reason`` and ``terminal`` (the terminal
    output's finish reason and token IDs)."""
    from vllm.engine.protocol import StreamingInput
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    async def inputs():
        for unit in units:
            yield StreamingInput(prompt=unit.prompt)

    params = SamplingParams(
        n=1,
        temperature=0,
        output_kind=RequestOutputKind.DELTA,
        skip_special_tokens=True,
        detokenize=False,
    )
    result: dict[str, Any] = {"reports": [], "finish_reason": None, "terminal": []}
    async for out in engine.generate(inputs(), params, request_id):
        completion = out.outputs[0] if out.outputs else None
        ids = [] if completion is None else list(completion.token_ids)
        reason = None if completion is None else completion.finish_reason
        if out.finished:
            result["finish_reason"], result["terminal"] = reason, ids
        else:
            result["reports"].append([ids, reason])
    return result


def file_prompt(config: Any, audio: np.ndarray) -> Any:
    """The prompt core's transcription route builds for ``audio`` with the
    whole-file architecture. ``config`` has the engine's ``model_config``."""
    from vllm_parakeet_unified import ParakeetUnifiedWholeFileForRNNT

    return ParakeetUnifiedWholeFileForRNNT.get_generation_prompt(
        SimpleNamespace(
            audio=audio,
            stt_config=None,
            model_config=config.model_config,
            language=None,
            task_type="transcribe",
            request_prompt="",
            to_language=None,
            hotwords=None,
        )
    )


def file_audio(spec: dict[str, Any]) -> np.ndarray:
    """A file's samples: ``audio``, a 16 kHz file or several end to end, from
    sample ``start`` on, repeated and cut to ``samples`` samples if given."""
    import soundfile

    paths = [spec["audio"]] if isinstance(spec["audio"], str) else spec["audio"]
    parts = []
    for path in paths:
        audio, rate = soundfile.read(path, dtype="float32")
        if rate != 16000:
            raise ValueError(f"{path} is at {rate} Hz, not 16000")
        parts.append(audio)
    joined = np.roll(np.concatenate(parts), -int(spec.get("start", 0)))
    return np.resize(joined, int(spec.get("samples", len(joined))))


async def transcribe_file(
    engine: Any,
    samples: np.ndarray,
    request_id: str,
    extra_args: dict[str, Any] | None = None,
) -> dict:
    """One file as core's transcription route sends it: its token IDs, text
    and finish reason."""
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    from vllm_parakeet_unified.whole_file_config import ROW_BOUND

    params = SamplingParams(
        temperature=0,
        max_tokens=ROW_BOUND,
        output_kind=RequestOutputKind.FINAL_ONLY,
        extra_args=extra_args,
    )
    result: dict[str, Any] = {"token_ids": [], "text": "", "finish_reason": None}
    async for out in engine.generate(file_prompt(engine, samples), params, request_id):
        completion = out.outputs[0]
        result = {
            "token_ids": list(completion.token_ids),
            "text": completion.text,
            "finish_reason": completion.finish_reason,
        }
    return result
