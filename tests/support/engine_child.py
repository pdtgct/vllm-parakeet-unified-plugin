# SPDX-License-Identifier: Apache-2.0
# Copied from vllm-nemotron-asr-streaming-plugin c201f17 tests/support/engine_child.py
"""Installed engines in fresh child processes, for the installed-engine checks
(``test_serving_gpu``, ``test_graphs_gpu``, ``test_whole_file_gpu``).

``AsyncLLM`` runs its engine core in another process, and the engine asks core
for a fixed fraction of the device's total memory, which core refuses when less
is free, so a check starts its engine in a child instead of holding device
memory in the pytest process. Trimmed from the Nemotron plugin's module: only
the ``"async"`` mode, which the Parakeet Unified checks use, remains.

The child reads a JSON request and writes a JSON reply:

* request: ``mode`` (``"async"``); ``settings`` (``AsyncEngineArgs``
  keywords); ``reads`` (names run on the workers through ``collective_rpc``
  after the engine starts: a name in :data:`READS` is a function, otherwise a
  method of the engine's worker extension, ``settings["worker_extension_cls"]``,
  called by name); ``streams`` (after the reads, phase by phase, each phase's
  streams run concurrently; a stream is ``{"id", "audio", "geometry"}`` (and
  optionally ``"repeat"``, the file played that many times end to end), a
  16 kHz file packed as a whole file at that Parakeet Unified geometry index and
  fed as one input-driven stream (``served_clients.stream_units``), or
  ``{"id", "audio", "realtime": true}``, fed on core's realtime path
  (``served_clients.transcribe_stream``), or ``{"id", "audio", "whole_file":
  true}``, one request of the whole-file architecture
  (``served_clients.file_audio``) with the stream's ``"extra_args"`` if it has
  any, whose phase core holds until its last file is
  queued, in order, if its streams have ``"held": true``; ``reads["streams"]``
  holds each stream's result by ID; a stream with a ``"failure"`` entry
  ``{"changed_call", "geometry", "calls"}`` sends only its first ``calls``
  units, the unit
  ``changed_call`` (counting from 1) carrying the header of another admitted
  geometry, every unit queued at once; after its phase (it is expected to end
  in core's ``GenerationError``, which is caught for this stream only and
  recorded as ``"failed"``) the driver reads the worker's step history
  (``parakeet_graph_history``, installed by the request's ``reads``) and
  evaluates the stream (:func:`_check_failure_stream`), repeating the stream as
  ``<id>.2`` and ``<id>.3`` while the order of calls 2 and 3 is not shown;
  ``reads["failure_sequence"]`` holds the attempts); ``after_reads`` (names run
  after the streams); ``env`` (environment variables the child sets before it
  imports vLLM).
* reply: ``ok``; ``start_seconds`` (the engine's start); ``error`` (every
  message in the failure's chain, its types and its formatted traceback) when
  the engine did not start or a phase raised; ``reads``; ``records`` (every
  record the plugins' loggers emitted at WARNING or above in the child, as
  ``[levelname, message]``).
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

PLUGIN_LOGGERS = ("vllm_parakeet_unified", "vllm_nemotron_asr_streaming")
TESTS = Path(__file__).resolve().parents[1]


def _estimate(worker: Any) -> Any:
    return [
        int(getattr(worker, "cudagraph_memory_estimate", 0)),
        int(getattr(worker, "available_kv_cache_memory_bytes", 0)),
    ]


#: What the child can read on the worker: a function of the worker, or
#: ``"module:function"``, imported in the child and sent itself.
READS: dict[str, Callable[[Any], Any] | str] = {"estimate": _estimate}


def _reader(name: str) -> Callable[[Any], Any]:
    """The function :data:`READS` names for ``name``."""
    read = READS[name]
    if isinstance(read, str):
        module, _, function = read.partition(":")
        return getattr(importlib.import_module(module), function)
    return read


def _insecure_serialization() -> bool:
    """Core's reading of ``VLLM_ALLOW_INSECURE_SERIALIZATION``
    (``bool(int(...))``, ``vllm/envs.py``); a value core cannot parse is off
    here, where core would refuse to start."""
    try:
        return bool(int(os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION", "0")))
    except ValueError:
        return False


def _target(name: str) -> Callable[[Any], Any] | str:
    """A read of :data:`READS`, or else a worker method of the engine's
    worker extension, called by name. A read of :data:`READS` is a function,
    which core's serializer refuses unless insecure serialization is on
    (``VLLM_ALLOW_INSECURE_SERIALIZATION``): without it the name is refused
    here, with the remedy, rather than at the engine."""
    if name not in READS:
        return name
    if not _insecure_serialization():
        raise ValueError(
            f"{name!r} is a function read, and core refuses to send a function to "
            "the worker under its default serialization: expose it as a method "
            "of the worker extension, or set VLLM_ALLOW_INSECURE_SERIALIZATION "
            "in the request's env"
        )
    return _reader(name)


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.items: list[list[str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.items.append([record.levelname, record.getMessage()])


def _plain(value: Any) -> Any:
    """``value`` as JSON: mapping keys as strings, sequences as lists, other
    leaves as themselves or their ``repr``."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _chain(error: BaseException) -> list[BaseException]:
    seen: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in seen:
        seen.append(current)
        current = current.__cause__ or current.__context__
    return seen


def _start_async(request: dict[str, Any], reply: dict[str, Any]) -> Any:
    import asyncio

    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    async def run() -> None:
        started = time.perf_counter()
        llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**request["settings"]))
        reply["start_seconds"] = time.perf_counter() - started
        try:
            reply["ok"] = True
            for name in request.get("reads", ()):
                reply["reads"][name] = await llm.collective_rpc(_target(name))
            await _run_streams(llm, request.get("streams") or (), reply)
            for name in request.get("after_reads", ()):
                reply["reads"][name] = await llm.collective_rpc(_target(name))
        finally:
            llm.shutdown()

    asyncio.run(run())
    return None


async def _run_streams(llm: Any, phases: Any, reply: dict[str, Any]) -> None:
    """See ``streams`` in the module docstring."""
    if not phases:
        return
    import asyncio

    import numpy as np
    import soundfile

    from support import served_clients

    hf_config = llm.model_config.hf_config
    results: dict[str, Any] = {}
    reply["reads"]["streams"] = results

    def samples_of(spec: dict[str, Any]) -> np.ndarray:
        audio, rate = soundfile.read(spec["audio"], dtype="float32")
        if rate != 16000:
            raise ValueError(f"{spec['audio']} is at {rate} Hz, not 16000")
        # ``repeat``: the file played that many times end to end
        return np.tile(np.asarray(audio, dtype=np.float32), int(spec.get("repeat", 1)))

    async def run(spec: dict[str, Any]) -> Any:
        if spec.get("whole_file"):
            audio = served_clients.file_audio(spec)
            return await served_clients.transcribe_file(
                llm, audio, spec["id"], spec.get("extra_args")
            )
        samples = samples_of(spec)
        if spec.get("realtime"):
            from vllm_parakeet_unified.serving_model import (
                ParakeetUnifiedForRNNT,
            )

            done = await served_clients.transcribe_stream(
                llm, samples, model_cls=ParakeetUnifiedForRNNT
            )
            return {
                "text": done.text,
                "token_ids": done.token_ids,
                "finish_reason": done.finish_reason,
            }
        from vllm_parakeet_unified.buffered import Geometry
        from vllm_parakeet_unified.packer import (
            ParakeetPacker,
        )
        from vllm_parakeet_unified.serving_config import (
            GEOMETRY_TABLE,
        )

        index = int(spec["geometry"])
        packer = ParakeetPacker(
            geometry=Geometry(*GEOMETRY_TABLE[index]),
            geometry_index=index,
            carrier_token_id=int(hf_config.audio_chunk_token_id),
        )
        units = packer.pack_file(samples)
        if not spec.get("failure"):
            return await served_clients.stream_units(llm, units, spec["id"])
        # The failure stream is expected to fail: core turns the model's
        # failure into a ``GenerationError`` raised from the stream, which
        # must not end the other streams of the phase. Any other error is a
        # real one and propagates.
        from vllm.exceptions import GenerationError

        units = failure_units(units, spec["failure"])
        try:
            return await served_clients.stream_units(llm, units, spec["id"])
        except GenerationError as error:
            return {
                "reports": [],
                "finish_reason": "error",
                "terminal": [],
                "failed": f"{type(error).__name__}: {error}",
            }

    async def held(phase: list[dict[str, Any]]) -> list[Any]:
        """Queue the phase's streams one by one while core schedules nothing."""
        await llm.pause_generation(mode="keep", clear_cache=False)
        tasks: list[asyncio.Task] = []
        for spec in phase:
            tasks.append(asyncio.create_task(run(spec)))
            queued = llm.output_processor.get_num_unfinished_requests
            while queued() < len(tasks) and not tasks[-1].done():
                await asyncio.sleep(0.001)
        await llm.resume_generation()
        return tasks

    for phase in phases:
        waits = all(spec.get("held") for spec in phase)
        streams = await held(phase) if waits else [run(spec) for spec in phase]
        outcomes = await asyncio.gather(*streams)
        for spec, outcome in zip(phase, outcomes, strict=True):
            results[spec["id"]] = outcome
        for spec in phase:
            if spec.get("failure"):
                await _check_failure_stream(llm, spec, run, results, reply)


#: The most times the failure stream is sent to show its order.
FAILURE_ATTEMPTS = 3


def failure_units(units: list[Any], failure: dict[str, Any]) -> list[Any]:
    """The failure stream's units: the first ``failure["calls"]`` of the
    file's, the unit ``failure["changed_call"]`` (from 1) with the header's
    geometry index replaced by ``failure["geometry"]``. The host screens the
    header against the geometry table only, so the call is admitted and the
    device's stamp check fails it."""
    from types import SimpleNamespace

    import numpy as np

    calls, changed = int(failure["calls"]), int(failure["changed_call"])
    if len(units) < calls:
        raise ValueError(
            f"the failure stream needs {calls} units, the file packs {len(units)}"
        )
    out = []
    for number, unit in enumerate(units[:calls], start=1):
        if number == changed:
            prompt = dict(unit.prompt)
            data = dict(prompt["multi_modal_data"])
            row = data["audio"]
            row = row.clone() if hasattr(row, "clone") else np.array(row)
            row[2] = int(failure["geometry"])
            data["audio"] = row
            prompt["multi_modal_data"] = data
            unit = SimpleNamespace(prompt=prompt)
        out.append(unit)
    return out


async def _check_failure_stream(
    llm: Any,
    spec: dict[str, Any],
    run: Callable[[dict[str, Any]], Any],
    results: dict[str, Any],
    reply: dict[str, Any],
) -> None:
    """Evaluate the failure stream ``spec`` on the worker's step history, and
    send it again (under ``<id>.<attempt>``) while its order is not shown, at
    most :data:`FAILURE_ATTEMPTS` times in all. A wrong status, a wrapped
    history or a wrong call count ends the attempts at once."""
    from support.parakeet_graph_checks import evaluate_failure_stream

    attempts: list[dict[str, Any]] = []
    current = spec
    for attempt in range(1, FAILURE_ATTEMPTS + 1):
        if attempt > 1:
            current = {**spec, "id": f"{spec['id']}.{attempt}"}
            results[current["id"]] = await run(current)
        histories = await llm.collective_rpc("parakeet_graph_history")
        verdict = evaluate_failure_stream(histories[0], current["id"])
        outcome = results[current["id"]]
        failed = bool(outcome.get("failed")) or outcome.get("finish_reason") == "error"
        if not failed:
            verdict["problems"].append(
                f"{current['id']} did not end in the expected failure: "
                f"{outcome.get('finish_reason')!r}"
            )
        attempts.append({"id": current["id"], **verdict})
        if verdict["problems"] or verdict["order_shown"]:
            break
    last = attempts[-1]
    reply["reads"]["failure_sequence"] = {
        "attempts": attempts,
        "shown": bool(last["order_shown"]) and not last["problems"],
        "problems": list(last["problems"]),
    }


def _child(request_path: str, reply_path: str) -> int:
    request = json.loads(Path(request_path).read_text())
    os.environ.update(request.get("env") or {})
    records = _Records()
    for name in PLUGIN_LOGGERS:
        plugin_logger = logging.getLogger(name)
        plugin_logger.addHandler(records)
        if plugin_logger.getEffectiveLevel() > logging.WARNING:
            plugin_logger.setLevel(logging.WARNING)
    reply: dict[str, Any] = {"ok": False, "reads": {}}
    stop = None
    try:
        from vllm_parakeet_unified import register

        register()
        start = _start_async
        try:
            stop = start(request, reply)
        except Exception as error:  # noqa: BLE001 - reported to the parent
            chain = _chain(error)
            reply["ok"] = False
            reply["error"] = {
                "messages": [str(item) for item in chain],
                "types": [type(item).__name__ for item in chain],
                "traceback": traceback.format_exc(),
            }
    finally:
        reply["records"] = records.items
        Path(reply_path).write_text(json.dumps(_plain(reply)))
        if stop is not None:
            stop()
    return 0


def run_engine(
    directory: Path,
    request: dict[str, Any],
    *,
    timeout: float = 1800.0,
) -> dict[str, Any]:
    """Start one engine for ``request`` (see the module docstring) in a child
    process and return its reply. The pytest process first releases its
    allocator's cached blocks, so the child's engine sees what the device
    has free."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    directory.mkdir(parents=True, exist_ok=True)
    index = len(list(directory.glob("engine-request-*.json")))
    request_path = directory / f"engine-request-{index}.json"
    reply_path = directory / f"engine-reply-{index}.json"
    log = directory / f"engine-{index}.log"
    request_path.write_text(json.dumps(request))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(TESTS), *filter(None, [env.get("PYTHONPATH")])]
    )
    with log.open("w") as output:
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "support.engine_child",
                str(request_path),
                str(reply_path),
            ],
            env=env,
            cwd=str(TESTS),
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    if not reply_path.exists():
        tail = log.read_text()[-4000:]
        raise AssertionError(
            f"the engine child wrote no reply (exit {done.returncode}):\n{tail}"
        )
    if done.returncode != 0:
        # The child writes its reply before it stops the engine, so a failed
        # shutdown or a crash shows only in its exit status. An expected
        # startup refusal is a reply with ``ok`` false and exit status 0.
        tail = log.read_text()[-4000:]
        raise AssertionError(
            f"the engine child exited with status {done.returncode} after "
            f"writing its reply:\n{tail}"
        )
    result = json.loads(reply_path.read_text())
    result["returncode"] = done.returncode
    result["log"] = str(log)
    return result


if __name__ == "__main__":
    sys.exit(_child(sys.argv[1], sys.argv[2]))
