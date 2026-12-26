# SPDX-License-Identifier: Apache-2.0
"""Encoder batches, memory peaks and compiled frames of the whole-file model,
read on the worker. :class:`WholeFileSteps` is the engine's worker extension
(core's ``worker_extension_cls``): ``support.engine_child`` calls its methods by
name before and after the files."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch

STEPS: list[dict[str, Any]] = []
PROFILE: list[dict[str, Any]] = []


def _model(worker: Any) -> Any:
    pending, seen = [worker], set()
    while pending:
        candidate = pending.pop(0)
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if hasattr(candidate, "_run_files") and hasattr(candidate, "_decode_step"):
            return candidate
        for name in ("model", "model_runner", "worker", "driver_worker"):
            pending.append(getattr(candidate, name, None))
    raise RuntimeError("cannot reach the whole-file model")


class _Peak:
    """The allocator's peak above what was allocated at :meth:`start` (0 off
    CUDA)."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._base = 0

    def start(self, already: int = 0) -> None:
        """``already``: bytes of this step that the caller has allocated."""
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
            torch.cuda.reset_peak_memory_stats(self._device)
            self._base = int(torch.cuda.memory_allocated(self._device)) - already

    def read(self) -> int:
        if self._device.type != "cuda":
            return 0
        torch.cuda.synchronize(self._device)
        return int(torch.cuda.max_memory_allocated(self._device)) - self._base


def install(worker: Any) -> bool:
    """Run the memory profile's batches once more and record the peak of each,
    then record each step: its encoder batches and its peak from the start of
    the encoder to the end of the decoder."""
    from vllm_parakeet_unified import whole_file_serving as serving
    from vllm_parakeet_unified.whole_file_config import (
        MAX_SAMPLES,
        bucket_samples,
        encoder_batches,
    )

    model = _model(worker)
    if getattr(model, "_steps_recorded", False):
        return True
    device = next(model.core.parameters()).device
    peak = _Peak(device)
    for bucket, rows in serving.profile_batches(model._max_num_seqs):
        samples = min(bucket_samples(bucket), MAX_SAMPLES)
        peak.start()
        model._run_files([torch.zeros(samples, device=device) for _ in range(rows)])
        PROFILE.append({"bucket": bucket, "rows": rows, "peak_bytes": peak.read()})

    embed: Callable[..., Any] = model.embed_multimodal
    decode: Callable[..., Any] = model._decode_step

    def recording_embed(**kwargs: Any) -> Any:
        # Core places the waveforms first; the profile's are placed after ``start``.
        placed = [a for a in kwargs["audio"] if a.device.type == device.type]
        peak.start(sum(a.numel() * a.element_size() for a in placed))
        samples = [int(audio.shape[0]) for audio in kwargs["audio"]]
        STEPS.append(
            {
                "batches": [
                    [bucket, len(files)] for bucket, files in encoder_batches(samples)
                ],
                "files": len(samples),
                "peak_bytes": None,
            }
        )
        return embed(**kwargs)

    def recording_decode(*args: Any, **kwargs: Any) -> Any:
        try:
            return decode(*args, **kwargs)
        finally:
            STEPS[-1]["peak_bytes"] = peak.read()

    model.embed_multimodal = recording_embed
    model._decode_step = recording_decode
    model._steps_recorded = True
    return True


def report(worker: Any) -> dict[str, Any]:
    model = _model(worker)
    graphs = model._graphs
    return {
        "arm": graphs.arm,
        "captured": graphs._captured,
        "repeated_on_the_device": graphs._loops,
        "encoder_dtype": str(model.core.encoder.dtype),
        "frames": {str(b): list(e.frames) for b, e in graphs._encoders.items()},
        "compile_seconds": graphs.compile_seconds,
        "profile": list(PROFILE),
        "steps": list(STEPS),
        "tf32": {
            "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        },
    }


class WholeFileSteps:
    """The worker methods OR-23 calls by name."""

    def whole_file_record_steps(self) -> bool:
        return install(self)

    def whole_file_report(self) -> dict[str, Any]:
        return report(self)
