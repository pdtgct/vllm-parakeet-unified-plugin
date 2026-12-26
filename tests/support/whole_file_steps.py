# SPDX-License-Identifier: Apache-2.0
"""Encoder batches and output, memory, compiled frames and decoder results of the
whole-file model, read on the worker. :class:`WholeFileSteps` is the engine's
worker extension (core's ``worker_extension_cls``): ``support.engine_child``
calls its methods by name before and after the files."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch

from vllm_parakeet_unified.whole_file_graphs import (
    ARM_EAGER,
    SLICE_TRIPS,
    WholeFileGraphs,
)

STEPS: list[dict[str, Any]] = []
#: Each decoded step's inputs and the decoder's result, on the host.
DECODED: list[tuple[tuple[torch.Tensor, ...], dict[str, torch.Tensor]]] = []
#: The first file of each encoder batch that ran: the batch's bucket and files,
#: the file's samples and its encoder output, on the host.
ENCODED: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []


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


def _result(decoder: Any) -> dict[str, torch.Tensor]:
    """What a decoder holds after a step. Labels past a row's count are an
    earlier step's."""
    count = decoder.count.cpu()
    past = torch.arange(decoder.labels.shape[1]) >= count.unsqueeze(1)
    return {
        "count": count,
        "labels": decoder.labels.cpu().masked_fill(past, -1),
        "finite": decoder.finite.cpu(),
        "h": decoder.h.cpu(),
        "c": decoder.c.cpu(),
        "predicted": decoder.predicted.cpu(),
    }


def _outside(device: torch.device) -> int:
    """What the driver has given out and PyTorch does not hold, up to the
    device's constant total."""
    return -int(torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device))


def install(worker: Any) -> bool:
    """Record each step from here on: its encoder batches and the first file's
    output in each, its memory above the idle engine, and what its decoder read
    and wrote."""
    from vllm_parakeet_unified.whole_file_config import encoder_batches

    model = _model(worker)
    if hasattr(model, "_idle_bytes"):
        return True
    graphs = model._graphs
    device = next(model.core.parameters()).device
    cuda = device.type == "cuda"
    model._idle_bytes = idle = outside = 0
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        idle = int(torch.cuda.memory_allocated(device))
        free = torch.cuda.mem_get_info(device)[0]
        # As core counts what it consumed: from the driver's free memory.
        model._idle_bytes = int(worker.init_snapshot.free_memory) - int(free)
        outside = _outside(device)

    embed: Callable[..., Any] = model.embed_multimodal
    decode_step: Callable[..., Any] = model._decode_step
    decode: Callable[..., Any] = graphs.decode

    def recording_embed(**kwargs: Any) -> Any:
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        audios = kwargs["audio"]
        batches = encoder_batches([int(audio.shape[0]) for audio in audios])
        STEPS.append(
            {
                "batches": [[bucket, len(files)] for bucket, files in batches],
                "peak_bytes": None,
                "outside_bytes": None,
            }
        )
        encoded = embed(**kwargs)
        for bucket, (first, *others) in batches:
            ENCODED.append(
                (
                    bucket,
                    1 + len(others),
                    audios[first].cpu().clone(),
                    encoded[first].cpu().clone(),
                )
            )
        return encoded

    def recording_decode_step(*args: Any, **kwargs: Any) -> Any:
        try:
            return decode_step(*args, **kwargs)
        finally:
            if cuda:
                torch.cuda.synchronize(device)
                peak = int(torch.cuda.max_memory_allocated(device)) - idle
                STEPS[-1]["peak_bytes"] = peak
                STEPS[-1]["outside_bytes"] = _outside(device) - outside

    def recording_decode(*inputs: torch.Tensor) -> Any:
        given = tuple(tensor.cpu().clone() for tensor in inputs)
        decoder = decode(*inputs)
        DECODED.append((given, _result(decoder)))
        return decoder

    model.embed_multimodal = recording_embed
    model._decode_step = recording_decode_step
    graphs.decode = recording_decode
    return True


def difference(got: torch.Tensor, want: torch.Tensor) -> dict[str, float]:
    """Two outputs of one file, ``[frames, width]``: the largest relative L2
    difference of a frame, that frame, the last frame's and the whole file's. A
    padding or mask error is largest in the last frames, which a figure over the
    whole file would dilute."""
    got, want = got.cpu().double(), want.cpu().double()
    frames = (got - want).norm(dim=1) / want.norm(dim=1)
    worst = int(frames.nan_to_num(nan=torch.inf).argmax())
    return {
        "worst": float(frames[worst]),
        "at": worst,
        "last": float(frames[-1]),
        "file": float((got - want).norm() / want.norm()),
    }


@torch.inference_mode()
def unpadded(core: Any, audio: torch.Tensor) -> torch.Tensor:
    """The eager encoder on one file's valid frames alone: nothing is padded, so
    no mask hides anything."""
    device = next(core.parameters()).device
    lengths = torch.tensor([int(audio.shape[0])], device=device)
    features, valid = core.featurizer(audio.to(device).unsqueeze(0), lengths)
    encoded, _ = core.encoder(features[:, :, : int(valid[0])], valid)
    return encoded[0].transpose(0, 1)


def check_encoder(worker: Any) -> list[dict[str, Any]]:
    """For each bucket, one file that ran in the bucket's largest batch and also
    alone: the two outputs compared, and each with :func:`unpadded`."""
    from vllm_parakeet_unified.whole_file_config import valid_frames

    core = _model(worker).core
    found = []
    for bucket in sorted({entry[0] for entry in ENCODED}):
        ran = sorted((e for e in ENCODED if e[0] == bucket), key=lambda e: -e[1])
        (_, rows, audio, batch), *others = ran
        alone = [e[3] for e in others if e[1] == 1 and torch.equal(e[2], audio)]
        record: dict[str, Any] = {"bucket": bucket, "rows": rows}
        if alone:
            valid = valid_frames(int(audio.shape[0]))
            reference = unpadded(core, audio)[:valid]
            record["batch and alone"] = difference(batch[:valid], alone[0][:valid])
            record["batch and unpadded"] = difference(batch[:valid], reference)
            record["alone and unpadded"] = difference(alone[0][:valid], reference)
        found.append(record)
    return found


class _SliceGraphs(WholeFileGraphs):
    """The decoder's graph as a PyTorch without a WHILE node records it."""

    _loops = False


@torch.inference_mode()
def check_decoder(worker: Any) -> dict[str, Any] | None:
    """Decode every recorded step again, eagerly and with a graph of
    ``SLICE_TRIPS`` trips, and name what differs from the eager result. ``None``
    where nothing is captured."""
    model = _model(worker)
    if not model._graphs.graphed:
        return None
    device = model._graphs.decoder.projected.device
    if device.type != "cuda":
        return _check_decoder(model, None, None)
    # PyTorch does not capture on the device's default stream.
    stream = torch.cuda.Stream(device)
    with torch.cuda.stream(stream):
        return _check_decoder(model, torch.cuda.graph_pool_handle(), stream)


def _check_decoder(model: Any, pool: Any, stream: Any) -> dict[str, Any]:
    graphs = model._graphs
    decoder = graphs.decoder
    device = decoder.projected.device
    slices = _SliceGraphs(
        model.core,
        rows=graphs.rows,
        frames=graphs.frames,
        labels=graphs.labels,
        arm=ARM_EAGER,
        vllm_config=graphs.vllm_config,
        driver=type(graphs._driver)(),
    )
    slices.decoder = decoder
    slices.capture(pool, stream, profile_only=False)
    different: dict[str, list[list[Any]]] = {"served": [], "slice": []}
    try:
        for step, (inputs, served) in enumerate(DECODED):
            placed = [tensor.to(device) for tensor in inputs]
            decoder.load(*placed)
            decoder.run()
            want = _result(decoder)
            sliced = _result(slices.decode(*placed))
            for graph, got in (("served", served), ("slice", sliced)):
                different[graph] += [
                    [step, name]
                    for name in want
                    if not torch.equal(got[name], want[name])
                ]
    finally:
        slices._release()
    return {"steps": len(DECODED), "slice_trips": SLICE_TRIPS, **different}


def report(worker: Any) -> dict[str, Any]:
    model = _model(worker)
    graphs = model._graphs
    return {
        "torch": str(torch.__version__),
        "arm": graphs.arm,
        "captured": graphs._captured,
        "repeated_on_the_device": graphs._loops,
        "encoder_dtype": str(model.core.encoder.dtype),
        "frames": {str(b): list(e.frames) for b, e in graphs._encoders.items()},
        "compile_seconds": graphs.compile_seconds,
        "idle_bytes": model._idle_bytes,
        "core": {
            name: int(getattr(worker, name, 0) or 0)
            for name in (
                "total_consumed",
                "peak_activation_memory",
                "cudagraph_memory_estimate",
                "available_kv_cache_memory_bytes",
                "requested_memory",
            )
        },
        "steps": list(STEPS),
        "decoder": check_decoder(worker),
        "encoder": check_encoder(worker),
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
