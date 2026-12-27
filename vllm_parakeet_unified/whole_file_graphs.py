# SPDX-License-Identifier: Apache-2.0
"""Compilation and CUDA graph of the whole-file model.

The encoder is compiled per bucket, before core's memory profile: one frame for
a single file and, where a bucket's batch can hold two files, one whose row axis
is dynamic. Core encodes outside its own graphs, so these frames run on their
own.

The decoder is one CUDA graph for every step. A step's row count, frame count
and mix of lengths are values in the decoder's fixed buffers, so they need no
second graph. The graph holds one label trip that the device repeats while a
file has a frame left (a conditional WHILE node, PyTorch 2.14 and later). A
PyTorch without that node gets a graph of :data:`SLICE_TRIPS` trips, which the
host replays until it reads that every file is done.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import torch
from vllm_nemotron_asr_streaming.nemotron_asr import graph_memory

from vllm_parakeet_unified.compiled_encoder import (
    CompiledEncoder,
    disable_tf32,
    dtype_name,
    forbid_fp16_reductions,
)
from vllm_parakeet_unified.graphs import (
    ARM_COMPILED,
    ARM_EAGER,
    ARM_KEY,
    PROFILING_CAPTURE,
    SERVING_CAPTURE,
    CudaGraphDriver,
    StandInGraphDriver,
)
from vllm_parakeet_unified.masks import FULL_CONTEXT
from vllm_parakeet_unified.whole_file import EAGER_TRIPS, FileDecoder
from vllm_parakeet_unified.whole_file_config import (
    BUCKETS,
    bucket_samples,
    max_batch_rows,
)

logger = logging.getLogger(__name__)

#: Label trips of one replay where the device cannot repeat a trip.
SLICE_TRIPS = EAGER_TRIPS


def device_loops() -> bool:
    """Whether this PyTorch records a conditional WHILE node."""
    return hasattr(torch.cuda.CUDAGraph, "begin_capture_to_while_node")


class WholeFileGraphs:
    """The encoder of each bucket and the decoder of each step.

    ``arm`` is ``None`` under ``--enforce-eager``: nothing is compiled or
    captured. ``backend`` and ``driver`` replace Inductor and the CUDA graph
    driver in tests."""

    def __init__(
        self,
        core: Any,
        *,
        rows: int,
        frames: int,
        labels: int,
        arm: str | None,
        vllm_config: Any = None,
        backend: Any = None,
        driver: Any = None,
    ) -> None:
        self.core = core
        self.rows = int(rows)
        self.frames = int(frames)
        self.labels = int(labels)
        self.arm = arm
        self.vllm_config = vllm_config
        self.decoder: FileDecoder | None = None
        self.compile_seconds: float | None = None
        self._backend = backend
        self._driver = driver
        self._encoders: dict[int, CompiledEncoder] = {}
        self._graph: Any = None
        self._captured: str | None = None
        self._serving_attempted = False
        self._margin: Any = None
        self._profiling: dict[str, Any] | None = None

    @property
    def graphed(self) -> bool:
        return self.arm is not None

    # ------------------------------------------------------------ memory

    def allocate(self, device: torch.device) -> None:
        """Allocate the decoder's buffers and compile the encoders, once."""
        if self.decoder is not None:
            return
        # In every arm: no TF32, and no float16 reductions in a float16 encoder.
        disable_tf32()
        forbid_fp16_reductions(self.core.encoder.dtype)
        if self._driver is None:
            self._driver = (
                CudaGraphDriver() if device.type == "cuda" else StandInGraphDriver()
            )
        if self.arm == ARM_COMPILED:
            started = time.perf_counter()
            self._compile_encoders(device)
            self.compile_seconds = time.perf_counter() - started
            logger.info(
                "Parakeet Unified whole files: compiled %d encoder frames over %d "
                "file lengths in %.1f s",
                sum(len(e.frames) for e in self._encoders.values()),
                len(self._encoders),
                self.compile_seconds,
            )
        self.decoder = FileDecoder(
            self.core,
            rows=self.rows,
            frames=self.frames,
            labels=self.labels,
            device=device,
        )

    # A frame's guards tell inference tensors from others, so the frames compile
    # with the kind ``encode_files`` gives them.
    @torch.inference_mode()
    def _compile_encoders(self, device: torch.device) -> None:
        import torch._dynamo.config as dynamo_config

        # Every bucket compiles the same wrapper code, which Dynamo caps. The
        # caps stay raised, so that a later recompilation reaches the sealed
        # encoder's own refusal and not Dynamo's cap.
        frames = 2 * len(BUCKETS) + 2
        dynamo_config.recompile_limit = max(dynamo_config.recompile_limit, frames)
        dynamo_config.accumulated_recompile_limit = max(
            dynamo_config.accumulated_recompile_limit, 2 * frames
        )
        for bucket in BUCKETS:
            encoder = CompiledEncoder(
                self.core.encoder,
                FULL_CONTEXT,
                max_batch_rows(bucket, self.rows),
                backend=self._backend,
            )
            encoder.warm(self._features(bucket, device))
            encoder.verify()
            encoder.seal()
            self._encoders[bucket] = encoder

    def _features(self, bucket: int, device: torch.device) -> Callable[[int], Any]:
        samples = bucket_samples(bucket)

        def features(rows: int) -> Any:
            wave = torch.zeros(rows, samples, device=device)
            lengths = torch.full((rows,), samples, device=device)
            return self.core.featurizer(wave, lengths)

        return features

    # ------------------------------------------------------------- steps

    def encoder_for(self, bucket: int) -> Any:
        """The bucket's compiled encoder, or the model's own."""
        return self._encoders.get(bucket, self.core.encoder)

    def decode(
        self,
        frames: torch.Tensor,
        offset: torch.Tensor,
        length: torch.Tensor,
        first: torch.Tensor | None = None,
    ) -> FileDecoder:
        """Decode a step's packed frames (:meth:`FileDecoder.load`)."""
        decoder = self._decoder()
        decoder.load(frames, offset, length, first)
        if self._graph is None:
            decoder.run()
        else:
            self._replay()
        return decoder

    def _decoder(self) -> FileDecoder:
        if self.decoder is None:
            raise RuntimeError(
                "the decoder's buffers are not allocated (core's "
                "prepare_execution_memory did not run)"
            )
        return self.decoder

    def _replay(self) -> None:
        if self._loops:
            self._driver.replay(self._graph)
            return
        decoder = self._decoder()
        while bool(decoder.unfinished()):
            self._driver.replay(self._graph)

    @property
    def _loops(self) -> bool:
        """Whether one replay runs a whole step."""
        return isinstance(self._driver, CudaGraphDriver) and device_loops()

    # ----------------------------------------------------------- capture

    def _record(self) -> None:
        """What the graph records. It writes only the decoder's buffers."""
        decoder = self._decoder()
        if not self._loops:
            for _ in range(SLICE_TRIPS):
                decoder.trip()
            return
        graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
        graph.begin_capture_to_while_node(decoder.unfinished())
        try:
            decoder.trip()
            graph.set_conditional_handle_for_current_node(decoder.unfinished())
        finally:
            graph.end_capture_to_conditional_node()

    def capture(self, graph_pool: Any, stream: Any, *, profile_only: bool) -> None:
        """Core's ``capture_cudagraphs``: record the decoder's graph and replay
        it once. A failure releases the graph and raises."""
        if not self.graphed:
            raise RuntimeError(
                "core's capture hook was called, but this worker serves --enforce-eager"
            )
        decoder = self._decoder()
        name = PROFILING_CAPTURE if profile_only else SERVING_CAPTURE
        if self._serving_attempted or self._captured is not None:
            raise RuntimeError(
                f"a {name} after a {self._captured or SERVING_CAPTURE} is a "
                "lifecycle defect; recover with an engine restart"
            )
        self._serving_attempted = not profile_only
        device = decoder.projected.device
        before = graph_memory.free_memory(device, stream)
        try:
            decoder.reset()
            for _ in range(3):
                decoder.trip()
            self._graph = self._capture_graph(graph_pool, stream)
            self._captured = name
            self._validate(decoder)
            after = graph_memory.free_memory(device, stream)
            self._account(device, stream, before, after, profile_only=profile_only)
        except Exception:
            self._release()
            raise

    def _capture_graph(self, graph_pool: Any, stream: Any) -> Any:
        try:
            return self._driver.capture(
                self._record,
                stream=stream,
                graph_pool=graph_pool,
                vllm_config=self.vllm_config,
            )
        except Exception as error:
            if not self._loops:
                raise
            # PyTorch has the node's API whether or not the driver has the node.
            raise RuntimeError(
                "the decoder's graph, which repeats its label trip in a "
                f"conditional WHILE node, was not captured ({error}). The node "
                "needs an NVIDIA driver for CUDA 12.4 or later. Remedies: a newer "
                "driver, or --enforce-eager"
            ) from error

    def _validate(self, decoder: FileDecoder) -> None:
        """Replay the graph over one row of two silent frames: it must end."""
        ones = torch.ones(1, dtype=torch.long, device=decoder.projected.device)
        self.decode(
            torch.zeros(
                (2, int(self.core.cfg.d_model)),
                dtype=self.core.encoder.dtype,
                device=ones.device,
            ),
            ones - 1,
            ones * 2,
        )
        if bool(decoder.unfinished()):
            raise RuntimeError("the decoder's graph left a file unfinished")

    def _account(
        self,
        device: torch.device,
        stream: Any,
        before: int | None,
        after: int | None,
        *,
        profile_only: bool,
    ) -> None:
        """Charge the profiling capture with a margin, as core subtracts what
        that capture retains, and compare the serving capture with it."""
        total = graph_memory.retained(before, after)
        if profile_only:
            self._margin = graph_memory.allocate_margin(
                device, stream=stream, free_before=after
            )
            charged = graph_memory.retained(before, self._margin.free_after)
            self._profiling = {"total": charged, "start": (device, before)}
        else:
            charged = None if self._profiling is None else self._profiling["total"]
            if graph_memory.serving_excess(total, charged):
                raise RuntimeError(
                    "the serving capture retains more graph memory "
                    f"({graph_memory.format_bytes(total)}) than the profiling "
                    "capture core charged to the budget "
                    f"({graph_memory.format_bytes(charged)}). Remedies: a fixed "
                    "--kv-cache-memory-bytes that leaves room for it, or "
                    "--enforce-eager"
                )
            if self._profiling is not None:
                graph_memory.HeldMemory(self._profiling.get("kept"), total).warn_over(
                    logger, "Parakeet Unified whole-file graph", charged
                )
        logger.info(
            "Parakeet Unified whole files: %s of the decoder's graph (%s) retained "
            "%s; encoder %s, fp16 reductions %s",
            self._captured,
            "repeated on the device"
            if self._loops
            else f"{SLICE_TRIPS} trips a replay",
            graph_memory.format_bytes(total),
            dtype_name(self.core.encoder.dtype),
            "allowed"
            if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            else "forbidden",
        )

    def _release(self) -> None:
        graph, self._graph = self._graph, None
        margin, self._margin = self._margin, None
        self._captured = None
        if graph is not None:
            self._driver.release(graph)
        if margin is not None:
            margin.release()

    def release_profiling(self) -> None:
        """Core's ``clear_cudagraphs``: release the profiling capture's graph
        and margin. A serving graph stays."""
        if self._captured != PROFILING_CAPTURE:
            return
        self._release()
        assert self._profiling is not None
        self._profiling["kept"] = graph_memory.kept_memory(*self._profiling["start"])

    def verify(self) -> None:
        """At the end of the start: a graphed arm has its serving graph."""
        if self.graphed and self._captured != SERVING_CAPTURE:
            raise RuntimeError(
                "post_warmup before core's serving capture: the decoder's graph "
                "is not captured"
            )

    def shutdown(self) -> None:
        """Release the graph and the buffers; tolerates a partial setup."""
        try:
            self._release()
        finally:
            self.decoder = None
            self._encoders.clear()


__all__ = [
    "ARM_COMPILED",
    "ARM_EAGER",
    "ARM_KEY",
    "SLICE_TRIPS",
    "WholeFileGraphs",
    "device_loops",
]
