# SPDX-License-Identifier: Apache-2.0
"""Core's engine over the whole-file model on the CPU.

Core's V2 model runner needs a CUDA device. Here ``HarnessExecutor`` takes the
place of core's executor and worker: it drives the real model and model state
through ``model_harness.Runner``, whose calls follow core's runner. Everything
above it is core's own: the renderer, the engine core, the scheduler, the batch
queue and the output processor. A test reads the steps from the worker and
holds them at the executor's gate."""

from __future__ import annotations

import dataclasses
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.executor.abstract import Executor
from vllm.v1.worker.worker_base import WorkerBase

from support import model_harness as h
from support.served_clients import file_prompt
from support.whole_file_harness import build_vllm_config

PREFIX = "parakeet"


if not torch.cuda.is_available():
    # Core empties it when an engine is deleted; the CPU build crashes there.
    torch.accelerator.empty_host_cache = lambda: None


def build_model(vllm_config: Any) -> Any:
    from safetensors.torch import load_file
    from vllm.config.vllm import set_current_vllm_config

    from vllm_parakeet_unified import ParakeetUnifiedWholeFileForRNNT

    device = torch.device(vllm_config.device_config.device)
    with set_current_vllm_config(vllm_config), torch.device(device):
        model = ParakeetUnifiedWholeFileForRNNT(vllm_config=vllm_config, prefix=PREFIX)
    model = model.to(device)
    path = Path(vllm_config.model_config.model) / "model.safetensors"
    model.load_weights(load_file(str(path)).items())
    return model.requires_grad_(False).eval()


def write_model_dir(path: Path) -> Path:
    """``parakeet_harness``'s small random model with a joint whose labels
    depend on the audio, with blanks between them. The random one gives every
    frame of every file the same label."""
    from safetensors.torch import load_file, save_file

    from support.parakeet_harness import _nemo_name, write_parakeet_dir
    from vllm_parakeet_unified.whole_file import encode_files

    write_parakeet_dir(path, joint_gain=3.0)
    core = build_model(build_vllm_config(path)).core
    joint = core.joint
    noise = np.random.default_rng(1).standard_normal(90_000).astype(np.float32)
    with torch.no_grad():
        (frames,) = encode_files(core, [torch.from_numpy(noise * 0.1)])
        joint.enc.weight.mul_(60.0)
        joint.pred.weight.mul_(10.0)
        joint.enc.bias.copy_(-(joint.enc.weight @ frames.mean(0)))
        joint.joint_net[-1].bias[-1] += 3.0
    changed = {
        f"joint.{name}": tensor.contiguous()
        for name, tensor in joint.state_dict().items()
    }
    weights = path / "model.safetensors"
    state = load_file(str(weights))
    changed = {_nemo_name(name): tensor for name, tensor in changed.items()}
    assert set(changed) <= set(state)
    save_file({**state, **changed}, str(weights))
    return path


def reference(model_dir: Path) -> Any:
    """``labels(audio)`` of a file on its own, from the single-row decoder.
    ``labels(audio, first, end)`` ends at the frame ``end`` and leaves out the
    labels of the frames before ``first``."""
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import (
        DecodeState,
        greedy_decode_chunk,
    )

    from vllm_parakeet_unified.whole_file import encode_files
    from vllm_parakeet_unified.whole_file_config import valid_frames

    core = build_model(build_vllm_config(model_dir)).core
    shape = (core.cfg.pred_layers, 1, core.cfg.pred_hidden)

    @torch.inference_mode()
    def labels(audio: np.ndarray, first: int = 0, end: int | None = None) -> list[int]:
        (frames,) = encode_files(core, [torch.from_numpy(audio)])
        state = DecodeState(
            torch.zeros(shape), torch.zeros(shape), torch.tensor([core.cfg.blank_id])
        )
        emitted: list[int] = []
        found, _ = greedy_decode_chunk(
            frames[: valid_frames(len(audio)) if end is None else end],
            core.predictor,
            core.joint,
            state,
            max_symbols=core.cfg.max_symbols,
            frames=emitted,
        )
        return [label for label, at in zip(found, emitted, strict=True) if at >= first]

    return labels


class FileRunner(h.Runner):
    """The runner for requests of many tokens in one step."""

    def _as_input_deliveries(self, output: Any, finished: set[str]) -> Any:
        # Core's scheduler already sends a stream's later input in its form.
        del finished
        return output

    def _real_batch(self, output: Any, computed: dict[str, int] | None) -> Any:
        """The scheduled tokens of each request, in the order of core's
        ``sort_batch_req_ids``: fewer scheduled tokens first."""
        del computed
        scheduled = output.num_scheduled_tokens
        req_ids = sorted(scheduled, key=scheduled.get)
        for request in output.scheduled_new_reqs:
            self._prompts[request.req_id] = list(request.prefill_token_ids)
        cached = output.scheduled_cached_reqs
        start = {r.req_id: r.num_computed_tokens for r in output.scheduled_new_reqs}
        start |= dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
        counts = np.array([scheduled[r] for r in req_ids], dtype=np.int32)
        ends = np.cumsum(counts, dtype=np.int32)
        total = int(ends[-1])
        batch = h.dummy_batch(self.state, len(req_ids), total, is_padding=False)
        tokens = [
            token
            for r, count in zip(req_ids, counts, strict=True)
            for token in self._prompts[r][start[r] : start[r] + int(count)]
        ]
        batch.input_ids[:total] = torch.tensor(tokens)
        index = np.array(
            [self.req_states.req_id_to_index[r] for r in req_ids], dtype=np.intp
        )
        self._step_fed = []
        locations = np.concatenate(([0], ends)).astype(np.int32)
        return dataclasses.replace(
            batch,
            req_ids=req_ids,
            idx_mapping=torch.from_numpy(index).to(self.state.device),
            idx_mapping_np=index,
            num_scheduled_tokens=counts,
            num_computed_tokens_np=np.array([start[r] for r in req_ids], np.int32),
            prefill_len_np=np.array([len(self._prompts[r]) for r in req_ids], np.int32),
            query_start_loc=torch.from_numpy(locations),
            query_start_loc_np=locations,
            logits_indices=torch.from_numpy(ends.astype(np.int64) - 1),
        )


class HarnessWorker:
    """The worker calls core's engine makes, over :class:`FileRunner`."""

    def __init__(self, vllm_config: Any) -> None:
        self.vllm_config = vllm_config
        self.model = build_model(vllm_config)
        self.state = h.build_model_state(vllm_config, self.model)
        self.runner = FileRunner(vllm_config, self.model, self.state)
        #: ``(req ids, sampled width)`` of each step that ran.
        self.steps: list[tuple[list[str], int]] = []
        #: Files in each ``embed_multimodal`` call.
        self.encoded: list[int] = []
        embed = self.model.embed_multimodal

        def counted(**kwargs: Any) -> Any:
            self.encoded.append(len(kwargs["audio"]))
            return embed(**kwargs)

        self.model.embed_multimodal = counted

    # ------------------------------------------------------------- start

    def get_kv_cache_layer_configs(self) -> Any:
        from vllm.v1.worker.gpu.attn_utils import get_kv_cache_layer_configs

        return get_kv_cache_layer_configs(self.vllm_config)

    # Core's own worker methods; they read the configuration only.
    set_mamba_block_size = WorkerBase.set_mamba_block_size
    get_supported_kv_cache_layouts = WorkerBase.get_supported_kv_cache_layouts
    set_kv_cache_layout = WorkerBase.set_kv_cache_layout

    def determine_available_memory(self) -> int:
        self.runner.profile_run()
        self.state.clear_cudagraphs()
        return 1 << 30

    def initialize_from_config(self, configs: Any) -> None:
        config = configs[0]
        pool = h.real_bindings(h.model_spec(self.model), capacity=config.num_blocks)
        self.runner.bind_pool(pool)

    def compile_or_warm_up_model(self) -> Any:
        from vllm.v1.worker.worker_base import CompilationTimes

        self.runner.dummy_step(is_profile=False)
        if self.state._graphs_by_core():
            with torch.inference_mode():
                self.state.capture_cudagraphs(
                    graph_pool=None, stream=None, profile_only=False
                )
        self.state.post_warmup()
        return CompilationTimes(language_model=0.0, encoder=0.0)

    def get_supported_tasks(self) -> tuple[Any, ...]:
        return tuple(self.state.get_supported_generation_tasks())

    # ------------------------------------------------------------- steps

    def step(self, scheduler_output: Any) -> Any:
        """``execute_model`` and ``sample_tokens``: the rows as core's
        ``AsyncOutput`` converts them."""
        from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput

        runner = self.runner
        steps = len(runner.sampler_log)
        runner.real_step(scheduler_output)
        if len(runner.sampler_log) == steps:
            return EMPTY_MODEL_RUNNER_OUTPUT
        sampled = runner.sampler_log[-1]
        req_ids = sorted(
            scheduler_output.num_scheduled_tokens,
            key=scheduler_output.num_scheduled_tokens.get,
        )
        bound = int(self.model.row_bound)
        count = sampled.num_sampled.tolist()
        exceeded = {
            r for r, n in zip(req_ids, count, strict=True) if not 0 <= n <= bound
        }
        failed = {
            r for r, bad in zip(req_ids, sampled.failed.tolist(), strict=True) if bad
        } | (runner.failed_log[-1] or set())
        labels = sampled.sampled_token_ids.tolist()
        self.steps.append((req_ids, int(sampled.sampled_token_ids.shape[1])))
        return ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[
                row[: 0 if r in exceeded else n]
                for r, row, n in zip(req_ids, labels, count, strict=True)
            ],
            failed_req_ids=(failed - exceeded) or None,
            row_bound_exceeded_req_ids=exceeded or None,
        )

    def shutdown(self) -> None:
        self.state.shutdown()


#: Worker calls of core's start that have no counterpart here.
_IGNORED = {
    "update_max_model_len",
    "disable_extensible_kv_cache",
    "reset_mm_cache",
    "reset_encoder_cache",
    "profile",
}


def _count_arrivals() -> Counter[str]:
    """Count by type what reaches the input queue of the engine that calls this,
    from now on. The engine reads that queue between steps."""
    callers = (frame.f_locals.get("self") for frame, _ in traceback.walk_stack(None))
    engine = next(caller for caller in callers if isinstance(caller, EngineCoreProc))
    arrived: Counter[str] = Counter()
    put = engine.input_queue.put_nowait

    def put_nowait(item: Any) -> None:
        put(item)
        arrived[item[0].name] += 1

    engine.input_queue.put_nowait = put_nowait
    return arrived


class HarnessExecutor(Executor):
    """Runs a step on one worker thread, so that core can schedule the next
    step while it runs."""

    def _init_executor(self) -> None:
        self.worker = HarnessWorker(self.vllm_config)
        self._thread = ThreadPoolExecutor(1)
        #: A test clears it to hold the steps that are queued.
        self.gate = threading.Event()
        self.gate.set()
        #: The gate for a test in another process (``hold_steps``).
        self._held: Path | None = None
        self._arrived: Counter[str] = Counter()
        self._pending: list[Any] = []
        #: The most steps core ever had in flight.
        self.most_in_flight = 0
        self._running = 0

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        return True

    def collective_rpc(
        self,
        method: Any,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
    ) -> Any:
        del timeout
        if method in _IGNORED:
            return [None]
        if method == "extensible_kv_cache_unsupported_reason":
            return ["the test executor has none"]
        if method == "hold_steps":
            self._arrived = _count_arrivals()
            self._held = Path(args[0])
            return [None]
        call = getattr(self.worker, method)
        if non_block:
            raise NotImplementedError(method)
        return [call(*args, **(kwargs or {}))]

    def execute_model(self, scheduler_output: Any, non_block: bool = False) -> Any:
        def run() -> Any:
            self.gate.wait()
            self._wait_while_held()
            try:
                return self.worker.step(scheduler_output)
            finally:
                self._running -= 1

        self._running += 1
        self.most_in_flight = max(self.most_in_flight, self._running)
        step = self._thread.submit(run)
        if scheduler_output.total_num_scheduled_tokens == 0:
            # Core samples nothing after an empty step.
            return step if non_block else step.result()
        self._pending.append(step)
        future: Future[Any] = Future()
        future.set_result(None)
        return future if non_block else None

    def _wait_while_held(self) -> None:
        """After ``hold_steps(path)``, each step waits while the file ``path``
        exists. Meanwhile ``path`` with the suffix ``.arrived`` tells how many
        requests and calls have reached the engine since."""
        if self._held is None:
            return
        arrived = self._held.with_suffix(".arrived")
        while self._held.exists():
            arrived.write_text(f"{self._arrived['ADD']} {self._arrived['UTILITY']}")
            time.sleep(0.01)

    def sample_tokens(self, grammar_output: Any, non_block: bool = False) -> Any:
        del grammar_output
        future = self._pending.pop(0)
        return future if non_block else future.result()

    def check_health(self) -> None:
        return

    def shutdown(self) -> None:
        self.gate.set()
        self._thread.shutdown()
        self.worker.shutdown()


def build_config(model_dir: Path, **kwargs: Any) -> Any:
    """``whole_file_harness.build_vllm_config`` served by this executor."""
    config = build_vllm_config(model_dir, **kwargs)
    config.parallel_config.distributed_executor_backend = HarnessExecutor
    return config


def build_engine(model_dir: Path, **kwargs: Any) -> Any:
    """Core's synchronous engine with its engine core in this process."""
    from vllm.v1.engine.llm_engine import LLMEngine

    config = build_config(model_dir, **kwargs)
    return LLMEngine(config, HarnessExecutor, log_stats=False, multiprocess_mode=False)


__all__ = [
    "FileRunner",
    "HarnessExecutor",
    "HarnessWorker",
    "build_config",
    "build_engine",
    "build_model",
    "file_prompt",
    "reference",
    "write_model_dir",
]
