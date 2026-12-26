# SPDX-License-Identifier: Apache-2.0
"""The whole-file architecture on the CPU: its engine configuration over the
converted directory ``parakeet_harness`` writes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: The settings the documentation gives for this architecture.
STEP_TOKENS = 24_576
MAX_MODEL_LEN = 7_600


def build_vllm_config(
    model_dir: Path,
    *,
    max_num_seqs: int = 4,
    blocks: int | None = -1,
    max_model_len: int = MAX_MODEL_LEN,
    step_tokens: int = STEP_TOKENS,
    enforce_eager: bool = True,
    async_scheduling: bool = False,
    overrides: dict[str, Any] | None = None,
    device: str = "cpu",
    **scheduler: Any,
) -> Any:
    """The engine configuration of a whole-file server. ``blocks`` defaults to
    one per sequence and the null block."""
    from vllm.config import (
        CacheConfig,
        CompilationConfig,
        DeviceConfig,
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    from vllm_parakeet_unified import register
    from vllm_parakeet_unified.identity import WHOLE_FILE_ARCHITECTURE

    register()
    model_config = ModelConfig(
        model=str(model_dir),
        config_format="parakeet_unified",
        tokenizer_mode="parakeet_unified",
        hf_overrides={
            "architectures": [WHOLE_FILE_ARCHITECTURE],
            **(overrides or {}),
        },
        enforce_eager=enforce_eager,
        dtype="float32",
        max_model_len=max_model_len,
    )
    compilation: dict[str, Any] = {}
    if not enforce_eager:
        compilation["compilation_config"] = CompilationConfig(
            mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
        )
    return VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device=device),
        cache_config=CacheConfig(
            enable_prefix_caching=False,
            num_gpu_blocks_override=max_num_seqs + 1 if blocks == -1 else blocks,
        ),
        **compilation,
        scheduler_config=SchedulerConfig.default_factory(
            async_scheduling=async_scheduling,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            enable_chunked_prefill=False,
            max_num_batched_tokens=step_tokens,
            **scheduler,
        ),
    )
