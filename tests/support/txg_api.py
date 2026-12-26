# SPDX-License-Identifier: Apache-2.0
# Copied from vllm-nemotron-asr-streaming-plugin c201f17,
# tests/support/txg_api.py, trimmed to what this suite uses
"""Core's KV-cache sizings, as the capture tests choose them: the settings of a
built configuration and the engine arguments of a serve command.
"""

from __future__ import annotations

from typing import Any


class Sizing:
    """Core's KV-cache sizings (the specs' preamble), as the tests choose
    them. The extensible KV cache is core's default on CUDA: neither fixed
    setting, and ``enable_extensible_kv_cache`` on. A profiled budget is
    ``--no-enable-extensible-kv-cache`` with neither fixed setting. Either
    fixed setting (``--num-gpu-blocks-override``,
    ``--kv-cache-memory-bytes``) turns the extensible KV cache off."""

    EXTENSIBLE = "extensible"
    PROFILED = "profiled"
    BLOCK_COUNT = "block_count"
    BUDGET = "budget"
    ALL = (EXTENSIBLE, PROFILED, BLOCK_COUNT, BUDGET)


def sizing_settings(
    sizing: str, *, blocks: int | None = None, budget: int | None = None
) -> dict[str, Any]:
    """The cache settings of ``sizing``: ``num_gpu_blocks_override``,
    ``kv_cache_memory_bytes`` and ``enable_extensible_kv_cache``.
    ``blocks`` is required for :attr:`Sizing.BLOCK_COUNT` and ``budget``
    for :attr:`Sizing.BUDGET`; neither is accepted for another sizing, so a
    test sets an override only where its spec names one."""
    if sizing not in Sizing.ALL:
        raise ValueError(f"unknown KV-cache sizing {sizing!r}")
    if (blocks is not None) != (sizing == Sizing.BLOCK_COUNT):
        raise ValueError(f"blocks={blocks!r} does not fit the sizing {sizing!r}")
    if (budget is not None) != (sizing == Sizing.BUDGET):
        raise ValueError(f"budget={budget!r} does not fit the sizing {sizing!r}")
    return {
        "num_gpu_blocks_override": blocks,
        "kv_cache_memory_bytes": budget,
        "enable_extensible_kv_cache": sizing == Sizing.EXTENSIBLE,
    }


def sizing_arguments(
    sizing: str, *, blocks: int | None = None, budget: int | None = None
) -> dict[str, Any]:
    """The engine arguments (``AsyncEngineArgs`` or ``CacheConfig``
    keywords) a serve command of ``sizing`` sets, which the configuration's
    validators and the plugin's configuration hook see: none for core's
    default, the extensible KV cache, which a command without KV-cache
    options selects; ``enable_extensible_kv_cache`` false for a profiled
    budget; ``num_gpu_blocks_override`` or ``kv_cache_memory_bytes`` for a
    fixed block count or budget, each of which turns the extensible KV cache
    off. ``blocks`` and ``budget`` follow :func:`sizing_settings`."""
    settings = sizing_settings(sizing, blocks=blocks, budget=budget)
    if sizing == Sizing.EXTENSIBLE:
        return {}
    if sizing == Sizing.PROFILED:
        return {"enable_extensible_kv_cache": False}
    if sizing == Sizing.BLOCK_COUNT:
        return {"num_gpu_blocks_override": int(settings["num_gpu_blocks_override"])}
    return {"kv_cache_memory_bytes": int(settings["kv_cache_memory_bytes"])}
