# SPDX-License-Identifier: Apache-2.0
# Copied from vllm-nemotron-asr-streaming-plugin c201f17,
# tests/support/txgcap_harness.py, trimmed to what this suite uses
"""Core's startup order and state-group layouts for the graph-capture tests.

:class:`TxgCoreOrder` calls a model state's hooks in core's order, one call at a
time (``support.core_order``), with bindings that follow core's state-group
layout accessor (:func:`follow_state_group_layouts`): when core binds the state
layer's views it sets ``ModelState._state_group_layouts`` from them before the
model state's ``initialize_kv_cache``, and core's release of the profiling KV
cache (after ``clear_cudagraphs``) resets it to ``()``. A capture reads the state
pools only through that accessor.

The other functions set a built configuration's cache and scheduler values and
core's graph-memory estimate, as core does after construction. Core's CUDA
surface is ``support.fake_cuda``'s: these tests check ordering, inventory,
accounting and messages, never what a real graph computes.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from support import model_harness as h
from support.core_order import CoreOrder
from support.txg_api import Sizing

# ---------------------------------------------------------------------------
# Core's state-group layout accessor (TXG-CAP-008, TXG-LIFE-003)


def state_layer_of(env_or_runner: Any) -> Any:
    """The model's state layer (``NemotronStateLayer``)."""
    model = getattr(env_or_runner, "model", env_or_runner)
    return model._persistent_state_layer


def layouts_from_bound_views(runner: Any) -> tuple[Any, ...]:
    """What core's ``get_state_group_layouts`` builds from the views it just
    bound (``vllm/v1/worker/utils.py``): one ``StateGroupLayout`` for the one
    non-recomputable group, holding the state layer's bound ``kv_cache``
    views in the layer's spec order. Built with core's own function over a
    ``KVCacheConfig`` double of the fields it reads."""
    from vllm.v1.worker.utils import get_state_group_layouts

    layer = state_layer_of(runner)
    group = SimpleNamespace(
        manager_config=SimpleNamespace(recomputable=False),
        kv_cache_specs={layer.prefix: None},
    )
    return get_state_group_layouts(
        SimpleNamespace(kv_cache_groups=[group]),
        runner.vllm_config.compilation_config.static_forward_context,
    )


def follow_state_group_layouts(runner: Any) -> Any:
    """Make ``runner``'s pool bindings set ``ModelState._state_group_layouts``
    as core's model runner does: from the views it just bound, before the
    model state's ``initialize_kv_cache`` (``model_runner.py``,
    ``initialize_kv_cache``). Returns ``runner``. Idempotent with a harness
    that sets them itself: both set the same layouts."""
    state = runner.state
    original = state.initialize_kv_cache
    if getattr(original, "_txg_follows_layouts", False):
        return runner

    def initialize_kv_cache(*args: Any, **kwargs: Any) -> Any:
        state._state_group_layouts = layouts_from_bound_views(runner)
        return original(*args, **kwargs)

    initialize_kv_cache._txg_follows_layouts = True  # type: ignore[attr-defined]
    state.initialize_kv_cache = initialize_kv_cache
    return runner


def release_profiling_layouts(state: Any) -> None:
    """Core's release of the profiling KV cache after ``clear_cudagraphs``
    (``cudagraph_utils.py``, ``_teardown_profiling_state``): the accessor
    returns ``()`` until the serving cache is bound."""
    state._state_group_layouts = ()


def kv_cache_sizing(vllm_config: Any) -> str:
    """The KV-cache sizing (``txg_api.Sizing``) a configuration's effective
    cache values select, the extensible KV cache checked first: a startup
    plan's ``kv_cache_memory_bytes`` set with the extensible KV cache on
    leaves it on (TXG-MEM-018)."""
    cache = vllm_config.cache_config
    if getattr(cache, "enable_extensible_kv_cache", False):
        return Sizing.EXTENSIBLE
    if getattr(cache, "kv_cache_memory_bytes", None):
        return Sizing.BUDGET
    if getattr(cache, "num_gpu_blocks_override", None) is not None:
        return Sizing.BLOCK_COUNT
    return Sizing.PROFILED


def estimate_runs(vllm_config: Any) -> bool:
    """Whether core runs its graph-memory estimate, and with it the
    profiling capture (``vllm/v1/worker/gpu_worker.py``): the extensible KV
    cache off, no fixed budget (``kv_cache_memory_bytes`` unset or 0) and
    ``VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS`` not 0. A test's own reading
    of core, independent of the plugin's predicate."""
    import vllm.envs as envs

    cache = vllm_config.cache_config
    return (
        not getattr(cache, "enable_extensible_kv_cache", False)
        and not getattr(cache, "kv_cache_memory_bytes", None)
        and bool(envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS)
    )


def narrow_pool(bindings: Any, pages: int) -> Any:
    """The first ``pages`` pages of a state pool, as a pool of its own over
    the same storage (``base`` is the whole pool): what core binds when it
    binds views of fewer pages than its allocation holds."""
    pool = h.core_bindings(bindings)
    base = getattr(pool, "base", pool)
    assert 0 < pages <= base.capacity, (pages, base.capacity)
    return SimpleNamespace(
        layout=base.layout, capacity=pages, tensor=base.tensor[:pages], base=base
    )


class TxgCoreOrder(CoreOrder):
    """``CoreOrder`` whose bindings follow core's state-group layout accessor
    (:func:`follow_state_group_layouts`) and whose ``clear`` is followed by
    core's release of the profiling KV cache
    (:func:`release_profiling_layouts`), under the configuration's KV-cache
    sizing:

    * the profiling KV cache holds ``num_gpu_blocks_override`` blocks when
      that is set, otherwise ``min(max_num_seqs, max_cudagraph_capture_size)
      or 1`` blocks: ``max_num_seqs`` under the plain startup, one under an
      explicit NONE (``vllm/v1/worker/gpu/cudagraph_utils.py``;
      TXG-LIFE-004);
    * each binding first resolves the runner mode as core does
      (:func:`resolve_runner_mode`);
    * ``startup`` runs the profiling capture only when core's estimate runs
      (:func:`estimate_runs`), and under the extensible KV cache follows
      ``post_warmup`` with core's extension (:meth:`extend`).
    """

    def __init__(self, runner: Any, **kwargs: Any) -> None:
        super().__init__(follow_state_group_layouts(runner), **kwargs)
        #: The page count of the views :meth:`extend` bound, once it ran.
        self.final_count: int | None = None

    @property
    def vllm_config(self) -> Any:
        return self.runner.vllm_config

    def estimate_runs(self) -> bool:
        return estimate_runs(self.vllm_config)

    def extensible(self) -> bool:
        return kv_cache_sizing(self.vllm_config) == Sizing.EXTENSIBLE

    def profiling_capacity(self) -> int:
        """The block count of core's profiling KV cache
        (:func:`profiling_block_count`)."""
        return profiling_block_count(self.vllm_config)

    def bindings(self, capacity: int | None = None) -> Any:
        """A fresh state pool of ``capacity`` pages (the serving capacity
        unless given)."""
        bindings = h.real_bindings(
            h.model_spec(self.runner.model),
            capacity=self.capacity if capacity is None else capacity,
            device=self.device.type,
        )
        return h.BindingsSpy(bindings) if self.spy else bindings

    def bind_profiling(self, bindings: Any = None) -> Any:
        """Core's profiling KV cache, of :meth:`profiling_capacity` blocks
        unless ``bindings`` are given; core sizes it before it resolves the
        runner mode (:func:`resolve_runner_mode`)."""
        if bindings is None:
            bindings = self.bindings(self.profiling_capacity())
        resolve_runner_mode(self.state, self.vllm_config)
        return super().bind_profiling(bindings)

    def bind_serving(self, bindings: Any = None) -> Any:
        """Core's serving KV cache, after it resolves the runner mode."""
        resolve_runner_mode(self.state, self.vllm_config)
        return super().bind_serving(bindings)

    def extend(self, final: int | None = None) -> Any:
        """Core's extension of the extensible KV cache after
        ``post_warmup`` and before the first request
        (``vllm/v1/worker/extensible_kv_cache.py``, ``extend_kv_cache``):
        ``bind_kv_cache`` alone over the same storage with ``final`` pages
        (the serving pool's whole allocation unless given), with no
        ``initialize_kv_cache`` and no new state-group layout. ``final`` above
        the bound views' page count binds views of more pages than the
        serving capture read (a pool from :func:`narrow_pool`). Returns the
        bindings, now the serving ones."""
        pool = h.core_bindings(self.serving_bindings)
        base = getattr(pool, "base", pool)
        final = base.capacity if final is None else final
        extended = narrow_pool(base, final)
        h.state_layer_of(self.runner.model).bind_kv_cache(extended.tensor)
        config = getattr(self.state, "kv_cache_config", None)
        if config is not None and hasattr(config, "num_blocks"):
            config.num_blocks = final
        self.runner.bindings = self.serving_bindings = extended
        self.final_count = final
        return extended

    def startup(
        self,
        *,
        profiling: bool | None = None,
        warmup: bool = False,
        verify: bool = True,
        extend: bool | None = None,
    ) -> Any:
        """``CoreOrder.startup`` under the configuration's sizing:
        ``profiling`` defaults to whether core's estimate runs, and
        ``extend`` to whether the extensible KV cache is on and ``verify``
        ran ``post_warmup``."""
        if profiling is None:
            profiling = self.estimate_runs()
        bindings = super().startup(profiling=profiling, warmup=warmup, verify=verify)
        if extend is None:
            extend = verify and self.extensible()
        if extend:
            bindings = self.extend()
        return bindings

    def clear(self) -> None:
        super().clear()
        release_profiling_layouts(self.state)


# ---------------------------------------------------------------------------
# Builders


def profiling_block_count(vllm_config: Any) -> int:
    """The block count of core's profiling KV cache for ``vllm_config``
    (``_init_minimal_kv_cache_for_profiling`` in
    ``vllm/v1/worker/gpu/cudagraph_utils.py``, with ``may_override_num_blocks``):
    ``num_gpu_blocks_override`` when set, otherwise ``min(max_num_seqs,
    max_cudagraph_capture_size) or 1``, read from the configuration as core's
    build left it, before core resolves the runner mode (TXG-LIFE-004)."""
    override = getattr(vllm_config.cache_config, "num_gpu_blocks_override", None)
    if override is not None:
        return int(override)
    sizes = getattr(vllm_config.compilation_config, "max_cudagraph_capture_size", None)
    seqs = int(vllm_config.scheduler_config.max_num_seqs)
    return min(seqs, int(sizes or 0)) or 1


def resolve_runner_mode(state: Any, vllm_config: Any) -> Any:
    """Core's resolution of the runner mode when it initializes a KV cache,
    before the model state's ``initialize_kv_cache``
    (``GPUModelRunner.initialize_kv_cache``: the model state's graph support,
    and no piecewise capture, since the model has no compiled submodule and
    breakable graphs are off). Core stores the resolved mode on the
    compilation configuration, where the model state reads it (REG-ENG-017,
    TXG-CFG-018)."""
    support, name = state.get_additional_cg_support()
    compilation = vllm_config.compilation_config
    return compilation.resolve_cudagraph_mode_and_sizes(
        support,
        name,
        piecewise_capture_available=bool(compilation.use_breakable_cudagraph),
    )


def set_cache(vllm_config: Any, **values: Any) -> None:
    """Set effective cache values as core does after construction (a startup
    plan's ``kv_cache_memory_bytes``; the engine disabling the extensible KV
    cache), without re-running the configuration's validators. The CPU
    platform resolves the extensible KV cache off, so a CPU environment sets
    its sizing here."""
    cache = vllm_config.cache_config
    for key, value in values.items():
        try:
            setattr(cache, key, value)
        except Exception:  # noqa: BLE001 - validated dataclass
            object.__setattr__(cache, key, value)


def set_scheduler(vllm_config: Any, **values: Any) -> None:
    """Set scheduler values (``max_num_active_seqs``) on a built
    configuration, as ``set_cache`` does."""
    scheduler = vllm_config.scheduler_config
    for key, value in values.items():
        try:
            setattr(scheduler, key, value)
        except Exception:  # noqa: BLE001 - validated dataclass
            object.__setattr__(scheduler, key, value)


def _set_env_attr(monkeypatch: Any, name: str, value: Any) -> None:
    """Pin ``vllm.envs.<name>`` for the test, in case core's environment cache
    is on. ``vllm.envs`` serves its settings through the module
    ``__getattr__``, so the module has no attribute of that name:
    ``monkeypatch.setattr`` would record the value ``__getattr__`` returns as
    the old attribute and restore it as a real one, which then shadows
    ``__getattr__`` for every later test. Set and remove the entry in the
    module dictionary instead, so the undo deletes what the test added."""
    import vllm.envs as envs

    namespace = vars(envs)
    if name in namespace:
        monkeypatch.setattr(envs, name, value)
    else:
        monkeypatch.setitem(namespace, name, value)


def set_estimate(monkeypatch: Any, enabled: bool) -> None:
    monkeypatch.setenv(
        "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "1" if enabled else "0"
    )
    _set_env_attr(monkeypatch, "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", enabled)
