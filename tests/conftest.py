# SPDX-License-Identifier: Apache-2.0
# Copied from vllm-nemotron-asr-streaming-plugin c201f17, tests/conftest.py, trimmed
"""Test tiers.

* unmarked: CPU tests needing only this package, the Nemotron streaming plugin
  and their pure-Python dependencies.
* ``engine``: CPU tests that import the target vLLM core (``pdtgct/vllm`` at
  ``fab1cba836``: RFC 1's state layer with vllm#67583's model-state hooks, on
  ``PYTHONPATH``). Skipped when no state-layer build imports.
* ``gpu``: installed-engine tests on a CUDA device, with both plugins and the
  core installed. Skipped without CUDA.

Environment variables name the data that some tests need. Those tests skip
without it.

* ``PARAKEET_UNIFIED_CKPT``: the ``.nemo`` archive.
* ``PARAKEET_UNIFIED_FRAMES``: ``CLIPS_MANIFEST=REF_DIR``, a clip manifest file
  and the references ``make_nemo_buffered_reference.py`` wrote from it.
* ``PARAKEET_UNIFIED_CLIPS`` and ``PARAKEET_UNIFIED_REF``: a directory with
  ``manifest.json`` and the clips, and the directory
  ``make_nemo_reference.py`` wrote.
* ``PARAKEET_UNIFIED_FILES``: ``REFERENCES=AUDIO_DIR``, a larger set of whole
  files with NeMo's offline token IDs; ``PARAKEET_UNIFIED_FILES_COUNT`` files
  of it are used, 64 by default. ``test_whole_file_parity`` gives the format.
* ``PARAKEET_UNIFIED_BUFFERED``: ``CLIPS_DIR=REF_DIR`` pairs separated by
  ``:``, with references from ``make_nemo_buffered_reference.py``.
* ``PARAKEET_UNIFIED_SIZE_REFERENCE``: the file ``make_size_reference.py``
  wrote (about 6 MB, so it is not in the repository).
* ``PARAKEET_UNIFIED_EVIDENCE``: optional; a directory in which the GPU tests
  leave their requests, replies and logs.
* ``PARAKEET_UNIFIED_ENGINE_SECONDS``: optional; the longest run of one engine
  of ``test_whole_file_gpu``, 3600 by default.
"""

from __future__ import annotations

import importlib
import inspect

import pytest


def _engine_available() -> bool:
    """A state-layer build: ``MambaManager.layer_config`` takes
    ``recomputable`` and ``MambaAttentionBackendEnum`` has
    ``PERSISTENT_STATE`` (RFC 1's state layer)."""
    try:
        managers = importlib.import_module("vllm.v1.core.single_type_kv_cache_manager")
        backends = importlib.import_module("vllm.v1.attention.backends.registry")
    except Exception:
        return False
    layer_config = getattr(managers.MambaManager, "layer_config", None)
    try:
        return (
            layer_config is not None
            and "recomputable" in inspect.signature(layer_config).parameters
            and "PERSISTENT_STATE" in backends.MambaAttentionBackendEnum.__members__
        )
    except (TypeError, ValueError):
        return False


def _cuda_available() -> bool:
    try:
        import torch
    except Exception:
        return False
    return bool(torch.cuda.is_available())


ENGINE = _engine_available()
CUDA = _cuda_available()


def pytest_report_header(config: pytest.Config) -> list[str]:
    """The source of each package under test: an environment can hold an
    installed Nemotron plugin besides the one on ``PYTHONPATH``."""
    lines = []
    for name in ("vllm_parakeet_unified", "vllm_nemotron_asr_streaming", "vllm"):
        try:
            lines.append(f"{name}: {importlib.import_module(name).__file__}")
        except ImportError as error:
            lines.append(f"{name}: not importable ({error})")
    return lines


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "engine: needs the state-layer vLLM build")
    config.addinivalue_line("markers", "gpu: needs an installed engine on CUDA")


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    for item in items:
        if "engine" in item.keywords and not ENGINE:
            item.add_marker(
                pytest.mark.skip(reason="no vLLM core with RFC 1's state layer imports")
            )
        if "gpu" in item.keywords and not CUDA:
            item.add_marker(pytest.mark.skip(reason="no CUDA device"))
