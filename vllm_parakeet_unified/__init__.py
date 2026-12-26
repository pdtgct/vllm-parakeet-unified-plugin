# SPDX-License-Identifier: Apache-2.0
"""Parakeet Unified plugin for vLLM core.

``register`` is the ``vllm.general_plugins`` entry point. Importing this package
does not import vLLM, torch or the Nemotron plugin.

The model registry names the model class through this package,
``vllm_parakeet_unified:ParakeetUnifiedForRNNT``. Core keys its model-info cache
on a hash of the referenced module's file, and for a package's ``__init__.py``
the hash covers every module of the package, so a changed class setting (or a
moved Nemotron pin, ``_nemotron_pin``) invalidates the entry. The package
resolves the class on first access (:func:`__getattr__`), so importing it still
imports no model module.
"""

from __future__ import annotations

import logging
from typing import Any

from .identity import ARCHITECTURE
from .plugin import register

__all__ = ["ARCHITECTURE", "create_session_factory", "register"]

_MODEL_CLASS = "ParakeetUnifiedForRNNT"


def _place_logger_under_vllm() -> None:
    """Make vLLM's ``vllm`` logger the parent of the package's root logger.

    Core's default logging configuration attaches its handler to ``vllm``
    alone, so without this a module logger of the package has no handler under
    ``vllm serve``. Only the parent changes. Setting the root logger's own level
    again clears the level decisions that loggers cache, which assigning
    ``parent`` does not. ``getLogger`` imports no vLLM module. Python documents
    ``Logger.parent`` as read-only; vLLM-Omni assigns it the same way for
    ``vllm_omni``.
    """
    root = logging.getLogger(__name__)
    root.parent = logging.getLogger("vllm")
    root.setLevel(root.level)


_place_logger_under_vllm()


def create_session_factory(engine_client: Any, model_config: Any):
    """``vllm_riva_frontend.session_factories`` entry point: the session factory
    for a served Parakeet Unified model, else ``None``.

    The frontend calls every installed factory entry point whichever plugins
    ``VLLM_PLUGINS`` names and requires exactly one to accept, so this decides
    from the model configuration alone and imports nothing else (not numpy, not
    the Nemotron plugin) before it knows the model is this architecture's."""
    architecture = getattr(model_config, "architecture", None)
    if not architecture:
        names = getattr(model_config, "architectures", None) or ()
        architecture = next(iter(names), None)
    if architecture != ARCHITECTURE:
        return None
    from vllm_nemotron_asr_streaming.session.factory import build_session_factory

    from .session import ParakeetSessionFactory

    return build_session_factory(ParakeetSessionFactory, engine_client, model_config)


def __getattr__(name: str) -> Any:
    """The model class, imported from ``.serving_model`` on first access; any
    other missing attribute raises ``AttributeError``."""
    if name == _MODEL_CLASS:
        from .serving_model import ParakeetUnifiedForRNNT

        return ParakeetUnifiedForRNNT
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
