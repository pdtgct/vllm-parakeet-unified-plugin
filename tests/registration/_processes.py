# SPDX-License-Identifier: Apache-2.0
"""Fresh-process helpers for the registration tests: each case runs its code in
a new interpreter, because registration mutates process-global registries."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

#: Prints the registries' entries for both plugins as one JSON object.
STATE = textwrap.dedent(
    """
    import json

    def state():
        from vllm.model_executor.models import ModelRegistry
        from vllm.model_executor.models.config import MODELS_CONFIG_MAP
        from vllm.renderers.registry import RENDERER_REGISTRY
        from vllm.tokenizers.registry import TokenizerRegistry
        from vllm.transformers_utils import config as tc

        def lazy(arch):
            m = ModelRegistry.models.get(arch)
            return None if m is None else f"{m.module_name}:{m.class_name}"

        def named(obj):
            return None if obj is None else f"{obj.__module__}.{obj.__qualname__}"

        parsers = tc._CONFIG_FORMAT_TO_CONFIG_PARSER
        return {
            "parakeet_model": lazy("ParakeetUnifiedForRNNT"),
            "parakeet_config": named(MODELS_CONFIG_MAP.get("ParakeetUnifiedForRNNT")),
            "nemotron_model": lazy("Nemotron3_5AsrStreamingForRNNT"),
            "nemotron_config": named(
                MODELS_CONFIG_MAP.get("Nemotron3_5AsrStreamingForRNNT")
            ),
            "parakeet_parser": named(parsers.get("parakeet_unified")),
            "nemotron_parser": named(parsers.get("nemotron_asr_streaming")),
            "parakeet_tokenizer": TokenizerRegistry.tokenizers.get("parakeet_unified"),
            "nemotron_tokenizer": TokenizerRegistry.tokenizers.get(
                "nemotron_asr_streaming"
            ),
            "parakeet_renderer": RENDERER_REGISTRY.renderers.get("parakeet_unified"),
            "nemotron_renderer": RENDERER_REGISTRY.renderers.get(
                "nemotron_asr_streaming"
            ),
        }
    """
)


def run_child(code: str, *, env: dict[str, str] | None = None, path=()) -> dict:
    """Run ``code`` in a fresh interpreter and return the JSON object on its
    last output line. ``path`` entries come first on ``PYTHONPATH``, ahead of
    this process's own ``sys.path``."""
    environ = dict(os.environ)
    environ["PYTHONPATH"] = os.pathsep.join(
        [*map(str, path), *(p for p in sys.path if p)]
    )
    environ.pop("VLLM_PLUGINS", None)
    environ.update(env or {})
    # A neutral working directory: ``-c`` puts it first on ``sys.path``, ahead of
    # the entry-point records under test, and this repository's root may hold an
    # editable install's ``egg-info``.
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=environ,
        timeout=600,
        cwd=tempfile.gettempdir(),
        check=False,
    )
    if done.returncode != 0:
        raise AssertionError(
            f"child failed ({done.returncode}):\n{done.stderr[-4000:]}"
        )
    return json.loads(done.stdout.strip().splitlines()[-1])


def installed_record(name: str) -> bool:
    """Whether distribution ``name`` is installed with entry points."""
    try:
        return bool(distribution(name).entry_points)
    except PackageNotFoundError:
        return False


def copy_record(directory: Path, name: str) -> None:
    """Copy the installed record of distribution ``name`` (its ``METADATA`` and
    ``entry_points.txt``) to ``directory``, so a test can order two records on
    ``sys.path`` without moving the packages."""
    record = distribution(name)
    info = directory / f"{name.replace('-', '_')}-{record.version}.dist-info"
    info.mkdir(parents=True)
    for file in ("METADATA", "entry_points.txt"):
        text = record.read_text(file)
        if text is None:
            raise FileNotFoundError(f"the installed record of {name} has no {file}")
        (info / file).write_text(text)
