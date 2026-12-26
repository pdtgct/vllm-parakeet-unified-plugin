# SPDX-License-Identifier: Apache-2.0
"""Config parser ``parakeet_unified``.

Selected with ``--config-format parakeet_unified``. The converter
(``vllm_parakeet_unified.convert``) wrote the serving configuration; this parser
returns it as ``ParakeetUnifiedServingConfig``. Like the Nemotron plugin's
parser it is a function of the checkpoint files alone: it never reads dictionary
``hf_overrides`` (core applies those to the returned configuration, and
``verify_and_update_model_config`` validates the result), and it refuses a
callable ``hf_overrides``, which cannot be validated.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from vllm.transformers_utils.config_parser_base import ConfigParserBase
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

from vllm_parakeet_unified.identity import ARCHITECTURE, CONFIG_FORMAT
from vllm_parakeet_unified.serving_config import ParakeetUnifiedServingConfig


class ParakeetUnifiedConfigParser(ConfigParserBase):
    """Parse a directory the Parakeet Unified converter wrote."""

    def parse(
        self,
        model: str | Path,
        trust_remote_code: bool,
        revision: str | None = None,
        code_revision: str | None = None,
        **kwargs: Any,
    ) -> tuple[dict, ParakeetUnifiedServingConfig]:
        if callable(kwargs.get("hf_overrides")):
            raise ValueError(
                f"--config-format {CONFIG_FORMAT} supports only the "
                "dictionary form of --hf-overrides; a callable cannot be used"
            )
        config = get_hf_file_to_dict("config.json", model, revision or "main")
        if config is None:
            raise OSError(f"config.json not found for {model!r}")
        if not isinstance(config, dict):
            raise ValueError(f"config.json of {model!r} must hold a JSON object")
        if config.get("architectures") != [ARCHITECTURE]:
            raise ValueError(
                f"{model!r} is not a converted Parakeet Unified directory: its "
                f"architectures are {config.get('architectures')!r}, not "
                f"['{ARCHITECTURE}'] (convert the checkpoint with "
                "python -m vllm_parakeet_unified.convert)"
            )
        served = copy.deepcopy(config)
        return served, ParakeetUnifiedServingConfig(**copy.deepcopy(served))
