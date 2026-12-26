# SPDX-License-Identifier: Apache-2.0
"""``vllm.general_plugins`` entry point of the Parakeet Unified plugin.

``register`` is independent of the Nemotron plugin's: core calls every allowed
general plugin in entry-point order and filters only by name, so
``VLLM_PLUGINS=parakeet_unified`` alone must serve Parakeet Unified.
It checks the core, then registers the two architectures (buffered streaming and
whole files) with their configuration hooks, the ``parakeet_unified`` config
parser and the tokenizer mode with its renderer.
It is idempotent and independent of the order of the two plugins' calls. It
imports no model class module, initializes no device and loads no weights.
"""

from __future__ import annotations


def _require_core() -> None:
    """Refuse a vLLM build without RFC 1's state layer and vllm#67583's
    model-state hooks, naming every missing item, before any registry
    changes. The check is the Nemotron plugin's own."""
    from vllm_nemotron_asr_streaming.engine_flags import missing_core_items

    missing = missing_core_items()
    if missing:
        raise RuntimeError(
            "vllm-parakeet-unified requires a vLLM build with RFC 1's state "
            "layer and vllm#67583's model-state hooks; this build lacks "
            + ", ".join(missing)
        )


def register() -> None:
    """Register Parakeet Unified with vLLM. Safe to call more than once."""
    _require_core()

    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.transformers_utils import config as transformers_config

    from vllm_parakeet_unified.card_parser import ParakeetUnifiedConfigParser
    from vllm_parakeet_unified.identity import (
        ARCHITECTURE,
        CONFIG_FORMAT,
        LAZY_MODEL,
        TOKENIZER_MODE,
        WHOLE_FILE_ARCHITECTURE,
        WHOLE_FILE_LAZY_MODEL,
    )
    from vllm_parakeet_unified.streaming_config import ParakeetUnifiedStreamingConfig
    from vllm_parakeet_unified.whole_file_config import (
        ParakeetUnifiedWholeFileConfig,
    )

    for architecture, lazy_model, config_hook in (
        (ARCHITECTURE, LAZY_MODEL, ParakeetUnifiedStreamingConfig),
        (
            WHOLE_FILE_ARCHITECTURE,
            WHOLE_FILE_LAZY_MODEL,
            ParakeetUnifiedWholeFileConfig,
        ),
    ):
        module_name, _, class_name = lazy_model.partition(":")
        registered = ModelRegistry.models.get(architecture)
        if (
            getattr(registered, "module_name", None) != module_name
            or getattr(registered, "class_name", None) != class_name
        ):
            ModelRegistry.register_model(architecture, lazy_model)
        MODELS_CONFIG_MAP[architecture] = config_hook

    parsers = transformers_config._CONFIG_FORMAT_TO_CONFIG_PARSER
    if parsers.get(CONFIG_FORMAT) is not ParakeetUnifiedConfigParser:
        transformers_config.register_config_parser(CONFIG_FORMAT)(
            ParakeetUnifiedConfigParser
        )

    # The Nemotron tokenizer class serves this mode too: it makes the model's
    # control tokens special, which the stream's park token needs.
    tokenizer_target = (
        "vllm_nemotron_asr_streaming.tokenizer_mode",
        "NemotronAsrStreamingTokenizer",
    )
    if TokenizerRegistry.tokenizers.get(TOKENIZER_MODE) != tokenizer_target:
        TokenizerRegistry.register(TOKENIZER_MODE, *tokenizer_target)

    # In this core build the tokenizer mode also selects the renderer; the
    # standard HF renderer serves token-id prompts with multimodal data.
    renderer_target = ("vllm.renderers.hf", "HfRenderer")
    if RENDERER_REGISTRY.renderers.get(TOKENIZER_MODE) != renderer_target:
        RENDERER_REGISTRY.register(TOKENIZER_MODE, *renderer_target)

    for architecture in (ARCHITECTURE, WHOLE_FILE_ARCHITECTURE):
        if ModelRegistry.models.get(architecture) is None:
            raise RuntimeError(f"{architecture!r} was not registered")
