# SPDX-License-Identifier: Apache-2.0
"""Names this package registers. Importing this module imports nothing else."""

from __future__ import annotations

#: ``architectures[0]`` of a converted ``nvidia/parakeet-unified-en-0.6b``
#: directory and its model-registry key: buffered streaming.
ARCHITECTURE = "ParakeetUnifiedForRNNT"

#: The architecture of a whole-file server, over the same converted directory:
#: ``--hf-overrides '{"architectures": ["ParakeetUnifiedWholeFileForRNNT"]}'``.
WHOLE_FILE_ARCHITECTURE = "ParakeetUnifiedWholeFileForRNNT"

#: The config format (``--config-format``) and the tokenizer mode
#: (``--tokenizer-mode``) this package registers.
CONFIG_FORMAT = "parakeet_unified"
TOKENIZER_MODE = "parakeet_unified"

#: The package resolves each class on first access, so core keys its model-info
#: cache on every module of the package (the pattern of the Nemotron plugin's
#: REG-019).
LAZY_MODEL = "vllm_parakeet_unified:ParakeetUnifiedForRNNT"
WHOLE_FILE_LAZY_MODEL = "vllm_parakeet_unified:ParakeetUnifiedWholeFileForRNNT"

__all__ = [
    "ARCHITECTURE",
    "CONFIG_FORMAT",
    "LAZY_MODEL",
    "TOKENIZER_MODE",
    "WHOLE_FILE_ARCHITECTURE",
    "WHOLE_FILE_LAZY_MODEL",
]
