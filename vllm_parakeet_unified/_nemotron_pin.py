# SPDX-License-Identifier: Apache-2.0
"""The commit of the Nemotron streaming plugin this package is built and
tested against.

The model-info cache of core keys on the files of the lazy model's package
only (``vllm_parakeet_unified``), while this package's classes subclass the
Nemotron plugin's. Keeping the pinned commit in a module of this package means
a move of the pin changes the package's hash, and so the cache key. It must
equal the commit in ``pyproject.toml``'s dependency.
"""

NEMOTRON_COMMIT = "7ed1a634c2b4056e1ab6f78c2cabc91f471d181b"
