# AGENTS.md

Out-of-tree vLLM plugin for buffered streaming Parakeet Unified ASR. It depends on a pinned commit of
the Nemotron streaming plugin (`vllm-nemotron-asr-streaming`), whose `docs/implementation-layout.md`
lists the names this package imports, under "Modules other plugins import".

## Where things are

- [docs/high-level-design.md](docs/high-level-design.md): the design. Change it with the code.
- [docs/intent/parakeet-unified/parakeet-unified-specs.md](docs/intent/parakeet-unified/parakeet-unified-specs.md):
  the checks. This repository owns the prefix `OR`. IDs with another prefix, such as `REG-ENG-005`,
  name specs of the Nemotron repository.
- [docs/evidence.md](docs/evidence.md): results, each with the code it was measured on.
- `tests/conftest.py` and [README.md](README.md#tests): test inputs and commands.

## Working rules

- Cite only public sources (vLLM, NVIDIA NeMo, Hugging Face model cards, published papers, public NVIDIA
  documentation). Never add proprietary material.
- Sign commits and add a DCO line: `Signed-off-by: Name <email>`.
- The Nemotron pin is in `pyproject.toml` and `vllm_parakeet_unified/_nemotron_pin.py`; a test checks that
  they agree. Move it only in a reviewed pull request that reruns this suite, on CPU and GPU, against the
  new commit.
- An import of another Nemotron name needs a pinned commit whose list, and the test of that list, carry it.
- `README.md` and `docs/quickstart.md` install one frontend release; a test checks that they agree. The tests use
  the commit in `pyproject.toml`, which can be later.
- Files under `tests/support/` headed "Copied from vllm-nemotron-asr-streaming-plugin c201f17" are trimmed
  copies. Fix a defect in both repositories.
- Run `ruff check` and `ruff format --check` before a commit.
