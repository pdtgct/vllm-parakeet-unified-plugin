# SPDX-License-Identifier: Apache-2.0
"""Registration independent of the Nemotron plugin, the config parser, the
Nemotron pin and graph selection.

A registration case runs in a fresh process: registration changes process-global
registries, and the cases are about what a process that loaded only some plugins
sees. The cases that read installed distribution records skip where the two
distributions are not installed (``pip install -e .``)."""

from __future__ import annotations

import logging
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from registration._processes import STATE, copy_record, installed_record, run_child

pytest.importorskip("vllm")

pytestmark = pytest.mark.engine

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
PROJECT = PYPROJECT["project"]
PARAKEET, NEMOTRON = "vllm-parakeet-unified", "vllm-nemotron-asr-streaming"

PARAKEET_STATE = {
    "parakeet_model": "vllm_parakeet_unified:ParakeetUnifiedForRNNT",
    "parakeet_config": (
        "vllm_parakeet_unified.streaming_config.ParakeetUnifiedStreamingConfig"
    ),
    "parakeet_parser": "vllm_parakeet_unified.card_parser.ParakeetUnifiedConfigParser",
    "parakeet_tokenizer": [
        "vllm_nemotron_asr_streaming.tokenizer_mode",
        "NemotronAsrStreamingTokenizer",
    ],
    "parakeet_renderer": ["vllm.renderers.hf", "HfRenderer"],
}
NEMOTRON_STATE = {
    "nemotron_model": "vllm_nemotron_asr_streaming:Nemotron3_5AsrStreamingForRNNT",
    "nemotron_config": (
        "vllm_nemotron_asr_streaming.streaming_config.Nemotron3_5AsrStreamingConfig"
    ),
    "nemotron_parser": (
        "vllm_nemotron_asr_streaming.card_parser.NemotronAsrStreamingConfigParser"
    ),
    "nemotron_tokenizer": [
        "vllm_nemotron_asr_streaming.tokenizer_mode",
        "NemotronAsrStreamingTokenizer",
    ],
    "nemotron_renderer": ["vllm.renderers.hf", "HfRenderer"],
}
BOTH = {**PARAKEET_STATE, **NEMOTRON_STATE}
PARAKEET_ALONE = {**PARAKEET_STATE, **dict.fromkeys(NEMOTRON_STATE)}

CALL = {
    "parakeet": "import vllm_parakeet_unified as p; p.register()",
    "nemotron": "import vllm_nemotron_asr_streaming as n; n.register()",
}


def _run(*calls: str) -> dict:
    code = STATE + "\n".join(CALL[c] for c in calls) + "\nprint(json.dumps(state()))"
    return run_child(code)


# ---------------------------------------------------------------- the pin


def test_the_pin_equals_the_dependency_commit():
    """``_nemotron_pin.NEMOTRON_COMMIT`` is the commit of ``pyproject.toml``'s
    Nemotron dependency."""
    from vllm_parakeet_unified._nemotron_pin import NEMOTRON_COMMIT

    (dependency,) = [d for d in PROJECT["dependencies"] if d.startswith(NEMOTRON)]
    assert dependency.rsplit("@", 1)[1] == NEMOTRON_COMMIT
    assert len(NEMOTRON_COMMIT) == 40 and set(NEMOTRON_COMMIT) <= set(
        "0123456789abcdef"
    )


def test_the_documents_install_one_frontend_commit():
    """The README's table, its install command and the quick start's name the
    same frontend release. The tests' frontend can be a later commit."""
    readme = (ROOT / "README.md").read_text()
    quickstart = (ROOT / "docs" / "quickstart.md").read_text()
    install = r'pip install "git\+\S+/vllm-riva-frontend\.git@([0-9a-f]{40})"'
    (commit,) = re.findall(install, readme)
    assert re.findall(install, quickstart) == [commit]
    assert f"commit `{commit}`" in readme
    (frontend,) = [
        d
        for d in PYPROJECT["dependency-groups"]["test"]
        if d.startswith("vllm-riva-frontend ")
    ]
    assert re.fullmatch(r"[0-9a-f]{40}", frontend.rsplit("@", 1)[1])


# ------------------------------------------------------------ registration


def test_importing_the_package_imports_nothing_heavy():
    out = run_child(
        "import json, sys\n"
        "import vllm_parakeet_unified\n"
        "heavy = ['vllm', 'torch', 'numpy', 'transformers',\n"
        "         'vllm_nemotron_asr_streaming']\n"
        "print(json.dumps([m for m in heavy if m in sys.modules]))\n"
    )
    assert out == []


@pytest.mark.parametrize(
    ("calls", "expected"),
    [
        (("parakeet",), PARAKEET_ALONE),
        (("parakeet", "parakeet", "parakeet"), PARAKEET_ALONE),
        (("nemotron", "parakeet"), BOTH),
        (("parakeet", "nemotron"), BOTH),
        (("parakeet", "nemotron", "parakeet"), BOTH),
    ],
)
def test_register_makes_its_own_entries_in_any_order(calls, expected):
    assert _run(*calls) == expected


def test_the_core_check_refuses_before_any_registry_change():
    """A core without the state layer raises, naming every missing item, and
    registers nothing."""
    code = STATE + (
        "import vllm_nemotron_asr_streaming.engine_flags as flags\n"
        "flags.missing_core_items = lambda: ['vllm.x.y', 'vllm.z']\n"
        "import vllm_parakeet_unified as p\n"
        "try:\n"
        "    p.register()\n"
        "    message = None\n"
        "except RuntimeError as error:\n"
        "    message = str(error)\n"
        "print(json.dumps({'message': message, 'state': state()}))\n"
    )
    out = run_child(code)
    assert "vllm.x.y, vllm.z" in out["message"]
    assert out["state"] == dict.fromkeys(BOTH)


@pytest.mark.skipif(
    not installed_record(PARAKEET) or not installed_record(NEMOTRON),
    reason="vllm-parakeet-unified and vllm-nemotron-asr-streaming are not both "
    "installed as distributions",
)
@pytest.mark.parametrize("order", [(PARAKEET, NEMOTRON), (NEMOTRON, PARAKEET)])
@pytest.mark.parametrize(
    ("plugins", "expected"),
    [
        ("parakeet_unified", PARAKEET_ALONE),
        ("nemotron_asr_streaming,parakeet_unified", BOTH),
    ],
)
def test_core_loads_the_installed_entry_points(tmp_path, order, plugins, expected):
    """Core's ``load_general_plugins`` over the installed distribution records,
    with no manual ``register``. Entry points are discovered in ``sys.path``
    order, so a copy of each installed record is put first on it in ``order``."""
    directories = []
    for name in order:
        directory = tmp_path / name
        copy_record(directory, name)
        directories.append(directory)
    code = STATE + (
        "from importlib.metadata import entry_points\n"
        "from vllm.plugins import load_general_plugins\n"
        "order = [e.dist.name for e in entry_points(group='vllm.general_plugins')\n"
        "         if e.name in ('parakeet_unified', 'nemotron_asr_streaming')]\n"
        "load_general_plugins()\n"
        "print(json.dumps({'order': order, 'state': state()}))\n"
    )
    out = run_child(code, env={"VLLM_PLUGINS": plugins}, path=directories)
    assert out["order"] == list(order)
    assert out["state"] == expected


def test_importing_the_package_places_its_logger_under_vllm():
    """Core's logging configuration attaches its handler to ``vllm`` alone. The
    import places the logger without importing vLLM."""
    out = run_child(
        "import json, logging, sys\n"
        "import vllm_parakeet_unified\n"
        "logger = logging.getLogger('vllm_parakeet_unified')\n"
        "print(json.dumps({'parent': logger.parent.name,\n"
        "                  'vllm': 'vllm' in sys.modules}))\n"
    )
    assert out == {"parent": "vllm", "vllm": False}


# ------------------------------------------------------------- the parser


@pytest.fixture
def parser():
    from vllm_parakeet_unified.card_parser import ParakeetUnifiedConfigParser

    return ParakeetUnifiedConfigParser()


def test_a_callable_hf_overrides_is_refused(parser, tmp_path):
    with pytest.raises(ValueError, match="dictionary form of --hf-overrides"):
        parser.parse(tmp_path, False, hf_overrides=lambda config: config)


def test_another_architecture_is_refused(parser, tmp_path):
    (tmp_path / "config.json").write_text('{"architectures": ["Other"]}')
    with pytest.raises(ValueError, match="not a converted Parakeet Unified"):
        parser.parse(tmp_path, False)


def test_a_missing_config_is_an_error(parser, tmp_path):
    with pytest.raises(OSError, match="config.json not found"):
        parser.parse(tmp_path, False)


def test_the_converted_directory_parses_to_the_serving_config(parser, tmp_path):
    from support import parakeet_harness as ph

    from vllm_parakeet_unified.serving_config import ParakeetUnifiedServingConfig

    directory = ph.write_parakeet_dir(tmp_path / "converted")
    config_dict, config = parser.parse(directory, False)
    assert config_dict["architectures"] == ["ParakeetUnifiedForRNNT"]
    assert isinstance(config, ParakeetUnifiedServingConfig)
    assert config.architectures == ["ParakeetUnifiedForRNNT"]


# -------------------------------------------------------- graph selection


@pytest.mark.parametrize("arm", ["compiled-graphed", "eager-graphed"])
def test_an_hf_override_does_not_deselect_the_graphs(tmp_path, arm):
    """Core sets an ``--hf-overrides`` key on the configuration's instance; the
    predicate reads the class."""
    from support import parakeet_harness as ph
    from vllm_nemotron_asr_streaming.engine_flags import selects_hook_captured_graph

    directory = ph.write_parakeet_dir(tmp_path / "converted")
    config = ph.build_vllm_config(
        directory, overrides={"hook_captured_graph": False}
    ).model_config.hf_config
    config.parakeet_execution_arm = arm
    assert config.hook_captured_graph is False
    assert selects_hook_captured_graph(config) is True


def test_an_hf_override_does_not_select_graphs_for_nemotron(tmp_path):
    from support import model_harness as h
    from support.card import write_card
    from vllm_nemotron_asr_streaming.engine_flags import selects_hook_captured_graph

    card = write_card(tmp_path / "card")
    config = h.build_vllm_config(
        card,
        overrides={
            "hook_captured_graph": True,
            "encoder_execution_arm": "dense-eager",
            "decode_dispatch_arm": "dense-eager",
        },
    ).model_config.hf_config
    assert config.hook_captured_graph is True
    assert selects_hook_captured_graph(config) is False


def test_the_processor_cache_log_names_this_architecture(tmp_path, caplog, monkeypatch):
    from vllm_parakeet_unified import streaming_config
    from vllm_parakeet_unified.serving_config import ParakeetUnifiedServingConfig

    monkeypatch.setattr(streaming_config, "serving_errors", lambda *a, **k: [])
    monkeypatch.setattr(streaming_config, "generation_errors", lambda *a: [])
    cache = SimpleNamespace(mm_processor_cache_gb=4)
    model_config = SimpleNamespace(
        hf_config=ParakeetUnifiedServingConfig(), multimodal_config=cache
    )
    monkeypatch.setattr(logging.getLogger("vllm"), "propagate", True)
    with caplog.at_level(logging.INFO):
        streaming_config.ParakeetUnifiedStreamingConfig.verify_and_update_model_config(
            model_config
        )
    assert cache.mm_processor_cache_gb == 0
    # A set: once core has configured its logger, pytest captures there and at the
    # root, and this test lets the record reach both.
    (message,) = {
        r.getMessage() for r in caplog.records if "processor-cache" in r.getMessage()
    }
    assert "ParakeetUnifiedForRNNT" in message and "Nemotron" not in message
