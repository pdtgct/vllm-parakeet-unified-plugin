# SPDX-License-Identifier: Apache-2.0
"""The session-factory entry point through the pinned frontend's
``discover_session_factory``, alone and beside the Nemotron plugin's.

The entry points come from the two installed distributions' metadata, so a wrong
``pyproject.toml`` table fails here. Those cases skip where the distributions
are not installed (``pip install -e .``).

The served model configurations are core's own ``ModelConfig`` objects over a
small converted directory and a Nemotron card, tokenizers included; the engine is
a stand-in with the three attributes discovery and the factories read."""

from __future__ import annotations

from importlib.metadata import distribution
from types import SimpleNamespace

import pytest
from registration._processes import installed_record, run_child

pytest.importorskip("vllm")
lease = pytest.importorskip(
    "vllm_riva_frontend.lease", reason="the pinned vllm-riva-frontend is not installed"
)

import vllm_parakeet_unified  # noqa: E402

pytestmark = pytest.mark.engine

GROUP = "vllm_riva_frontend.session_factories"
PARAKEET, NEMOTRON = "vllm-parakeet-unified", "vllm-nemotron-asr-streaming"
#: Each distribution's one entry of the group: its name and its target.
ENTRIES = {
    PARAKEET: ("parakeet_unified", "vllm_parakeet_unified:create_session_factory"),
    NEMOTRON: (
        "nemotron_asr_streaming",
        "vllm_nemotron_asr_streaming.session:create_session_factory",
    ),
}
installed = pytest.mark.skipif(
    not installed_record(PARAKEET) or not installed_record(NEMOTRON),
    reason="vllm-parakeet-unified and vllm-nemotron-asr-streaming are not both "
    "installed as distributions",
)
ORDERS = pytest.mark.parametrize(
    "order", [(PARAKEET, NEMOTRON), (NEMOTRON, PARAKEET)], ids=["first", "second"]
)


def installed_points(order=(PARAKEET, NEMOTRON)):
    """The group's entry points in the installed metadata, in ``order``."""
    return [
        entry
        for name in order
        for entry in distribution(name).entry_points.select(group=GROUP)
    ]


def discover(points, model_config, *, selected=None, **engine):
    client = SimpleNamespace(
        **{
            "generate": lambda *a, **k: None,
            "persistent_state": True,
            "model_config": model_config,
            **engine,
        }
    )
    discarded: list[object] = []
    found = lease.discover_session_factory(
        client,
        selected=selected,
        entry_points=lambda group: points if group == GROUP else [],
        discard=discarded.append,
    )
    return found, discarded


@pytest.fixture(scope="module")
def parakeet_config(tmp_path_factory):
    from support import parakeet_harness as ph

    directory = ph.write_parakeet_dir(tmp_path_factory.mktemp("parakeet") / "model")
    return ph.build_vllm_config(directory).model_config


@pytest.fixture(scope="module")
def nemotron_config(tmp_path_factory):
    from support import model_harness as h
    from support.card import write_card

    card = write_card(tmp_path_factory.mktemp("nemotron") / "card")
    return h.build_vllm_config(card).model_config


UNRELATED = SimpleNamespace(architecture="OtherForRNNT", architectures=["OtherForRNNT"])


@installed
@pytest.mark.parametrize("name", [PARAKEET, NEMOTRON])
def test_the_installed_metadata_names_the_factory(name):
    entries = distribution(name).entry_points.select(group=GROUP)
    assert [(e.name, e.value) for e in entries] == [ENTRIES[name]]


@installed
@ORDERS
def test_the_parakeet_factory_alone_serves_parakeet(order, parakeet_config):
    from vllm_parakeet_unified.session import ParakeetSessionFactory

    found, discarded = discover(installed_points(order), parakeet_config)
    assert type(found) is ParakeetSessionFactory
    assert discarded == []


@installed
@ORDERS
def test_the_nemotron_factory_alone_serves_nemotron(order, nemotron_config):
    from vllm_nemotron_asr_streaming.session.factory import StreamingSessionFactory

    found, discarded = discover(installed_points(order), nemotron_config)
    assert type(found) is StreamingSessionFactory
    assert discarded == []


@installed
@ORDERS
def test_neither_factory_serves_an_unrelated_model(order):
    with pytest.raises(Exception, match="no session factory .* serves this model"):
        discover(installed_points(order), UNRELATED)


@installed
@ORDERS
def test_an_explicit_selection_is_used(order, parakeet_config):
    from vllm_parakeet_unified.session import ParakeetSessionFactory

    found, _ = discover(
        installed_points(order), parakeet_config, selected="parakeet_unified"
    )
    assert type(found) is ParakeetSessionFactory
    with pytest.raises(Exception, match="nemotron_asr_streaming.* does not serve"):
        discover(
            installed_points(order), parakeet_config, selected="nemotron_asr_streaming"
        )


@pytest.mark.parametrize(
    "fields",
    [
        {"architectures": ["OtherForRNNT"]},
        {"architecture": None, "architectures": ["OtherForRNNT"]},
        {"architecture": None, "architectures": []},
        {"architecture": "", "architectures": None},
        {"architecture": None},
        {},
    ],
)
def test_a_model_that_names_no_or_another_architecture_is_declined(fields):
    create = vllm_parakeet_unified.create_session_factory
    assert create(None, SimpleNamespace(**fields)) is None


def test_the_architecture_falls_back_to_the_architectures_list():
    """It accepts, so it reaches the engine check, which refuses ``None``."""
    config = SimpleNamespace(
        architecture=None, architectures=["ParakeetUnifiedForRNNT"]
    )
    with pytest.raises(TypeError, match="generate"):
        vllm_parakeet_unified.create_session_factory(None, config)


def test_the_declining_entry_point_imports_nothing_heavy():
    """It declines before any engine check: the engine client is ``None``."""
    out = run_child(
        "import json, sys\n"
        "from types import SimpleNamespace\n"
        "import vllm_parakeet_unified as p\n"
        "r = p.create_session_factory(None, SimpleNamespace(architecture='Other'))\n"
        "heavy = ['vllm', 'torch', 'numpy', 'transformers',\n"
        "         'vllm_nemotron_asr_streaming', 'vllm_parakeet_unified.session']\n"
        "imported = [m for m in heavy if m in sys.modules]\n"
        "print(json.dumps({'result': r, 'imported': imported}))\n"
    )
    assert out == {"result": None, "imported": []}


@installed
@pytest.mark.parametrize(
    ("engine", "text"),
    [
        ({"persistent_state": False}, "persistent_state"),
        ({"generate": None}, "generate"),
    ],
)
def test_an_engine_that_cannot_serve_fails_startup(parakeet_config, engine, text):
    with pytest.raises(Exception, match=f"'parakeet_unified' failed.*{text}"):
        discover(installed_points(), parakeet_config, **engine)


@installed
def test_a_model_without_token_values_fails_startup(parakeet_config):
    config = SimpleNamespace(
        architecture=parakeet_config.architecture,
        architectures=parakeet_config.architectures,
        hf_config=parakeet_config.hf_config,
        token_value_names=(),
    )
    with pytest.raises(Exception, match="'parakeet_unified' failed.*token_values"):
        discover(installed_points(), config)
