# SPDX-License-Identifier: Apache-2.0
"""Whole files through core's engine on the CPU (OR-20).

Core's renderer, engine core, scheduler, batch queue and output processor serve
a small random model whose steps ``support.whole_file_engine`` runs. Each file's
labels are compared with the file alone, decoded by the single-row reference."""

from __future__ import annotations

import inspect
import threading
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from support import whole_file_engine as e  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm_nemotron_asr_streaming.nemotron_asr import (  # noqa: E402
    model_state_v2,
)

from vllm_parakeet_unified import whole_file_config as W  # noqa: E402
from vllm_parakeet_unified import whole_file_serving as S  # noqa: E402
from vllm_parakeet_unified.whole_file_windows import KEPT_FRAMES_KEY  # noqa: E402

SAMPLES = (16_000, 40_000, 5_000, 90_000, 161_120, 12_345, 33_000)


def _audio(samples: int, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).standard_normal(samples) * 0.1
    return noise.astype(np.float32)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    return e.write_model_dir(tmp_path_factory.mktemp("whole-file"))


@pytest.fixture(scope="module")
def alone(model_dir):
    """The labels of a file on its own."""
    return e.reference(model_dir)


@pytest.fixture
def engine(model_dir, monkeypatch):
    """``engine(**settings)`` starts an engine; its profile encodes 10 s."""
    monkeypatch.setattr(S, "profile_batches", lambda rows: ((W.BUCKETS[0], 1),))
    started = []

    def start(**settings):
        started.append(e.build_engine(model_dir, **settings))
        return started[-1]

    yield start
    for one in started:
        one.engine_core.shutdown()


def _add(engine, name: str, audio: np.ndarray, extra_args=None) -> None:
    engine.add_request(
        name,
        e.file_prompt(engine.vllm_config, audio),
        SamplingParams(
            temperature=0,
            max_tokens=W.ROW_BOUND,
            detokenize=False,
            extra_args=extra_args,
        ),
    )


def _finish(engine) -> dict[str, tuple[list[int], str]]:
    """Step until every request ended: its labels and finish reason."""
    ended = {}
    for _ in range(200):
        if not engine.has_unfinished_requests():
            return ended
        for output in engine.step():
            if output.finished:
                (one,) = output.outputs
                ended[output.request_id] = (list(one.token_ids), one.finish_reason)
    raise AssertionError(f"files left after 200 steps: {ended}")


def _free_slots(engine) -> int:
    scheduler = engine.engine_core.engine_core.scheduler
    return scheduler.kv_cache_manager.block_pool.get_num_free_blocks()


def _worker(engine):
    return engine.model_executor.worker


# ------------------------------------------------------------------ service


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_more_files_than_slots_equal_each_file_alone(engine, alone, async_scheduling):
    served = engine(max_num_seqs=3, async_scheduling=async_scheduling)
    slots = _free_slots(served)
    audios = {str(n): _audio(n, seed=n) for n in SAMPLES}
    for name, audio in audios.items():
        _add(served, name, audio)
    ended = _finish(served)
    want = {name: alone(audio) for name, audio in audios.items()}
    assert {name: labels for name, (labels, _) in ended.items()} == want
    assert {reason for _, reason in ended.values()} == {"stop"}
    assert len({tuple(v) for v in want.values()}) == len(want) and all(want.values())
    # One step for each file, at most three files a step.
    assert sum(len(ids) for ids, _ in _worker(served).steps) == len(audios)
    assert max(len(ids) for ids, _ in _worker(served).steps) == 3
    assert _free_slots(served) == slots == 3


def test_identical_files_are_each_encoded(engine, alone):
    served = engine(max_num_seqs=32)
    audio = _audio(20_000)
    for i in range(32):
        _add(served, str(i), audio)
    ended = _finish(served)
    assert _worker(served).encoded == [32]
    assert [len(ids) for ids, _ in _worker(served).steps] == [32]
    assert {tuple(labels) for labels, _ in ended.values()} == {tuple(alone(audio))}


def test_the_returned_width_is_that_of_the_longest_file_of_the_step(engine):
    served = engine(max_num_seqs=4)
    for name, samples in (("a", 16_000), ("b", 90_000)):
        _add(served, name, _audio(samples))
    _finish(served)
    _add(served, "c", _audio(16_000))
    _finish(served)
    widths = [width for _, width in _worker(served).steps]
    assert widths == [10 * W.valid_frames(90_000), 10 * W.valid_frames(16_000)]


def test_two_steps_are_in_flight_with_async_scheduling(engine, alone):
    served = engine(max_num_seqs=4, async_scheduling=True)
    executor = served.model_executor
    first, second = _audio(30_000, 1), _audio(50_000, 2)
    executor.gate.clear()
    _add(served, "first", first)
    served.step()
    _add(served, "second", second)
    threading.Timer(0.5, executor.gate.set).start()
    ended = _finish(served)
    assert executor.most_in_flight == 2
    assert [ids[0].split("-")[0] for ids, _ in _worker(served).steps] == [
        "first",
        "second",
    ]
    assert ended["first"][0] == alone(first)
    assert ended["second"][0] == alone(second)


# ------------------------------------------------------------------ windows


def _kept(first, end):
    return {KEPT_FRAMES_KEY: {"first": first, "end": end}}


def test_windows_and_ordinary_files_share_a_step(engine, alone):
    """A request's cuts change its own row only, and its slot's next file keeps
    every label."""
    served = engine(max_num_seqs=8)
    plain = {str(n): _audio(n, seed=n) for n in SAMPLES[:4]}
    window = _audio(90_000, seed=9)
    cuts = {"head": (0, 20), "middle": (20, 51), "tail": (51, 71)}
    assert W.valid_frames(len(window)) == 71
    for _ in range(2):
        for name, audio in plain.items():
            _add(served, name, audio)
        for name, (first, end) in cuts.items():
            _add(served, name, window, _kept(first, end))
        ended = _finish(served)
        assert {reason for _, reason in ended.values()} == {"stop"}
        for name, audio in plain.items():
            assert ended[name][0] == alone(audio)
        for name, (first, end) in cuts.items():
            assert ended[name][0] == alone(window, first, end) != []
        parts = [label for name in cuts for label in ended[name][0]]
        assert parts == alone(window)
    assert [len(ids) for ids, _ in _worker(served).steps] == [7, 7]


def test_the_returned_width_is_that_of_the_kept_frames(engine):
    served = engine(max_num_seqs=1)
    _add(served, "a", _audio(90_000), _kept(20, 51))
    _finish(served)
    assert [width for _, width in _worker(served).steps] == [310]


@pytest.mark.parametrize(
    "cuts", [{"first": 5, "end": 72}, {"first": 5, "end": 5}, {"end": 5}, [5, 9], None]
)
def test_malformed_cuts_fail_their_row_alone(engine, alone, cuts):
    served = engine(max_num_seqs=2)
    good = _audio(30_000, 1)
    _add(served, "good", good)
    _add(served, "bad", _audio(90_000), {KEPT_FRAMES_KEY: cuts})
    ended = _finish(served)
    assert ended == {"good": (alone(good), "stop"), "bad": ([], "error")}
    assert _free_slots(served) == 2


# ------------------------------------------------------------------- aborts


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("stage", ["waiting", "in flight", "finished"])
def test_an_abort_frees_the_slot_and_leaves_the_others(
    engine, alone, stage, async_scheduling
):
    if stage == "in flight" and not async_scheduling:
        pytest.skip("the synchronous engine takes no call while its step runs")
    served = engine(max_num_seqs=2, async_scheduling=async_scheduling)
    slots = _free_slots(served)
    executor = served.model_executor
    keep, drop = _audio(30_000, 1), _audio(50_000, 2)
    _add(served, "keep", keep)
    _add(served, "drop", drop)
    if stage == "in flight":
        executor.gate.clear()
        served.step()
        assert executor.most_in_flight == 1
    if stage == "finished":
        ended = _finish(served)
        served.abort_request(["drop"])
    else:
        served.abort_request(["drop"])
        executor.gate.set()
        ended = _finish(served)
        assert "drop" not in ended or ended["drop"][1] == "abort"
    assert ended["keep"] == (alone(keep), "stop")
    _add(served, "next", drop)
    _add(served, "after", keep)
    ended = _finish(served)
    assert ended["next"][0] == alone(drop)
    assert ended["after"][0] == alone(keep)
    assert _free_slots(served) == slots
    assert _worker(served).model._slot_owners.keys() <= {1, 2}


# ----------------------------------------------------------------- failures


def test_a_file_that_is_not_finite_fails_alone(engine, alone):
    served = engine(max_num_seqs=3)
    good, bad = _audio(30_000, 1), _audio(50_000, 2)
    bad[20_000] = np.nan
    _add(served, "good", good)
    _add(served, "bad", bad)
    ended = _finish(served)
    assert ended["good"] == (alone(good), "stop")
    assert ended["bad"] == ([], "error")
    # The slot serves the next file.
    _add(served, "again", good)
    assert _finish(served)["again"] == (alone(good), "stop")
    assert _free_slots(served) == 3


def test_a_prompt_that_is_not_the_file_is_refused(engine):
    served = engine(max_num_seqs=2)
    audio = _audio(30_000)
    prompt = e.file_prompt(served.vllm_config, audio)
    short = {**prompt, "prompt_token_ids": prompt["prompt_token_ids"][:-1]}
    with pytest.raises(ValueError, match="placeholder tokens"):
        served.add_request("a", short, SamplingParams(temperature=0))
    with pytest.raises(ValueError, match="600 s"):
        e.file_prompt(served.vllm_config, np.zeros(W.MAX_SAMPLES + 1, np.float32))
    with pytest.raises(ValueError, match="without samples"):
        e.file_prompt(served.vllm_config, np.zeros(0, np.float32))


# ------------------------------------------------------------ page and start


def test_the_page_is_never_recomputed(engine):
    """Core keeps a running file: its state cannot be computed again."""
    served = engine(max_num_seqs=2)
    scheduler = served.engine_core.engine_core.scheduler
    assert scheduler.has_unrecomputable_state
    layer = _worker(served).model._persistent_state_layer
    assert [d.name for d in layer.layout.descriptors] == ["unused"]
    assert layer.layout.page_size_bytes == 8
    assert served.vllm_config.cache_config.num_gpu_blocks == 3


@pytest.mark.parametrize("rows", [1, 4, 66])
def test_the_profile_runs_the_longest_file_and_the_fullest_batch(rows):
    batches = S.profile_batches(rows)
    limits = {b: W.max_batch_rows(b, rows) for b in W.BUCKETS}
    assert (W.BUCKETS[-1], 1) in batches
    assert all(n == limits[b] for b, n in batches)
    assert max(b * n for b, n in batches) == max(b * n for b, n in limits.items())


def test_the_start_profiles_a_600_s_file(model_dir, monkeypatch):
    """The real profile, once: the longest file through encoder and decoder."""
    encoded = []
    encode = S.encode_files

    def spy(core, audios, **kwargs):
        encoded.append([int(a.shape[0]) for a in audios])
        return encode(core, audios, **kwargs)

    monkeypatch.setattr(S, "encode_files", spy)
    served = e.build_engine(model_dir, max_num_seqs=1)
    served.engine_core.shutdown()
    assert encoded == [[W.MAX_SAMPLES]]


# --------------------------------------------------------- the pinned plugin


def test_the_private_parts_of_the_pinned_plugin_are_as_expected():
    """``WholeFileModelState`` replaces private methods of the pinned plugin
    and reads its records. A new pin that changes one of them fails here."""
    base = model_state_v2.NemotronASRModelState
    signatures = {
        "_request_shape_fault": ["self", "tokens", "new_req_data"],
        "_screen_rows": ["self", "input_batch", "scheduled_encoder_inputs"],
        "_row_features": ["self", "req_id"],
        "custom_sampler": ["self", "sampler"],
        "get_supported_generation_tasks": ["self"],
        "project_state_pools": ["self", "views"],
        "retire_stream": ["self", "req_id"],
    }
    for name, parameters in signatures.items():
        found = list(inspect.signature(getattr(base, name)).parameters)
        assert found == parameters, name
    assert list(inspect.signature(model_state_v2._Screen).parameters) == [
        "input_batch",
        "failed",
        "headers",
        "encoder_inputs",
        "endpoints",
    ]


def test_the_records_of_the_pinned_plugin_carry_what_the_screen_reads(engine):
    served = engine(max_num_seqs=2)
    state = _worker(served).state
    seen = []
    screen = state._screen_rows

    def spy(input_batch, inputs):
        seen.extend(state._requests[r] for r in input_batch.req_ids)
        return screen(input_batch, inputs)

    state._screen_rows = spy
    _add(served, "a", _audio(16_000))
    _finish(served)
    assert seen
    for record in seen:
        assert record.fault is None
        assert record.planning_failed is False
        assert hasattr(record, "metadata")
    assert state._ring is not None
    assert state._snapshot is None or hasattr(state._snapshot, "stream_headers")


# ------------------------------------------------------------- request faults


def _request(samples: int, **changes) -> SimpleNamespace:
    frames = W.physical_frames(samples)
    values = dict(offset=0, length=frames, count=1, token=3, is_embed=None)
    values |= changes
    feature = SimpleNamespace(
        modality="audio",
        data={"audio": SimpleNamespace(data=torch.zeros(samples))},
        mm_position=SimpleNamespace(
            offset=values["offset"],
            length=values["length"],
            is_embed=values["is_embed"],
        ),
    )
    return SimpleNamespace(mm_features=[feature] * values["count"])


def test_a_request_that_is_not_one_whole_file_is_a_fault():
    state = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(audio_chunk_token_id=3))
    )

    def fault(tokens, request):
        return S.WholeFileModelState._request_shape_fault(state, tokens, request)

    frames = W.physical_frames(16_000)
    assert fault([3] * frames, _request(16_000)) is None
    assert "not one placeholder" in fault([3] * (frames - 1), _request(16_000))
    assert "not one placeholder" in fault([3] * (frames - 1) + [4], _request(16_000))
    assert "does not cover" in fault([3] * frames, _request(16_000, offset=1))
    assert "2 multimodal items" in fault([3] * frames, _request(16_000, count=2))
    assert "without samples" in fault([3], _request(0, length=1))


@pytest.mark.parametrize(
    "extra_args, supported",
    [
        (None, True),
        ({}, True),
        ({"endpoint_policy": {"mode": "disabled"}}, True),
        ({"endpoint_policy": {"mode": "window", "window_frames": 8}}, False),
        ({"endpoint_policy": None}, False),
        ({"label_confidence": False}, True),
        ({"label_confidence": True}, False),
        ({"label_confidence": "yes"}, False),
    ],
)
def test_a_request_for_what_the_model_lacks_is_not_supported(extra_args, supported):
    request = SimpleNamespace(sampling_params=SimpleNamespace(extra_args=extra_args))
    model = S.ParakeetUnifiedWholeFileForRNNT
    assert model.request_options_supported(request) is supported
