# SPDX-License-Identifier: Apache-2.0
"""Units of the whole-file architecture: frame counts, buckets, the split of a
step's files into encoder batches, the refused settings, and the registration
of both architectures (OR-18)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vllm_parakeet_unified import whole_file_config as W  # noqa: E402
from vllm_parakeet_unified.config import ParakeetUnifiedConfig  # noqa: E402
from vllm_parakeet_unified.encoder import subsampled_length  # noqa: E402
from vllm_parakeet_unified.serving_config import (  # noqa: E402
    CARRIER_WIDTH,
    first_subsampling_elements,
)

RATE = 16_000
BUCKET_SECONDS = {
    126: 10,
    251: 20,
    376: 30,
    751: 60,
    1501: 120,
    3751: 300,
    7501: 600,
}


# ---------------------------------------------------------------- frames


def test_thirty_seconds_are_376_physical_and_375_valid_frames():
    assert W.physical_frames(30 * RATE) == 376
    assert W.valid_frames(30 * RATE) == 375


@pytest.mark.parametrize(
    "samples",
    [1, 159, 160, 161, 1279, 1280, 1281, 119_040, 160_000, 161_119, 161_120, 9_600_000],
)
def test_frame_counts_are_the_features_and_the_subsampling_counts(samples):
    """The host's integers equal the featurizer's frame counts (``N // 160``
    valid, one more physical) after the encoder's three halvings."""
    mel = torch.tensor([samples // 160, samples // 160 + 1])
    valid, physical = subsampled_length(mel, 8).tolist()
    assert W.valid_frames(samples) == valid
    assert W.physical_frames(samples) == physical
    assert valid <= physical <= valid + 1


def test_the_longest_file_has_7500_valid_frames_and_fills_the_row_bound():
    assert W.MAX_SAMPLES == 600 * RATE
    assert W.valid_frames(W.MAX_SAMPLES) == 7_500
    assert W.physical_frames(W.MAX_SAMPLES) == 7_501 == W.BUCKETS[-1]
    assert W.ROW_BOUND == 75_000 == 10 * W.valid_frames(W.MAX_SAMPLES)


@pytest.mark.parametrize("samples", [0, -1, W.MAX_SAMPLES + 1])
def test_an_empty_or_longer_file_is_refused(samples):
    fault = W.length_fault(samples)
    assert fault is not None and "is not supported for this model" in fault
    if samples > 0:
        assert "9600000 samples (600 s)" in fault


def test_the_longest_file_is_accepted():
    assert W.length_fault(W.MAX_SAMPLES) is None
    assert W.length_fault(1) is None


# --------------------------------------------------------------- buckets


def test_the_buckets_are_the_physical_frames_of_whole_durations():
    assert W.BUCKETS == tuple(BUCKET_SECONDS)
    for frames, seconds in BUCKET_SECONDS.items():
        assert W.physical_frames(seconds * RATE) == frames


@pytest.mark.parametrize("frames", W.BUCKETS)
def test_a_bucket_holds_every_file_of_its_physical_frames(frames):
    """The padded waveform of a bucket has exactly the bucket's physical
    frames and is at least as long as the longest file placed in it."""
    longest = W.bucket_samples(frames)
    assert W.physical_frames(longest) == frames
    assert W.physical_frames(longest + 1) == frames + 1
    assert W.bucket_of(frames) == frames
    assert W.bucket_of(1) == W.BUCKETS[0]
    if frames < W.BUCKETS[-1]:
        assert W.bucket_of(frames + 1) == W.BUCKETS[W.BUCKETS.index(frames) + 1]


def test_no_bucket_holds_more_frames_than_the_longest():
    with pytest.raises(ValueError, match="7502"):
        W.bucket_of(W.BUCKETS[-1] + 1)


# ------------------------------------------------------- encoder batches


def test_thirty_two_files_of_54_4_seconds_are_one_batch():
    batches = W.encoder_batches([round(54.4 * RATE)] * 32)
    assert batches == [(751, tuple(range(32)))]


def test_a_batch_stays_within_its_two_limits():
    """Attention grows with rows x frames squared and the subsampling with
    rows x frames, both counted at the bucket's width."""
    for frames in W.BUCKETS:
        rows = W.max_batch_rows(frames)
        assert rows >= 1
        assert rows * frames**2 <= W.ATTENTION_LIMIT
        assert rows * frames <= W.PADDED_FRAME_LIMIT
        assert (rows + 1) * frames**2 > W.ATTENTION_LIMIT or (
            rows + 1
        ) * frames > W.PADDED_FRAME_LIMIT
    assert W.max_batch_rows(7_501) == 1
    assert [W.max_batch_rows(f, max_num_seqs=66) for f in W.BUCKETS] == [
        66,
        66,
        65,
        32,
        16,
        4,
        1,
    ]


def test_mixed_files_are_grouped_by_bucket_and_split_in_order():
    seconds = [600, 5, 60, 600, 5, 300, 300, 300, 300, 300]
    batches = W.encoder_batches([s * RATE for s in seconds])
    assert batches == [
        (126, (1, 4)),
        (751, (2,)),
        (3751, (5, 6, 7, 8)),
        (3751, (9,)),
        (7501, (0,)),
        (7501, (3,)),
    ]
    assert sorted(i for _, rows in batches for i in rows) == list(range(len(seconds)))


def test_the_largest_batches_stay_within_32_bit_indexing():
    """Inductor guards rows x elements <= 2^31 - 1 when it compiled a frame
    with 32-bit indexing; every batch stays below it at the published model's
    feature and channel counts."""
    published = type(
        "Numerics",
        (),
        {"hop_length": 160, "subsampling_channels": 256, "n_mels": 128},
    )
    for frames in W.BUCKETS:
        elements = first_subsampling_elements(published, W.bucket_samples(frames))
        assert W.max_batch_rows(frames, 66) * elements <= 2**31 - 1


# ------------------------------------------------------ refused settings

pytest_engine = pytest.mark.engine


@pytest.fixture
def directory(tmp_path):
    from support import parakeet_harness as ph

    return ph.write_parakeet_dir(tmp_path / "parakeet")


def _build(directory, **settings):
    pytest.importorskip("vllm")
    from support import whole_file_harness as wh

    return wh.build_vllm_config(directory, **settings)


@pytest_engine
def test_the_documented_settings_are_accepted(directory):
    from vllm_parakeet_unified.identity import WHOLE_FILE_ARCHITECTURE

    config = _build(directory, max_num_seqs=66)
    model = config.model_config
    numerics = model.hf_config.numerics()
    assert isinstance(numerics, ParakeetUnifiedConfig)
    assert model.architecture == WHOLE_FILE_ARCHITECTURE
    # The embeddings are encoder frames, not the live mode's carrier rows.
    assert model.get_hidden_size() == model.hf_config.hidden_size == numerics.d_model
    assert model.multimodal_config.mm_processor_cache_gb == 0
    assert model.persistent_state_stream_mode == "input_driven"
    assert model.persistent_state_max_row_output_tokens == W.ROW_BOUND
    assert not model.persistent_state_reads_positions
    assert model.token_value_names == ()


@pytest_engine
@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"blocks": None}, "--num-gpu-blocks-override 5"),
        ({"blocks": 4}, "num_gpu_blocks_override 4 is not supported for this model"),
        (
            {"max_num_scheduled_tokens": 8_192},
            "max_num_scheduled_tokens 8192 is not supported for this model",
        ),
        (
            {"max_model_len": 7_501},
            "max_model_len 7501 is not supported for this model",
        ),
        (
            {"overrides": {"captured_geometries": [0]}, "enforce_eager": True},
            "captured_geometries is not supported for this model",
        ),
        (
            {"overrides": {"encoder_capture_sizes": "every"}},
            "encoder_capture_sizes is not supported for this model",
        ),
        (
            {"overrides": {"default_geometry": [70, 1, 1]}},
            "default_geometry is not supported for this model",
        ),
        (
            {"overrides": {"parakeet_execution_arm": "eager-graphed"}},
            "parakeet_execution_arm has no effect under --enforce-eager",
        ),
        (
            {"overrides": {"hidden_size": 77}},
            "hidden_size 77 is not supported for this model",
        ),
        (
            {"overrides": {"experimental_encoder_compute_dtype": "bfloat16"}},
            "experimental_encoder_compute_dtype 'bfloat16' is not supported",
        ),
        (
            {"overrides": {"experimental_encoder_state_dtype": "float16"}},
            "experimental_encoder_state_dtype 'float16' is not supported",
        ),
        ({"overrides": {"precision": "float16"}}, "precision 'float16'"),
        (
            {"overrides": {"encoder_execution_arm": "dense-graphed"}},
            "encoder_execution_arm is not supported for",
        ),
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_a_setting_the_mode_cannot_serve_is_refused(directory, settings, message):
    with pytest.raises(ValueError) as caught:
        _build(directory, **settings)
    assert message in str(caught.value)


@pytest_engine
@pytest.mark.parametrize("seconds", ["601", "3600"])
def test_a_longer_core_limit_is_refused_at_the_start(directory, monkeypatch, seconds):
    """Core would accept files that this model then refuses."""
    monkeypatch.setenv("VLLM_MAX_AUDIO_DECODE_DURATION_S", seconds)
    with pytest.raises(ValueError) as caught:
        _build(directory)
    assert (
        f"VLLM_MAX_AUDIO_DECODE_DURATION_S {seconds} is not supported for this "
        f"model: the longest file is {W.MAX_SECONDS} s"
    ) in str(caught.value)


@pytest_engine
@pytest.mark.parametrize("seconds", [None, "600", "60"])
def test_a_core_limit_within_the_model_s_is_accepted(directory, monkeypatch, seconds):
    """Unset, core's limit is its default, which is the model's own."""
    monkeypatch.delenv("VLLM_MAX_AUDIO_DECODE_DURATION_S", raising=False)
    if seconds is not None:
        monkeypatch.setenv("VLLM_MAX_AUDIO_DECODE_DURATION_S", seconds)
    _build(directory)


@pytest_engine
def test_without_enforce_eager_a_cuda_platform_is_needed(directory):
    with pytest.raises(ValueError, match="needs a CUDA platform"):
        _build(directory, enforce_eager=False)


@pytest_engine
def test_the_float16_encoder_is_accepted(directory):
    config = _build(
        directory, overrides={"experimental_encoder_compute_dtype": "float16"}
    )
    assert config.model_config.hf_config.experimental_encoder_compute_dtype == "float16"


# ---------------------------------------------------------- registration


@pytest_engine
def test_both_architectures_are_registered(directory):
    pytest.importorskip("vllm")
    from support import parakeet_harness as ph
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_parakeet_unified import register
    from vllm_parakeet_unified.identity import (
        ARCHITECTURE,
        LAZY_MODEL,
        WHOLE_FILE_ARCHITECTURE,
        WHOLE_FILE_LAZY_MODEL,
    )
    from vllm_parakeet_unified.streaming_config import ParakeetUnifiedStreamingConfig

    register()
    register()
    for architecture, lazy, hook in (
        (ARCHITECTURE, LAZY_MODEL, ParakeetUnifiedStreamingConfig),
        (
            WHOLE_FILE_ARCHITECTURE,
            WHOLE_FILE_LAZY_MODEL,
            W.ParakeetUnifiedWholeFileConfig,
        ),
    ):
        entry = ModelRegistry.models[architecture]
        assert f"{entry.module_name}:{entry.class_name}" == lazy
        assert MODELS_CONFIG_MAP[architecture] is hook
    # The converted directory still selects the live architecture.
    live = ph.build_vllm_config(directory)
    assert live.model_config.architecture == ARCHITECTURE
    assert live.model_config.get_hidden_size() == CARRIER_WIDTH
