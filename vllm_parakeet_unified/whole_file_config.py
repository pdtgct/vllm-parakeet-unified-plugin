# SPDX-License-Identifier: Apache-2.0
"""The whole-file architecture's sizes and configuration hooks.

A whole-file server takes one file as one input: one placeholder token per
encoder frame, encoded once with full context and decoded once. This module
holds the host arithmetic of that input (frames, buckets, encoder batches) and
the refusals of a configuration the architecture cannot run.

**Physical and valid frames.** The centred STFT of ``N`` samples has
``N // 160 + 1`` frames, of which ``N // 160`` are valid. Three halvings that
round up follow, so 30 s give 376 physical and 375 valid encoder frames.
Placeholders and buckets count physical frames. Masks and the decoder use the
valid length.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_parakeet_unified.buffered import SAMPLES_PER_FRAME
from vllm_parakeet_unified.identity import WHOLE_FILE_ARCHITECTURE
from vllm_parakeet_unified.serving_config import (
    CARRIER_WIDTH,
    DEFAULT_GEOMETRY,
    serving_errors,
)
from vllm_parakeet_unified.streaming_config import (
    _CACHE_AWARE_GRAPH_KEYS,
    generation_errors,
)

SAMPLE_RATE = 16_000
#: The longest file, in seconds: vLLM's default limit of decoded audio
#: (``VLLM_MAX_AUDIO_DECODE_DURATION_S``). The longest bucket, the row bound and
#: the smallest ``--max-model-len`` follow from it.
MAX_SECONDS = 600
MAX_SAMPLES = MAX_SECONDS * SAMPLE_RATE

#: Samples of one mel frame, and mel frames of one encoder frame.
_HOP = 160
_SUBSAMPLING = SAMPLES_PER_FRAME // _HOP

#: The decoder's most labels in one frame.
LABELS_PER_FRAME = 10
#: The most labels of a file: ten in each valid frame of the longest.
ROW_BOUND = LABELS_PER_FRAME * (MAX_SAMPLES // SAMPLES_PER_FRAME)

#: The two limits of an encoder batch. Attention holds tensors of rows x
#: frames squared, so a batch holds at most about what one 600 s file needs. The
#: first subsampling layer writes about 262 KB per frame, padding included, so a
#: batch also holds at most this many padded frames.
ATTENTION_LIMIT = 57_000_000
PADDED_FRAME_LIMIT = 24_576

#: ``--hf-overrides`` keys of the live mode that this mode has no use for.
_LIVE_GRAPH_KEYS = ("captured_geometries", "encoder_capture_sizes")


def _ceil_div(value: int, by: int) -> int:
    return -(-value // by)


def valid_frames(samples: int) -> int:
    """The encoder frames that carry audio."""
    return _ceil_div(samples // _HOP, _SUBSAMPLING)


def physical_frames(samples: int) -> int:
    """The encoder frames of the centred STFT, one mel frame longer: the
    prompt's placeholder tokens."""
    return _ceil_div(samples // _HOP + 1, _SUBSAMPLING)


#: The encoder's fixed widths, in physical frames: files of up to 10, 20, 30, 60,
#: 120 and 300 s and of the longest duration.
BUCKETS: tuple[int, ...] = tuple(
    physical_frames(seconds * SAMPLE_RATE)
    for seconds in (10, 20, 30, 60, 120, 300, MAX_SECONDS)
)


def length_fault(samples: int) -> str | None:
    """Why a file of ``samples`` samples is refused, or ``None``."""
    if samples < 1:
        return "an audio file without samples is not supported for this model"
    if samples > MAX_SAMPLES:
        return (
            f"an audio file of {samples} samples is not supported for this model: "
            f"the longest is {MAX_SAMPLES} samples ({MAX_SECONDS} s)"
        )
    return None


def file_prompt(audio: Any, token: int) -> dict[str, Any]:
    """One audio item and one placeholder ``token`` per physical frame."""
    return {
        "prompt_token_ids": [token] * physical_frames(int(audio.shape[0])),
        "multi_modal_data": {"audio": audio},
    }


def bucket_of(frames: int) -> int:
    """The smallest bucket of at least ``frames`` physical frames."""
    for bucket in BUCKETS:
        if frames <= bucket:
            return bucket
    raise ValueError(f"{frames} frames exceed the longest bucket ({BUCKETS[-1]})")


def bucket_samples(bucket: int) -> int:
    """The padded waveform of a bucket: the most samples that give exactly
    ``bucket`` physical frames."""
    return bucket * SAMPLES_PER_FRAME - 1


def max_batch_rows(bucket: int, max_num_seqs: int | None = None) -> int:
    """The most files of one encoder batch at ``bucket``."""
    rows = min(ATTENTION_LIMIT // bucket**2, PADDED_FRAME_LIMIT // bucket)
    return rows if max_num_seqs is None else min(rows, max_num_seqs)


def encoder_batches(samples: Sequence[int]) -> list[tuple[int, tuple[int, ...]]]:
    """A step's files, by index, as encoder batches: grouped by bucket in
    increasing width, each group split in order at :func:`max_batch_rows`."""
    groups: dict[int, list[int]] = {}
    for index, count in enumerate(samples):
        groups.setdefault(bucket_of(physical_frames(count)), []).append(index)
    batches = []
    for bucket in sorted(groups):
        rows = max_batch_rows(bucket)
        members = groups[bucket]
        batches += [
            (bucket, tuple(members[at : at + rows]))
            for at in range(0, len(members), rows)
        ]
    return batches


def model_errors(model_config: Any) -> list[str]:
    """Why the model configuration cannot be served. The converted directory
    states the live mode's carrier width as ``hidden_size``; this mode's rows
    are encoder frames, so the width is the encoder's."""
    config = model_config.hf_config
    enforce_eager = bool(getattr(model_config, "enforce_eager", False))
    errors = [
        f"{key} is not supported for this model: whole files have no stream "
        f"geometry; remove {key} from --hf-overrides"
        for key in _LIVE_GRAPH_KEYS
        if getattr(config, key, None) is not None
    ]
    if errors:
        return errors
    if list(config.default_geometry) != list(DEFAULT_GEOMETRY):
        errors.append(
            "default_geometry is not supported for this model: whole files are "
            "encoded with full context; remove default_geometry from "
            "--hf-overrides"
        )
    errors += serving_errors(
        config, enforce_eager=enforce_eager, hidden_size=config.hidden_size
    )
    if errors:
        return errors
    d_model = config.numerics().d_model
    if config.hidden_size not in (CARRIER_WIDTH, d_model):
        errors.append(
            f"hidden_size {config.hidden_size} is not supported for this model: "
            f"it is the encoder's width, {d_model}; remove hidden_size from "
            "--hf-overrides"
        )
    # The longest prompt and the position core reserves for a token.
    smallest = BUCKETS[-1] + 1
    max_model_len = getattr(model_config, "max_model_len", None)
    if isinstance(max_model_len, int) and max_model_len < smallest:
        errors.append(
            f"max_model_len {max_model_len} is not supported for this model: a "
            f"{MAX_SECONDS} s file needs {smallest} positions; set --max-model-len to "
            f"{smallest} or more"
        )
    errors += generation_errors(model_config, int(config.eos_token_id))
    return errors


def engine_errors(vllm_config: Any) -> list[str]:
    """Why the engine configuration cannot be served: the shared hook-stage
    conditions (empty under ``--enforce-eager``), the cache-aware graph keys,
    the block count, the step's token limit and vLLM's limit of audio."""
    from vllm import envs
    from vllm_nemotron_asr_streaming.engine_flags import runner_mode_refusals

    errors = runner_mode_refusals(vllm_config, stage="hook")
    hf_config = vllm_config.model_config.hf_config
    for key in _CACHE_AWARE_GRAPH_KEYS:
        if getattr(hf_config, key, None) not in (None, False):
            errors.append(f"{key} is not supported for {WHOLE_FILE_ARCHITECTURE}")
    scheduler = vllm_config.scheduler_config
    needed = int(scheduler.max_num_seqs) + 1
    blocks = vllm_config.cache_config.num_gpu_blocks_override
    if blocks is None or blocks < needed:
        # A file's page is one integer, so a count derived from the free memory
        # would be millions of blocks.
        given = (
            "an unset num_gpu_blocks_override"
            if blocks is None
            else f"num_gpu_blocks_override {blocks}"
        )
        errors.append(
            f"{given} is not supported for this model: set "
            f"--num-gpu-blocks-override {needed}, one block for each of "
            "--max-num-seqs and the null block"
        )
    scheduled = getattr(scheduler, "max_num_scheduled_tokens", None)
    if scheduled is not None and scheduled != scheduler.max_num_batched_tokens:
        errors.append(
            f"max_num_scheduled_tokens {scheduled} is not supported for this "
            "model: --max-num-batched-tokens alone sizes a step; remove "
            "--max-num-scheduled-tokens"
        )
    seconds = envs.VLLM_MAX_AUDIO_DECODE_DURATION_S
    if seconds > MAX_SECONDS:
        # vLLM would decode files that the model then refuses one by one.
        errors.append(
            f"VLLM_MAX_AUDIO_DECODE_DURATION_S {seconds} is not supported for this "
            f"model: the longest file is {MAX_SECONDS} s; set it to {MAX_SECONDS} "
            "or less, or unset it"
        )
    return errors


def _raise(errors: list[str]) -> None:
    if errors:
        raise ValueError(
            f"{WHOLE_FILE_ARCHITECTURE} configuration refused: " + "; ".join(errors)
        )


class ParakeetUnifiedWholeFileConfig(VerifyAndUpdateConfig):
    """Refuse a configuration or engine this architecture cannot run."""

    @staticmethod
    def verify_and_update_model_config(model_config: Any) -> None:
        from vllm_nemotron_asr_streaming.streaming_config import (
            _turn_off_mm_processor_cache,
        )

        _raise(model_errors(model_config))
        config = model_config.hf_config
        config.hidden_size = config.numerics().d_model
        model_config.model_arch_config = model_config.get_model_arch_config()
        # Core then gives every item its own identifier, so a file sent twice
        # is encoded twice.
        _turn_off_mm_processor_cache(model_config, WHOLE_FILE_ARCHITECTURE)

    @staticmethod
    def verify_and_update_config(vllm_config: Any) -> None:
        from vllm_nemotron_asr_streaming.engine_flags import check_engine_config

        _raise(engine_errors(vllm_config))
        check_engine_config(vllm_config, WHOLE_FILE_ARCHITECTURE)
