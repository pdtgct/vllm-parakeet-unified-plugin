# SPDX-License-Identifier: Apache-2.0
"""The whole-file Parakeet Unified model, its processor and its model state.

A file is one input of core's input-driven streams: one audio item and one
placeholder token per physical encoder frame. Core schedules the input whole.
``embed_multimodal`` computes the features and encodes the file with full
context, so the encoder's output fills the placeholders. ``forward`` decodes
every file of the step and writes each transcript to the output ring as one row.
Core ends the request once its input is closed. A window of a longer file is a
plain request (``whole_file_session``), which core ends with its row.

Nothing of a file survives its step. The page exists so that core counts slots
and never preempts a file.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import torch
from torch import nn
from vllm.model_executor.models.interfaces import (
    SupportsPersistentState,
    SupportsTranscription,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.processing.processor import PlaceholderFeaturesInfo
from vllm_nemotron_asr_streaming import engine_flags
from vllm_nemotron_asr_streaming.nemotron_asr.advance import write_rejected_rows
from vllm_nemotron_asr_streaming.nemotron_asr.model_state_v2 import (
    NemotronASRModelState,
    _Screen,
)
from vllm_nemotron_asr_streaming.nemotron_asr.nemotron_asr import NemotronASRForRNNT
from vllm_nemotron_asr_streaming.nemotron_asr.output_ring import RingSampler
from vllm_nemotron_asr_streaming.nemotron_asr.plan import RequestRowFault
from vllm_nemotron_asr_streaming.nemotron_asr.processor import (
    NemotronASRDummyInputsBuilder,
    NemotronASRProcessingInfo,
)
from vllm_nemotron_asr_streaming.nemotron_asr.state_layer import NemotronStateLayer
from vllm_nemotron_asr_streaming.nemotron_asr.state_profile import (
    StateDescriptor,
    StateLayout,
)

from vllm_parakeet_unified import whole_file_graphs as graphs
from vllm_parakeet_unified.identity import WHOLE_FILE_ARCHITECTURE
from vllm_parakeet_unified.model import ParakeetUnifiedOffline
from vllm_parakeet_unified.serving_config import encoder_dtype_name
from vllm_parakeet_unified.serving_model import (
    ParakeetUnifiedForRNNT,
    ParakeetUnifiedProcessor,
)
from vllm_parakeet_unified.whole_file import encode_files
from vllm_parakeet_unified.whole_file_config import (
    BUCKETS,
    LABELS_PER_FRAME,
    MAX_SAMPLES,
    ROW_BOUND,
    bucket_samples,
    engine_errors,
    file_prompt,
    length_fault,
    max_batch_rows,
    physical_frames,
    valid_frames,
)
from vllm_parakeet_unified.whole_file_windows import KEPT_FRAMES_KEY, kept_frames


def slot_layout() -> StateLayout:
    """The page: one integer that nothing reads."""
    unused = StateDescriptor(
        name="unused",
        shape=(1,),
        dtype=torch.int64,
        offset_bytes=0,
        initializer=torch.zeros,
    )
    return StateLayout(descriptors=(unused,), page_size_bytes=8)


# ------------------------------------------------------------------ inputs


class WholeFileDummyInputsBuilder(NemotronASRDummyInputsBuilder):
    """The largest item: a file of the longest duration."""

    def get_dummy_mm_data(
        self, seq_len: int, mm_counts: Mapping[str, int], mm_options: Any
    ) -> Any:
        del seq_len, mm_options
        return {
            "audio": self._get_dummy_audios(
                length=MAX_SAMPLES, num_audios=mm_counts.get("audio", 0)
            )
        }


class WholeFileProcessor(ParakeetUnifiedProcessor):
    """The file's samples as the ``audio`` field, over one placeholder token per
    physical encoder frame."""

    def _apply_hf_processor_main(self, mm_items: Any, hf_kwargs: Mapping[str, object]):
        fields = super()._apply_hf_processor_main(mm_items, hf_kwargs)
        for audio in fields.get("audio", ()):
            fault = length_fault(int(audio.shape[0]))
            if fault is not None:
                raise ValueError(fault)
        return fields

    def _maybe_apply_prompt_updates(self, mm_items: Any, mm_res: Any) -> Any:
        prompt_ids = list(mm_res.prompt_ids)
        if mm_items.get_all_counts().get("audio", 0) == 0:
            return prompt_ids, {}
        token = int(self.info.get_hf_config().audio_chunk_token_id)
        frames = physical_frames(len(mm_items["audio"].get(0)))
        expected = [token] * frames
        # The dummy builder's text is empty: its placeholders have no text form.
        if prompt_ids and prompt_ids != expected:
            raise ValueError(
                f"a file of {frames} encoder frames needs a prompt of {frames} "
                f"audio placeholder tokens ({token}), not {len(prompt_ids)} tokens"
            )
        placeholders = PlaceholderFeaturesInfo(
            modality="audio", item_idx=0, start_idx=0, tokens=expected, is_embed=None
        )
        return expected, {"audio": [placeholders]}


def file_item_fault(features: Sequence[Any]) -> str | None:
    """Why the features of a request are not one encodable file, or ``None``.
    It reads the items' metadata, never a sample."""
    if len(features) != 1:
        return f"a file request carries {len(features)} multimodal items, not one"
    (feature,) = features
    if feature.modality != "audio" or feature.data is None:
        return "a file request carries no audio item"
    if set(feature.data.keys()) != {"audio"}:
        return f"an audio item has the fields {sorted(feature.data.keys())}"
    samples = feature.data["audio"].data
    if (
        not isinstance(samples, torch.Tensor)
        or samples.dim() != 1
        or samples.dtype != torch.float32
    ):
        return "an audio item is not a one-dimensional float32 tensor"
    return length_fault(int(samples.shape[0]))


def file_samples(features: Sequence[Any]) -> int:
    return int(features[0].data["audio"].data.shape[0])


def _kept_frames(metadata: Any, features: Sequence[Any]) -> tuple[int, int] | None:
    params = getattr(metadata, "sampling_params", None)
    valid = valid_frames(file_samples(features))
    return kept_frames(getattr(params, "extra_args", None), valid)


# ------------------------------------------------------------- model state


class WholeFileSampler(RingSampler):
    """The ring's sampler, narrowed to the labels this step can return. Core
    converts the whole returned tensor to Python integers, so the full row bound
    would cost a step of short files as much as one of the longest files. No per-label
    value is returned."""

    def __init__(self, base: Any, ring: Any, width: Any) -> None:
        super().__init__(base, ring)
        self._width = width

    def __call__(self, logits: torch.Tensor, input_batch: Any) -> Any:
        from dataclasses import replace

        output = super().__call__(logits, input_batch)
        labels = output.sampled_token_ids[:, : self._width()]
        fields: dict[str, Any] = {"sampled_token_ids": labels}
        if getattr(output, "token_values", None) is not None:
            fields["token_values"] = None
        return replace(output, **fields)


class WholeFileModelState(NemotronASRModelState):
    """The shared model state for one-input requests of many tokens.

    The slots, the output ring, the row identity, the failure reports and the
    memory and graph hooks are inherited. The methods below replace the shared
    ones. ``_request_shape_fault`` and ``_screen_rows`` are private to the
    pinned plugin, and so are the fields they use of its ``_Screen`` and of its
    request record: ``test_whole_file_engine`` fails when one of them changes."""

    def _request_shape_fault(self, tokens: Any, new_req_data: Any) -> str | None:
        """Why the request is not one audio item over its whole prompt."""
        features = new_req_data.mm_features
        fault = file_item_fault(features)
        if fault is not None:
            return fault
        frames = physical_frames(file_samples(features))
        position = features[0].mm_position
        if (position.offset, position.length) != (0, frames) or (
            position.is_embed is not None
        ):
            return "the audio item does not cover the file's encoder frames"
        token = int(self.model.config.audio_chunk_token_id)
        if len(tokens) != frames or any(t != token for t in tokens):
            return "the prompt is not one placeholder token per encoder frame"
        return None

    def _screen_rows(
        self, input_batch: Any, scheduled_encoder_inputs: dict[str, list[int]]
    ) -> _Screen | None:
        """Classify a real step's rows before the encoder runs: the rows that
        fail, each clean row's header (its first kept frame and the end of its
        decoding) and the encoder inputs that can run. ``None`` for a dummy step."""
        req_ids = tuple(input_batch.req_ids)
        if any(r not in self._requests for r in req_ids):
            return None
        failed: set[str] = set()
        headers: dict[str, tuple[float, ...]] = {}
        runnable: dict[str, list[int]] = {}
        for index, req_id in enumerate(req_ids):
            record = self._requests[req_id]
            features = self._row_features(req_id)
            item_fault = file_item_fault(features)
            inputs = list(scheduled_encoder_inputs.get(req_id, ()))
            if inputs and item_fault is None:
                # Core counts a scheduled item as cached for every request with
                # its identifier, so a failed row's valid item still runs.
                runnable[req_id] = inputs
            start = int(input_batch.num_computed_tokens_np[index])
            count = int(input_batch.num_scheduled_tokens[index])
            if (
                record.fault is not None
                or record.planning_failed
                or item_fault is not None
                # A second input of the stream: a request is one file.
                or start != 0
                or count != physical_frames(file_samples(features))
                or not self.model.request_options_supported(record.metadata)
                or (kept := _kept_frames(record.metadata, features)) is None
            ):
                failed.add(req_id)
                continue
            headers[req_id] = kept
        return _Screen(input_batch, frozenset(failed), headers, encoder_inputs=runnable)

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        return WholeFileSampler(sampler, lambda: self._ring, self._label_width), None

    def _label_width(self) -> int:
        """Ten labels in each kept frame of the step's longest file."""
        snapshot = self._snapshot
        headers = {} if snapshot is None else snapshot.stream_headers
        frames = [int(end - first) for first, end in headers.values()]
        return max(LABELS_PER_FRAME * max(frames, default=0), 1)

    def get_supported_generation_tasks(self) -> tuple[Any, ...]:
        return ("transcription",)

    def project_state_pools(self, views: Any) -> Any:
        return dict(views)

    def retire_stream(self, req_id: str) -> None:
        del req_id
        self.model.keep_slot_owners(set(self._requests))


# ------------------------------------------------------------------- model


@MULTIMODAL_REGISTRY.register_processor(
    WholeFileProcessor,
    info=NemotronASRProcessingInfo,
    dummy_inputs=WholeFileDummyInputsBuilder,
)
class ParakeetUnifiedWholeFileForRNNT(
    nn.Module, SupportsTranscription, SupportsPersistentState
):
    """Parakeet Unified over whole files, encoded once with full context."""

    supports_multimodal = True
    supports_transcription_only = True
    supports_segment_timestamp = False
    supports_diarized_transcription = False
    supports_persistent_state = True
    persistent_state_reads_positions = False
    persistent_state_accepts_synthetic_warmup = False
    persistent_state_stream_mode = "input_driven"
    persistent_state_max_row_output_tokens = ROW_BOUND
    is_attention_free = True
    supported_languages = {"en": "English"}
    num_logits: int

    def __init__(self, *, vllm_config: Any = None, prefix: str = "") -> None:
        super().__init__()
        if vllm_config is None:
            raise ValueError(f"{WHOLE_FILE_ARCHITECTURE} requires vllm_config")
        errors = engine_errors(vllm_config)
        if errors:
            raise ValueError(f"{WHOLE_FILE_ARCHITECTURE} refused: " + "; ".join(errors))
        engine_flags.check_engine_config(
            vllm_config, "the Parakeet Unified whole-file model", resolved=True
        )
        model_config = vllm_config.model_config
        dtype = getattr(model_config, "dtype", None)
        if dtype is not None and dtype != torch.float32:
            raise ValueError(
                f"--dtype {dtype} is not supported for {WHOLE_FILE_ARCHITECTURE}; "
                "pass --dtype float32"
            )
        hf_config = model_config.hf_config
        numerics = hf_config.numerics()
        self.config = hf_config
        self.num_logits = int(hf_config.vocab_size)
        self.core = ParakeetUnifiedOffline(
            numerics,
            torch.zeros(numerics.n_mels, numerics.n_fft // 2 + 1),
            torch.zeros(numerics.win_length),
        )
        # The parameters hold the encoder's dtype; loading copies into them.
        self.core.encoder.to(getattr(torch, encoder_dtype_name(hf_config)))
        self._state_spec = slot_layout()
        self._persistent_state_layer = NemotronStateLayer(
            self._state_spec,
            prefix=f"{prefix}.state" if prefix else "state",
            vllm_config=vllm_config,
        )
        scheduler = vllm_config.scheduler_config
        self._max_num_seqs = int(scheduler.max_num_seqs)
        self._step_frames = int(scheduler.max_num_batched_tokens)
        arm = None
        if not model_config.enforce_eager:
            arm = getattr(hf_config, graphs.ARM_KEY, graphs.ARM_COMPILED)
        self._graphs = graphs.WholeFileGraphs(
            self.core,
            rows=self._max_num_seqs,
            frames=self._step_frames,
            labels=ROW_BOUND,
            arm=arm,
            vllm_config=vllm_config,
        )
        self._memory_prepared = False
        self._memory_failed = False
        self._profiled = False
        #: Each bound page's live request, by slot.
        self._slot_owners: dict[int, str] = {}

    # The converted tensors, and the ownership of the pages, are the live
    # model's.
    load_weights = ParakeetUnifiedForRNNT.load_weights
    _claim_slots = ParakeetUnifiedForRNNT._claim_slots
    keep_slot_owners = ParakeetUnifiedForRNNT.keep_slot_owners

    get_speech_to_text_config = NemotronASRForRNNT.get_speech_to_text_config
    _forward_return = staticmethod(NemotronASRForRNNT._forward_return)
    embed_input_ids = NemotronASRForRNNT.embed_input_ids
    compute_logits = NemotronASRForRNNT.compute_logits

    @classmethod
    def get_model_state_cls(cls) -> type[Any]:
        return WholeFileModelState

    @property
    def row_bound(self) -> int:
        return ROW_BOUND

    # ------------------------------------------------------------- requests

    #: When core last prepared a file of its transcription service, by
    #: ``time.monotonic``. The API process runs that service and the session
    #: factory, which reads this to size its groups of windows.
    last_file_at: ClassVar[float] = -math.inf

    @classmethod
    def get_generation_prompt(cls, stt_params: Any) -> Any:
        """One audio item and one placeholder token per physical frame."""
        import numpy as np

        for name in ("request_prompt", "hotwords", "to_language"):
            if getattr(stt_params, name, None):
                field = "prompt" if name == "request_prompt" else name
                raise ValueError(f"{field} is not supported for this model")
        if stt_params.task_type != "transcribe":
            raise ValueError(
                f"the task {stt_params.task_type!r} is not supported for this model"
            )
        if stt_params.language not in (None, "en"):
            raise ValueError(
                f"language {stt_params.language!r} is not supported for this model: "
                "it transcribes English"
            )
        if KEPT_FRAMES_KEY in (getattr(stt_params, "extra_args", None) or {}):
            raise ValueError(f"{KEPT_FRAMES_KEY} is not supported for this model")
        audio = np.asarray(stt_params.audio, dtype=np.float32)
        fault = length_fault(int(audio.shape[0]))
        if fault is not None:
            raise ValueError(fault)
        token = int(stt_params.model_config.hf_config.audio_chunk_token_id)
        ParakeetUnifiedWholeFileForRNNT.last_file_at = time.monotonic()
        return file_prompt(audio, token)

    @staticmethod
    def request_options_supported(metadata: Any) -> bool:
        """Whether the request asks for nothing this model lacks: it has no
        end-of-utterance detector and returns no per-label confidence."""
        try:
            return NemotronASRForRNNT._endpoint_controls(metadata) == (
                0,
                0,
                0,
            ) and not NemotronASRForRNNT._label_confidence(metadata)
        except RequestRowFault:
            return False

    # --------------------------------------------------------- memory hooks

    def prepare_execution_memory_hook(
        self, device: torch.device, *, graphs_by_core: bool
    ) -> None:
        """Allocate the decoder's buffers and, with the compiled arm, compile
        every bucket's encoder, before core's memory profile."""
        if self._memory_prepared or self._memory_failed:
            return
        if graphs_by_core != self._graphs.graphed:
            raise RuntimeError(
                f"{WHOLE_FILE_ARCHITECTURE} runs the {self._graphs.arm or 'eager'} "
                f"arm, but core prepared it with graphs_by_core={graphs_by_core}"
            )
        try:
            self._graphs.allocate(device)
        except Exception:
            self._memory_failed = True
            raise
        self._memory_prepared = True

    def capture_graphs_hook(
        self,
        device: torch.device,
        *,
        graph_pool: Any,
        stream: Any,
        profile_only: bool,
        state_group_layouts: Any = None,
        output_ring: Any = None,
    ) -> None:
        """Core's ``capture_cudagraphs``: capture the decoder's loop. The graph
        writes the decoder's own buffers, not a page or the ring."""
        del device, state_group_layouts, output_ring
        self._require_profiled()
        with torch.inference_mode():
            self._graphs.capture(graph_pool, stream, profile_only=profile_only)

    def clear_graphs_hook(self) -> None:
        self._graphs.release_profiling()

    def post_warmup_hook(self) -> None:
        if self._memory_failed:
            raise RuntimeError(
                "execution memory preparation failed; a fresh worker is required"
            )
        self._graphs.verify()

    def shutdown_graphs_hook(self) -> None:
        graph = getattr(self, "_graphs", None)
        if graph is not None:
            graph.shutdown()

    def _require_profiled(self) -> None:
        if self._memory_failed or not self._profiled:
            raise RuntimeError(
                "execution memory was not prepared on this worker (core's "
                "profiling step prepares it)"
            )

    # -------------------------------------------------------------- profile

    def _profile_dummy_step(self, device: torch.device) -> None:
        """Run the largest encoder batches once per worker, so that core's
        memory profile sees the peak of any step: the longest file, whose
        attention is largest, and the batch with the most padded frames, whose
        subsampling is largest."""
        if self._profiled:
            return
        if not self._memory_prepared:
            self.prepare_execution_memory_hook(
                device, graphs_by_core=self._graphs.graphed
            )
        try:
            for bucket, rows in profile_batches(self._max_num_seqs):
                samples = min(bucket_samples(bucket), MAX_SAMPLES)
                self._run_files(
                    [torch.zeros(samples, device=device) for _ in range(rows)]
                )
        except Exception:
            self._memory_failed = True
            raise
        self._profiled = True

    @torch.inference_mode()
    def _run_files(self, audios: list[torch.Tensor]) -> None:
        """Encode ``audios`` and decode their first frames, as a step does."""
        encoded = encode_files(self.core, audios, encoder_for=self._graphs.encoder_for)
        frames = torch.cat(encoded)[: self._step_frames]
        ones = torch.ones(1, dtype=torch.long, device=frames.device)
        self._graphs.decode(frames, ones - 1, ones)

    # -------------------------------------------------------------- forward

    def embed_multimodal(self, **kwargs: Any) -> Any:
        """Each file's encoder output, one row per physical frame."""
        audios = kwargs.get("audio")
        if audios is None:
            raise ValueError("embed_multimodal expects an 'audio' item")
        return encode_files(
            self.core, list(audios), encoder_for=self._graphs.encoder_for
        )

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        persistent_state_projection: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del input_ids, positions, intermediate_tensors, kwargs
        projection = persistent_state_projection
        if inputs_embeds is None or projection is None:
            raise RuntimeError(
                f"{WHOLE_FILE_ARCHITECTURE} forward requires embeddings and a "
                "projection"
            )
        if projection.no_page_io:
            if projection.is_profile:
                self._profile_dummy_step(inputs_embeds.device)
            return self._forward_return(projection, inputs_embeds)
        self._require_profiled()
        self._claim_slots(projection.bindings)
        self._decode_step(projection, inputs_embeds)
        return self._forward_return(projection, inputs_embeds)

    @torch.inference_mode()
    def _decode_step(self, projection: Any, inputs_embeds: torch.Tensor) -> None:
        """Decode the step's files and write one row for each to the step's
        output slot. A row that failed at planning decodes no frame."""
        slot = projection.output_slot
        req_ids = projection.req_ids
        failed = projection.planning_failed
        rows = len(req_ids)
        if all(r in failed for r in req_ids):
            write_rejected_rows(slot, rows)
            return
        headers = projection.stream_headers
        kept = [(0, 0) if r in failed else headers[r] for r in req_ids]
        firsts, lengths = zip(*kept, strict=True)
        offsets, total = [], 0
        for count in projection.input_batch.num_scheduled_tokens:
            offsets.append(total)
            total += int(count)
        host = torch.tensor(
            [offsets, lengths, firsts, [r in failed for r in req_ids]], dtype=torch.long
        )
        device = inputs_embeds.device
        if device.type == "cuda":
            placed = host.pin_memory().to(device, non_blocking=True)
        else:
            placed = host.to(device)
        decoder = self._graphs.decode(inputs_embeds[:total], *placed[:3])
        width = LABELS_PER_FRAME * max(end - first for first, end in kept)
        slot.labels[:rows, :width] = decoder.labels[:rows, :width].to(slot.labels.dtype)
        bad = ~decoder.finite[:rows] | placed[3].bool()
        slot.num_sampled[:rows] = torch.where(bad, 0, decoder.count[:rows]).to(
            slot.num_sampled.dtype
        )
        slot.failed[:rows] = bad
        slot.status[:rows] = 0


def profile_batches(max_num_seqs: int) -> tuple[tuple[int, int], ...]:
    """The encoder batches the memory profile runs: ``(bucket, files)``."""
    fullest = max(BUCKETS, key=lambda b: b * max_batch_rows(b, max_num_seqs))
    batches = ((BUCKETS[-1], 1), (fullest, max_batch_rows(fullest, max_num_seqs)))
    return tuple(dict.fromkeys(batches))
