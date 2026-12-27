# SPDX-License-Identifier: Apache-2.0
"""Whole files: features, full-context encoder and decoder, many files a step.

``encode_files`` groups a step's files by bucket, pads each group with silence
to its bucket and runs the features and the encoder once per batch.
:class:`FileDecoder` then decodes every file of the step together. Its rows are
independent: each has its own frame index into the step's packed encoder
frames, so the decoder runs as many label trips as the longest row has frames
and labels, not the sum over rows of the most labels at each frame.

A trip reads and writes only tensors allocated before it, so a caller can record
one trip in a CUDA graph and repeat it (``whole_file_graphs``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from vllm_parakeet_unified.whole_file_config import (
    LABELS_PER_FRAME,
    bucket_samples,
    encoder_batches,
    physical_frames,
)

#: Label trips the eager decoder runs between two reads of its end condition.
EAGER_TRIPS = 32

#: ``encoder(features, valid_mel_frames)`` for one bucket.
Encoder = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def pad_batch(
    audios: Sequence[torch.Tensor], bucket: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """The waveforms as one batch of the bucket's width, silence after each
    file's end, and the files' sample counts."""
    wave = torch.zeros(
        (len(audios), bucket_samples(bucket)), dtype=torch.float32, device=device
    )
    for row, audio in enumerate(audios):
        wave[row, : audio.shape[0]] = audio.to(device, non_blocking=True)
    lengths = torch.tensor([int(a.shape[0]) for a in audios], dtype=torch.long)
    if device.type == "cuda":
        return wave, lengths.pin_memory().to(device, non_blocking=True)
    return wave, lengths.to(device)


@torch.inference_mode()
def encode_files(
    core: Any,
    audios: Sequence[torch.Tensor],
    *,
    encoder_for: Callable[[int], Encoder] | None = None,
) -> list[torch.Tensor]:
    """Each file's encoder output, ``[physical frames, d_model]``, in order.
    The last frame of a file can be padding: only its valid frames are decoded.

    ``encoder_for`` gives the encoder of a bucket; the default is the model's
    eager encoder. Everything runs in inference mode, whatever the caller's
    mode: a compiled encoder would compile again for another kind of tensor."""
    device = core.featurizer.mel.window.device
    samples = [int(a.shape[0]) for a in audios]
    out: list[torch.Tensor | None] = [None] * len(audios)
    for bucket, members in encoder_batches(samples):
        wave, lengths = pad_batch([audios[i] for i in members], bucket, device)
        features, valid = core.featurizer(wave, lengths)
        del wave
        encoder = core.encoder if encoder_for is None else encoder_for(bucket)
        encoded, _ = encoder(features, valid)
        encoded = encoded.transpose(1, 2)
        for row, index in enumerate(members):
            # A copy, so that no file keeps its batch's padded output alive.
            out[index] = encoded[row, : physical_frames(samples[index])].clone()
    return out  # type: ignore[return-value]


class FileDecoder:
    """The greedy decoder of one step's files, over fixed buffers.

    ``rows`` files at most share ``frames`` packed encoder frames, and each
    returns at most ``labels`` labels. :meth:`load` places a step,
    :meth:`trip` advances every unfinished row by one joint evaluation, and
    :meth:`unfinished` tells whether a row is left."""

    def __init__(
        self,
        core: Any,
        *,
        rows: int,
        frames: int,
        labels: int,
        device: torch.device,
    ) -> None:
        cfg = core.cfg
        if cfg.max_symbols != LABELS_PER_FRAME:
            raise ValueError(f"max_symbols {cfg.max_symbols} is not {LABELS_PER_FRAME}")
        self.core = core
        self.rows = int(rows)
        self.blank = int(cfg.blank_id)
        weight = core.joint.enc.weight
        #: The packed frames after the joint's encoder projection.
        self.projected = torch.zeros(
            (int(frames), int(weight.shape[0])), dtype=weight.dtype, device=device
        )

        def integers() -> torch.Tensor:
            return torch.zeros(self.rows, dtype=torch.long, device=device)

        self.offset = integers()
        self.length = integers()
        #: The first frame whose labels are returned.
        self.first = integers()
        self.frame = integers()
        self.symbols = integers()
        self.count = integers()
        self.finite = torch.ones(self.rows, dtype=torch.bool, device=device)
        self.labels = torch.zeros(
            (self.rows, int(labels)), dtype=torch.int32, device=device
        )
        # The prediction network after each row's last label.
        state = (cfg.pred_layers, self.rows, cfg.pred_hidden)
        self.h = torch.zeros(state, device=device)
        self.c = torch.zeros(state, device=device)
        self.predicted = torch.zeros((self.rows, cfg.pred_hidden), device=device)
        self._start = torch.full(
            (self.rows,), self.blank, dtype=torch.long, device=device
        )

    @torch.no_grad()
    def load(
        self,
        frames: torch.Tensor,
        offset: torch.Tensor,
        length: torch.Tensor,
        first: torch.Tensor | None = None,
    ) -> None:
        """Place a step: row ``i`` decodes ``length[i]`` of the packed
        ``frames`` from ``offset[i]`` and returns the labels of its frames from
        ``first[i]`` (by default all). Rows past the given ones are empty."""
        given = int(offset.shape[0])
        joint = self.core.joint
        self.projected[: frames.shape[0]] = joint.enc(frames.to(self.projected.dtype))
        self.offset.zero_()
        self.length.zero_()
        self.first.zero_()
        self.offset[:given] = offset
        self.length[:given] = length
        if first is not None:
            self.first[:given] = first
        self.reset()

    @torch.no_grad()
    def reset(self) -> None:
        """Every row at its first frame, before any label."""
        self.frame.zero_()
        self.symbols.zero_()
        self.count.zero_()
        self.finite.fill_(True)
        self.h.zero_()
        self.c.zero_()
        out, (h, c) = self.core.predictor.step(self._start, (self.h, self.c))
        self.predicted.copy_(out)
        self.h.copy_(h)
        self.c.copy_(c)

    def unfinished(self) -> torch.Tensor:
        """Whether a row has a frame left: a 0-dim bool on the device."""
        return (self.frame < self.length).any()

    @torch.no_grad()
    def trip(self) -> None:
        """One joint evaluation per row. A label stays on the frame, up to ten;
        a blank or the tenth label moves the row to its next frame. A finished
        row changes nothing. A row whose logits are not finite is marked and
        ends. A label before the row's first returned frame is only not stored."""
        joint = self.core.joint
        active = self.frame < self.length
        at = (self.offset + self.frame).clamp(max=self.projected.shape[0] - 1)
        logits = joint.joint_net(
            self.projected.index_select(0, at)
            + joint.pred(self.predicted.to(self.projected.dtype))
        )
        label = logits.argmax(dim=-1)
        finite = torch.isfinite(logits).all(dim=-1) | ~active
        emit = active & finite & (label != self.blank)
        kept = emit & (self.frame >= self.first)
        slot = self.count.clamp(max=self.labels.shape[1] - 1).unsqueeze(1)
        self.labels.scatter_(
            1,
            slot,
            torch.where(
                kept.unsqueeze(1),
                label.unsqueeze(1).to(torch.int32),
                self.labels.gather(1, slot),
            ),
        )
        self.count.add_(kept.long())
        self.symbols.add_(emit.long())
        advance = active & (~emit | (self.symbols >= LABELS_PER_FRAME))
        self.symbols.masked_fill_(advance, 0)
        self.finite.logical_and_(finite)
        self.frame.copy_(torch.where(finite, self.frame + advance.long(), self.length))
        out, (h, c) = self.core.predictor.step(label, (self.h, self.c))
        gate = emit.unsqueeze(1)
        self.predicted.copy_(torch.where(gate, out, self.predicted))
        self.h.copy_(torch.where(gate, h, self.h))
        self.c.copy_(torch.where(gate, c, self.c))

    def run(self) -> None:
        """Every trip of the step, eagerly: the host reads the end condition
        after each :data:`EAGER_TRIPS`."""
        while bool(self.unfinished()):
            for _ in range(EAGER_TRIPS):
                self.trip()


def pack(
    encoded: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, list[int]]:
    """The files' frames one after another, and each file's first frame."""
    offsets, total = [], 0
    for item in encoded:
        offsets.append(total)
        total += int(item.shape[0])
    return torch.cat(list(encoded)), offsets
