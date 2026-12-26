# SPDX-License-Identifier: Apache-2.0
"""Whole files in padded, mixed-length batches (OR-19).

Against NeMo: every clip of the saved offline references
(``PARAKEET_UNIFIED_CKPT``, ``_CLIPS`` and ``_REF``, as ``test_offline_parity``
uses them), several files a step, any different token fails. With
``PARAKEET_UNIFIED_FILES=REFERENCES=AUDIO_DIR`` also a sample of a larger set:
``REFERENCES`` is a JSON-lines file, a header first, whose records carry ``id``,
``ids`` and ``duration_s``, and ``AUDIO_DIR`` holds ``<id>.flac`` or
``<id>.wav`` at any depth;
``PARAKEET_UNIFIED_FILES_COUNT`` sets the sample's size (default 64).

On a small random model: the decoder's rows against the single-row reference
decoder, and a row with a value that is not finite.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from parakeet_unified.test_buffered_units import _model  # noqa: E402
from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import (  # noqa: E402
    greedy_decode_chunk,
)

from vllm_parakeet_unified import whole_file as F  # noqa: E402
from vllm_parakeet_unified import whole_file_config as W  # noqa: E402

CKPT = os.environ.get("PARAKEET_UNIFIED_CKPT")
CLIPS = os.environ.get("PARAKEET_UNIFIED_CLIPS")
REF = os.environ.get("PARAKEET_UNIFIED_REF")
FILES = os.environ.get("PARAKEET_UNIFIED_FILES")

needs_references = pytest.mark.skipif(
    not (CKPT and CLIPS and REF),
    reason="PARAKEET_UNIFIED_CKPT, _CLIPS and _REF are not all set",
)
needs_files = pytest.mark.skipif(
    not (CKPT and FILES), reason="PARAKEET_UNIFIED_CKPT and _FILES are not set"
)

#: Files of one step on the CPU: PyTorch's convolutions take a much slower path
#: from 16 rows.
STEP_FILES = 8


def _decode(core, encoded, lengths, *, rows=None):
    packed, offsets = F.pack(encoded)
    decoder = F.FileDecoder(
        core,
        rows=rows or len(encoded),
        frames=int(packed.shape[0]),
        labels=W.LABELS_PER_FRAME * max(max(lengths), 1),
        device=torch.device("cpu"),
    )
    decoder.load(packed, torch.tensor(offsets), torch.tensor(lengths))
    decoder.run()
    count = decoder.count.tolist()
    return [decoder.labels[i, : count[i]].tolist() for i in range(len(encoded))], (
        decoder
    )


def _transcribe(core, audios):
    encoded = F.encode_files(core, audios)
    lengths = [W.valid_frames(int(a.shape[0])) for a in audios]
    return _decode(core, encoded, lengths)[0]


# ----------------------------------------------------------- small model


def _reference(core, frames):
    shape = (core.cfg.pred_layers, 1, core.cfg.pred_hidden)
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import DecodeState

    state = DecodeState(
        torch.zeros(shape), torch.zeros(shape), torch.tensor([core.cfg.blank_id])
    )
    return greedy_decode_chunk(
        frames, core.predictor, core.joint, state, max_symbols=core.cfg.max_symbols
    )[0]


@pytest.mark.parametrize("blank_bias", [-50.0, 0.0, 0.5, 50.0])
def test_each_row_decodes_as_the_single_row_reference(blank_bias):
    """Rows of different lengths, one empty, at no blanks (ten labels in every
    frame), few, many and only blanks."""
    core = _model()
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        core.joint.joint_net[-1].weight.mul_(3.0)
        core.joint.joint_net[-1].bias[core.cfg.blank_id] += blank_bias
    lengths = [5, 0, 17, 1, 9]
    encoded = [
        torch.randn((n + 1, core.cfg.d_model), generator=generator) * 3 for n in lengths
    ]
    got, decoder = _decode(core, encoded, lengths, rows=7)
    want = [_reference(core, e[:n]) for e, n in zip(encoded, lengths, strict=True)]
    assert got == want
    assert decoder.finite.all()
    assert core.cfg.blank_id not in {label for row in got for label in row}
    if blank_bias == -50.0:
        assert [len(r) for r in got] == [10 * n for n in lengths]
    if blank_bias == 50.0:
        assert got == [[]] * len(lengths)


def test_the_trips_are_the_frames_and_labels_of_the_longest_row():
    """Rows do not wait for each other at a frame."""
    core = _model()
    generator = torch.Generator().manual_seed(3)
    lengths = [11, 4, 8]
    encoded = [
        torch.randn((n, core.cfg.d_model), generator=generator) * 3 for n in lengths
    ]
    got, decoder = _decode(core, encoded, lengths)
    longest = max(n + len(r) for n, r in zip(lengths, got, strict=True))
    decoder.reset()
    trips = 0
    while bool(decoder.unfinished()):
        decoder.trip()
        trips += 1
    assert trips <= longest
    assert [decoder.labels[i, : len(r)].tolist() for i, r in enumerate(got)] == got


def test_a_row_that_is_not_finite_ends_alone():
    core = _model()
    generator = torch.Generator().manual_seed(5)
    encoded = [
        torch.randn((6, core.cfg.d_model), generator=generator) * 3 for _ in range(3)
    ]
    clean, _ = _decode(core, encoded, [6, 6, 6])
    encoded[1][3, 0] = float("nan")
    got, decoder = _decode(core, encoded, [6, 6, 6])
    assert decoder.finite.tolist() == [True, False, True]
    assert (got[0], got[2]) == (clean[0], clean[2])
    # A value past the valid frames is not read.
    encoded[1][3, 0] = 0.0
    encoded[1][5, 0] = float("inf")
    _, decoder = _decode(core, encoded, [6, 5, 6])
    assert decoder.finite.all()


def test_an_encoded_file_has_its_physical_frames_and_ignores_its_batch():
    """Each file's output in a mixed batch equals its output alone, whatever
    its neighbours and the padding."""
    core = _model()
    generator = torch.Generator().manual_seed(11)
    counts = [160_000, 4_000, 161_120, 12_345, 1, 100]
    audios = [torch.randn(n, generator=generator) * 0.1 for n in counts]
    together = F.encode_files(core, audios)
    for count, audio, item in zip(counts, audios, together, strict=True):
        assert tuple(item.shape) == (W.physical_frames(count), core.cfg.d_model)
        (alone,) = F.encode_files(core, [audio])
        valid = W.valid_frames(count)
        torch.testing.assert_close(item[:valid], alone[:valid], atol=1e-5, rtol=1e-4)


def test_an_encoded_file_ignores_the_length_it_is_padded_to():
    """The same files at each of the first four buckets: the padding changes
    neither the valid frames nor the labels."""
    core = _model()
    generator = torch.Generator().manual_seed(13)
    counts = [160_000, 40_000, 5_000]
    audios = [torch.randn(n, generator=generator) * 0.1 for n in counts]
    valid = [W.valid_frames(n) for n in counts]
    want, labels = [], []
    for bucket in W.BUCKETS[:4]:
        wave, lengths = F.pad_batch(audios, bucket, torch.device("cpu"))
        encoded, frames = core.encoder(*core.featurizer(wave, lengths))
        assert tuple(encoded.shape) == (len(counts), core.cfg.d_model, bucket)
        assert frames.tolist() == valid
        got = [row.transpose(0, 1)[:n] for row, n in zip(encoded, valid, strict=True)]
        want, labels = want or got, labels or _decode(core, got, valid)[0]
        for item, first in zip(got, want, strict=True):
            torch.testing.assert_close(item, first, atol=1e-5, rtol=1e-4)
        assert _decode(core, got, valid)[0] == labels
    assert any(labels)


# ----------------------------------------------------------------- NeMo


@pytest.fixture(scope="module")
def core():
    from vllm_parakeet_unified.model import ParakeetUnifiedOffline

    return ParakeetUnifiedOffline.from_nemo(CKPT)


@needs_references
@pytest.mark.parametrize("name", ["eager", "compiled-float16"])
def test_the_gpu_bounds_separate_rounding_from_a_mask_error(monkeypatch, name):
    """The basis of ``whole_file_checks.ARMS``'s encoder bounds, on one file of
    7.44 s: the masks one frame too long, all of them and the attention's
    alone."""
    from support.whole_file_checks import ARMS
    from support.whole_file_steps import difference, unpadded

    from vllm_parakeet_unified import encoder
    from vllm_parakeet_unified.model import ParakeetUnifiedOffline

    arm = ARMS[name]
    core = ParakeetUnifiedOffline.from_nemo(CKPT)
    core.encoder.to(getattr(torch, arm.encoder_dtype))
    paths = sorted(Path(CLIPS).glob("*.wav"))[:4]
    joined = torch.cat([_read(path) for path in paths])
    audios = [joined[at * 80_000 :][:119_040] for at in range(3)]
    valid = W.valid_frames(119_040)
    want = unpadded(core, audios[0])[:valid]

    def measured(files):
        got = F.encode_files(core, files)[0][:valid]
        return difference(got, want)[arm.encoder_measure]

    rounding = max(measured(audios), measured(audios[:1]))
    masks = encoder.encoder_masks

    def every(lengths, *rest):
        return masks(lengths + 1, *rest)

    def attention(lengths, *rest):
        return masks(lengths, *rest)[0], masks(lengths + 1, *rest)[1]

    errors = []
    for wrong in (every, attention):
        monkeypatch.setattr(encoder, "encoder_masks", wrong)
        errors.append(measured(audios[:1]))
    print(f"BOUND {name}: {rounding:.1e} < {arm.encoder_bound:.0e} < {errors}")
    assert 5 * rounding < arm.encoder_bound < min(errors) / 2


def _read(path: Path) -> torch.Tensor:
    soundfile = pytest.importorskip("soundfile")
    samples, rate = soundfile.read(path, dtype="float32")
    assert rate == W.SAMPLE_RATE
    assert abs(samples).max() > 0, f"{path} is silent"
    return torch.from_numpy(samples)


def _compare(core, items, *, files=STEP_FILES) -> None:
    """``(id, path, reference ids)`` in steps of ``files``, short beside long."""
    different = []
    items = sorted(items, key=lambda item: item[0][::-1])
    for at in range(0, len(items), files):
        step = items[at : at + files]
        got = _transcribe(core, [_read(path) for _, path, _ in step])
        for (name, _, want), ids in zip(step, got, strict=True):
            assert want, f"{name} has an empty reference"
            if ids != want:
                different.append((name, want, ids))
    print(f"PARITY {len(items) - len(different)} of {len(items)} files identical")
    assert not different, different[:3]


@needs_references
def test_mixed_batches_equal_the_offline_references(core):
    clips = json.loads((Path(CLIPS) / "manifest.json").read_text())["clips"]
    assert len(clips) >= 22
    items = []
    for clip in clips:
        ref = torch.load(
            Path(REF) / f"{clip['id']}.pt", map_location="cpu", weights_only=True
        )
        items.append(
            (
                clip["id"],
                Path(CLIPS) / f"{clip['id']}.wav",
                [int(i) for i in ref["ids"]],
            )
        )
    _compare(core, items)


@needs_files
def test_a_sample_of_a_larger_set_equals_nemo(core):
    references, _, directory = FILES.partition("=")
    records = [json.loads(line) for line in Path(references).read_text().splitlines()]
    assert records[0]["header"]
    records = [r for r in records[1:] if r["ids"]]
    count = int(os.environ.get("PARAKEET_UNIFIED_FILES_COUNT", "64"))
    # Evenly over the durations, the shortest and the longest included.
    records.sort(key=lambda r: (r["duration_s"], r["id"]))
    picked = {round(i * (len(records) - 1) / max(count - 1, 1)) for i in range(count)}
    paths = {
        p.stem: p
        for pattern in ("*.flac", "*.wav")
        for p in Path(directory).rglob(pattern)
    }
    _compare(
        core,
        [
            (records[i]["id"], paths[records[i]["id"]], list(records[i]["ids"]))
            for i in sorted(picked)
        ],
    )
