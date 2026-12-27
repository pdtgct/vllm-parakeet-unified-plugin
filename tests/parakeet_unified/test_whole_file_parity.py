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


def _decode(core, encoded, lengths, *, rows=None, first=None):
    packed, offsets = F.pack(encoded)
    decoder = F.FileDecoder(
        core,
        rows=rows or len(encoded),
        frames=int(packed.shape[0]),
        labels=W.LABELS_PER_FRAME * max(max(lengths), 1),
        device=torch.device("cpu"),
    )
    first = None if first is None else torch.tensor(first)
    decoder.load(packed, torch.tensor(offsets), torch.tensor(lengths), first)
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


def _reference(core, frames, first=0):
    """The single-row decoder's labels of the frames from ``first``."""
    shape = (core.cfg.pred_layers, 1, core.cfg.pred_hidden)
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import DecodeState

    state = DecodeState(
        torch.zeros(shape), torch.zeros(shape), torch.tensor([core.cfg.blank_id])
    )
    emitted: list[int] = []
    labels, _ = greedy_decode_chunk(
        frames,
        core.predictor,
        core.joint,
        state,
        max_symbols=core.cfg.max_symbols,
        frames=emitted,
    )
    return [label for label, at in zip(labels, emitted, strict=True) if at >= first]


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


@pytest.mark.parametrize("blank_bias", [-50.0, 0.0, 0.5])
def test_the_labels_before_a_row_s_first_frame_move_the_decoder_only(blank_bias):
    """Each cut of a file beside ordinary rows: the single-row decoder's labels
    of the later frames. At no blanks each frame before the cut still has ten
    labels, so the limit of a frame counts the labels that are not stored."""
    core = _model()
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        core.joint.joint_net[-1].weight.mul_(3.0)
        core.joint.joint_net[-1].bias[core.cfg.blank_id] += blank_bias
    lengths = [9, 5, 12, 12, 12, 1]
    encoded = [
        torch.randn((n + 1, core.cfg.d_model), generator=generator) * 3 for n in lengths
    ]
    encoded[3] = encoded[4] = encoded[2]
    ordinary, before = _decode(core, encoded, lengths)
    before = [tensor.clone() for tensor in (before.labels, before.count, before.h)]
    whole = ordinary[2]
    dropped = 0
    for cut in range(12):
        first = [0, 0, cut, 0, 11 - cut, 0]
        got, decoder = _decode(core, encoded, lengths, first=first)
        want = [
            _reference(core, e[:n], f)
            for e, n, f in zip(encoded, lengths, first, strict=True)
        ]
        assert got == want
        assert got[2] == whole[len(whole) - len(got[2]) :]
        dropped += len(whole) - len(got[2])
        for row in (0, 1, 3, 5):
            assert torch.equal(decoder.labels[row], before[0][row])
        # The state after the last label is that of every label.
        assert torch.equal(decoder.h, before[2])
        # The next step's rows keep every label again, also those not given.
        decoder.load(F.pack(encoded)[0], torch.tensor([0]), torch.tensor([9]))
        assert decoder.first.tolist() == [0] * 6
        decoder.run()
        assert decoder.labels[0, : int(decoder.count[0])].tolist() == ordinary[0]
    assert dropped
    if blank_bias == -50.0:
        assert len(whole) == 120 and dropped == 10 * sum(range(12))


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


def _warm_start_transcript(encoded_at, samples, core, pieces) -> str:
    """The transcript of a long file by the definition of the accuracy check that
    this design rests on: 120 s windows with 10 s of context, cuts in the
    quietest 0.24 s within 0.96 s, and in each window the single-row decoder from
    nothing over the window's own left context, whose labels are dropped."""
    import numpy as np

    frame, total = W.SAMPLES_PER_FRAME, W.valid_frames(len(samples))
    fixed = [1_375]
    while total - fixed[-1] > 1_375:
        fixed.append(fixed[-1] + 1_250)
    power = np.add.reduceat(
        samples.astype(np.float64) ** 2, np.arange(0, len(samples), frame)
    )
    around = np.convolve(power, np.ones(3), mode="same")
    quiet = [
        min(range(c - 12, c + 13), key=lambda f: (around[f], abs(f - c))) for c in fixed
    ]
    assert quiet != fixed
    labels: list[int] = []
    for a, b, start, stop in zip(
        [0, *quiet],
        [*quiet, total],
        [0, *(c - 125 for c in fixed)],
        [*(c + 125 for c in fixed), None],
        strict=True,
    ):
        window = samples[start * frame : stop and stop * frame]
        own: list[int] = []
        got, _ = greedy_decode_chunk(
            encoded_at[window.tobytes()][: b - start],
            core.predictor,
            core.joint,
            core.initial_decode_state(),
            max_symbols=core.cfg.max_symbols,
            frames=own,
        )
        labels += [got[k] for k, at in enumerate(own) if start + at >= a]
    return pieces.decode(labels)


@needs_references
def test_a_long_file_equals_the_warm_start_of_the_accuracy_check(core):
    """``transcribe_file`` over 660 s of joined clips. A stand-in engine runs the
    real encoder and the step's decoder, several windows in one step."""
    import asyncio
    from types import SimpleNamespace

    import numpy as np

    sentencepiece = pytest.importorskip("sentencepiece")
    from vllm_parakeet_unified import convert as C
    from vllm_parakeet_unified.whole_file_session import WholeFileSessionFactory
    from vllm_parakeet_unified.whole_file_windows import KEPT_FRAMES_KEY

    clips = [_read(p).numpy() for p in sorted(Path(CLIPS).glob("*.wav"))]
    size = 660 * W.SAMPLE_RATE + 777
    samples = np.resize(np.concatenate(clips), size)
    encoded_at: dict[bytes, torch.Tensor] = {}
    queue: list = []

    def step() -> None:
        """Decode every queued window together, as one engine step does."""
        rows, queue[:] = queue[:], []
        for audio, _, _ in rows:
            (encoded_at[audio.tobytes()],) = F.encode_files(
                core, [torch.from_numpy(audio)]
            )
        got, _ = _decode(
            core,
            [encoded_at[audio.tobytes()] for audio, _, _ in rows],
            [cuts["end"] for _, cuts, _ in rows],
            first=[cuts["first"] for _, cuts, _ in rows],
        )
        for labels, (_, _, done) in zip(got, rows, strict=True):
            done.set_result(labels)

    async def generate(inputs, params, name):
        async for item in inputs:
            done = asyncio.get_running_loop().create_future()
            audio = item.prompt["multi_modal_data"]["audio"]
            queue.append((audio, params.extra_args[KEPT_FRAMES_KEY], done))
        if len(queue) == 1:
            asyncio.get_running_loop().call_later(0.1, step)
        labels = await done
        yield SimpleNamespace(
            outputs=[SimpleNamespace(token_ids=labels, finish_reason="stop")]
        )

    hf_config = SimpleNamespace(prompt_dictionary={"en-US": 0}, audio_chunk_token_id=1)
    factory = WholeFileSessionFactory(
        SimpleNamespace(generate=generate), SimpleNamespace(hf_config=hf_config)
    )
    model = C._sentencepiece_bytes(CKPT)
    factory._tokenizer = lambda: C.build_tokenizer(model)
    done = asyncio.run(factory.transcribe_file(samples, locale="en-US"))
    pieces = sentencepiece.SentencePieceProcessor(model_proto=model)
    with torch.inference_mode():
        want = _warm_start_transcript(encoded_at, samples, core, pieces)
    assert len(encoded_at) == 7
    assert len(want.split()) > 1_000
    assert done.text == want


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
