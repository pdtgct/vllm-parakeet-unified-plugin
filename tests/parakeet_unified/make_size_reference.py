# SPDX-License-Identifier: Apache-2.0
"""Write the float32 reference of the check at every captured size (a dev
tool, not a test).

It joins the clips of a manifest end to end, takes 128 cuts of 8.12 s at even
offsets, and runs each through 14 calls of the batched call on the CPU at
float32: a first call, 12 continuing calls and a final one, at the geometry
(70, 7, 7). The file holds the joined audio, the offsets, each cut's token
IDs, the SHA-256 of the checkpoint and of each clip, and a SHA-256 over the
audio, the offsets and the token IDs. It needs no NeMo, but the same
environment as the tests:

    PYTHONPATH=tests python tests/parakeet_unified/make_size_reference.py \\
        CKPT.nemo CLIPS_DIR/manifest.json OUT.safetensors

``PARAKEET_UNIFIED_SIZE_REFERENCE=OUT.safetensors`` names it to the test."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import soundfile
import torch
from support.parakeet_size_check import write_reference

from vllm_parakeet_unified.convert import ADMITTED_SHA256, sha256_of
from vllm_parakeet_unified.model import ParakeetUnifiedOffline


def main(ckpt: str, manifest: str, out: str) -> None:
    if sha256_of(ckpt) != ADMITTED_SHA256:
        raise SystemExit(f"{ckpt} is not the admitted checkpoint")
    parts, sources = [], {"checkpoint": ADMITTED_SHA256}
    for clip in json.loads(Path(manifest).read_text())["clips"]:
        if sha256_of(clip["path"]) != clip["sha256"]:
            raise SystemExit(f"{clip['path']} is not the manifest's clip")
        # not dtype="int16": soundfile does not scale a file of float samples
        samples, rate = soundfile.read(clip["path"], dtype="float32")
        if rate != 16000 or samples.ndim != 1:
            raise SystemExit(f"{clip['path']} is not mono at 16 kHz")
        wave = torch.from_numpy(samples) * 32768
        part = wave.round().clamp(-32768, 32767).to(torch.int16)
        if not torch.equal(part.to(torch.float32), wave):
            raise SystemExit(f"{clip['path']} is not 16-bit audio")
        parts.append(part)
        sources[clip["id"]] = clip["sha256"]
    core = ParakeetUnifiedOffline.from_nemo(ckpt)
    digest = write_reference(core, torch.cat(parts), out, sources=sources)
    print(f"{out}: content SHA-256 {digest}, file SHA-256 {sha256_of(out)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
