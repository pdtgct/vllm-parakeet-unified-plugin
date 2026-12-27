# SPDX-License-Identifier: Apache-2.0
"""A file longer than one input, as overlapping windows.

A window is an ordinary request of the whole-file mode plus two cuts: the
decoder starts from nothing at the window's first frame, its labels before the
first cut are dropped and it ends at the second. The frames before the first cut
warm the decoder up before its kept labels begin. No state passes between
windows, so its labels can differ from those of one pass over the whole file.

The file can be a memory map of any length: a cut reads the two seconds around
it, and nothing here reads more.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from vllm_parakeet_unified.buffered import SAMPLES_PER_FRAME
from vllm_parakeet_unified.whole_file_config import MAX_SAMPLES, valid_frames

#: In encoder frames of 80 ms: a window (120 s), the context on each side of
#: what it keeps (10 s) and the most a cut moves (0.96 s).
WINDOW = 1_500
CONTEXT = 125
MOVE = 12

#: The request's ``extra_args`` key of the two cuts, ``{"first", "end"}`` in the
#: input's frames. It is internal: core's transcription route answers a client
#: that sends it with status 400 (``get_generation_prompt``).
KEPT_FRAMES_KEY = "kept_frames"


@dataclass(frozen=True)
class Window:
    #: The window's samples in the file.
    start: int
    stop: int
    #: The window's own frames whose labels are kept: ``first`` to ``end - 1``.
    first: int
    end: int

    @property
    def extra_args(self) -> dict[str, Any]:
        return {KEPT_FRAMES_KEY: {"first": self.first, "end": self.end}}


def windows(samples: np.ndarray) -> Iterator[Window]:
    """The windows of ``samples`` in order. Their kept frames are the file's
    frames, each once. A file that fits one input is one window."""
    size = int(samples.shape[0])
    total = valid_frames(size)
    start = first = 0
    if size > MAX_SAMPLES:
        cut = WINDOW - CONTEXT
        while cut + CONTEXT < total:
            end = quiet_cut(samples, cut)
            stop = (cut + CONTEXT) * SAMPLES_PER_FRAME
            yield Window(start * SAMPLES_PER_FRAME, stop, first - start, end - start)
            start, first = cut - CONTEXT, end
            cut += WINDOW - 2 * CONTEXT
    yield Window(start * SAMPLES_PER_FRAME, size, first - start, total - start)


def quiet_cut(samples: np.ndarray, cut: int) -> int:
    """The frame within :data:`MOVE` of ``cut`` in the middle of the quietest
    three frames (0.24 s), the nearest of equals. A cut inside a word can lose
    the words after it."""
    begin = (cut - MOVE - 1) * SAMPLES_PER_FRAME
    stop = (cut + MOVE + 2) * SAMPLES_PER_FRAME
    near = np.asarray(samples[begin:stop], dtype=np.float64)
    power = (near.reshape(-1, SAMPLES_PER_FRAME) ** 2).sum(axis=1)
    around = power[:-2] + power[1:-1] + power[2:]
    moves = range(-MOVE, MOVE + 1)
    return cut + min(moves, key=lambda move: (around[move + MOVE], abs(move)))


def kept_frames(extra_args: Any, valid: int) -> tuple[int, int] | None:
    """The first kept frame and the end of a request over ``valid`` frames: all
    of them without the key, ``None`` where its value is malformed."""
    if not isinstance(extra_args, Mapping) or KEPT_FRAMES_KEY not in extra_args:
        return 0, valid
    cuts = extra_args[KEPT_FRAMES_KEY]
    if not isinstance(cuts, Mapping) or set(cuts) != {"first", "end"}:
        return None
    first, end = cuts["first"], cuts["end"]
    if type(first) is not int or type(end) is not int:
        return None
    # All of a file's frames are none where it is shorter than one mel frame.
    if (first, end) == (0, valid) or 0 <= first < end <= valid:
        return first, end
    return None
