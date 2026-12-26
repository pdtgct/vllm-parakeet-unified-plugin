# SPDX-License-Identifier: Apache-2.0
"""OR-17: the served step at every captured size, on speech.

:func:`write_reference` cuts equal pieces out of joined speech clips and
stores them with the token IDs of the float32 batched call on the CPU
(``make_size_reference.py`` calls it). :func:`size_check` runs on the worker of
a graphed engine: at each capture size ``n``, ``n`` streams start together and
make the same number of calls, so that every step holds ``n`` live rows. Each
step runs twice, over two scratch pool sets: once through graphs recorded in
the test's own graph pool and once as direct calls of the same functions, with
the same encoder frames. :func:`evaluate_sizes` judges what it returns."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

#: The geometry of the reference: the default one.
GEOMETRY = (70, 7, 7)
CUTS = 128
#: One first call, 12 continuing calls (the last three with a full window) and
#: a final call of half a chunk.
CALLS = 14
#: From this size up, one row each carries :data:`EDGE_ROWS`.
EDGE_SIZE = 8
EDGE_ROWS = ("silence", "clipped", "noise")
#: A smaller size is repeated with other cuts until it has run this many.
MIN_SPEECH = 4
#: The most streams whose token IDs may differ from the reference's: of all
#: speech streams, and of those of any one size.
MAX_DIFFERING = 0.05
MAX_DIFFERING_AT_SIZE = 0.25
#: The problems reported in full; the rest are counted.
MAX_PROBLEMS = 100


def call_samples(geometry: Any) -> list[int]:
    """The new samples of each of a stream's :data:`CALLS` calls."""
    chunk = geometry.chunk_samples
    return [geometry.first_call_samples, *[chunk] * (CALLS - 2), chunk // 2]


def _geometry() -> Any:
    from vllm_parakeet_unified.buffered import Geometry

    return Geometry(*GEOMETRY)


# --------------------------------------------------------------- the reference


def content_sha256(tensors: dict[str, Any]) -> str:
    """SHA-256 over each tensor's name, dtype, shape and bytes, by name."""
    digest = hashlib.sha256()
    for name in sorted(tensors):
        value = tensors[name].contiguous()
        digest.update(f"{name} {value.dtype} {tuple(value.shape)}\n".encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def reference_labels(core: Any, cuts: Any, batch: int = 8) -> list[list[int]]:
    """Each cut's token IDs from ``batched.stage`` and ``batched.commit``. From
    16 rows a CPU build of PyTorch may use NNPACK, which is slower here."""
    import torch

    from support.parakeet_graph_checks import _pools
    from vllm_parakeet_unified import batched

    geometry = _geometry()
    labels: list[list[int]] = [[] for _ in range(len(cuts))]
    for base in range(0, len(cuts), batch):
        rows = cuts[base : base + batch]
        count = len(rows)
        pools = _pools(core.cfg, count, torch.device("cpu"))
        start = 0
        for call, size in enumerate(call_samples(geometry)):
            samples = torch.zeros(count, geometry.first_call_samples)
            samples[:, :size] = rows[:, start : start + size]
            start += size
            staged = batched.stage(
                core,
                geometry,
                pools,
                torch.arange(count),
                samples,
                torch.full((count,), size),
                torch.full((count,), call == CALLS - 1),
            )
            if staged.status.any():
                raise RuntimeError(f"call {call}: status {staged.status.tolist()}")
            batched.commit(pools, staged)
            for row in range(count):
                emitted = staged.labels[row, : int(staged.num_labels[row])]
                labels[base + row].extend(emitted.tolist())
    return labels


def write_reference(
    core: Any, audio: Any, out: str | Path, *, sources: Any, cuts: int = CUTS
) -> str:
    """Write ``cuts`` pieces of ``audio`` (int16, 16 kHz) at even offsets and
    their token IDs from ``core`` to ``out``; return the content's SHA-256."""
    import torch
    from safetensors.torch import save_file

    length = sum(call_samples(_geometry()))
    last = int(audio.numel()) - length
    if last < cuts - 1:
        raise ValueError(f"{audio.numel()} samples are too few for {cuts} cuts")
    offsets = torch.tensor([i * last // max(cuts - 1, 1) for i in range(cuts)])
    pieces = torch.stack([audio[o : o + length] for o in offsets.tolist()])
    labels = reference_labels(core, pieces.to(torch.float32) / 32768)
    empty = [i for i, ids in enumerate(labels) if not ids]
    if empty:
        raise ValueError(f"no token IDs for the cuts {empty}: not speech?")
    tensors = {
        "audio": audio.contiguous(),
        "offsets": offsets,
        "counts": torch.tensor([len(ids) for ids in labels]),
        "labels": torch.tensor([i for ids in labels for i in ids], dtype=torch.int32),
    }
    digest = content_sha256(tensors)
    metadata = {
        "geometry": json.dumps(GEOMETRY),
        "calls": json.dumps(call_samples(_geometry())),
        "sources": json.dumps(sources),
        "content_sha256": digest,
    }
    save_file(tensors, str(out), metadata=metadata)
    return digest


def read_reference(path: str | Path) -> dict[str, Any]:
    """The cuts (float32), their token IDs and the metadata, after a check of
    the content's SHA-256, the geometry and the calls."""
    import torch
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        metadata = f.metadata()
        tensors = {name: f.get_tensor(name) for name in f.keys()}
    digest = content_sha256(tensors)
    if digest != metadata["content_sha256"]:
        raise ValueError(f"{path}: content {digest}, not {metadata['content_sha256']}")
    calls = call_samples(_geometry())
    if (json.loads(metadata["geometry"]), json.loads(metadata["calls"])) != (
        list(GEOMETRY),
        calls,
    ):
        raise ValueError(f"{path} was written for another geometry or other calls")
    length = sum(calls)
    cuts = torch.stack(
        [tensors["audio"][o : o + length] for o in tensors["offsets"].tolist()]
    )
    return {
        "cuts": cuts.to(torch.float32) / 32768,
        "labels": [
            ids.tolist() for ids in tensors["labels"].split(tensors["counts"].tolist())
        ],
        "sources": json.loads(metadata["sources"]),
        "content_sha256": digest,
    }


# ------------------------------------------------------------ the worker's check


def edge_audio(cuts: Any) -> dict[str, Any]:
    """The audio of the :data:`EDGE_ROWS`: zeros, a cut amplified until most
    of it clips, and noise over the full scale."""
    import torch

    noise = torch.rand(cuts.shape[1], generator=torch.Generator().manual_seed(0))
    return {
        "silence": torch.zeros_like(cuts[0]),
        "clipped": (cuts[0] * 50).clamp(-1, 1),
        "noise": noise * 2 - 1,
    }


def plan_runs(sizes: tuple[int, ...], cuts: int) -> list[tuple[int, list[int], int]]:
    """``(size, cut indexes, edge rows)`` for each run. The cuts advance from
    run to run, so that a small size is repeated with other cuts."""
    runs = []
    cursor = 0
    for size in sizes:
        edge = len(EDGE_ROWS) if size >= EDGE_SIZE else 0
        speech = size - edge
        if speech > cuts:
            raise ValueError(f"size {size} needs {speech} cuts, not {cuts}")
        for _ in range(-(-MIN_SPEECH // speech)):
            runs.append((size, [(cursor + i) % cuts for i in range(speech)], edge))
            cursor += speech
    return runs


def _rows(tensor: Any, wanted: Any) -> list[int]:
    """The first-dimension indexes where the bool ``wanted`` holds anywhere."""
    return wanted.reshape(tensor.shape[0], -1).any(dim=1).nonzero().flatten().tolist()


def _different_rows(a: Any, b: Any) -> list[int]:
    """The rows whose bits differ."""
    import torch

    if a.numel() == 0:
        return []
    bits = [x.contiguous().view(x.shape[0], -1).view(torch.uint8) for x in (a, b)]
    return _rows(a, bits[0] != bits[1])


def size_check(model: Any, reference: dict[str, Any]) -> dict[str, Any]:
    """The check on the worker. Returns ``problems`` (each names the size, the
    call, the field and the rows), ``runs`` (each speech stream's token IDs
    against the reference), and the runner's numerics. Every scratch cell and
    buffer is released before it returns."""
    import torch

    # inference mode: the serving frames were compiled in it (``replay_check``)
    with torch.inference_mode():
        return _size_check(model, reference)


def _size_check(model: Any, reference: dict[str, Any]) -> dict[str, Any]:
    import torch
    from vllm_nemotron_asr_streaming.nemotron_asr.label_values import (
        TOKEN_VALUE_NAMES,
    )

    from support import parakeet_graph_checks as checks
    from support import parakeet_graph_rig as R
    from vllm_parakeet_unified import graphs

    g = model._graphs
    if not g.graphed or g._cells_capture != graphs.SERVING_CAPTURE:
        raise RuntimeError("the serving graphs are not captured on this worker")
    index = [geometry.as_context() for geometry in g.geometries].index(GEOMETRY)
    if index not in g.captured:
        raise RuntimeError(f"geometry {GEOMETRY} is not captured on this worker")
    device, dims = g.buf.device, g.dims
    problems: list[str] = []
    found = 0

    def report(text: str) -> None:
        nonlocal found
        found += 1
        if len(problems) < MAX_PROBLEMS:
            problems.append(text)

    cuts, calls = reference["cuts"], call_samples(g.geometries[index])
    edge = edge_audio(cuts)
    runs = []
    sides: list[tuple[Any, dict[str, Any]]] = []
    try:
        pools = [checks._pools(model.core.cfg, dims.rows + 2, device) for _ in range(3)]
        blank = {name: pool.clone() for name, pool in pools[0].items()}
        for pool in pools:
            graphs.warm_scatters(pool)
        stream = torch.cuda.Stream(device) if device.type == "cuda" else None
        # the direct side's "graph" is the function itself
        for driver, pool in (
            (graphs.StandInGraphDriver(), pools[0]),
            (checks.own_pool_driver(device), pools[1]),
        ):
            sg = checks.scratch_graphs(model, g.arm, (index,), driver, True)
            sides.append((sg, pool))
            checks.record_cells(sg, index, pool, pools[2], stream)
        (direct, direct_pools), (replayed, replayed_pools) = sides
        for number, (size, chosen, edges) in enumerate(plan_runs(g.sizes, len(cuts))):
            names = [f"cut {i}" for i in chosen] + list(EDGE_ROWS[:edges])
            audio = [cuts[i] for i in chosen] + [edge[n] for n in EDGE_ROWS[:edges]]
            for _, pool in sides:
                for name, value in pool.items():
                    value.copy_(blank[name])
            tokens: list[list[int]] = [[] for _ in names]
            start = 0
            for call, count in enumerate(calls):
                rows = [
                    R.Row(
                        f"run{number}-row{i}",
                        i + 1,
                        index,
                        wave[start : start + count].clone(),
                        final=call == len(calls) - 1,
                        opt=True,
                    )
                    for i, wave in enumerate(audio)
                ]
                start += count
                rings = []
                for sg, pool in sides:
                    ring = checks._ring_slot(
                        dims.rows, dims.bound, len(TOKEN_VALUE_NAMES), device, call % 2
                    )
                    checks._run(sg, pool, ring, rows, device)
                    rings.append(ring)
                where = f"size {size}, call {call}"
                record = replayed.dispatch[-1]
                shape = [
                    [x["geometry"], x["rows"], x["size"], x["replayed"]]
                    for x in record["groups"]
                ]
                if shape != [[index, size, size, True]] or (
                    record["commit"],
                    record["commit_replayed"],
                ) != (size, True):
                    report(f"{where}: replayed {record}")
                for row, status in enumerate(rings[1].status[:size].tolist()):
                    if status:
                        report(f"{where}, {names[row]}: status {status}")
                for field in STAGED_FIELDS:
                    pair = [getattr(sg.buf, field) for sg, _ in sides]
                    _compare(report, f"{where}, staged {field}", *pair)
                for field in ("labels", "values", "num_sampled", "failed", "status"):
                    pair = [getattr(ring, field) for ring in rings]
                    _compare(report, f"{where}, output {field}", *pair)
                for name in blank:
                    pair = [direct_pools[name], replayed_pools[name]]
                    _compare(report, f"{where}, page {name}", *pair)
                counts = rings[1].num_sampled[:size].tolist()
                emitted = rings[1].labels[:size].tolist()
                for row, (ids, many) in enumerate(zip(emitted, counts)):
                    tokens[row].extend(ids[:many])
            want = [reference["labels"][i] for i in chosen]
            runs.append(
                {
                    "size": size,
                    "speech": len(chosen),
                    "steps": len(calls),
                    "labels": sum(len(ids) for ids in want),
                    "differing": [
                        {"cut": i, "want": w, "got": t}
                        for i, w, t in zip(chosen, want, tokens)
                        if w != t
                    ],
                }
            )
    finally:
        for sg, _ in sides:
            sg.shutdown()
        checks._sync(device)
    return {
        "problems": problems,
        "problem_count": found,
        "sizes": list(g.sizes),
        "runs": runs,
        "arm": g.arm,
        "numerics": g.numerics_report(),
        "reference_sha256": reference["content_sha256"],
    }


#: The workspace a group cell stages and a commit cell reads.
STAGED_FIELDS = (
    "live slot window counters stamp h c last_label labels num_labels "
    "confidence frames status"
).split()


def _compare(report: Any, name: str, direct: Any, replayed: Any) -> None:
    """Report the rows that are not finite and those whose bits differ (row
    ``i`` of a page tensor is the page of row ``i - 1``)."""
    import torch

    if replayed.dtype.is_floating_point:
        bad = _rows(replayed, ~torch.isfinite(replayed))
        if bad:
            report(f"{name}: not finite in rows {bad}")
    rows = _different_rows(direct, replayed)
    if rows:
        report(f"{name}: the replay differs from the direct call in rows {rows}")


# ------------------------------------------------------------- the host's verdict


def evaluate_sizes(result: dict[str, Any], sizes: tuple[int, ...]) -> list[str]:
    """What fails in :func:`size_check`'s result, or ``[]``. ``sizes`` are the
    capture sizes the configuration implies."""
    problems = list(result["problems"])
    if result["problem_count"] > len(problems):
        problems.append(f"{result['problem_count']} problems in all")
    if result["sizes"] != list(sizes):
        problems.append(f"sizes {result['sizes']}, not {list(sizes)}")
    total = differing = 0
    for size in sizes:
        runs = [run for run in result["runs"] if run["size"] == size]
        speech = sum(run["speech"] for run in runs)
        wrong = sum(len(run["differing"]) for run in runs)
        total += speech
        differing += wrong
        if speech < MIN_SPEECH or any(run["steps"] != CALLS for run in runs):
            problems.append(f"size {size}: {speech} speech streams ran")
        elif not all(run["labels"] for run in runs):
            problems.append(f"size {size}: a run's reference has no token IDs")
        elif wrong > MAX_DIFFERING_AT_SIZE * speech:
            problems.append(f"size {size}: {wrong} of {speech} streams differ")
    if differing > MAX_DIFFERING * total:
        problems.append(f"{differing} of {total} speech streams differ")
    return problems


def summary(result: dict[str, Any]) -> dict[str, list[int]]:
    """Per size: the speech streams that differ, and those that ran."""
    out: dict[str, list[int]] = {}
    for run in result["runs"]:
        counts = out.setdefault(str(run["size"]), [0, 0])
        counts[0] += len(run["differing"])
        counts[1] += run["speech"]
    return out
