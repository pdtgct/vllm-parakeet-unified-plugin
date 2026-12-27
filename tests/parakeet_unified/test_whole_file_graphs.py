# SPDX-License-Identifier: Apache-2.0
"""The whole-file model's compiled encoders and decoder graph on the CPU
(OR-21): what compiles, that serving compiles nothing more, and the order and
result of the capture. ``test_whole_file_gpu`` runs the same with Inductor and
CUDA graphs."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from parakeet_unified.test_buffered_units import _model  # noqa: E402

from vllm_parakeet_unified import graphs as live  # noqa: E402
from vllm_parakeet_unified import whole_file as F  # noqa: E402
from vllm_parakeet_unified import whole_file_config as W  # noqa: E402
from vllm_parakeet_unified import whole_file_graphs as G  # noqa: E402
from vllm_parakeet_unified.compiled_encoder import (  # noqa: E402
    RecompilationError,
)

CPU = torch.device("cpu")
SAMPLES = [16_000, 40_000, 5_000, 12_000, 161_120]


@pytest.fixture(scope="module")
def core():
    core = _model()
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        core.joint.joint_net[-1].weight.mul_(3.0)
        core.joint.enc.weight.mul_(20.0)
        core.joint.enc.bias.normal_(generator=generator)
    return core


def _graphs(core, **kwargs):
    values = dict(rows=8, frames=2_000, labels=3_000, arm=G.ARM_EAGER)
    return G.WholeFileGraphs(core, **{**values, **kwargs})


def _audios():
    generator = torch.Generator().manual_seed(4)
    return [torch.randn(n, generator=generator) * 0.1 for n in SAMPLES]


def _serve(graphs, audios, first=None):
    encoded = F.encode_files(graphs.core, audios, encoder_for=graphs.encoder_for)
    frames, offsets = F.pack(encoded)
    lengths = [W.valid_frames(int(a.shape[0])) for a in audios]
    first = None if first is None else torch.tensor(first)
    decoder = graphs.decode(frames, torch.tensor(offsets), torch.tensor(lengths), first)
    counts = decoder.count.tolist()
    return encoded, [
        decoder.labels[i, : counts[i]].tolist() for i in range(len(audios))
    ]


# ---------------------------------------------------------------- compiler


def test_each_length_compiles_its_frames_and_serving_compiles_none(core, monkeypatch):
    """Shorter lengths only: the tracer's work does not grow with the length,
    but the CPU's does."""
    buckets = W.BUCKETS[:2]
    monkeypatch.setattr(G, "BUCKETS", buckets)
    compiled = _graphs(core, arm=G.ARM_COMPILED, backend="eager")
    compiled.allocate(CPU)
    assert compiled.compile_seconds > 0
    assert {b: e.frames for b, e in compiled._encoders.items()} == {
        b: ["singleton", "dynamic"] for b in buckets
    }
    plain = _graphs(core, arm=None)
    plain.allocate(CPU)
    assert plain.encoder_for(buckets[0]) is core.encoder
    audios = _audios()
    for grad_mode in (contextlib.nullcontext, torch.no_grad, torch.inference_mode):
        for files in (audios, audios[:1], audios[3:]):
            with grad_mode():
                got, want = (
                    F.encode_files(core, files, encoder_for=graphs.encoder_for)
                    for graphs in (compiled, plain)
                )
            for a, b in zip(got, want, strict=True):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    assert [e.frames for e in compiled._encoders.values()] == [
        ["singleton", "dynamic"]
    ] * 2


def test_the_longest_length_compiles_one_frame(core, monkeypatch):
    monkeypatch.setattr(G, "BUCKETS", W.BUCKETS[:1])
    monkeypatch.setattr(G, "max_batch_rows", lambda bucket, rows: 1)
    compiled = _graphs(core, arm=G.ARM_COMPILED, backend="eager")
    compiled.allocate(CPU)
    (encoder,) = compiled._encoders.values()
    assert encoder.frames == ["singleton"]
    with pytest.raises(RecompilationError, match="exceed"):
        encoder(torch.zeros(2, core.cfg.n_mels, 8), torch.tensor([8, 8]))


def test_the_number_of_compiled_frames():
    """At the documented settings: two frames for six lengths, one for 600 s."""
    frames = [1 + (W.max_batch_rows(b, 66) >= 2) for b in W.BUCKETS]
    assert frames == [2, 2, 2, 2, 2, 2, 1]


# ----------------------------------------------------------------- capture


def test_a_captured_decoder_gives_the_eager_labels(core):
    captured, plain = _graphs(core), _graphs(core, arm=None)
    for graphs in (captured, plain):
        graphs.allocate(CPU)
    captured.capture(None, None, profile_only=True)
    captured.release_profiling()
    captured.capture(None, None, profile_only=False)
    captured.verify()
    audios = _audios()
    labels = _serve(plain, audios)[1]
    assert any(labels)
    # A step leaves nothing for the next: fewer files, then all again.
    assert _serve(captured, audios)[1] == labels
    assert _serve(captured, audios[2:4])[1] == labels[2:4]
    assert _serve(captured, audios)[1] == labels
    # The same graph drops the labels before a row's first frame.
    first = [0, 9, 0, 2, 60]
    cut = _serve(captured, audios, first)[1]
    assert cut == _serve(plain, audios, first)[1]
    assert [cut[0], cut[2]] == [labels[0], labels[2]]
    assert all(len(cut[i]) < len(labels[i]) for i in (1, 3, 4))
    assert _serve(captured, audios)[1] == labels


def test_the_capture_order_is_checked(core):
    graphs = _graphs(core)
    with pytest.raises(RuntimeError, match="not allocated"):
        graphs.capture(None, None, profile_only=True)
    graphs.allocate(CPU)
    with pytest.raises(RuntimeError, match="not captured"):
        graphs.verify()
    graphs.capture(None, None, profile_only=True)
    with pytest.raises(RuntimeError, match="after a profiling capture"):
        graphs.capture(None, None, profile_only=False)
    graphs.release_profiling()
    graphs.capture(None, None, profile_only=False)
    graphs.release_profiling()
    graphs.verify()
    with pytest.raises(RuntimeError, match="after a serving capture"):
        graphs.capture(None, None, profile_only=False)
    graphs.shutdown()
    graphs.shutdown()
    eager = _graphs(core, arm=None)
    eager.allocate(CPU)
    eager.verify()
    with pytest.raises(RuntimeError, match="enforce-eager"):
        eager.capture(None, None, profile_only=True)


def test_a_failed_capture_keeps_no_graph(core, monkeypatch):
    graphs = _graphs(core)
    graphs.allocate(CPU)

    def fail(*args, **kwargs):
        raise RuntimeError("no memory")

    monkeypatch.setattr(graphs, "_validate", fail)
    with pytest.raises(RuntimeError, match="no memory"):
        graphs.capture(None, None, profile_only=False)
    assert graphs._graph is None
    with pytest.raises(RuntimeError, match="not captured"):
        graphs.verify()


class _LoopGraph:
    """Records a conditional WHILE node as PyTorch's CUDA graphs do."""

    current = None

    def __init__(self):
        self.calls = []

    @classmethod
    def get_currently_capturing_graph(cls):
        return cls.current

    def begin_capture_to_while_node(self, pred):
        self.calls.append(("begin", tuple(pred.shape), pred.dtype))

    def set_conditional_handle_for_current_node(self, pred):
        self.calls.append(("handle", tuple(pred.shape), pred.dtype))

    def end_capture_to_conditional_node(self):
        self.calls.append(("end",))


class _LoopDriver(live.CudaGraphDriver):
    graph_class = _LoopGraph

    def __init__(self, decoder):
        self.decoder = decoder
        self.replays = 0

    def capture(self, fn, *, stream, graph_pool, vllm_config):
        _LoopGraph.current = graph = self.graph_class()
        fn()
        _LoopGraph.current = None
        return graph

    def replay(self, graph):
        assert graph.calls, "an empty graph was replayed"
        self.replays += 1
        while bool(self.decoder().unfinished()):
            self.decoder().trip()


@pytest.mark.parametrize(
    ("dtype", "words"), [("float32", "allowed"), ("float16", "forbidden")]
)
def test_the_capture_logs_the_numerics(monkeypatch, dtype, words):
    """The end of the live mode's line, which a deployment's check can read."""
    lines = []
    monkeypatch.setattr(G.logger, "info", lambda text, *args: lines.append(text % args))
    # A stand-in: monkeypatch cannot restore PyTorch's own setting.
    flags = SimpleNamespace(allow_fp16_reduced_precision_reduction=True)
    monkeypatch.setattr(torch.backends.cuda, "matmul", flags)
    core = _model()
    core.encoder.to(getattr(torch, dtype))
    graphs = _graphs(core)
    graphs.allocate(CPU)
    graphs.capture(None, None, profile_only=False)
    (line,) = [line for line in lines if "serving capture of" in line]
    assert line.endswith(f"; encoder {dtype}, fp16 reductions {words}"), line


def test_a_failed_while_node_names_the_remedies(core, monkeypatch):
    """PyTorch has the node, and the driver refuses it."""

    class Refusing(_LoopGraph):
        def begin_capture_to_while_node(self, pred):
            raise RuntimeError("operation not supported")

    monkeypatch.setattr(torch.cuda, "CUDAGraph", Refusing)
    monkeypatch.setattr(_LoopDriver, "graph_class", Refusing)
    graphs = _graphs(core)
    graphs._driver = _LoopDriver(lambda: graphs.decoder)
    graphs.allocate(CPU)
    with pytest.raises(
        RuntimeError, match="operation not supported.*CUDA 12.4.*--enforce-eager"
    ):
        graphs.capture(None, None, profile_only=True)
    assert graphs._graph is None


def test_the_device_repeats_one_trip_where_it_can(core, monkeypatch):
    """One replay runs a step, without a host read between trips."""
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _LoopGraph)
    graphs = _graphs(core)
    graphs._driver = driver = _LoopDriver(lambda: graphs.decoder)
    graphs.allocate(CPU)
    graphs.capture(None, None, profile_only=False)
    assert graphs._graph.calls == [
        ("begin", (), torch.bool),
        ("handle", (), torch.bool),
        ("end",),
    ]
    plain = _graphs(core, arm=None)
    plain.allocate(CPU)
    audios = _audios()
    before = driver.replays
    assert _serve(graphs, audios)[1] == _serve(plain, audios)[1]
    assert driver.replays == before + 1
