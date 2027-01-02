# Parakeet Unified specs

Design: [high-level design](../../high-level-design.md). Prefix `OR`: each entry is an oracle, a check
with a stated reference and tolerance. Code and tests cite these IDs. Results are in
[evidence](../../evidence.md).

IDs with another prefix in this repository (for example `REG-ENG-005`, `TXG-MEM-004`) name specs of the
[Nemotron streaming plugin](https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin/tree/main/docs/intent).
`OR-13` is not used here.

## Reference

NeMo at `fa60262c18fc7a41f70626ddc7c88ab05da1c644`, checkpoint `nvidia/parakeet-unified-en-0.6b` at
revision `fe53cd88` (SHA-256 `ec23ed9150c8fde49072c3e2d61678ab903dbcef389d658db833420cbc1da35b`), on
CPU at float32 and batch size 1, with `greedy_batch` decoding, `loop_labels` true and `max_symbols`
10. Buffered references use a fresh model for each geometry. `tests/parakeet_unified/make_nemo_reference.py`
and `make_nemo_buffered_reference.py` write the references.

## Numerics against NeMo (CPU)

| ID | Check | Pass |
| --- | --- | --- |
| OR-1 | Offline encoder output, valid frames | maximum absolute difference ≤ 1e-4 on clips up to 20 s; relative L2 ≤ 1e-5 on longer clips |
| OR-2 | Offline token IDs | identical |
| OR-3 | Buffered token IDs and each call's samples, lengths and labels at `(70, 7, 7)` | identical |
| OR-4 | OR-3 at `(70, 1, 7)`, `(70, 2, 7)`, `(70, 13, 7)`, `(70, 13, 13)` and `(70, 2, 2)` | identical |
| OR-4b | Trace of NeMo at `(70, 2, 0)`: the frames trimmed and decoded per call, and both context counters | recorded; not a pass condition |
| OR-5 | Decoder state and joint projection after each call, rebuilt from the page by consuming its last label | maximum absolute difference ≤ 1e-5; last label identical |
| OR-6 | Page size | 501,824 bytes; 440,384 for a page sized for `(70, 7, 7)` alone |
| OR-7 | OR-3 and OR-4 on edge audio: shorter than `C + R`, not a multiple of 1,280 samples, ending on a call boundary, 10 s of silence, clipped at full scale | identical |
| OR-7b | A live stream that ends on a call boundary: its empty final call decodes exactly `R` frames, and its tokens equal NeMo's file framing | exact |
| OR-7c | The most labels a call can emit, at `(70, 13, 13)`, through the call, the step's output and the sampler | 270 labels and one control token, none lost |

## Serving (CPU, on the core build)

| ID | Check | Pass |
| --- | --- | --- |
| OR-8 | Interleaved streams, including two geometries in one step, against each stream alone, with one and with two steps in flight | identical tokens |
| OR-10 | Conversion: every tensor, the filterbank and the window equal the archive's; every label ID but 0 and every reference token sequence decode as the SentencePiece model decodes them; another archive is refused | exact |
| OR-11 | A converted model served one stream at a time against `buffered_call` and the NeMo references; the session and `transcribe_file` paths; each word's time and confidence | identical tokens and label frames |
| OR-12 | Failures: each host check, each device check, an exception between two groups | the stream fails alone; its page is unchanged or carries only the failure flag; other streams' tokens are unchanged |
| OR-14 | The batched call against the single-stream `buffered_call`, for every row and call, at all 24 geometries | labels, counters, window, geometry and flags identical; decoder state within 1e-5 |

ID 0 is SentencePiece's unknown piece. SentencePiece renders it as ` ⁇ `; the converted tokenizer
marks it special, so core's detokenizer drops it.

## CUDA graphs

| ID | Check | Where | Pass |
| --- | --- | --- | --- |
| OR-9a | The group and commit functions, with padded rows, against the reference batched call | CPU | live rows equal; padded rows and block 0 write nothing |
| OR-9b | The graphed configuration: what the runner accepts and refuses, buffer sizes, capture order, graph-memory accounting; streams through a stand-in graph driver | CPU | as the design states; identical tokens |
| OR-9c | `compiled-graphed` and `eager-graphed` engines against the references: capture sizes above the group's row count, an uncaptured geometry, and a stream that changes geometry on its second call while its third is already launched | GPU | identical tokens for each stream with a reference; the uncaptured geometry's stream, which has none, ends normally; the changed stream fails on both calls and disturbs no other; block 0 unchanged |
| OR-9d | Replay against eager execution on scratch pools | GPU | integers identical; floats bit-identical for `eager-graphed`, within 1e-4 for `compiled-graphed` |
| OR-9e | Graph memory where core estimates it | GPU | margin charged; what the profiling capture kept after its release plus the serving capture is within the profiling total, and with the step peaks within core's budget |
| OR-9f | A start at more rows than an earlier server on the same compile cache | CPU at 4 then 128 rows; GPU the same, with the engine | both start; the compiled encoder equals the uncompiled one within 1e-4 on the CPU; on the GPU, identical tokens for each stream with a reference |
| OR-17 | The float16 encoder at every captured size of a 128-row engine. At size `n`, `n` streams start together and make 14 calls each; from size 8 up one row each is silent, clipped and full-scale noise. Below size 4 the size is repeated with other speech until four speech streams have run | GPU; on a CPU with a small model and a stand-in graph driver | at every step the replayed size is `n`, every row's status is 0, every staged value is finite, and the replay equals the direct call of the same functions bit for bit in every staged field, output and page. Token IDs against the float32 batched call on a CPU: at most 5% of all speech streams differ, and at most a quarter of those of any one size |

## Whole files

| ID | Check | Where | Pass |
| --- | --- | --- | --- |
| OR-18 | Frame counts, buckets and batch limits; every setting that the architecture refuses; both architectures registered | CPU | as the design states |
| OR-19 | Files of mixed lengths, encoded and decoded in one step, against NeMo's offline token IDs; on a small model, the decoder against the single-row decoder, and the encoder at four padded lengths; on the checkpoint, OR-23's encoder bounds | CPU | labels are identical; encoder output is equal to 1e-5 (absolute) or 1e-4 (relative); padding and batching stay below a fifth of each bound, and a mask one frame too long is above twice the bound |
| OR-20 | Core's engine over a small model: more files than slots, one and two steps in flight, an abort at each stage, a failed file, identical files, the width of the returned rows, the page, the profile's batches, and the private names of the pinned plugin | CPU | each file's labels equal those of the file alone; every slot is free afterwards |
| OR-21 | Encoder compilation for each bucket, and the decoder's captured graph through a stand-in driver | CPU | each frame compiles once and serving compiles none; labels equal the eager ones; a driver that refuses the loop gives an error with the remedies |
| OR-22 | Core's API server with the frontend: the start, core's route, `Recognize` and the frontend's file route, and the documented command | CPU, small model | the three texts equal the file's own; live streams and unsupported options are refused, and files are still served; when the engine has exited, a file that waits for it and a later one get 503 or `UNAVAILABLE` |
| OR-23 | Three engines of 66 rows (`--enforce-eager`, the default, and the default with the float16 encoder): the clips of the NeMo references, and files of 7.44, 18, 30, 54.4, 120, 300 and 600 s. The test fixes the steps. They include the batch with the most padded frames (65 files of 30 s), four files of 300 s in one batch and three files of 600 s in one step, and most lengths also run alone. One step holds a file of 120 s as one request and as two windows | GPU; the gates themselves also on the CPU, each with a defect that it must find | at float32, the clips' token IDs equal NeMo's; no file loses its transcript; a compiled engine differs from the eager one by at most 2 labels in 1,000 overall. One file differs by at most 2 labels, plus 2 for each 500, from the eager engine, from the same audio in another batch, and, for a 300 s and a 600 s file, from the offline model's transcript of the file alone. With the float16 encoder these allowances, and that of the two windows, count words without capitals and punctuation marks, because one near tie can change the marks of a long stretch. Such a file may have one changed label more for each four words, and no two marks in a row that the reference does not have. At each length, one file's encoder output in the largest batch, alone, and from the eager encoder without padding agrees: the relative L2 difference of the worst frame is at most 1e-3 at float32, and at float16 that of the last frame is at most 2e-2 and that of the worst frame at most 0.3; the two windows together equal the one request, within the same allowance; each step's captured decoder equals the eager decoder bit for bit on the same encoder output, with the device's loop on PyTorch 2.14 and later and with the graph of 32 trips; each frame compiled once; each step's peak memory is at most what core charged at the start, and memory taken outside PyTorch after the start is at most 256 MiB |
| OR-24 | Files longer than 600 s: the windows over many lengths; the decoder with a first kept frame, alone, in the captured graph and in one step with ordinary files; the session over a stand-in engine on a clock of its own and over core's engine with fewer slots than windows; the frontend's file route; a 660 s file on the checkpoint | CPU | the windows keep each frame once; a window's labels equal those of the greedy decoder at its kept frames, and an ordinary file's labels do not change; windows enter the engine in two groups of 8 while the server has only long files, and otherwise in one group of 4 at a time, 0.3 s apart; at most 16 windows are in the engine; files take turns across the groups; every failure, deadline, cancellation and teardown gives an error, aborts each unfinished request and frees its group once the aborts are submitted; a file that is refused while the engine shuts down gets 503 or `UNAVAILABLE`; an abort that fails is reported once and stops further windows; the peak memory for 8 hours is within one window's audio of that for 1 hour; the 660 s transcript equals that of the same windows encoded and decoded one at a time |

## Installed engine

| ID | Check | Where | Pass |
| --- | --- | --- | --- |
| OR-15 | One `--enforce-eager` engine: three clips together at two geometries, each alone, and one on core's realtime path | GPU | token IDs equal the references; realtime text equals their decoded text |
| OR-16 | The profiling call runs the widest call at `--max-num-seqs` rows | CPU for the shape, GPU for the peak | its peak memory is at least that of every serving step |
