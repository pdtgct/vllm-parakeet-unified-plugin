# Evidence

Nine records were measured on this package: the [installed package on an A40](#the-installed-package-on-an-a40),
the [graph memory and start checks](#graph-memory-and-row-limits-on-an-a40), the
[latency and capacity measurement](#latency-and-capacity-on-an-a40), the
[float16 encoder](#the-float16-encoder-on-an-a40), [whole files](#whole-files-on-an-a40) with the live server, the [whole-file mode](#the-whole-file-mode-on-an-a40),
[files above vLLM's limits](#files-above-vllms-limits-on-an-a40), the [quick start](#the-quick-start-on-an-a40) and the [session conformance check](#session-conformance-on-cpu). Every other record was measured before
this package was split from the
[Nemotron streaming plugin](https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin), where the
code was the subpackage `vllm_nemotron_asr_streaming/parakeet_unified/`. Commits named in those
records are that repository's. The split changed imports, registration names and the path that selects the session factory
and the graphs; it did not change the numerical modules or the graph code.

The A40 results from before the split are published in the descriptions of that repository's pull requests:
[31](https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin/pull/31) for eager serving at
`3130eef3` and [32](https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin/pull/32) for the CUDA
graphs at `271ab0b0`. The run logs are not public.

The check IDs are defined in the
[specs](intent/parakeet-unified/parakeet-unified-specs.md).

| Checks | Device | Code |
| --- | --- | --- |
| [Offline numerics against NeMo](#offline-numerics-against-nemo): OR-1, OR-2 | CPU | branch merged as `e007a5b` |
| [Buffered streaming against NeMo](#buffered-streaming-against-nemo): OR-3 to OR-7b | CPU | branch merged as `d98ff81` |
| [Eager serving](#eager-serving-on-an-a40): OR-15, OR-16 | A40 | `3130eef3` |
| [CUDA graphs](#cuda-graphs-on-an-a40): OR-9c, OR-9d, OR-9e | A40 | `271ab0b0` |
| [The installed package](#the-installed-package-on-an-a40): the GPU tests, registration and served routes | A40 | this repository, `ad18cf7`; v0.1.0rc1 has the same package code except for the Nemotron pin |
| [Graph memory and row limits](#graph-memory-and-row-limits-on-an-a40): OR-9e, OR-9f | A40 | this repository, `a162f51` and `2cabde8` |
| [Latency and capacity](#latency-and-capacity-on-an-a40) | A40 | this repository, `2cabde8` |
| [The float16 encoder](#the-float16-encoder-on-an-a40): OR-17, accuracy, latency and capacity | A40 | this repository, `f08190d` |
| [Whole files](#whole-files-on-an-a40) with the live server: speed and accuracy | A40 | this repository, `34f558e` (v0.1.0rc2) |
| [The whole-file mode](#the-whole-file-mode-on-an-a40): OR-23, speed and accuracy | A40 | this repository, `abdbdc9`; v0.1.0rc3 has the same package code |
| [Files above vLLM's limits](#files-above-vllms-limits-on-an-a40): accuracy, speed, memory and the wait of short files | A40 | this repository, `5822c80`, and `65bf397` for the GPU tests; v0.1.0rc4 has the package code of `5822c80` |
| [The quick start](#the-quick-start-on-an-a40): its commands as written, and the GPU tests | A40 | this repository, `d15d14c`, which is v0.1.0rc5 |
| [A failed or stopping engine](#a-failed-or-stopping-engine-on-an-a40): what clients get | A40 | this repository, `d15d14c`, which is v0.1.0rc5 |

The speech clips are utterances of [LibriSpeech](https://www.openslr.org/12) test-clean (CC BY 4.0). The references come from NeMo
`fa60262c18` and checkpoint `nvidia/parakeet-unified-en-0.6b` revision `fe53cd88` (SHA-256
`ec23ed91…1da35b`), on CPU at float32 and batch size 1, with `greedy_batch` decoding, `loop_labels`
and `max_symbols` 10.

## Offline numerics against NeMo

- Clips: 22 utterances, 20 up to 20 s and 2 longer.
- Command: `tests/parakeet_unified` with `PARAKEET_UNIFIED_CKPT`, `_CLIPS` and `_REF` set; the
  references are from `tests/parakeet_unified/make_nemo_reference.py`.
- Result: 71 passed. The normalized features are bit-equal on every clip. The encoder's valid frames
  differ by at most 4.35e-6 (absolute) and 6.93e-7 (relative L2). Token IDs are identical on all 22
  clips.

## Buffered streaming against NeMo

- Reference: NeMo's buffered RNN-T streaming loop at batch size 1 with the attention context set to
  `[L, C, R]` and a fresh model for each geometry.
- Clips: the 22 offline clips and 6 edge clips: 1.0 s and 0.3 s (shorter than `C + R`), a length that
  is not a multiple of 1,280 samples, a file that ends on a call boundary, 10 s of silence, and
  clipped full-scale audio.
- Geometries: `(70, 7, 7)`, `(70, 1, 7)`, `(70, 2, 7)`, `(70, 13, 7)`, `(70, 13, 13)` and
  `(70, 2, 2)`. The other 18 admitted geometries have no NeMo reference; OR-14 compares the batched
  call with the single-stream call at all 24.
- Command: `tests/parakeet_unified` with `PARAKEET_UNIFIED_BUFFERED` naming both clip sets and their
  references from `tests/parakeet_unified/make_nemo_buffered_reference.py`.
- Result: 266 passed, 168 of them clip and geometry cases. Token IDs are identical in all 168, and so
  are each call's samples, encoder length, trimmed and decoded frames, and labels. The decoder state
  and joint projection rebuilt from the page differ from NeMo's by at most 2.86e-6. A live stream that
  ends on a call boundary drains its right context in one empty final call, and its tokens equal
  NeMo's file framing on that clip.

### Zero right context

The plugin refuses `R = 0`. NeMo's trace at `(70, 2, 0)` on all 28 clips shows why:

- On every non-final call (1,379 calls), the scalar counter keeps the newest chunk as right context,
  while the per-stream counter moves it into the chunk.
- The trim follows the scalar counter, and the decoded length follows the per-stream one. The first
  chunk is decoded twice, and each later non-final call decodes the chunk before the newest.
- The final call overlaps the previous decode by one frame (16 clips), two frames (1 clip) or none (11
  clips). The last two encoder frames are never decoded.

## Eager serving on an A40

One functional run on 2026-12-25 of `tests/parakeet_unified/test_serving_gpu.py` at `3130eef3`.

- Core `pdtgct/vllm` at `fab1cba836`, torch 2.14.0+cu132, one NVIDIA A40, driver 595.112.13.
- One `AsyncLLM` engine: `--enforce-eager`, asynchronous scheduling, float32, `max_num_seqs` 4,
  `NVIDIA_TF32_OVERRIDE=0`.
- Three clips with references at `(70, 7, 7)` and `(70, 13, 13)`: together, each alone at both
  geometries, four full-window streams at once, and one clip on core's realtime path. The realtime
  test uses core's realtime serving code in process, not a WebSocket.
- Result: passed. The 13 streams with a reference (the clips together, alone, and four at once at
  `(70, 13, 13)`) have the reference's token IDs for every call. The realtime stream's token IDs equal
  the reference's, and its text equals their decoded text. The four memory streams, also at `(70, 13, 13)`,
  repeat a clip eight times and have no reference: the test checks that every call and the stream end with `stop`,
  and uses them for the memory check. Of 59 recorded steps, 2 held rows of both geometries and 11 held 4 full-window
  rows at `(70, 13, 13)`. The profiling call peaked at 200.7 MiB and the largest step at 198.7 MiB.

## CUDA graphs on an A40

One functional run on 2026-12-26 (UTC) of `tests/parakeet_unified/test_graphs_gpu.py` and
`test_serving_gpu.py` at `271ab0b0`, with the core, GPU model, driver and clips of the eager run.

- Three engines captured `(70, 7, 7)`, `(70, 13, 13)` and `(70, 7, 13)` at capture sizes 1, 2 and 4:
  12 cells with the 3 commit cells.
- Result: 4 passed, none skipped.
- **OR-9c.** In `compiled-graphed` and in `eager-graphed`, every stream with a reference has the
  reference's token IDs: per call for the file streams, in total for the realtime stream. The four
  memory streams and the stream at the uncaptured `(70, 1, 1)` have no reference; the test checks
  that they end with `stop`. Each engine ran 109 steps with no eager step at a captured geometry. The
  stream at `(70, 1, 1)` ran 40 group calls eagerly. The stream that changed geometry failed on its
  second call with the geometry status and on its third, already launched, with the stream-failed
  status. Block 0 of all six pools was unchanged.
- **OR-9d.** Over five replay steps the largest floating-point difference was 0.0 for `eager-graphed`
  and 4.8e-7 for `compiled-graphed`. Integer values were identical.
- **OR-9e.** On an engine where core estimates graph memory, the profiling capture measured 1,210 MiB
  for the 12 cells, plus a 64 MiB margin; core's estimate was the same 1,274 MiB, and its budget
  covered the captures and the step peaks. The workspace is 4.4 MiB.

The graph-memory readings depend on what the process captured before. Each is the fall in free device
memory during a capture:

| Reading, 12 cells, `compiled-graphed` | Measured |
| --- | --- |
| Profiling capture, the first capture in its process | 1,210 MiB |
| Serving capture, the first capture in its process (an engine with no profiling capture) | 1,210 MiB |
| Serving capture after a profiling capture in the same process | 280 MiB |

The third reading leaves out memory the process already holds from the profiling capture, so it is not
what the serving graphs need. A later run on this package measured that memory: after the profiling
graphs were released, 930 MiB stayed allocated outside PyTorch's allocator, and the serving capture
added nothing outside it. The first capture step leaves it, eager warm-ups included; the run did not
separate the graphs' share from the warm-ups'. NVIDIA [describes](https://forums.developer.nvidia.com/t/cuda-graph-memory-reservations/233369)
this behaviour for CUDA graphs: the memory of a destroyed graph stays allocated for reuse.

## The installed package on an A40

One functional run on 2026-12-26 (UTC) of this repository's `ad18cf7`, with the Nemotron plugin at `2336add`,
`vllm-riva-frontend` v0.5.0rc2 and vLLM core `fab1cba836`, on one A40 with driver 595.112.13. pip installed this
package from GitHub and resolved the Nemotron plugin through its pin. Both plugins and the frontend were imported from non-editable
installs, and vLLM core from the image's editable install. The run logs are not public.

v0.1.0rc1 differs from `ad18cf7` only in documentation and in the Nemotron pin, which moved from `2336add` to
v0.2.0rc4. The package code of those two Nemotron commits is identical.

- `test_graphs_gpu.py`: 3 passed. `test_serving_gpu.py`: 1 passed. `tests/registration`: 43 passed. None
  was skipped.
- The README's conversion and `vllm serve` commands, then three LibriSpeech clips of 23 words in total,
  each streamed at real-time pace, one at a time:

| `VLLM_PLUGINS` | Route | Word errors |
| --- | --- | --- |
| `parakeet_unified` | core's `/v1/realtime` | 1 of 23 |
| `parakeet_unified,riva_frontend` | core's `/v1/realtime` | 1 of 23 |
| `parakeet_unified,riva_frontend` | Riva `StreamingRecognize` over gRPC | 1 of 23 |

The error is the same on each route: "Hallo" for "Hello". This checks that the routes work. It is not an
accuracy measurement.

## Graph memory and row limits on an A40

Two runs on 2026-12-26 (UTC), each on its own A40, with vLLM core `fab1cba836` and the Nemotron plugin at
`a847dc1`. An independent probe read the device's free memory around each capture.

- **OR-9e**, at `a162f51`: `test_graphed_streams_with_measured_graph_memory` passed. For the 12 cells at up to 4
  rows, the plugin reported 975,175,680 bytes (930 MiB) kept after the profiling graphs were released and
  293,601,280 bytes (280 MiB) for the serving capture. The probe read the same numbers. Together they are
  1,210 MiB, what the profiling capture measured, and no warning was logged.
- **The same reading at 128 rows**, at `2cabde8`: a server with `--max-num-seqs 128` and
  `--no-enable-extensible-kv-cache` captured 38 cells at 19 capture sizes. The profiling capture measured
  5,818 MiB. 1,460 MiB of it stayed allocated and the serving capture took 4,358 MiB, 5,818 MiB together. The
  probe read the same bytes, and no warning was logged. With the extensible KV cache, the default, a server runs
  no profiling capture; its serving capture took the same 5,818 MiB.
- **OR-9f**, at `2cabde8`: `test_a_server_of_128_rows_starts_after_one_of_four` passed. An engine with
  `max_num_seqs` 4 and then one with 128 started on the same compile cache, and each stream with a reference had
  the reference's token IDs. At v0.1.0rc1's package code, a server with 128 rows, and one with 64, had failed to
  start after an engine with 4 rows.

## Latency and capacity on an A40

One run on 2026-12-26 (UTC) at `2cabde8`, on one A40 with driver 595.112.13, vLLM core `fab1cba836` and the
Nemotron plugin at `a847dc1`. The limits and the search were fixed before the run.

- **Server:** the README's command with `--max-num-seqs 128` and `--enable-logging-iteration-details`: float32,
  geometry `(70, 7, 7)`, compiled encoder, CUDA graphs and asynchronous scheduling.
- **Client:** a fixed number of concurrent streams over `/v1/realtime`, on the same host. Each stream sends one
  LibriSpeech test-clean utterance in 80 ms packets at real-time pace, and a new stream replaces each one that
  ends. The utterances average 7.5 to 8.2 s.
- **Final latency:** from the client's final commit, sent 80 ms after the last packet, to the final transcript. It
  is counted for each stream that started at least 15 s into a pass and sent its final commit at least 2 s before
  the pass's last stream started, however late its transcript arrived. The one-stream pass counts all 12 streams.
- **A count is within the limits** when 95% of the final latencies are at most 560 ms (one chunk) and 99% at most
  1,120 ms, every stream returns a transcript, no request is preempted, and the word error rate stays within 0.5
  points of the 64-stream pass's, which ran first.

| Streams | Server | Streams counted | Final latency p50, ms | p95 | p99 | Within the limits |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | first | 12 | 59 | 61 | 62 | not judged |
| 32 | first | 256 | 200 | 305 | 337 | yes |
| 40 | first | 331 | 301 | 434 | 503 | yes |
| 40 | second | 330 | 295 | 405 | 427 | yes |
| 48 | first | 404 | 362 | 629 | 758 | no |
| 64 | first | 549 | 636 | 867 | 981 | no |

- **Capacity:** 40 streams, the highest count within the limits in a bisection over multiples of 8, which tested 32,
  40, 48 and 64. A second, newly started server on the same GPU confirmed it.
- **Accuracy under load:** each utterance had the same transcript at every number of streams. The word error rate
  was 1.80% over the 768 utterances of the largest pass, with the LibriSpeech text normalization.
- **Step time:** the engine captures its graphs at fixed row counts and pads a step to the next one. On the first
  server the median logged step time was 51 ms at size 1, 162 ms at 16 and 336 ms at 40, about 41 + 7.4 × size ms.
  The logged time includes the host's gaps between steps.
- **Algorithmic latency** comes on top for text during a stream: the first call needs 1,120 ms of audio, and each
  later call waits for its 560 ms chunk and 560 ms of right context.

This is one GPU, one geometry and short read speech. It does not show how long a server sustains the load, or how
the Riva endpoints perform. The run logs are not public.

## The float16 encoder on an A40

One run on 2026-12-26 (UTC) at `f08190d`, on one A40, with the core build, Nemotron plugin, client, utterances and limits of
[the float32 measurement](#latency-and-capacity-on-an-a40). The accuracy limits and the order were fixed before the run.
The server's command adds `--hf-overrides '{"experimental_encoder_compute_dtype": "float16"}'`.

- **Every captured size (OR-17):** at each of the 19 sizes from 1 to 128 rows, that many streams of speech, silence, clipped
  audio and noise ran on one engine. No value that the step checks was non-finite, each replayed step equalled the direct call
  bit for bit, and the token IDs equalled a float32 reference in all 1,052 speech streams.
- **Accuracy:** against the float32 transcripts of 768 utterances, 766 were identical and two differed only in one punctuation mark. The
  word error rate was 1.80% for both. The paired difference was 0.00 points (95% interval 0.00 to 0.00).
- **Repeatability:** each utterance had the same transcript in every float16 pass that contained it, across seven passes
  on two servers.

A float32 server at the same commit ran first on the same GPU, as the comparison.

| Encoder | Streams | Server | Streams counted | Final latency p50, ms | p95 | p99 | Within the limits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| float32 | 40 | comparison | 331 | 283 | 422 | 510 | yes |
| float16 | 1 | first | 12 | 50 | 51 | 52 | not judged |
| float16 | 40 | second | 329 | 91 | 119 | 127 | yes |
| float16 | 64 | first | 536 | 109 | 145 | 162 | yes |
| float16 | 96 | first | 811 | 149 | 206 | 249 | yes |
| float16 | 112 | first | 948 | 160 | 262 | 294 | yes |
| float16 | 120 | first | 1,019 | 169 | 269 | 298 | yes |
| float16 | 120 | second | 1,020 | 175 | 279 | 305 | yes |

- **Capacity:** at least 120 streams. The search ended at 120, its highest count, so the limit was not found.
- **Step time:** a line through the median logged step times gives about 31 + 2.2 × size ms (sizes 1 to 56), against
  39 + 7.5 × size ms on the float32 server (sizes 1 to 24). Larger steps were too few to fit.
- **Memory:** the loaded model takes 1.17 GiB instead of 2.3, and the serving graphs keep 4.0 GiB instead of 5.7.

This is one GPU, one geometry and short read speech in English. Each count ran once per server, for about two minutes at
the highest counts, so it does not show how long a server sustains the load. Noisy, accented and long speech have not been compared. The
run logs are not public.

## Whole files on an A40

One run on 2026-12-26 (UTC) of v0.1.0rc2 with `vllm-riva-frontend` v0.5.0rc2 at float32, on one A40. With the live server, a whole file runs as a
stream without pacing, at the server's geometry `(70, 7, 7)`: the transcript is the streaming one, not that of the model's
offline mode. The client,
[asr-framework-benchmarking](https://github.com/pdtgct/asr-framework-benchmarking), kept a fixed number of requests in flight on
the same host. The frontend's `max_concurrent_files` was 64, `max_file_owners` 66 and `load_shed_max_sessions` 256; with the defaults it
runs four files at once and refuses this load. RTFx is the audio's duration divided by the elapsed time, over all requests of a
trial, and the table gives the mean over the trials.

| Audio | Files at once | Trials | RTFx | Time per file p50, s | p95 |
| --- | --- | --- | --- | --- | --- |
| One 54.4 s clip, repeated | 1 | 3 | 11.5 | 4.7 | 4.7 |
| The same | 4 | 3 | 32.0 | 6.8 | 6.8 |
| The same | 32 | 3 | 62.7 | 27.6 | 28.0 |
| The same | 64 | 2 | 69.2 | 50.1 | 50.8 |
| 300 s files | 8 | 2 | 43.3 | 55.4 | 55.8 |
| LibriSpeech test-clean, 2,620 files | 32 | 1 | 56.4 | 3.3 | 8.5 |

- These figures are for `Recognize`. The frontend's HTTP file route, `/plugins/riva/v1/audio/transcriptions`, gave 0.99 of this
  RTFx on the clip at 32 files, the same RTFx within 0.4% on test-clean, and the same word error rate.
- **Accuracy:** 1.78% word error rate on test-clean with `whisper-normalizer` 0.1.12. NeMo's offline mode gives 1.62% on the same
  files.
- No request failed.

## The whole-file mode on an A40

One run on 2026-12-26 (UTC) of `abdbdc9` with `vllm-riva-frontend` `3bb8b64`, core `fab1cba836` and torch 2.14.0+cu132, on one
A40 with driver 595.112.13. The server ran with the [quick start](quickstart.md#7-transcribe-whole-files)'s command, which starts
the model's offline mode. The audio, the client and the definition of RTFx are those of the section above. The second server
differs in `experimental_encoder_compute_dtype` only.

| Audio | Files at once | Trials | RTFx, float32 | Time per file p50 / p95, s | RTFx, float16 encoder | Time per file p50 / p95, s |
| --- | --- | --- | --- | --- | --- | --- |
| One 54.4 s clip, repeated | 1 | 3 | 121.7 | 0.44 / 0.46 | | |
| The same | 4 | 3 | 176.7 | 1.20 / 1.29 | | |
| The same | 32 | 3 | 495.8 | 3.32 / 3.71 | 844.7 | 1.80 / 2.36 |
| The same | 64 | 2 | 586.2 | 5.51 / 5.93 | | |
| 300 s files | 8 | 2 | 210.7 | 11.19 / 11.34 | | |
| 600 s files | 8 | 2 | 182.1 | 21.44 / 26.28 | 238.6 | 17.64 / 21.60 |
| LibriSpeech test-clean, 2,620 files | 32 | 1 | 284.8 | 0.83 / 1.12 | 461.0 | 0.49 / 0.73 |

- **Against the live server:** on the clip at 32 files, RTFx is 7.9 times that of the section above; on test-clean it is 5.0 times.
- **Accuracy:** 1.62% word error rate on test-clean with `whisper-normalizer` 0.1.12, and after that normalization all 2,620 transcripts
  equal those of NeMo's offline mode. With the float16 encoder the rate is also 1.62%, and 2,618 transcripts equal the float32 ones.
- **Routes:** the figures are for `Recognize`. On test-clean, the frontend's file route and core's
  `/v1/audio/transcriptions` gave the same RTFx within 0.5%. On the clip at 32 files, core's route gave 0.96 of it.
- **Start:** the first start compiles the encoder for seven file lengths, which took 12.6 minutes at float32 and 12.8 with the
  float16 encoder. A later start with the same compilation cache was ready after 125 s. On another A40 server the first start took 15.3
  minutes ([below](#the-quick-start-on-an-a40)).
- **Memory (OR-23):** an idle engine held 2.8 GiB, and its largest step took 7.7 GiB more, below the 7.9 GiB that core had charged. With
  the float16 encoder the two figures are 1.8 and 3.9 GiB.
- **Compiled against eager (OR-23):** at float32 no label differed between the eager and the compiled engine, between batch sizes, or
  against NeMo's token IDs on the 22 reference clips. The worst encoder frame of any batch differed from the eager encoder
  without padding by 3.5e-5 at float32 and by 6.7e-2 at float16 (relative L2), and the last frame by at most 2.4e-6 and 2.3e-3.
- No request failed.

This is one run on one GPU, with read speech. The long files are test-clean utterances joined together. The run logs are not public.

## Files above vLLM's limits on an A40

One run on 2026-12-27 (UTC) of `5822c80` with `vllm-riva-frontend` `1f3b28f`, core `fab1cba836`, torch 2.14.0+cu132 and PyAV
19.1.0, on one A40 with driver 595.112.13. The server ran with the [quick start](quickstart.md#7-transcribe-whole-files)'s
command, plus per-step logging, a directory on the server's disk for long files and 8 GiB for them. One client on the same
machine sent WAV files to the frontend's file route.

The audio is five calls of [Earnings-21](https://github.com/revdotcom/speech-datasets/tree/main/earnings21) (CC BY-SA 4.0), from
[hf-audio/asr-leaderboard-longform](https://huggingface.co/datasets/hf-audio/asr-leaderboard-longform): financial calls over the
telephone with 2 to 18 speakers, 22 to 63 minutes each. The joined file holds all five, 3.88 hours and 447 MB.

| | Result |
| --- | --- |
| The joined file, alone | 43.1 and 43.9 s, two passes; RTFx 324 and 319, or 331 and 326 from the end of the upload |
| The five calls, one after another | RTFx 221 to 295 from the end of the upload; the shortest call is the slowest |
| Word error rate, 38,183 words | 10.81% for the five calls, 10.75% for the joined file |
| 30 s files at 5 a second, alone | time per file p50 0.79 s, p95 0.92 s |
| The same while eight files of 1,700 s run | p50 1.89 and 1.87 s, p95 2.28 and 2.27 s, two passes |
| The eight files of 1,700 s | all answered 79 and 78 s after the first upload began |
| Memory of the API process and its decoder above the first idle state | at most 83 to 113 MiB for the five calls, 113 MiB for the joined file; 176 MiB in its second pass, which came after the eight files of 1,700 s and began 96 MiB above idle |
| Disk, most at one time | 1.29 GB for the joined file |

- **Accuracy against NeMo,** on a CPU and before this run: the windows' word error rate was 10.43% on 14 calls (87,741 words), and
  that of NeMo's buffered inference with 10 s of left context, 10 s chunks and 5 s of right context was 10.41%. There the
  decoder's state passed from window to window. Starting each window's decoder 10 s before its first kept label, as the plugin
  does, changed the rate by +0.02 points on six of the calls.
- **Groups of windows:** with the joined file alone, 16 of the 20 steps held 8 windows in one pass, and 16 of 19 in the other. With 30 s files, every step
  with windows of full length held 4.
- **An earlier version,** `65bf397`, had at most 8 windows in the engine and replaced each one as it ended. On another A40 server,
  steps held 1 to 4 windows, the joined file reached RTFx 191, and the p95 of the 30 s files was 3.57 s. The GPU tests (OR-23)
  passed there, 4 of 4. They did not run again, because the change between the versions is outside what they test.
- **A file of 599 s above 25 MiB** is not cut. It took 6.1 s alone. With three of them one after another, the p95 of 30 s files was
  6.40 s at `65bf397`.
- **The end:** no request of 1,212 failed. After the last answer the server held no file, process or descriptor of a request.
- The first start took 15 minutes.

This is one server start on one GPU, with one kind of speech. The run logs are not public.

## The quick start on an A40

One run on 2027-01-02 (UTC) of the [quick start](quickstart.md)'s commands at `d15d14c`, the commit of v0.1.0rc5, with frontend
v0.5.0rc5. A script cut the commands from the page and ran them in an empty directory, a new home directory and new virtual
environments. Three things differed from the page: the plugin's reference `@v0.1.0rc5` was replaced by the commit, because the tag
did not exist yet; `sample.wav` was a LibriSpeech test-clean clip that was already 16 kHz mono, so the `ffmpeg` example did not run;
and the commands that name another directory for long recordings did not run. `meeting.wav` was the clip, repeated to 908 s and 29 MB.

| Step | Result | Seconds |
| --- | --- | --- |
| 1. Install the vLLM build and the plugin | done | 422 |
| 2. Download and convert the checkpoint | done | 11 |
| 3. Serve with `--max-num-seqs 128` | ready | 196 |
| 4. Check the server | healthy, model listed | 1 |
| 5. Stream the file over `/v1/realtime` | the clip's 28 words, no error | 12 |
| 6. Install the frontend and serve with both plugins | ready, both checks | 96 |
| 6. Stream the file with NVIDIA's `transcribe_file.py` | the clip's 28 words | 17 |
| 7. Serve whole files, first start | ready, both checks | 858 |
| 7. Send the file with NVIDIA's `transcribe_file_offline.py` | the clip's 28 words | 2 |
| 7. Send it to the frontend's file route | the same transcript | 1 |
| 7. Send it to vLLM's file route | the same transcript | 1 |
| 7. Check the server's log for `long files are on` | found | 0 |
| 7. Send `meeting.wav` to the frontend's file route | all 2,436 words | 7 |
| 7. Start the server again with long recordings turned off | ready | 115 |
| 7. Check the server's log for `long files are off` | found | 0 |
| 7. Send `meeting.wav` again | refused with code 400 | 1 |
| 7. Send the short file again | the same transcript | 1 |

Words are compared without case and punctuation. The whole-file mode writes "flour fattened sauce," where the live mode writes
"flour-fattened sauce". This checks that the page works for one clip, one request at a time. Earlier runs passed too: steps 1 to 6 at
v0.1.0rc2's code, steps 1 to 7, without the long recording, at v0.1.0rc3's, and the whole page at v0.1.0rc4. The run logs are not public.

The 12 GPU tests passed in the same run, and so did the CPU tests of registration, compiled graphs and the whole-file routes.
With the float16 encoder, one file of 300 s in 169 differed from the float32 transcript in 19 of 1,597 labels. All were
capitals, commas and periods, and every word was equal. The cause, found with the float32 model on a CPU, is one near tie,
between `well` and `Well` where two clips meet. In the float32 decoder those two scores are 0.0026 apart, the closest pair in
the file, and with that one label forced it returns the float16 transcript exactly. The model goes on in the style, with or
without punctuation, that it has begun.

## A failed or stopping engine on an A40

The same machine and commits, after the quick start. The engine process was stopped with `SIGSTOP`, so that requests waited for it,
and then killed. Times are from the kill to the answer.

| Request | Answer | Seconds |
| --- | --- | --- |
| Three live streams in progress | `UNAVAILABLE` | 0.35 |
| Two live streams waiting to open | `UNAVAILABLE` | 1.9 |
| A recording of 908 s in progress | 503 | 0.31 |
| Six files waiting: two each on the file route, its event stream and `Recognize` | 503 or `UNAVAILABLE` | 1.3 |
| A stream sent 0.25 s after the kill | `UNAVAILABLE` | 1.9 |
| Streams and files sent once the frontend had seen the exit | 503 or `UNAVAILABLE` | at once |

About 1.5 s after the kill in the test with files, and 2 s in the one with streams, the server had closed its ports, and
clients could no longer connect.

In a second test the engine got `SIGTERM` in place of the kill. The two waiting streams were refused within 10 ms with "the server is
shutting down". Three streams in progress ended with `INTERNAL`. Four streams that arrived while the process was still exiting
waited 3.7 to 4.4 s for its end and then got `UNAVAILABLE`, because neither vLLM nor the frontend can tell an exiting engine from a
busy one.

## Session conformance on CPU

This check ran on this package, on 2026-12-26, on CPU. It ran
the conformance suite of `vllm-riva-frontend` v0.5.0rc2 against the factory that
`create_session_factory` returns, on a stand-in engine, at `(70, 1, 1)` and at `(70, 7, 7)`. At each
geometry 70 cases passed and 16 were skipped, because their tests need endpointing, which this model
does not declare. The adapter was the Nemotron plugin's, changed to build this factory and to use this
model's input width, call size and locale. It is not in this repository, so the suite here does not repeat
the check.

## Not measured

- Latency and capacity of live streams at other geometries, over the Riva endpoints, with long streams, and over hours.
- The Riva endpoints other than `StreamingRecognize` and the two for whole files, with this model on a GPU.
- Speed and accuracy of several streams at once over the Riva endpoints.
- The float16 encoder with noisy or accented speech, at other geometries, on a second GPU, and above 120 streams.
- The whole-file mode with noisy or accented speech apart from the five calls, and files of up to 600 s that are not joined utterances.
- Files above vLLM's limits with the float16 encoder, in compressed formats, and more than eight at once.
- GPUs other than the A40, and more than 64 rows in a float32 step of the live mode on a GPU.
