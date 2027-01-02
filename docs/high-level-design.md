# High-level design: Parakeet Unified plugin for vLLM

## Problem

[`nvidia/parakeet-unified-en-0.6b`](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) is an
English RNN-T model trained for offline and buffered streaming recognition. In buffered streaming
the model keeps no encoder cache. It keeps a window of recent audio, recomputes the encoder over the
window on every call, and decodes only the newest part from the decoder state of the previous call.
A server therefore has to keep the audio window and the decoder state of every stream between engine
steps. Released vLLM has no place for such state.

This plugin serves the model on a vLLM core build that has one
([RFC 1](https://github.com/vllm-project/vllm/issues/65543): persistent state as a state layer).

A recorded file needs no window. The model can encode it once with full context, which costs far less than one
window for each 560 ms and, by the model card, makes fewer errors. The plugin therefore has a second architecture for [whole files](#whole-files). Every other section describes the live one.

## Terms

- An **encoder frame** is 1,280 samples at 16 kHz (80 ms).
- A **geometry** `(L, C, R)` is a stream's left context, chunk and right context, in encoder frames.
- A **call** processes one unit of a stream's audio.
- A **page** is the persistent state of one stream.
- A **step** is one engine step. It holds one call for each of its rows, at most `--max-num-seqs`.

## Packages

| Part | Owner |
| --- | --- |
| Numerics: features, encoder, buffered call | this package |
| Page contents, geometry table, CUDA graphs, configuration, conversion | this package |
| RNN-T decoder, mel featurizer, state layer, output ring, page scatters, request screening, session lease and segments | the [Nemotron streaming plugin](https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin), at the pinned commit |
| Persistent state, input-driven streams, scheduling, graph-capture hook | the vLLM core build |
| Riva gRPC, WebSocket and file endpoints | [`vllm-riva-frontend`](https://github.com/pdtgct/vllm-riva-frontend), optional |

The Nemotron plugin's `docs/implementation-layout.md` lists the names this package imports, under
"Modules other plugins import". Some are private names or inherited behaviour, which that plugin does
not promise to keep. The commit pin protects them: a change of the pin has to pass this repository's
suite.

```mermaid
flowchart TB
  CLIENT["Client audio"] --> CORE_RT["Core /v1/realtime"]
  CLIENT --> FE["vllm-riva-frontend"]
  CORE_RT --> PACK["Packer: units at the server's geometry"]
  FE --> SES["Session factory and lease"] --> PACK
  PACK --> CORE["Core: input-driven stream, one row per unit"]
  CORE --> MODEL["Model step: group calls, then one commit"]
  MODEL --- PAGE[("Page: audio window, decoder state, counters, geometry")]
```

## Registration

`register()` is the `vllm.general_plugins` entry point. It registers the architecture
`ParakeetUnifiedForRNNT` and `ParakeetUnifiedWholeFileForRNNT`, each with its configuration hook, the config format `parakeet_unified` and the
tokenizer mode `parakeet_unified` with its renderer. It does not depend on the Nemotron plugin's
`register()`: the result is the same with or without that call, in either order. It raises before it
changes a registry when the core build lacks the state layer or the model-state hooks.

The session-factory entry point, `create_session_factory`, returns `None` for the architectures of other
packages before it imports anything. The frontend calls every installed factory entry point, so
this keeps an installed Parakeet plugin from affecting a server of another model.

Core caches a model class's interface under a hash of the class's package. This package's classes
subclass the Nemotron plugin's, so the package holds the pinned commit in `_nemotron_pin.py`, and a
change of the pin changes the hash.

## Conversion

The server loads a directory, not the `.nemo` archive. `python -m vllm_parakeet_unified.convert`
writes it: the tensors under their archive names, the archive's `model_config.yaml` inside
`config.json`, and a Hugging Face tokenizer built from the archive's SentencePiece model. It accepts
the published checkpoint only, by SHA-256, and names the field it refuses.

## The buffered call

The call follows NeMo's buffered RNN-T streaming at commit
[`fa60262c18`](https://github.com/NVIDIA-NeMo/NeMo/tree/fa60262c18fc7a41f70626ddc7c88ab05da1c644)
(`examples/asr/asr_chunked_inference/rnnt/speech_to_text_streaming_infer_rnnt.py`):

1. Append the new samples to the window. Drop samples from the left so that at most
   `(L + C + R) × 1280` remain.
2. Compute log-mel features over the window and normalize each feature over the window's valid
   frames.
3. Run the encoder over the window. The attention context is `[L, C, R]`, and chunk positions count
   from the window's first frame.
4. Skip the left context's frames. Decode the next `C` frames or, on the final call, every remaining
   valid frame.
5. Store the window, the counters and the decoder state.

The first call takes `C + R` frames of audio and each later call takes `C`. The final call takes what
is left. A live stream that ends on a call boundary sends an empty final call, which decodes the
right context the window still holds. A file is framed as NeMo's script frames it: the call that
reaches the end of the file is the final one.

The algorithmic latency is `(C + R) × 80 ms`: 1,120 ms at the default geometry.

### Geometries

The plugin admits the 24 geometries with `L = 70`, `C` in 1, 2, 7, 13 and `R` in 1, 2, 3, 4, 7, 13.
They are the geometries the checkpoint was trained with, except those with `R = 0`. The default is
`(70, 7, 7)`. A server runs every session at its default geometry, which
`--hf-overrides '{"default_geometry": [70, 2, 2]}'` changes; no client option selects one.

`R = 0` is refused. NeMo's scalar and per-stream context counters disagree there, so its script
decodes some frames twice and never decodes the last two ([evidence](evidence.md#zero-right-context)).

### The page

| Entry | Contents | Bytes |
| --- | --- | --- |
| `audio_window` | the last 122,880 samples, float32 (the window of `(70, 13, 13)`) | 491,520 |
| `pred_h`, `pred_c` | LSTM state before the last label, `2 × 640` float32 each | 10,240 |
| `last_label` | the last label; the blank at the start | 8 |
| `counters` | samples in the window, left samples, decoded frames, flags | 32 |
| `geometry` | the stream's `(L, C, R)`, written by its first call and checked by every later one | 24 |

A page is 501,824 bytes at every geometry. Core never preempts a stream, because its tokens cannot
rebuild the page.

## A serving step

The step reads no device value on the host. The host learns each row's geometry, sample count and
final flag from the unit's envelope header, which it checks before the step.

1. The step's rows are grouped by geometry. A *group call* checks each row on the device (carrier
   token, header, zero padding, stream flags, geometry), runs the buffered call and stores the
   results in a fixed workspace. It writes no page.
2. After every group, one *commit* writes the pages of the rows that succeeded and fills the step's
   outputs.

An exception before the commit therefore leaves every page as it was before the step.

**Failures.** A row that fails a host check stores nothing, and its stream ends. A row that fails on
the device stores only a flag in its page, so later calls of the stream, which core may already have
launched, fail as well. Other streams are unaffected. An exception that leaves the model ends the
engine.

### Encoder precision

`experimental_encoder_compute_dtype` in `--hf-overrides` sets the dtype of the encoder's weights and
compute: `"float32"`, the default, or `"float16"`. The float16 encoder is experimental. On one A40 it
kept the word error rate of float32 and served at least three times as many real-time streams
([evidence](evidence.md#the-float16-encoder-on-an-a40)).

| Part | Dtype |
| --- | --- |
| Waveform, log-mel features and their normalization | float32 |
| Encoder weights, buffers and compute | the option's |
| Positional sinusoids | computed at float32, because their arguments lose accuracy at float16, then cast to the option's |
| Encoder output on return, decoder, joint and page | float32 |

- The encoder's parameters hold the dtype. The encoder casts the features on entry and its output on
  return, and has no other code for float16. At float32 each cast returns its input.
- The model is built at float32 and cast before the checkpoint loads into it. The lower memory use
  therefore applies to what the model keeps, not to the peak during construction.
- The page holds no encoder state, so its layout and size do not change. `experimental_encoder_state_dtype`,
  an option of the Nemotron plugin, is refused at any value but `"float32"`.
- `torch.nn`'s LayerNorm computes its statistics at float32 on the compiled path, and BatchNorm uses
  stored ones. Hand-written float16 versions could overflow: the squares of values that reach the
  LayerNorms can exceed float16's largest value.
- With a float16 encoder, the server sets
  `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction` to false. PyTorch's default lets
  cuBLAS split a float16 sum over several kernels and add the parts at float16, which can overflow or lose
  accuracy. The setting is made before the encoder is compiled and captured, because a graph replays the
  kernels chosen at its capture. It covers matrix products, not convolutions.
- The line that the server logs after each capture ends with the encoder's dtype and this setting.

### CUDA graphs

Without `--enforce-eager`, core's capture hook records one graph for each captured geometry and
capture size (a *group cell*) and one commit graph for each capture size. A group of `k` rows replays
the cell of the smallest capture size that holds `k`; the additional rows write only to spare
workspace rows.

- `parakeet_execution_arm` selects the encoder: `compiled-graphed` (the default) compiles it with
  `torch.compile` before capture, and `eager-graphed` captures it uncompiled, for diagnosis.
  Each compiled geometry has one frame for a single row and one for 2 to `--max-num-seqs` rows.
  Inductor's own caches (FX graph and AOTAutograd, local and remote) keep compiled code between
  servers, and reusing an entry also applies the row range it was compiled for. The row limit is
  therefore part of their key, so a server never reuses their entry of a server with another limit. The
  encoder's dtype is part of the key too.
  `TORCH_CACHING_PRECOMPILE=1`, a separate cache, is not supported with the compiled encoder.
- `captured_geometries` lists the geometry-table indices to capture; the default is the server's
  default geometry. A group at another admitted geometry runs the same function eagerly.
- `encoder_capture_sizes` sets the capture sizes, with the values the Nemotron plugin accepts.

These are `--hf-overrides` keys. `--enforce-eager` refuses them, since it captures nothing. Core's
own graphs and compilation have to stay off for this model.

Before memory profiling the model allocates the workspace and its pinned host buffers, and it runs
the widest call once, so that core's profile counts them. Where core estimates graph memory, a
profiling capture reports its total plus a 64 MiB margin, and startup fails if the serving capture
retains more than that. Part of the profiling capture's memory is not returned when its graphs are
released, and the serving capture's reading leaves that part out. The model reads it once after the
release, reports it with the serving total, and logs a warning if their sum exceeds the reported total.

## Sessions

`ParakeetSessionFactory` subclasses the Nemotron plugin's session factory with this model's packer.
A call decodes frames that lag the samples received by `R` frames, so word times advance by the
frames each call decodes, not by the samples received.

The model has no end-of-utterance output. The factory therefore declares no endpointing and refuses
an endpoint window or a forced end of utterance, and a transcript closes when its stream ends.

While the engine shuts down, core refuses to admit a new stream. The pinned session factory reports that as
`engine_shutting_down`, which the frontend answers with `UNAVAILABLE` (an `error` event and close code 1013 over the
Realtime route), so the client can open the stream on another server.

## Whole files

`--hf-overrides '{"architectures": ["ParakeetUnifiedWholeFileForRNNT"]}'` selects this architecture over the same
converted directory. A server then transcribes files and refuses live streams. The two modes are separate servers
because a step that encodes files can take seconds, and a live stream needs its step within one chunk.

```mermaid
flowchart TB
  FILE["One file, up to 600 s"] --> ROUTE["Core's transcription route, or the frontend's Recognize and file route"]
  ROUTE --> PROMPT["One audio item, one placeholder token per encoder frame"]
  PROMPT --> STEP["Core schedules the file whole, in one step with others"]
  STEP --> ENC["embed_multimodal: features and encoder, one batch per length bucket"]
  ENC --> DEC["forward: every file of the step decoded together"]
  DEC --> ROW["One output row: the transcript"]
```

**One file is one input.** The class uses core's input-driven streams, as the live one does. A request sends one
input and closes, so its transcript is one row. Core ignores a client's token limit for such a request, so a
transcript is complete or an error. The row bound is 75,000 labels: 10 for each of the 7,500 frames of 600 s,
which is the most that the decoder can emit.

**An upload to core's route is at most 25 MiB,** vLLM's default (`VLLM_MAX_AUDIO_CLIP_FILESIZE_MB`). Core checks it
before it decodes the file. The frontend has an upload limit of its own.

**The longest input is 600 s,** vLLM's default limit of decoded audio. [Longer files](#files-longer-than-600-s) are cut. `MAX_SECONDS` in `whole_file_config.py`
holds it, and the longest bucket, the row bound and the smallest `--max-model-len` follow. The server does not start
when `VLLM_MAX_AUDIO_DECODE_DURATION_S` is higher, because vLLM would then accept files that the model refuses.

**Physical and valid frames.** The centred short-time Fourier transform adds one mel frame, so 30 s give 376
encoder frames, of which 375 are valid. The prompt and the buckets count physical frames. Masks and the decoder
use valid ones.

**Encoder batches.** A step's files are grouped into seven buckets by length: 10, 20, 30, 60, 120, 300 and 600 s.
Each file is padded with silence to its bucket. A batch holds at most:

- 57,000,000 for rows x frames squared, which is one 600 s file, because attention grows with that product;
- 24,576 padded frames, because the first subsampling layer writes about 262 KB for each.

Core's own profile encodes 600 s files only, and the second kind of batch needs more memory. The model's profile
step therefore runs both.

**Decoder.** The files of a step are packed one after another. Each row has its own frame index into the packed
frames, so the number of label trips is that of the longest row, not a sum over rows. A row whose values are not
finite fails alone.

**The width of a step's result.** Core converts every column that the sampler returns to Python integers, for each
row. The row bound is 75,000, so the sampler returns fewer columns: ten for each valid frame of the longest file in
the step. The width therefore follows the longest file, not the longest transcript, and a short file beside a 600 s
file is converted at the full 75,000.

**The page is one integer that nothing reads.** Nothing of a file outlives its step. The page exists so that core
counts slots, admits a file by slot and never preempts one. Core would divide the free memory by its eight bytes,
so `--num-gpu-blocks-override` has to give the count.

**Compilation and capture.** Before core's memory profile, each bucket's encoder is compiled for one file and,
except at 600 s, for a varying number of files: 13 frames for 66 files. A later compilation raises. Core encodes
outside its own graphs, so these frames are not captured. The decoder is one CUDA graph for every step, because
row count, lengths and offsets are values in its buffers. The graph holds one label trip that the device repeats
while a file has a frame left. Where PyTorch cannot record such a loop, the graph holds 32 trips and the host
replays it until every file is done. PyTorch 2.14 can record it, but the loop also needs an NVIDIA driver for
CUDA 12.4 or later. With an older driver the server does not start, and the error names the two remedies: a newer
driver, or `--enforce-eager`. `parakeet_execution_arm` and `--enforce-eager` apply as in the live mode.

**Repeated audio is encoded again.** Core's multimodal processor cache is off, so each request's file has its own
identity.

**The frontend.** `create_session_factory` returns a factory whose `open` refuses live streams. It does not
declare `supports_transcribe_file`, so the frontend's file entries use core's transcription service, for files of
at most 600 s. The server
serves the `transcription` task only. Core loads the frontend there if the frontend declares that task, which its
releases from v0.5.0rc3 do.

The model state replaces four methods of the Nemotron plugin's. Two of them are private to that plugin, and a test
fails when a change of the pin changes them.

### Files longer than 600 s

The factory declares `supports_long_files`, and its `transcribe_file` takes an array or a memory map of any length.
The frontend's file route calls it for files above vLLM's limits, from frontend release v0.5.0rc4 on. The frontend writes
such a file to disk, decodes it there and passes the samples as a memory map. It also passes a file of at most 600 s that
is above the upload limit, which then is one window. Core's route and `Recognize` refuse files above their limits.

**Windows.** A file of at most 600 s is one request. A longer one is cut into windows of 120 s that start 100 s
apart. A window keeps the labels of its middle 100 s, and the 10 s on each side are context for the encoder. The
first window keeps its start too, and the last one keeps the rest of the file. A cut inside a word can lose the
words after it, so each cut moves by up to 0.96 s, to the middle of the quietest 0.24 s.

**No state passes between windows.** Each window is an ordinary request, encoded and decoded with any others. Its
`extra_args` name the first frame it keeps and the frame where it ends. The decoder starts from nothing at the
window's first frame. Before the first kept frame it runs as always, but its labels are not stored, so those frames
only warm it up. This is an approximation: a window's labels can differ from those of one pass over the whole
file. The label IDs of all windows are joined and decoded to text once.

**Groups.** The windows of all long files reach the engine in groups. An engine step has a large fixed cost, so
eight windows in one step take much less time than eight steps of one window: on an A40, 1.9 s against 6.2 s,
both from a fit over the step log. A short file waits for the steps of
the windows that are already in the engine. The size of the groups therefore depends on whether the server also has
ordinary files, those that core's transcription service takes:

| | Windows in a group | Groups at once |
|---|---|---|
| No ordinary file in the last 10 s | 8 | 2 |
| An ordinary file in the last 10 s | 4 | 1 |

- Files take turns, one window each, and the turns continue from group to group.
- A group starts when a file arrives or an earlier group's time is up, while fewer groups count than the table
  allows. A group counts until 0.3 s after its last window ended, however it ended. A short file that waits for the
  same step reaches the engine in that time.
- When the engine holds no window, it takes the first one of a group alone, because it starts at once. The second
  group then waits until 0.3 s after that window ended, so that it enters one step whole.
- A group in the engine is not withdrawn. After an ordinary file arrives, the first group of 4 waits for both groups
  of 8. At most 16 windows are in the engine at any time.

The API process sees every ordinary file in the model's `get_generation_prompt`, which records the time. This needs
one API server process.

**Slots.** A window is a plain request, sent once. Core queues it while no slot is free. An ordinary file is an
input-driven stream, which core refuses when the running and waiting requests together reach `--max-num-seqs`, so
queued windows count against it. A server for long files needs a slot for each file permit of the frontend, 16 for
the windows and 2 for core's own route: `--max-num-seqs 82` and 83 blocks with 64 file permits. A window has 120 s
from its submission.

**Memory.** A file is not read whole. A window's samples are copied when it is submitted, and a cut reads the two
seconds around it. The samples of 16 windows of 120 s are 123 MB in each of the API and engine processes. A file of
at most 600 s is one window, so 16 such files are at most 614 MB.

**The end.** The result is the complete transcript or an error. When one window fails or is late, or the caller
cancels, the factory ends the file's other windows, and the file gets no further turn. The windows of other files in
the same group go on. After every end other than a finished output the factory aborts the request itself, because
core does not abort one that is cancelled while it is being sent. The abort completes even when the file is cancelled
meanwhile. Before `transcribe_file` returns or raises, the abort of each unfinished request is submitted. Core frees
the slots when it processes those aborts.

While the engine is paused in the mode `abort` or `wait`, core refuses new windows, and the file is refused with
`engine_paused`. In the mode `keep` core queues them.

While the engine shuts down, core ends each new request at once with finish reason `abort`. It also aborts the running
ones, unless the server has a shutdown timeout (`--shutdown-timeout`, 0 by default), within which it finishes them. The
factory refuses a file with an aborted window with `engine_shutting_down`, also when earlier windows of the file have
their labels: nothing of the file has been returned, so the client can send it to another server. A frontend that knows
this reason answers 503 or `UNAVAILABLE`; v0.5.0rc4 and older answer an internal error. A pause in the mode `abort` and
core's recovery from a fault abort running requests too. Core reports all of these alike, so they get the same answer.

Once the engine process has exited, core fails the requests it has registered, and every window is one. It never answers
an ordinary file or a live stream that still waits to be admitted. Frontend v0.5.0rc5 and later therefore ends such a
file about two seconds after the exit and such a stream within a few seconds, and refuses later arrivals at once, with
503 or `UNAVAILABLE`. Older ones answer at their own time limit.

When the engine returns errors for several windows of a file, the file reports the first. A window that exceeds its
120 s limit counts only once its request has been aborted. The engine's death replaces any other error, because the
frontend has to learn of it. If the file cannot report it, because it has ended or its caller was cancelled, the next
`drain` returns it.

If the submission of an abort itself fails, core may keep that slot. The factory then logs the error, returns it
from its next `drain` and refuses further windows, as the live mode's factory does with streams. The frontend
answers such an error with an orderly restart of the server, which frees the slot.

## Limits

These are the live mode's. The whole-file mode shares the first and the third, transcribes files longer than 600 s
in [windows](#files-longer-than-600-s), and refuses the options that name a geometry or a capture size.

- float32, except for the encoder with `experimental_encoder_compute_dtype`. Other values of that option,
  another `--dtype` and another `precision` in the converted configuration are refused. TF32 is off at
  either encoder dtype.
- With `compiled-graphed`, the configuration accepts up to 388 rows at `(70, 7, 7)` and 340 at
  `(70, 13, 13)`, the widest geometry, and refuses more. The limit comes from the two-row example the
  frame is compiled on: Inductor picks 32-bit indexing when the example fits, and then guards
  rows x elements <= 2^31 - 1, so a larger row range fails at start. The largest subsampling tensor,
  the first layer's output, has 5,521,408 elements per row at `(70, 7, 7)` and 6,307,840 at
  `(70, 13, 13)`. The limits are calculated from tensor sizes, not measured at that size.
- The published English checkpoint only.
- No endpointing. One final transcript per stream.
- No client-selected geometry, and no `R = 0`.
- Core's `POST /v1/audio/transcriptions` is refused. The frontend's file route accepts whole files,
  as buffered streams.
- Latency and capacity are measured on one A40 at the default geometry only
  ([float32](evidence.md#latency-and-capacity-on-an-a40), [float16 encoder](evidence.md#the-float16-encoder-on-an-a40)).

[docs/evidence.md](evidence.md) states what has been checked and on which code.

## Future roadmap

- Reduce the time that each row adds to a step, which limits the number of streams on an A40.
- Capture shorter windows for a stream's first calls, if the measurements show that they pay.
- Let a client choose an admitted geometry, once the frontend has an option for it.
- Whole files: word times.
- A file of nearly 600 s takes one step of about 5 s, for which every other file waits. Cut it into windows too.
