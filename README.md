# vllm-parakeet-unified

An out-of-tree [vLLM](https://github.com/vllm-project/vllm) plugin that serves
[`nvidia/parakeet-unified-en-0.6b`](https://huggingface.co/nvidia/parakeet-unified-en-0.6b), an
English RNN-T speech recognition model. A server runs one of two modes:

- **live** (the default): buffered streaming. vLLM keeps each stream's audio window and decoder state
  between engine steps.
- **whole files**: each file is encoded once with full context, and many files are decoded together.

**Status: pre-release (`0.1.0rc5`).** It needs a vLLM core build that no vLLM release contains; see
[Requirements](#requirements). The GPU tests and the server
have run on one A40; [docs/evidence.md](docs/evidence.md) says what was measured.

## Requirements

Python 3.11 or newer, Linux, and an NVIDIA GPU. The GPU tests used one A40; nothing smaller was tried.

Released vLLM does not work. The plugin needs a core build that carries RFC 1 (persistent state as a
state layer, [vllm#65543](https://github.com/vllm-project/vllm/issues/65543)) and RFC 2 (the endpoint
plugin lifecycle, [vllm#65545](https://github.com/vllm-project/vllm/issues/65545)). On another build,
registration stops with an error that names what is missing.

| Component | Version |
| --- | --- |
| vLLM core | [`pdtgct/vllm`](https://github.com/pdtgct/vllm), branch `stage2-d4-token-values-20261214`, commit `fab1cba8362a36f888c1fccd2c4e9f6c5b881782`. It is based on upstream commit `842f74fa8dff2c6792bd68b021c92d8fbf2b93bc`, whose precompiled wheel (variant `cu132`) it installs over. |
| [Nemotron streaming plugin](https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin) | The commit in this package's `pyproject.toml`. pip installs it as a dependency. This package uses its RNN-T decoder, state layer and session code. |
| [`vllm-riva-frontend`](https://github.com/pdtgct/vllm-riva-frontend) | v0.5.0rc5, commit `f1cdcfb5537268011f5e5e5ad1f278960eb52ba1`. Needed only for the Riva endpoints. |

## Quick start

The [quick start](docs/quickstart.md) goes from an empty environment to a streamed transcript. The sections below
are the reference for each step.

## Install

Use a fresh virtual environment. The pinned commit of the Nemotron streaming plugin has the same version number as
that plugin's release v0.2.0rc4 but later code. In an environment that has v0.2.0rc4, pip can keep it, and then the
server does not start. In an environment of this plugin's v0.1.0rc4, pip can keep the Nemotron commit that v0.1.0rc4
pins: the server starts, but it answers a live stream that arrives during a shutdown with `INTERNAL` instead of
`UNAVAILABLE`.

1. Install the core build:

   ```bash
   git clone --branch stage2-d4-token-values-20261214 --single-branch https://github.com/pdtgct/vllm.git
   cd vllm
   git checkout fab1cba8362a36f888c1fccd2c4e9f6c5b881782
   VLLM_USE_PRECOMPILED=1 \
   VLLM_PRECOMPILED_WHEEL_COMMIT=842f74fa8dff2c6792bd68b021c92d8fbf2b93bc \
   VLLM_PRECOMPILED_WHEEL_VARIANT=cu132 \
       pip install -e .
   cd ..
   ```

2. Install this plugin. pip also installs the Nemotron streaming plugin at the pinned commit:

   ```bash
   pip install "git+https://github.com/pdtgct/vllm-parakeet-unified-plugin.git@v0.1.0rc5"
   ```

3. For the Riva endpoints, install the frontend:

   ```bash
   pip install "git+https://github.com/pdtgct/vllm-riva-frontend.git@f1cdcfb5537268011f5e5e5ad1f278960eb52ba1"
   ```

Neither plugin is on PyPI, which does not accept a package with a direct git dependency.

## Convert the checkpoint

The server loads a directory that the converter writes from the published `.nemo` archive. The
converter accepts that archive only, by its SHA-256.

```bash
hf download nvidia/parakeet-unified-en-0.6b parakeet-unified-en-0.6b.nemo \
    --revision fe53cd885760c96b6a5f51a0bfd362cb4584a98b --local-dir .
python -m vllm_parakeet_unified.convert parakeet-unified-en-0.6b.nemo ./parakeet-unified-converted
```

## Serve

```bash
VLLM_PLUGINS=parakeet_unified \
vllm serve ./parakeet-unified-converted \
    --dtype float32 \
    --config-format parakeet_unified \
    --tokenizer-mode parakeet_unified \
    --max-model-len 2048 \
    --max-num-seqs 128
```

Live streams use core's `/v1/realtime` WebSocket. Clients send the model name that `GET /v1/models` returns;
with this command it is `./parakeet-unified-converted`.

`VLLM_PLUGINS` lists the plugins that vLLM loads:

| The environment serves | `VLLM_PLUGINS` |
| --- | --- |
| Parakeet Unified on core's routes | `parakeet_unified` |
| Parakeet Unified on core's routes and the Riva endpoints | `parakeet_unified,riva_frontend` |
| Either Parakeet Unified or Nemotron streaming, with the Riva endpoints | `nemotron_asr_streaming,parakeet_unified,riva_frontend` |

One server process serves one model. `parakeet_unified` does not need `nemotron_asr_streaming` in the
list. The Riva frontend's README gives the endpoints and the options that enable them.

### Whole files

`--hf-overrides '{"architectures": ["ParakeetUnifiedWholeFileForRNNT"]}'` serves the same converted
directory in the whole-file mode. The [quick start](docs/quickstart.md#7-transcribe-whole-files) has the
complete command, whose other numbers this mode needs too. A file reaches it through core's
`POST /v1/audio/transcriptions` or through the frontend's `Recognize` and
`POST /plugins/riva/v1/audio/transcriptions`. The last one also takes recordings of
[any length](docs/quickstart.md#recordings-longer-than-600-s). The [design](docs/high-level-design.md#whole-files)
describes the mode.

### Options

Those that name a geometry or a capture size are for the live mode; the whole-file mode refuses them.

- `--hf-overrides '{"default_geometry": [70, 2, 2]}'` sets the server's geometry: left context, chunk
  and right context, in frames of 80 ms. The default is `[70, 7, 7]`.
- Without `--enforce-eager`, the server compiles the encoder and captures CUDA graphs at startup, for
  its default geometry. `--enforce-eager` disables both.
- `parakeet_execution_arm`, `captured_geometries` and `encoder_capture_sizes`, also in
  `--hf-overrides`, control the capture. The [design](docs/high-level-design.md#cuda-graphs) describes
  them.
- `--hf-overrides '{"experimental_encoder_compute_dtype": "float16"}'` holds the encoder's weights at float16
  and computes the encoder at float16. This option is **experimental**. The option is off by default: the default is
  `"float32"`. On one A40 it served at least 120 real-time streams within the limits where float32 served 40, with
  the same word error rate ([evidence](docs/evidence.md#the-float16-encoder-on-an-a40)). In the whole-file mode it
  raised 496 times real time to 845. It has been measured on one A40 at a time and with read speech, and the live
  mode at the default geometry only. Keep `--dtype float32`: the features, the decoder
  and the stream's state stay at float32. The [design](docs/high-level-design.md#encoder-precision) describes it.

## Limits

Both modes:

- Serving is float32, except for the encoder with the experimental option above. `--dtype` accepts only
  `float32`.
- English only, and only the published checkpoint.

Live:

- A server runs every stream at one geometry. It admits the 24 geometries with left context 70, chunk 1,
  2, 7 or 13, and right context 1, 2, 3, 4, 7 or 13. A right context of 0 is refused.
- No endpointing: a stream produces one final transcript, when it ends.
- Core's `POST /v1/audio/transcriptions` is refused. The Riva frontend's file route accepts whole files,
  which it streams through the live model.
- With the compiled encoder, the default, the server refuses `--max-num-seqs` above 388 at the default
  geometry, and above 340 at the widest, `[70, 13, 13]`. vLLM's own default is 1024 on large GPUs such
  as the H100, so set the option there. The [design](docs/high-level-design.md#limits) gives the cause.
- Capacity is measured on one A40 only: with the command above, 40 real-time streams at the default
  geometry, with 95% of final transcripts within 560 ms of the final commit ([evidence](docs/evidence.md#latency-and-capacity-on-an-a40)).
- Of the Riva endpoints, only the two that take whole files have been measured under load
  ([evidence](docs/evidence.md#whole-files-on-an-a40)). Streaming over them was checked with three short clips, one at a time.

Whole files:

- Files have vLLM's default limits: an upload of 25 MiB, 600 s of audio and 256 MiB decoded, whichever is
  reached first. 600 s is also the model's own limit: the server does not start with
  `VLLM_MAX_AUDIO_DECODE_DURATION_S` above it. The frontend's file route takes
  [larger and longer files](docs/quickstart.md#recordings-longer-than-600-s). It writes them to disk meanwhile, unless
  this is turned off.
- A recording longer than 600 s is transcribed in windows of 120 s, so its text can differ from that of one pass
  over the whole recording.
- Live streams are refused.
- The response is text. Word times, prompts, word boosting and translation are refused.
- `--num-gpu-blocks-override` is required, at one more than `--max-num-seqs` or higher.
- Speed and accuracy are measured on one A40 only, with read speech: 496 times real time with 32 files of 54 s at
  once, and NeMo's offline word error rate on LibriSpeech test-clean
  ([evidence](docs/evidence.md#the-whole-file-mode-on-an-a40)). Recordings longer than 600 s were measured with five
  financial calls: 326 and 331 times real time for one file of 3.9 hours, at a word error rate of 10.75%
  ([evidence](docs/evidence.md#files-above-vllms-limits-on-an-a40)).

## Documentation

- [Quick start](docs/quickstart.md): install, convert, serve and stream a file
- [High-level design](docs/high-level-design.md)
- [Specs](docs/intent/parakeet-unified/parakeet-unified-specs.md): the checks, their references and
  tolerances
- [Evidence](docs/evidence.md): what has been measured

## Tests

With the core build installed, from a checkout of this repository, and with pip 25.1 or newer (the first
version with `--group`):

```bash
pip install -e . --group test
pytest
```

`pip install -e .` matters: the registration tests load both plugins through their installed entry
points. The suite runs on CPU. These tests skip unless their input exists:

| Tests | Need |
| --- | --- |
| Conversion, and serving against NeMo's token IDs | `PARAKEET_UNIFIED_CKPT` (the `.nemo` archive), `PARAKEET_UNIFIED_FRAMES` |
| Offline and buffered numerics against NeMo | `PARAKEET_UNIFIED_CKPT`, `PARAKEET_UNIFIED_CLIPS`, `PARAKEET_UNIFIED_REF`, `PARAKEET_UNIFIED_BUFFERED` |
| Single modules against NeMo's | NeMo in the environment |
| Whole files against NeMo's token IDs | `PARAKEET_UNIFIED_CKPT`, `PARAKEET_UNIFIED_CLIPS`, `PARAKEET_UNIFIED_REF`; a larger set with `PARAKEET_UNIFIED_FILES` |
| Whole files over HTTP and gRPC, `test_whole_file_routes.py` | the `vllm-riva-frontend` commit that the `test` group installs, and a Python that imports core's API server: 3.12 does, 3.11.5 does not |
| `test_whole_file_gpu.py` | A CUDA device, `PARAKEET_UNIFIED_CKPT`, `PARAKEET_UNIFIED_CLIPS`, `PARAKEET_UNIFIED_REF` |
| `test_serving_gpu.py`, `test_graphs_gpu.py` | A CUDA device, `PARAKEET_UNIFIED_CKPT`, `PARAKEET_UNIFIED_FRAMES` |
| The float16 encoder at every captured size, in `test_graphs_gpu.py` | A CUDA device, `PARAKEET_UNIFIED_CKPT`, `PARAKEET_UNIFIED_SIZE_REFERENCE` |

`tests/conftest.py` gives each variable's format. `make_size_reference.py` in `tests/parakeet_unified/`
writes the size reference, on a CPU and without NeMo. The two `make_nemo_*.py` scripts in
`tests/parakeet_unified/` write the references, in an environment with NeMo.

## History

This package began as a subpackage of the Nemotron streaming plugin. Its git history before the split was
filtered from that repository's, so pull request numbers in merge messages (`#30` to `#32`) refer to that
repository. The filtered commits are not signed; the originals there are.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The model weights have NVIDIA's own license.
