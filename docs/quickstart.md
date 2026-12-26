# Quick start

This page installs `vllm-parakeet-unified` v0.1.0rc2, converts the published
[`nvidia/parakeet-unified-en-0.6b`](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) checkpoint,
serves it from one `vllm serve` process, and streams a WAV file to it. The first five steps use vLLM's own
`/v1/realtime` WebSocket. Step 6 adds the Riva endpoints. Step 7 starts a server that transcribes whole files
instead of live streams.

To serve NVIDIA's cache-aware streaming model instead, use the
[Nemotron quick start](https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin/blob/main/docs/quickstart.md).
Both plugins run on the same vLLM build.

## Requirements

- Linux and one NVIDIA GPU with a driver that supports CUDA 13.2. The GPU tests used an A40 (48 GB);
  no other GPU was tried.
- Python 3.11 or 3.12.
- Network access to GitHub and Hugging Face.

Released vLLM does not work. The plugin needs a vLLM build with two proposals that are under upstream
review: persistent state ([RFC 1](https://github.com/vllm-project/vllm/issues/65543)) and the endpoint
plugin lifecycle ([RFC 2](https://github.com/vllm-project/vllm/issues/65545)). Step 1 installs that build.

## 1. Install

Use a fresh virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

git clone --branch stage2-d4-token-values-20261214 --single-branch https://github.com/pdtgct/vllm.git
cd vllm
git checkout fab1cba8362a36f888c1fccd2c4e9f6c5b881782
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=842f74fa8dff2c6792bd68b021c92d8fbf2b93bc \
VLLM_PRECOMPILED_WHEEL_VARIANT=cu132 \
    pip install -e .
cd ..

pip install "git+https://github.com/pdtgct/vllm-parakeet-unified-plugin.git@v0.1.0rc2"
```

The last command also installs the
[Nemotron streaming plugin](https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin), whose decoder,
state layer and session code this package uses. Let pip choose its commit: this package pins the one it was
checked with.

## 2. Convert the checkpoint

vLLM loads a directory, not NVIDIA's `.nemo` archive. Download the archive and convert it once:

```bash
hf download nvidia/parakeet-unified-en-0.6b parakeet-unified-en-0.6b.nemo \
    --revision fe53cd885760c96b6a5f51a0bfd362cb4584a98b --local-dir .
python -m vllm_parakeet_unified.convert parakeet-unified-en-0.6b.nemo ./parakeet-unified-converted
```

The converter prints the output directory. It accepts only this archive, which it checks by SHA-256.

## 3. Serve

```bash
VLLM_PLUGINS=parakeet_unified \
vllm serve ./parakeet-unified-converted \
    --dtype float32 \
    --config-format parakeet_unified \
    --tokenizer-mode parakeet_unified \
    --max-model-len 2048 \
    --max-num-seqs 128
```

`--max-num-seqs` limits how many streams the server runs at once. Always set it: vLLM's own default is above
the highest value the compiled encoder accepts on some GPUs. It is not the number of streams that keep up in real
time: one A40 kept up with 40 ([evidence](evidence.md#latency-and-capacity-on-an-a40)). A lower value starts with
less GPU memory for graphs.

At startup the server compiles the encoder and captures CUDA graphs.

## 4. Check the server

In a second terminal, from the directory that holds `.venv`:

```bash
source .venv/bin/activate
curl -sf localhost:8000/health && echo healthy
curl -s localhost:8000/v1/models
```

`/v1/models` lists `./parakeet-unified-converted`. Clients must send exactly this name. To choose another
name, add `--served-model-name` to the serve command.

## 5. Stream a file

The client below needs a 16 kHz, mono, 16-bit PCM WAV file of English speech. To convert another file:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 -c:a pcm_s16le sample.wav
```

Save the client as `stream_wav.py`. It sends the audio at real-time pace, as a live source does.

```python
import asyncio
import base64
import json
import sys
import wave

import websockets

URL = "ws://localhost:8000/v1/realtime"
MODEL = "./parakeet-unified-converted"
CHUNK_BYTES = 3200  # 100 ms of 16 kHz 16-bit mono audio


async def main(path: str) -> None:
    with wave.open(path, "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            sys.exit(f"{path} is not 16 kHz mono 16-bit PCM")
        pcm = wav.readframes(wav.getnframes())

    async with websockets.connect(URL) as ws:
        created = json.loads(await ws.recv())
        if created["type"] != "session.created":
            sys.exit(f"unexpected first event: {created}")
        await ws.send(json.dumps({"type": "session.update", "model": MODEL}))
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        async def send_audio() -> None:
            for start in range(0, len(pcm), CHUNK_BYTES):
                chunk = base64.b64encode(pcm[start : start + CHUNK_BYTES]).decode()
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": chunk}))
                await asyncio.sleep(0.1)
            await ws.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))

        sender = asyncio.create_task(send_audio())
        try:
            async for message in ws:
                event = json.loads(message)
                if event["type"] == "transcription.delta":
                    print(event["delta"], end="", flush=True)
                elif event["type"] == "transcription.done":
                    print(f"\nFinal: {event['text']}")
                    return
                elif event["type"] == "error":
                    sys.exit(f"\nError: {event['error']}")
        finally:
            sender.cancel()


asyncio.run(main(sys.argv[1]))
```

```bash
pip install websockets
python stream_wav.py sample.wav
```

The client prints text as it arrives, then the whole transcript after `Final:`. While audio is still arriving,
the first text needs at least 1.12 s of it: at the default geometry the model decodes 560 ms of audio at a time
and looks 560 ms ahead. When the stream ends, the model decodes whatever audio remains, so a shorter file works.
A stream has one final transcript, when it ends, because the model does not detect the end of an utterance.

This server refuses vLLM's `POST /v1/audio/transcriptions`. To transcribe files, use the server of step 7.

## 6. Add the Riva endpoints

[`vllm-riva-frontend`](https://github.com/pdtgct/vllm-riva-frontend) adds Riva gRPC, the Riva Realtime
WebSocket and a file route to the same server process. Stop the server, install the frontend in the same
environment, and serve with both plugins listed:

```bash
pip install "git+https://github.com/pdtgct/vllm-riva-frontend.git@1f7a89a87dddef521c83a50e36fd95c755414109"

VLLM_PLUGINS=parakeet_unified,riva_frontend \
vllm serve ./parakeet-unified-converted \
    --dtype float32 \
    --config-format parakeet_unified \
    --tokenizer-mode parakeet_unified \
    --max-model-len 2048 \
    --max-num-seqs 128 \
    --shutdown-timeout 60 \
    --endpoint-plugin-drain-timeout 50 \
    --additional-config '{"riva_frontend": {"grpc_bind": "127.0.0.1:50051"}}'
```

That commit is frontend release v0.5.0rc2. The server is ready when both of these commands succeed:

```bash
curl -sf localhost:8000/ready
curl -sf localhost:8000/plugins/riva/v1/health/ready
```

NVIDIA's public client then streams the same file over gRPC. Install it in its own environment, so that its
pinned packages do not change the server's:

```bash
python -m venv riva-client
source riva-client/bin/activate
pip install nvidia-riva-client
git clone https://github.com/nvidia-riva/python-clients.git
python python-clients/scripts/asr/transcribe_file.py \
    --server localhost:50051 \
    --model-name ./parakeet-unified-converted \
    --language-code en-US \
    --automatic-punctuation \
    --simulate-realtime \
    --input-file sample.wav
```

The frontend's [deployment guide](https://github.com/pdtgct/vllm-riva-frontend/blob/v0.5.0rc2/docs/deployment.md)
describes its other endpoints and options.

## 7. Transcribe whole files

The server above transcribes audio while it arrives, from a short window of recent audio. For recorded files the
same converted checkpoint has a second mode. It encodes each file once with full context, which is the model's
offline mode, and decodes many files together. A server runs one mode: this one refuses live streams.

This mode is newer than plugin release v0.1.0rc2 and frontend release v0.5.0rc2, which steps 1 and 6 install. Until
both have a new release, install the commits that were measured, in the server's environment. The version numbers
did not change, so pip replaces the packages only with `--force-reinstall`:

```bash
pip install --force-reinstall --no-deps \
    "git+https://github.com/pdtgct/vllm-parakeet-unified-plugin.git@abdbdc9b5a0bc9191428560e3c061540e3b7c78c" \
    "git+https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin.git@7ed1a634c2b4056e1ab6f78c2cabc91f471d181b" \
    "git+https://github.com/pdtgct/vllm-riva-frontend.git@3bb8b64d707baebc1195d9b92f381ee0ba6610d2"
```

With frontend v0.5.0rc2, vLLM does not load the frontend on a server without live streams, and says so in its log;
only vLLM's own file route works there. Stop the server and start this one:

```bash
VLLM_PLUGINS=parakeet_unified,riva_frontend \
vllm serve ./parakeet-unified-converted \
    --hf-overrides '{"architectures": ["ParakeetUnifiedWholeFileForRNNT"]}' \
    --dtype float32 \
    --config-format parakeet_unified \
    --tokenizer-mode parakeet_unified \
    --no-enable-chunked-prefill \
    --max-num-batched-tokens 24576 \
    --max-model-len 7600 \
    --max-num-seqs 66 \
    --num-gpu-blocks-override 67 \
    --shutdown-timeout 60 \
    --endpoint-plugin-drain-timeout 50 \
    --additional-config '{"riva_frontend": {"grpc_bind": "127.0.0.1:50051", "max_concurrent_files": 64, "max_file_owners": 66, "load_shed_max_sessions": 67}}'
```

`--hf-overrides` selects the mode. The numbers belong together:

- `--max-num-batched-tokens` sizes a step. A file takes one token per 80 ms, so a step holds 65 files of 30 s, 36
  of 54 s or 3 of 600 s.
- `--max-model-len` holds the longest file, 600 s.
- `--max-num-seqs` is the number of files the server accepts at once, and `--num-gpu-blocks-override` is one more.
- `max_concurrent_files` is the number of files the frontend runs at once. It must be below `--max-num-seqs`, and
  the difference stays free for vLLM's own route. Up to `max_file_owners` files are held, and
  `load_shed_max_sessions` must be above that.

The first start compiles the encoder for seven file lengths, which took 13 minutes on an A40. Later starts reuse
the result and took about two. The server is ready when the two commands of step 6 succeed.

Transcribe a file in any of three ways. The first two are the frontend's: Riva gRPC `Recognize`, here with
NVIDIA's public client from step 6, and the frontend's file route.

```bash
python python-clients/scripts/asr/transcribe_file_offline.py \
    --server localhost:50051 \
    --model-name ./parakeet-unified-converted \
    --language-code en-US \
    --automatic-punctuation \
    --input-file sample.wav
```

```bash
curl -s localhost:8000/plugins/riva/v1/audio/transcriptions \
    -F model=./parakeet-unified-converted \
    -F file=@sample.wav
```

The third is vLLM's own route:

```bash
curl -s localhost:8000/v1/audio/transcriptions \
    -F model=./parakeet-unified-converted \
    -F file=@sample.wav
```

Prefer the frontend's routes for clients you do not control. The frontend queues files above
`max_concurrent_files` for up to 30 s; vLLM's own route does not queue, and answers 503 when the server is full.
A transcript is complete or an error: a client's token limit does not
shorten it.

On one A40, 32 clients that sent 54-second files got 496 seconds of audio transcribed in each second. The word
error rate on LibriSpeech test-clean was 1.62%, the same as NeMo's offline mode. The [evidence](evidence.md#the-whole-file-mode-on-an-a40)
has other file lengths and loads. The experimental option `"experimental_encoder_compute_dtype": "float16"`,
added to `--hf-overrides`, raised the 496 to 845 with the same word error rate.

A file has vLLM's default limits, and the first one reached applies:

| Limit | Default | Variable |
| --- | --- | --- |
| Upload | 25 MiB | `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` |
| Duration | 600 s | `VLLM_MAX_AUDIO_DECODE_DURATION_S` |
| Decoded audio, as 32-bit samples of every channel | 256 MiB | `VLLM_MAX_AUDIO_DECODE_BYTES` |

600 s of 16 kHz mono 16-bit WAV is 19 MB, so such a file reaches the duration limit first. The model takes no
more than 600 s either, so the server refuses to start with a longer duration limit. The frontend has upload and
duration limits of its own, described in its deployment guide.

## What has been checked

Every command of steps 1 to 6 ran as written on one A40, in an empty environment, except the `ffmpeg` example and the
plugin's version, which was this release's commit because the tag did not exist yet. Both clients returned the
clip's exact words ([evidence](evidence.md#the-quick-start-on-an-a40)). The install took five minutes, the first server start
three and a half, and the second under two.

With step 3's options, an earlier commit served 40 real-time streams over `/v1/realtime` on one A40, with 95% of
final transcripts within 560 ms ([evidence](evidence.md#latency-and-capacity-on-an-a40)).

The frontend's two endpoints for whole files were measured on one A40, with the live server
([evidence](evidence.md#whole-files-on-an-a40)) and with the server of step 7. Apart from these two and `StreamingRecognize`, the Riva
endpoints have not been run with this model on a GPU, and no test has streamed for several clients at once over the Riva endpoints.

The server of step 7 ran on one A40 with the command above, plus per-step logging. All three routes transcribed
LibriSpeech test-clean there, called by a benchmark client instead of the commands of step 7
([evidence](evidence.md#the-whole-file-mode-on-an-a40)).

## Next

- [Options](../README.md#options): another chunk size and right context, and the CUDA graph settings.
- [Limits](../README.md#limits): what the server refuses.
- [High-level design](high-level-design.md): how the plugin keeps a stream's audio window and decoder state.
