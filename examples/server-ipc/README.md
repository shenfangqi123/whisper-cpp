# whisper.cpp/examples/server-ipc

`server-ipc` is a **stdio IPC** whisper service.

- No HTTP server
- No socket listen/bind
- No web routes
- `stdout` is reserved for framed IPC responses only
- logs are written to `stderr`

This mode is suitable for app-store environments where local HTTP servers are restricted.

## Build

From project root:

```bash
cmake -B build
cmake --build build --target whisper-server-ipc --config Release
```

## Run

```bash
./build/bin/whisper-server-ipc -m models/ggml-base.en.bin
```

Optional flags:

- `--convert` enable ffmpeg conversion path
- `--tmp-dir <path>` temp directory for conversion
- `--ipc-max-frame-bytes <n>` max accepted frame size

## Protocol

Each request contains **two frames**:

1. metadata JSON frame
2. audio bytes frame

Frame layout:

```text
[u32_le length][payload]
```

Request layout:

```text
[u32_le meta_len][meta_json][u32_le audio_len][audio]
```

Response layout:

```text
[u32_le json_len][response_json]
```

## Metadata JSON

Common fields:

- `op`: `infer` (default), `load`, `health`, `shutdown`
- `request_id`: any value, echoed back
- `filename`: optional label for logs

Inference fields (optional):

- `response_format`: `json` | `text` | `verbose_json`
- `language`, `prompt`, `temperature`, `temperature_inc`
- and most whisper decode params already exposed in `server.cpp`

Model load fields:

- `model` or `model_path`

## Response JSON

`infer` success:

```json
{
  "ok": true,
  "request_id": 1,
  "response_format": "json",
  "content_type": "application/json",
  "text": "...",
  "result": {
    "text": "..."
  }
}
```

Error:

```json
{
  "ok": false,
  "error": "..."
}
```

## Benchmark script

`bench.js` sends multiple `infer` requests to one persistent process:

```bash
FILE_PATH=./samples/jfk.wav \
WHISPER_BIN=./build/bin/whisper-server-ipc \
MODEL=./models/ggml-base.en.bin \
REQUESTS=8 \
node examples/server-ipc/bench.js
```
