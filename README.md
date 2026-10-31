# ollama-proxy

A tiny proxy that sits between your local services and a remote, API-key-protected
Ollama server. Each instance is pinned to one model: whatever model a client asks
for, the request goes out with the configured model, `keep_alive`, options and API key.

Works with both Ollama-native endpoints (`/api/chat`, `/api/generate`, `/api/embed`, ...)
and the OpenAI-compatible ones (`/v1/chat/completions`, `/v1/embeddings`, ...).
Streaming responses are passed through as they arrive.

## Setup

```bash
cp .env.example .env      # fill in UPSTREAM_URL, OLLAMA_API_KEY, MODEL_A, MODEL_B
docker compose up -d --build
```

Point services at:

- `http://<server>:11435` → model A
- `http://<server>:11436` → model B

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `UPSTREAM_URL` | *(required)* | Remote Ollama base URL, e.g. `https://ollama.example.com` |
| `MODEL` | *(required)* | Model every request is forced to |
| `API_KEY` | | API key sent upstream |
| `API_KEY_FILE` | | Read the key from a file instead (Docker secrets) |
| `AUTH_HEADER` | `Authorization` | Header the key goes in |
| `AUTH_PREFIX` | `Bearer ` | Prefix before the key; set to empty for a bare key |
| `KEEP_ALIVE` | *(unset)* | Forced `keep_alive`: `30m`, `1h`, seconds, or `-1` for forever. Native endpoints only |
| `OPTIONS_JSON` | | JSON merged into `options` (proxy wins), e.g. `{"num_ctx": 8192}`. Native endpoints only |
| `OVERRIDES_JSON` | | JSON merged into the top level of every request body |
| `FAKE_MODEL_LIST` | `true` | `/api/tags` and `/v1/models` list only the pinned model |
| `BLOCK_MANAGEMENT` | `true` | Return 403 for pull/push/delete/create/copy/blobs |
| `LISTEN_PORT` | `11434` | Port inside the container |
| `CONNECT_TIMEOUT` | `10` | Seconds to connect upstream |
| `READ_TIMEOUT` | `600` | Max seconds between upstream bytes (covers model load time) |
| `MAX_BODY_MB` | `100` | Max request size (base64 images can be large) |
| `LOG_LEVEL` | `INFO` | `DEBUG` for more detail |
| `ACCESS_LOG` | `false` | Log every request line |

Any `Authorization` header a client sends is stripped and replaced.

## Testing

```bash
curl http://localhost:11435/healthz
curl http://localhost:11435/api/tags
curl -N http://localhost:11435/api/chat \
  -d '{"model":"anything","messages":[{"role":"user","content":"Say hi"}]}'
docker logs ollama-proxy-a     # shows "model anything -> <MODEL_A>"
```

## Behind Caddy (optional)

```
ollama-a.lan {
    reverse_proxy ollama-proxy-a:11434 {
        flush_interval -1
    }
}
```

`flush_interval -1` keeps streamed tokens flowing instead of buffering.
