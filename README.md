# ollama-proxy

A tiny proxy that sits between your local services and a remote, API-key-protected
model gateway. Each instance is pinned to one model name: whatever model a client asks
for, the request goes out with the configured name and API key. Everything else,
including streams, `response_format` and tool calls, is passed through unchanged.
Chat requests in Ollama's format are translated, for apps that can't use `/v1`.

## Setup

```bash
cp .env.example .env      # fill in UPSTREAM_URL, OLLAMA_API_KEY, MODEL_A, MODEL_B
docker compose up -d --build
```

Point services at:

- `http://<server>:11435/v1` → `Default` (chat)
- `http://<server>:11436/v1` → `Default-Embed` (embeddings)

Send chat only to 11435 and embeddings only to 11436: each port forces its own model name.

### Home Assistant

Its Ollama integration only speaks Ollama's format. Set its URL to `http://<server>:11435`, without
`/v1`. The proxy turns `/api/chat` into `/v1/chat/completions` and the reply back again,
including streaming, tool calls, pictures and structured output. `keep_alive`, `num_ctx` and `think` are
dropped, so changing them in Home Assistant does nothing. Home Assistant sets no time limit on
the answer.

## What the gateway does

- **Addresses:** only `/v1/models`, `/v1/chat/completions`, `/v1/completions` and
  `/v1/embeddings` work. The proxy translates `/api/chat` and answers `/api/tags` itself; other
  Ollama-format requests (`/api/generate`, `/api/embed`, `/api/show`, ...) get a 403 that names the `/v1` address; the proxy logs the caller's IP with it.
- **Waiting:** requests are handled one at a time and may be held for up to 30 minutes. Set
  client timeouts above 30 minutes and turn automatic retries off: a retry joins the
  line again. If a client gives up, the proxy drops its request upstream too.
- **Streams:** the answer arrives in one piece at the end. While waiting, the gateway sends
  comment lines (`: waiting for the model`), which clients should ignore.
- **Pictures:** send them inline as `data:image/...;base64,...`; links get a 400. At most 4 per
  request and 30 MB per request in total.
- **Size:** about 20,000 tokens in (longer gets a 413) and 4,000 out.
- **Models:** the real model behind each name can change without notice. Stored embeddings
  must be rebuilt when the one behind `Default-Embed` changes, because vectors from different
  models can't be compared.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `UPSTREAM_URL` | *(required)* | Gateway base URL, e.g. `https://ollama.example.com`. A `/v1` at the end is ignored |
| `MODEL` | *(required)* | Model every request is forced to |
| `API_KEY` | | API key sent upstream |
| `API_KEY_FILE` | | Read the key from a file instead (Docker secrets) |
| `AUTH_HEADER` | `Authorization` | Header the key goes in |
| `AUTH_PREFIX` | `Bearer ` | Prefix before the key; set to empty for a bare key |
| `KEEP_ALIVE` | *(unset)* | Forced `keep_alive`: `30m`, `1h`, seconds, or `-1` for forever. `/api/*` only, so no effect on the current gateway |
| `OPTIONS_JSON` | | JSON merged into `options` (proxy wins), e.g. `{"num_ctx": 8192}`. `/api/*` only, so no effect on the current gateway |
| `OVERRIDES_JSON` | | JSON merged into the top level of every request body |
| `TRANSLATE_OLLAMA_CHAT` | `true` | Translate `/api/chat` to `/v1/chat/completions`. Set to `false` to forward it as is to a real Ollama server |
| `FAKE_MODEL_LIST` | `true` | `/api/tags` and `/v1/models` list only the pinned model |
| `BLOCK_MANAGEMENT` | `true` | Return 403 for pull/push/delete/create/copy/blobs |
| `LISTEN_PORT` | `11434` | Port inside the container |
| `CONNECT_TIMEOUT` | `10` | Seconds to connect upstream |
| `READ_TIMEOUT` | `1900` | Max seconds between upstream bytes (covers the gateway's 30-minute wait) |
| `MAX_BODY_MB` | `100` | Max request size (base64 images can be large) |
| `LOG_LEVEL` | `INFO` | `DEBUG` for more detail |
| `ACCESS_LOG` | `false` | Log every request line |

Any `Authorization` header a client sends is stripped and replaced.

## Testing

```bash
curl http://localhost:11435/healthz
curl -N http://localhost:11435/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"anything","stream":true,"messages":[{"role":"user","content":"Say hi"}]}'
curl http://localhost:11436/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"anything","input":"hello"}'
docker logs ollama-proxy-a     # shows "model anything -> <MODEL_A>"
```

`/healthz` and `/v1/models` are answered by the proxy itself, so they don't show whether the
gateway is up. To list the gateway's own models:

```bash
docker exec ollama-proxy-a python -c "import os,urllib.request as u; r=u.Request(os.environ['UPSTREAM_URL'].rstrip('/')+'/v1/models',headers={'Authorization':'Bearer '+os.environ['API_KEY']}); print(u.urlopen(r).read().decode())"
```

`python -m unittest -v` runs the proxy against a small fake gateway (needs `aiohttp`).

## Going back

Before updating, keep a copy of your settings: `cp .env .env.old` (git ignores it).
To return to the version from before the `Default` gateway:

```bash
git checkout 19c6f0c
cp .env.old .env
docker compose up -d --build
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
