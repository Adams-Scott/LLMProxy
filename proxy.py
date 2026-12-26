#!/usr/bin/env python3
"""
Ollama pinning proxy.

Accepts Ollama-native (/api/*) and OpenAI-compatible (/v1/*) requests from
local clients, forces the model (plus optional keep_alive / options / other
fields), adds the API key, and forwards to a remote Ollama server. Responses,
including streamed NDJSON / SSE, are passed straight through, except that
/api/chat is translated to and from /v1/chat/completions.

All configuration comes from environment variables -- see README.md.
"""
import asyncio
import json
import logging
import os
import sys
import time
import urllib.request

from aiohttp import ClientError, ClientSession, ClientTimeout, web

log = logging.getLogger("ollama-proxy")

# Endpoints that manage models on the server; never forward these.
BLOCKED_PATHS = ("/api/pull", "/api/push", "/api/delete", "/api/create",
                 "/api/copy", "/api/blobs")

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate",
              "proxy-authorization", "te", "trailer", "transfer-encoding",
              "upgrade"}
DROP_REQUEST_HEADERS = HOP_BY_HOP | {"host", "content-length", "authorization"}
DROP_RESPONSE_HEADERS = HOP_BY_HOP | {"content-length", "content-encoding"}


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
def _env_bool(name, default):
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_json(name):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return {}
    try:
        val = json.loads(raw)
    except json.JSONDecodeError as e:
        sys.exit(f"{name} is not valid JSON: {e}")
    if not isinstance(val, dict):
        sys.exit(f"{name} must be a JSON object")
    return val


def _parse_keep_alive(raw):
    if raw is None or raw.strip() == "":
        return None
    raw = raw.strip()
    try:
        return int(raw)          # seconds, or -1 for "keep loaded forever"
    except ValueError:
        return raw               # duration string like "30m", "1h"


def load_config():
    upstream = os.environ.get("UPSTREAM_URL", "").strip().rstrip("/")
    model = os.environ.get("MODEL", "").strip()
    if not upstream:
        sys.exit("UPSTREAM_URL is required")
    if upstream.endswith("/v1"):             # request paths already have it
        upstream = upstream.removesuffix("/v1").rstrip("/")
        log.warning("Ignoring the /v1 at the end of UPSTREAM_URL")
    if not model:
        sys.exit("MODEL is required")

    api_key = os.environ.get("API_KEY", "")
    key_file = os.environ.get("API_KEY_FILE", "").strip()
    if key_file:
        with open(key_file) as f:
            api_key = f.read().strip()
    if not api_key:
        log.warning("No API_KEY / API_KEY_FILE set; forwarding without auth")

    return {
        "upstream": upstream,
        "model": model,
        "api_key": api_key,
        "auth_header": os.environ.get("AUTH_HEADER", "Authorization").strip(),
        "auth_prefix": os.environ.get("AUTH_PREFIX", "Bearer "),
        "keep_alive": _parse_keep_alive(os.environ.get("KEEP_ALIVE")),
        "options": _env_json("OPTIONS_JSON"),
        "overrides": _env_json("OVERRIDES_JSON"),
        "translate_chat": _env_bool("TRANSLATE_OLLAMA_CHAT", True),
        "fake_model_list": _env_bool("FAKE_MODEL_LIST", True),
        "block_management": _env_bool("BLOCK_MANAGEMENT", True),
        "host": os.environ.get("LISTEN_HOST", "0.0.0.0"),
        "port": int(os.environ.get("LISTEN_PORT", "11434")),
        "connect_timeout": float(os.environ.get("CONNECT_TIMEOUT", "10")),
        "read_timeout": float(os.environ.get("READ_TIMEOUT", "1900")),
        "max_body_mb": int(os.environ.get("MAX_BODY_MB", "100")),
        "access_log": _env_bool("ACCESS_LOG", False),
    }


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _norm(name):
    """'llama3' and 'llama3:latest' are the same model."""
    return name if ":" in name else f"{name}:latest"


def auth_headers(cfg):
    if not cfg["api_key"]:
        return {}
    return {cfg["auth_header"]: f'{cfg["auth_prefix"]}{cfg["api_key"]}'}


def rewrite_body(data, path, cfg):
    """Force model and configured fields onto a JSON request body."""
    requested = data.get("model") or data.get("name")
    data["model"] = cfg["model"]
    if "name" in data:                       # older /api/show style
        data["name"] = cfg["model"]

    if path.startswith("/api/"):             # Ollama-native only
        if cfg["keep_alive"] is not None:
            data["keep_alive"] = cfg["keep_alive"]
        if cfg["options"]:
            opts = data.get("options")
            if not isinstance(opts, dict):
                opts = {}
            opts.update(cfg["options"])
            data["options"] = opts

    data.update(cfg["overrides"])
    return requested


def _is_blocked(path):
    return any(path == p or path.startswith(p + "/") for p in BLOCKED_PATHS)


def ollama_format_refused(request):
    """Explain the gateway's bare 403 on /api/* (Ollama-format) requests."""
    log.warning("Gateway refused Ollama-format %s %s from %s",
                request.method, request.path, request.remote)
    # Ollama clients expect "error" to be a plain string.
    return web.json_response({"error": (
        f"The gateway does not accept Ollama-format requests ({request.path}). "
        f"Use the OpenAI-compatible address instead: base URL "
        f"{request.scheme}://{request.host}/v1 "
        f"(/v1/chat/completions, /v1/completions, /v1/embeddings).")},
        status=403)


# --------------------------------------------------------------------------
# /api/chat (Ollama format) <-> /v1/chat/completions
# --------------------------------------------------------------------------
IMAGE_TYPES = {"iVBOR": "png", "R0lGOD": "gif", "UklGR": "webp"}  # else jpeg
OPTION_NAMES = {"temperature": "temperature", "top_p": "top_p",
                "top_k": "top_k", "seed": "seed", "stop": "stop",
                "num_predict": "max_tokens"}


def _image_part(b64):
    kind = next((t for prefix, t in IMAGE_TYPES.items()
                 if b64.startswith(prefix)), "jpeg")
    return {"type": "image_url",
            "image_url": {"url": f"data:image/{kind};base64,{b64}"}}


def openai_messages(messages):
    out, waiting, count = [], [], 0
    for m in messages:
        msg = {"role": m.get("role"), "content": m.get("content") or ""}
        if m.get("images"):
            msg["content"] = [{"type": "text", "text": msg["content"]},
                              *map(_image_part, m["images"])]
        if m.get("tool_calls"):
            # Ollama has no call ids; results follow in the order of the calls.
            msg["tool_calls"], waiting = [], []
            for call in m["tool_calls"]:
                fn = call["function"]
                waiting.append(f"call_{count}")
                count += 1
                msg["tool_calls"].append({
                    "id": waiting[-1], "type": "function", "function": {
                        "name": fn["name"],
                        "arguments": json.dumps(fn.get("arguments") or {})}})
        if msg["role"] == "tool":
            if not waiting:
                continue        # its call was trimmed from the history
            msg["tool_call_id"] = waiting.pop(0)
        out.append(msg)
    return out


def openai_chat_request(data, cfg):
    body = {"model": cfg["model"],
            "messages": openai_messages(data.get("messages") or []),
            "stream": data.get("stream") is not False}   # Ollama's default
    if data.get("tools"):
        body["tools"] = data["tools"]
    fmt = data.get("format")
    if fmt == "json":
        body["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "response", "schema": fmt}}
    for name, value in (data.get("options") or {}).items():
        if name == "num_predict" and value <= 0:
            continue                         # Ollama's "no limit"
        if name in OPTION_NAMES:
            body[OPTION_NAMES[name]] = value
    body.update(cfg["overrides"])
    return body


def ollama_reply(cfg, content="", calls=(), finish=None, usage=None):
    """One Ollama chat object; `finish` marks the last one."""
    message = {"role": "assistant", "content": content or ""}
    if calls:
        message["tool_calls"] = []
        for fn in calls:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError("tool call arguments are not an object")
            message["tool_calls"].append(
                {"function": {"name": fn["name"], "arguments": args}})
    reply = {"model": cfg["model"], "message": message, "done": bool(finish),
             "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if finish:
        usage = usage or {}
        reply["done_reason"] = "length" if finish == "length" else "stop"
        reply["prompt_eval_count"] = usage.get("prompt_tokens") or 0
        reply["eval_count"] = usage.get("completion_tokens") or 0
    return reply


def _error_text(err):
    """OpenAI's {"error": {"message": ...}} as the plain text Ollama uses."""
    err = err.get("error", err) if isinstance(err, dict) else err
    return str(err.get("message", err) if isinstance(err, dict) else err)


async def ollama_stream(cfg, content):
    """Turn an OpenAI event stream into Ollama chat objects."""
    buf, calls, finish, usage = b"", {}, None, None
    async for chunk in content.iter_any():
        *lines, buf = (buf + chunk).split(b"\n")
        for line in lines:
            if line.startswith(b":"):
                yield ollama_reply(cfg)      # still waiting; keep client alive
            if not line.startswith(b"data:"):
                continue
            line = line[5:].strip()
            if line == b"[DONE]":
                if calls:
                    yield ollama_reply(cfg, calls=calls.values())
                yield ollama_reply(cfg, finish=finish or "stop", usage=usage)
                return
            event = json.loads(line)
            if event.get("error"):
                raise ValueError(_error_text(event))
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    yield ollama_reply(cfg, delta["content"])
                for part in delta.get("tool_calls") or []:
                    call = calls.setdefault(part.get("index", len(calls)),
                                            {"name": "", "arguments": ""})
                    for key in call:
                        call[key] += (part.get("function") or {}).get(key) or ""
    raise ValueError("the gateway's answer was cut off")


async def ollama_chat(request, data):
    cfg = request.app["cfg"]
    try:
        body = openai_chat_request(data, cfg)
    except (AttributeError, KeyError, TypeError) as e:
        return web.json_response({"error": f"invalid chat request: {e!r}"},
                                 status=400)
    resp = None
    try:
        async with request.app["session"].post(
                cfg["upstream"] + "/v1/chat/completions",
                headers=auth_headers(cfg), json=body) as up:
            if up.status != 200:
                text = await up.text()
                try:
                    text = _error_text(json.loads(text))
                except ValueError:
                    pass
                log.warning("Gateway answered %s to a translated %s",
                            up.status, request.path)
                return web.json_response({"error": text}, status=up.status)
            if not body["stream"]:
                answer = await up.json(content_type=None)
                choice = answer["choices"][0]
                message = choice["message"]
                return web.json_response(ollama_reply(
                    cfg, message.get("content"),
                    [c["function"] for c in message.get("tool_calls") or []],
                    choice.get("finish_reason") or "stop", answer.get("usage")))
            resp = web.StreamResponse(
                headers={"Content-Type": "application/x-ndjson"})
            await resp.prepare(request)
            async for reply in ollama_stream(cfg, up.content):
                await resp.write(json.dumps(reply).encode() + b"\n")
            await resp.write_eof()
            return resp
    except (ConnectionResetError, asyncio.CancelledError):
        log.info("Client disconnected during %s", request.path)
        raise
    except (ClientError, asyncio.TimeoutError, ValueError, LookupError,
            TypeError, AttributeError) as e:
        log.error("Upstream error on translated %s: %r", request.path, e)
        error = {"error": f"upstream error: {e!r}"}
        if resp is not None and resp.prepared:
            await resp.write(json.dumps(error).encode() + b"\n")
            return resp
        return web.json_response(error, status=502)


# --------------------------------------------------------------------------
# Handlers
# --------------------------------------------------------------------------
async def healthz(request):
    return web.json_response({"status": "ok",
                              "model": request.app["cfg"]["model"]})


async def model_tags(request):
    """/api/tags: list only the pinned model."""
    cfg = request.app["cfg"]
    session = request.app["session"]
    want = _norm(cfg["model"])
    try:
        async with session.get(f'{cfg["upstream"]}/api/tags',
                               headers=auth_headers(cfg)) as up:
            if up.status == 200:
                data = await up.json(content_type=None)
                models = [m for m in data.get("models", [])
                          if _norm(m.get("model") or m.get("name") or "") == want]
                if models:
                    return web.json_response({"models": models})
    except (ClientError, asyncio.TimeoutError, ValueError) as e:
        log.debug("Upstream /api/tags failed (%s); synthesizing", e)

    return web.json_response({"models": [{
        "name": cfg["model"], "model": cfg["model"],
        "modified_at": "1970-01-01T00:00:00Z", "size": 0, "digest": "",
        "details": {},
    }]})


async def openai_models(request):
    """/v1/models: list only the pinned model."""
    model = request.app["cfg"]["model"]
    return web.json_response({"object": "list", "data": [
        {"id": model, "object": "model", "created": 0, "owned_by": "library"},
    ]})


async def proxy(request):
    cfg = request.app["cfg"]
    path = request.path

    if cfg["block_management"] and _is_blocked(path):
        log.warning("Blocked %s %s", request.method, path)
        return web.json_response({"error": "endpoint disabled by proxy"},
                                 status=403)

    if request.method == "GET" and cfg["fake_model_list"]:
        if path == "/api/tags":
            return await model_tags(request)
        if path == "/v1/models":
            return await openai_models(request)

    body = await request.read()
    if body and request.method in ("POST", "PUT", "PATCH"):
        try:
            data = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            data = None
        if isinstance(data, dict):
            requested = rewrite_body(data, path, cfg)
            body = json.dumps(data).encode()
            log.info("%s %s  model %s -> %s", request.method, path,
                     requested or "(none)", cfg["model"])
            if (path == "/api/chat" and request.method == "POST"
                    and cfg["translate_chat"]):
                return await ollama_chat(request, data)

    return await forward(request, body)


async def forward(request, body):
    cfg = request.app["cfg"]
    session = request.app["session"]
    url = cfg["upstream"] + request.rel_url.path_qs

    drop = DROP_REQUEST_HEADERS | {cfg["auth_header"].lower()}
    headers = {k: v for k, v in request.headers.items()
               if k.lower() not in drop}
    headers.update(auth_headers(cfg))

    resp = None
    try:
        async with session.request(request.method, url, headers=headers,
                                   data=body or None) as up:
            if up.status == 403 and request.path.startswith("/api/"):
                return ollama_format_refused(request)
            resp = web.StreamResponse(status=up.status, reason=up.reason)
            for k, v in up.headers.items():
                if k.lower() not in DROP_RESPONSE_HEADERS:
                    resp.headers.add(k, v)
            await resp.prepare(request)
            async for chunk in up.content.iter_any():
                await resp.write(chunk)
            await resp.write_eof()
            return resp
    except (ConnectionResetError, asyncio.CancelledError):
        log.info("Client disconnected during %s", request.path)
        raise
    except (ClientError, asyncio.TimeoutError) as e:
        log.error("Upstream error on %s: %r", request.path, e)
        if resp is not None and resp.prepared:
            # Already streaming: cut the connection so the client sees an
            # error rather than a short answer that looks complete.
            if request.transport is not None:
                request.transport.close()
            return resp
        return web.json_response({"error": f"upstream error: {e!r}"},
                                 status=502)


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
async def _startup(app):
    cfg = app["cfg"]
    app["session"] = ClientSession(timeout=ClientTimeout(
        total=None, connect=cfg["connect_timeout"],
        sock_read=cfg["read_timeout"]))


async def _cleanup(app):
    await app["session"].close()


def make_app(cfg):
    app = web.Application(client_max_size=cfg["max_body_mb"] * 1024 * 1024)
    app["cfg"] = cfg
    app.on_startup.append(_startup)
    app.on_cleanup.append(_cleanup)
    app.router.add_get("/healthz", healthz)
    app.router.add_route("*", "/{tail:.*}", proxy)
    return app


def healthcheck():
    port = os.environ.get("LISTEN_PORT", "11434")
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3)
    except Exception:
        sys.exit(1)
    sys.exit(0)


def main():
    if "--healthcheck" in sys.argv:
        healthcheck()

    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    log.info("Pinning model %r -> %s (keep_alive=%r, options=%s, overrides=%s)",
             cfg["model"], cfg["upstream"], cfg["keep_alive"],
             cfg["options"] or "{}", cfg["overrides"] or "{}")
    web.run_app(make_app(cfg), host=cfg["host"], port=cfg["port"],
                access_log=log if cfg["access_log"] else None,
                print=None,
                # Drop the upstream request when the client gives up, so
                # abandoned work does not hold a place in the gateway's line.
                handler_cancellation=True)


if __name__ == "__main__":
    main()
