#!/usr/bin/env python3
"""
Ollama pinning proxy.

Accepts Ollama-native (/api/*) and OpenAI-compatible (/v1/*) requests from
local clients, forces the model (plus optional keep_alive / options / other
fields), adds the API key, and forwards to a remote Ollama server. Responses,
including streamed NDJSON / SSE, are passed straight through.

All configuration comes from environment variables -- see README.md.
"""
import asyncio
import json
import logging
import os
import sys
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
