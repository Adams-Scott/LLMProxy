"""Runs proxy.py against a small fake gateway: python -m unittest -v"""
import asyncio
import json
import os
import socket
import sys
import unittest

from aiohttp import ClientPayloadError, ClientSession, ClientTimeout, web

PROXY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proxy.py")
READ_TIMEOUT = 1
ALLOWED = {("GET", "/v1/models"), ("POST", "/v1/chat/completions"),
           ("POST", "/v1/completions"), ("POST", "/v1/embeddings")}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def openai_error(status, message):
    return web.json_response({"error": {
        "message": message, "type": "invalid_request_error",
        "code": "refused"}}, status=status)


class FakeGateway:
    """`_wait` and `_die` in the request body control the fake."""

    def __init__(self):
        self.seen, self.finished, self.dropped = [], 0, 0

    async def handle(self, request):
        raw = await request.read()
        if request.headers.get("Authorization") != "Bearer test-key":
            return openai_error(401, "bad key")
        if (request.method, request.path) not in ALLOWED:
            return openai_error(403, "address not allowed")
        data = json.loads(raw)
        self.seen.append(data)
        if "https://" in json.dumps(data.get("messages", "")):
            return openai_error(400, "picture links are refused")
        try:
            return await self.answer(request, data)
        except (asyncio.CancelledError, ConnectionResetError):
            self.dropped += 1
            raise

    async def answer(self, request, data):
        wait = data.get("_wait", 0)
        if not data.get("stream"):
            await asyncio.sleep(wait)
            self.finished += 1
            return web.json_response({"model": data["model"]})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for _ in range(int(wait / 0.25)):
            await resp.write(b": waiting for the model\n\n")
            await asyncio.sleep(0.25)
        if data.get("_die"):
            request.transport.close()
            return resp
        await resp.write(b'data: {"choices":[]}\n\ndata: [DONE]\n\n')
        self.finished += 1
        return resp


class ProxyTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.gw = FakeGateway()
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self.gw.handle)
        self.runner = web.AppRunner(app, handler_cancellation=True)
        await self.runner.setup()
        gw_port, port = free_port(), free_port()
        await web.TCPSite(self.runner, "127.0.0.1", gw_port).start()
        self.addAsyncCleanup(self.runner.cleanup)

        self.base = f"http://127.0.0.1:{port}"
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, PROXY, stderr=asyncio.subprocess.DEVNULL,
            env={**os.environ, "UPSTREAM_URL": f"http://127.0.0.1:{gw_port}",
                 "API_KEY": "test-key", "MODEL": "Default",
                 "LISTEN_HOST": "127.0.0.1", "LISTEN_PORT": str(port),
                 "READ_TIMEOUT": str(READ_TIMEOUT)})
        self.addAsyncCleanup(self.stop_proxy)
        self.http = ClientSession(timeout=ClientTimeout(total=10))
        self.addAsyncCleanup(self.http.close)
        for _ in range(100):
            try:
                async with self.http.get(self.base + "/healthz"):
                    return
            except OSError:
                await asyncio.sleep(0.05)
        self.fail("proxy did not start")

    async def stop_proxy(self):
        self.proc.terminate()
        await self.proc.wait()

    async def post(self, path, **body):
        async with self.http.post(self.base + path, json=body) as r:
            return r.status, await r.text()

    async def test_body_passes_through_with_pinned_model(self):
        body = {"messages": [{"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": "data:image/png;base64,AAAA"}}]}],
                "response_format": {"type": "json_schema", "json_schema": {}},
                "tools": [{"type": "function", "function": {"name": "f"}}]}
        status, _ = await self.post("/v1/chat/completions", model="x", **body)
        self.assertEqual(status, 200)
        self.assertEqual(self.gw.seen, [{**body, "model": "Default"}])

    async def test_embeddings(self):
        status, _ = await self.post("/v1/embeddings", model="x", input="a")
        self.assertEqual(status, 200)
        self.assertEqual(self.gw.seen, [{"input": "a", "model": "Default"}])

    async def test_ollama_format_names_v1_address(self):
        for path in ("/api/chat", "/api/generate", "/api/embed", "/api/show"):
            status, text = await self.post(path, model="x")
            self.assertEqual(status, 403)
            self.assertIn(self.base + "/v1", json.loads(text)["error"])
        async with self.http.get(self.base + "/api/version") as r:
            self.assertEqual(r.status, 403)
            self.assertIn(self.base + "/v1", (await r.json())["error"])

    async def test_openai_error_unchanged(self):
        status, text = await self.post("/v1/chat/completions", messages=[
            {"role": "user", "content": "https://example.com/a.png"}])
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(text)["error"], {
            "message": "picture links are refused",
            "type": "invalid_request_error", "code": "refused"})

    async def test_wait_within_read_timeout(self):
        status, _ = await self.post("/v1/chat/completions",
                                    _wait=READ_TIMEOUT * 0.6)
        self.assertEqual(status, 200)

    async def test_wait_beyond_read_timeout(self):
        status, _ = await self.post("/v1/chat/completions",
                                    _wait=READ_TIMEOUT * 2)
        self.assertEqual(status, 502)

    async def test_comment_lines_keep_long_stream_open(self):
        status, text = await self.post("/v1/chat/completions", stream=True,
                                       _wait=READ_TIMEOUT * 2)
        self.assertEqual(status, 200)
        self.assertIn(": waiting for the model\n\n", text)
        self.assertTrue(text.endswith("data: [DONE]\n\n"))

    async def test_broken_stream_is_an_error(self):
        with self.assertRaises(ClientPayloadError):
            await self.post("/v1/chat/completions", stream=True, _wait=0.5,
                            _die=True)

    async def test_abandoned_request_is_dropped_upstream(self):
        for stream in (False, True):
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(self.post(
                    "/v1/chat/completions", stream=stream, _wait=0.9), 0.3)
        await asyncio.sleep(1)
        self.assertEqual((self.gw.finished, self.gw.dropped), (0, 2))


if __name__ == "__main__":
    unittest.main()
