"""Exercise the standalone API and its CORS policy in process."""
import asyncio
import io
import json


import requests
from PIL import Image

from main import app, origins


async def check(path, status=200, data=None, mime="image/png", origin=None):
    files = {"file": ("sample.png", data, mime)} if data is not None else None
    method = "POST" if files else "GET"
    req = requests.Request(method, "http://localhost" + path, files=files).prepare()
    headers = [(k.lower().encode(), v.encode()) for k, v in req.headers.items()]
    if origin:
        method = "OPTIONS"
        headers.extend([(b"origin", origin.encode()), (b"access-control-request-method", b"POST")])
    scope = dict(type="http", method=method, path=path, query_string=b"",
                 scheme="http", headers=headers, http_version="1.1",
                 server=("localhost", 8000), asgi={"version": "3.0", "spec_version": "2.4"})
    events = []

    async def receive():
        return {"type": "http.request", "body": req.body or b"", "more_body": False}

    async def send(event):
        events.append(event)

    await app(scope, receive, send)
    assert events[0]["status"] == status, events[0]
    if origin:
        allowed = dict(events[0]["headers"]).get(b"access-control-allow-origin")
        assert allowed == (origin.encode() if status == 200 else None)
    print(method, path, status)
    return b"".join(event.get("body", b"") for event in events)


async def main():
    await check("/")
    await check("/predict", origin=origins.split(",")[0].strip().rstrip("/"))
    await check("/predict", 400, origin="https://untrusted.invalid")
    await check("/health")
    buf = io.BytesIO()
    Image.new("L", (300, 240), 123).save(buf, "PNG")
    for route in ("/upload", "/preprocess", "/predict"):
        result = json.loads(await check(route, 200, buf.getvalue()))
    assert result["prediction"] in ("NORMAL", "PNEUMONIA")
    assert 0 <= result["pneumonia_score"] <= 1
    await check("/predict", 400, b"invalid")
    await check("/predict", 415, b"invalid", "text/plain")
    await check("/predict", 413, bytes(5 * 1024 * 1024 + 1))
    await check("/predict", 413, bytes(6 * 1024 * 1024))


if __name__ == "__main__":
    asyncio.run(main())
