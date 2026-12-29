"""Exercise the HTTP contract without loading model weights or extra test packages."""

import asyncio
from io import BytesIO
import json
from threading import Event
import unittest
from unittest.mock import patch

from PIL import Image

from web.backend.app import create_app
from inference.engine import ImageTooLarge, InvalidImage, decode_image


def png(size=(8, 8)):
    stream = BytesIO()
    Image.new("RGB", size, "white").save(stream, format="PNG")
    return stream.getvalue()


def multipart(data):
    return (
        b'--ocr-test\r\nContent-Disposition: form-data; name="image"; filename="page.png"\r\n'
        b'Content-Type: image/png\r\n\r\n' + data + b'\r\n--ocr-test--\r\n'
    )


async def request(app, path="/recognize", data=None, headers=None, chunks=None):
    body = b"" if data is None else multipart(data)
    base_headers = [(b"host", b"test"), (b"origin", b"http://localhost:8080")]
    if data is not None:
        base_headers.append((b"content-type", b"multipart/form-data; boundary=ocr-test"))
    if headers:
        base_headers.extend(headers)
    incoming = list(chunks) if chunks is not None else [body]
    sent = []

    async def receive():
        if not incoming:
            return {"type": "http.disconnect"}
        return {"type": "http.request", "body": incoming.pop(0), "more_body": bool(incoming)}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "GET" if data is None and path == "/healthz" else "POST",
        "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
        "root_path": "", "headers": base_headers, "client": ("127.0.0.1", 1234), "server": ("test", 80),
    }
    await app(scope, receive, send)
    start = next(message for message in sent if message["type"] == "http.response.start")
    response_body = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
    return start["status"], dict(start["headers"]), json.loads(response_body)


class Engine:
    def predict(self, data):
        image = decode_image(data, max_pixels=256)
        return {"recognized_text": "", "image_width": image.width, "image_height": image.height, "num_boxes": 0, "boxes": []}


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_readiness_tracks_lifespan(self):
        app = create_app(Engine)
        self.assertEqual((await request(app, "/healthz"))[0], 503)
        async with app.router.lifespan_context(app):
            self.assertEqual((await request(app, "/healthz"))[0], 200)
        self.assertEqual((await request(app, "/healthz"))[0], 503)

    async def test_valid_image_and_cors(self):
        app = create_app(Engine)
        async with app.router.lifespan_context(app):
            code, headers, result = await request(app, data=png())
        self.assertEqual(code, 200)
        self.assertEqual(headers[b"access-control-allow-origin"], b"http://localhost:8080")
        self.assertEqual(result["image_width"], 8)
        self.assertEqual(result["boxes"], [])

    async def test_reject_invalid_empty_and_oversized_pixels(self):
        app = create_app(Engine)
        async with app.router.lifespan_context(app):
            for data, expected in [(b"", 422), (b"not an image", 422), (png((20, 20)), 413)]:
                self.assertEqual((await request(app, data=data))[0], expected)
            self.assertEqual((await request(app, data=png()))[0], 200)

    async def test_file_limit_even_with_small_multipart_body(self):
        with patch.dict("os.environ", {"MAX_UPLOAD_BYTES": "32"}):
            app = create_app(Engine)
        async with app.router.lifespan_context(app):
            self.assertEqual((await request(app, data=png()))[0], 413)

    async def test_total_limit_with_content_length_and_streamed_body(self):
        with patch.dict("os.environ", {"MAX_UPLOAD_BYTES": "32"}):
            app = create_app(Engine)
        async with app.router.lifespan_context(app):
            status, headers, _ = await request(app, data=png(), headers=[(b"content-length", b"999999")])
            self.assertEqual(status, 413)
            self.assertIn(b"access-control-allow-origin", headers)
            body = multipart(b"x" * 70_000)
            result = await request(app, data=b"", chunks=[body[:100], body[100:]])
            self.assertEqual(result[0], 413)

    async def test_busy_request_is_rejected_and_health_stays_responsive(self):
        started, release = Event(), Event()

        class BlockingEngine(Engine):
            def predict(self, data):
                started.set()
                if not release.wait(5):
                    raise RuntimeError("test timed out")
                return super().predict(data)

        app = create_app(BlockingEngine)
        async with app.router.lifespan_context(app):
            first = asyncio.create_task(request(app, data=png()))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                self.assertEqual((await request(app, "/healthz"))[0], 200)
                code, headers, _ = await request(app, data=png())
                self.assertEqual(code, 503)
                self.assertEqual(headers[b"retry-after"], b"3")
            finally:
                release.set()
                self.assertEqual((await first)[0], 200)
            self.assertEqual((await request(app, data=png()))[0], 200)

    async def test_internal_error_is_sanitized_and_does_not_lock_engine(self):
        class FailingEngine(Engine):
            def predict(self, data):
                raise RuntimeError("internal model path")

        app = create_app(FailingEngine)
        async with app.router.lifespan_context(app):
            with self.assertLogs("uvicorn.error", level="ERROR"):
                for _ in range(2):
                    code, _, body = await request(app, data=png())
                    self.assertEqual(code, 500)
                    self.assertNotIn("internal model path", body["detail"])


class DecodeTests(unittest.TestCase):
    def test_ultralytics_cannot_replace_upload_decoder(self):
        # Simulate the global Pillow monkey-patch installed when the real engine starts.
        with patch.object(Image, "open", side_effect=RuntimeError("optional HEIF dependency")):
            with self.assertRaises(InvalidImage):
                decode_image(b"invalid", 100)

    def test_invalid_data(self):
        with self.assertRaises(InvalidImage):
            decode_image(b"invalid", 100)

    def test_pixel_limit(self):
        with self.assertRaises(ImageTooLarge):
            decode_image(png((20, 20)), 100)

    def test_exif_orientation_matches_browser(self):
        stream = BytesIO()
        image = Image.new("RGB", (8, 12), "white")
        exif = Image.Exif()
        exif[274] = 6
        image.save(stream, format="JPEG", exif=exif)
        self.assertEqual(decode_image(stream.getvalue(), 100).size, (12, 8))


if __name__ == "__main__":
    unittest.main()
