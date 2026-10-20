"""HTTP API with bounded uploads and one shared CPU inference engine."""

from contextlib import asynccontextmanager
import logging
import os
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from service.inference import ImageTooLarge, InferenceEngine, InvalidImage


logger = logging.getLogger("uvicorn.error")


class UploadLimitMiddleware:
    """Bound the entire multipart body, including requests without Content-Length."""

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/recognize":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        try:
            length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            return await JSONResponse({"detail": "无效的请求长度"}, status_code=400)(scope, receive, send)
        if length > self.max_bytes:
            return await JSONResponse({"detail": "上传图片过大"}, status_code=413)(scope, receive, send)
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.max_bytes:
                raise HTTPException(status_code=413, detail="上传图片过大")
            return message

        await self.app(scope, limited_receive, send)


def positive_env(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def create_app(engine_factory=None) -> FastAPI:
    max_upload = positive_env("MAX_UPLOAD_BYTES", 10 * 1024 * 1024)
    max_pixels = positive_env("MAX_IMAGE_PIXELS", 20_000_000)
    threads = positive_env("TORCH_NUM_THREADS", 2)
    origins = [origin.strip() for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "https://lishu.pinkhc.blog,http://localhost:8080,http://127.0.0.1:8080",
    ).split(",") if origin.strip()]
    factory = engine_factory or (lambda: InferenceEngine(max_pixels=max_pixels, threads=threads))
    gate = Lock()

    @asynccontextmanager
    async def lifespan(application):
        application.state.engine = await run_in_threadpool(factory)
        logger.info("OCR models ready; max_upload=%s max_pixels=%s threads=%s", max_upload, max_pixels, threads)
        try:
            yield
        finally:
            application.state.engine = None

    application = FastAPI(title="Lishu OCR", version=os.getenv("APP_VERSION", "local"), lifespan=lifespan)
    application.state.engine = None
    # Allow 64 KiB for the multipart envelope in addition to the image limit.
    application.add_middleware(UploadLimitMiddleware, max_bytes=max_upload + 65536)
    # CORS wraps upload errors too, so browsers can display their messages.
    application.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])

    @application.get("/healthz")
    async def healthz(request: Request):
        if request.app.state.engine is None:
            raise HTTPException(status_code=503, detail="模型尚未就绪")
        return {"status": "ok", "version": application.version}

    @application.post("/recognize")
    async def recognize(request: Request, image: UploadFile = File(...)):
        if request.app.state.engine is None:
            raise HTTPException(status_code=503, detail="模型尚未就绪")
        if not gate.acquire(blocking=False):
            raise HTTPException(status_code=503, detail="服务正在识别其他图片，请稍后重试", headers={"Retry-After": "3"})
        started = perf_counter()
        try:
            data = await image.read(max_upload + 1)
            if len(data) > max_upload:
                raise HTTPException(status_code=413, detail="上传图片过大，请压缩后重试")
            if not data:
                raise HTTPException(status_code=422, detail="请选择非空图片")
            result = await run_in_threadpool(request.app.state.engine.predict, data)
            logger.info("OCR completed boxes=%s elapsed=%.3fs", result["num_boxes"], perf_counter() - started)
            return result
        except ImageTooLarge as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except InvalidImage as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("OCR inference failed")
            raise HTTPException(status_code=500, detail="识别失败，请稍后重试") from exc
        finally:
            gate.release()
            await image.close()

    return application


app = create_app()
