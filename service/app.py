"""Minimal HTTP API for lishu OCR inference."""

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from service.inference import InferenceEngine


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://lishu.pinkhc.blog"],
    allow_methods=["POST"],
    allow_headers=["*"],
)
engine = InferenceEngine()


@app.post("/recognize")
def recognize(image: UploadFile = File(...)):
    return engine.predict(image.file.read())
