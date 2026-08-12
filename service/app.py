"""Minimal HTTP API for lishu OCR inference."""

from fastapi import FastAPI, File, UploadFile

from service.inference import InferenceEngine


app = FastAPI()
engine = InferenceEngine()


@app.post("/recognize")
def recognize(image: UploadFile = File(...)):
    return engine.predict(image.file.read())
