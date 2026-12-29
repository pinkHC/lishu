FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY web/requirements.txt web/requirements.lock ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        -c requirements.lock torch==2.12.0 torchvision==0.27.0 \
    && pip install --no-cache-dir -c requirements.lock -r requirements.txt

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp \
    YOLO_AUTOINSTALL=false \
    MPLCONFIGDIR=/tmp/matplotlib \
    TORCH_NUM_THREADS=2 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

COPY inference inference
COPY web/backend web/backend
COPY scripts/polarity.py scripts/polarity.py
COPY scripts/predict_lishu_yolo.py scripts/predict_lishu_yolo.py
COPY scripts/predict_lishu_yolo_resnet.py scripts/predict_lishu_yolo_resnet.py
COPY models/detectors/yolo26s_lishu_v2_head_best.pt models/detectors/yolo26s_lishu_v2_head_best.pt
COPY models/classifiers/resnet18_lishu_book.pt models/classifiers/resnet18_lishu_book.pt

RUN useradd --uid 10001 --create-home app
USER app

EXPOSE 8000

CMD ["uvicorn", "web.backend.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "120"]
