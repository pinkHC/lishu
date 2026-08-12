FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.12.0 torchvision==0.27.0 \
    && pip install --no-cache-dir -r requirements.txt

COPY service service
COPY scripts/predict_lishu_yolo.py scripts/predict_lishu_yolo.py
COPY scripts/predict_lishu_yolo_resnet.py scripts/predict_lishu_yolo_resnet.py
COPY models/detectors/yolo26s_char_tkh_mth1000_20ep_img1024_b8_best.pt models/detectors/yolo26s_char_tkh_mth1000_20ep_img1024_b8_best.pt
COPY models/classifiers/resnet18_aug_40ep_best.pt models/classifiers/resnet18_aug_40ep_best.pt

EXPOSE 8000

CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
