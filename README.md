# Lishu OCR

CPU inference with the v2 YOLO26s detection head, ResNet18 classification, a static web UI, and production deployment configuration. The detector uses automatic background polarity detection, a 416-pixel inference size, and a 0.77 confidence threshold with NMS.

## Run locally

```bash
docker compose up --build -d --wait
```

- Web: http://localhost:8080
- API readiness: http://localhost:8000/healthz
- API reference: http://localhost:8000/docs

```bash
curl --fail http://localhost:8000/recognize -F "image=@page.png"
docker compose logs --tail=100 api
docker compose down
```

Uploads are limited to 10 MiB and 20 million pixels. A single inference runs at a time; competing requests receive HTTP 503. The web UI automatically uses the local API on localhost and the production API on the public site. Both local ports bind to loopback only.

“Try an example” loads `frontend/assets/example.png` and its precomputed `example.json` without calling the recognition API. The image comes from `Sources/lishu_full_dataset/images/caoquan_bei_p227_017.png`. The JSON contains the v2 CPU model output (25 boxes). The page labels it “Example result”. Recognize can run the sample through the API again. Regenerate the JSON when updating the model or sample.

## Validation

```bash
docker compose run --rm --no-deps -v "$PWD/tests:/app/tests:ro" api python -m unittest discover -s tests -v
node --check frontend/app.js
bash tests/smoke_production.sh
```

The HTTP tests use a lightweight engine. The production smoke test uses real weights, a separate temporary Compose project, and loopback port 18080; it cleans up its containers and volumes. Tests print results to the terminal without saving reports or screenshots. See `tests/browser_smoke.cjs` for the optional Playwright command.

## Deploy

```bash
bash scripts/package_release.sh NEW_VERSION
```

The release contains a frontend ZIP, offline Docker images, versioned server configuration (including the frontend), and checksums. Production runs the frontend and API together behind Caddy on the same server. See [the deployment guide](deploy/README.md) for server, DNS, verification, and rollback steps.

The background photograph is [Rubbing of Stele for Shi Chen](https://www.metmuseum.org/art/collection/search/36445), The Metropolitan Museum of Art, object 1992.166.2a–ff (Public Domain). `frontend/assets/shichen-bei.jpg` is the museum's unmodified web image, DP363587; the faded appearance is applied with CSS.

## 训练和推理的底色处理

准备数据时保留图片原有底色。训练、微调、验证和推理通过 `scripts/polarity.py` 的 `apply_polarity(image)` 自动判断底色，目标是白底黑字。整页先判断一次，检测和分类共用该结果。单独读取的字典和通用书法单字在填充与增强前处理。命令行预测的 `--polarity` 默认为 `auto`，也可以指定 `original` 或 `invert` 做对照。

YOLO 检测头微调默认使用 `scripts/lishu_head.yaml`，直接读取 `Sources/lishu_full_dataset_v2/fine_tune_image/` 下的原图和标注。无需提前生成反色副本。训练和验证均在数据加载时处理底色，再做增强。以下示例需要新的输出目录。

```bash
python -m scripts.finetune_lishu_head --output-dir runs/lishu_head_auto
```
