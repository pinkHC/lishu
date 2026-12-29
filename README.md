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

## ResNet18 隶书微调

服务、Docker 镜像和分类命令默认加载 `models/classifiers/resnet18_lishu_book.pt`。旧权重 `resnet18_aug_40ep_best.pt` 仍保留在仓库，用于对照和复训。检测器及其参数保持不变。

|评测范围|原模型 Top-1|微调后 Top-1|原模型 Top-5|微调后 Top-5|
|---|---:|---:|---:|---:|
|同作品留页，YOLO 匹配框|0/7|4/7|0/7|5/7|
|跨作品留页，YOLO 匹配框|3/75|29/75|8/75|44/75|
|两组留页，直接使用标注框|7/109|42/109|12/109|69/109|
|原书法测试集|11861/13818|11929/13818|13314/13818|13374/13818|

六张测试页沿用 v2 的检测数据划分。将 YOLO 框与标注框按 IoU 从高到低一对一匹配，阈值为 0.5。109 个可评分标注中有 82 个匹配成功。表中匹配框结果只衡量这部分的分类，未计漏检、多检和阅读顺序。字头和拓片释文为目视初标，未经过独立复核。跳过问号和字表外字符。书中可能收录同源碑刻，尚未逐字排除相同字形。样本量小，结果仅供项目内比较。

### 本地复现

从仓库根目录运行。训练需要本地的 Sources、原训练 split.csv 和 CUDA。使用 Python 3.12、PyTorch 2.12、torchvision 0.27、PyMuPDF 1.28.0、OpenCV 4.13.0 及项目推理依赖。

```bash
python -m scripts.extract_lishu_book
python -m scripts.finetune_lishu_classifier
python -m scripts.eval_lishu_boxes
```

- 提取脚本从《实用隶书字汇》第 87 个物理页开始，按竖栏和圆形字头切分。单字图平铺在 `Sources/lishu_book/images/`，从 `000000.png` 开始编号，均为 128×128 灰度 PNG。上级目录的 `labels.csv` 记录文件名、候选字头、PDF 物理页码和裁剪框（按 1200×1720 页面坐标）。`entries.json` 和字头预览也保存在该目录。已有数据集时可跳过提取步骤。微调脚本直接读取该目录的 `labels.csv` 和 PNG，筛选后将图片编号和类别 ID 写入 `Sources/lishu_book/selected.json`。另两本的字形与释文排版不适用这套规则。
- `scripts/lishu_labels/heads.txt` 按预览顺序每行 20 个字头，末行 12 个。`rubbings.txt` 按 PDF 物理页和 annotations.json 中的框顺序记录。若位置索引校验失败，需核对预览和标签顺序。为减少错标，仅保留旧模型前五候选含字头的图块。这会偏向旧模型已经能识别的样本。
- 训练使用 11,348 张字汇图（2,131 类）、544 个拓片训练框和原训练集随机抽取的 18,000 张图。仅更新 layer2 至 layer4，冻结批归一化统计量和分类头。加入几何扰动、多尺度斑驳噪声、标签平滑和权重衰减。
- 每轮比较三种新旧权重比例，原验证子集准确率最多允许下降 1 个百分点，按拓片验证集 Top-1 选优，连续三轮无提升则停止。本次第六轮完整微调权重最佳，拓片验证框从 43/128 提升到 89/128。原验证子集从 3445/4000 到 3454/4000。
- 复训结果见 `runs/lishu_classifier/metrics.json`，每组三个数字依次为 Top-1 命中数、Top-5 命中数、总数。仅当 best_epoch 大于零时，本轮才会更新 `runs/lishu_classifier/best.pt`。同框评测默认比较仓库中的新旧权重，可加 `--candidate runs/lishu_classifier/best.pt` 评测复训结果。输出见 `runs/lishu_classifier/detected.json`。
