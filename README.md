# Lishu OCR

本项目从隶书碑帖图片生成释文。YOLO26s 检测单字，ResNet18 给出每个字的前五个候选，程序按竖排从右到左整理首选字。默认 CPU 推理使用 V2 检测头、416 像素输入、0.77 置信度阈值和 0.7 NMS IoU 阈值。

网站的启动、接口、测试和发布步骤见 [web/README.md](web/README.md)。在仓库根目录执行 `cd web` 后即可用 `docker compose up --build -d --wait` 启动。

## 项目结构

| 目录 | 用途 |
|---|---|
| `Sources/` | 本地数据，包括 V2 碑帖、字典单字和通用书法数据集 |
| `models/` | 检测与分类权重 |
| `scripts/` | 数据提取、训练、微调、命令行预测与评估 |
| `inference/` | 共享推理引擎及模型加载代码 |
| `tests/` | 底色处理和推理测试 |
| `runs/` | 本地训练记录与评估输出 |
| `web/` | 前后端、Docker、网站测试和发布工具 |

## 独立推理

在仓库根目录使用已安装 PyTorch、torchvision、Ultralytics、Pillow 和 NumPy 的 Python 环境。核心推理无需启动 HTTP 服务。处理多张图片时可以复用同一个引擎。

```python
from pathlib import Path
from inference.engine import InferenceEngine

engine = InferenceEngine()
result = engine.predict(Path("web/frontend/assets/example.png").read_bytes())
print(result["recognized_text"])
```

## 本地验证与完整 V2 评估

```bash
python -m unittest discover -s tests -v
python -m scripts.eval_lishu_v2 runs/v2_eval_new
```

评估需要本地的 `Sources/lishu_full_dataset_v2/`、释文表和 `fine_tune_image/` 标注。请指定尚不存在的输出目录。脚本分别统计微调页、验证页和留出页的整页字符错误率。使用 `--rescore` 可在同一目录复用已有预测重新评分。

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
