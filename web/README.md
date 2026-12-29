# 隶书识别网站

在仓库根目录执行 `cd web` 后运行下列命令。`frontend/` 提供静态页面，`backend/app.py` 提供 FastAPI 接口，调用上级目录的共享推理引擎。模型和推理代码由仓库统一维护。

## 本地启动

```bash
docker compose up --build -d --wait
curl --fail http://localhost:8000/healthz
curl --fail http://localhost:8000/recognize -F "image=@frontend/assets/example.png"
docker compose logs --tail=100 api
```

打开 [本地网页](http://localhost:8080) 或 [API 文档](http://localhost:8000/docs)。两个端口仅绑定本机。执行 `docker compose down` 停止服务。

- `GET /healthz` 返回就绪状态和版本。
- `POST /recognize` 使用 multipart 字段 `image`，返回图片尺寸、检测框、候选字、阅读顺序和 `recognized_text`。文件上限为 10 MiB，图像上限为 2000 万像素。同时只处理一个推理请求，忙时返回 HTTP 503。
- “Try an example” 直接加载 `frontend/assets/example.png` 和预计算的 `example.json`。示例来自 `../Sources/lishu_full_dataset/images/caoquan_bei_p227_017.png`，当前结果有 25 个框。点击识别按钮可重新请求 API。更换模型或示例图时应重新生成示例结果。

## 构建和测试

`docker compose build api` 从仓库根目录构建，使用 `web/Dockerfile`、本目录的依赖锁和根目录的 `.dockerignore`。后者只允许构建所需的运行时代码、依赖清单及两份模型权重。单独构建时可用 `docker build -f Dockerfile -t lishu-ocr:local ..`。

```bash
docker compose config --quiet
docker compose run --rm --no-deps -v "$PWD/tests:/app/tests:ro" api python -m unittest discover -s tests -v
node --check frontend/app.js
bash tests/smoke_production.sh
```

HTTP 单元测试使用轻量测试引擎。生产配置测试需要本地的 `lishu-ocr:local`、`caddy:2-alpine` 和 `../Sources/lishu_full_dataset/images/laizihou_keshi_p011_001.png`。它在本机 18080 端口启动独立的 Compose 项目，通过 Caddy 调用真实模型，完成后清理临时容器和卷。

浏览器测试需要启动本地网站。安装 Playwright 和 Chromium 的示例命令如下。

```bash
npm install --prefix /tmp/lishu-browser playwright
export NODE_PATH=/tmp/lishu-browser/node_modules
export PLAYWRIGHT_BROWSERS_PATH=/tmp/lishu-playwright
node "$NODE_PATH/playwright/cli.js" install chromium --only-shell
node tests/browser_smoke.cjs frontend/assets/example.png
```

## 发布

```bash
bash scripts/package_release.sh NEW_VERSION
```

每个版本使用新的目录 `dist/NEW_VERSION/`，其中包含离线镜像、服务器配置包、前端 ZIP 和校验文件。服务器配置包包含独立的 `frontend/`，解包后的部署路径不变。生产环境由 Caddy 在同一台服务器托管网页并代理 API。详见[部署及回滚说明](deploy/README.md)。

如单独使用 Netlify 托管前端，将项目基础目录设为仓库中的 `web/`，`netlify.toml` 的发布目录为 `frontend`。

## 图片来源

背景图为纽约大都会艺术博物馆收藏的 [Rubbing of Stele for Shi Chen](https://www.metmuseum.org/art/collection/search/36445)，藏品编号 1992.166.2a–ff，公有领域。`frontend/assets/shichen-bei.jpg` 为原图 DP363587，淡化效果由 CSS 实现。
