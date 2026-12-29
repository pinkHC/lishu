# 隶书识别部署

前端与识别 API 部署在同一台服务器：Caddy 提供静态网页、反向代理和自动 HTTPS，Docker Compose 管理两个容器。无需额外的前端托管服务。

当前服务器为 `47.84.19.193`，部署目录为 `/opt/lishu/deploy`。API 运行 Docker Hub 上的 `pinkhc/lishu-ocr:20261229-v2-book1`，生产配置按镜像摘要固定。可先通过 http://47.84.19.193 访问和识别，正式域名为 https://lishu.pinkhc.blog，独立 API 域名为 https://lishu-api.pinkhc.blog。

## 域名解析

在域名当前的权威 DNS 托管平台添加：

| 类型 | 名称 | 值 |
|---|---|---|
| A | `lishu` | `47.84.19.193` |
| A | `lishu-api` | `47.84.19.193` |

本次查询到 `pinkhc.blog` 使用 `dns1.p06.nsone.net` 等 Netlify/NS1 名称服务器。域名虽在 Porkbun 注册，解析记录应在当前 DNS 托管平台添加。只需新增上述子域名记录，现有博客记录保持原样。

DNS 生效且 TCP 80/443 可达后，Caddy 自动申请并续期证书。证书保存在 `caddy_data` 卷。没有公网 IPv6 时，无需添加 AAAA 记录。

## 服务器配置与启动

目录包含 `compose.prod.yaml`、`Caddyfile`、`.env` 和 `frontend/`；后者放置 `index.html`、`app.js`、`styles.css`、`_headers` 和 `assets/`。Caddy 的响应头由 `Caddyfile` 配置。

`.env` 使用以下部署值：

```dotenv
LISHU_IMAGE=pinkhc/lishu-ocr@sha256:184345456b6b15767f7ea32db9ab1a3eb2f540f5067e63457620b80cb262e5c2
APP_VERSION=20261229-v2-book1
CADDY_IMAGE=lishu-caddy:20261018-release1
API_DOMAIN=lishu-api.pinkhc.blog
FRONTEND_DOMAIN=lishu.pinkhc.blog
PREVIEW_HOST=47.84.19.193
FRONTEND_ORIGIN=https://lishu.pinkhc.blog
TORCH_NUM_THREADS=2
API_CPUS=2.0
API_MEMORY=3g
```

镜像需要事先拉取或通过离线包加载。私有仓库拉取需要认证；本次部署临时使用登录配置，拉取结束后已删除该配置。

```bash
cd /opt/lishu/deploy
docker compose -f compose.prod.yaml config --quiet
docker compose -f compose.prod.yaml up -d --pull never --wait
docker compose -f compose.prod.yaml ps
curl --fail http://47.84.19.193/healthz
# 域名解析生效后：
curl --fail https://lishu-api.pinkhc.blog/healthz
```

API 8000 端口仅在容器网络内开放，公网仅使用 Caddy 的 80/443。API 限制为 2 CPU、3 GiB，一次处理一个识别请求，忙时返回 503；上传限制为 10 MiB、2000 万像素。模型启动时加载，用户上传的图片和识别结果不长期保存。

## 验证与维护

浏览器打开网站，上传碑帖，确认识别文字、候选字和红框正常。HTTP IP 入口通过同源 `/recognize` 代理；正式 HTTPS 网页调用独立 API 域名。

```bash
cd /opt/lishu/deploy
docker compose -f compose.prod.yaml logs --tail=100 api caddy
# 更新镜像或环境变量后：
docker compose -f compose.prod.yaml up -d --pull never --wait
# 只修改 Caddyfile 后：
docker compose -f compose.prod.yaml exec -T caddy caddy reload --config /etc/caddy/Caddyfile --adapter caddyfile
# 停止服务，保留证书卷：
docker compose -f compose.prod.yaml down
```

更新前保留旧镜像、`.env` 和随模型更新的静态示例。`20261229-v2-book1` 的回滚备份在服务器部署目录的 `releases/20261229-v2-book1/`，其中 `.env.previous` 与 `example.previous.json` 对应 `20261224-v2-head1`。回滚时恢复 `.env` 和 `frontend/assets/example.json`，再用 `docker compose -f compose.prod.yaml up -d --no-deps --pull never --wait api` 重建 API。前端可直接更新 `frontend/` 中的文件。日志已配置轮转，服务已配置重启策略，健康检查本身不会自动重启仍在运行的异常进程。

## 本地与离线发布

从仓库根目录执行 `cd web`，再执行 `docker compose up --build -d --wait`。网页为 http://localhost:8080，健康检查为 http://localhost:8000/healthz。

在 `web/` 执行 `bash scripts/package_release.sh NEW_VERSION`，在 `web/dist/NEW_VERSION/` 生成四个文件，包括 `images.tar.gz`、`server-config.tar.gz`、`frontend.zip`、`SHA256SUMS`。服务器配置包会包含静态前端；ZIP 可供独立静态托管使用。旧发布包保持原样，当前同机部署应使用本目录中的新配置或重新打包的新版本。

离线部署时校验 `SHA256SUMS`，执行 `docker load -i images.tar.gz`、`tar -xzf server-config.tar.gz`，进入 `lishu-deploy` 后将 `.env.example` 复制为 `.env`。离线镜像使用包内的本地标签，按实际服务器设置 `PREVIEW_HOST` 后启动。导出的镜像为 `linux/amd64`，目标服务器需要 x86_64。

当前源码默认自动判断底色，按竖排从右向左排序。已发布的 `20261229-v2-book1` 镜像仍使用固定反色。分类器限于已训练的字类，仍可能漏字或错字。
