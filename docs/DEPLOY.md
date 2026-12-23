# 药明白 · 云上部署手册（腾讯云 / Docker）

> 目标：答辩（2026-12-25 周五早）前把「药明白」部署到一台公网可访问的 Linux 服务器，现场用手机/电脑打开 `http://<服务器IP>:8080` 演示。
> 单容器形态：Go 后端 + Python 图像引擎（OCR / 预处理 / 质量判定 / 语义判定 / TTS）+ React 前端静态资源；默认 JSON 知识库，不依赖 MySQL。

## 0. 一句话流程

```bash
# ① 本地：打包语义模型权重（147MB，未入库）
tar -czf /tmp/yaomingbai-semantic-model.tar.gz -C models semantic
# ② 本地：同步代码（不含大文件）到服务器
rsync -avz --exclude '.git' --exclude 'image-engine' --exclude 'models/qwen-base' \
  --exclude 'models/qwen-lora' --exclude 'dataset' --exclude 'reports' --exclude 'tools' \
  --exclude 'testdata' --exclude 'storage' --exclude 'web/node_modules' --exclude 'web/dist' \
  --exclude '.env' ./ ubuntu@<服务器IP>:~/yaomingbai/
# ③ 本地：上传语义模型权重
scp /tmp/yaomingbai-semantic-model.tar.gz ubuntu@<服务器IP>:~/yaomingbai/
# ④ 服务器：解压权重 + 配置 + 构建启动
ssh ubuntu@<服务器IP>
cd ~/yaomingbai && tar -xzf yaomingbai-semantic-model.tar.gz
cd deploy && cp ../.env.example .env && vim .env    # 只填 ZHIPU_API_KEY
docker compose up -d --build
```

## 1. 服务器要求

| 项 | 要求 |
|---|---|
| 系统 | Ubuntu 22.04 / 24.04 或 TencentOS Server 3（x86_64 或 arm64 均可） |
| 配置 | 建议 **2 核 4 GB** 起（PaddleOCR + PyTorch 常驻约 1.5–2 GB；2 GB 内存需加 swap，见 §5） |
| 磁盘 | ≥ 20 GB 空闲（镜像约 2 GB + pip 缓存 + OCR 模型约 0.2 GB + 上传产物） |
| 软件 | Docker 24+ 与 Compose v2 插件（`docker compose version` 可用） |
| 网络 | 服务器能访问公网（拉基础镜像、pip 源、PaddleOCR 模型下载、智谱 API、Edge-TTS） |
| 端口 | 安全组 / 防火墙放行 TCP **8080**（若 8080 被占用改映射端口，见 §5） |

腾讯云操作提醒：

- 轻量应用服务器：控制台 → 服务器 → **防火墙** → 添加规则 `TCP 8080 允许 0.0.0.0/0`。
- 云服务器 CVM：控制台 → 安全组 → 入站规则添加 `TCP 8080`。
- 系统内如启用 `ufw`：`sudo ufw allow 8080/tcp`。

### 1.1 安装 Docker（如服务器尚未安装）

```bash
# Ubuntu（Debian 系通用官方脚本；腾讯云镜像源也可：apt install -y docker.io docker-compose-v2）
curl -fsSL https://get.docker.com | sudo sh
sudo systemctl enable --now docker
# 免 sudo 运行（重新登录后生效）
sudo usermod -aG docker $USER
docker --version && docker compose version
```

### 1.2 国内拉镜像慢 / 超时

```bash
sudo mkdir -p /etc/docker
sudo tee /etc/docker/daemon.json >/dev/null <<'EOF'
{
  "registry-mirrors": ["https://mirror.ccs.tencentyun.com"]
}
EOF
sudo systemctl restart docker
```

## 2. 上传前需要知道的三个模型

| 模型 | 路径 | 是否入库 | 云上处理 |
|---|---|---|---|
| ① 图像质量判定 MobileNetV3-Small（6 MB） | `models/quality/quality_mobilenetv3_small.pt` | ✅ 在 git | Dockerfile 自动 COPY 进镜像 |
| ② 语义一致性 rbt3（147 MB） | `models/semantic/model.safetensors` | ❌ 超 GitHub 100 MB 限制 | **必须**按 §0 ②③ 上传后解压到 `models/semantic/`，Dockerfile 构建时会校验 |
| ③ Qwen2.5-0.5B + LoRA（基座 942 MB + adapter 13 MB） | `models/qwen-base/`、`models/qwen-lora/` | 基座 ❌ / adapter ✅ | 仅离线对比实验，**不参与线上主链路**，不打入镜像、不上传 |

> 构建时 `RUN test -s ...` 会断言两个模型权重存在，缺了直接报错并提示，不会产出「语义校验静默失效」的坏镜像。
> 如果你不想在构建上下文里放 147 MB，也可先构建（会因断言失败）——推荐还是按上面流程把权重复制到 `models/semantic/` 再构建。

## 3. 构建与启动（服务器上）

```bash
cd ~/yaomingbai/deploy
cp ../.env.example .env
vim .env      # 至少填写 ZHIPU_API_KEY=你的智谱key
```

`deploy/.env` 里会被 compose 读取的变量（其余行留空/默认即可，IMAGE_ENGINE_PY、SCRIPTS_DIR、DATA_DIR、SEED_FILE 等由 Dockerfile 内置）：

```ini
ZHIPU_API_KEY=xxxxxxxx
ZHIPU_MODEL=glm-4-flash
ZHIPU_BASE=https://open.bigmodel.cn/api/paas/v4
KB_BACKEND=json
```

构建并启动：

```bash
docker compose up -d --build        # 首次构建约 10–20 分钟（npm ci + Go 编译 + pip 装 paddle/torch CPU）
docker compose logs -f app          # Ctrl-C 退出日志跟踪
```

启动日志正常应出现：

```
知识库: JSON 实现，已加载 15 条说明书（/app/data/seed_drugs.json）
药明白服务已启动: http://127.0.0.1:8080
图像引擎: python | 引擎目录: /app/engine
```

> 首次启动 OCR 常驻引擎会自动下载 PP-OCRv4 检测/识别模型（约 15–30 MB，缓存到卷 `/root/.paddlex`，之后再启动秒起）。下载期间页面上传会排队，属正常。

## 4. 验收（5 条都过才算部署成功）

```bash
# 4.1 健康检查
curl -s http://127.0.0.1:8080/api/health
# 预期：{"status":"ok"}

# 4.2 容器健康状态（等待 healthy）
docker compose ps

# 4.3 前端首页（200 且返回 index.html）
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8080/

# 4.4 公网访问：本地浏览器打开 http://<服务器IP>:8080，能看到「药明白」上传页

# 4.5 上传一张实拍图端到端（服务器上）
scp（或 rsync）一张实拍图到服务器，如 1cd492...jpg，然后：
curl -s -F "image=@~/1cd4.jpg" http://127.0.0.1:8080/api/upload      # 返回 {"task_id":"..."}
sleep 30 && curl -s http://127.0.0.1:8080/api/result/<task_id>      # status=success，含 dosage/contraindication/语义字段
```

期望结果参考（与 Step 5 本机端到端一致）：

| 测试图 | 预期 |
|---|---|
| `dataset/real_photos/1cd492110d54d57fca5b5fc295083f07.jpg`（咽炎片） | success；药名「咽炎片」；用法用量/禁忌 `ok=true`；语义 prob ≈ 0.975 / 0.957 一致 |
| `dataset/real_photos/e27461b59f505bf9ad16f1045d8aaa88.jpg`（谷维素片） | success；药名「谷维素片」；两字段 `ok=true`；语义 prob ≈ 0.982 / 0.772 |
| `dataset/real_photos/e9e244cfcdeef764de5cd3ef94707b19.jpg`（999 感冒灵） | success；药名「感冒灵颗粒」；语义一致；两字段可能 `ok=false` +「以说明书原文为准」（seed 知识库为节选，正常） |
| `dataset/images/test/blur/09_blur_0.jpg`（拍糊图） | failed；提示「照片拍糊了，请拿稳手机、对准焦点后重拍」（质量模型 conf≈0.977） |
| 单张耗时 | 首次请求 25–45 s（OCR/模型冷启动），预热后约 18–30 s |

**语义模型自检**（万一页面语义徽标不出现，先跑这个）：

```bash
docker compose exec app python -c "import sys; sys.path.insert(0,'/app/engine'); import semantic_verify as s; print(s.judge([{'field':'dosage','a':'口服。一次2粒，一日3次。','b':'每次吃2粒，每天吃3次。'}]))"
# 预期 ok=true, prob≈0.98, entity_ok=true, consistent=true
```

## 5. 排障

| 现象 | 排查 / 处理 |
|---|---|
| `docker compose up` 报 `permission denied` | 当前用户未加入 docker 组：`sudo usermod -aG docker $USER` 后重新登录；或命令前加 `sudo` |
| 构建报「缺少自训模型权重」 | `ls -la ~/yaomingbai/models/semantic/model.safetensors` 是否存在且约 147 MB；不在就重做 §0 ①③ 并解压 |
| 构建时 pip 下载超时 | 重试 `docker compose build`（已下载层会复用）；确认 `daemon.json` 镜像源已配、服务器能出网 |
| 拉 `node:22-alpine` / `python:3.12-slim` 超时 | 配 §1.2 镜像加速后 `docker compose build` |
| 页面能开但上传一直「处理中」/容器重启 | 内存不足：用 `dmesg` 末尾看 OOM。加 swap 后重试：`sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile`；或升配 4 GB |
| OCR 模型下载失败（日志 `ConnectTimeout` / `Download` 报错） | `docker compose restart app` 重试；检查出网；已下载的会缓存在 `paddlex_models` 卷 |
| 8080 端口被占用 | 用 `ss -lntp` 查看占用进程；改 `deploy/docker-compose.yml` 的 `ports` 为 `"18080:8080"`（或 `"80:8080"`），重新 `docker compose up -d` |
| 语义徽标不显示 | 跑 §4「语义模型自检」；若报错看日志里 `[semantic]` 行（语义校验失败是 fail-open，不阻断主流程） |
| 语音没声音 | Linux 容器没有本地 SAPI/say，TTS 只能走 Edge-TTS，需服务器出网；浏览器需先点击页面上的播放按钮（自动播放策略） |
| 上传 30 s 没出结果 | 先看是否首次冷启动；刷新页面重新上传；`docker compose logs --tail 100 app` |
| 智谱 API 报 401/超时 | 核对 `deploy/.env` 的 `ZHIPU_API_KEY` 是否有效、有无余额；`docker compose up -d` 重新注入环境变量（修改 .env 后必须重建容器，`restart` 不够） |

## 6. 更新代码后重新发布

```bash
# 本地重新 rsync（同上 §0 ②，不带 semantic 权重也可，服务器上已有）
rsync -avz --exclude ... ./ ubuntu@<服务器IP>:~/yaomingbai/
# 服务器
cd ~/yaomingbai/deploy && docker compose up -d --build
```

## 7. 可选：同时演示 MySQL 知识库（drug_manuals 表）

```bash
cd ~/yaomingbai/deploy
KB_BACKEND=mysql docker compose --profile mysql up -d --build
docker compose ps          # 等 yaomingbai-mysql 变 healthy 后再看 app 日志：`知识库: MySQL 实现（drug_manuals 表）`
```

演示完切回默认 JSON 知识库：`docker compose --profile mysql down && docker compose up -d`（`down` 不加 `-v` 不会删数据卷）。

## 8. 备选方案：不用 Docker 的裸机部署（应急）

适用于服务器无法装 Docker（或拉镜像太慢）时，复用本机已构建产物：

```bash
# 本地（macOS/Linux 交叉编译 Linux 二进制 + 前端产物）
GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /tmp/yaomingbai-linux ./cmd/server
(cd web && npm run build)
rsync -avz /tmp/yaomingbai-linux ubuntu@<IP>:~/yaomingbai/yaomingbai-linux
rsync -avz web/dist/ ubuntu@<IP>:~/yaomingbai/web/dist/
```

```bash
# 服务器（Python 3.12 + venv）
sudo apt update && sudo apt install -y python3.12 python3.12-venv libgl1 libglib2.0-0 libgomp1
# 缺 libgl1 时：paddleocr 依赖的 opencv-python import cv2 会报
#   ImportError: libGL.so.1: cannot open shared object file
# 表现为服务能起、质量判定正常，但每次上传 3 秒内报「文字识别失败」
cd ~/yaomingbai
python3.12 -m venv image-engine
image-engine/bin/pip install -r deploy/requirements.txt
image-engine/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
cat > .env <<'EOF'
PORT=8080
ZHIPU_API_KEY=你的key
IMAGE_ENGINE_PY=/home/ubuntu/yaomingbai/image-engine/bin/python
SCRIPTS_DIR=/home/ubuntu/yaomingbai/engine
DATA_DIR=/home/ubuntu/yaomingbai/storage
WEB_DIST=/home/ubuntu/yaomingbai/web/dist
SEED_FILE=/home/ubuntu/yaomingbai/data/seed_drugs.json
KB_BACKEND=json
EOF
chmod +x yaomingbai-linux && mkdir -p storage
setsid nohup ./yaomingbai-linux > storage/server.log 2>&1 &
tail -f storage/server.log
```

> 裸机方案未在本机实测（本机无 Docker 也无 Linux 机），仅作应急参考；优先走 Docker 方案。

## 9. 本机未确认项（部署前需用户提供）

- 腾讯云服务器 **公网 IP / SSH 用户名 / 密钥或密码**（本机无 `~/.ssh/config` 主机、无 `~/.tccli`）
- 服务器上 Docker 是否已装（`docker --version`）
- 服务器登录方式（密码 / 私钥 `.pem` 路径）

提供后由 AI 直接执行 §0–§4 并在云上跑通验收。
