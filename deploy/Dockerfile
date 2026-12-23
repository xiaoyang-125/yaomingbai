# 药明白 - 多阶段构建
# 前端 React 构建产物 + Go 后端 + Python 图像引擎共存于单镜像，
# Go 与 Python 通过子进程（Stdin/Stdout JSON 行协议）通信，与文档架构一致。
# 构建上下文为项目根目录：docker build -f deploy/Dockerfile .
#
# 注意：模型②语义判定权重 models/semantic/model.safetensors（147MB）超 GitHub 限制未入库，
#       云上构建前需先上传到该路径（见 docs/DEPLOY.md）。

# ---- 阶段一：构建 React 前端 ----
FROM node:22-alpine AS webbuild
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --registry=https://registry.npmmirror.com
COPY web/ ./
RUN npm run build

# ---- 阶段二：编译 Go 后端 ----
FROM golang:1.23-alpine AS gobuild
ENV GOPROXY=https://goproxy.cn,direct
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/yaomingbai ./cmd/server

# ---- 阶段三：运行镜像（Python 图像引擎 + Go 二进制 + 前端产物 + 自训模型）----
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

# PaddlePaddle / OpenCV 运行时系统库：libgomp 是 paddle 并行运行时依赖；
# libgl1/libglib2.0-0 是 opencv-python 的 import cv2 依赖（paddleocr 会拉非 headless 版，Linux 缺了会 ImportError）
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# OCR 预处理 + TTS + PaddleOCR + 语义模型（transformers）依赖
COPY deploy/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 自训模型①质量判定 / 模型②语义判定 推理依赖：CPU 版 torch（避免拉取数 GB 的 CUDA 包）
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY --from=gobuild /out/yaomingbai ./yaomingbai
COPY --from=webbuild /web/dist ./web/dist
COPY engine/ ./engine/
COPY data/ ./data/

# 自训模型权重：模型① MobileNetV3-Small（6MB，已入库）；模型② rbt3（147MB，需构建前上传）
COPY models/quality/ ./models/quality/
COPY models/semantic/ ./models/semantic/
RUN test -s /app/models/quality/quality_mobilenetv3_small.pt \
    && test -s /app/models/semantic/model.safetensors \
    || (echo "缺少自训模型权重：请确认 models/quality/quality_mobilenetv3_small.pt 与 models/semantic/model.safetensors 存在（见 docs/DEPLOY.md）" >&2; exit 1)
# 模型③ Qwen2.5-0.5B + LoRA 仅作离线对比基线，不参与线上主链路，不打入镜像

# 模型缓存与运行时数据卷：
#   PaddleOCR 3.x 模型缓存 -> /root/.paddlex；PaddleOCR 2.x -> /root/.paddleocr
#   上传原图 / 预处理图 / TTS 音频 -> /app/storage
VOLUME ["/root/.paddlex", "/root/.paddleocr", "/app/storage"]

ENV IMAGE_ENGINE_PY=python \
    SCRIPTS_DIR=/app/engine \
    DATA_DIR=/app/storage \
    WEB_DIST=/app/web/dist \
    SEED_FILE=/app/data/seed_drugs.json \
    SEMANTIC_MODEL_DIR=/app/models/semantic \
    KB_BACKEND=json

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/api/health', timeout=3)" || exit 1
CMD ["./yaomingbai"]
