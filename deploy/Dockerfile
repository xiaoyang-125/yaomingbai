# 药明白 - 多阶段构建
# 前端 React 构建产物 + Go 后端 + Python 图像引擎共存于单镜像，
# Go 与 Python 通过子进程（Stdin/Stdout JSON 行协议）通信，与文档架构一致。
# 构建上下文为项目根目录：docker build -f deploy/Dockerfile .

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

# ---- 阶段三：运行镜像（Python 图像引擎 + Go 二进制 + 前端产物）----
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

# 图像引擎依赖：OpenCV 预处理 + PaddleOCR、TTS
RUN pip install --no-cache-dir \
    opencv-python-headless \
    numpy \
    edge-tts \
    paddlepaddle \
    paddleocr

WORKDIR /app
COPY --from=gobuild /out/yaomingbai ./yaomingbai
COPY --from=webbuild /web/dist ./web/dist
COPY engine/ ./engine/
COPY data/ ./data/

# PaddleOCR 模型缓存卷挂载点（首次运行自动下载 PP-OCRv4 模型）
VOLUME ["/root/.paddleocr"]

ENV IMAGE_ENGINE_PY=python \
    SCRIPTS_DIR=/app/engine \
    DATA_DIR=/app/storage \
    WEB_DIST=/app/web/dist \
    SEED_FILE=/app/data/seed_drugs.json

EXPOSE 8080
CMD ["./yaomingbai"]
