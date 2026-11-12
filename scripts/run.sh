#!/usr/bin/env bash
# 药明白一键启动脚本（macOS / Linux）
# 用法：scripts/run.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ ! -d web/node_modules ]; then
  echo "[1/3] 安装前端依赖..."
  (cd web && npm install)
fi

echo "[1/3] 构建前端..."
(cd web && npm run build)

echo "[2/3] 编译后端..."
go build -o bin/yaomingbai ./cmd/server

echo "[3/3] 启动服务：http://127.0.0.1:8080"
exec ./bin/yaomingbai
