# 药明白 —— 适老化用药说明书助手

面向多药并用的老年群体：**拍照 → 图像预处理 → OCR → 正则抽取 → LLM 通俗化改写 → 防幻觉交叉校验 → 语音播报**，把看不清、读不懂、记不住的说明书，变成大字、能听懂的白话指南。

## 目录结构

```
yaomingbai/
├── cmd/server/            # Go 程序入口（main.go）
├── internal/              # 后端业务模块
│   ├── config/            #   配置加载（.env → 环境变量）
│   ├── handler/           #   HTTP 接口：/api/upload、/api/result/:id
│   ├── pipeline/          #   异步流水线：串行调度 4.1~4.6
│   ├── store/             #   sync.Map 任务状态机
│   ├── preproc/           #   4.1 图像预处理（调用 Python）
│   ├── ocr/               #   4.2 PaddleOCR 常驻子进程客户端
│   ├── extract/           #   4.3 正则特征抽取（原文基准）
│   ├── llm/               #   4.4 受限 Prompt + 纯 JSON 解析
│   ├── verify/            #   4.5 防幻觉交叉校验（实体对齐 + LCS）
│   ├── tts/               #   4.6 语音合成（调用 Python）
│   └── model/             #   MySQL / GORM / drug_manuals
├── engine/                # Python 引擎脚本
│   ├── preprocess.py      #   OpenCV 预处理管线
│   ├── ocr_engine.py      #   PaddleOCR 常驻进程（Stdin/Stdout 行协议）
│   ├── tts_engine.py      #   Edge-TTS（失败降级 Windows SAPI）
│   ├── gen_test_images.py #   生成 4 类模拟样本
│   └── batch_ocr_test.py  #   批量识别与准确率报告
├── web/                   # React + Vite + TypeScript 前端
│   └── src/
│       ├── api/           #   接口封装 + mock
│       ├── hooks/         #   2 秒轮询
│       ├── components/    #   上传 / 处理中 / 结果 / 异常
│       └── styles/        #   适老化设计变量与样式
├── data/                  # 知识库种子数据
├── testdata/              # 测试图片与 OCR 报告
├── storage/               # 运行时产物（uploads / audio，已 gitignore）
├── models/                # 自训模型权重（quality / semantic / qwen-lora）
├── dataset/               # 图像 / SFT / 语义句对数据集（见 DATASET_CARD.md）
├── reports/               # 实测指标与图表（final_summary.md 为 PPT 数字来源）
├── tools/                 # 数据生成 / 模型训练 / 评测脚本
├── docs/                  # 执行计划、部署手册、演示脚本、PPT 大纲
├── deploy/                # Dockerfile + docker-compose
└── scripts/               # 一键启动脚本
```

## 技术栈

| 层 | 实现 |
| --- | --- |
| 前端 | React 19 + TypeScript + Vite（Gin 托管 `web/dist`） |
| 后端 | Go 1.21+ / Gin / GORM |
| 数据库 | MySQL 8.0（`drug_manuals`，可选）；默认 JSON 知识库，`KB_BACKEND=mysql` 可切换 |
| 图像 | OpenCV（Python 预处理）、PaddleOCR PP-OCRv4 |
| 文本 | 智谱 GLM-4-Flash（OpenAI 兼容协议，强制 JSON） |
| 语音 | Edge-TTS（zh-CN-XiaoxiaoNeural，语速 −20%） |

## 快速开始

### 1. 配置

```bash
cp .env.example .env
# 填写 MySQL 密码、ZHIPU_API_KEY、IMAGE_ENGINE_PY（venv 的 python 路径）
```

Python 图像引擎依赖（**需要 Python 3.10–3.13**，paddlepaddle 只在 3.10–3.13 提供 macOS arm64 wheel）：

```bash
python3.12 -m venv image-engine
image-engine/bin/pip install opencv-python numpy edge-tts paddlepaddle paddleocr
# Windows: image-engine\Scripts\pip install ...
```

知识库实现由 `KB_BACKEND` 控制：

- `json`（默认）：启动时把 `data/seed_drugs.json` 读进内存，**不需要 MySQL**
- `mysql`：建库建表并导入种子数据，用于演示 `drug_manuals` 表设计

### 2. 一键启动

```bash
# Windows
scripts\run.bat
# PowerShell
scripts\run.ps1
# macOS / Linux
scripts/run.sh
```

脚本会依次：构建前端 → 编译后端 → 启动服务。打开 <http://127.0.0.1:8080>（手机同局域网可访问本机 IP）。

首次启动自动建库建表、导入种子说明书、下载 PP-OCRv4 模型。

### 3. 前端独立开发（无需 Go / MySQL / PaddleOCR）

```bash
cd web
npm install
npm run dev:mock     # 打开 http://localhost:5173
```

- `npm run dev`：Vite 代理 `/api`、`/uploads`、`/audio` 到 `127.0.0.1:8080`，联调真实后端
- `npm run dev:mock`：内置 mock 状态机，可走通「上传 → 处理中 → 结果」全流程
- `?mock=fail`：预览识别失败分支
- `npm run build`：产物输出到 `web/dist`，由 Gin 直接托管

## Docker Compose

> 首次构建前需把语义模型权重放到 `models/semantic/model.safetensors`（147MB，未入库）；完整云上部署步骤见 [docs/DEPLOY.md](docs/DEPLOY.md)。

```bash
cd deploy
cp ../.env.example .env      # 填写 ZHIPU_API_KEY
docker compose up -d --build
```

服务：<http://127.0.0.1:8080>。默认 JSON 知识库，不依赖 MySQL；如需演示 MySQL：`KB_BACKEND=mysql docker compose --profile mysql up -d --build`（`drug_manuals` 表随种子数据自动导入）。

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/upload` | 表单字段 `image`，立即返回 `{"task_id": "..."}` |
| GET | `/api/result/:task_id` | 返回状态快照，前端每 2 秒轮询 |
| GET | `/api/health` | 健康检查 |

状态机：`pending → preprocessing → ocr_done → llm_done → success / failed`。

## 测试数据

```bash
python3 engine/gen_test_images.py     # 生成 12 张模拟照片到 testdata/images/
python3 engine/batch_ocr_test.py      # 批量识别，输出 testdata/ocr_report.csv
```

## 答辩口径速查

| 维度 | 本仓库对应 |
| --- | --- |
| 模型与训练 | 预训练基座：PP-OCRv4、MobileNetV3-Small（ImageNet）、hfl/rbt3、Qwen2.5-0.5B-Instruct、GLM-4-Flash；**自训 3 个**：图像质量判定（7 类 acc 0.8889、实拍放行 20/20）、语义一致性（规则 test 0.9688 / 真实改写 0.7857 / 数字难负例 18/18）、Qwen LoRA 对比基线（860ms vs GLM 2815ms，数字一致 50%） |
| 数据集 | `dataset/`（合成图 360 + 实拍 20 + SFT 300 + 语义句对 982），详见 `dataset/DATASET_CARD.md`；知识库 15 条 |
| 指标汇总 | `reports/final_summary.md`（`image-engine/bin/python engine/eval_all.py` 一键重跑） |
| 防幻觉 | 三道：`internal/verify/verify.go` 实体对齐 + 知识库覆盖/LCS（< 80% 标红，校验前中文数字归一化）+ 自训语义模型与数字实体护栏（`engine/semantic_verify.py`） |
| 异步任务流 | `internal/pipeline` + `internal/store`（sync.Map 状态机） |
| 子进程通信 | `internal/ocr/ocr.go`（Stdin/Stdout JSON 行协议） |
| 适老化 | `web/src/styles/tokens.css`（正文 24px / 关键 32px / 按钮 64px） |
| 多端查看 | 移动优先单套布局，桌面浏览器居中同款显示 |
| 部署 / 演示 / PPT | `deploy/` + `docs/DEPLOY.md`；演示流程 `docs/DEMO_SCRIPT.md`；答辩 PPT 六点大纲 `docs/PPT_OUTLINE.md` |
