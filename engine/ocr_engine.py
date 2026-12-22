# -*- coding: utf-8 -*-
"""
OCR 识别引擎（对应文档 4.2）
PaddleOCR PP-OCRv4 常驻子进程，Stdin/Stdout JSON 行协议与 Go 通信：
  Go -> Python : {"image_path": "..."}  或 {"cmd": "exit"}
  Python -> Go : {"code": 0, "text": "全文", "lines": [{"text": "...", "score": 0.98, "box": [[x,y]x4]}]}
兼容 paddleocr 2.x / 3.x 两代 API。
"""
import sys
import json
import os

# 禁用 oneDNN：规避 paddle 3.x PIR + oneDNN 的 ArrayAttribute 转换 bug
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")

sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")

from paddleocr import PaddleOCR  # noqa: E402

# paddle 3.x PIR + oneDNN 存在 ArrayAttribute 转换 bug，此处显式关闭
try:
    import paddle
    paddle.set_flags({"FLAGS_use_mkldnn": False})
    paddle.set_flags({"FLAGS_enable_pir_api": False})
except Exception:
    pass

_engine = None


def build_engine():
    """构造 PP-OCRv4 引擎，兼容 2.x / 3.x 参数差异"""
    global _engine
    try:
        # paddleocr >= 3.x
        # enable_mkldnn=False 规避 paddle 3.x PIR + oneDNN 的 ArrayAttribute 转换 bug
        # 实拍说明书字号小、行距密：默认检测阈值会漏掉「用法用量」「禁忌」整行（20 张实拍中 4 张正面整页漏识），
        # 降低检测框阈值（默认 0.6/0.3 → 0.35/0.15）并固定检测长边 960 后 4 张全部召回，见 reports/real_photos_ocr.json
        _engine = PaddleOCR(
            ocr_version="PP-OCRv4",
            lang="ch",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
            text_det_limit_side_len=960,
            text_det_limit_type="max",
            text_det_box_thresh=0.35,
            text_det_thresh=0.15,
        )
    except TypeError:
        # paddleocr 2.x
        _engine = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)
    return _engine


def _box_to_list(box):
    try:
        pts = [[int(p[0]), int(p[1])] for p in box[:4]]
        return pts
    except Exception:
        return []


def recognize(image_path):
    """识别单图，返回 (全文, 行列表)"""
    eng = _engine or build_engine()
    lines = []
    # 优先 3.x predict API
    try:
        results = eng.predict(image_path)
        for res in results:
            try:
                data = res.json.get("res", {}) if hasattr(res, "json") else {}
                texts = data.get("rec_texts", [])
                scores = data.get("rec_scores", [])
                polys = data.get("rec_polys", [])
            except Exception:
                texts, scores, polys = [], [], []
            for i, t in enumerate(texts):
                sc = float(scores[i]) if i < len(scores) else 0.0
                box = _box_to_list(polys[i]) if i < len(polys) else []
                lines.append({"text": t, "score": round(sc, 4), "box": box})
    except AttributeError:
        # 降级 2.x ocr() API
        raw = eng.ocr(image_path, cls=True)
        for page in raw:
            if not page:
                continue
            for item in page:
                box, (text, score) = item[0], item[1]
                lines.append({"text": text, "score": round(float(score), 4), "box": _box_to_list(box)})

    lines = order_lines(lines)
    fulltext = " ".join(l["text"] for l in lines)
    return fulltext, lines


def order_lines(lines, tol=None):
    """按阅读顺序排序：先按 top 坐标分行，同一行内（top 差 ≤ tol 像素）再按 x 排序。

    实拍检测会把「【禁」「忌】…」拆成两个框，两框 top 差 1–2px，若严格按 (y, x) 排序
    会把「忌】」排到「【禁」前面导致板块标题被拆散，抽取器匹配不到「禁忌」；
    倾斜拍摄时同一行的标题与正文 top 差可达 15px（999 感冒灵「一次10克…」排到【用法用量】之前），
    故容差按行高自适应（中位行高 × 0.5，且不小于 14px）。
    """
    def _pt(l):
        box = l.get("box") or []
        return (box[0][0], box[0][1]) if box else (0, 0)

    if tol is None:
        heights = sorted(min(max(p[1] for p in l.get("box") or [[0, 0]]) - min(p[1] for p in l.get("box") or [[0, 0]]),
                              80) for l in lines if l.get("box"))
        med = heights[len(heights) // 2] if heights else 0
        tol = max(14, int(round(med * 0.5)))
        tol = min(tol, 28)

    lines = sorted(lines, key=lambda l: (_pt(l)[1], _pt(l)[0]))
    ordered, i = [], 0
    while i < len(lines):
        y0 = _pt(lines[i])[1]
        row, j = [lines[i]], i + 1
        while j < len(lines) and _pt(lines[j])[1] - y0 <= tol:
            row.append(lines[j])
            j += 1
        row.sort(key=lambda l: _pt(l)[0])
        ordered.extend(row)
        i = j
    return ordered


def main():
    build_engine()
    # 引擎就绪信号：Go 侧可据此判断模型加载完成
    print(json.dumps({"code": 0, "msg": "engine_ready"}, ensure_ascii=False), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            print(json.dumps({"code": -1, "error": "bad_json"}, ensure_ascii=False), flush=True)
            continue
        if req.get("cmd") == "exit":
            print(json.dumps({"code": 0, "msg": "bye"}, ensure_ascii=False), flush=True)
            break
        path = req.get("image_path", "")
        try:
            text, lines = recognize(path)
            print(json.dumps(
                {"code": 0, "text": text, "lines": lines},
                ensure_ascii=False), flush=True)
        except Exception as e:  # noqa: BLE001
            print(json.dumps(
                {"code": -1, "error": "recognize_failed: %s" % e},
                ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
