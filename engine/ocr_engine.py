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
        _engine = PaddleOCR(
            ocr_version="PP-OCRv4",
            lang="ch",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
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

    # 按版面顺序（top 坐标）拼接全文
    lines.sort(key=lambda l: (l["box"][0][1] if l["box"] else 0, l["box"][0][0] if l["box"] else 0))
    fulltext = " ".join(l["text"] for l in lines)
    return fulltext, lines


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
