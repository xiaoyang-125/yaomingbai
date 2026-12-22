# -*- coding: utf-8 -*-
"""
实拍照片 OCR 评测：用与流水线一致的 engine/ocr_engine.py（新检测阈值）识别 dataset/real_photos/ 全部实拍图，
统计字符数/平均置信度/是否读出「用法用量」「禁忌」板块（去空白后匹配，与 Go 抽取器同口径）。

产出：reports/real_photos_ocr.json
用法：image-engine/bin/python tools/eval_ocr_real.py
"""
import glob
import json
import os
import re
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "engine"))
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")
import ocr_engine  # noqa: E402

REAL_DIR = os.path.join(ROOT, "dataset", "real_photos")
REPORT_DIR = os.path.join(ROOT, "reports")


def squash(s):
    return re.sub(r"\s+", "", s or "")


def main():
    ocr_engine.build_engine()
    files = sorted(glob.glob(os.path.join(REAL_DIR, "*.jpg")) + glob.glob(os.path.join(REAL_DIR, "*.png")))
    out = []
    for p in files:
        t0 = time.time()
        text, lines = ocr_engine.recognize(p)
        sq = squash(text)
        scores = [l["score"] for l in lines if l.get("score")]
        row = {
            "file": os.path.basename(p),
            "chars": len(text),
            "avg_score": round(sum(scores) / len(scores), 3) if scores else 0.0,
            "has_dosage": int("用法用量" in sq),
            "has_contra": int("禁忌" in sq),
            "has_drug_name_label": int("通用名称" in sq or "药品名称" in sq),
            "time_sec": round(time.time() - t0, 1),
        }
        out.append(row)
        print(row, flush=True)

    n = len(out)
    summary = {
        "script": "engine/ocr_engine.py（PP-OCRv4 + text_det_box_thresh=0.35 / text_det_thresh=0.15 / limit_side_len=960）",
        "n": n,
        "has_dosage": sum(r["has_dosage"] for r in out),
        "has_contra": sum(r["has_contra"] for r in out),
        "has_both": sum(1 for r in out if r["has_dosage"] and r["has_contra"]),
        "avg_chars": round(sum(r["chars"] for r in out) / n, 1) if n else 0,
        "avg_time_sec": round(sum(r["time_sec"] for r in out) / n, 1) if n else 0,
        "per_file": out,
    }
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "real_photos_ocr.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"OCR real photos: n={n} dosage={summary['has_dosage']} contra={summary['has_contra']} both={summary['has_both']} avg_chars={summary['avg_chars']}")


if __name__ == "__main__":
    main()
