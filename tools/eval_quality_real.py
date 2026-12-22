# -*- coding: utf-8 -*-
"""
实拍照片质量判定评测：用自训 MobileNetV3-Small 质量模型在 dataset/real_photos/ 上测试。

实拍照片只进测试、不参与训练。判定逻辑直接复用 engine/quality_gate.py（与线上完全一致）。
评测结果写入 reports/quality_real_photos.json。

用法：image-engine/bin/python tools/eval_quality_real.py
"""
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "engine"))
import quality_gate  # noqa: E402

REAL_DIR = os.path.join(ROOT, "dataset", "real_photos")
REPORT_DIR = os.path.join(ROOT, "reports")


def main():
    files = sorted(glob.glob(os.path.join(REAL_DIR, "*.jpg")) + glob.glob(os.path.join(REAL_DIR, "*.png")))
    results = []
    for p in files:
        r = quality_gate.check(p)
        results.append({
            "file": os.path.basename(p),
            "gt": "positive",
            "quality_pass": int(r["ok"]),
            "pred_label": r["label"],
            "confidence": r["confidence"],
            "usable_prob": r["usable_prob"],
            "reason": r["reason"],
        })

    n = len(results)
    passed = sum(r["quality_pass"] for r in results)
    summary = {
        "model": os.path.relpath(quality_gate.DEFAULT_CKPT, ROOT),
        "n": n,
        "pass": passed,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "false_reject": n - passed,
        "per_file": results,
    }
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "quality_real_photos.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"real photos: pass {passed}/{n} (pass_rate={summary['pass_rate']})")
    for r in results:
        print(f"  {r['file'][:12]} ok={r['quality_pass']} {r['pred_label']:8s} conf={r['confidence']:.2f} usable_p={r['usable_prob']:.2f}")


if __name__ == "__main__":
    main()
