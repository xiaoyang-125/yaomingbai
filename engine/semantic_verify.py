# -*- coding: utf-8 -*-
"""
语义一致性判定（流水线 4.5 第三道校验）：自训 hfl/rbt3 句对二分类模型
输入（stdin 单行 JSON）：
  {"items": [{"field": "dosage", "a": "说明书原文", "b": "大模型改写"}, ...]}
输出（stdout 单行 JSON）：
  {"ok": true, "threshold": 0.5, "results": [{"field": "dosage", "prob": 0.98, "consistent": true}, ...]}
异常时输出 {"ok": false, "error": "..."}，由 Go 侧跳过（不阻断主流程）。
"""
import json
import os
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_DIR = os.environ.get("SEMANTIC_MODEL_DIR") or os.path.join(ROOT, "models", "semantic")

_cache = {}


def _load():
    if "model" not in _cache:
        tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        model.eval()
        meta_path = os.path.join(MODEL_DIR, "meta.json")
        threshold = 0.5
        max_len = 128
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            threshold = float(meta.get("threshold", 0.5))
            max_len = int(meta.get("max_len", 128))
        _cache.update({"tok": tok, "model": model, "threshold": threshold, "max_len": max_len})
    return _cache


@torch.no_grad()
def judge(items):
    c = _load()
    out = []
    for it in items:
        enc = c["tok"](it["a"], it["b"], truncation=True, padding=True,
                       max_length=c["max_len"], return_tensors="pt")
        prob = float(torch.softmax(c["model"](**enc).logits, dim=1)[0, 1].item())
        out.append({
            "field": it.get("field", ""),
            "prob": round(prob, 4),
            "consistent": bool(prob >= c["threshold"]),
        })
    return {"ok": True, "threshold": c["threshold"], "results": out}


def main():
    raw = sys.stdin.read()
    try:
        req = json.loads(raw)
        items = req.get("items", [])
        if not items:
            print(json.dumps({"ok": True, "results": []}, ensure_ascii=False))
            return
        print(json.dumps(judge(items), ensure_ascii=False))
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
