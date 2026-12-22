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
import re
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_DIR = os.environ.get("SEMANTIC_MODEL_DIR") or os.path.join(ROOT, "models", "semantic")

# ---- 剂量数字护栏（规则层）----
# 句对模型对「数字/频次被改写」（一日3-4次 → 每天三次、15-30分钟 → 一到三个小时）不敏感，
# 在模型判一致后再做一次确定性校验：改写中出现的每个「数值+单位」必须能在说明书原文找到。
_CN_DIGIT = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9}
_UNIT_ALIAS = {"mg": "毫克", "g": "克", "ml": "毫升", "ML": "毫升", "日": "天"}
_UNIT = r"(?:粒|片|袋|支|瓶|丸|贴|喷|滴|毫克|mg|克|g|毫升|ml|ML|次|天|日|小时|分钟|周|岁)"
_RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:[-~～—至到]\s*(\d+(?:\.\d+)?))?\s*(" + _UNIT + r")")
_CN_RE = re.compile(r"([一二两三四五六七八九十]+)\s*(?:个)?\s*(" + _UNIT + r")")
_CN_RANGE_RE = re.compile(r"([一二两三四五六七八九十]+)\s*(?:到|至)\s*([一二两三四五六七八九十]+)")


def _cn_to_int(s):
    if s == "十":
        return 10
    if s.startswith("十"):
        return 10 + _CN_DIGIT.get(s[1:], 0)
    if "十" in s:
        tens, ones = s.split("十", 1)
        return _CN_DIGIT.get(tens, 0) * 10 + (_CN_DIGIT.get(ones, 0) if ones else 0)
    return _CN_DIGIT.get(s)


def _extract_entities(text):
    """抽取文本中的「数值+单位」集合，范围写法 3-4次 归一为 {3次, 4次}，中文数字转阿拉伯数字。"""
    text = text.replace("—", "-").replace("～", "-").replace("~", "-")
    text = _CN_RANGE_RE.sub(
        lambda m: "%d到%d" % (_cn_to_int(m.group(1)), _cn_to_int(m.group(2))), text)
    text = _CN_RE.sub(
        lambda m: (str(_cn_to_int(m.group(1))) if _cn_to_int(m.group(1)) else m.group(1)) + m.group(2), text)
    text = re.sub(r"(\d+)\s*个(?=(?:小时|分钟|天|日|周|岁))", r"\1", text)
    ents = set()
    for m in _RANGE_RE.finditer(text):
        unit = _UNIT_ALIAS.get(m.group(3), m.group(3))
        ents.add(m.group(1) + unit)
        if m.group(2):
            ents.add(m.group(2) + unit)
    return ents


def entity_consistent(src, out):
    """改写 out 中出现的每个数字+单位实体都必须在原文 src 中存在"""
    if not out:
        return True
    out_ents = _extract_entities(out)
    if not out_ents:
        return True
    return out_ents <= _extract_entities(src)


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
        model_ok = bool(prob >= c["threshold"])
        ent_ok = entity_consistent(it["a"], it["b"])
        out.append({
            "field": it.get("field", ""),
            "prob": round(prob, 4),
            "model_ok": model_ok,
            "entity_ok": ent_ok,
            "consistent": bool(model_ok and ent_ok),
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
