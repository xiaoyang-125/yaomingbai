# -*- coding: utf-8 -*-
"""
本地兜底/对比用大模型：Qwen2.5-0.5B-Instruct + LoRA 适配器（tools/train_qwen_lora.py 训练）

线上主链路仍为 GLM-4-Flash；本脚本仅作离线兜底与对比实验，不默认接入 Go 流水线。

输入（stdin 单行 JSON）：
  {"dosage": "【用法用量原文】...", "contraindication": "..."}
  或 {"dosage_text": "...", "contraindication_text": "..."}（二者等价）
输出（stdout 单行 JSON）：
  {"ok": true, "dosage": "...", "contraindication": "...", "latency_ms": 1234}
  {"ok": false, "error": "..."}

用法：
  echo '{"dosage":"口服。一次2粒，一日3次。","contraindication":"孕妇禁用。"}' | image-engine/bin/python engine/local_llm.py
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE_DIR = os.environ.get("QWEN_BASE", os.path.join(ROOT, "models", "qwen-base"))
ADAPTER_DIR = os.environ.get("QWEN_LORA", os.path.join(ROOT, "models", "qwen-lora"))

SYSTEM_PROMPT = """你是面向老年患者的用药说明通俗化助手。你的任务是把药品说明书的"用法用量"与"禁忌"
改写为老人能听懂的大白话。必须遵守：
1. 只改写输入中已有的信息，禁止添加、编造、推测任何数字、药品名、剂量、频次、症状。
2. 所有数字、单位、频次必须与原文完全一致，一个字都不能改。
3. 语气口语化，句子短，适合朗读。
4. 必须严格返回纯 JSON，格式为 {"dosage":"...","contraindication":"..."}，不要任何其他文字、解释或 markdown 标记。"""

_cache = {}


def _load():
    if "model" not in _cache:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(BASE_DIR)
        model = AutoModelForCausalLM.from_pretrained(BASE_DIR, dtype=torch.float32)
        if os.path.isdir(ADAPTER_DIR) and os.path.exists(os.path.join(ADAPTER_DIR, "adapter_config.json")):
            model = PeftModel.from_pretrained(model, ADAPTER_DIR)
        model.eval()
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model.to(device)
        _cache.update({"tok": tok, "model": model, "device": device})
    return _cache


def parse_strict_json(s):
    """与 internal/llm/llm.go 的 parseStrictJSON 一致：剥围栏、截取首尾大括号、严格解析"""
    s = (s or "").strip()
    if s.startswith("```"):
        s = s[3:]
        if s.startswith("json"):
            s = s[4:]
        if s.endswith("```"):
            s = s[:-3]
        s = s.strip()
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        s = s[i:j + 1]
    obj = json.loads(s)
    if not isinstance(obj, dict):
        raise ValueError("输出不是 JSON 对象")
    dosage = obj.get("dosage")
    contra = obj.get("contraindication")
    if not isinstance(dosage, str) or not isinstance(contra, str) or not dosage.strip() or not contra.strip():
        raise ValueError("缺少 dosage/contraindication 字段")
    return {"dosage": dosage.strip(), "contraindication": contra.strip()}


def generate_raw(dosage_text, contraindication_text, max_new_tokens=200):
    """只生成原始文本（不解析），供评测在 JSON 不合法时也能保留原文"""
    c = _load()
    import torch

    user = f"【用法用量原文】\n{dosage_text}\n\n【禁忌原文】\n{contraindication_text}"
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    ids = list(c["tok"].apply_chat_template(msgs, add_generation_prompt=True, tokenize=True).input_ids)
    inp = torch.tensor([ids], dtype=torch.long).to(c["device"])
    t0 = time.time()
    with torch.no_grad():
        out = c["model"].generate(inp, max_new_tokens=max_new_tokens, do_sample=False)
    latency_ms = int((time.time() - t0) * 1000)
    text = c["tok"].decode(out[0][len(ids):], skip_special_tokens=True)
    return text, latency_ms


def rewrite(dosage_text, contraindication_text, max_new_tokens=200):
    text, latency_ms = generate_raw(dosage_text, contraindication_text, max_new_tokens)
    parsed = parse_strict_json(text)
    parsed["latency_ms"] = latency_ms
    return parsed, text


def main():
    raw = sys.stdin.read()
    try:
        req = json.loads(raw)
        dosage = req.get("dosage") or req.get("dosage_text") or ""
        contra = req.get("contraindication") or req.get("contraindication_text") or ""
        res, _ = rewrite(dosage, contra)
        print(json.dumps({"ok": True, **res}, ensure_ascii=False))
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
