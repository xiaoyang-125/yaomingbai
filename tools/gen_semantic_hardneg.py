# -*- coding: utf-8 -*-
"""
Step 5 语义模型难负例补强：基于真实 GLM 改写正样本，程序化篡改其中的数字/频次/时长，
构造「表述高度口语化但关键剂量/频次被改动」的硬负样本。

背景：real_train 仅 14 条数字型负例，面对 107 条真实正样本时模型会学到「整体口语相似 =>
一致」，把 LoRA 编造的「一日3-4次 → 每天三次」「15-30分钟 → 一到三个小时」放过（prob 0.77）。
本脚本不改文本风格，只把数字/中文数字替换为另一数值，保证新实体与原文 a 冲突。

产出：dataset/semantic/hard_{train,val,test}.jsonl（label=0，字段与 real_*.jsonl 一致）

用法：image-engine/bin/python tools/gen_semantic_hardneg.py
"""
import json
import os
import random
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from gen_semantic_augment import entities  # noqa: E402

SEM_DIR = os.path.join(ROOT, "dataset", "semantic")

AR_NUM = re.compile(
    r"(\d+(?:\.\d+)?)(?=\s*(?:粒|片|袋|支|瓶|丸|贴|喷|滴|毫克|mg|克|g|毫升|ml|ML|次|天|日|小时|分钟|周|岁|个月|年))")
CN_NUM_RE = re.compile(
    r"([一二两三四五六七八九十]+)(?=(?:次|片|粒|袋|支|瓶|丸|贴|喷|滴|小时|天|日|周|岁|分钟|个月|年))")

CN_MAP = {"一": "两", "两": "三", "二": "三", "三": "四", "四": "五", "五": "六",
          "六": "七", "七": "八", "八": "九", "九": "十", "十": "八"}
CN_MULTI = {"十五": "三十", "三十": "十五", "二十": "十", "十二": "六", "二十四": "十二",
            "十八": "九", "十": "八", "半": "一"}


def mutate_num_token(tok):
    """把阿拉伯数字改成另一个合理数值，保证不同"""
    v = float(tok)
    if tok.isdigit() and int(tok) < 20:
        return str(int(tok) + 1)
    if tok.isdigit():
        return str(max(1, int(tok) // 2))
    return str(round(v + 1, 1))


def mutate_cn_token(tok):
    if tok in CN_MULTI:
        return CN_MULTI[tok]
    if len(tok) == 1 and tok in CN_MAP:
        return CN_MAP[tok]
    # 多字中文数字：只替换最后一个字（如 二十五→二十六）
    last = tok[-1]
    if last in CN_MAP:
        return tok[:-1] + CN_MAP[last]
    return None


def candidates(b_text):
    out = []
    seen = set()
    for m in AR_NUM.finditer(b_text):
        new_tok = mutate_num_token(m.group(1))
        if new_tok == m.group(1):
            continue
        nb = b_text[:m.start(1)] + new_tok + b_text[m.end(1):]
        if nb not in seen:
            seen.add(nb)
            out.append((nb, "arctr_num_" + m.group(1) + "_to_" + new_tok))
    for m in CN_NUM_RE.finditer(b_text):
        if len(m.group(1)) > 3:
            continue
        new_tok = mutate_cn_token(m.group(1))
        if not new_tok or new_tok == m.group(1):
            continue
        nb = b_text[:m.start(1)] + new_tok + b_text[m.end(1):]
        if nb not in seen:
            seen.add(nb)
            out.append((nb, "cn_num_" + m.group(1) + "_to_" + new_tok))
    return out


def hard_negatives(a_text, b_text, rng, max_k=2):
    """生成 b' 与 a 数字实体冲突的难负例；max_k 条"""
    a_ents = set(entities(a_text))
    valid = []
    for nb, op in candidates(b_text):
        b_ents = set(entities(nb))
        # 必须出现原文里没有的数字+单位实体，确保确实是错误信息
        if b_ents - a_ents:
            valid.append((nb, op))
    rng.shuffle(valid)
    return valid[:max_k]


def main():
    rng = random.Random(92000)
    for split in ("train", "val", "test"):
        src = os.path.join(SEM_DIR, f"real_{split}.jsonl")
        if not os.path.exists(src):
            print(f"skip {split}: no {src}")
            continue
        rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
        out, seen = [], set()
        for r in rows:
            if r["label"] != 1:
                continue
            for nb, op in hard_negatives(r["a"], r["b"], rng):
                key = (r["a"], nb)
                if key in seen:
                    continue
                seen.add(key)
                out.append({"drug": r["drug"], "a": r["a"], "b": nb, "label": 0,
                            "op": "hardneg_" + op})
        dst = os.path.join(SEM_DIR, f"hard_{split}.jsonl")
        with open(dst, "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{split}: {len(out)} hard negatives -> {os.path.relpath(dst, ROOT)}")
        for r in out[:3]:
            print("   ", r["op"], "|", r["b"][:70])


if __name__ == "__main__":
    main()
