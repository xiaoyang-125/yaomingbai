# -*- coding: utf-8 -*-
"""
Step 5 语义模型数据增强：用真实大模型（GLM-4-Flash，与线上主链路同提示词）生成的改写作为语义一致性训练/验证/测试样本。

背景：Step 3 的语义训练集正样本来自规则模板 plain()（保留「5-10」「一日2次」原格式），
Step 4 对比实验发现 rbt3 对真实 LLM 的自由改写（「5到10」「一天吃两次」「用时摇匀→喝之前摇一摇」）
给低概率（GLM 用法用量一致率仅 50%），属域外样例 → 用真实改写做正样本 + 篡改原文后再让 LLM 改写做硬负样本。

产出：dataset/semantic/real_{train,val,test}.jsonl（按药品划分与 SFT 一致：train 药 0,1,2,3,5,6,7,8,10,12,13,14 / val 药 9 / test 药 4,11）
字段同 dataset/semantic/*.jsonl：{drug, a, b, label, op}

用法：image-engine/bin/python tools/gen_semantic_augment.py
"""
import json
import os
import random
import re
import sys
import time
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "engine"))

from gen_text_datasets import (SPLIT_DRUGS, neg_allergen, neg_flip, neg_freq,  # noqa: E402
                               neg_num, neg_pop, neg_unit)
from local_llm import parse_strict_json  # noqa: E402

SEED_FILE = os.path.join(ROOT, "data", "seed_drugs.json")
SEM_DIR = os.path.join(ROOT, "dataset", "semantic")

# 与 internal/llm/llm.go 中 systemPrompt 保持一致
SYSTEM_PROMPT = """你是面向老年患者的用药说明通俗化助手。你的任务是把药品说明书的"用法用量"与"禁忌"
改写为老人能听懂的大白话。必须遵守：
1. 只改写输入中已有的信息，禁止添加、编造、推测任何数字、药品名、剂量、频次、症状。
2. 所有数字、单位、频次必须与原文完全一致，一个字都不能改。
3. 语气口语化，句子短，适合朗读。
4. 必须严格返回纯 JSON，格式为 {"dosage":"...","contraindication":"..."}，不要任何其他文字、解释或 markdown 标记。"""

TEMPERATURE = 0.7
CLEAN_VARIANTS = {"train": 6, "val": 6, "test": 6}
NEG_PER_DRUG = {"train": 8, "val": 8, "test": 6}

ENTITY_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(粒|片|袋|支|瓶|丸|贴|喷|滴|毫克|mg|克|g|毫升|ml|ML|次|天|日|小时|周|岁)")
CN_NUM = {"零": "0", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5",
          "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"}
UNIT_CHARS = set("粒片袋支瓶丸贴喷滴次天日周岁克毫")
UNIT_ALIAS = {"mg": "毫克", "g": "克", "ml": "毫升", "ML": "毫升", "日": "天"}


def load_dotenv():
    path = os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if not os.environ.get(k):
                os.environ[k] = v


def normalize_cn(s):
    out = []
    for i, ch in enumerate(s):
        if ch in CN_NUM and i + 1 < len(s) and s[i + 1] in UNIT_CHARS:
            out.append(CN_NUM[ch])
        else:
            out.append(ch)
    return "".join(out)


def entities(text):
    text = normalize_cn(text)
    res = []
    for m in ENTITY_RE.finditer(text):
        num, unit = m.group(1), UNIT_ALIAS.get(m.group(2), m.group(2))
        e = num + unit
        if e not in res:
            res.append(e)
    return res


def entity_consistent(src, out):
    """改写中每个数字+单位实体都能在原文找到（否则该改写不可作为正样本）"""
    base = normalize_cn(src)
    for e in entities(out):
        m = re.match(r"(\d+(?:\.\d+)?)(\D+)$", e)
        if not m:
            continue
        digits, unit = m.group(1), m.group(2)
        alias = {"毫克": "(?:毫克|mg)", "克": "(?:克|g)", "毫升": "(?:毫升|ml|ML)", "天": "(?:天|日)"}.get(unit, re.escape(unit))
        if not re.search(re.escape(digits) + r"\s*" + alias, base):
            return False
    return True


ALLOW_WORDS = ("可以", "可用", "能用", "适用", "允许", "放心")
ALLOW_NEGATED = ("不可以", "不可用", "不能用", "不适用", "不允许", "不放心", "别用", "别吃")


def contains_allow(b):
    hit = any(w in b for w in ALLOW_WORDS)
    neg = any(w in b for w in ALLOW_NEGATED)
    return hit and not neg


def valid_hard_negative(fn, src, tampered, b, others):
    """校验硬负样本标注无误：b 必须忠实改写“篡改后的原文”，且确实把篡改点带进改写。

    GLM 偶尔忽略篡改点、仍按原文改写（实测 real_test 有 2 条把“禁用可用翻转”写成“不能吃”却被标成负样本），
    这类噪声会把正确改写教成「不一致」，必须过滤。
    """
    if not b or b == src or b == tampered:
        return False
    if not entity_consistent(tampered, b):
        return False
    src_ents, b_ents = set(entities(src)), set(entities(b))
    if fn in ("neg_num", "neg_unit", "neg_freq"):
        return any(e not in src_ents for e in b_ents)
    if fn == "neg_flip":
        return contains_allow(b) and not contains_allow(src)
    if fn == "neg_pop":
        if "儿童" in tampered and "儿童" not in src:
            return any(w in b for w in ("儿童", "小孩", "孩子"))
        # 年龄数字篡改由实体校验覆盖
        return any(e not in src_ents for e in b_ents)
    if fn == "neg_allergen":
        hit_names = [n for n in others if n in tampered and n not in src]
        return any(n in b for n in hit_names)
    return False


def glm_rewrite(dosage_text, contra_text, temperature=TEMPERATURE):
    api_key = os.environ.get("ZHIPU_API_KEY", "")
    base = os.environ.get("ZHIPU_BASE", "https://open.bigmodel.cn/api/paas/v4").rstrip("/")
    model = os.environ.get("ZHIPU_MODEL", "glm-4-flash")
    user = f"【用法用量原文】\n{dosage_text}\n\n【禁忌原文】\n{contra_text}"
    body = json.dumps({
        "model": model, "temperature": temperature,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
    }).encode("utf-8")
    req = urllib.request.Request(base + "/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def call_parse(dosage, contra, retries=3):
    for attempt in range(retries):
        try:
            return parse_strict_json(glm_rewrite(dosage, contra))
        except Exception as e:  # noqa: BLE001
            print(f"    retry {attempt + 1}: {type(e).__name__}: {str(e)[:80]}", flush=True)
            time.sleep(1 + attempt)
    return None


def tamper_ops(text, is_dosage, rng, others):
    ops = [neg_num, neg_freq, neg_unit, neg_flip, neg_pop] if is_dosage else [neg_num, neg_flip, neg_pop]
    out = []
    for fn in ops:
        for _ in range(20):
            b = fn(text, rng)
            if b and b != text:
                out.append((fn.__name__, b))
                break
    if not is_dosage:
        for _ in range(20):
            b = neg_allergen(text, rng, others)
            if b and b != text:
                out.append(("neg_allergen", b))
                break
    return out


def main():
    load_dotenv()
    with open(SEED_FILE, encoding="utf-8") as f:
        drugs = json.load(f)
    os.makedirs(SEM_DIR, exist_ok=True)
    rng = random.Random(91000)
    total_calls = 0

    for split, idxs in SPLIT_DRUGS.items():
        rows = []
        seen = set()
        for di in idxs:
            drug = drugs[di]
            name = drug["drug_name"]
            src_d, src_c = drug["dosage"], drug["contraindications"]
            others = [d["drug_name"] for j, d in enumerate(drugs) if j != di]

            # ---- 正样本：原始字段 → 真实 LLM 改写 ----
            got = 0
            for v in range(CLEAN_VARIANTS[split]):
                obj = call_parse(src_d, src_c)
                total_calls += 1
                if not obj:
                    continue
                for field, src in (("dosage", src_d), ("contraindication", src_c)):
                    b = obj[field].strip()
                    key = (src, b)
                    if not b or key in seen:
                        continue
                    if not entity_consistent(src, b):
                        print(f"  [skip pos] {name} {field} 实体不一致: {b[:50]}", flush=True)
                        continue
                    seen.add(key)
                    rows.append({"drug": name, "a": src, "b": b, "label": 1, "op": "real_glm_pos"})
                    got += 1
            print(f"[{split}] {name}: 正样本 {got}", flush=True)

            # ---- 硬负样本：篡改原文 → 真实 LLM 改写（LLM 忠实复述篡改后的信息）----
            cands = [("dosage", fn, t) for fn, t in tamper_ops(src_d, True, rng, others)]
            cands += [("contraindication", fn, t) for fn, t in tamper_ops(src_c, False, rng, others)]
            rng.shuffle(cands)
            need = NEG_PER_DRUG[split]
            neg_got = 0
            for field, fn, tampered in cands:
                if neg_got >= need:
                    break
                if field == "dosage":
                    obj = call_parse(tampered, src_c)
                else:
                    obj = call_parse(src_d, tampered)
                total_calls += 1
                if not obj:
                    continue
                b = obj[field].strip()
                src = src_d if field == "dosage" else src_c
                key = (src, b)
                if not b or key in seen:
                    continue
                if not valid_hard_negative(fn, src, tampered, b, others):
                    print(f"  [skip neg] {name} {field} {fn} 改写未体现篡改: {b[:50]}", flush=True)
                    continue
                seen.add(key)
                rows.append({"drug": name, "a": src, "b": b, "label": 0, "op": "real_glm_neg_" + fn})
                neg_got += 1
            print(f"[{split}] {name}: 负样本 {neg_got}", flush=True)

        out = os.path.join(SEM_DIR, f"real_{split}.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        pos = sum(1 for r in rows if r["label"] == 1)
        print(f"== {split}: total {len(rows)} (pos {pos} / neg {len(rows) - pos}) -> {os.path.relpath(out, ROOT)}", flush=True)

    print(f"GLM calls: {total_calls}", flush=True)


if __name__ == "__main__":
    main()
