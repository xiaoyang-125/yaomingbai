# -*- coding: utf-8 -*-
"""
Step 1 数据资产：文本数据集

1) dataset/sft/{train,val,test}.jsonl
   {"instruction": 系统提示词, "input": 原文, "output": '{"dosage":"...","contraindication":"..."}'}
   15 药 × 20 条 = 300 条，按药品划分 train(药0-11)/val(药12)/test(药13-14)

2) dataset/semantic/{train,val,test}.jsonl
   {"drug","a","b","label","op"}  a=原文句, b=改写句, label=1 语义一致 / 0 语义不一致
   正样本：同义改写/数字中文互转/语序调整；负样本：改剂量/改频次/改单位/否定翻转/改人群/改药名
   15 药 × (14 正 + 14 负) = 420 条，同药品划分

用法：python tools/gen_text_datasets.py
"""
import json
import os
import random
import re
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEED_FILE = os.path.join(ROOT, "data", "seed_drugs.json")
SFT_DIR = os.path.join(ROOT, "dataset", "sft")
SEM_DIR = os.path.join(ROOT, "dataset", "semantic")

# 按药品划分（同一药品不跨集）：test 选条款最丰富的 2 个药，val 1 个药
SPLIT_DRUGS = {"train": [0, 1, 2, 3, 5, 6, 7, 8, 10, 12, 13, 14], "val": [9], "test": [4, 11]}
N_SFT_PER_DRUG = 20
N_SEM_PER_CLASS = 24

# 与 internal/llm/llm.go 中 systemPrompt 保持一致
SYSTEM_PROMPT = """你是面向老年患者的用药说明通俗化助手。你的任务是把药品说明书的"用法用量"与"禁忌"
改写为老人能听懂的大白话。必须遵守：
1. 只改写输入中已有的信息，禁止添加、编造、推测任何数字、药品名、剂量、频次、症状。
2. 所有数字、单位、频次必须与原文完全一致，一个字都不能改。
3. 语气口语化，句子短，适合朗读。
4. 必须严格返回纯 JSON，格式为 {"dosage":"...","contraindication":"..."}，不要任何其他文字、解释或 markdown 标记。"""

# ---------------- 白话改写规则（用法用量 / 禁忌） ----------------

DOSAGE_RULES = [
    (r"（早晚各一次）", ["（早上和晚上各一次）", "（早上一次、晚上一次）"]),
    (r"开水冲服", ["用开水冲开喝", "倒开水冲开喝"]),
    (r"口服。", ["吃。", "用温水送服。"]),
    (r"口服[，。]?", ["吃", "直接吃"]),
    (r"口含。", ["含在嘴里。"]),
    (r"口含", ["含在嘴里"]),
    (r"含化", ["含在嘴里化开"]),
    (r"外用。", ["抹在皮肤上用。"]),
    (r"外用", ["抹在皮肤上用"]),
    (r"一次", ["每次"]),
    (r"一日", ["每天", "一天"]),
    (r"每日", ["每天"]),
    (r"服用", ["吃"]),
    (r"用时摇匀", ["用之前摇一摇"]),
    (r"摇匀后服用", ["摇匀再吃"]),
    (r"混匀后服用", ["搅匀再吃"]),
    (r"将本品倒入", ["把药倒进"]),
    (r"可以咀嚼", ["可以嚼着吃"]),
    (r"小儿酌减", ["小孩要少用一些"]),
    (r"可间隔", ["可以隔"]),
    (r"重复用药一次", ["再吃一次"]),
    (r"不得超过", ["不能超过"]),
    (r"饭前", ["吃饭前"]),
    (r"12岁以上儿童", ["12岁以上的小孩"]),
    (r"儿童", ["小孩"]),
    (r"成人", ["大人", "成年人"]),
    (r"清洁伤口后", ["把伤口冲干净后"]),
    (r"将创可贴贴于患处", ["把创可贴贴在伤口上"]),
    (r"每日更换", ["每天换"]),
    (r"更换1次", ["换1次"]),
    (r"若持续", ["如果一直"]),
    (r"发热或疼痛", ["发烧或疼"]),
    (r"贴于患处", ["贴在伤口上"]),
]

CONTRA_RULES = [
    (r"对本品任何成份过敏者", ["对这款药任何成分过敏的人", "对这款药里的任何一种成分过敏的人"]),
    (r"对本品成份过敏者", ["对这款药成分过敏的人"]),
    (r"对本品及所含成份过敏者", ["对这款药和里面成分过敏的人"]),
    (r"对本品过敏者", ["对这款药过敏的人"]),
    (r"对本品", ["对这款药"]),
    (r"过敏者", ["过敏的人"]),
    (r"孕妇及哺乳期妇女", ["怀孕和喂奶的妇女"]),
    (r"患者", ["的人", "病人"]),
    (r"严重肝肾功能不全", ["肝和肾有严重毛病"]),
    (r"肝功能不全", ["肝不好"]),
    (r"肾功能不全", ["肾不好"]),
    (r"活动性消化道溃疡", ["胃溃疡正在发作"]),
    (r"酒精过敏", ["对酒精过敏"]),
    (r"风寒感冒者", ["受凉感冒的人"]),
    (r"糖尿病患者", ["有糖尿病的人"]),
    (r"皮肤破溃化脓者", ["皮肤破了流脓的人"]),
    (r"禁用", ["不能用", "千万不能用"]),
    (r"慎用", ["要小心用", "用之前先问医生"]),
    (r"不宜使用", ["最好不要用"]),
    (r"不适用", ["不适合用"]),
    (r"心脏疾病", ["心脏有毛病"]),
    (r"心律失常", ["心跳不齐"]),
]


def plain(text, rules, rng):
    for pat, variants in rules:
        text = re.sub(pat, lambda m: rng.choice(variants), text)
    return text


# ---------------- SFT 指令集 ----------------

INPUT_STYLES = [
    "【用法用量原文】\n{d}\n\n【禁忌原文】\n{c}",
    "用法用量：{d}\n禁忌：{c}",
    "{d}\n{c}",
    "【用法用量】\n{d}\n【禁忌】\n{c}",
]


def build_sft(drugs):
    rows = {"train": [], "val": [], "test": []}
    for di, drug in enumerate(drugs):
        split = next(sp for sp, idxs in SPLIT_DRUGS.items() if di in idxs)
        for k in range(N_SFT_PER_DRUG):
            rng = random.Random(50000 + di * 100 + k)
            d = drug["dosage"]
            c = drug["contraindications"]
            user = INPUT_STYLES[k % len(INPUT_STYLES)].format(d=d, c=c)
            if k % 5 == 4:  # 少量样本：句子间换行，模拟 OCR 分行
                user = user.replace("。", "。\n").replace("；", "；\n")
            out = json.dumps(
                {"dosage": plain(d, DOSAGE_RULES, rng), "contraindication": plain(c, CONTRA_RULES, rng)},
                ensure_ascii=False,
            )
            rows[split].append({"instruction": SYSTEM_PROMPT, "input": user, "output": out})
    return rows


# ---------------- 语义一致句对 ----------------

def clauses(text):
    return [p.strip() for p in re.split(r"[；;。]", text) if len(p.strip()) >= 6]


_CN_DIGITS = "零一二三四五六七八九"


def _int_to_cn(n):
    if n < 10:
        return _CN_DIGITS[n]
    if n == 10:
        return "十"
    if n < 20:
        return "十" + _CN_DIGITS[n - 10]
    if n < 100 and n % 10 == 0:
        return _CN_DIGITS[n // 10] + "十"
    if n < 100:
        return _CN_DIGITS[n // 10] + "十" + _CN_DIGITS[n % 10]
    return str(n)


_CN_UNIT = r"(?:粒|片|袋|支|瓶|丸|贴|次|天|日|小时|分钟|毫升|毫克|克|岁)"


def pos_cn_num(s, rng):
    def repl(m):
        n = int(m.group(1))
        return _int_to_cn(n) if 1 <= n <= 59 else m.group(1)
    out = re.sub(r"(\d{1,2})(?=" + _CN_UNIT + r")", repl, s)
    return out if out != s else None


POS_SYN = [
    ("口服", "吃"), ("一日", "每天"), ("每日", "每天"), ("禁用", "不能用"),
    ("慎用", "小心用"), ("孕妇", "怀孕的妇女"), ("患者", "病人"), ("过敏者", "过敏的人"),
    ("成人", "大人"), ("儿童", "小孩"), ("开水冲服", "用开水冲开喝"), ("口含", "含在嘴里"),
    ("外用", "抹在皮肤上"), ("不得超过", "不能超过"), ("不宜使用", "最好不要用"),
    ("不适用", "不适合用"), ("可间隔", "可以隔"), ("酌减", "减量"), ("本品", "这款药"),
    ("哺乳期妇女", "喂奶的妇女"), ("一次", "每次"), ("用时摇匀", "用时摇一摇"),
]


def pos_syn(s, rng):
    hits = [pair for pair in POS_SYN if pair[0] in s]
    if not hits:
        return None
    picked = rng.sample(hits, k=rng.randint(1, min(3, len(hits))))
    out = s
    for a, b in picked:
        out = out.replace(a, b)
    return out if out != s else None


def pos_reorder(s, rng):
    parts = [p for p in s.split("，") if p.strip()]
    if len(parts) < 2:
        return None
    rng.shuffle(parts)
    out = "，".join(parts)
    return out if out != s else None


def pos_gloss(s, rng):
    out = s.replace("（早晚各一次）", "，早上和晚上各一次").replace("本品", "这款药")
    return out if out != s else None


_DOSE_RE = re.compile(r"(\d+(?:\.\d+)?)(?=(?:粒|片|袋|支|瓶|丸|贴|次|毫升|毫克|克))")


def neg_num(s, rng):
    matches = list(_DOSE_RE.finditer(s))
    if not matches:
        return None
    m = rng.choice(matches)
    raw = m.group(1)
    val = float(raw)
    cands = [val + 1, val + 2, max(1.0, val - 1), val * 2]
    cands = [c for c in cands if c != val and c > 0]
    new = rng.choice(cands)
    new_s = str(int(new)) if new == int(new) and "." not in raw else ("%.1f" % new)
    out = s[:m.start(1)] + new_s + s[m.end(1):]
    return out if out != s else None


def neg_freq(s, rng):
    m = re.search(r"(一日|每日|每天)(\d+)次", s)
    if not m:
        return None
    n = int(m.group(2))
    newn = n + 1 if rng.random() < 0.5 else max(1, n - 1)
    if newn == n:
        newn = n + 2
    out = s[:m.start(2)] + str(newn) + s[m.end(2):]
    return out


def neg_rate(s, rng):
    m = re.search(r"(4-6|24|每小时)(小时|小时内)", s)
    if not m:
        return None
    repl = {"4-6": "2-3", "24": "12", "每小时": "每2小时"}.get(m.group(1), "每2小时")
    return s[:m.start(1)] + repl + s[m.end(1):]


def neg_unit(s, rng):
    m = re.search(r"(?<=\d)(粒|片|袋|支)", s)
    if not m:
        return None
    swap = {"粒": "片", "片": "粒", "袋": "片", "支": "袋"}
    return s[:m.start(1)] + swap[m.group(1)] + s[m.end(1):]


FLIP_MAP = [
    ("禁用", "可用"), ("不能用", "可以用"), ("不得", "可以"), ("不宜使用", "可以使用"),
    ("不适用", "适用"), ("慎用", "放心用"), ("禁止", "允许"), ("避免", "可以"),
]


def neg_flip(s, rng):
    hits = [(a, b) for a, b in FLIP_MAP if a in s]
    if not hits:
        return None
    a, b = rng.choice(hits)
    return s.replace(a, b, 1)


def neg_pop(s, rng):
    if "成人" in s:
        return s.replace("成人", "儿童", 1)
    m = re.search(r"(\d+)岁以上儿童", s)
    if m:
        n = int(m.group(1))
        return s[:m.start(1)] + str(max(1, n - 6)) + s[m.end(1):]
    return None


def neg_allergen(s, rng, other_drugs):
    if "阿司匹林" in s:
        return s.replace("阿司匹林", rng.choice(["头孢", "青霉素", "布洛芬"]), 1)
    if "本品" in s:
        return s.replace("本品", rng.choice(other_drugs), 1)
    return None


def segments(text):
    """按 。；， 细切到短语级，扩大句对覆盖面"""
    return [p.strip() for p in re.split(r"[；;。，,]", text) if len(p.strip()) >= 4]


def build_semantic(drugs):
    rows = {"train": [], "val": [], "test": []}
    for di, drug in enumerate(drugs):
        split = next(sp for sp, idxs in SPLIT_DRUGS.items() if di in idxs)
        other = [d["drug_name"] for j, d in enumerate(drugs) if j != di]
        rng = random.Random(70000 + di)
        sents = clauses(drug["dosage"]) + clauses(drug["contraindications"])
        segs = segments(drug["dosage"]) + segments(drug["contraindications"])
        if not sents:
            sents = [drug["dosage"], drug["contraindications"]]
        if not segs:
            segs = sents

        pos_pool, neg_pool = [], []

        def collect(pool, fn, s, tries, extra=None):
            seen = set()
            for _ in range(tries):
                b = fn(s, rng, extra) if extra is not None else fn(s, rng)
                if b and b != s and b not in seen:
                    seen.add(b)
                    pool.append((s, b, fn.__name__))

        for s in segs:
            for fn in (pos_cn_num, pos_syn):
                collect(pos_pool, fn, s, 15)
            for fn in (neg_num, neg_freq, neg_rate, neg_unit, neg_flip, neg_pop):
                collect(neg_pool, fn, s, 15)
            collect(neg_pool, neg_allergen, s, 8, extra=other)
        for s in sents:
            for fn in (pos_reorder, pos_gloss, pos_syn):
                collect(pos_pool, fn, s, 15)

        # ---- 字段级句对（与线上推理一致：a=整段原文, b=整段白话改写；负样本=篡改一处后再白话）----
        field_pos, field_neg = [], []
        neg_ops = (neg_num, neg_freq, neg_rate, neg_unit, neg_flip, neg_pop)
        for text, rules in ((drug["dosage"], DOSAGE_RULES), (drug["contraindications"], CONTRA_RULES)):
            seen_p = set()
            for _ in range(30):
                b = plain(text, rules, rng)
                if b != text and b not in seen_p:
                    seen_p.add(b)
                    field_pos.append((text, b, "pos_plain"))
            seen_n = set()
            segs_t = segments(text)
            for _ in range(10):
                ops = list(neg_ops) + [None]  # None 表示 neg_allergen
                rng.shuffle(ops)
                for fn in ops:
                    segs_shuffled = list(segs_t)
                    rng.shuffle(segs_shuffled)
                    done = False
                    for seg in segs_shuffled:
                        b_seg = neg_allergen(seg, rng, other) if fn is None else fn(seg, rng)
                        if b_seg and b_seg != seg:
                            tampered = text.replace(seg, b_seg, 1)
                            if tampered != text:
                                b = plain(tampered, rules, rng)
                                if b not in seen_n:
                                    seen_n.add(b)
                                    opname = "neg_field_allergen" if fn is None else "neg_field_" + fn.__name__
                                    field_neg.append((text, b, opname))
                            done = True
                            break
                    if done:
                        break

        def dedupe(pool):
            seen, out = set(), []
            for a, b, op in pool:
                if (a, b) not in seen:
                    seen.add((a, b))
                    out.append((a, b, op))
            return out

        pos_pool = dedupe(pos_pool)
        neg_pool = dedupe(neg_pool)
        field_pos = dedupe(field_pos)
        field_neg = dedupe(field_neg)

        def take(pool, n, field_pool):
            out = []
            if field_pool:
                fp = list(field_pool)
                rng.shuffle(fp)
                out.extend(fp[:max(1, n // 2)])
            rng.shuffle(pool)
            used_seg = Counter(x[0] for x in out)
            picked = {(x[0], x[1]) for x in out}
            for a, b, op in pool:
                if len(out) >= n:
                    break
                if used_seg[a] >= 4 or (a, b) in picked:
                    continue
                out.append((a, b, op))
                picked.add((a, b))
                used_seg[a] += 1
            return out

        for label, pool, fpool in ((1, pos_pool, field_pos), (0, neg_pool, field_neg)):
            for a, b, op in take(pool, N_SEM_PER_CLASS, fpool):
                rows[split].append({"drug": drug["drug_name"], "a": a, "b": b, "label": label, "op": op})
    return rows


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    with open(SEED_FILE, encoding="utf-8") as f:
        drugs = json.load(f)

    sft = build_sft(drugs)
    for sp, rows in sft.items():
        write_jsonl(os.path.join(SFT_DIR, sp + ".jsonl"), rows)
    print("SFT:", {sp: len(v) for sp, v in sft.items()}, "total", sum(len(v) for v in sft.values()))

    sem = build_semantic(drugs)
    for sp, rows in sem.items():
        write_jsonl(os.path.join(SEM_DIR, sp + ".jsonl"), rows)
    print("SEMANTIC:", {sp: len(v) for sp, v in sem.items()}, "total", sum(len(v) for v in sem.values()))
    for sp, rows in sem.items():
        c = Counter(r["label"] for r in rows)
        print(" ", sp, "label:", dict(c), "ops:", dict(Counter(r["op"] for r in rows)))

    # 抽样打印，人工检查自然度
    print("\n--- SFT 样例 ---")
    print(sft["val"][0]["input"])
    print("->", sft["val"][0]["output"])
    print("\n--- 语义正/负样例 ---")
    for r in sem["val"][:6]:
        print(r["label"], r["op"], "|", r["a"], "||", r["b"])


if __name__ == "__main__":
    main()
