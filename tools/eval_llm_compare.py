# -*- coding: utf-8 -*-
"""
Step 4 对比实验：GLM-4-Flash（线上主链路） vs Qwen2.5-0.5B-Instruct + LoRA（自训适配器）

测试集：dataset/sft/test.jsonl（40 条，2 个未出现在训练中的药品）
指标：
  - JSON 合法率：输出可严格解析为 {"dosage","contraindication"} 对象的比例（解析逻辑与 internal/llm/llm.go 一致）
  - 字段完整率：dosage 与 contraindication 均为非空字符串的比例
  - 实体一致率：输出中每个"数字+单位"实体都能在对应原文中找到的比例（与 internal/verify 同口径）
  - 语义一致率：自训 rbt3 语义模型判定原文 vs 改写一致的比例（engine/semantic_verify.py）
  - 平均/中位耗时（ms）

产出：
  reports/llm_compare.json   汇总 + 逐条明细
  reports/llm_compare.csv    逐条对比表
  reports/llm_compare.md     汇总表（PPT 直接引用）

用法：image-engine/bin/python tools/eval_llm_compare.py
"""
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "engine"))
from local_llm import generate_raw as lora_generate_raw, parse_strict_json  # noqa: E402

SFT_TEST = os.path.join(ROOT, "dataset", "sft", "test.jsonl")
SEED_DRUGS = os.path.join(ROOT, "data", "seed_drugs.json")
REPORT_DIR = os.path.join(ROOT, "reports")
SEMANTIC_SCRIPT = os.path.join(ROOT, "engine", "semantic_verify.py")

ENTITY_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(粒|片|袋|支|瓶|丸|贴|喷|滴|毫克|mg|克|g|毫升|ml|ML|次|天|日|小时|周|岁)")
CN_NUM = {"零": "0", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5",
          "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"}
UNIT_CHARS = set("粒片袋支瓶丸贴喷滴次天日周岁克毫")
UNIT_ALIAS = {"mg": "毫克", "g": "克", "ml": "毫升", "ML": "毫升", "日": "天"}

SYSTEM_PROMPT = """你是面向老年患者的用药说明通俗化助手。你的任务是把药品说明书的"用法用量"与"禁忌"
改写为老人能听懂的大白话。必须遵守：
1. 只改写输入中已有的信息，禁止添加、编造、推测任何数字、药品名、剂量、频次、症状。
2. 所有数字、单位、频次必须与原文完全一致，一个字都不能改。
3. 语气口语化，句子短，适合朗读。
4. 必须严格返回纯 JSON，格式为 {"dosage":"...","contraindication":"..."}，不要任何其他文字、解释或 markdown 标记。"""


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


def normalize_cn_numerals(s):
    out, n = [], len(s)
    for i, ch in enumerate(s):
        if ch in CN_NUM and i + 1 < n and s[i + 1] in UNIT_CHARS:
            out.append(CN_NUM[ch])
        else:
            out.append(ch)
    return "".join(out)


def entities(text):
    text = normalize_cn_numerals(text)
    out = []
    for m in ENTITY_RE.finditer(text):
        num, unit = m.group(1), UNIT_ALIAS.get(m.group(2), m.group(2))
        e = num + unit
        if e not in out:
            out.append(e)
    return out


def window_contains(baseline, ent):
    baseline = normalize_cn_numerals(baseline)
    m = re.match(r"(\d+(?:\.\d+)?)(\D+)$", ent)
    if not m:
        return ent in baseline
    digits, unit = m.group(1), m.group(2)
    alias = {"毫克": "(?:毫克|mg)", "克": "(?:克|g)", "毫升": "(?:毫升|ml|ML)", "天": "(?:天|日)"}.get(unit, re.escape(unit))
    return re.search(re.escape(digits) + r"\s*" + alias, baseline) is not None


def _squash(s):
    return re.sub(r"\s+", "", s or "")


def match_drug(inp, drugs):
    """SFT input 有 4 种样式（【】标注 / 冒号标注 / 无标注 / 分行），统一用知识库原文做包含匹配取回药品"""
    sq = _squash(inp)
    for d in drugs:
        if _squash(d["dosage"]) in sq and _squash(d["contraindications"]) in sq:
            return d
    return None


def split_input(inp, drugs):
    d = match_drug(inp, drugs)
    if d:
        return d["dosage"], d["contraindications"], d.get("drug_name", "")
    m = re.search(r"【用法用量原文】\n(.*?)\n\n【禁忌原文】\n(.*)", inp, re.S)
    if m:
        return m.group(1).strip(), m.group(2).strip(), ""
    return inp, "", ""


def glm_rewrite(dosage_text, contra_text):
    api_key = os.environ.get("ZHIPU_API_KEY", "")
    base = os.environ.get("ZHIPU_BASE", "https://open.bigmodel.cn/api/paas/v4").rstrip("/")
    model = os.environ.get("ZHIPU_MODEL", "glm-4-flash")
    user = f"【用法用量原文】\n{dosage_text}\n\n【禁忌原文】\n{contra_text}"
    body = json.dumps({
        "model": model, "temperature": 0.2,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
    }).encode("utf-8")
    req = urllib.request.Request(base + "/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    latency_ms = int((time.time() - t0) * 1000)
    return data["choices"][0]["message"]["content"], latency_ms


def run_semantic(items):
    """批量调用自训 rbt3 语义一致性判定脚本"""
    if not items:
        return []
    p = subprocess.run([sys.executable, SEMANTIC_SCRIPT], input=json.dumps({"items": items}, ensure_ascii=False),
                       capture_output=True, text=True, timeout=180)
    line = p.stdout.strip().splitlines()[-1]
    resp = json.loads(line)
    return resp.get("results", []) if resp.get("ok") else []


def evaluate_model(name, samples, semantic_results, drugs):
    """samples: [{raw, latency_ms, error}]；semantic_results: 与 samples 等长列表，每项为 {field: consistent}"""
    n = len(samples)
    json_ok, field_ok, ent_ok, sem_ok = 0, 0, 0, 0
    sem_field = {"dosage": 0, "contraindication": 0}
    parsed_list = []
    for i, (s, row) in enumerate(zip(samples, rows)):
        src_dos, src_con, drug_name = split_input(row["input"], drugs)
        obj = None
        if s.get("error"):
            raw = ""
        else:
            raw = s["raw"]
        try:
            obj = parse_strict_json(raw)
            json_ok += 1
            if obj.get("dosage") and obj.get("contraindication"):
                field_ok += 1
        except Exception:  # noqa: BLE001
            obj = None
        # 实体一致
        e_all, e_hit, ents, misses = 0, 0, [], []
        if obj:
            for field, src in (("dosage", src_dos), ("contraindication", src_con)):
                for ent in entities(obj.get(field, "")):
                    e_all += 1
                    ents.append(ent)
                    if window_contains(src, ent):
                        e_hit += 1
                    else:
                        misses.append(ent)
        ent_ok += 1 if (obj and e_all > 0 and e_hit == e_all) else (1 if (obj and e_all == 0) else 0)
        # 语义一致
        sr = semantic_results[i] if i < len(semantic_results) else {}
        fields = sr.get("fields", {}) if sr else {}
        probs = sr.get("probs", {}) if sr else {}
        for fk, fv in fields.items():
            if fv:
                sem_field[fk] = sem_field.get(fk, 0) + 1
        if fields and all(v for v in fields.values()):
            sem_ok += 1
        parsed_list.append({
            "idx": i, "drug": drug_name, "raw": raw,
            "latency_ms": s.get("latency_ms"), "error": s.get("error", ""),
            "parsed": obj, "entities_total": e_all, "entities_hit": e_hit,
            "entity_misses": misses,
            "semantic": fields, "semantic_probs": probs,
        })
    lats = [s["latency_ms"] for s in samples if s.get("latency_ms")]
    summary = {
        "model": name, "n": n,
        "json_valid_rate": round(json_ok / n, 4),
        "field_complete_rate": round(field_ok / n, 4),
        "entity_consistent_rate": round(ent_ok / n, 4),
        "semantic_consistent_rate": round(sem_ok / n, 4),
        "semantic_dosage_consistent_rate": round(sem_field.get("dosage", 0) / n, 4),
        "semantic_contra_consistent_rate": round(sem_field.get("contraindication", 0) / n, 4),
        "latency_mean_ms": round(statistics.mean(lats), 1) if lats else 0,
        "latency_median_ms": round(statistics.median(lats), 1) if lats else 0,
        "latency_p95_ms": round(sorted(lats)[int(0.95 * (len(lats) - 1))], 1) if lats else 0,
    }
    return summary, parsed_list


def main():
    global rows
    load_dotenv()
    with open(SFT_TEST, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    with open(SEED_DRUGS, encoding="utf-8") as f:
        drugs = json.load(f)
    print(f"test samples: {len(rows)}", flush=True)
    rescore = "--rescore" in sys.argv

    lora_only = "--lora-only" in sys.argv
    if rescore or lora_only:
        # 复用已生成的原始输出（rescore 两个模型都不重跑；lora-only 只重跑 LoRA，GLM 结果复用）
        prev = json.load(open(os.path.join(REPORT_DIR, "llm_compare.json"), encoding="utf-8"))
        glm_samples = [{k: x[k] for k in ("raw", "latency_ms", "error")} for x in prev["details"]["glm"]]
        print(f"reused {len(glm_samples)} GLM outputs", flush=True)
    if rescore:
        lora_samples = [{k: x[k] for k in ("raw", "latency_ms", "error")} for x in prev["details"]["lora"]]
        print(f"rescore: reused {len(lora_samples)} LoRA outputs", flush=True)
    elif lora_only:
        lora_samples = []
        for i, row in enumerate(rows):
            src_dos, src_con, _ = split_input(row["input"], drugs)
            err = ""
            raw, lat = "", None
            try:
                raw, lat = lora_generate_raw(src_dos, src_con)
                parse_strict_json(raw)  # 只校验是否能解析，解析失败也保留 raw
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
            lora_samples.append({"raw": raw, "latency_ms": lat, "error": err})
            print(f"  LoRA [{i+1}/{len(rows)}] {lat}ms {'ERR ' + err if err else 'ok'}", flush=True)
    else:
        # ---- GLM-4-Flash ----
        glm_samples = []
        for i, row in enumerate(rows):
            src_dos, src_con, _ = split_input(row["input"], drugs)
            err = ""
            raw, lat = "", None
            for attempt in range(3):
                try:
                    raw, lat = glm_rewrite(src_dos, src_con)
                    err = ""
                    break
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"
                    time.sleep(1 + attempt)
            glm_samples.append({"raw": raw, "latency_ms": lat, "error": err})
            print(f"  GLM [{i+1}/{len(rows)}] {lat}ms {'ERR ' + err if err else 'ok'}", flush=True)
            time.sleep(0.3)

        # ---- LoRA ----
        lora_samples = []
        for i, row in enumerate(rows):
            src_dos, src_con, _ = split_input(row["input"], drugs)
            err = ""
            raw, lat = "", None
            try:
                raw, lat = lora_generate_raw(src_dos, src_con)
                parse_strict_json(raw)  # 只校验是否能解析，解析失败也保留 raw
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
            lora_samples.append({"raw": raw, "latency_ms": lat, "error": err})
            print(f"  LoRA [{i+1}/{len(rows)}] {lat}ms {'ERR ' + err if err else 'ok'}", flush=True)

    # ---- 语义一致率（自训 rbt3 批量判定）----
    def semantic_for(samples):
        items, spans = [], []
        for s, row in zip(samples, rows):
            src_dos, src_con, _ = split_input(row["input"], drugs)
            try:
                obj = parse_strict_json(s["raw"])
            except Exception:  # noqa: BLE001
                obj = None
            start = len(items)
            if obj:
                items.append({"field": "dosage", "a": src_dos, "b": obj["dosage"]})
                items.append({"field": "contraindication", "a": src_con, "b": obj["contraindication"]})
            spans.append((start, len(items)))
        results = run_semantic(items)
        out = []
        for start, end in spans:
            d, pr = {}, {}
            for r in results[start:end]:
                d[r["field"]] = bool(r["consistent"])
                pr[r["field"]] = r.get("prob")
            out.append({"fields": d, "probs": pr})
        return out

    glm_sem = semantic_for(glm_samples)
    lora_sem = semantic_for(lora_samples)

    glm_sum, glm_details = evaluate_model("GLM-4-Flash", glm_samples, glm_sem, drugs)
    lora_sum, lora_details = evaluate_model("Qwen2.5-0.5B-Instruct + LoRA", lora_samples, lora_sem, drugs)

    out = {
        "test_set": "dataset/sft/test.jsonl",
        "n": len(rows),
        "summary": {"glm": glm_sum, "lora": lora_sum},
        "details": {"glm": glm_details, "lora": lora_details},
    }
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "llm_compare.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    with open(os.path.join(REPORT_DIR, "llm_compare.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["idx", "drug", "glm_json_ok", "glm_latency_ms", "glm_sem", "lora_json_ok", "lora_latency_ms", "lora_sem", "lora_raw"])
        for g, lo in zip(glm_details, lora_details):
            w.writerow([g["idx"], g["drug"], int(bool(g["parsed"])), g["latency_ms"],
                        all(g["semantic"].values()) if g["semantic"] else 0,
                        int(bool(lo["parsed"])), lo["latency_ms"],
                        all(lo["semantic"].values()) if lo["semantic"] else 0, lo["raw"]])

    lines = [
        "# GLM-4-Flash vs Qwen2.5-0.5B-Instruct + LoRA 对比（test 40 条）",
        "",
        "| 指标 | GLM-4-Flash（线上主链路） | Qwen2.5-0.5B + LoRA（自训） |",
        "|---|---|---|",
        f"| JSON 合法率 | {glm_sum['json_valid_rate']:.1%} | {lora_sum['json_valid_rate']:.1%} |",
        f"| 字段完整率 | {glm_sum['field_complete_rate']:.1%} | {lora_sum['field_complete_rate']:.1%} |",
        f"| 数字/单位与原文一致率 | {glm_sum['entity_consistent_rate']:.1%} | {lora_sum['entity_consistent_rate']:.1%} |",
        f"| 语义一致率（整体，自训 rbt3） | {glm_sum['semantic_consistent_rate']:.1%} | {lora_sum['semantic_consistent_rate']:.1%} |",
        f"| 语义一致率（用法用量） | {glm_sum['semantic_dosage_consistent_rate']:.1%} | {lora_sum['semantic_dosage_consistent_rate']:.1%} |",
        f"| 语义一致率（禁忌） | {glm_sum['semantic_contra_consistent_rate']:.1%} | {lora_sum['semantic_contra_consistent_rate']:.1%} |",
        f"| 平均耗时 | {glm_sum['latency_mean_ms']:.0f} ms | {lora_sum['latency_mean_ms']:.0f} ms |",
        f"| 中位耗时 | {glm_sum['latency_median_ms']:.0f} ms | {lora_sum['latency_median_ms']:.0f} ms |",
    ]
    with open(os.path.join(REPORT_DIR, "llm_compare.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n=== SUMMARY ===")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
