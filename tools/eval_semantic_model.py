# -*- coding: utf-8 -*-
"""
语义一致性模型评测：直接复用 engine/semantic_verify.py（与线上第三道校验同一模型与阈值）。

评测集：
  dataset/semantic/test.jsonl       规则模板测试集（Step 3 原有口径）
  dataset/semantic/real_test.jsonl  真实 GLM 改写测试集（Step 5 新增）
  dataset/semantic/hard_test.jsonl  真实改写数字篡改难负例（Step 5 新增）
  test_real_all                     上述 real_test + hard_test 合并口径

判定复用 engine/semantic_verify.py：模型概率 ≥ 阈值 且 数字实体护栏通过 才算一致。

产出：reports/semantic_eval.json（含 acc / macro-F1 / 各类 P,R / 混淆矩阵 / 误判样例）；加 --tag baseline 时写 semantic_eval_baseline.json。

用法：image-engine/bin/python tools/eval_semantic_model.py [--tag baseline]
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "engine"))
import semantic_verify  # noqa: E402

SEM_DIR = os.path.join(ROOT, "dataset", "semantic")
REPORT_DIR = os.path.join(ROOT, "reports")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def eval_set(rows):
    items = [{"field": "pair", "a": r["a"], "b": r["b"]} for r in rows]
    res = semantic_verify.judge(items)["results"]
    probs = [x["prob"] for x in res]
    pred = [1 if x["consistent"] else 0 for x in res]
    true = [int(r["label"]) for r in rows]
    n = len(rows)
    acc = sum(p == t for p, t in zip(pred, true)) / n
    per = {}
    for cls, name in ((1, "consistent"), (0, "inconsistent")):
        tp = sum(1 for p, t in zip(pred, true) if p == cls and t == cls)
        fp = sum(1 for p, t in zip(pred, true) if p == cls and t != cls)
        fn = sum(1 for p, t in zip(pred, true) if p != cls and t == cls)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[name] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                     "support": int(sum(1 for t in true if t == cls))}
    cm = [[0, 0], [0, 0]]
    for t, p in zip(true, pred):
        cm[t][p] += 1
    errors = []
    for r, p, pr, t in zip(rows, pred, probs, true):
        if p != t:
            if len(errors) < 8:
                errors.append({"label": t, "pred": p, "prob": pr, "drug": r.get("drug", ""),
                               "a": r["a"][:90], "b": r["b"][:90], "op": r.get("op", "")})
    return {
        "n": n, "accuracy": round(acc, 4),
        "macro_f1": round((per["consistent"]["f1"] + per["inconsistent"]["f1"]) / 2, 4),
        "per_class": per, "confusion_matrix": cm,
        "confusion_labels": {"rows": ["inconsistent(0)", "consistent(1)"], "cols": ["pred_0", "pred_1"]},
        "errors": errors,
    }


def main():
    tag = "baseline" if "--tag" in sys.argv and sys.argv[sys.argv.index("--tag") + 1] == "baseline" else ""
    meta = {}
    meta_path = os.path.join(ROOT, "models", "semantic", "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    out = {"model_dir": "models/semantic", "threshold": meta.get("threshold"), "max_len": meta.get("max_len"), "sets": {}}
    sets = (("test", "test.jsonl"), ("test_real", "real_test.jsonl"),
            ("test_hard", "hard_test.jsonl"), ("test_real_all", None))
    for name, fn in sets:
        if fn is None:
            # 真实改写正/负样本 + 数字篡改难负例合并口径
            rows = []
            for f2 in ("real_test.jsonl", "hard_test.jsonl"):
                p2 = os.path.join(SEM_DIR, f2)
                if os.path.exists(p2):
                    rows += load_jsonl(p2)
        else:
            p = os.path.join(SEM_DIR, fn)
            if not os.path.exists(p):
                continue
            rows = load_jsonl(p)
        if not rows:
            continue
        m = eval_set(rows)
        out["sets"][name] = m
        print(f"[{name}] n={m['n']} acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
              f"pos_cons={m['per_class']['consistent']['recall']:.3f} neg_cons={m['per_class']['inconsistent']['recall']:.3f}")
    fname = "semantic_eval_baseline.json" if tag == "baseline" else "semantic_eval.json"
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, fname), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved:", os.path.join("reports", fname))


if __name__ == "__main__":
    main()
