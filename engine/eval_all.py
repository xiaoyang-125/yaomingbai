# -*- coding: utf-8 -*-
"""
一键评测汇总：把所有自训模型与数据集的实测数字汇总到 reports/final_summary.{md,json}（PPT 数字唯一来源）。

默认流程（约 1 分钟）：
  1) tools/eval_quality_real.py    实拍 20 张过质量模型（与线上 engine/quality_gate.py 同逻辑）
  2) tools/eval_semantic_model.py  语义模型在规则测试集 + 真实改写测试集上评测（与线上引擎同模型/阈值）
  3) 读取 reports/ 下各训练/对比报告，汇总为一张总表

可选：
  --with-ocr   追加实拍 OCR 评测（tools/eval_ocr_real.py，约 4–5 分钟）
  --with-llm   追加 GLM-4-Flash vs LoRA 对比评测（tools/eval_llm_compare.py，需联网调 API，约 5 分钟）

用法：image-engine/bin/python engine/eval_all.py [--with-ocr] [--with-llm]
"""
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPORT_DIR = os.path.join(ROOT, "reports")
PY = sys.executable


def run(script, *args):
    cmd = [PY, "-u", os.path.join(ROOT, script), *args]
    print(f"\n>>> {' '.join([script, *args])}", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    tail = (p.stdout or "").strip().splitlines()[-3:]
    for line in tail:
        print("   ", line)
    if p.returncode != 0:
        print("   [WARN] 失败:", (p.stderr or "").strip().splitlines()[-2:])


def load_report(name):
    p = os.path.join(REPORT_DIR, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_jsonl_count(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for l in f if l.strip())


def dataset_stats():
    img = {"train": 0, "val": 0, "test": 0}
    for split in img:
        img[split] = len(glob.glob(os.path.join(ROOT, "dataset", "images", split, "*", "*.jpg")))
    classes = {}
    for p in glob.glob(os.path.join(ROOT, "dataset", "images", "*", "*", "*.jpg")):
        c = os.path.basename(os.path.dirname(p))
        classes[c] = classes.get(c, 0) + 1
    positive = sum(classes.get(c, 0) for c in ("clear", "slant", "crumple"))
    negative = sum(v for k, v in classes.items() if k not in ("clear", "slant", "crumple"))
    sem_dir = os.path.join(ROOT, "dataset", "semantic")
    return {
        "images": {"total": sum(img.values()), **img, "classes": classes,
                   "positive": positive, "negative": negative},
        "real_photos": len(glob.glob(os.path.join(ROOT, "dataset", "real_photos", "*.jpg")))
        + len(glob.glob(os.path.join(ROOT, "dataset", "real_photos", "*.png"))),
        "sft": {s: load_jsonl_count(os.path.join(ROOT, "dataset", "sft", s + ".jsonl")) for s in ("train", "val", "test")},
        "semantic": {s: load_jsonl_count(os.path.join(sem_dir, s + ".jsonl"))
                     for s in ("train", "val", "test", "real_train", "real_val", "real_test",
                               "hard_train", "hard_val", "hard_test")},
    }


def main():
    if "--with-ocr" in sys.argv:
        run("tools/eval_ocr_real.py")
    if "--with-llm" in sys.argv:
        run("tools/eval_llm_compare.py")
    run("tools/eval_quality_real.py")
    run("tools/eval_semantic_model.py")

    ds = dataset_stats()
    q = load_report("quality_metrics.json") or {}
    qr = load_report("quality_real_photos.json") or {}
    sm = load_report("semantic_metrics.json") or {}
    se = load_report("semantic_eval.json") or {}
    lora = load_report("qwen_lora_metrics.json") or {}
    llm = load_report("llm_compare.json") or {}
    ocr = load_report("real_photos_ocr.json") or {}

    qt = q.get("test", {})
    st = (se.get("sets") or {}).get("test", {})
    sr = (se.get("sets") or {}).get("test_real", {})
    lm = lora.get("meta", {})
    s_llm = llm.get("summary", {})

    summary = {"dataset": ds, "quality": {}, "semantic": {}, "lora": {}, "llm_compare": {}, "ocr_real": {}}
    lines = ["# 药明白 · 实测指标汇总（reports/final_summary.md 自动生成，PPT 数字唯一来源）", ""]

    # ---- 数据集 ----
    lines += ["## 1. 数据资产", "", "| 项目 | 数量 | 说明 |", "|---|---|---|"]
    lines += [
        f"| 合成说明书图像 | {ds['images']['total']} 张 | train {ds['images']['train']} / val {ds['images']['val']} / test {ds['images']['test']}，按药品分组无泄漏 |",
        f"| 图像阴阳性 | 阳性 {ds['images']['positive']} / 阴性 {ds['images']['negative']} | 阳性 clear/slant/crumple；阴性 dark/glare/occluded/blur |",
        f"| 组员实拍照片 | {ds['real_photos']} 张 | 只进测试不参与训练 |",
        f"| SFT 指令集 | {sum(ds['sft'].values())} 条 | train {ds['sft']['train']} / val {ds['sft']['val']} / test {ds['sft']['test']} |",
        f"| 语义句对（规则） | {ds['semantic']['train'] + ds['semantic']['val'] + ds['semantic']['test']} 条 | train {ds['semantic']['train']} / val {ds['semantic']['val']} / test {ds['semantic']['test']} |",
        f"| 语义句对（真实改写） | {ds['semantic']['real_train'] + ds['semantic']['real_val'] + ds['semantic']['real_test']} 条 | train {ds['semantic']['real_train']} / val {ds['semantic']['real_val']} / test {ds['semantic']['real_test']} |",
        f"| 语义句对（数字篡改难负例） | {ds['semantic']['hard_train'] + ds['semantic']['hard_val'] + ds['semantic']['hard_test']} 条 | train {ds['semantic']['hard_train']} / val {ds['semantic']['hard_val']} / test {ds['semantic']['hard_test']} |",
        f"| 知识库药品 | {len(json.load(open(os.path.join(ROOT, 'data', 'seed_drugs.json'), encoding='utf-8')))} 条 | data/seed_drugs.json |",
        "",
    ]
    summary["dataset"] = ds

    # ---- 模型① 质量 ----
    lines += ["## 2. 模型① 图像质量判定（MobileNetV3-Small 迁移学习，7 类）", "", "| 指标 | 数值 |", "|---|---|"]
    if qt:
        lines += [
            f"| test 7 类准确率 | {qt.get('accuracy')} |",
            f"| test 阴阳性二分类准确率 | {qt.get('binary_accuracy')} |",
            f"| test 阳性放行率 | {qt.get('positive_pass_rate')} |",
            f"| test 阴性拦截率 | {qt.get('negative_intercept_rate')} |",
        ]
        summary["quality"]["test"] = {k: qt.get(k) for k in ("accuracy", "binary_accuracy", "positive_pass_rate", "negative_intercept_rate")}
    if qr:
        lines.append(f"| 实拍照片放行率 | {qr.get('pass')}/{qr.get('n')}（{qr.get('pass_rate')}） |")
        summary["quality"]["real_photos"] = {"pass": qr.get("pass"), "n": qr.get("n"), "pass_rate": qr.get("pass_rate")}
    lines.append("")

    # ---- 模型② 语义 ----
    lines += ["## 3. 模型② 语义一致性判定（hfl/rbt3 句对分类 + 数字实体护栏，第三道校验）", "", "| 测试集 | n | acc | macro-F1 | 一致召回 | 不一致召回 |", "|---|---|---|---|---|---|"]
    se_sets = se.get("sets", {})
    for name, key in (("规则模板测试集", "test"), ("真实大模型改写测试集", "test_real"),
                      ("数字篡改难负例测试集", "test_hard"), ("真实改写+难负例合并", "test_real_all")):
        m = se_sets.get(key) or {"test": st, "test_real": sr}.get(key)
        if m:
            pc = m.get("per_class", {})
            lines.append(f"| {name} | {m.get('n')} | {m.get('accuracy')} | {m.get('macro_f1')} | "
                         f"{pc.get('consistent', {}).get('recall')} | {pc.get('inconsistent', {}).get('recall')} |")
    lines += ["", f"阈值：{sm.get('threshold')}（验证集校准），max_len={sm.get('max_len')}，训练样本 {sm.get('split_sizes', {}).get('train')} 条"
                  f"（规则 {sm.get('split_sizes', {}).get('train', 0) - sm.get('split_sizes', {}).get('real_train', 0) - sm.get('split_sizes', {}).get('hard_train', 0)}"
                  f" + 真实改写 {sm.get('split_sizes', {}).get('real_train')} + 数字难负例 {sm.get('split_sizes', {}).get('hard_train')}）；"
                  "一致判定 = 模型概率 ≥ 阈值 且 改写数字实体均在原文。", ""]
    summary["semantic"] = {"threshold": sm.get("threshold"), "max_len": sm.get("max_len"),
                           "test_rule": st, "test_real": sr,
                           "test_hard": se_sets.get("test_hard"),
                           "test_real_all": se_sets.get("test_real_all")}

    # ---- 模型③ LoRA ----
    lines += ["## 4. 模型③ Qwen2.5-0.5B-Instruct + LoRA（说明书→白话 JSON）", "", "| 指标 | 数值 |", "|---|---|"]
    if lm:
        hist = lora.get("history", {})
        lines += [
            f"| LoRA 配置 | r={lm.get('lora_r')} alpha={lm.get('lora_alpha')} targets={','.join(lm.get('lora_target_modules', []))} 可训练 {lm.get('trainable_params'):,} ({100 * lm.get('trainable_params', 0) / max(1, lm.get('total_params', 1)):.3f}%) |",
            f"| 训练 | {lm.get('epochs')} epoch / batch {lm.get('batch_size')}×{lm.get('grad_accum')} / lr {lm.get('lr')} / {lm.get('device')} {lm.get('train_time_sec')}s |",
            f"| val loss 曲线 | {' → '.join(str(x) for x in hist.get('val_loss', []))} |",
            f"| val token acc | {' → '.join(str(x) for x in hist.get('val_token_acc', []))} |",
            f"| test loss / token acc | {lm.get('test_loss')} / {lm.get('test_token_acc')} |",
        ]
        summary["lora"] = lm
    lines.append("")

    # ---- GLM vs LoRA ----
    lines += ["## 5. 大模型改写对比（test 40 条）", "", "| 指标 | GLM-4-Flash（线上主链路） | Qwen2.5-0.5B + LoRA（自训） |", "|---|---|---|"]
    g, lo = s_llm.get("glm"), s_llm.get("lora")
    if g and lo:
        lines += [
            f"| JSON 合法率 | {g['json_valid_rate']:.1%} | {lo['json_valid_rate']:.1%} |",
            f"| 字段完整率 | {g['field_complete_rate']:.1%} | {lo['field_complete_rate']:.1%} |",
            f"| 数字/单位与原文一致率 | {g['entity_consistent_rate']:.1%} | {lo['entity_consistent_rate']:.1%} |",
            f"| 语义一致率（整体） | {g['semantic_consistent_rate']:.1%} | {lo['semantic_consistent_rate']:.1%} |",
            f"| 语义一致率（用法用量） | {g['semantic_dosage_consistent_rate']:.1%} | {lo['semantic_dosage_consistent_rate']:.1%} |",
            f"| 语义一致率（禁忌） | {g['semantic_contra_consistent_rate']:.1%} | {lo['semantic_contra_consistent_rate']:.1%} |",
            f"| 平均耗时 | {g['latency_mean_ms']:.0f} ms | {lo['latency_mean_ms']:.0f} ms |",
        ]
        summary["llm_compare"] = {"glm": g, "lora": lo}
    lines.append("")

    # ---- 实拍 OCR ----
    if ocr:
        lines += ["## 6. 实拍照片 OCR 覆盖（20 张，新检测阈值）", "", "| 指标 | 数值 |", "|---|---|"]
        lines += [
            f"| 读出「用法用量」 | {ocr.get('has_dosage')}/{ocr.get('n')} |",
            f"| 读出「禁忌」 | {ocr.get('has_contra')}/{ocr.get('n')} |",
            f"| 两者都读出 | {ocr.get('has_both')}/{ocr.get('n')} |",
            f"| 平均字符数 / 平均耗时 | {ocr.get('avg_chars')} / {ocr.get('avg_time_sec')}s |",
        ]
        summary["ocr_real"] = {k: ocr.get(k) for k in ("n", "has_dosage", "has_contra", "has_both", "avg_chars", "avg_time_sec")}
        lines.append("")

    with open(os.path.join(REPORT_DIR, "final_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(REPORT_DIR, "final_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n" + "\n".join(lines))
    print("\nsaved: reports/final_summary.md / final_summary.json")


if __name__ == "__main__":
    main()
