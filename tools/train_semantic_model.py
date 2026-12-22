# -*- coding: utf-8 -*-
"""
Step 3 模型② 语义一致性判定：中文预训练模型 hfl/rbt3 -> 句对二分类

任务：给定 (a=说明书原文, b=模型改写/疑似篡改文本)，判断语义是否一致
数据：dataset/semantic/{train,val,test}.jsonl（规则模板构造，按药品划分，无泄漏）
     + dataset/semantic/real_{train,val,test}.jsonl（Step 5：真实 GLM 改写正样本 + 篡改后再改写硬负样本）
测试同时报告：合成规则测试集（test）与真实改写测试集（real_test）
产出：
  models/semantic/                         微调后的权重 + tokenizer
  reports/semantic_metrics.json            指标（acc / P,R,F1 / 混乱矩阵 / 阈值）
  reports/semantic_loss_curve.png
  reports/semantic_confusion_matrix.png

用法：image-engine/bin/python tools/train_semantic_model.py
"""
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "dataset", "semantic")
MODEL_NAME = os.environ.get("SEMANTIC_BASE", "hfl/rbt3")
OUT_DIR = os.path.join(ROOT, "models", "semantic")
REPORT_DIR = os.path.join(ROOT, "reports")

SEED = 42
EPOCHS = int(os.environ.get("SEMANTIC_EPOCHS", "10"))
BATCH = 16
LR = 2e-5
MAX_LEN = int(os.environ.get("SEMANTIC_MAX_LEN", "128"))


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_base_model():
    """hfl/rbt3 只有 legacy pickle 权重，transformers 5 默认 weights_only=True 会拒绝加载；
    失败时手动下载权重并用 from_config 构建模型后加载（仅缺分类头，随机初始化）。"""
    try:
        return AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    except Exception as e:  # noqa: BLE001
        print("from_pretrained 失败（%s），改为手动加载权重" % type(e).__name__)
        from huggingface_hub import hf_hub_download
        bin_path = hf_hub_download(MODEL_NAME, "pytorch_model.bin")
        sd = torch.load(bin_path, map_location="cpu", weights_only=False)
        cfg = AutoConfig.from_pretrained(MODEL_NAME, num_labels=2)
        m = AutoModelForSequenceClassification.from_config(cfg)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        print("  missing:", missing, "| unexpected:", len(unexpected))
        return m


def load_split(name):
    with open(os.path.join(DATA_DIR, name + ".jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_optional(name):
    p = os.path.join(DATA_DIR, name + ".jsonl")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class PairDataset(Dataset):
    def __init__(self, rows, tok):
        self.y = torch.tensor([r["label"] for r in rows], dtype=torch.long)
        self.enc = tok([r["a"] for r in rows], [r["b"] for r in rows],
                       truncation=True, padding="max_length", max_length=MAX_LEN,
                       return_tensors="pt")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {
            "input_ids": self.enc["input_ids"][i],
            "attention_mask": self.enc["attention_mask"][i],
            "token_type_ids": self.enc["token_type_ids"][i],
            "labels": self.y[i],
        }


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    probs, true = [], []
    for batch in loader:
        labels = batch["labels"]
        x = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        logits = model(**x).logits
        p = torch.softmax(logits, dim=1)[:, 1].cpu()  # label=1（一致）的概率
        probs.extend(p.tolist())
        true.extend(labels.tolist())
    return np.array(probs), np.array(true)


def metrics_at(probs, y_true, threshold):
    y_pred = (probs >= threshold).astype(int)
    acc = float((y_pred == y_true).mean())
    out = {"threshold": round(float(threshold), 3), "accuracy": round(acc, 4), "per_class": {}}
    for cls, name in ((1, "consistent"), (0, "inconsistent")):
        tp = int(((y_pred == cls) & (y_true == cls)).sum())
        fp = int(((y_pred == cls) & (y_true != cls)).sum())
        fn = int(((y_pred != cls) & (y_true == cls)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out["per_class"][name] = {"precision": round(prec, 4), "recall": round(rec, 4),
                                  "f1": round(f1, 4), "support": int((y_true == cls).sum())}
    f1s = [v["f1"] for v in out["per_class"].values()]
    out["macro_f1"] = round(float(sum(f1s) / len(f1s)), 4)
    cm = np.zeros((2, 2), dtype=int)  # rows: true 0/1, cols: pred 0/1
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    out["confusion_matrix"] = cm.tolist()  # [[TN, FP],[FN, TP]]
    out["confusion_labels"] = {"rows": ["inconsistent(0)", "consistent(1)"],
                               "cols": ["pred_0", "pred_1"]}
    return out


def plot_loss(history, out_path):
    ep = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(ep, history["train_loss"], marker="o", label="train loss")
    axes[0].plot(ep, history["val_loss"], marker="s", label="val loss")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[0].set_title("Semantic pair classifier fine-tune loss (hfl/rbt3)")
    axes[1].plot(ep, history["train_acc"], marker="o", label="train acc")
    axes[1].plot(ep, history["val_acc"], marker="s", label="val acc")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy"); axes[1].set_ylim(0, 1.05)
    axes[1].legend(); axes[1].grid(alpha=.3); axes[1].set_title("Accuracy")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_cm(cm, out_path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred 0\n(inconsistent)", "pred 1\n(consistent)"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["true 0\n(inconsistent)", "true 1\n(consistent)"])
    ax.set_title("Semantic classifier confusion matrix (test)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    set_seed()

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = load_base_model()
    base_train, base_val, test_rows = load_split("train"), load_split("val"), load_split("test")
    real_train, real_val, real_test = load_optional("real_train"), load_optional("real_val"), load_optional("real_test")
    hard_train, hard_val, hard_test = load_optional("hard_train"), load_optional("hard_val"), load_optional("hard_test")
    train_rows = base_train + real_train + hard_train
    val_rows = base_val + real_val + hard_val
    print("train/val/test:", len(train_rows), len(val_rows), len(test_rows),
          "| real train/val/test:", len(real_train), len(real_val), len(real_test),
          "| hard train/val/test:", len(hard_train), len(hard_val), len(hard_test))

    g = torch.Generator(); g.manual_seed(SEED)
    dl_train = DataLoader(PairDataset(train_rows, tok), batch_size=BATCH, shuffle=True, generator=g)
    dl_val = DataLoader(PairDataset(val_rows, tok), batch_size=BATCH)
    dl_test = DataLoader(PairDataset(test_rows, tok), batch_size=BATCH)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("device:", device)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps_total = EPOCHS * len(dl_train)
    warmup = max(1, int(steps_total * 0.1))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        return max(0.0, (steps_total - step) / max(1, steps_total - warmup))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    crit = nn.CrossEntropyLoss()

    hist = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
    best_score, best_state = -1.0, None
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot_loss, correct, n = 0.0, 0, 0
        for batch in dl_train:
            y = batch["labels"].to(device)
            x = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            opt.zero_grad()
            logits = model(**x).logits
            loss = crit(logits, y)
            loss.backward()
            opt.step(); sched.step()
            tot_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item(); n += y.size(0)
        tr_loss, tr_acc = tot_loss / n, correct / n
        vp, vt = predict_probs(model, dl_val, device)
        val_loss = float(-np.mean(vt * np.log(np.clip(vp, 1e-6, 1)) + (1 - vt) * np.log(np.clip(1 - vp, 1e-6, 1))))
        v_acc = float(((vp >= 0.5) == vt).mean())
        hist["train_loss"].append(round(tr_loss, 4)); hist["train_acc"].append(round(tr_acc, 4))
        hist["val_loss"].append(round(val_loss, 4)); hist["val_acc"].append(round(v_acc, 4))
        print(f"epoch {ep}/{EPOCHS} train_loss={tr_loss:.4f} train_acc={tr_acc:.3f} val_loss={val_loss:.4f} val_acc={v_acc:.3f}")
        score = v_acc * 10 - val_loss  # 选验证集准确率优先、损失更小者
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state); model.to(device)
    # 验证集校准阈值（0.3–0.8 扫描，macro-F1 优先）
    vp, vt = predict_probs(model, dl_val, device)
    cands = [metrics_at(vp, vt, t) for t in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)]
    # 多个阈值 macro-F1 并列时取并列平台的下限：验证集指标完全相同，低阈值对合法改写误拦更少
    best_f1 = max(m["macro_f1"] for m in cands)
    top = [m for m in cands if m["macro_f1"] >= best_f1 - 1e-9]
    top.sort(key=lambda m: m["threshold"])
    best_val = top[0]
    threshold = best_val["threshold"]
    tp, tt = predict_probs(model, dl_test, device)
    test_m = metrics_at(tp, tt, threshold)
    real_m, hard_m, real_all_m = None, None, None
    if real_test or hard_test:
        if real_test:
            dl_real = DataLoader(PairDataset(real_test, tok), batch_size=BATCH)
            rp, rt = predict_probs(model, dl_real, device)
            real_m = metrics_at(rp, rt, threshold)
        if hard_test:
            dl_hard = DataLoader(PairDataset(hard_test, tok), batch_size=BATCH)
            hp, ht = predict_probs(model, dl_hard, device)
            hard_m = metrics_at(hp, ht, threshold)
        dl_all = DataLoader(PairDataset(real_test + hard_test, tok), batch_size=BATCH)
        ap, at = predict_probs(model, dl_all, device)
        real_all_m = metrics_at(ap, at, threshold)

    vectorizer = {"model_name": MODEL_NAME, "max_len": MAX_LEN, "threshold": threshold}
    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(vectorizer, f, ensure_ascii=False, indent=2)

    metrics = {
        "base_model": MODEL_NAME, "task": "sentence-pair binary classification (semantic consistency)",
        "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH, "lr": LR, "max_len": MAX_LEN,
        "device": device, "train_time_sec": round(time.time() - t0, 1),
        "split_sizes": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows),
                        "real_train": len(real_train), "real_val": len(real_val), "real_test": len(real_test),
                        "hard_train": len(hard_train), "hard_val": len(hard_val), "hard_test": len(hard_test)},
        "data_sources": {"train": "semantic/train.jsonl + real_train.jsonl + hard_train.jsonl",
                         "val": "semantic/val.jsonl + real_val.jsonl + hard_val.jsonl",
                         "test": "semantic/test.jsonl（规则模板）",
                         "test_real": "semantic/real_test.jsonl（真实 GLM 改写正/负样本）",
                         "test_hard": "semantic/hard_test.jsonl（真实改写数字篡改难负例）",
                         "test_real_all": "real_test.jsonl + hard_test.jsonl"},
        "history": hist,
        "threshold": threshold,
        "val": best_val,
        "test": test_m,
        "test_real": real_m,
        "test_hard": hard_m,
        "test_real_all": real_all_m,
        "val_threshold_sweep": cands,
    }
    with open(os.path.join(REPORT_DIR, "semantic_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    plot_loss(hist, os.path.join(REPORT_DIR, "semantic_loss_curve.png"))
    plot_cm(test_m["confusion_matrix"], os.path.join(REPORT_DIR, "semantic_confusion_matrix.png"))
    if real_all_m:
        plot_cm(real_all_m["confusion_matrix"], os.path.join(REPORT_DIR, "semantic_confusion_matrix_real.png"))

    print("\n=== VAL (threshold=%s) ===" % threshold)
    print("acc:", best_val["accuracy"], "macro_f1:", best_val["macro_f1"], best_val["per_class"])
    print("=== TEST ===")
    print("acc:", test_m["accuracy"], "macro_f1:", test_m["macro_f1"])
    print("per_class:", json.dumps(test_m["per_class"], ensure_ascii=False))
    print("confusion:", test_m["confusion_matrix"])
    for label, m, n in (("TEST (real GLM rewrites)", real_m, len(real_test)),
                        ("TEST (hard negatives)", hard_m, len(hard_test)),
                        ("TEST (real + hard, all)", real_all_m, len(real_test) + len(hard_test))):
        if m:
            print("=== %s, n=%d ===" % (label, n))
            print("acc:", m["accuracy"], "macro_f1:", m["macro_f1"])
            print("per_class:", json.dumps(m["per_class"], ensure_ascii=False))
            print("confusion:", m["confusion_matrix"])
    print("saved:", OUT_DIR)


if __name__ == "__main__":
    main()
