# -*- coding: utf-8 -*-
"""
Step 2 模型① 图像质量判定：ImageNet 预训练 MobileNetV3-Small -> 7 类迁移学习

数据：dataset/images/manifest.csv（train 176 / val 22 / test 22，按药品分组）
产出：
  models/quality/quality_mobilenetv3_small.pt   checkpoint（state_dict + 类别 + 预处理参数）
  reports/quality_metrics.json                  总指标 + 每类 P/R/F1 + 混乱矩阵 + 阴阳性二分类
  reports/quality_confusion_matrix.csv/.png
  reports/quality_loss_curve.png

用法：image-engine/bin/python tools/train_quality_model.py
"""
import csv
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
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torchvision

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IMG_ROOT = os.path.join(ROOT, "dataset", "images")
MANIFEST = os.path.join(IMG_ROOT, "manifest.csv")
MODEL_DIR = os.path.join(ROOT, "models", "quality")
REPORT_DIR = os.path.join(ROOT, "reports")

CLASSES = ["clear", "slant", "crumple", "dark", "glare", "occluded", "blur"]
USABLE = {"clear", "slant", "crumple"}
IMG_H, IMG_W = 320, 256
SEED = 42
EPOCHS = 24
BATCH = 16
LR = 3e-4
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class QualityDataset(Dataset):
    def __init__(self, rows, tf):
        self.rows = rows
        self.tf = tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(os.path.join(IMG_ROOT, r["file"])).convert("RGB")
        return self.tf(img), CLASSES.index(r["class"])


def load_manifest():
    with open(MANIFEST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for sp in ("train", "val", "test"):
        # 只训练合成图；实拍图由单独评测脚本处理（不参与训练）
        out[sp] = [r for r in rows if r["split"] == sp]
    return out


def build_model():
    weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = torchvision.models.mobilenet_v3_small(weights=weights)
    in_f = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_f, len(CLASSES))
    return model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_pred, all_true, all_loss = [], [], []
    crit = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        all_loss.append(crit(logits, y).item())
        all_pred.extend(logits.argmax(1).cpu().tolist())
        all_true.extend(y.cpu().tolist())
    n = len(all_true)
    loss = sum(all_loss) / max(n, 1)
    return np.array(all_pred), np.array(all_true), loss

def compute_metrics(y_pred, y_true):
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per_class = {}
    for i, c in enumerate(CLASSES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4),
                        "f1": round(float(f1), 4), "support": int(cm[i].sum())}
    acc = float(np.trace(cm) / max(cm.sum(), 1))
    usable_idx = [CLASSES.index(c) for c in USABLE]
    mask_pos = np.isin(y_true, usable_idx)
    mask_neg = ~mask_pos
    pred_pos = np.isin(y_pred, usable_idx)
    pos_pass = float(pred_pos[mask_pos].mean()) if mask_pos.any() else 0.0
    neg_int = float((~pred_pos[mask_neg]).mean()) if mask_neg.any() else 0.0
    bin_correct = float(((pred_pos == mask_pos)).mean())
    return {
        "accuracy": round(acc, 4),                                    # 7 类分类准确率
        "binary_accuracy": round(bin_correct, 4),                     # 可用/不可用二分类准确率
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "positive_pass_rate": round(pos_pass, 4),                     # 阳性放行率（预测为可用类）
        "negative_intercept_rate": round(neg_int, 4),                 # 阴性拦截率（预测为不可用类）
        "support": {"positive": int(mask_pos.sum()), "negative": int(mask_neg.sum()), "total": int(cm.sum())},
    }


def plot_curves(history, out_path):
    ep = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(ep, history["train_loss"], marker="o", label="train loss")
    axes[0].plot(ep, history["val_loss"], marker="s", label="val loss")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[0].set_title("Fine-tune loss (MobileNetV3-Small + ImageNet weights)")
    axes[1].plot(ep, history["train_acc"], marker="o", label="train acc")
    axes[1].plot(ep, history["val_acc"], marker="s", label="val acc")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy"); axes[1].set_ylim(0, 1.05)
    axes[1].legend(); axes[1].grid(alpha=.3); axes[1].set_title("Accuracy")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, out_path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=45)
    ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Quality classifier confusion matrix (test)")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    set_seed()

    data = load_manifest()
    tf_train = transforms.Compose([
        transforms.RandomResizedCrop((IMG_H, IMG_W), scale=(0.7, 1.0), ratio=(0.7, 1.4)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(4, fill=255),
        transforms.ColorJitter(brightness=0.08, contrast=0.12),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tf_eval = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    g = torch.Generator(); g.manual_seed(SEED)
    dl_train = DataLoader(QualityDataset(data["train"], tf_train), batch_size=BATCH, shuffle=True, generator=g)
    dl_val = DataLoader(QualityDataset(data["val"], tf_eval), batch_size=BATCH)
    dl_test = DataLoader(QualityDataset(data["test"], tf_eval), batch_size=BATCH)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("device:", device, "| train/val/test:", len(data["train"]), len(data["val"]), len(data["test"]))
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val, best_val_loss, best_state, history = -1.0, 1e9, None, {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot_loss, correct, n = 0.0, 0, 0
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)
        sched.step()
        tr_loss, tr_acc = tot_loss / n, correct / n
        vp, vt, v_loss = evaluate(model, dl_val, device)
        v_acc = float((vp == vt).mean())
        history["train_loss"].append(round(tr_loss, 4)); history["train_acc"].append(round(tr_acc, 4))
        history["val_loss"].append(round(float(v_loss), 4)); history["val_acc"].append(round(v_acc, 4))
        print(f"epoch {ep:2d}/{EPOCHS} train_loss={tr_loss:.4f} train_acc={tr_acc:.3f} val_loss={v_loss:.4f} val_acc={v_acc:.3f}")
        if v_acc > best_val or (v_acc == best_val and v_loss < best_val_loss):
            best_val, best_val_loss = v_acc, float(v_loss)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)
    tp, tt, t_loss = evaluate(model, dl_test, device)
    test_metrics = compute_metrics(tp, tt)
    vp, vt, _ = evaluate(model, dl_val, device)
    val_metrics = compute_metrics(vp, vt)

    ckpt = {
        "arch": "mobilenet_v3_small",
        "pretrained": "ImageNet1K_V1 (torchvision)",
        "classes": CLASSES,
        "usable_classes": sorted(USABLE),
        "img_h": IMG_H, "img_w": IMG_W,
        "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
        "state_dict": best_state,
        "val_acc": round(float(best_val), 4),
    }
    torch.save(ckpt, os.path.join(MODEL_DIR, "quality_mobilenetv3_small.pt"))

    metrics = {
        "model": "MobileNetV3-Small (ImageNet pretrained) fine-tuned to 7-class quality",
        "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH, "lr": LR,
        "device": device, "train_time_sec": round(time.time() - t0, 1),
        "split_sizes": {k: len(v) for k, v in data.items()},
        "history": history,
        "val": val_metrics,
        "test": test_metrics,
    }
    with open(os.path.join(REPORT_DIR, "quality_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(os.path.join(REPORT_DIR, "quality_confusion_matrix.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + CLASSES)
        for c, row in zip(CLASSES, test_metrics["confusion_matrix"]):
            w.writerow([c] + row)

    plot_curves(history, os.path.join(REPORT_DIR, "quality_loss_curve.png"))
    plot_confusion(test_metrics["confusion_matrix"], os.path.join(REPORT_DIR, "quality_confusion_matrix.png"))

    print("\n=== TEST ===")
    print("accuracy:", test_metrics["accuracy"],
          "| 阳性放行率:", test_metrics["positive_pass_rate"],
          "| 阴性拦截率:", test_metrics["negative_intercept_rate"])
    for c in CLASSES:
        m = test_metrics["per_class"][c]
        print(f"  {c:9s} P={m['precision']:.2f} R={m['recall']:.2f} F1={m['f1']:.2f} n={m['support']}")
    print("saved:", os.path.join(MODEL_DIR, "quality_mobilenetv3_small.pt"))


if __name__ == "__main__":
    main()
