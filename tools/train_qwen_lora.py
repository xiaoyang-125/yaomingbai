# -*- coding: utf-8 -*-
"""
Step 4 模型③：Qwen2.5-0.5B-Instruct + LoRA 指令微调（说明书原文 -> 老人白话 JSON）

数据：dataset/sft/{train,val,test}.jsonl（300 条，按药品分组：train 240 / val 20 / test 40）
方法：LoRA（r=8, alpha=16, q_proj/v_proj, dropout 0.05），只训练适配器；基座模型权重冻结
产出：
  models/qwen-lora/             LoRA 适配器（adapter_config.json / adapter_model.safetensors）+ tokenizer + meta.json
  reports/qwen_lora_metrics.json 训练历史 + val/test 损失 + 配置
  reports/qwen_lora_loss_curve.png
  reports/qwen_lora_confusion... （无）

用法：image-engine/bin/python tools/train_qwen_lora.py
环境变量：QWEN_BASE（基座目录，默认 models/qwen-base）、QWEN_EPOCHS（默认 3）
"""
import json
import math
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SFT_DIR = os.path.join(ROOT, "dataset", "sft")
BASE_DIR = os.environ.get("QWEN_BASE", os.path.join(ROOT, "models", "qwen-base"))
OUT_DIR = os.path.join(ROOT, "models", "qwen-lora")
REPORT_DIR = os.path.join(ROOT, "reports")

SEED = 42
EPOCHS = int(os.environ.get("QWEN_EPOCHS", "3"))
BATCH = 2
GRAD_ACCUM = 8          # 有效 batch = 16
LR = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
MAX_LEN = 384           # 实测样本最长 331 token
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "v_proj"]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_jsonl(name):
    path = os.path.join(SFT_DIR, name)
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def encode_example(tok, row):
    """system=instruction, user=input, assistant=output；仅对 assistant 段计算损失"""
    sys_msg = {"role": "system", "content": row["instruction"]}
    user_msg = {"role": "user", "content": row["input"]}
    asst_msg = {"role": "assistant", "content": row["output"]}
    # 注意：transformers 5.x 的 apply_chat_template(tokenize=True) 返回 BatchEncoding（input_ids 为平铺 list）
    prompt_ids = list(tok.apply_chat_template([sys_msg, user_msg], add_generation_prompt=True, tokenize=True).input_ids)
    full_ids = list(tok.apply_chat_template([sys_msg, user_msg, asst_msg], add_generation_prompt=False, tokenize=True).input_ids)
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    ids = full_ids
    if len(ids) > MAX_LEN:
        ids = ids[:MAX_LEN]
        labels = labels[:MAX_LEN]
    return ids, labels


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, rows, tok):
        self.items = [encode_example(tok, r) for r in rows]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, labels = self.items[i]
        return torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def collate(batch, pad_id):
    # 对齐到 64 的倍数，减少 MPS 图编译次数（变长 batch 会反复触发重编译、易撞看门狗）
    maxlen = max(len(x[0]) for x in batch)
    maxlen = ((maxlen + 63) // 64) * 64
    input_ids, labels, attn = [], [], []
    for ids, lab in batch:
        n = len(ids)
        pad_n = maxlen - n
        input_ids.append(torch.cat([ids, torch.full((pad_n,), pad_id, dtype=torch.long)]))
        labels.append(torch.cat([lab, torch.full((pad_n,), -100, dtype=torch.long)]))
        attn.append(torch.cat([torch.ones(n, dtype=torch.long), torch.zeros(pad_n, dtype=torch.long)]))
    return torch.stack(input_ids), torch.stack(labels), torch.stack(attn)


def _forward_assistant(model, x, m, y):
    """只对 assistant 段 token 投影 vocab 并算交叉熵。

    直接对整段序列做 lm_head + cross_entropy 会在 MPS 上产生 4×320×151936 的超大张量，
    触发 GPU 看门狗超时（Impacting Interactivity）；这里先取 assistant token 的隐状态再投影。
    """
    base = model.base_model.model  # 剥掉 peft 包装，拿到 Qwen2ForCausalLM
    hidden = base.model(input_ids=x, attention_mask=m).last_hidden_state  # [B, L, H]
    shift_hidden = hidden[:, :-1, :]
    shift_labels = y[:, 1:]
    mask = shift_labels != -100
    sel_hidden = shift_hidden[mask]                      # [N_asst, H]
    sel_labels = shift_labels[mask]                      # [N_asst]
    logits = base.lm_head(sel_hidden).float()            # [N_asst, vocab]
    loss = torch.nn.functional.cross_entropy(logits, sel_labels)
    return loss, logits, sel_labels


@torch.no_grad()
def eval_loss(model, loader, device):
    model.eval()
    total, tokens = 0.0, 0
    for x, y, m in loader:
        x, y, m = x.to(device), y.to(device), m.to(device)
        loss, _, sel_labels = _forward_assistant(model, x, m, y)
        total += float(loss.item()) * int(sel_labels.numel())
        tokens += int(sel_labels.numel())
    return total / max(tokens, 1), tokens


@torch.no_grad()
def eval_token_acc(model, loader, device):
    """assistant 段 token 级准确率（teacher forcing）"""
    model.eval()
    correct, total = 0, 0
    for x, y, m in loader:
        x, y, m = x.to(device), y.to(device), m.to(device)
        _, logits, sel_labels = _forward_assistant(model, x, m, y)
        correct += int((logits.argmax(-1) == sel_labels).sum().item())
        total += int(sel_labels.numel())
    return correct / max(total, 1)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    set_seed()

    train_rows = load_jsonl("train.jsonl")
    val_rows = load_jsonl("val.jsonl")
    test_rows = load_jsonl("test.jsonl")

    tok = AutoTokenizer.from_pretrained(BASE_DIR)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    ds_train = SFTDataset(train_rows, tok)
    ds_val = SFTDataset(val_rows, tok)
    ds_test = SFTDataset(test_rows, tok)
    g = torch.Generator(); g.manual_seed(SEED)
    dl_train = torch.utils.data.DataLoader(ds_train, batch_size=BATCH, shuffle=True, generator=g,
                                           collate_fn=lambda b: collate(b, pad_id))
    dl_val = torch.utils.data.DataLoader(ds_val, batch_size=BATCH, shuffle=False,
                                         collate_fn=lambda b: collate(b, pad_id))
    dl_test = torch.utils.data.DataLoader(ds_test, batch_size=BATCH, shuffle=False,
                                          collate_fn=lambda b: collate(b, pad_id))

    # MPS 上 0.5B 模型反传会间歇性触发看门狗（Impacting Interactivity），实测 CPU 8 线程仅慢 ~50%，
    # 因此默认走 CPU（QWEN_DEVICE=mps 可强制试 MPS）。
    device = os.environ.get("QWEN_DEVICE", "cpu")
    if device == "cpu":
        torch.set_num_threads(8)
    print(f"device: {device} | train/val/test: {len(ds_train)}/{len(ds_val)}/{len(ds_test)}")

    model = AutoModelForCausalLM.from_pretrained(BASE_DIR, dtype=torch.float32)
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS, bias="none", task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(ds_train) / (BATCH * GRAD_ACCUM))
    total_steps = EPOCHS * steps_per_epoch
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * WARMUP_RATIO), total_steps)

    history = {"train_loss": [], "val_loss": [], "val_token_acc": [], "lr": []}
    best_val = 1e9
    best_state = None
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        opt.zero_grad()
        ep_loss, ep_tokens, n_seen = 0.0, 0, 0
        for it, (x, y, m) in enumerate(dl_train, 1):
            x, y, m = x.to(device), y.to(device), m.to(device)
            loss, _, _ = _forward_assistant(model, x, m, y)
            (loss / GRAD_ACCUM).backward()
            ep_loss += float(loss.item())
            n_seen += x.size(0)
            if it % GRAD_ACCUM == 0 or it == len(dl_train):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            if it % 10 == 0 or it == len(dl_train):
                print(f"  ep{ep} iter {it}/{len(dl_train)} loss={loss.item():.4f}", flush=True)
        tr_loss = ep_loss / len(dl_train)
        v_loss, _ = eval_loss(model, dl_val, device)
        v_acc = eval_token_acc(model, dl_val, device)
        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(v_loss, 4))
        history["val_token_acc"].append(round(v_acc, 4))
        history["lr"].append(round(float(sched.get_last_lr()[0]), 8))
        print(f"epoch {ep}/{EPOCHS} train_loss={tr_loss:.4f} val_loss={v_loss:.4f} val_token_acc={v_acc:.3f}", flush=True)
        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)
    test_loss, test_tokens = eval_loss(model, dl_test, device)
    test_acc = eval_token_acc(model, dl_test, device)
    train_time = round(time.time() - t0, 1)

    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    meta = {
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "base_local_dir": os.path.relpath(BASE_DIR, ROOT),
        "method": "LoRA (peft)",
        "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_dropout": LORA_DROPOUT,
        "lora_target_modules": LORA_TARGETS,
        "trainable_params": trainable, "total_params": total,
        "epochs": EPOCHS, "batch_size": BATCH, "grad_accum": GRAD_ACCUM,
        "lr": LR, "max_len": MAX_LEN, "seed": SEED,
        "best_val_loss": round(float(best_val), 4),
        "test_loss": round(float(test_loss), 4),
        "test_token_acc": round(float(test_acc), 4),
        "train_time_sec": train_time,
        "device": device,
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(REPORT_DIR, "qwen_lora_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "history": history, "split_sizes": {"train": len(ds_train), "val": len(ds_val), "test": len(ds_test)}}, f, ensure_ascii=False, indent=2)

    # loss 曲线
    ep = range(1, EPOCHS + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, history["train_loss"], marker="o", label="train loss")
    ax[0].plot(ep, history["val_loss"], marker="s", label="val loss")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[0].set_title("LoRA SFT loss (Qwen2.5-0.5B-Instruct)")
    ax[1].plot(ep, history["val_token_acc"], marker="o", label="val token acc")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("token accuracy"); ax[1].set_ylim(0, 1.05)
    ax[1].legend(); ax[1].grid(alpha=.3); ax[1].set_title("Val token accuracy (assistant span)")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "qwen_lora_loss_curve.png"), dpi=150)
    plt.close(fig)

    print(f"best_val_loss={best_val:.4f} | test_loss={test_loss:.4f} | test_token_acc={test_acc:.4f} | time={train_time}s")
    print("saved:", OUT_DIR)


if __name__ == "__main__":
    main()
