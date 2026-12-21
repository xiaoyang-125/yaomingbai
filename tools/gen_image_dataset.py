# -*- coding: utf-8 -*-
"""
Step 1 数据资产：合成说明书图像数据集（图像质量判定模型用）

7 类：阳性（可识别）= clear / slant / crumple
      阴性（应拦截）= dark / glare / occluded / blur
10 个药品模板（取自 data/seed_drugs.json 前 10 条）× 22 张 = 220 张
按药品模板分组划分 train(药0-7) / val(药8) / test(药9)，同一药品不跨集，防止模板泄漏。

用法：python tools/gen_image_dataset.py
产出：dataset/images/{train,val,test}/{class}/*.jpg + dataset/images/manifest.csv
"""
import csv
import json
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEED_FILE = os.path.join(ROOT, "data", "seed_drugs.json")
OUT_DIR = os.path.join(ROOT, "dataset", "images")

USABLE_CLASSES = ["clear", "slant", "crumple"]
UNUSABLE_CLASSES = ["dark", "glare", "occluded", "blur"]
CLASSES = USABLE_CLASSES + UNUSABLE_CLASSES
PER_CLASS = {"clear": 4, "slant": 3, "crumple": 3, "dark": 3, "glare": 3, "occluded": 3, "blur": 3}
N_DRUGS = 10
SPLITS = {"train": list(range(0, 8)), "val": [8], "test": [9]}

FONT_CANDIDATES = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


def load_font(size, path):
    return ImageFont.truetype(path, size)


def pick_font_path():
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    raise RuntimeError("未找到中文字体")


def wrap_cjk(text, width):
    """按字符宽度折行（中文按字数近似）"""
    lines, cur = [], ""
    for ch in text:
        cur += ch
        if len(cur) >= width:
            lines.append(cur)
            cur = ""
    if cur:
        lines.append(cur)
    return lines


def render_manual(drug, rng, font_path):
    """按药品字段渲染一张完整说明书底图（820x1180）"""
    W, H = 820, 1180
    bg = rng.choice([(252, 251, 248), (255, 255, 255), (247, 246, 240)])
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)

    sections = [
        ("【药品名称】", drug["drug_name"]),
        ("【成份】", drug["ingredients"]),
        ("【用法用量】", drug["dosage"]),
        ("【禁忌】", drug["contraindications"]),
        ("【不良反应】", drug["adverse_reactions"]),
        ("【注意事项】", drug["precautions"]),
        # 以下为合成占位板块（与 engine/gen_test_images.py 同风格），让版面更接近真实说明书
        ("【贮藏】", "密封，置阴凉干燥处保存。"),
        ("【包装】", "铝塑包装，每盒装一板。"),
        ("【有效期】", "24个月"),
        ("【批准文号】", "国药准字Hxxxxxxxx"),
        ("【生产企业】", "某某制药有限公司"),
    ]
    margin_x = rng.choice([50, 60, 70])
    title_text = drug["drug_name"] + "说明书"

    chosen = None
    for body_size in (36, 34, 32, 30, 28, 26, 24, 22, 20):
        chars_per_line = max(10, (W - 2 * margin_x) // body_size)
        lines = []
        for head, body in sections:
            lines.extend(wrap_cjk(head + body, chars_per_line))
        line_h = int(body_size * 1.75)
        title_h = int(body_size * 1.5) * 2
        total_h = title_h + len(lines) * line_h + 40
        if total_h <= H - 20:
            chosen = (body_size, lines, line_h, title_h)
            break
    if chosen is None:
        raise RuntimeError("说明书内容过长，排版溢出")
    body_size, lines, line_h, title_h = chosen

    title_font = load_font(int(body_size * 1.45), font_path)
    body_font = load_font(body_size, font_path)
    tw = d.textlength(title_text, font=title_font)
    if rng.random() < 0.5:
        d.text(((W - tw) / 2, 42), title_text, fill=(20, 20, 20), font=title_font)
    else:
        d.text((margin_x, 42), title_text, fill=(20, 20, 20), font=title_font)
    d.line([(margin_x, title_h + 8), (W - margin_x, title_h + 8)], fill=(120, 120, 120), width=2)

    y = title_h + 24
    for ln in lines:
        d.text((margin_x, y), ln, fill=(32, 32, 32), font=body_font)
        y += line_h
    d.rectangle([margin_x, H - 46, W - margin_x, H - 42], fill=(140, 140, 140))
    return img


# ---------------- 退化函数 ----------------

def _to_np(img):
    return np.array(img)[:, :, ::-1].copy()  # RGB -> BGR


def _from_np(arr):
    return Image.fromarray(arr[:, :, ::-1])


def _add_noise(img, sigma, rng):
    arr = np.array(img).astype(np.float32)
    arr += np.random.default_rng(rng.randint(0, 2 ** 31 - 1)).normal(0, sigma, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def deg_clear(img, rng):
    """轻微旋转/亮度变化/低噪点，保持清晰可读"""
    ang = rng.uniform(-1.6, 1.6)
    img = img.rotate(ang, resample=Image.BICUBIC, fillcolor=(250, 249, 246))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.96, 1.04))
    img = _add_noise(img, 2.0, rng)
    return img


def deg_slant(img, rng):
    """透视形变：模拟手持斜拍（预处理可拉平）"""
    arr = _to_np(img)
    h, w = arr.shape[:2]
    pad = 50
    cw, ch = w + 2 * pad, h + 2 * pad
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [pad + rng.randint(0, 70), pad + rng.randint(0, 70)],
        [pad + w - rng.randint(0, 70), pad + rng.randint(0, 70)],
        [pad + w - rng.randint(0, 70), pad + h - rng.randint(0, 70)],
        [pad + rng.randint(0, 70), pad + h - rng.randint(0, 70)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    warp = cv2.warpPerspective(arr, M, (cw, ch), borderValue=(rng.randint(190, 215),) * 3)
    return _from_np(warp)


def deg_crumple(img, rng):
    """揉皱：平滑位移场扭曲 + 光照不均"""
    arr = _to_np(img)
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    amp = rng.uniform(1.5, 3.0)
    freq = rng.uniform(0.008, 0.014)
    ph = rng.uniform(0, 6.28)
    map_x = xx + amp * np.sin(yy * freq + ph)
    map_y = yy + amp * np.sin(xx * freq * 1.3 + ph * 0.7)
    out = cv2.remap(arr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    shade = np.linspace(rng.uniform(0.93, 0.97), rng.uniform(0.99, 1.03), h).reshape(h, 1, 1)
    out = np.clip(out.astype(np.float32) * shade, 0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (3, 3), 0.3)
    return _from_np(out)


def deg_dark(img, rng):
    """过暗：亮度压到 0.05-0.10，叠加噪点与轻微模糊，OCR 无法识别"""
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.05, 0.10))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 0.8))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(1.5, 2.5)))
    img = _add_noise(img, 10.0, rng)
    return img


def deg_glare(img, rng):
    """强反光：大块高亮光斑覆盖页面中部文字区域"""
    arr = np.array(img).astype(np.float32)
    h, w = arr.shape[:2]
    mask = np.zeros((h, w), np.float32)
    cx = rng.randint(int(w * 0.40), int(w * 0.60))
    cy = rng.randint(int(h * 0.42), int(h * 0.58))
    axes = (int(w * rng.uniform(0.60, 0.72)), int(h * rng.uniform(0.50, 0.60)))
    cv2.ellipse(mask, (cx, cy), axes, rng.randint(-30, 30), 0, 360, 1.0, -1)
    # 再加一条斜向光带
    x1, x2 = rng.randint(0, w // 2), rng.randint(w // 2, w)
    cv2.line(mask, (x1, rng.randint(0, h)), (x2, rng.randint(0, h)), 0.7, rng.randint(60, 140))
    mask = cv2.GaussianBlur(mask, (81, 81), 0)
    mask = np.clip(mask * rng.uniform(1.3, 1.7), 0, 1)
    out = arr * (1 - mask[..., None]) + 255.0 * mask[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def deg_occluded(img, rng):
    """遮挡：不透明异物盖住页面中部（用法用量/禁忌区域）"""
    base = img.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    W, H = base.size
    color = rng.choice([(64, 58, 52), (48, 50, 56), (98, 92, 84), (35, 35, 35)])
    x0, x1 = int(W * rng.uniform(0.03, 0.08)), int(W * rng.uniform(0.92, 0.98))
    y0, y1 = int(H * rng.uniform(0.12, 0.20)), int(H * rng.uniform(0.76, 0.86))
    d.rounded_rectangle([x0, y0, x1, y1], radius=rng.randint(30, 70), fill=color + (255,))
    # 再压一个偏心圆角块，遮得更彻底
    d.ellipse([int(W * 0.05), int(H * 0.20), int(W * 0.95), int(H * 0.95)], fill=color + (255,))
    layer = layer.filter(ImageFilter.GaussianBlur(2))
    out = Image.alpha_composite(base, layer).convert("RGB")
    return out


def deg_blur(img, rng):
    """拍糊：强高斯模糊，文字笔画糊成一片"""
    r = rng.uniform(9, 14)
    out = img.filter(ImageFilter.GaussianBlur(r))
    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.9, 1.05))
    return out


DEGRADERS = {
    "clear": deg_clear,
    "slant": deg_slant,
    "crumple": deg_crumple,
    "dark": deg_dark,
    "glare": deg_glare,
    "occluded": deg_occluded,
    "blur": deg_blur,
}


def main():
    with open(SEED_FILE, encoding="utf-8") as f:
        drugs = json.load(f)[:N_DRUGS]
    font_path = pick_font_path()
    if os.path.isdir(OUT_DIR):
        for sp in SPLITS:
            p = os.path.join(OUT_DIR, sp)
            if os.path.isdir(p):
                import shutil
                shutil.rmtree(p)
    manifest = []
    drug_to_split = {}
    for sp, idxs in SPLITS.items():
        for i in idxs:
            drug_to_split[i] = sp

    for di, drug in enumerate(drugs):
        split = drug_to_split[di]
        for ci, cls in enumerate(CLASSES):
            out_dir = os.path.join(OUT_DIR, split, cls)
            os.makedirs(out_dir, exist_ok=True)
            for k in range(PER_CLASS[cls]):
                seed = 10000 + di * 100 + ci * 10 + k
                rng = random.Random(seed)
                base = render_manual(drug, rng, font_path)
                img = DEGRADERS[cls](base, rng)
                fname = f"{di:02d}_{cls}_{k}.jpg"
                path = os.path.join(out_dir, fname)
                img.save(path, quality=90)
                manifest.append({
                    "file": f"{split}/{cls}/{fname}",
                    "split": split,
                    "class": cls,
                    "polarity": "positive" if cls in USABLE_CLASSES else "negative",
                    "drug_idx": di,
                    "drug_name": drug["drug_name"],
                    "source": "synthetic",
                    "seed": seed,
                })

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)

    # 汇总
    from collections import Counter
    print("total:", len(manifest))
    print("by split:", dict(Counter(m["split"] for m in manifest)))
    print("by polarity:", dict(Counter(m["polarity"] for m in manifest)))
    print("by class:", dict(Counter(m["class"] for m in manifest)))
    print("by split x class:")
    for sp in SPLITS:
        print(" ", sp, {c: sum(1 for m in manifest if m["split"] == sp and m["class"] == c) for c in CLASSES})


if __name__ == "__main__":
    main()
