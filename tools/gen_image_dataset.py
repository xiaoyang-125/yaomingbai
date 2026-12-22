# -*- coding: utf-8 -*-
"""
Step 1 数据资产：合成说明书图像数据集（图像质量判定模型用）

7 类：阳性（可识别）= clear / slant / crumple
      阴性（应拦截）= dark / glare / occluded / blur
10 个药品模板（取自 data/seed_drugs.json 前 10 条）× 36 张 = 360 张
按药品模板分组划分 train(药0-7) / val(药8) / test(药9)，同一药品不跨集，防止模板泄漏。

v2（真实域增强）：不再把说明书"白底占满画面"平铺输出，而是先合成到真实拍摄场景里再施加退化：
  - 随机桌面背景（木纹 / 布料 / 桌面垫 / 纯色桌面）
  - 纸张缩放（占画面 55%~100%）、旋转 ±7°、透视形变、下层纸张叠放 + 投影
  - 手指出镜（压在纸张边缘，不遮核心文字）
  - 光照不均（暗角 / 渐变 / 暖色偏色）、手机成像轻微模糊与噪声
  - 版面字号随机（从大到小形成"密排小字"页）
  - 阴性退化作用于整张场景图（整张照片变暗 / 反光 / 模糊 / 异物遮挡纸张中部）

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
PER_CLASS = {"clear": 6, "slant": 5, "crumple": 5, "dark": 5, "glare": 5, "occluded": 5, "blur": 5}
N_DRUGS = 10
SPLITS = {"train": list(range(0, 8)), "val": [8], "test": [9]}

# 拍照场景画布（手机竖拍 3:4）
CANVAS_W, CANVAS_H = 960, 1280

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
    bg = rng.choice([(252, 251, 248), (255, 255, 255), (247, 246, 240), (250, 247, 238)])
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)

    sections = [
        ("【药品名称】", drug["drug_name"]),
        ("【成份】", drug["ingredients"]),
        ("【用法用量】", drug["dosage"]),
        ("【禁忌】", drug["contraindications"]),
        ("【不良反应】", drug["adverse_reactions"]),
        ("【注意事项】", drug["precautions"]),
        # 以下为合成占位板块，让版面更接近真实说明书
        ("【贮藏】", "密封，置阴凉干燥处保存。"),
        ("【包装】", "铝塑包装，每盒装一板。"),
        ("【有效期】", "24个月"),
        ("【执行标准】", "国家药品标准 WS1-XG-015-2002"),
        ("【批准文号】", "国药准字Hxxxxxxxx"),
        ("【说明书修订日期】", "2024年06月18日"),
        ("【生产企业】", "某某制药有限公司 生产地址：某某经济开发区"),
    ]
    margin_x = rng.choice([50, 60, 70, 80])
    title_text = drug["drug_name"] + "说明书"

    # 收集所有放得下的字号，随机挑选（小字号形成"密排小字"页，模拟实拍说明书）
    candidates = []
    for body_size in (36, 34, 32, 30, 28, 26, 24, 22, 20, 18):
        chars_per_line = max(10, (W - 2 * margin_x) // body_size)
        lines = []
        for head, body in sections:
            lines.extend(wrap_cjk(head + body, chars_per_line))
        line_h = int(body_size * 1.65)
        title_h = int(body_size * 1.5) * 2
        total_h = title_h + len(lines) * line_h + 40
        if total_h <= H - 20:
            candidates.append((body_size, lines, line_h, title_h))
    if not candidates:
        raise RuntimeError("说明书内容过长，排版溢出")
    # 多数选前 3 个（大中字号），20% 概率选更小字号形成密排页
    if rng.random() < 0.2 and len(candidates) >= 2:
        body_size, lines, line_h, title_h = rng.choice(candidates[1:])
    else:
        body_size, lines, line_h, title_h = rng.choice(candidates[:3])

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


# ---------------- 基础图像工具 ----------------

def _to_np(img):
    return np.array(img)[:, :, ::-1].copy()  # RGB -> BGR


def _from_np(arr):
    return Image.fromarray(arr[:, :, ::-1])


def _add_noise(img, sigma, rng):
    arr = np.array(img).astype(np.float32)
    arr += np.random.default_rng(rng.randint(0, 2 ** 31 - 1)).normal(0, sigma, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# ---------------- 真实拍摄场景合成 ----------------

BG_STYLES = [
    # (base_rgb, grain, weave)
    ((176, 140, 104), True, False),    # 木纹桌面（暖）
    ((202, 170, 132), True, False),    # 木纹桌面（浅）
    ((148, 148, 152), False, False),   # 灰色桌面
    ((74, 78, 90), False, False),      # 深色桌面/桌垫
    ((224, 190, 196), False, True),    # 粉色布料
    ((208, 196, 180), False, True),    # 米色布料
    ((60, 82, 120), False, True),      # 蓝色桌垫
    ((235, 232, 225), False, False),   # 浅色桌面
]


def make_background(rng):
    """程序化生成拍摄背景（木纹 / 布料 / 纯色桌面 + 渐变 + 噪声）"""
    base, grain, weave = rng.choice(BG_STYLES)
    H, W = CANVAS_H, CANVAS_W
    r = np.random.default_rng(rng.randint(0, 2 ** 31 - 1))

    base_arr = np.array(base, dtype=np.float32)
    brightness = rng.uniform(0.82, 1.12)
    arr = np.ones((H, W, 3), np.float32) * base_arr * brightness

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if grain:  # 木纹：低频正弦条纹 + 噪声
        freq = rng.uniform(0.015, 0.04)
        phase = rng.uniform(0, 6.28)
        if rng.random() < 0.5:
            pattern = np.sin(xx * freq + np.sin(yy * 0.004) * 2.0 + phase)
        else:
            pattern = np.sin(yy * freq + np.sin(xx * 0.004) * 2.0 + phase)
        arr += (pattern * rng.uniform(8, 18))[..., None]
    if weave:  # 布料：细网格纹理
        k = rng.randint(3, 6)
        weave_pat = (np.sin(xx * k * 0.5) + np.sin(yy * k * 0.5)) * rng.uniform(2, 5)
        arr += weave_pat[..., None]

    # 渐变光照 + 噪声
    grad = np.linspace(rng.uniform(0.88, 1.0), rng.uniform(0.92, 1.06), H).reshape(H, 1, 1)
    grad_x = np.linspace(rng.uniform(0.92, 1.02), rng.uniform(0.95, 1.06), W).reshape(1, W, 1)
    arr = arr * grad * grad_x
    arr += r.normal(0, rng.uniform(3, 8), arr.shape)
    # 低频色斑（桌面污渍/光影）
    blob = r.normal(0, 1, (H // 40 + 1, W // 40 + 1)).astype(np.float32)
    blob = cv2.resize(blob, (W, H), interpolation=cv2.INTER_CUBIC) * rng.uniform(4, 10)
    arr += blob[..., None]
    return np.clip(arr, 0, 255).astype(np.uint8)


def warp_page_to_canvas(bg_bgr, page_img, rng, scale_frac, rot_deg, jitter_frac):
    """把说明书按透视/旋转/缩放贴到背景画布上，带下层纸张与投影。返回 (canvas_bgr, page_bbox)"""
    H, W = bg_bgr.shape[:2]
    page_bgr = _to_np(page_img)
    ph0, pw0 = page_bgr.shape[:2]

    # ---- 下层叠放纸张（错位 + 轻微旋转）----
    canvas = bg_bgr.copy()
    if rng.random() < 0.55:
        pw2 = int(W * scale_frac * rng.uniform(0.96, 1.04))
        ph2 = int(pw2 * ph0 / pw0)
        under = cv2.resize(page_bgr, (pw2, ph2))
        cx, cy = W // 2 + rng.randint(-18, 18), H // 2 + rng.randint(-20, 20)
        ang = rot_deg + rng.uniform(-3.0, 3.0)
        M2 = cv2.getRotationMatrix2D((pw2 / 2, ph2 / 2), ang, 1.0)
        M2[0, 2] += cx - pw2 / 2
        M2[1, 2] += cy - ph2 / 2
        under_w = cv2.warpAffine(under, M2, (W, H), borderValue=(0, 0, 0))
        m2 = cv2.warpAffine(np.full((ph2, pw2), 255, np.uint8), M2, (W, H), borderValue=0)
        shade = np.zeros_like(canvas)
        shade[:] = (40, 40, 40)
        canvas = np.where(m2[..., None] > 128, shade, canvas).astype(np.uint8)
        # 下层纸张亮度稍暗
        canvas = np.where(m2[..., None] > 128, (under_w * 0.94).astype(np.uint8), canvas)

    # ---- 主纸张透视贴图 ----
    pw = int(W * scale_frac)
    ph = int(pw * ph0 / pw0)
    page = cv2.resize(page_bgr, (pw, ph))
    cx = W / 2 + rng.uniform(-0.05, 0.05) * W
    cy = H / 2 + rng.uniform(-0.04, 0.04) * H
    # 主纸张尺寸：纸张完整在画面内或边缘被轻微裁切（scale_frac 可到 1.02）
    half_w, half_h = pw / 2, ph / 2
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    corners = np.float32([[-half_w, -half_h], [half_w, -half_h], [half_w, half_h], [-half_w, half_h]])
    corners *= 0.88  # 给四角内收留空间
    jitter = jitter_frac
    dst_local = corners.copy()
    dst_local[:, 0] += np.float32([rng.uniform(-jitter, jitter) for _ in range(4)]) * pw * 0.5
    dst_local[:, 1] += np.float32([rng.uniform(-jitter, jitter) for _ in range(4)]) * ph * 0.35
    theta = np.deg2rad(rot_deg)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    dst_local = dst_local @ rot.T
    dst_local = dst_local * 1.136 + np.float32([cx, cy])
    M = cv2.getPerspectiveTransform(src, dst_local.astype(np.float32))
    page_warp = cv2.warpPerspective(page, M, (W, H), borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (W, H), borderValue=0)

    # 投影
    sh = cv2.GaussianBlur((mask > 128).astype(np.float32), (31, 31), 0)
    sh = np.roll(np.roll(sh, 10, axis=0), 8, axis=1)
    canvas = (canvas.astype(np.float32) * (1 - 0.35 * sh[..., None])).astype(np.uint8)
    canvas = np.where(mask[..., None] > 128, page_warp, canvas)

    ys, xs = np.where(mask > 128)
    if len(xs) == 0:
        bbox = (0, 0, W, H)
    else:
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return canvas, bbox


def add_fingers(canvas_bgr, bbox, rng, strength=1.0):
    """手指出镜：从画面边缘伸入、压住纸张边角（模拟手持拍摄），不遮核心区域"""
    if rng.random() > strength:
        return canvas_bgr
    H, W = canvas_bgr.shape[:2]
    x0, y0, x1, y1 = bbox
    layer = np.zeros((H, W, 4), np.uint8)
    # cv2 图层是 BGRA，这里把肤色由 RGB 转成 BGR
    skin = rng.choice([(216, 178, 150), (230, 194, 166), (198, 158, 132), (224, 186, 158)])[::-1]
    n = rng.randint(1, 3)
    for i in range(n):
        side = rng.choice(["right", "left"])
        if side == "right":
            fx = int(x1 - rng.uniform(-0.02, 0.10) * (x1 - x0))
            fx0 = fx - int((x1 - x0) * rng.uniform(0.05, 0.012 + 0.01))
            # 手指从右侧进入：一端在纸张内边缘，另一端延伸出画面
            w = int((x1 - x0) * rng.uniform(0.035, 0.065))
            fy = int(rng.uniform(y0 + 0.08 * (y1 - y0), y0 + 0.88 * (y1 - y0)))
            h = int((y1 - y0) * rng.uniform(0.16, 0.28))
            cv2.ellipse(layer, (min(fx, W - 5), fy), (w, h), rng.uniform(-20, 20), 0, 360, skin + (255,), -1)
            cv2.rectangle(layer, (min(fx, W - 5), fy - h // 2), (W, fy + h // 2), skin + (255,), -1)
        else:
            fx = int(x0 + rng.uniform(-0.02, 0.10) * (x1 - x0))
            w = int((x1 - x0) * rng.uniform(0.035, 0.065))
            fy = int(rng.uniform(y0 + 0.08 * (y1 - y0), y0 + 0.88 * (y1 - y0)))
            h = int((y1 - y0) * rng.uniform(0.16, 0.28))
            cv2.ellipse(layer, (max(fx, 5), fy), (w, h), rng.uniform(-20, 20), 0, 360, skin + (255,), -1)
            cv2.rectangle(layer, (0, fy - h // 2), (max(fx, 5), fy + h // 2), skin + (255,), -1)
    layer = cv2.GaussianBlur(layer, (9, 9), 0)
    alpha = layer[..., 3:4].astype(np.float32) / 255.0
    out = canvas_bgr.astype(np.float32) * (1 - alpha) + layer[..., :3].astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def add_lighting(canvas_bgr, rng):
    """实拍光照：暗角 / 方向光渐变 / 暖色偏色"""
    H, W = canvas_bgr.shape[:2]
    arr = canvas_bgr.astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W * rng.uniform(0.35, 0.65), H * rng.uniform(0.35, 0.65)
    d2 = ((xx - cx) / W) ** 2 + ((yy - cy) / H) ** 2
    vignette = 1.0 - rng.uniform(0.10, 0.28) * d2
    arr *= vignette[..., None]
    # 方向光
    gx = np.linspace(rng.uniform(0.9, 1.0), rng.uniform(0.98, 1.08), W).reshape(1, W, 1)
    gy = np.linspace(rng.uniform(0.92, 1.02), rng.uniform(0.96, 1.06), H).reshape(H, 1, 1)
    arr *= gx * gy
    # 暖/冷色偏
    cast = np.array([rng.uniform(0.96, 1.05), rng.uniform(0.97, 1.03), rng.uniform(0.90, 1.02)], np.float32)
    arr *= cast.reshape(1, 1, 3)
    return np.clip(arr, 0, 255).astype(np.uint8)


# ---------------- 退化函数（作用于整张场景图） ----------------

def deg_clear(img, rng):
    """轻微模糊/噪声/亮度波动，保持清晰可读"""
    arr = np.array(img)
    r = rng.uniform(0.3, 0.8)
    arr = cv2.GaussianBlur(arr, (0, 0), r) if r > 0.4 else arr
    arr = np.clip(arr.astype(np.float32) * rng.uniform(0.96, 1.04) + np.random.default_rng(rng.randint(0, 99999)).normal(0, 2.0, arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def deg_dark(img, rng):
    """过暗：整张照片亮度压到 0.06-0.12，叠加噪点与轻微模糊，OCR 无法识别"""
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.045, 0.085))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 0.85))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(1.2, 2.2)))
    img = _add_noise(img, 9.0, rng)
    return img


def deg_glare(img, rng, bbox):
    """强反光：大块高亮光斑覆盖纸张中部文字区域"""
    arr = np.array(img).astype(np.float32)
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = bbox
    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
    mask = np.zeros((h, w), np.float32)
    cx = int(x0 + bw * rng.uniform(0.40, 0.60))
    cy = int(y0 + bh * rng.uniform(0.42, 0.58))
    axes = (int(bw * rng.uniform(0.65, 0.80)), int(bh * rng.uniform(0.48, 0.62)))
    cv2.ellipse(mask, (cx, cy), axes, rng.randint(-30, 30), 0, 360, 1.0, -1)
    # 再叠一个偏移光斑，确保覆盖用法用量/禁忌所在的页面中部
    cx2 = int(cx + bw * rng.uniform(-0.15, 0.15))
    cy2 = int(cy + bh * rng.uniform(-0.12, 0.12))
    cv2.ellipse(mask, (cx2, cy2), (int(axes[0] * 0.8), int(axes[1] * 0.8)), rng.randint(-30, 30), 0, 360, 0.9, -1)
    xa, xb = rng.randint(0, w // 2), rng.randint(w // 2, w)
    cv2.line(mask, (xa, rng.randint(0, h)), (xb, rng.randint(0, h)), 0.7, rng.randint(60, 140))
    mask = cv2.GaussianBlur(mask, (81, 81), 0)
    mask = np.clip(mask * rng.uniform(1.3, 1.7), 0, 1)
    out = arr * (1 - mask[..., None]) + 255.0 * mask[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def deg_occluded(img, rng, bbox):
    """遮挡：不透明异物盖住纸张中部（用法用量/禁忌区域）"""
    base = img.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x0, y0, x1, y1 = bbox
    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
    color = rng.choice([(64, 58, 52), (48, 50, 56), (98, 92, 84), (35, 35, 35)])
    ox0, ox1 = int(x0 + bw * rng.uniform(0.02, 0.08)), int(x0 + bw * rng.uniform(0.92, 0.98))
    oy0, oy1 = int(y0 + bh * rng.uniform(0.12, 0.20)), int(y0 + bh * rng.uniform(0.76, 0.86))
    d.rounded_rectangle([ox0, oy0, ox1, oy1], radius=rng.randint(30, 70), fill=color + (255,))
    d.ellipse([int(x0 + bw * 0.04), int(y0 + bh * 0.20), int(x0 + bw * 0.96), int(y0 + bh * 0.95)], fill=color + (255,))
    layer = layer.filter(ImageFilter.GaussianBlur(2))
    out = Image.alpha_composite(base, layer).convert("RGB")
    return out


def deg_blur(img, rng):
    """拍糊：强高斯模糊，文字笔画糊成一片"""
    r = rng.uniform(7.5, 11.0)
    out = img.filter(ImageFilter.GaussianBlur(r))
    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.9, 1.05))
    return out


def compose_scene(drug, cls, rng, font_path):
    """渲染说明书 → 放进真实拍摄场景 → 施加类别退化，返回 (RGB 图, bbox)"""
    base = render_manual(drug, rng, font_path)

    if cls == "clear":
        scale, rot, jitter = rng.uniform(0.66, 0.98), rng.uniform(-1.6, 1.6), 0.015
    elif cls == "slant":
        scale, rot, jitter = rng.uniform(0.62, 0.95), rng.uniform(-7.5, 7.5), 0.12
    elif cls == "crumple":
        scale, rot, jitter = rng.uniform(0.62, 0.95), rng.uniform(-3.0, 3.0), 0.05
    else:
        scale, rot, jitter = rng.uniform(0.62, 0.95), rng.uniform(-3.5, 3.5), 0.05

    if cls == "crumple":
        # 揉皱：先在纸张上做平滑位移场 + 光照不均
        arr = _to_np(base)
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        amp = rng.uniform(1.5, 3.0)
        freq = rng.uniform(0.008, 0.014)
        ph = rng.uniform(0, 6.28)
        map_x = xx + amp * np.sin(yy * freq + ph)
        map_y = yy + amp * np.sin(xx * freq * 1.3 + ph * 0.7)
        out = cv2.remap(arr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        shade = np.linspace(rng.uniform(0.90, 0.95), rng.uniform(0.99, 1.04), h).reshape(h, 1, 1)
        out = np.clip(out.astype(np.float32) * shade, 0, 255).astype(np.uint8)
        out = cv2.GaussianBlur(out, (3, 3), 0.3)
        base = _from_np(out)

    canvas = make_background(rng)
    canvas, bbox = warp_page_to_canvas(canvas, base, rng, scale, rot, jitter)
    finger_p = {"occluded": 0.2, "dark": 0.4}.get(cls, 0.55)
    canvas = add_fingers(canvas, bbox, rng, strength=finger_p)
    canvas = add_lighting(canvas, rng)
    img = Image.fromarray(canvas[:, :, ::-1])

    if cls == "clear":
        img = deg_clear(img, rng)
    elif cls == "dark":
        img = deg_dark(img, rng)
    elif cls == "glare":
        img = deg_glare(img, rng, bbox)
    elif cls == "occluded":
        img = deg_occluded(img, rng, bbox)
    elif cls == "blur":
        img = deg_blur(img, rng)
    return img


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
                img = compose_scene(drug, cls, rng, font_path)
                fname = f"{di:02d}_{cls}_{k}.jpg"
                path = os.path.join(out_dir, fname)
                img.save(path, quality=rng.randint(84, 94))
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
