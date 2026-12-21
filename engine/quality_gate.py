# -*- coding: utf-8 -*-
"""
图像质量判定（流水线 4.0，前置拦截）：自训 MobileNetV3-Small 质量判定模型
模型来源：ImageNet 预训练 MobileNetV3-Small -> 7 类说明书拍摄质量迁移学习
        （tools/train_quality_model.py 训练，权重 models/quality/quality_mobilenetv3_small.pt）

用法：python quality_gate.py <image_path>
输出：stdout 单行 JSON
  {"ok": true/false, "label": "clear|...", "polarity": "positive|negative",
   "confidence": 0.98, "usable_prob": 0.99, "reason": "...", "scores": {...}}

判定算法（模型概率 + 规则兜底）：
  1. 模型 top1 属于可用类 {clear,slant,crumple} 且置信度 >= 0.5 -> 放行；
  2. 模型 top1 属于不可用类 {dark,glare,occluded,blur} 且置信度 >= 0.5 -> 拦截并给出重拍原因；
  3. 置信度不足时，用清晰度（Laplacian 方差）与亮度规则兜底判定。
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_CKPT = os.path.join(ROOT, "models", "quality", "quality_mobilenetv3_small.pt")
CONF_THRESHOLD = 0.5

REASONS = {
    "dark": "照片太暗了，请到光线亮一点的地方重新拍摄",
    "glare": "照片有反光，请避开灯光或换个角度重拍",
    "occluded": "说明书被挡住了，请把用法用量和禁忌拍完整",
    "blur": "照片拍糊了，请拿稳手机、对准焦点后重拍",
}

_cache = {}


def _load(ckpt_path=None):
    key = ckpt_path or DEFAULT_CKPT
    if key not in _cache:
        ckpt = torch.load(key, map_location="cpu", weights_only=False)
        model = torchvision.models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(ckpt["classes"]))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        tf = transforms.Compose([
            transforms.Resize((ckpt["img_h"], ckpt["img_w"])),
            transforms.ToTensor(),
            transforms.Normalize(ckpt["mean"], ckpt["std"]),
        ])
        _cache[key] = (ckpt, model, tf)
    return _cache[key]


def _rule_features(img):
    """规则特征：亮度均值 + Laplacian 方差（清晰度）"""
    try:
        import cv2
        gray = np.array(img.convert("L"))
        brightness = float(gray.mean())
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except Exception:
        g = np.array(img.convert("L")).astype(np.float64)
        brightness = float(g.mean())
        lap_var = float(g.var())
    return brightness, lap_var


def check(image_path, ckpt_path=None):
    ckpt, model, tf = _load(ckpt_path)
    classes = ckpt["classes"]
    usable = set(ckpt["usable_classes"])
    img = Image.open(image_path).convert("RGB")
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].tolist()

    top = int(np.argmax(probs))
    label = classes[top]
    conf = float(probs[top])
    usable_prob = float(sum(p for c, p in zip(classes, probs) if c in usable))
    brightness, lap_var = _rule_features(img)

    if conf < CONF_THRESHOLD:
        # 模型不确定 -> 规则兜底
        if brightness < 35:
            label, ok = "dark", False
        elif lap_var < 10:
            label, ok = "blur", False
        else:
            ok = usable_prob >= 0.5
    else:
        ok = label in usable

    polarity = "positive" if ok else "negative"
    return {
        "ok": bool(ok),
        "label": label,
        "polarity": polarity,
        "confidence": round(conf, 4),
        "usable_prob": round(usable_prob, 4),
        "reason": "" if ok else REASONS.get(label, "照片不够清晰，请重新拍摄说明书"),
        "brightness": round(brightness, 1),
        "lap_var": round(lap_var, 1),
        "scores": {c: round(p, 4) for c, p in zip(classes, probs)},
    }


def main():
    if len(sys.argv) < 2:
        print("usage: quality_gate.py <image_path>", file=sys.stderr)
        sys.exit(2)
    try:
        res = check(sys.argv[1])
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ok": True, "error": str(e)}, ensure_ascii=False))
        return
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
