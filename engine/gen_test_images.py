# -*- coding: utf-8 -*-
"""
联调测试：生成模拟说明书照片（对应文档 5 测试集构建）
生成 4 类样本：正常光 / 暗光 / 斜角 / 揉皱（透视形变），写入 testdata/images/。
依赖：pillow（PIL）。字体使用 Windows 自带微软雅黑/黑体。
用法：python gen_test_images.py
"""
import os
import sys
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter

FONT_CANDIDATES = [
    # Windows
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    # macOS（含中文字形的系统字体）
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    # Linux
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]

MANUALS = [
    {
        "title": "布洛芬缓释胶囊说明书",
        "lines": [
            "【药品名称】布洛芬缓释胶囊",
            "【成份】本品每粒含主要成份布洛芬0.3克",
            "【适应症】用于缓解轻至中度疼痛及感冒引起的发热",
            "【用法用量】口服。成人一次1粒，一日2次（早晚各一次）",
            "【禁忌】对本品及其他解热镇痛抗炎药物过敏者禁用；孕妇及哺乳期妇女禁用",
            "【不良反应】少见恶心呕吐腹痛腹泻，偶见头痛头晕耳鸣",
            "【注意事项】必须整粒吞服，不得打开或溶解后服用，不宜空腹服用",
            "【贮藏】密封保存【规格】0.3克×20粒",
            "【批准文号】国药准字Hxxxxxxx【生产企业】某某制药有限公司",
        ],
    },
    {
        "title": "感冒灵颗粒说明书",
        "lines": [
            "【药品名称】感冒灵颗粒",
            "【成份】三叉苦、金盏银盘、野菊花、岗梅、咖啡因等",
            "【功能主治】解热镇痛。用于感冒引起的头痛、发热、鼻塞流涕",
            "【用法用量】开水冲服。一次1袋，一日3次",
            "【禁忌】严重肝肾功能不全者禁用；对本品成份过敏者禁用",
            "【不良反应】偶见困倦嗜睡口渴虚弱感",
            "【注意事项】服药期间不得驾驶车船，忌烟酒及辛辣生冷油腻食物",
            "【贮藏】密封【规格】每袋装10克",
            "【批准文号】国药准字Zxxxxxxx",
        ],
    },
    {
        "title": "蒙脱石散说明书",
        "lines": [
            "【药品名称】蒙脱石散",
            "【成份】每袋含主要成份蒙脱石3克",
            "【适应症】用于成人及儿童急慢性腹泻",
            "【用法用量】口服。成人一次1袋，一日3次，倒入50毫升温水中混匀服用",
            "【禁忌】对本品任何成份过敏者禁用",
            "【不良反应】偶见便秘大便干结",
            "【注意事项】治疗急性腹泻时应注意纠正脱水",
            "【规格】每袋3克【贮藏】密封干燥处保存",
            "【批准文号】国药准字Hxxxxxxx",
        ],
    },
]


def load_font(size):
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    # 找不到中文字体时默认像素字体不含汉字字形，会渲染成方块导致 OCR 读到乱码
    print("WARNING: 未找到中文字体，渲染结果可能无法识别", file=sys.stderr)
    return ImageFont.load_default()


def draw_manual(manual, dark=False):
    """绘制说明书原图"""
    w, h = 820, 1180
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    title_font = load_font(40)
    body_font = load_font(26)
    y = 50
    d.text((60, y), manual["title"], fill="black", font=title_font)
    y += 96
    for line in manual["lines"]:
        d.text((60, y), line, fill=(30, 30, 30), font=body_font)
        y += 58
    # 页脚装饰条
    d.rectangle([40, h - 60, w - 40, h - 50], fill=(120, 120, 120))
    if dark:
        img = ImageEnhance.Brightness(img).enhance(0.55)
        img = ImageEnhance.Contrast(img).enhance(0.8)
    return img


def slant(img):
    """斜角拍摄：透视形变（把源图四角映射到输出四角）"""
    w, h = img.size
    bg = Image.new("RGB", (w + 120, h + 120), (210, 210, 210))
    # QUAD 参数顺序：源图 左上、左下、右下、右上
    quad = (30, 0, 0, h - 40, w - 20, h, w, 25)
    dst = img.transform((w, h), Image.QUAD, quad, resample=Image.BICUBIC)
    bg.paste(dst, (60, 60))
    return bg


def crumple(img):
    """揉皱效果：局部扭曲 + 噪声"""
    w, h = img.size
    import random
    random.seed(7)
    dst = img.copy()
    px = dst.load()
    src = img.load()
    amp = 9
    for y in range(0, h, 2):
        for x in range(0, w, 2):
            dx = int(amp * (random.random() - 0.5))
            dy = int(amp * (random.random() - 0.5))
            sx, sy = max(0, min(w - 1, x + dx)), max(0, min(h - 1, y + dy))
            px[x, y] = src[sx, sy]
    dst = dst.filter(ImageFilter.GaussianBlur(0.6))
    return dst


def main():
    out_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "testdata", "images"
    )
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    made = []
    for i, m in enumerate(MANUALS):
        base = draw_manual(m)
        base.save(os.path.join(out_dir, f"{i}_normal.jpg"), quality=92)

        dark = draw_manual(m, dark=True)
        dark.save(os.path.join(out_dir, f"{i}_dark.jpg"), quality=92)

        sl = slant(base)
        sl.save(os.path.join(out_dir, f"{i}_slant.jpg"), quality=92)

        cr = crumple(base)
        cr.save(os.path.join(out_dir, f"{i}_crumple.jpg"), quality=92)
        made += [f"{i}_normal.jpg", f"{i}_dark.jpg", f"{i}_slant.jpg", f"{i}_crumple.jpg"]
    print("generated %d test images -> %s" % (len(made), out_dir))


if __name__ == "__main__":
    main()
