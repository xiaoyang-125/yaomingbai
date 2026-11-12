# -*- coding: utf-8 -*-
"""
批量识别真实采集的说明书照片（联调/答辩数据采集用）

用法：
    python engine/batch_ocr_test.py [图片目录]

默认目录：testdata/images/（把手机实拍的照片直接拖进这个目录即可）

流程（与线上 4.1~4.2 完全一致）：
    对每张图 -> preprocess 预处理（灰度/高斯/开运算/透视拉平/CLAHE）
              -> PaddleOCR PP-OCRv4 识别
              -> 统计字符数、平均置信度，字符数 < 20 判为“识别失败”（对应文档 4.2 拦截规则）

产出：
    testdata/ocr_report.csv   —— 每张图的文件名、字符数、平均置信度、是否通过、识别全文
    testdata/images/_proc/    —— 每张图的预处理中间产物（答辩可展示对比）

命名建议（方便按药名/场景分组统计，非强制）：
    <药名>_<场景>_<序号>.jpg   例如：布洛芬_正常_01.jpg / 布洛芬_暗光_01.jpg
    场景可选：正常 / 暗光 / 斜角 / 揉皱
"""
import sys
import os
import csv
import glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import preprocess      # noqa: E402
import ocr_engine      # noqa: E402

IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
MIN_CHARS = 20  # 与文档 4.2 拦截阈值一致


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_dir = os.path.normpath(os.path.join(script_dir, "..", "testdata", "images"))
    img_dir = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else default_dir

    if not os.path.isdir(img_dir):
        print("目录不存在: " + img_dir)
        sys.exit(1)

    files = []
    for ext in IMAGE_EXTS:
        files += glob.glob(os.path.join(img_dir, ext))
    files = sorted(set(files))
    if not files:
        print("目录里没有图片: " + img_dir)
        sys.exit(1)

    print("共 %d 张图片，开始批量识别（首次会加载 PP-OCRv4 模型）..." % len(files))

    # 预处理产物目录（与图片区分开，避免二次扫描时重复识别）
    proc_dir = os.path.join(img_dir, "_proc")
    os.makedirs(proc_dir, exist_ok=True)

    eng = ocr_engine.build_engine()

    rows = []
    ok_count = 0
    total = len(files)
    for i, f in enumerate(files, 1):
        name = os.path.basename(f)

        # ---- 4.1 预处理 ----
        proc_path = os.path.join(proc_dir, name)
        use_path = f
        try:
            preprocess.preprocess(f, proc_path)
            use_path = proc_path
        except SystemExit:
            # 预处理失败（读图失败/编码失败）回退原图
            pass
        except Exception as e:  # noqa: BLE001
            print("[%d/%d] %s 预处理异常: %s" % (i, total, name, e))

        # ---- 4.2 OCR ----
        try:
            text, lines = ocr_engine.recognize(use_path)
        except Exception as e:  # noqa: BLE001
            rows.append([name, 0, 0.0, "识别异常", "ERROR: %s" % e])
            print("[%d/%d] %s | 识别异常: %s" % (i, total, name, e))
            continue

        char_cnt = len(text.replace(" ", ""))
        avg_score = round(sum(l["score"] for l in lines) / len(lines), 3) if lines else 0.0
        passed = char_cnt >= MIN_CHARS
        if passed:
            ok_count += 1
        status = "通过" if passed else "文本过短"

        rows.append([name, char_cnt, avg_score, status, text])
        print("[%d/%d] %s | 字符数=%d | 均分=%.3f | %s"
              % (i, total, name, char_cnt, avg_score, status))

    # ---- 写报告（utf-8-sig 带 BOM，Excel 直接打开不乱码）----
    report_path = os.path.normpath(os.path.join(img_dir, "..", "ocr_report.csv"))
    with open(report_path, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["文件名", "字符数", "平均置信度", "结果", "识别全文"])
        w.writerows(rows)

    print("")
    print("================ 汇总 ================")
    print("总图片数: %d" % total)
    print("识别通过(>=%d字符): %d 张 (%.1f%%)" % (MIN_CHARS, ok_count, ok_count * 100.0 / total))
    print("报告已写入: %s" % report_path)
    print("预处理对比图目录: %s" % proc_dir)


if __name__ == "__main__":
    main()
