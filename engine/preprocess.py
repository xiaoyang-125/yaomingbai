# -*- coding: utf-8 -*-
"""
图像预处理模块（对应文档 4.1）
管线：解码 -> 灰度 -> 高斯去噪 -> 形态学开运算 -> Canny+最大外接矩形透视拉平 -> 自适应二值化/CLAHE
用法：python preprocess.py <input.jpg> <output.jpg> [--binary]
--binary 输出二值化图（反光场景演示用）；默认输出 CLAHE 对比度增强图（对 OCR 更鲁棒）
"""
import sys
import cv2
import numpy as np


def order_points(pts):
    """四个角点排序：左上、右上、右下、左下"""
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    return np.array([
        pts[np.argmin(s)],   # 左上：x+y 最小
        pts[np.argmin(diff)],  # 右上：y-x 最小
        pts[np.argmax(s)],   # 右下：x+y 最大
        pts[np.argmax(diff)],  # 左下：y-x 最大
    ], dtype=np.float32)


def find_document_corners(gray):
    """Canny 边缘检测 + 最大轮廓 -> 最小外接矩形四角（透视校正基准）"""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 60, 180)
    # 闭运算连接边缘断裂
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edged = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # 按面积取最大轮廓
    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    h_img, w_img = gray.shape[:2]
    if area < 0.2 * h_img * w_img:  # 轮廓太小，不足以判定纸张
        return None
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
    if len(approx) == 4:  # 拟合出四边形
        return order_points(approx.reshape(4, 2).astype(np.float32))
    # 未拟合出四边形则用最小外接旋转矩形
    box = cv2.boxPoints(cv2.minAreaRect(cnt))
    return order_points(box.astype(np.float32))


def perspective_flatten(img, corners):
    """计算透视变换矩阵并拉平（对应文档 4.1 透视拉平）"""
    tl, tr, br, bl = corners
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 50 or height < 50:
        return img, False
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, M, (width, height)), True


def preprocess(src_path, dst_path, binary=False):
    img = cv2.imdecode(np.fromfile(src_path, dtype=np.uint8), cv2.IMREAD_COLOR)  # 兼容中文/特殊字符路径
    if img is None:
        print("ERROR: cannot read " + src_path, file=sys.stderr)
        sys.exit(2)

    # 1) 灰度化
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2) 高斯去噪
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # 3) 形态学开运算：去除纸张纹理小噪点
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)

    # 4) Canny + 最大外接矩形 -> 透视拉平
    corners = find_document_corners(gray)
    flattened = False
    if corners is not None:
        img, flattened = perspective_flatten(img, corners)
        if flattened:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # 5) 局部自适应处理
    if binary:
        # 自适应二值化（高斯算法），解决局部反光/阴影（文档原口径）
        out = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    else:
        # CLAHE 限制对比度自适应直方图均衡：均匀光照、保留灰度层次，对 OCR 更稳
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        out = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)

    # 写回（同样用 imencode 兼容路径）
    ext = ".jpg"
    ok, buf = cv2.imencode(ext, out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        print("ERROR: cannot encode", file=sys.stderr)
        sys.exit(3)
    buf.tofile(dst_path)
    print("OK path=%s flatten=%s binary=%s" % (dst_path, flattened, binary), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: preprocess.py <input> <output> [--binary]", file=sys.stderr)
        sys.exit(1)
    preprocess(sys.argv[1], sys.argv[2], "--binary" in sys.argv)
