#!/usr/bin/env python3
"""
v10: Telea 两阶段修复，消除金色污染。

第一阶段 Telea：去除水印文字（可能引入金色括号污染）
第二阶段 Telea：检测第一阶段结果中暖色（R-B>12）的被修复像素，
               重新 inpaint — 此时周围已是正确填充的灰色，Telea 从灰色采样，
               消除第一阶段引入的金色污染。
"""
import fitz
import numpy as np
import cv2
from PIL import Image
import os

PDF = "/Users/zhouwenhui/baidu/github/ai/ai-tool/Huawei_AI_Glasses_Revolution.pdf"
OUT = "/Users/zhouwenhui/baidu/github/ai/ai-tool/huawei-ai-glasses-pages"
DPI = 200
os.makedirs(OUT, exist_ok=True)


def remove_watermark(arr: np.ndarray) -> tuple[np.ndarray, int]:
    H, W = arr.shape[:2]
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    x1 = int(W * 0.87)
    y1 = int(H * 0.955)
    reg = bgr[y1:H, x1:W]

    gray = cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_local = cv2.GaussianBlur(gray, (0, 0), sigmaX=25).astype(np.float32)
    diff = gray - bg_local

    # 自适应：深色背景 x1 保持 0.87（避免幻灯片内容符号被检测）
    #         浅色背景 x1 收紧到 0.86（完整捕获水印左侧边缘）
    zone_bg_mean = float(bg_local.mean())
    if zone_bg_mean >= 150:
        # 浅色背景：扩大检测区域，水印是深色文字
        x1 = int(W * 0.86)
        reg = bgr[y1:H, x1:W]
        gray = cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg_local = cv2.GaussianBlur(gray, (0, 0), sigmaX=25).astype(np.float32)
        diff = gray - bg_local
        is_anomaly = diff < -10
    else:
        # 深色/中灰背景：水印是白色文字
        is_anomaly = diff > 18

    in_active_zone = bg_local > 35

    # 跳过暖色像素（金色边框/奶油括号本身）
    r_ch = reg[:, :, 2].astype(np.float32)  # BGR: ch2=R
    b_ch = reg[:, :, 0].astype(np.float32)  # BGR: ch0=B
    is_neutral = (r_ch - b_ch) < 10

    raw_mask = (is_anomaly & in_active_zone & is_neutral).astype(np.uint8)

    # Remove thin lines / tiny isolated components (bracket lines, not text blobs)
    # Text characters form blobs ≥ 50px; thin single-column bracket lines stay small
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
    filtered = np.zeros_like(raw_mask)
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        w    = stats[label, cv2.CC_STAT_WIDTH]
        h    = stats[label, cv2.CC_STAT_HEIGHT]
        # Keep blobs that are either large enough or not suspiciously thin-and-tall
        if area >= 40 and not (w <= 3 and h > 20):
            filtered[labels == label] = 1
    raw_mask = filtered
    k = np.ones((3, 3), np.uint8)
    mask255 = cv2.dilate(raw_mask, k, iterations=4) * 255

    if not mask255.any():
        return arr, 0

    # ── 第一阶段 Telea：去除水印（近括号区域可能引入金色残影） ──────────────────
    fixed = cv2.inpaint(reg, mask255, inpaintRadius=4, flags=cv2.INPAINT_TELEA)

    # ── 第二阶段：清除第一阶段引入的暖色污染 ────────────────────────────────────
    # 只检查被修复的像素（mask255 > 0），找其中变成暖色（R-B > 12）的
    f_r = fixed[:, :, 2].astype(np.float32)
    f_b = fixed[:, :, 0].astype(np.float32)
    warm_after = (mask255 > 0) & ((f_r - f_b) > 8)

    if warm_after.any():
        warm_mask = warm_after.astype(np.uint8) * 255
        # 此时 fixed 中的周围像素已是正确的灰色背景，Telea 会从灰色采样
        fixed = cv2.inpaint(fixed, warm_mask, inpaintRadius=4, flags=cv2.INPAINT_TELEA)

    # ── 最终兜底：直接用局部中性背景替换残余暖色像素 ─────────────────────────
    # 处理 Telea 仍无法修复的紧贴设计元素的暖色点
    f_r2 = fixed[:, :, 2].astype(np.float32)
    f_b2 = fixed[:, :, 0].astype(np.float32)
    still_warm = (mask255 > 0) & ((f_r2 - f_b2) > 6)
    if still_warm.any():
        # 用未被修复的中性区域的中位颜色填充
        neutral_zone = (mask255 == 0) & ((f_r2 - f_b2) < 5)
        if neutral_zone.any():
            for c in range(3):
                median_val = float(np.median(fixed[:, :, c][neutral_zone]))
                fixed[:, :, c][still_warm] = int(median_val)

    bgr_out = bgr.copy()
    bgr_out[y1:H, x1:W] = fixed
    return cv2.cvtColor(bgr_out, cv2.COLOR_BGR2RGB), int(mask255.astype(bool).sum())


# ── 主流程 ───────────────────────────────────────────────────────────────────
doc   = fitz.open(PDF)
total = len(doc)
print(f"PDF → {total} 页  @ {DPI} DPI  (v10: Telea 两阶段，消除金色污染)\n")

for i, page in enumerate(doc):
    mat = fitz.Matrix(DPI / 72, DPI / 72)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()

    arr, n = remove_watermark(arr)
    fname  = f"page-{i+1:02d}.png"
    Image.fromarray(arr).save(os.path.join(OUT, fname), "PNG")
    print(f"  ✓ {fname}  {pix.width}×{pix.height}  修复像素: {n}")

doc.close()
print(f"\n完成！{OUT}")
