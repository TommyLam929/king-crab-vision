# -*- coding: utf-8 -*-
"""pose.py —— 姿態模型（coxa 關鍵點）輔助

用途：
    1. 用 pose 模型搵出 10 個 coxa 點
    2. 數「有幾多對」兩點信心都 ≥ 0.5
    3. 喺圖上畫點、連線、寫「coxa: N/5 對」

注意：最終「帝王蟹／非帝王蟹」嘅判斷係由分類模型負責（predict.py），
      呢個 pose 模型只負責畫點同報對數。
"""

import cv2
import numpy as np

POSE_MODEL = "best_pose.pt"
KPT_NAMES = [
    "R_chel_coxa", "L_chel_coxa",
    "R_p2_coxa", "L_p2_coxa",
    "R_p3_coxa", "L_p3_coxa",
    "R_p4_coxa", "L_p4_coxa",
    "R_p5_coxa", "L_p5_coxa",
]
PAIR_THR = 0.5
LINE_THR = 0.4   # 只影響畫黃線：兩點信心都 ≥ 0.4 就畫線（計數仍用 PAIR_THR 0.5）


def load_pose_model(path=POSE_MODEL):
    from ultralytics import YOLO
    return YOLO(str(path))


def detect_pose(model, bgr, imgsz=640, conf=0.25):
    """回傳 [(x, y, conf)] 共 10 個，或 None。"""
    r = model.predict(bgr, imgsz=imgsz, conf=conf, verbose=False)[0]
    if r.keypoints is None or len(r.keypoints) == 0:
        return None
    xy = r.keypoints.xy[0].cpu().numpy()
    c = r.keypoints.conf[0].cpu().numpy()
    return [(float(xy[i][0]), float(xy[i][1]), float(c[i])) for i in range(len(xy))]


def count_pairs(points, thr=PAIR_THR):
    """回傳 (可見對數, 每對係唔係可見 list)。"""
    per = []
    for i in range(5):
        a = points[2 * i][2] if points and 2 * i < len(points) else 0
        b = points[2 * i + 1][2] if points and 2 * i + 1 < len(points) else 0
        per.append(1 if (a >= thr and b >= thr) else 0)
    return sum(per), per


def draw_pose(img, points, visible, per_pair, title=None):
    """畫 10 個點 + 連線 + 左上角對數；title 有值時在頂部加白底標題（Colab 效果）。"""
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    if points:
        for i in range(5):
            a, b = points[2 * i], points[2 * i + 1]
            if a[2] >= LINE_THR and b[2] >= LINE_THR:
                cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                         (0, 220, 255), 2, cv2.LINE_AA)
        for i, (x, y, c) in enumerate(points):
            col = (0, 220, 0) if c >= PAIR_THR else (0, 0, 220)
            cv2.circle(out, (int(x), int(y)), 6, col, -1)
            cv2.circle(out, (int(x), int(y)), 8, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(out, str(i), (int(x) + 9, int(y) - 8), font, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(out, str(i), (int(x) + 9, int(y) - 8), font, 0.6,
                        (30, 30, 30), 1, cv2.LINE_AA)

    bar = f"coxa: {visible} / 5 pairs"
    h = out.shape[0]
    overlay = out.copy()
    cv2.rectangle(overlay, (0, h - 46), (320, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)
    cv2.putText(out, bar, (10, h - 14), font, 0.8, (0, 220, 255), 2, cv2.LINE_AA)

    if title:
        pad = max(44, int(out.shape[0] * 0.075))
        canvas = np.full((out.shape[0] + pad, out.shape[1], 3), 255, dtype=np.uint8)
        canvas[pad:, :] = out
        scale = max(0.75, min(1.15, out.shape[1] / 850.0))
        (tw, th), _ = cv2.getTextSize(title, font, scale, 2)
        cv2.putText(canvas, title, ((out.shape[1] - tw) // 2, (pad + th) // 2),
                    font, scale, (30, 30, 30), 1, cv2.LINE_AA)
        out = canvas
    return out
