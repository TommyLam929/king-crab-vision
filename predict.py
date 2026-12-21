# -*- coding: utf-8 -*-
"""predict.py（V2）—— 用分類模型判斷：帝王蟹 / 非帝王蟹

用法：
    python predict.py --image 相片.jpg
    python predict.py --camera
    python predict.py --camera 1
    python predict.py --image 相片.jpg --threshold 0.8 --margin 0.2

判定：
    最高機率 >= threshold(0.75) 而且 第一二名差距 >= margin(0.15)  → 第一名類別
    否則                                                          → uncertain

離開碼：
    0 成功｜2 圖片不存在｜3 格式不支援｜4 找不到模型｜5 圖片讀不到｜6 推論錯誤｜7 開不到鏡頭
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_MODEL = "best_cls.pt"
DEFAULT_OUT = "result.jpg"

CN = {"king_crab": "帝王蟹", "true_crab": "非帝王蟹", "uncertain": "不確定"}


class PredictError(Exception):
    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------- 圖片 I/O
def read_bgr(path):
    path = Path(path)
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise PredictError(f"讀取檔案失敗：{exc}", 5)
    if raw.size == 0:
        raise PredictError("檔案是 0 bytes。", 5)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise PredictError("無法解碼這張圖片（損壞或不是圖片）。", 5)
    return img


def write_bgr(path, img):
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix.lower() or ".jpg", img)
    if not ok:
        raise PredictError(f"無法寫出圖片：{path}", 6)
    buf.tofile(str(path))


# ---------------------------------------------------------------- 模型
def load_model(model_path):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise PredictError(
            f"找不到模型檔：{model_path}\n"
            f"　　先執行 train_cls.py，再把 runs/classify/crab_cls/weights/best.pt "
            f"複製過來並改名 best_cls.pt。",
            4,
        )
    try:
        from ultralytics import YOLO
    except ImportError:
        raise PredictError("未安裝 ultralytics", 4)

    try:
        model = YOLO(str(model_path))
    except Exception as exc:
        raise PredictError(f"模型載入失敗：{exc}", 4)

    if model.task != "classify":
        raise PredictError(
            f"這不是分類模型（task={model.task}）。V2 要用 yolo11n-cls 訓練出嚟嘅權重。", 4)
    return model


def predict_probs(model, source, imgsz=224):
    """source 可為路徑或 numpy 影像；回傳 [(類別, 機率)]，由高至低。"""
    try:
        results = model.predict(source=source, imgsz=imgsz, verbose=False)
    except Exception as exc:
        raise PredictError(f"推論出錯：{exc}", 6)
    if not results:
        raise PredictError("模型沒有回傳結果。", 6)

    r = results[0]
    probs = getattr(r, "probs", None)
    if probs is None:
        raise PredictError("模型冇輸出分類機率。", 6)

    values = probs.data.cpu().numpy().ravel()
    pairs = [(r.names[i], float(values[i])) for i in range(len(values))]
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs


# ---------------------------------------------------------------- 判定
def decide(pairs, threshold=0.75, margin=0.15):
    """永遠回傳最高機率嘅類別；信心唔夠只係加標記，唔會再出「不確定」。"""
    (n1, p1), (n2, p2) = pairs[0], pairs[1]
    gap = p1 - p2
    confident = (p1 >= threshold) and (gap >= margin)

    if confident:
        reason = f"最高機率 {p1 * 100:.1f}%，領先 {gap * 100:.1f} 個百分點"
    elif p1 < threshold:
        reason = (f"最高機率只有 {p1 * 100:.1f}%（低於 {threshold * 100:.0f}%），"
                  f"但兩者之中仍然以呢個較高，僅供參考")
    else:
        reason = (f"第一二名只差 {gap * 100:.1f} 個百分點（少於 {margin * 100:.0f}），"
                  f"分唔夠清，僅供參考")

    return {"result": n1, "top1": n1, "p1": p1, "top2": n2, "p2": p2,
            "gap": gap, "confident": confident, "reason": reason}


# ---------------------------------------------------------------- 畫面
def draw_result(img, info):
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = (0, 165, 255) if info["result"] == "uncertain" else (0, 200, 0)

    lines = [
        (info["result"], 0.95, color, 2),
        (f"{info['top1']} {info['p1'] * 100:.1f}%", 0.62, (255, 255, 255), 1),
        (f"{info['top2']} {info['p2'] * 100:.1f}%", 0.62, (200, 200, 200), 1),
    ]
    box_w, line_h, pad = 360, 28, 12
    box_h = pad * 2 + line_h * len(lines)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (box_w, box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)
    cv2.rectangle(out, (0, 0), (box_w, box_h), color, 2)

    y = pad + 22
    for text, scale, col, thick in lines:
        cv2.putText(out, text, (pad, y), font, scale, col, thick, cv2.LINE_AA)
        y += line_h
    return out


# ---------------------------------------------------------------- 圖／鏡頭
def analyse_image(model, image_path, imgsz=224, threshold=0.75, margin=0.15,
                  out_path=DEFAULT_OUT):
    image_path = Path(image_path)
    if not image_path.exists():
        raise PredictError(f"找不到圖片：{image_path}", 2)
    if image_path.suffix.lower() not in IMG_EXTS:
        raise PredictError(f"不支援的格式：{image_path.suffix}", 3)

    img = read_bgr(image_path)
    pairs = predict_probs(model, str(image_path), imgsz)
    info = decide(pairs, threshold, margin)
    write_bgr(out_path, draw_result(img, info))
    return info, pairs


def run_camera(model, cam_index=0, imgsz=224, threshold=0.75, margin=0.15,
               max_frames=0, show=True):
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise PredictError(f"開不到鏡頭（index {cam_index}）。", 7)

    last, frames, snap = None, 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise PredictError("讀不到鏡頭畫面。", 7)
            frames += 1

            try:
                pairs = predict_probs(model, frame, imgsz)
                info = decide(pairs, threshold, margin)
                last = info
                view = draw_result(frame, info)
            except PredictError:
                view = frame.copy()

            if show:
                cv2.imshow("Crab classifier (V2)", view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    snap += 1
                    name = time.strftime(f"snapshot_%H%M%S_{snap}.jpg")
                    write_bgr(name, view)
                    print("已儲存：", name)

            if max_frames and frames >= max_frames:
                break
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()
    return last


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="蟹分類：帝王蟹 / 非帝王蟹（V2 分類版）")
    ap.add_argument("--image", help="相片路徑")
    ap.add_argument("--camera", nargs="?", const=0, type=int, help="用鏡頭")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--frames", type=int, default=0, help="鏡頭最多處理幾格（測試用）")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    if args.image is None and args.camera is None:
        ap.error("請提供 --image 或 --camera")

    try:
        model = load_model(args.model)

        if args.camera is not None:
            info = run_camera(model, args.camera, args.imgsz, args.threshold,
                              args.margin, args.frames, show=not args.no_show)
            if info:
                print(f"判定：{info['result']}（{CN[info['result']]}）")
                print(f"  {info['top1']} {info['p1'] * 100:.1f}% / {info['top2']} {info['p2'] * 100:.1f}%")
            return 0

        info, pairs = analyse_image(model, args.image, args.imgsz, args.threshold,
                                    args.margin, args.out)

        print(f"圖片：{args.image}")
        print("機率：")
        for name, p in pairs:
            print(f"  {name:10s} {p * 100:6.2f}%")
        print(f"判定：{info['result']}（{CN[info['result']]}）")
        print(f"理由：{info['reason']}")
        print(f"標註圖已儲存：{args.out}")
        return 0

    except PredictError as exc:
        print(f"[錯誤] {exc}", file=sys.stderr)
        return exc.code


if __name__ == "__main__":
    sys.exit(main())
