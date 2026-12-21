# -*- coding: utf-8 -*-
"""predict.py —— 帝王蟹性別判斷（公 / 唔係公）

判斷規則：
    P(公) >= threshold (0.75)  → male      → OK（可以保留）
    其他                        → not_male  → 唔 OK（放回大海）

用法：
    python predict.py --image 相片.jpg
    python predict.py --camera
    python predict.py --image 相片.jpg --threshold 0.8

離開碼：0 成功｜2 圖片不存在｜3 格式不支援｜4 找不到模型｜5 圖片讀不到｜6 推論錯誤｜7 開不到鏡頭
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_MODEL = "best_sex.pt"
DEFAULT_OUT = "result_sex.jpg"
THRESHOLD = 0.75


class PredictError(Exception):
    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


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
def load_model(model_path=DEFAULT_MODEL):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise PredictError(
            f"找不到模型檔：{model_path}\n"
            f"　先執行 train_sex.py，再把 runs/classify/crab_sex/weights/best.pt 複製過來改名 best_sex.pt。",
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
        raise PredictError(f"這不是分類模型（task={model.task}）。", 4)
    return model


def predict_probs(model, source, imgsz=224):
    """回傳 [(類別, 機率)]，由高至低。"""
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


def decide(pairs, threshold=THRESHOLD):
    """P(公) >= threshold → male（OK）；否 → not_male（放回）。"""
    d = {n: p for n, p in pairs}
    p_male = d.get("male", 0.0)
    p_not = d.get("not_male", 0.0)
    confident = max(p_male, p_not) >= threshold
    if p_male >= threshold:
        result = "male"
        reason = f"P(male) {p_male * 100:.1f}% ≥ {threshold * 100:.0f}% → OK"
    else:
        result = "not_male"
        reason = (f"P(male) {p_male * 100:.1f}% < {threshold * 100:.0f}% → 唔 OK，放回大海"
                  + ("" if confident else "（信心偏低）"))
    return {"result": result, "p_male": p_male, "p_not_male": p_not,
            "confident": confident, "reason": reason}


def draw_result(img, info):
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    ok = info["result"] == "male"
    color = (0, 200, 0) if ok else (0, 0, 220)
    title = "MALE - OK" if ok else "NOT MALE - RETURN TO SEA"
    lines = [
        (title, 0.85, color, 2),
        (f"male {info['p_male'] * 100:.1f}%", 0.62, (255, 255, 255), 1),
        (f"not_male {info['p_not_male'] * 100:.1f}%", 0.62, (200, 200, 200), 1),
    ]
    box_w, line_h, pad = 400, 28, 12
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


def analyse_image(model, image_path, imgsz=224, threshold=THRESHOLD, out_path=DEFAULT_OUT):
    image_path = Path(image_path)
    if not image_path.exists():
        raise PredictError(f"找不到圖片：{image_path}", 2)
    if image_path.suffix.lower() not in IMG_EXTS:
        raise PredictError(f"不支援的格式：{image_path.suffix}", 3)
    img = read_bgr(image_path)
    pairs = predict_probs(model, str(image_path), imgsz)
    info = decide(pairs, threshold)
    write_bgr(out_path, draw_result(img, info))
    return info, pairs


def run_camera(model, cam_index=0, imgsz=224, threshold=THRESHOLD, max_frames=0, show=True):
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise PredictError(f"開不到鏡頭（index {cam_index}）。", 7)
    last, frames = None, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise PredictError("讀不到鏡頭畫面。", 7)
            frames += 1
            try:
                pairs = predict_probs(model, frame, imgsz)
                info = decide(pairs, threshold)
                last = info
                view = draw_result(frame, info)
            except PredictError:
                view = frame.copy()
            if show:
                cv2.imshow("Crab Sex Checker", view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            if max_frames and frames >= max_frames:
                break
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()
    return last


def main():
    ap = argparse.ArgumentParser(description="帝王蟹性別判斷（公 / 唔係公）")
    ap.add_argument("--image")
    ap.add_argument("--camera", nargs="?", const=0, type=int)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    if args.image is None and args.camera is None:
        ap.error("請提供 --image 或 --camera")

    try:
        model = load_model(args.model)
        if args.camera is not None:
            info = run_camera(model, args.camera, args.imgsz, args.threshold,
                              args.frames, show=not args.no_show)
            if info:
                print(f"判定：{info['result']}（{'OK' if info['result']=='male' else '唔 OK，放回'}）")
                print(f"  P(male)={info['p_male']*100:.1f}%  P(not_male)={info['p_not_male']*100:.1f}%")
            return 0
        info, pairs = analyse_image(model, args.image, args.imgsz, args.threshold, args.out)
        print(f"圖片：{args.image}")
        for name, p in pairs:
            print(f"  {name:9s} {p * 100:6.2f}%")
        print(f"判定：{info['result']} → {'OK（公，可以保留）' if info['result'] == 'male' else '唔 OK（唔係公，放回大海）'}")
        print(f"理由：{info['reason']}")
        print(f"標註圖已儲存：{args.out}")
        return 0
    except PredictError as exc:
        print(f"[錯誤] {exc}", file=sys.stderr)
        return exc.code


if __name__ == "__main__":
    sys.exit(main())
