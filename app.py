# -*- coding: utf-8 -*-
"""app.py（V2）—— King Crab Vision Classifier

目標：任何人第一次見到都識用
    1. 放相（或影相）
    2. 撳「開始判斷」
    3. 睇大字結果

顏色全部用 CSS 變數／半透明色，深色／淺色主題都睇得清。
"""

import json
import os
import traceback
from datetime import datetime
from pathlib import Path

# 免費雲端只有 0.1 CPU：限制每個程式只用 1 條執行緒，避免多執行緒爭奪反而卡死
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")

import cv2
import gradio as gr
import numpy as np

from predict import (DEFAULT_MODEL, PredictError, decide, draw_result,
                     load_model, predict_probs)
from pose import count_pairs, detect_pose, draw_pose, load_pose_model
import predict_sex as sexpred

MODEL_PATH = Path(DEFAULT_MODEL)
_state = {"model": None, "pose": None, "sex": None}
POSE_PATH = Path("best_pose.pt")
SEX_PATH = Path("best_sex.pt")

CSS = """
.gradio-container { max-width: 1060px !important; margin: auto; }

/* 海洋背景：淺色＝淺藍，深色＝深海 */
:root { --ocean-top: #e8f6fb; --ocean-bottom: #f7fcfe; }
.dark { --ocean-top: #04161f; --ocean-bottom: #071f2b; }
body, gradio-app, .gradio-container {
  background: linear-gradient(180deg, var(--ocean-top) 0%, var(--ocean-bottom) 62%) !important;
  background-attachment: fixed !important;
}

#verdict { border-radius: 18px; padding: 26px 20px; text-align: center; }
#verdict .vt { font-size: 15px; letter-spacing: 3px; }
#verdict .vv { font-size: 46px; font-weight: 800; margin: 8px 0 6px; }
#verdict .vs { font-size: 16px; }

/* 主要按鈕換成海洋漸變 */
button.primary, .primary.svelte-1ipelgc {
  background: linear-gradient(135deg, #0a7ea4 0%, #16c2b0 100%) !important;
  border: none !important;
  box-shadow: 0 6px 18px rgba(10, 126, 164, .28) !important;
}
button.primary:hover { filter: brightness(1.06); }

/* 上載區加海洋邊 */
.image-container, .upload-container {
  border-color: rgba(22, 194, 176, .45) !important;
}

footer { display: none !important; }

/* ---------- 海洋裝飾：水泡 + 珊瑚 ---------- */
.ocean-deco { position: fixed; inset: 0; overflow: hidden; pointer-events: none; z-index: 0; }
.bubble {
  position: absolute; bottom: -90px; border-radius: 50%;
  background: radial-gradient(circle at 32% 30%,
              rgba(255,255,255,.9) 0%, rgba(120,220,255,.45) 42%, rgba(120,220,255,0) 72%);
  border: 1px solid rgba(255,255,255,.35);
  animation-name: rise;
  animation-timing-function: linear;
  animation-iteration-count: infinite;
}
@keyframes rise {
  0%   { transform: translateY(0) translateX(0) scale(.9); opacity: 0; }
  12%  { opacity: .75; }
  50%  { transform: translateY(-55vh) translateX(14px) scale(1); }
  100% { transform: translateY(-112vh) translateX(-10px) scale(1.1); opacity: 0; }
}
.coral { position: absolute; bottom: 0; opacity: .38; transform-origin: bottom center;
         animation: sway 7s ease-in-out infinite alternate; }
@keyframes sway { from { transform: rotate(-2.2deg); } to { transform: rotate(2.2deg); } }
@media (max-width: 900px) { .coral { display: none; } }

/* 內容要浮喺裝飾之上 */
.gradio-container > .main, .gradio-container .block { position: relative; z-index: 1; }

/* ---------- 紅綠燈 ---------- */
.lamp-wrap { display: flex; gap: 34px; justify-content: center; align-items: flex-start;
             margin: 4px 0 12px; }
.lamp { width: 104px; height: 104px; border-radius: 50%;
        border: 4px solid #2b2f36; opacity: .45; transition: all .25s ease; }
.lamp-red-off { background: radial-gradient(circle at 34% 28%, #4a2b2b, #1c1414 70%); }
.lamp-green-off { background: radial-gradient(circle at 34% 28%, #24392e, #101a15 70%); }
.lamp-red-on {
  background: radial-gradient(circle at 34% 28%, #ffd0d0 0%, #ef4444 45%, #8a1f11 100%);
  border-color: #ff8a8a; opacity: 1;
  box-shadow: 0 0 46px 14px rgba(239,68,68,.55), inset 0 0 24px rgba(255,255,255,.35);
  animation: lampPulse 1.5s ease-in-out infinite;
}
.lamp-green-on {
  background: radial-gradient(circle at 34% 28%, #d6ffe4 0%, #16c784 45%, #0b7a4b 100%);
  border-color: #7ef0b3; opacity: 1;
  box-shadow: 0 0 46px 14px rgba(22,199,132,.55), inset 0 0 24px rgba(255,255,255,.35);
  animation: lampPulse 1.5s ease-in-out infinite;
}
@keyframes lampPulse { 0%,100% { transform: scale(1); } 50% { transform: scale(1.05); } }
.lamp-label { text-align: center; font-size: 14px; margin-top: 8px;
              color: var(--body-text-color-subdued); }
@media (max-width: 620px) { .lamp { width: 74px; height: 74px; } .lamp-wrap { gap: 22px; } }
"""

# ---------------------------------------------------------------- 記錄與分數
_LOG = []          # 每次判斷都記一筆（最多保留 200 筆）
_MAX_LOG = 200
REPORT_DIR = Path("reports")


def load_metrics_md():
    f = REPORT_DIR / "metrics.json"
    if not f.exists():
        return "(reports/metrics.json not found)"
    m = json.loads(f.read_text(encoding="utf-8"))
    d = m["data"]
    a, e = m["pose_v1"], m["pose_v4"]
    cl = m["classify_v2"]

    def row(label, *vals):
        return "| " + label + " | " + " | ".join(f"{v:.3f}" for v in vals) + " |"

    lines = [
        "### Dataset",
        f"Train {d['train_images']} images · Val {d['val_images']} images "
        f"(king crab {d['king_crab']} · not king crab {d['true_crab']})",
        "",
        f"> ⚠️ {d['note']}",
        "",
        "### Pose model (yolo11n-pose, 10 coxa keypoints) — baseline vs final",
        "",
        "| Metric | 35 img / val 5 | **Final: 100 train / val 14** |",
        "|---|---|---|",
        row("Box Precision", a["box"]["precision"], e["box"]["precision"]),
        row("Box Recall", a["box"]["recall"], e["box"]["recall"]),
        row("Box mAP50", a["box"]["mAP50"], e["box"]["mAP50"]),
        row("Box mAP50-95", a["box"]["mAP50_95"], e["box"]["mAP50_95"]),
        row("Pose Precision", a["pose"]["precision"], e["pose"]["precision"]),
        row("Pose Recall", a["pose"]["recall"], e["pose"]["recall"]),
        row("Pose mAP50", a["pose"]["mAP50"], e["pose"]["mAP50"]),
        row("Pose mAP50-95", a["pose"]["mAP50_95"], e["pose"]["mAP50_95"]),
        "",
        "> The two columns use different validation sets (5 images vs the fixed 14-image val set); "
        "the right-hand column is the final model result.",
        "",
        "### V2 — Classifier (yolo11n-cls, king crab / not king crab)",
        f"Best epoch: {cl['best_epoch']} · Top-1: {cl['top1_acc']:.2f} · Top-5: {cl['top5_acc']:.2f}",
        "",
        f"> {cl['note']}",
        "",
        "### Glossary",
        "| Metric | Meaning |",
        "|---|---|",
        "| Precision | Of the things detected, how many were correct |",
        "| Recall | Of the real objects present, how many were found |",
        "| mAP50 | Mean average precision at IoU ≥ 0.50 |",
        "| mAP50-95 | Average over IoU 0.50 → 0.95 (step 0.05) — stricter |",
        "| IoU | Overlap ratio between predicted and ground-truth box |",
    ]
    return "\n".join(lines)


def load_sex_metrics_md():
    """性別模型嘅驗證分數（reports/sex_metrics.json）。"""
    f = REPORT_DIR / "sex_metrics.json"
    if not f.exists():
        return ""
    m = json.loads(f.read_text(encoding="utf-8"))
    pc = m["per_class"]
    lines = [
        "### Sex checker — classifier (male / not male)",
        f"Validation: {m['n_val']} real photos · "
        f"Accuracy (threshold {m['threshold_rule']}): **{m['accuracy'] * 100:.1f}%**",
        "",
        "| Class | Precision | Recall | F1 | TP | FP | FN |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in ("male", "not_male"):
        d = pc[c]
        lines.append(f"| {c} | {d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} | "
                     f"{d['tp']} | {d['fp']} | {d['fn']} |")
    lines += ["", f"> {m['note']}"]
    return "\n".join(lines)


def add_log(source, info):
    _LOG.append([
        datetime.now().strftime("%H:%M:%S"),
        source,
        info["result"],
        f"{info['p1'] * 100:.1f}%",
        f"{info['top2']} {info['p2'] * 100:.1f}%",
        "是" if info["confident"] else "否",
    ])
    if len(_LOG) > _MAX_LOG:
        del _LOG[0:len(_LOG) - _MAX_LOG]


def show_log():
    return list(reversed(_LOG))


HEADER = """
<div style="position:relative; overflow:hidden; border-radius:24px;
            padding:36px 22px 58px; text-align:center;
            background:linear-gradient(160deg,#04293a 0%,#0a7ea4 55%,#16c2b0 100%);
            box-shadow:0 14px 34px rgba(10,126,164,.28);">
  <div style="font-size:36px;font-weight:800;letter-spacing:2px;color:#fff;
              text-shadow:0 2px 10px rgba(0,0,0,.25);">King Crab Vision Classifier</div>
  <div style="font-size:16px;color:rgba(255,255,255,.9);margin-top:10px;">
    Photograph the crab's <strong>underside (belly)</strong> — one click tells you if it's a king crab
  </div>
  <svg viewBox="0 0 1200 90" preserveAspectRatio="none"
       style="position:absolute;left:0;bottom:-2px;width:100%;height:64px;">
    <path d="M0,55 C150,95 300,15 450,45 C600,75 750,10 900,40 C1050,70 1150,35 1200,50 L1200,90 L0,90 Z"
          fill="rgba(255,255,255,0.14)"></path>
    <path d="M0,70 C160,40 320,92 480,66 C640,40 800,88 960,62 C1080,42 1160,66 1200,58 L1200,90 L0,90 Z"
          fill="rgba(255,255,255,0.10)"></path>
  </svg>
</div>
"""

# （性別判斷已改為同一網站嘅「Sex Checker」分頁，唔再需要跳轉掣）

_STEP = (
    '<div style="flex:1 1 30%; min-width:200px;'
    'background:var(--background-fill-secondary);'
    'border:1px solid var(--border-color-primary);'
    'border-radius:14px; padding:14px 16px;">'
    '<div style="font-size:13px;color:var(--body-text-color-subdued);">__N__</div>'
    '<div style="font-size:17px;font-weight:700;margin-top:4px;'
    'color:var(--body-text-color);">__T__</div>'
    '<div style="font-size:13px;color:var(--body-text-color-subdued);'
    'margin-top:4px;">__D__</div></div>'
)


def step(n, t, d):
    return _STEP.replace("__N__", n).replace("__T__", t).replace("__D__", d)


STEPS = (
    '<div style="display:flex;gap:14px;justify-content:center;flex-wrap:wrap;'
    'margin:18px 0 10px;">'
    + step("① Step 1", "📷 Add a photo", "Drag a photo in, or shoot with Webcam")
    + step("② Step 2", "✨ Press Analyse", "Result in about 1 second")
    + step("③ Step 3", "🦀 Read the result", "Green = King Crab   Blue = Not King Crab")
    + "</div>"
)

PLACEHOLDER = (
    '<div id="verdict" style="background:var(--background-fill-secondary);'
    'border:1px solid var(--border-color-primary);">'
    '<div class="vt" style="color:var(--body-text-color-subdued);">Waiting for a photo</div>'
    '<div class="vv" style="font-size:26px;color:var(--body-text-color-subdued);">Not started</div>'
    '<div class="vs" style="color:var(--body-text-color-subdued);">'
    'Upload a crab belly photo, then press Analyse</div></div>'
)


DECO = """
<div class="ocean-deco">
  <div class="bubble" style="left:3%;width:16px;height:16px;animation-duration:16s;animation-delay:0s"></div>
  <div class="bubble" style="left:7%;width:9px;height:9px;animation-duration:12s;animation-delay:3s"></div>
  <div class="bubble" style="left:11%;width:22px;height:22px;animation-duration:20s;animation-delay:6s"></div>
  <div class="bubble" style="left:5%;width:12px;height:12px;animation-duration:18s;animation-delay:9s"></div>
  <div class="bubble" style="left:14%;width:7px;height:7px;animation-duration:10s;animation-delay:1.5s"></div>
  <div class="bubble" style="left:2%;width:26px;height:26px;animation-duration:24s;animation-delay:12s"></div>
  <div class="bubble" style="left:9%;width:11px;height:11px;animation-duration:14s;animation-delay:16s"></div>

  <div class="bubble" style="left:93%;width:18px;height:18px;animation-duration:17s;animation-delay:2s"></div>
  <div class="bubble" style="left:88%;width:10px;height:10px;animation-duration:13s;animation-delay:5s"></div>
  <div class="bubble" style="left:96%;width:24px;height:24px;animation-duration:22s;animation-delay:8s"></div>
  <div class="bubble" style="left:90%;width:7px;height:7px;animation-duration:11s;animation-delay:11s"></div>
  <div class="bubble" style="left:85%;width:14px;height:14px;animation-duration:19s;animation-delay:14s"></div>
  <div class="bubble" style="left:98%;width:9px;height:9px;animation-duration:15s;animation-delay:7s"></div>

  <svg class="coral" style="left:-40px;width:250px;height:210px" viewBox="0 0 250 210">
    <g fill="none" stroke="rgba(255,140,120,0.8)" stroke-width="13" stroke-linecap="round">
      <path d="M70,210 C70,168 58,138 70,104"/>
      <path d="M70,140 C46,124 34,100 32,74"/>
      <path d="M70,122 C92,110 106,88 108,64"/>
      <path d="M70,166 C98,158 120,140 128,116"/>
    </g>
    <g fill="none" stroke="rgba(255,175,120,0.75)" stroke-width="9" stroke-linecap="round">
      <path d="M160,210 C160,180 150,160 156,138"/>
      <path d="M157,170 C138,158 130,140 130,122"/>
      <path d="M157,152 C176,142 186,126 188,108"/>
    </g>
  </svg>

  <svg class="coral" style="right:-40px;width:270px;height:220px;animation-delay:1.6s" viewBox="0 0 270 220">
    <g fill="none" stroke="rgba(255,120,150,0.75)" stroke-width="12" stroke-linecap="round">
      <path d="M200,220 C200,180 212,150 200,116"/>
      <path d="M201,152 C224,138 236,116 238,92"/>
      <path d="M201,134 C178,122 166,102 164,78"/>
      <path d="M200,178 C172,170 152,152 144,130"/>
    </g>
    <g fill="none" stroke="rgba(255,190,120,0.7)" stroke-width="8" stroke-linecap="round">
      <path d="M96,220 C96,192 104,172 98,150"/>
      <path d="M97,182 C114,172 122,156 124,140"/>
      <path d="M97,166 C80,156 72,140 70,124"/>
    </g>
  </svg>
</div>
"""


def lights(state):
    """state: 'off' / 'king'（綠燈亮）/ 'true'（紅燈亮）"""
    red = "lamp lamp-red-on" if state == "true" else "lamp lamp-red-off"
    green = "lamp lamp-green-on" if state == "king" else "lamp lamp-green-off"
    return (
        '<div class="lamp-wrap">'
        f'<div><div class="{red}"></div><div class="lamp-label">Not King Crab</div></div>'
        f'<div><div class="{green}"></div><div class="lamp-label">King Crab</div></div>'
        "</div>"
    )


LIGHTS_OFF = lights("off")


def card(rgb, label, value, sub, extra=""):
    extra_html = (
        f'<div style="margin-top:14px;padding-top:10px;'
        f'border-top:1px solid rgba({rgb},0.35);font-size:22px;font-weight:700;'
        f'color:var(--body-text-color);">{extra}</div>'
    ) if extra else ""
    return (
        f'<div id="verdict" style="background:rgba({rgb},0.14);'
        f'border:1px solid rgba({rgb},0.45);">'
        f'<div class="vt" style="color:rgb({rgb});">{label}</div>'
        f'<div class="vv" style="color:rgb({rgb});">{value}</div>'
        f'<div class="vs" style="color:var(--body-text-color);opacity:.85;">{sub}</div>'
        f'{extra_html}'
        "</div>"
    )


def get_model():
    if _state["model"] is None:
        _state["model"] = load_model(MODEL_PATH)
    return _state["model"]


def get_pose_model():
    """姿態模型（畫 coxa 點、數對數）；載入失敗就回傳 None，唔影響分類判斷。"""
    if _state["pose"] is None:
        try:
            if POSE_PATH.is_file():
                _state["pose"] = load_pose_model(str(POSE_PATH))
            else:
                _state["pose"] = False
        except Exception:
            _state["pose"] = False
    return _state["pose"] or None


def run(image_input, threshold, margin, source="upload"):
    """Gradio 會傳 numpy（RGB）入嚟：上載相片同 webcam 串流都係。"""
    import time as _t
    _t0 = _t.perf_counter()
    if image_input is None:
        return PLACEHOLDER, LIGHTS_OFF, None, "", None, None

    try:
        model = get_model()
        img = image_input
        if not isinstance(img, np.ndarray):
            raise PredictError("Unsupported image format. Please upload again.", 5)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        pairs = predict_probs(model, bgr)
        info = decide(pairs, float(threshold), float(margin))
        view = draw_result(bgr, info)

        # 同時用姿態模型畫 coxa 點同數對數（純顯示；最終判斷仍然係分類模型）
        coxa_visible, coxa_txt = None, ""
        pose_rgb = None
        pose_model = get_pose_model()
        if pose_model is not None:
            try:
                pts = detect_pose(pose_model, bgr)
                coxa_visible, per_pair = count_pairs(pts)
                view = draw_pose(view, pts, coxa_visible, per_pair)
                pose_view = draw_pose(bgr, pts, coxa_visible, per_pair,
                                      title=f"Pose: coxa {coxa_visible}/5 pairs")
                pose_rgb = cv2.cvtColor(pose_view, cv2.COLOR_BGR2RGB)
                coxa_txt = f"coxa (pose model): {coxa_visible} / 5 pairs visible"
            except Exception:
                coxa_txt = "coxa (pose model): not detected"

        out_rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    except PredictError as exc:
        msg = str(exc)
        if exc.code == 4:
            msg += " (no model yet: run train_cls.py)"
        return (card("239,68,68", "Error", "⚠️", msg), LIGHTS_OFF, None, msg, None, None)
    except Exception:
        return (card("239,68,68", "Error", "⚠️", "Check the terminal"), LIGHTS_OFF, None,
                "```\n" + traceback.format_exc() + "\n```", None, None)

    p1, p2 = info["p1"], info["p2"]
    low = " (low confidence)" if not info["confident"] else ""
    coxa_line = ""
    if coxa_visible is not None:
        expect = 4 if info["result"] == "king_crab" else 5
        flag = "" if coxa_visible == expect else "  ⚠️ disagrees with classification"
        coxa_line = f"Pose estimate: coxa {coxa_visible} / 5 pairs{flag}"
    if info["result"] == "king_crab":
        html = card("16,163,111", "RESULT", "King Crab", f"Confidence {p1 * 100:.1f}%{low}", coxa_line)
        tip = "**Keep it** — send to packing."
    else:
        html = card("59,130,246", "RESULT", "Not King Crab", f"Confidence {p1 * 100:.1f}%{low}", coxa_line)
        tip = "**Return to sea** — not a king crab."
    lamp = lights("king" if info["result"] == "king_crab" else "true")

    if not info["confident"]:
        tip += "\n\n⚠️ Low confidence — try another angle or better light."

    explain = (f"{tip}\n\n"
               f"<span style='font-size:12px;color:var(--body-text-color-subdued);'>"
               f"Final call: classifier ({info['top1']} {p1 * 100:.1f}% ／ {info['top2']} {p2 * 100:.1f}%）"
               + (f"<br>{coxa_txt}" if coxa_txt else "")
               + "</span>")

    add_log(source, info)
    print(f"[run] {info['result']} in {_t.perf_counter() - _t0:.1f}s", flush=True)
    return html, lamp, {n: pr for n, pr in pairs}, explain, out_rgb, pose_rgb


def run_cam(image_input, threshold, margin, active_tab="Live Camera"):
    # 只喺 Live Camera 分頁開住嗰陣先更新結果；
    # 唔係嘅話，鏡頭串流會不斷覆蓋 Upload Photo 嘅分析結果（例如將人／房判成 true_crab）
    if active_tab != "Live Camera":
        return [gr.skip()] * 6
    return run(image_input, threshold, margin, source="camera")


def on_tab_select(evt: gr.SelectData):
    return evt.value


def reset():
    return PLACEHOLDER, LIGHTS_OFF, None, "", None, None


# ---------------- Sex Checker（性別判斷分頁） ----------------
def sex_lights(state):
    """state: 'off' / 'male'（綠燈）/ 'not_male'（紅燈）"""
    red = "lamp lamp-red-on" if state == "not_male" else "lamp lamp-red-off"
    green = "lamp lamp-green-on" if state == "male" else "lamp lamp-green-off"
    return (
        '<div class="lamp-wrap">'
        f'<div><div class="{red}"></div><div class="lamp-label">Not male · Return</div></div>'
        f'<div><div class="{green}"></div><div class="lamp-label">Male · OK</div></div>'
        "</div>"
    )


SEX_LIGHTS_OFF = sex_lights("off")


def get_sex_model():
    """性別分類模型；載入失敗就回傳 None，唔影響物種判斷。"""
    if _state["sex"] is None:
        try:
            if SEX_PATH.is_file():
                _state["sex"] = sexpred.load_model(str(SEX_PATH))
            else:
                _state["sex"] = False
        except Exception:
            _state["sex"] = False
    return _state["sex"] or None


def run_sex(image_input, threshold, source="upload"):
    """性別判斷：P(male) ≥ threshold → male（OK）；否則 not_male（放回）。"""
    if image_input is None:
        return PLACEHOLDER, SEX_LIGHTS_OFF, None, "", None
    model = get_sex_model()
    if model is None:
        return (card("239,68,68", "Error", "⚠️", "best_sex.pt not found on server"),
                SEX_LIGHTS_OFF, None, "", None)
    try:
        img = image_input
        if not isinstance(img, np.ndarray):
            raise sexpred.PredictError("Unsupported image format.", 5)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        pairs = sexpred.predict_probs(model, bgr)
        info = sexpred.decide(pairs, float(threshold))
        view = sexpred.draw_result(bgr, info)
        out_rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    except sexpred.PredictError as exc:
        return (card("239,68,68", "Error", "⚠️", str(exc)), SEX_LIGHTS_OFF, None,
                str(exc), None)
    except Exception:
        return (card("239,68,68", "Error", "⚠️", "Check the terminal"),
                SEX_LIGHTS_OFF, None, "```\n" + traceback.format_exc() + "\n```", None)

    if info["result"] == "male":
        html = card("16,163,111", "RESULT", "Male — OK",
                    f"Confidence {info['p_male'] * 100:.1f}%")
        tip = "**OK to keep** — legal male."
    else:
        low = "" if info["confident"] else " (low confidence)"
        html = card("239,68,68", "RESULT", "Not male — Return",
                    f"P(male) {info['p_male'] * 100:.1f}%{low}")
        tip = "**Return to sea** — not a male."
    lamp = sex_lights(info["result"])
    explain = (f"{tip}\n\n"
               f"<span style='font-size:12px;color:var(--body-text-color-subdued);'>"
               f"male {info['p_male'] * 100:.1f}%　/　not_male {info['p_not_male'] * 100:.1f}%"
               f"<br>{info['reason']}</span>")
    _LOG.append([datetime.now().strftime("%H:%M:%S"), source + " (sex)", info["result"],
                 f"{info['p_male'] * 100:.1f}%",
                 f"not_male {info['p_not_male'] * 100:.1f}%",
                 "是" if info["confident"] else "否"])
    if len(_LOG) > _MAX_LOG:
        del _LOG[0:len(_LOG) - _MAX_LOG]
    return html, lamp, {n: p for n, p in pairs}, explain, out_rgb


def run_sex_cam(image_input, threshold, active_tab="Live Camera"):
    # 只喺 Sex Checker 嘅 Live Camera 分頁開住嗰陣先更新，避免串流覆蓋上載相片結果
    if active_tab != "Live Camera":
        return [gr.skip()] * 5
    return run_sex(image_input, threshold, source="camera")


def reset_sex():
    return PLACEHOLDER, SEX_LIGHTS_OFF, None, "", None


with gr.Blocks(title="King Crab Vision Classifier") as demo:
    gr.HTML(DECO)
    gr.HTML(HEADER)
    gr.HTML(STEPS)

    with gr.Tabs():
        # ---------- 分頁 1：物種（帝王蟹／非帝王蟹）＋ coxa 關鍵點 ----------
        with gr.Tab("King Crab Species & Coxa"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    tab_state = gr.State("Upload Photo")
                    with gr.Tabs() as tabs:
                        with gr.Tab("Upload Photo"):
                            image_up = gr.Image(type="numpy", sources=["upload"],
                                                height=300, label=None)
                        with gr.Tab("Live Camera"):
                            image_cam = gr.Image(type="numpy", sources=["webcam"],
                                                 streaming=True, height=300, label=None)
                            gr.Markdown(
                                "<span style='font-size:12px;color:var(--body-text-color-subdued);'>"
                                "Click the camera icon to start continuous scanning — results update only while this tab is open. "
                                "Switch to Upload Photo to analyse a still photo (camera frames will no longer overwrite it)."
                                "</span>")
                    with gr.Row():
                        btn = gr.Button("Analyse", variant="primary", size="lg", scale=3)
                        clear = gr.Button("Clear", size="lg", scale=1)

                with gr.Column(scale=1):
                    lamps = gr.HTML(LIGHTS_OFF)
                    verdict = gr.HTML(PLACEHOLDER)
                    bars = gr.Label(num_top_classes=2, label="Model probabilities")
                    explain = gr.Markdown("")
                    pose_img = gr.Image(label="Pose: coxa keypoints", interactive=False, height=380)

            with gr.Accordion("Advanced settings (normally no need to change)", open=False):
                gr.Markdown("The higher the number, the more cautious: a low-confidence result is flagged instead of guessed.")
                th = gr.Slider(0.50, 0.99, value=0.75, step=0.01, label="Confidence threshold")
                mg = gr.Slider(0.00, 0.50, value=0.15, step=0.01, label="Min. gap between top-1 and top-2")

            with gr.Accordion("Model analysis image", open=False):
                image_out = gr.Image(label="Annotated image", interactive=False)

            tabs.select(fn=on_tab_select, inputs=None, outputs=tab_state)
            btn.click(fn=run, inputs=[image_up, th, mg],
                      outputs=[verdict, lamps, bars, explain, image_out, pose_img])
            image_up.change(fn=run, inputs=[image_up, th, mg],
                            outputs=[verdict, lamps, bars, explain, image_out, pose_img])
            image_cam.stream(fn=run_cam, inputs=[image_cam, th, mg, tab_state],
                             outputs=[verdict, lamps, bars, explain, image_out, pose_img],
                             stream_every=0.8, show_progress=False)
            clear.click(fn=reset, outputs=[verdict, lamps, bars, explain, image_out, pose_img])

        # ---------- 分頁 2：Sex Checker（性別判斷） ----------
        with gr.Tab("Sex Checker (Male / Not male)"):
            gr.Markdown(
                "<span style='font-size:13px;color:var(--body-text-color-subdued);'>"
                "Photograph the crab's <strong>belly (ventral side)</strong> — "
                "is it <strong>MALE</strong> (OK to keep) or not (return to sea)?</span>")
            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    sex_tab_state = gr.State("Upload Photo")
                    with gr.Tabs() as sex_tabs:
                        with gr.Tab("Upload Photo"):
                            sex_up = gr.Image(type="numpy", sources=["upload"],
                                              height=300, label=None)
                        with gr.Tab("Live Camera"):
                            sex_cam = gr.Image(type="numpy", sources=["webcam"],
                                               streaming=True, height=300, label=None)
                            gr.Markdown(
                                "<span style='font-size:12px;color:var(--body-text-color-subdued);'>"
                                "Click the camera icon to start continuous scanning — results update only while this tab is open.</span>")
                    with gr.Row():
                        sex_btn = gr.Button("Analyse", variant="primary", size="lg", scale=3)
                        sex_clear = gr.Button("Clear", size="lg", scale=1)

                with gr.Column(scale=1):
                    sex_lamps = gr.HTML(SEX_LIGHTS_OFF)
                    sex_verdict = gr.HTML(PLACEHOLDER)
                    sex_bars = gr.Label(num_top_classes=2, label="Model probabilities")
                    sex_explain = gr.Markdown("")
                    sex_out = gr.Image(label="Annotated image", interactive=False)

            with gr.Accordion("Advanced settings (normally no need to change)", open=False):
                gr.Markdown("P(male) must be at least this value to say MALE (OK); otherwise NOT MALE (return).")
                sex_th = gr.Slider(0.50, 0.99, value=0.75, step=0.01, label="P(male) threshold")

            sex_tabs.select(fn=on_tab_select, inputs=None, outputs=sex_tab_state)
            sex_btn.click(fn=run_sex, inputs=[sex_up, sex_th],
                          outputs=[sex_verdict, sex_lamps, sex_bars, sex_explain, sex_out])
            sex_up.change(fn=run_sex, inputs=[sex_up, sex_th],
                          outputs=[sex_verdict, sex_lamps, sex_bars, sex_explain, sex_out])
            sex_cam.stream(fn=run_sex_cam, inputs=[sex_cam, sex_th, sex_tab_state],
                           outputs=[sex_verdict, sex_lamps, sex_bars, sex_explain, sex_out],
                           stream_every=0.8, show_progress=False)
            sex_clear.click(fn=reset_sex,
                            outputs=[sex_verdict, sex_lamps, sex_bars, sex_explain, sex_out])

        # ---------- 分頁 3：分數與紀錄 ----------
        with gr.Tab("Scores & Log"):
            gr.Markdown(load_metrics_md())
            sex_md = load_sex_metrics_md()
            if sex_md:
                gr.Markdown(sex_md)
            with gr.Row():
                gr.Markdown("### Prediction log (latest 200)")
                refresh = gr.Button("Refresh", size="sm", scale=0)
            log_table = gr.Dataframe(
                headers=["Time", "Source", "Result", "Confidence", "Runner-up", "Confident"],
                value=[], interactive=False, wrap=True)
            with gr.Row():
                if (REPORT_DIR / "cls_confusion_matrix.png").exists():
                    gr.Image(str(REPORT_DIR / "cls_confusion_matrix.png"),
                             label="Classifier confusion matrix", interactive=False)
                if (REPORT_DIR / "pose_confusion_matrix.png").exists():
                    gr.Image(str(REPORT_DIR / "pose_confusion_matrix.png"),
                             label="Pose confusion matrix", interactive=False)
                if (REPORT_DIR / "sex_confusion_matrix.png").exists():
                    gr.Image(str(REPORT_DIR / "sex_confusion_matrix.png"),
                             label="Sex checker confusion matrix", interactive=False)
            refresh.click(fn=show_log, outputs=log_table)

    gr.HTML(
        '<div style="text-align:center;font-size:12px;'
        'color:var(--body-text-color-subdued);margin-top:14px;">'
        "Ventral (belly) views only; dorsal, blurry or too-far photos are flagged. "
        "This tool is for reference only and cannot replace an expert.</div>"
    )

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="King Crab Vision Classifier")
    ap.add_argument("--share", action="store_true", help="create a public share link")
    ap.add_argument("--lan", action="store_true", help="allow devices on the same Wi-Fi")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    args = ap.parse_args()

    # 唔喺啟動時同步載入模型：即刻開好 web server（避免 Render 冷啟動期間出現 502），
    # 再由背景執行緒預熱模型；第一個 request 會等模型載入完成。
    def _warm_models():
        import time as _t
        _t0 = _t.perf_counter()
        try:
            if MODEL_PATH.exists():
                import numpy as _np
                _m = get_model()
                predict_probs(_m, _np.zeros((224, 224, 3), dtype=_np.uint8))
                print(f"[Ready] Classifier preloaded in {(_t.perf_counter() - _t0):.1f} s", flush=True)
        except Exception as _e:
            print(f"[Warning] Classifier warmup failed: {_e}", flush=True)
        try:
            if get_pose_model() is not None:
                print("[Ready] Pose model (coxa keypoints) loaded", flush=True)
            else:
                print("[Info] best_pose.pt not found — coxa points will not be drawn", flush=True)
        except Exception as _e:
            print(f"[Warning] Pose model failed to load: {_e}", flush=True)

    # 性別模型（Sex Checker 分頁）唔喺啟動時預載：慳記憶體，第一次入 Sex 分頁先用時才載入
    print("[Info] Sex model loads on first use (lazy)", flush=True)

    import threading as _th
    _th.Thread(target=_warm_models, daemon=True).start()

    on_cloud = bool(os.environ.get("SPACE_ID") or os.environ.get("RENDER") or os.environ.get("PORT"))
    kwargs = {"server_port": args.port, "inbrowser": (not args.share and not on_cloud),
              "css": CSS, "theme": gr.themes.Soft()}
    if args.share:
        kwargs["share"] = True
    if args.lan or on_cloud:
        kwargs["server_name"] = "0.0.0.0"

    # 一次只處理一個 request，避免連續上載排隊越排越長
    try:
        demo.queue(default_concurrency_limit=1, max_size=4)
    except TypeError:
        demo.queue(concurrency_count=1)
    demo.launch(**kwargs)
