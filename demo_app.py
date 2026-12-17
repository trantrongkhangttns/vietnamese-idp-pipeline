"""
demo_app.py — Giao diện Gradio demo hệ thống Trích xuất thông tin hóa đơn tiếng Việt.
Chỉ gọi lại logic P1' và P3 từ audit_results/final_v2/predict_v4_ablation.py.
"""
import os
import sys
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor

sys.path.insert(0, os.getcwd())
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from audit_results.final_v2.predict_v4_ablation import (
    CLASS_NAMES,
    MODEL_PATH,
    postprocess_p1_prime,
    postprocess_layoutlmv3,
)

YOLO_WEIGHTS = "runs_v2/v2_v26n_s0/weights/best.pt"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

if not torch.cuda.is_available():
    print(
        "\n[CẢNH BÁO] Không phát hiện GPU CUDA (torch.cuda.is_available() == False). "
        "Ứng dụng vẫn chạy trên CPU nhưng tốc độ trích xuất sẽ chậm hơn.\n",
        flush=True,
    )
else:
    print(f"[INFO] Đang sử dụng GPU: {torch.cuda.get_device_name(0)}", flush=True)

# ================= 1. NẠP MODEL KHỞI ĐỘNG (YOLO + BASE VIETOCR) =================
print(f"[1/2] Đang nạp YOLO ({YOLO_WEIGHTS})...", flush=True)
yolo_model = YOLO(YOLO_WEIGHTS)

print("[2/2] Đang nạp Base VietOCR (vgg_transformer)...", flush=True)
ocr_cfg = Cfg.load_config_from_file("vietocr_vgg_transformer.yml")
cached_pth = os.path.join(os.environ.get("TEMP", ""), "vgg_transformer.pth")
if os.path.exists(cached_pth):
    ocr_cfg["weights"] = cached_pth
ocr_cfg["device"] = DEVICE
vietocr = Predictor(ocr_cfg)

# LayoutLMv3 chỉ nạp khi người dùng chọn P3
_processor = None
_layout_model = None
_id2label = None


def ensure_layoutlmv3():
    global _processor, _layout_model, _id2label
    if _layout_model is None:
        from transformers import AutoProcessor, LayoutLMv3ForTokenClassification

        print(f"[Lazy Load] Đang nạp LayoutLMv3 ({MODEL_PATH})...", flush=True)
        _processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
        _layout_model = LayoutLMv3ForTokenClassification.from_pretrained(MODEL_PATH).to(DEVICE)
        _layout_model.eval()
        _id2label = _layout_model.config.id2label


# Màu vẽ theo từng lớp (RGB): tên quán xanh dương, địa chỉ hồng, ngày giờ xanh lá, tổng tiền đỏ
BOX_COLORS = {
    "SELLER": (30, 120, 255),
    "ADDRESS": (255, 105, 180),
    "TIMESTAMP": (0, 200, 0),
    "TOTAL_COST": (230, 40, 40),
}
VIET_LABELS = {
    "SELLER": "Tên quán",
    "ADDRESS": "Địa chỉ",
    "TIMESTAMP": "Ngày giờ",
    "TOTAL_COST": "Tổng tiền",
}


def sync_gpu():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def draw_annotations(pil_img, raw_boxes):
    vis = pil_img.copy()
    draw = ImageDraw.Draw(vis)
    for item in raw_boxes:
        x1, y1, x2, y2 = item["box"]
        cname = CLASS_NAMES.get(item["cls"], "OTHER")
        color = BOX_COLORS.get(cname, (255, 255, 0))
        for w_i in range(3):
            draw.rectangle([x1 + w_i, y1 + w_i, x2 - w_i, y2 - w_i], outline=color)
        tag = f"{cname} ({item['conf']:.2f})"
        tx, ty = x1 + 2, max(0, y1 - 14)
        draw.rectangle([tx - 2, ty - 1, tx + len(tag) * 6 + 4, ty + 12], fill=color)
        draw.text((tx, ty), tag, fill=(255, 255, 255))
    return vis


def run_demo_inference(img_input, mode_choice, conf_thresh):
    if img_input is None:
        return None, [], {}, []

    if isinstance(img_input, str):
        pil_img = Image.open(img_input).convert("RGB")
        img_rgb = np.array(pil_img)
    else:
        img_rgb = img_input
        pil_img = Image.fromarray(img_rgb).convert("RGB")
    img_cv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w = img_cv.shape[:2]

    use_p3 = "P3" in mode_choice
    if use_p3:
        ensure_layoutlmv3()

    sync_gpu()
    t_total_0 = time.perf_counter()

    # 1. YOLO
    t0 = time.perf_counter()
    yolo_res = yolo_model(img_cv, conf=float(conf_thresh), verbose=False)[0]
    raw_boxes = []
    for b in yolo_res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        x1, y1, x2, y2 = max(0, x1 - 2), max(0, y1 - 2), min(w, x2 + 2), min(h, y2 + 2)
        cls_id = int(b.cls[0]) if hasattr(b, "cls") and len(b.cls) > 0 else 0
        conf_val = float(b.conf[0]) if hasattr(b, "conf") and len(b.conf) > 0 else 0.5
        raw_boxes.append({"box": [x1, y1, x2, y2], "cls": cls_id, "conf": conf_val})
    raw_boxes = sorted(raw_boxes, key=lambda b: (b["box"][1], b["box"][0]))
    sync_gpu()
    dt_yolo = (time.perf_counter() - t0) * 1000.0

    # 2. VietOCR
    t1 = time.perf_counter()
    yolo_found = {f: [] for f in CLASS_NAMES.values()}
    words_list, boxes_1000 = [], []
    for item in raw_boxes:
        b = item["box"]
        crop = img_cv[b[1]:b[3], b[0]:b[2]]
        if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
            continue
        pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        text = vietocr.predict(pil_crop).strip()
        if not text:
            continue
        cname = CLASS_NAMES.get(item["cls"])
        if cname:
            yolo_found[cname].append((b[1], item["conf"], text))
        if use_p3:
            words = text.split()
            total_chars = max(1, len(text))
            cur_x, bw = b[0], b[2] - b[0]
            for word in words:
                w_len = int((len(word) / total_chars) * bw)
                x1n = max(0, min(1000, int(1000 * (cur_x / w))))
                y1n = max(0, min(1000, int(1000 * (b[1] / h))))
                x2n = max(0, min(1000, int(1000 * (min(cur_x + w_len, b[2]) / w))))
                y2n = max(0, min(1000, int(1000 * (b[3] / h))))
                boxes_1000.append([x1n, y1n, max(x1n + 1, x2n), max(y1n + 1, y2n)])
                cur_x += w_len + int((1 / total_chars) * bw)
                words_list.append(word)
    sync_gpu()
    dt_ocr = (time.perf_counter() - t1) * 1000.0

    # 3. LayoutLMv3 (nếu chọn P3)
    dt_lm = 0.0
    lm_raw = None
    if use_p3:
        t2 = time.perf_counter()
        if not words_list:
            lm_raw = {f: "Không tìm thấy" for f in CLASS_NAMES.values()}
        else:
            enc = _processor(
                pil_img, words_list, boxes=boxes_1000,
                return_tensors="pt", truncation=True, padding="max_length", max_length=512,
            )
            word_ids = enc.word_ids(batch_index=0)
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            with torch.no_grad():
                outputs = _layout_model(**enc)
            preds = outputs.logits.argmax(-1).squeeze().tolist()
            entities = {f: [] for f in CLASS_NAMES.values()}
            word_labels = {}
            for tid, wid in enumerate(word_ids):
                if wid is not None and wid not in word_labels:
                    word_labels[wid] = _id2label.get(preds[tid], "O")
            for wid, lbl in word_labels.items():
                if lbl == "O" or wid >= len(words_list):
                    continue
                bl = lbl.replace("B-", "").replace("I-", "")
                if bl in entities:
                    cw = words_list[wid].strip()
                    if cw:
                        entities[bl].append(cw)
            lm_raw = {k: (" ".join(entities[k]).strip() or "Không tìm thấy") for k in CLASS_NAMES.values()}
        sync_gpu()
        dt_lm = (time.perf_counter() - t2) * 1000.0

    # 4. Hậu xử lý (gọi trực tiếp từ predict_v4_ablation)
    t3 = time.perf_counter()
    if use_p3:
        result, _ = postprocess_layoutlmv3(lm_raw, yolo_found, use_heuristics=True, use_yolo_fallback=True)
    else:
        result, _ = postprocess_p1_prime(yolo_found)
    sync_gpu()
    dt_post = (time.perf_counter() - t3) * 1000.0
    dt_total = (time.perf_counter() - t_total_0) * 1000.0

    vis_img = draw_annotations(pil_img, raw_boxes)
    clean_json = {k: result.get(k, "Không tìm thấy") for k in ["SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST"]}
    fields_table = [[VIET_LABELS[k], clean_json[k]] for k in ["SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST"]]
    timing_table = [
        ["YOLO26n", round(dt_yolo, 2)],
        ["Base VietOCR", round(dt_ocr, 2)],
        ["LayoutLMv3", round(dt_lm, 2)],
        ["Hậu xử lý", round(dt_post, 2)],
        ["Tổng cộng", round(dt_total, 2)],
    ]
    return vis_img, fields_table, clean_json, timing_table


# ================= 2. KHỞI ĐỘNG GPU / WARMUP =================
def warmup():
    ex_dir = Path("demo_examples")
    cands = sorted(ex_dir.glob("*.jpg")) if ex_dir.exists() else []
    if cands:
        print(f"[Warmup] Đang chạy thử 1 ảnh ({cands[0].name}) để khởi động...", flush=True)
        _ = run_demo_inference(str(cands[0]), "P1' (luật, đường chính)", 0.5)
        print("[Warmup] Hoàn tất!", flush=True)


# ================= 3. XÂY DỰNG GIAO DIỆN GRADIO =================
def build_ui():
    ex_dir = Path("demo_examples")
    example_files = [[str(p)] for p in sorted(ex_dir.glob("*.jpg"))] if ex_dir.exists() else []

    with gr.Blocks(title="Trích xuất thông tin hóa đơn tiếng Việt") as demo:
        gr.Markdown("# Trích xuất thông tin hóa đơn tiếng Việt")
        gr.Markdown(
            f"**Thiết bị:** `{DEVICE}` | **Detector:** `{YOLO_WEIGHTS}` | **OCR:** `Base VietOCR` "
            "| Màu khung: **Tên quán** (xanh dương), **Địa chỉ** (hồng), **Ngày giờ** (xanh lá), **Tổng tiền** (đỏ)"
        )
        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(type="numpy", label="Tải ảnh hóa đơn")
                mode_in = gr.Radio(
                    choices=["P1' (luật, đường chính)", "P3 (LayoutLMv3)"],
                    value="P1' (luật, đường chính)",
                    label="Chọn cấu hình trích xuất",
                )
                conf_in = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Ngưỡng tin cậy YOLO")
                btn_run = gr.Button("Trích xuất", variant="primary")
                if example_files:
                    gr.Examples(examples=example_files, inputs=[img_in], label="Ảnh ví dụ mẫu (demo_examples/)")
            with gr.Column(scale=1):
                img_out = gr.Image(type="pil", label="Ảnh kết quả phát hiện vùng")
                fields_out = gr.Dataframe(
                    headers=["Trường thông tin", "Giá trị trích xuất"],
                    label="Bảng kết quả 4 trường",
                    interactive=False,
                )
                json_out = gr.JSON(label="Kết quả JSON")
                timing_out = gr.Dataframe(
                    headers=["Bước xử lý", "Thời gian (ms)"],
                    label="Thời gian xử lý từng bước (ms)",
                    interactive=False,
                )

        btn_run.click(
            fn=run_demo_inference,
            inputs=[img_in, mode_in, conf_in],
            outputs=[img_out, fields_out, json_out, timing_out],
        )
    return demo


if __name__ == "__main__":
    warmup()
    app = build_ui()
    app.launch(server_name="127.0.0.1", server_port=7860)
