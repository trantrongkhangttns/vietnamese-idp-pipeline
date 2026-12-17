"""
Bản sao predict_v4_pipeline.py (không sửa bản gốc) phục vụ Việc 3:
- Hỗ trợ 2 công tắc môi trường:
    USE_HEURISTICS    ("1" / "0", mặc định "1")
    USE_YOLO_FALLBACK ("1" / "0", mặc định "1")
  và công tắc USE_LAYOUTLMV3 ("1" / "0", mặc định "1"; "0" tương ứng P1').
- Mặc định dùng Base VietOCR (USE_FINETUNED_VIETOCR=False) và
  detector YOLO26n mới: runs_v2/v2_v26n_s0/weights/best.pt.
"""
import os
import re
import cv2
import torch
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor
from transformers import AutoProcessor, LayoutLMv3ForTokenClassification

# ================= 1. CẤU HÌNH ĐƯỜNG DẪN & CÔNG TẮC =================
POSSIBLE_MODEL_PATHS = [
    "best_model",
    r"C:\Users\Tran Khang\Desktop\best_model",
    r"C:\Users\Tran Khang\Downloads\best_model",
    "layoutlmv3_v4_best_model",
]

MODEL_PATH = "best_model"
for p in POSSIBLE_MODEL_PATHS:
    if os.path.exists(p):
        MODEL_PATH = p
        break

YOLO_WEIGHTS = os.getenv("YOLO_WEIGHTS", "runs_v2/v2_v26n_s0/weights/best.pt")
USE_FINETUNED_VIETOCR = False
VIETOCR_WEIGHTS = None

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = {0: "SELLER", 1: "ADDRESS", 2: "TIMESTAMP", 3: "TOTAL_COST"}
DATE_RE = re.compile(
    r'(\d{4}[/\-]\d{1,2}[/\-]\d{1,2}|\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{1,2}\s*thg\s*\d{1,2}[, .\-]*\d{4})',
    re.I,
)

# ================= 2. NẠP CÁC MÔ HÌNH (LAZY / EXPLICIT) =================
yolo_model = None
vietocr = None
processor = None
layout_model = None
id2label = None


def init_models(yolo_weights=None):
    global yolo_model, vietocr, processor, layout_model, id2label
    w_path = yolo_weights or YOLO_WEIGHTS
    if yolo_model is None or yolo_weights is not None:
        yolo_model = YOLO(w_path)
    if vietocr is None:
        ocr_cfg = Cfg.load_config_from_name("vgg_transformer")
        ocr_cfg["device"] = DEVICE
        vietocr = Predictor(ocr_cfg)
    if processor is None or layout_model is None:
        processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
        layout_model = LayoutLMv3ForTokenClassification.from_pretrained(MODEL_PATH).to(DEVICE)
        layout_model.eval()
        id2label = layout_model.config.id2label


def clean_total_cost(cost_str):
    if not cost_str or cost_str == "Không tìm thấy":
        return None
    t = str(cost_str).replace("O", "0").replace("o", "0")
    toks = []
    for m in re.finditer(r"\d{1,3}(?:[.,\s]\d{2,3})+|\d{4,}", t):
        tok = m.group().strip()
        if re.search(r'[.,\s]\d{2}$', tok):
            tok += "0"
        val = int(re.sub(r"\D", "", tok))
        if 1000 <= val <= 99_999_999:
            toks.append((val, tok))
    return max(toks, key=lambda x: x[0])[1] if toks else None


def clean_timestamp(time_str):
    if not time_str or time_str == "Không tìm thấy":
        return None
    m = DATE_RE.search(str(time_str))
    return m.group().strip() if m else time_str


def postprocess_p1_prime(yolo_found):
    """Cấu hình (a) P1': luật + regex theo nhãn YOLO (theo app/pipeline_v1.py), không dùng LayoutLMv3."""
    MERGE = {"ADDRESS", "TOTAL_COST"}
    out = {}
    for f in CLASS_NAMES.values():
        items = yolo_found.get(f, [])
        if not items:
            out[f] = "Không tìm thấy"
        elif f in MERGE:
            out[f] = " ".join(t for _, _, t in sorted(items))
        else:
            out[f] = max(items, key=lambda x: x[1])[2]
    if out["TOTAL_COST"] != "Không tìm thấy":
        c = clean_total_cost(out["TOTAL_COST"])
        out["TOTAL_COST"] = c if c else "Không tìm thấy"
    if out["TIMESTAMP"] != "Không tìm thấy":
        m = DATE_RE.search(out["TIMESTAMP"])
        out["TIMESTAMP"] = m.group().strip() if m else out["TIMESTAMP"]
    return out, {"fallback_triggered": {}, "fallback_changed": {}, "any_triggered": False, "any_changed": False}


def postprocess_layoutlmv3(lm_raw, yolo_found, use_heuristics=True, use_yolo_fallback=True):
    """Áp dụng công tắc USE_HEURISTICS và USE_YOLO_FALLBACK lên đầu ra thô của LayoutLMv3."""
    result = dict(lm_raw)
    fb_trig = {"SELLER": False, "ADDRESS": False, "TIMESTAMP": False, "TOTAL_COST": False}
    fb_chg = {"SELLER": False, "ADDRESS": False, "TIMESTAMP": False, "TOTAL_COST": False}

    if not use_heuristics and not use_yolo_fallback:
        return result, {
            "fallback_triggered": fb_trig, "fallback_changed": fb_chg,
            "any_triggered": False, "any_changed": False,
        }

    # 1. TOTAL_COST
    if use_heuristics:
        cost_candidate = clean_total_cost(result["TOTAL_COST"])
    else:
        cost_candidate = result["TOTAL_COST"] if result["TOTAL_COST"] != "Không tìm thấy" else None

    if not cost_candidate and use_yolo_fallback and yolo_found.get("TOTAL_COST"):
        fb_trig["TOTAL_COST"] = True
        yolo_cost_text = " ".join(t for _, _, t in sorted(yolo_found["TOTAL_COST"]))
        cand = clean_total_cost(yolo_cost_text) if use_heuristics else yolo_cost_text
        if cand:
            cost_candidate = cand
            fb_chg["TOTAL_COST"] = True

    if cost_candidate:
        result["TOTAL_COST_RAW"] = result["TOTAL_COST"]
        result["TOTAL_COST"] = cost_candidate

    # 2. TIMESTAMP
    if use_heuristics:
        time_candidate = clean_timestamp(result["TIMESTAMP"])
    else:
        time_candidate = result["TIMESTAMP"] if result["TIMESTAMP"] != "Không tìm thấy" else None

    if use_yolo_fallback and (not time_candidate or time_candidate == result["TIMESTAMP"]) and yolo_found.get("TIMESTAMP"):
        fb_trig["TIMESTAMP"] = True
        prev_ts = time_candidate if time_candidate else result["TIMESTAMP"]
        yolo_time_text = max(yolo_found["TIMESTAMP"], key=lambda x: x[1])[2]
        m_yolo = clean_timestamp(yolo_time_text) if use_heuristics else yolo_time_text
        new_ts = None
        if use_heuristics and m_yolo and m_yolo != yolo_time_text:
            new_ts = m_yolo
        elif not time_candidate or time_candidate == "Không tìm thấy":
            new_ts = m_yolo if m_yolo else yolo_time_text
        if new_ts:
            if new_ts != prev_ts:
                fb_chg["TIMESTAMP"] = True
            time_candidate = new_ts

    if time_candidate:
        result["TIMESTAMP"] = time_candidate

    # 3. SELLER & ADDRESS fallback
    if use_yolo_fallback and result["SELLER"] == "Không tìm thấy" and yolo_found.get("SELLER"):
        fb_trig["SELLER"] = True
        fb_chg["SELLER"] = True
        result["SELLER"] = max(yolo_found["SELLER"], key=lambda x: x[1])[2]

    if use_yolo_fallback and result["ADDRESS"] == "Không tìm thấy" and yolo_found.get("ADDRESS"):
        fb_trig["ADDRESS"] = True
        fb_chg["ADDRESS"] = True
        result["ADDRESS"] = " ".join(t for _, _, t in sorted(yolo_found["ADDRESS"]))

    return result, {
        "fallback_triggered": fb_trig,
        "fallback_changed": fb_chg,
        "any_triggered": any(fb_trig.values()),
        "any_changed": any(fb_chg.values()),
    }


def extract_frontend_and_lm_raw(img_path, conf=0.5, yolo_detector=None):
    """Chạy YOLO + Base VietOCR + LayoutLMv3 thô đúng 1 lần trên ảnh, trả về (yolo_found, lm_raw)."""
    if yolo_model is None or vietocr is None or layout_model is None:
        init_models()
    detector = yolo_detector if yolo_detector is not None else yolo_model
    if isinstance(img_path, str):
        img_cv = cv2.imread(img_path)
        if img_cv is None:
            raise FileNotFoundError(f"Không thể mở file ảnh tại: {img_path}")
        pil_img = Image.open(img_path).convert("RGB")
    else:
        img_cv = img_path
        pil_img = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

    h, w = img_cv.shape[:2]
    yolo_res = detector(img_cv, conf=conf, verbose=False)[0]

    raw_boxes = []
    yolo_found = {f: [] for f in CLASS_NAMES.values()}
    for b in yolo_res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        x1, y1, x2, y2 = max(0, x1 - 2), max(0, y1 - 2), min(w, x2 + 2), min(h, y2 + 2)
        cls_id = int(b.cls[0]) if hasattr(b, "cls") and len(b.cls) > 0 else 0
        conf_val = float(b.conf[0]) if hasattr(b, "conf") and len(b.conf) > 0 else 0.5
        raw_boxes.append({"box": [x1, y1, x2, y2], "cls": cls_id, "conf": conf_val})

    raw_boxes = sorted(raw_boxes, key=lambda b: (b["box"][1], b["box"][0]))

    words_list = []
    boxes_1000 = []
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

        words = text.split()
        total_chars = max(1, len(text))
        cur_x = b[0]
        bw = b[2] - b[0]
        for word in words:
            w_len = int((len(word) / total_chars) * bw)
            x1_norm = max(0, min(1000, int(1000 * (cur_x / w))))
            y1_norm = max(0, min(1000, int(1000 * (b[1] / h))))
            x2_norm = max(0, min(1000, int(1000 * (min(cur_x + w_len, b[2]) / w))))
            y2_norm = max(0, min(1000, int(1000 * (b[3] / h))))
            box_norm = [x1_norm, y1_norm, max(x1_norm + 1, x2_norm), max(y1_norm + 1, y2_norm)]
            cur_x += w_len + int((1 / total_chars) * bw)
            words_list.append(word)
            boxes_1000.append(box_norm)

    if not words_list:
        empty = {f: "Không tìm thấy" for f in CLASS_NAMES.values()}
        return yolo_found, empty

    encoding = processor(
        pil_img,
        words_list,
        boxes=boxes_1000,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=512,
    )
    word_ids = encoding.word_ids(batch_index=0)
    encoding = {k: v.to(DEVICE) for k, v in encoding.items()}
    with torch.no_grad():
        outputs = layout_model(**encoding)
    predictions = outputs.logits.argmax(-1).squeeze().tolist()

    entities = {f: [] for f in CLASS_NAMES.values()}
    word_labels = {}
    for token_idx, word_idx in enumerate(word_ids):
        if word_idx is None:
            continue
        if word_idx not in word_labels:
            pred_id = predictions[token_idx]
            word_labels[word_idx] = id2label.get(pred_id, "O")

    for word_idx, label in word_labels.items():
        if label == "O" or word_idx >= len(words_list):
            continue
        base_label = label.replace("B-", "").replace("I-", "")
        if base_label in entities:
            clean_word = words_list[word_idx].strip()
            if clean_word:
                entities[base_label].append(clean_word)

    lm_raw = {k: (" ".join(entities[k]).strip() or "Không tìm thấy") for k in CLASS_NAMES.values()}
    return yolo_found, lm_raw


def run_pipeline(img_path, output_vis=None, conf=0.5, verbose=False, yolo_detector=None,
                 use_layoutlmv3=None, use_heuristics=None, use_yolo_fallback=None, return_meta=False):
    if use_layoutlmv3 is None:
        use_layoutlmv3 = os.getenv("USE_LAYOUTLMV3", "1") == "1"
    if use_heuristics is None:
        use_heuristics = os.getenv("USE_HEURISTICS", "1") == "1"
    if use_yolo_fallback is None:
        use_yolo_fallback = os.getenv("USE_YOLO_FALLBACK", "1") == "1"

    yolo_found, lm_raw = extract_frontend_and_lm_raw(img_path, conf=conf, yolo_detector=yolo_detector)
    if not use_layoutlmv3:
        res, meta = postprocess_p1_prime(yolo_found)
    else:
        res, meta = postprocess_layoutlmv3(
            lm_raw, yolo_found,
            use_heuristics=use_heuristics,
            use_yolo_fallback=use_yolo_fallback,
        )
    return (res, meta) if return_meta else res
