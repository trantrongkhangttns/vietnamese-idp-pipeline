"""
app/pipeline_v4.py — Pipeline suy luận P1' (mặc định) và tùy chọn P3 (LayoutLMv3) cho FastAPI.
Không phụ thuộc mmocr/mmcv. Tương thích Linux/Docker qua biến môi trường và tempfile.gettempdir().
"""
import os
import re
import tempfile
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor

CLASS_NAMES = {0: "SELLER", 1: "ADDRESS", 2: "TIMESTAMP", 3: "TOTAL_COST"}
DATE_RE = re.compile(
    r'(\d{4}[/\-]\d{1,2}[/\-]\d{1,2}|\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{1,2}\s*thg\s*\d{1,2}[, .\-]*\d{4})',
    re.I,
)

YOLO_WEIGHTS_PATH = os.getenv("YOLO_WEIGHTS_PATH", "runs_v2/v2_v26n_s0/weights/best.pt")
VIETOCR_CONFIG_PATH = os.getenv("VIETOCR_CONFIG_PATH", "vietocr_vgg_transformer.yml")
LAYOUTLMV3_MODEL_PATH = os.getenv("LAYOUTLMV3_MODEL_PATH", "best_model")
DEFAULT_MODE = os.getenv("PIPELINE_MODE", "p1_prime").lower()
DEFAULT_CONF = float(os.getenv("YOLO_CONF", "0.5"))

_device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
_active_mode: str = DEFAULT_MODE
_yolo_model = None
_vietocr = None
_processor = None
_layout_model = None
_id2label = None


def get_active_mode() -> str:
    return _active_mode


def _ensure_layoutlmv3():
    global _processor, _layout_model, _id2label
    if _layout_model is None:
        from transformers import AutoProcessor, LayoutLMv3ForTokenClassification

        model_dir = LAYOUTLMV3_MODEL_PATH
        if not os.path.exists(model_dir) and os.path.exists("layoutlmv3_v4_best_model"):
            model_dir = "layoutlmv3_v4_best_model"
        _processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
        _layout_model = LayoutLMv3ForTokenClassification.from_pretrained(model_dir).to(_device)
        _layout_model.eval()
        _id2label = _layout_model.config.id2label


def load_models(device: Optional[str] = None, mode: Optional[str] = None):
    """Nạp YOLO26n và Base VietOCR; chỉ nạp LayoutLMv3 nếu mode='p3'."""
    global _device, _active_mode, _yolo_model, _vietocr
    if device is not None:
        _device = device
    if mode is not None:
        _active_mode = mode.lower()

    yolo_path = os.getenv("YOLO_WEIGHTS_PATH", YOLO_WEIGHTS_PATH)
    _yolo_model = YOLO(yolo_path)

    cfg_path = os.getenv("VIETOCR_CONFIG_PATH", VIETOCR_CONFIG_PATH)
    if os.path.exists(cfg_path):
        ocr_cfg = Cfg.load_config_from_file(cfg_path)
    else:
        ocr_cfg = Cfg.load_config_from_name("vgg_transformer")

    cached_pth = os.path.join(tempfile.gettempdir(), "vgg_transformer.pth")
    if os.path.exists(cached_pth):
        ocr_cfg["weights"] = cached_pth
    ocr_cfg["device"] = _device
    _vietocr = Predictor(ocr_cfg)

    if _active_mode == "p3":
        _ensure_layoutlmv3()


def clean_total_cost(cost_str: Optional[str]) -> Optional[str]:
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


def clean_timestamp(time_str: Optional[str]) -> Optional[str]:
    if not time_str or time_str == "Không tìm thấy":
        return None
    m = DATE_RE.search(str(time_str))
    return m.group().strip() if m else time_str


def postprocess_p1_prime(yolo_found: dict) -> dict:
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
    return out


def postprocess_layoutlmv3(lm_raw: dict, yolo_found: dict) -> dict:
    result = dict(lm_raw)

    cost_candidate = clean_total_cost(result["TOTAL_COST"])
    if not cost_candidate and yolo_found.get("TOTAL_COST"):
        yolo_cost_text = " ".join(t for _, _, t in sorted(yolo_found["TOTAL_COST"]))
        cost_candidate = clean_total_cost(yolo_cost_text)
    if cost_candidate:
        result["TOTAL_COST"] = cost_candidate

    time_candidate = clean_timestamp(result["TIMESTAMP"])
    if (not time_candidate or time_candidate == result["TIMESTAMP"]) and yolo_found.get("TIMESTAMP"):
        yolo_time_text = max(yolo_found["TIMESTAMP"], key=lambda x: x[1])[2]
        m_yolo = clean_timestamp(yolo_time_text)
        if m_yolo and m_yolo != yolo_time_text:
            time_candidate = m_yolo
        elif not time_candidate or time_candidate == "Không tìm thấy":
            time_candidate = m_yolo if m_yolo else yolo_time_text
    if time_candidate:
        result["TIMESTAMP"] = time_candidate

    if result["SELLER"] == "Không tìm thấy" and yolo_found.get("SELLER"):
        result["SELLER"] = max(yolo_found["SELLER"], key=lambda x: x[1])[2]
    if result["ADDRESS"] == "Không tìm thấy" and yolo_found.get("ADDRESS"):
        result["ADDRESS"] = " ".join(t for _, _, t in sorted(yolo_found["ADDRESS"]))
    return result


def process_receipt_array(img_cv: np.ndarray, conf: Optional[float] = None, mode: Optional[str] = None) -> dict:
    """Nhận ảnh BGR (np.ndarray), trả về dict 4 trường (None nếu không tìm thấy)."""
    if _yolo_model is None or _vietocr is None:
        raise RuntimeError("Model chưa được nạp — gọi load_models() trước.")

    run_mode = (mode or _active_mode).lower()
    use_p3 = run_mode == "p3"
    if use_p3:
        _ensure_layoutlmv3()

    conf_val = DEFAULT_CONF if conf is None else float(conf)
    h, w = img_cv.shape[:2]
    yolo_res = _yolo_model(img_cv, conf=conf_val, verbose=False)[0]

    raw_boxes = []
    for b in yolo_res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        x1, y1, x2, y2 = max(0, x1 - 2), max(0, y1 - 2), min(w, x2 + 2), min(h, y2 + 2)
        cls_id = int(b.cls[0]) if hasattr(b, "cls") and len(b.cls) > 0 else 0
        box_conf = float(b.conf[0]) if hasattr(b, "conf") and len(b.conf) > 0 else conf_val
        raw_boxes.append({"box": [x1, y1, x2, y2], "cls": cls_id, "conf": box_conf})

    raw_boxes = sorted(raw_boxes, key=lambda item: (item["box"][1], item["box"][0]))

    yolo_found = {f: [] for f in CLASS_NAMES.values()}
    words_list, boxes_1000 = [], []
    for item in raw_boxes:
        b = item["box"]
        crop = img_cv[b[1]:b[3], b[0]:b[2]]
        if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
            continue
        pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        text = _vietocr.predict(pil_crop).strip()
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

    if use_p3:
        if not words_list:
            lm_raw = {f: "Không tìm thấy" for f in CLASS_NAMES.values()}
        else:
            pil_img = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
            enc = _processor(
                pil_img, words_list, boxes=boxes_1000,
                return_tensors="pt", truncation=True, padding="max_length", max_length=512,
            )
            word_ids = enc.word_ids(batch_index=0)
            enc = {k: v.to(_device) for k, v in enc.items()}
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
        raw_out = postprocess_layoutlmv3(lm_raw, yolo_found)
    else:
        raw_out = postprocess_p1_prime(yolo_found)

    return {
        k: (None if not raw_out.get(k) or raw_out[k] == "Không tìm thấy" else raw_out[k])
        for k in ("SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST")
    }
