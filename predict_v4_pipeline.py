import os
import re
import cv2
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor
from transformers import AutoProcessor, LayoutLMv3ForTokenClassification

# ================= 1. CẤU HÌNH ĐƯỜNG DẪN =================
# Ưu tiên các thư mục best_model thường gặp
POSSIBLE_MODEL_PATHS = [
    "best_model",
    r"C:\Users\Tran Khang\Desktop\best_model",
    r"C:\Users\Tran Khang\Downloads\best_model",
    "layoutlmv3_v4_best_model"
]

MODEL_PATH = "best_model"
for p in POSSIBLE_MODEL_PATHS:
    if os.path.exists(p):
        MODEL_PATH = p
        break

YOLO_WEIGHTS = "weights/best_yolo26.pt" if os.path.exists("weights/best_yolo26.pt") else "runs/detect/train-11/weights/best.pt"
# Cấu hình sử dụng Base VietOCR (khuyến nghị vì weights finetuned bị overfit vào hóa đơn VinMart mẫu)
USE_FINETUNED_VIETOCR = False
VIETOCR_WEIGHTS = "weights/vietocr_finetuned.pth" if USE_FINETUNED_VIETOCR else None

# Đường dẫn ảnh test
IMAGE_PATH = r"C:\Users\Tran Khang\Desktop\hoadon1\hoadon1.jpg"
if not os.path.exists(IMAGE_PATH):
    IMAGE_PATH = "evaluation/set_b/hoadon1.jpg"

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print(f"🚀 KHỞI ĐỘNG PIPELINE IDP V4 (YOLO + VIETOCR + LAYOUTLMV3)")
print(f"  • Thiết bị (Device)  : {DEVICE}")
print(f"  • YOLO Detector      : {YOLO_WEIGHTS}")
print(f"  • VietOCR Finetuned  : {VIETOCR_WEIGHTS}")
print(f"  • LayoutLMv3 Model   : {MODEL_PATH}")
print(f"  • Ảnh kiểm thử       : {IMAGE_PATH}")
print("=" * 60)

# ================= 2. NẠP CÁC MÔ HÌNH =================
print("\n[1/3] Đang nạp YOLO và VietOCR...")
yolo_model = YOLO(YOLO_WEIGHTS)

ocr_cfg = Cfg.load_config_from_name('vgg_transformer')
if USE_FINETUNED_VIETOCR and VIETOCR_WEIGHTS and os.path.exists(VIETOCR_WEIGHTS):
    ocr_cfg['weights'] = VIETOCR_WEIGHTS
    print(f"   👉 Sử dụng VietOCR Finetuned ({VIETOCR_WEIGHTS})")
else:
    print("   👉 Sử dụng VietOCR Base Pretrained (Chống overfitting & hallucination)")

ocr_cfg['device'] = DEVICE
vietocr = Predictor(ocr_cfg)

print("[2/3] Đang nạp mô hình LayoutLMv3...")
if not os.path.exists(MODEL_PATH):
    print(f"⚠️ Cảnh báo: Chưa tìm thấy thư mục '{MODEL_PATH}'.")
    print(f"👉 Vui lòng giải nén hoặc đặt thư mục 'best_model' vào cùng thư mục với script này!")

processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
layout_model = LayoutLMv3ForTokenClassification.from_pretrained(MODEL_PATH).to(DEVICE)
layout_model.eval()

id2label = layout_model.config.id2label

CLASS_NAMES = {0: "SELLER", 1: "ADDRESS", 2: "TIMESTAMP", 3: "TOTAL_COST"}
DATE_RE = re.compile(r'(\d{4}[/\-]\d{1,2}[/\-]\d{1,2}|\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{1,2}\s*thg\s*\d{1,2}[, .\-]*\d{4})', re.I)

def clean_total_cost(cost_str):
    if not cost_str or cost_str == "Không tìm thấy":
        return None
    # 1. Vá lỗi OCR đọc nhầm O/o thành 0
    t = str(cost_str).replace("O", "0").replace("o", "0")
    toks = []
    # 2. Regex nới lỏng bắt chuỗi số tiền
    for m in re.finditer(r"\d{1,3}(?:[.,\s]\d{2,3})+|\d{4,}", t):
        tok = m.group().strip()
        # 3. Vá lỗi cụt số 0: Nếu đuôi có 2 chữ số sau dấu chấm/phẩy/cách -> tự bù thêm '0'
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

def set_yolo_model(weights_path):
    global yolo_model
    yolo_model = YOLO(weights_path)
    return yolo_model

# ================= 3. HÀM XỬ LÝ CHÍNH =================
def run_pipeline(img_path, output_vis=None, conf=0.5, verbose=False, yolo_detector=None):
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

    # --- BƯỚC 1: YOLO DETECT BOUNDING BOX ---
    if verbose:
        print("\n🔍 Đang phát hiện vùng chữ bằng YOLO...")
    yolo_res = detector(img_cv, conf=conf, verbose=False)[0]
    
    raw_boxes = []
    yolo_found = {f: [] for f in CLASS_NAMES.values()}
    for b in yolo_res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        x1, y1, x2, y2 = max(0, x1 - 2), max(0, y1 - 2), min(w, x2 + 2), min(h, y2 + 2)
        cls_id = int(b.cls[0]) if hasattr(b, "cls") and len(b.cls) > 0 else 0
        conf_val = float(b.conf[0]) if hasattr(b, "conf") and len(b.conf) > 0 else 0.5
        raw_boxes.append({"box": [x1, y1, x2, y2], "cls": cls_id, "conf": conf_val})
        
    # Sắp xếp các box từ trên xuống dưới, trái qua phải
    raw_boxes = sorted(raw_boxes, key=lambda b: (b["box"][1], b["box"][0]))
    if verbose:
        print(f"   👉 YOLO phát hiện {len(raw_boxes)} vùng chữ.")

    # --- BƯỚC 2: VIETOCR NHẬN DIỆN CHỮ TIẾNG VIỆT ---
    if verbose:
        print("📖 Đang nhận diện text tiếng Việt bằng VietOCR...")
    words_list = []
    boxes_1000 = []

    for idx, item in enumerate(raw_boxes):
        b = item["box"]
        crop = img_cv[b[1]:b[3], b[0]:b[2]]
        if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
            continue
            
        pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        text = vietocr.predict(pil_crop).strip()
        if verbose:
            print(f"   [Box {idx}] {b} -> Text: '{text}'")
        if not text:
            continue

        cname = CLASS_NAMES.get(item["cls"])
        if cname:
            yolo_found[cname].append((b[1], item["conf"], text))

        # Tách dòng thành các từ đơn và tính xấp xỉ bounding box từng từ (chuẩn 0-1000)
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

    if verbose:
        print(f"   👉 VietOCR đọc được {len(words_list)} từ.")
    if not words_list:
        if verbose:
            print("❌ Không đọc được từ nào!")
        return {
            "SELLER": "Không tìm thấy",
            "ADDRESS": "Không tìm thấy",
            "TIMESTAMP": "Không tìm thấy",
            "TOTAL_COST": "Không tìm thấy"
        }

    # --- BƯỚC 3: LAYOUTLMV3 DỰ ĐOÁN NHÃN THỰC THỂ ---
    if verbose:
        print("🧠 Đang phân loại thực thể với LayoutLMv3 V4...")
    encoding = processor(
        pil_img,
        words_list,
        boxes=boxes_1000,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=512
    )

    # Lấy mapping từ token sang từ gốc (word_ids) TRƯỚC KHI chuyển tensor sang device
    word_ids = encoding.word_ids(batch_index=0)

    encoding = {k: v.to(DEVICE) for k, v in encoding.items()}

    with torch.no_grad():
        outputs = layout_model(**encoding)

    predictions = outputs.logits.argmax(-1).squeeze().tolist()

    # --- BƯỚC 4: HẬU XỬ LÝ & TẬP HỢP KẾT QUẢ ---
    # Sử dụng trực tiếp text gốc từ VietOCR qua word_ids để loại bỏ triệt để lỗi giải mã BPE byte-level
    entities = {
        "SELLER": [],
        "ADDRESS": [],
        "TIMESTAMP": [],
        "TOTAL_COST": []
    }

    # Bảng màu hiển thị bounding box
    color_map = {
        "SELLER": "red",
        "ADDRESS": "blue",
        "TIMESTAMP": "purple",
        "TOTAL_COST": "green"
    }

    draw = ImageDraw.Draw(pil_img) if output_vis else None

    # Gom nhãn theo word_idx (mỗi từ gốc chỉ lấy nhãn từ subtoken đầu tiên)
    word_labels = {}
    for token_idx, word_idx in enumerate(word_ids):
        if word_idx is None:
            continue
        if word_idx not in word_labels:
            pred_id = predictions[token_idx]
            label = id2label.get(pred_id, "O")
            word_labels[word_idx] = label

    # Duyệt qua các từ gốc từ VietOCR cùng nhãn đã dự đoán
    for word_idx, label in word_labels.items():
        if label == "O" or word_idx >= len(words_list):
            continue

        base_label = label.replace("B-", "").replace("I-", "")
        if base_label in entities:
            clean_word = words_list[word_idx].strip()
            if clean_word:
                entities[base_label].append(clean_word)

                # Vẽ bounding box của từ lên ảnh nếu có yêu cầu lưu ảnh
                if draw is not None:
                    box = boxes_1000[word_idx]
                    true_box = [
                        w * (box[0] / 1000),
                        h * (box[1] / 1000),
                        w * (box[2] / 1000),
                        h * (box[3] / 1000)
                    ]
                    draw.rectangle(true_box, outline=color_map.get(base_label, "black"), width=3)

    # Gom từ thành chuỗi hoàn chỉnh cho từng thực thể
    raw_results = {
        "SELLER": " ".join(entities["SELLER"]).strip(),
        "ADDRESS": " ".join(entities["ADDRESS"]).strip(),
        "TIMESTAMP": " ".join(entities["TIMESTAMP"]).strip(),
        "TOTAL_COST": " ".join(entities["TOTAL_COST"]).strip()
    }

    result = {}
    for k, v in raw_results.items():
        result[k] = v if v else "Không tìm thấy"

    # HẬU XỬ LÝ & HYBRID PRIOR NÂNG CẤP V4:
    # 1. TOTAL_COST
    cost_candidate = clean_total_cost(result["TOTAL_COST"])
    if not cost_candidate and yolo_found.get("TOTAL_COST"):
        yolo_cost_text = " ".join(t for _, _, t in sorted(yolo_found["TOTAL_COST"]))
        cost_candidate = clean_total_cost(yolo_cost_text)
    
    if cost_candidate:
        result["TOTAL_COST_RAW"] = result["TOTAL_COST"]
        result["TOTAL_COST"] = cost_candidate

    # 2. TIMESTAMP
    time_candidate = clean_timestamp(result["TIMESTAMP"])
    if (not time_candidate or time_candidate == result["TIMESTAMP"]) and yolo_found.get("TIMESTAMP"):
        yolo_time_text = max(yolo_found["TIMESTAMP"], key=lambda x: x[1])[2]
        m_yolo = clean_timestamp(yolo_time_text)
        if m_yolo and m_yolo != yolo_time_text:
            time_candidate = m_yolo
        elif not time_candidate or time_candidate == "Không tìm thấy":
            time_candidate = yolo_time_text
            
    if time_candidate:
        result["TIMESTAMP"] = time_candidate

    # 3. Fallback cho SELLER & ADDRESS nếu LayoutLMv3 trống hoàn toàn
    if result["SELLER"] == "Không tìm thấy" and yolo_found.get("SELLER"):
        result["SELLER"] = max(yolo_found["SELLER"], key=lambda x: x[1])[2]
        
    if result["ADDRESS"] == "Không tìm thấy" and yolo_found.get("ADDRESS"):
        result["ADDRESS"] = " ".join(t for _, _, t in sorted(yolo_found["ADDRESS"]))

    # Lưu ảnh trực quan hóa nếu có đường dẫn
    if output_vis:
        pil_img.save(output_vis)
        if verbose:
            print(f"\n🖼️  Đã lưu ảnh trực quan hóa có bounding box tại: {output_vis}")
    return result

# ================= 4. THỰC THI =================
if __name__ == "__main__":
    final_output = run_pipeline(IMAGE_PATH, output_vis="result_v4_pipeline.jpg", conf=0.5, verbose=True)
    
    print("\n" + "=" * 60)
    print("🎯 KẾT QUẢ TRÍCH XUẤT CUỐI CÙNG (FINAL EXTRACTION)")
    print("=" * 60)
    for field, value in final_output.items():
        print(f"  📌 {field:<15} : {value}")
    print("=" * 60)

