import os
import re
import cv2
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, LayoutLMv3ForTokenClassification
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor

# ================= 1. CẤU HÌNH ĐƯỜNG DẪN =================
# Ưu tiên checkpoint mới, nếu chưa có thì dùng checkpoint hiện tại
MODEL_PATH = r"C:\Users\Tran Khang\Desktop\checkpoint-8000-20261101T072118Z-1-001\checkpoint-8000"
if os.path.exists("layoutlmv3_v4_best_model"):
    MODEL_PATH = "layoutlmv3_v4_best_model"

VIETOCR_WEIGHTS = "weights/vietocr_finetuned.pth"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

print(f"🚀 Khởi tạo hệ thống V4 trên thiết bị: {DEVICE}")
print(f"  LayoutLMv3: {MODEL_PATH}")
print(f"  VietOCR: {VIETOCR_WEIGHTS}")

# Nạp VietOCR
ocr_cfg = Cfg.load_config_from_name('vgg_transformer')
ocr_cfg['weights'] = VIETOCR_WEIGHTS
ocr_cfg['device'] = DEVICE
vietocr_predictor = Predictor(ocr_cfg)

# Nạp LayoutLMv3 Processor (apply_ocr=False hoàn toàn, không dùng Tesseract)
processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
layout_model = LayoutLMv3ForTokenClassification.from_pretrained(MODEL_PATH).to(DEVICE)
layout_model.eval()

id2label = layout_model.config.id2label

# ================= 2. PHÁT HIỆN DÒNG CHỮ (OPENCV MORPHOLOGY) =================
def detect_text_lines(img_cv):
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    # Nhị phân hóa thích nghi cục bộ (chống bóng đổ và ánh sáng không đều)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )
    
    # Kernel dãn ngang kết nối các ký tự thành dòng
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(w * 0.035), 3))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw > 15 and bh > 10 and bw < w * 0.98 and bh < h * 0.2:
            # Mở rộng padding nhẹ 2px
            boxes.append([max(0, x - 2), max(0, y - 2), min(w, x + bw + 2), min(h, y + bh + 2)])
            
    # Sắp xếp từ trên xuống dưới
    return sorted(boxes, key=lambda b: (b[1], b[0]))

# ================= 3. TRÍCH XUẤT TEXT TIẾNG VIỆT QUA VIETOCR =================
def ocr_receipt(img_cv):
    h, w = img_cv.shape[:2]
    line_boxes = detect_text_lines(img_cv)
    
    words_list = []
    boxes_1000 = []
    raw_crops_info = []

    for b in line_boxes:
        crop = img_cv[b[1]:b[3], b[0]:b[2]]
        if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
            continue
        pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        text = vietocr_predictor.predict(pil_crop).strip()
        if not text:
            continue

        words = text.split()
        total_chars = max(1, len(text))
        cur_x = b[0]
        bw = b[2] - b[0]

        for word in words:
            w_len = int((len(word) / total_chars) * bw)
            x1 = max(0, min(1000, int(1000 * (cur_x / w))))
            y1 = max(0, min(1000, int(1000 * (b[1] / h))))
            x2 = max(0, min(1000, int(1000 * (min(cur_x + w_len, b[2]) / w))))
            y2 = max(0, min(1000, int(1000 * (b[3] / h))))

            box_norm = [x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)]
            cur_x += w_len + int((1 / total_chars) * bw)

            words_list.append(word)
            boxes_1000.append(box_norm)

    return words_list, boxes_1000

# ================= 4. DỰ ĐOÁN ENTITY QUA LAYOUTLMV3 =================
def predict_receipt(image_path, out_vis_path="result_v4_vietocr.jpg"):
    img_cv = cv2.imread(image_path)
    if img_cv is None:
        raise FileNotFoundError(f"Không tìm thấy ảnh tại: {image_path}")
        
    pil_img = Image.open(image_path).convert("RGB")
    h, w = img_cv.shape[:2]

    print("🔍 Bước 1: Phát hiện dòng chữ & chạy VietOCR tiếng Việt...")
    words, boxes = ocr_receipt(img_cv)
    print(f"   Đã đọc thành công {len(words)} từ tiếng Việt chuẩn xác!")

    if not words:
        print("❌ Không trích xuất được từ nào!")
        return {}

    print("🧠 Bước 2: Đưa vào LayoutLMv3 bóc tách thực thể...")
    encoding = processor(
        pil_img,
        words,
        boxes=boxes,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=512
    )

    # Đưa tensor lên Device
    encoding = {k: v.to(DEVICE) for k, v in encoding.items()}

    with torch.no_grad():
        outputs = layout_model(**encoding)

    predictions = outputs.logits.argmax(-1).squeeze().tolist()
    input_ids = encoding["input_ids"].squeeze().tolist()
    token_boxes = encoding["bbox"].squeeze().tolist()

    tokens = processor.tokenizer.convert_ids_to_tokens(input_ids)

    # ================= 5. HẬU XỬ LÝ & GOM NHÓM THỰC THỂ =================
    entities = {
        "SELLER": [],
        "ADDRESS": [],
        "TIMESTAMP": [],
        "TOTAL_COST": []
    }

    draw = ImageDraw.Draw(pil_img)
    color_map = {
        "SELLER": "red",
        "ADDRESS": "blue",
        "TIMESTAMP": "purple",
        "TOTAL_COST": "green"
    }

    for token, pred_id, box in zip(tokens, predictions, token_boxes):
        label = id2label.get(pred_id, "O")
        if label == "O" or token in ["<s>", "</s>", "<pad>"] or box == [0, 0, 0, 0]:
            continue

        clean_word = token.replace("Ġ", "").strip()
        if not clean_word:
            continue

        # Bóc nhãn gốc (bỏ B- hoặc I-)
        base_label = label.replace("B-", "").replace("I-", "")
        if base_label in entities:
            entities[base_label].append(clean_word)

            # Vẽ Box lên ảnh
            true_box = [
                w * (box[0] / 1000),
                h * (box[1] / 1000),
                w * (box[2] / 1000),
                h * (box[3] / 1000)
            ]
            draw.rectangle(true_box, outline=color_map.get(base_label, "black"), width=3)

    # Kết quả gom nhóm
    result = {
        "SELLER": " ".join(entities["SELLER"]) if entities["SELLER"] else None,
        "ADDRESS": " ".join(entities["ADDRESS"]) if entities["ADDRESS"] else None,
        "TIMESTAMP": " ".join(entities["TIMESTAMP"]) if entities["TIMESTAMP"] else None,
        "TOTAL_COST": " ".join(entities["TOTAL_COST"]) if entities["TOTAL_COST"] else None
    }

    # Hậu xử lý TOTAL_COST (lấy số tiền hợp lệ)
    if result["TOTAL_COST"]:
        digits_only = re.findall(r'[\d.,]+', result["TOTAL_COST"])
        if digits_only:
            result["TOTAL_COST_CLEAN"] = digits_only[-1]

    pil_img.save(out_vis_path)
    print(f"✅ Ảnh trực quan hóa kết quả đã lưu tại: {out_vis_path}")
    return result

if __name__ == "__main__":
    TEST_IMAGE = r"C:\Users\Tran Khang\Desktop\hoadon1\hoadon1.jpg"
    print(f"\n================ CHẠY THỬ NGHIỆM INFERENCE V4 (VIETOCR) ================")
    res = predict_receipt(TEST_IMAGE)
    print("\n🎯 KẾT QUẢ TRÍCH XUẤT:")
    for k, v in res.items():
        print(f"  {k:<18}: {v}")

