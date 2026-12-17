_LAST_RAW = None

def get_last_raw():
    return _LAST_RAW
import cv2
import numpy as np
from PIL import Image
import re
import json
import os
import tempfile
from datetime import datetime

from mmocr.apis import MMOCRInferencer, KIEInferencer
from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg

ADDRESS_KEYWORDS = ["đường", "phường", "quận", "p.", "q.", "tp", "tỉnh", "huyện", "thị xã"]
PAID_KEYWORDS = ["khách trả", "thực thu", "thanh toán", "tiền mặt", "thực trả"]
SUBTOTAL_KEYWORDS = ["tổng cộng", "tổng tiền"]
DATE_PATTERN = re.compile(
    r'(\d{4}[/\-]\d{1,2}[/\-]\d{1,2}'          # mới: YYYY-MM-DD
    r'|\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}'         # cũ: DD/MM/YYYY
    r'|\d{1,2}\s*thg\s*\d{1,2}[, .\-]*\d{4})',  # cũ: DD thg MM, YYYY
    re.IGNORECASE
)

# --- CÁC HÀM POST-PROCESSING (GIỮ NGUYÊN) ---
def filter_dbnet_boxes(detected_polygons, min_area=50, max_aspect_ratio=10):
    """Lọc các box rác (quá nhỏ hoặc quá dài như mã vạch)"""
    filtered_polygons = []
    for poly in detected_polygons:
        xs, ys = poly[0::2], poly[1::2]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        area = width * height
        aspect_ratio = width / height if height > 0 else 0
        
        if area > min_area and aspect_ratio < max_aspect_ratio:
            filtered_polygons.append(poly)
            
    return filtered_polygons

def clean_extracted_text(label, text):
    """Làm sạch kết quả Text cuối cùng"""
    text = str(text).strip()
    if not text or text.lower() == 'null': return ""
        
    if label == "TOTAL_COST":
        nums = re.findall(r'\d+', text)
        return "".join(nums) if nums else text
    elif label == "TIMESTAMP":
        match = re.search(r'\d{2}[-/.]\d{2}[-/.]\d{4}', text)
        return match.group(0) if match else text
    elif label == "ADDRESS":
        text = re.sub(r'^(địa chỉi?|đc|add|cơ sở)\s*:?\s*', '', text, flags=re.IGNORECASE)
        return text
    return text

def fix_seller_address_swap(seller_text, address_text):
    if not seller_text or not address_text: return seller_text, address_text
    if any(kw in seller_text.lower() for kw in ADDRESS_KEYWORDS) and not any(kw in address_text.lower() for kw in ADDRESS_KEYWORDS):
        return address_text, seller_text
    return seller_text, address_text

def resolve_total_cost(total_cost_candidates, other_texts):
    def extract_plausible_number(s):
        s = re.sub(r'(\d{1,3}(?:[.,]\d{3})*[.,\s]+)(\d{3})0(?=\D|$)', r'\1\2', s)
        normalized = re.sub(r'(\d)\s+(?=\d{3}(?:\D|$))', r'\1', s)
        matches = re.findall(r'\d+(?:[.,]\d+)*', normalized)
        if not matches:
            return None
        valid_nums = []
        for match in matches:
            clean_str = match.replace(" ", "")
            try:
                val = float(clean_str.replace(",", "").replace(".", ""))
                if val >= 1000:
                    valid_nums.append((val, clean_str))
            except ValueError:
                pass
        return max(valid_nums, key=lambda x: x[0])[1] if valid_nums else None

    # Ưu tiên 1: tìm từ khóa PAID/SUBTOTAL CHỈ trong cost_lines trước (dữ liệu sạch nhất, đã được SDMGR xác nhận)
    for keywords in [PAID_KEYWORDS, SUBTOTAL_KEYWORDS]:
        for text, y in total_cost_candidates:
            if any(kw in text.lower() for kw in keywords):
                num = extract_plausible_number(text)
                if num:
                    return num

    # Ưu tiên 2: nếu cost_lines không có từ khóa nào, mới tìm thêm trong other_lines
    for keywords in [PAID_KEYWORDS, SUBTOTAL_KEYWORDS]:
        for text, y in other_texts:
            if any(kw in text.lower() for kw in keywords):
                num = extract_plausible_number(text)
                if num:
                    return num

    # Fallback giữ nguyên
    numbers = []
    for text, y in total_cost_candidates:
        num = extract_plausible_number(text)
        if num:
            numbers.append((float(num.replace(",", "").replace(".", "")), num))
    if numbers:
        return min(numbers, key=lambda x: x[0])[1]
    return total_cost_candidates[0][0] if total_cost_candidates else None

def resolve_timestamp(timestamp_text, other_texts):
    if DATE_PATTERN.search(timestamp_text): return timestamp_text
    for text, y in other_texts:
        match = DATE_PATTERN.search(text)
        if match: return f"{match.group()} {timestamp_text}".strip()
    return timestamp_text

def get_largest_cluster(nodes, y_gap_threshold=18):
    if not nodes: return []
    nodes = sorted(nodes, key=lambda x: x['bbox'][1])
    clusters, current = [], [nodes[0]]
    for node in nodes[1:]:
        if node['bbox'][1] - current[-1]['bbox'][1] < y_gap_threshold: current.append(node)
        else:
            clusters.append(current)
            current = [node]
    clusters.append(current)
    return max(clusters, key=len)

def group_by_line(nodes):
    if not nodes: return []
    nodes = sorted(nodes, key=lambda x: x['bbox'][1])
    lines, current_line = [], [nodes[0]]
    for node in nodes[1:]:
        if abs(node['bbox'][1] - current_line[-1]['bbox'][1]) < 15: current_line.append(node)
        else:
            lines.append(current_line)
            current_line = [node]
    lines.append(current_line)
    merged = []
    for line in lines:
        line = sorted(line, key=lambda x: x['bbox'][0])
        text = " ".join(n['text'] for n in line)
        y_center = sum(n['bbox'][1] for n in line) / len(line)
        merged.append((text, y_center))
    return merged

# --- CÁC HÀM CROP ẢNH (GIỮ NGUYÊN) ---
def order_points(pts):
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).flatten()
    return np.array([pts[np.argmin(s)], pts[np.argmin(diff)], pts[np.argmax(s)], pts[np.argmax(diff)]], dtype=np.float32)

def crop_only(img_cv, poly_flat):
    pts_raw = np.array(poly_flat, dtype=np.float32).reshape(-1, 2)
    if len(pts_raw) < 3: return None
    rect = cv2.minAreaRect(pts_raw)
    box = cv2.boxPoints(rect)
    ordered = order_points(box)
    (tl, tr, br, bl) = ordered
    maxWidth = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
    maxHeight = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))
    if maxWidth < maxHeight:
        ordered = np.array([ordered[1], ordered[2], ordered[3], ordered[0]], dtype=np.float32)
        maxWidth, maxHeight = maxHeight, maxWidth
    if maxWidth <= 0 or maxHeight <= 0: return None
    dst = np.array([[0,0],[maxWidth-1,0],[maxWidth-1,maxHeight-1],[0,maxHeight-1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(ordered, dst)
    return cv2.warpPerspective(img_cv, M, (maxWidth, maxHeight))

def read_text_with_orientation_fix(crop, predictor):
    if crop is None or crop.shape[0] < 2 or crop.shape[1] < 2: return ""
    pil_norm = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    txt_n, prob_n = predictor.predict(pil_norm, return_prob=True)
    pil_180 = Image.fromarray(cv2.cvtColor(cv2.rotate(crop, cv2.ROTATE_180), cv2.COLOR_BGR2RGB))
    txt_180, prob_180 = predictor.predict(pil_180, return_prob=True)
    return txt_180 if prob_180 > prob_n else txt_n

# --- KHỞI TẠO MODEL TOÀN CỤC ---
_det_inferencer = None
_ocr_predictor = None
_kie_inferencer = None

def load_models(device="cuda:0"):
    global _det_inferencer, _ocr_predictor, _kie_inferencer
    
    print("Loading DBNet++ Pretrained...")
    _det_inferencer = MMOCRInferencer(det='dbnetpp', rec=None, kie=None, device=device)

    print("Loading VietOCR Finetuned...")
    ocr_config = Cfg.load_config_from_name('vgg_transformer')
    ocr_config['weights'] = 'weights/vietocr_finetuned.pth'
    ocr_config['device'] = device
    _ocr_predictor = Predictor(ocr_config)
    
    print("Loading SDMG-R (KIEInferencer)...")
    _kie_inferencer = KIEInferencer(
        model='mmocr_repo/configs/kie/sdmgr/sdmgr_mcocr.py',
        weights='work_dirs/sdmgr_mcocr/epoch_60.pth',
        device=device,
    )
    print("Models loaded successfully!")

def process_receipt_array(img_cv: np.ndarray) -> dict:
    global _LAST_RAW
    _LAST_RAW = None
    height, width = img_cv.shape[:2]
    if _det_inferencer is None:
        raise RuntimeError("Model chưa được nạp — gọi load_models() trước.")

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp_img:
        cv2.imwrite(temp_img.name, img_cv)
        temp_img_path = temp_img.name

    try:
        start_time = datetime.now()
        
        # 1. Detection
        det_result = _det_inferencer(temp_img_path, return_vis=False)
        polygons = det_result['predictions'][0]['det_polygons']
        polygons = filter_dbnet_boxes(polygons)
        # 2. Pass 1: OCR nhanh (1 lần) cho TOÀN BỘ box
        annotations = []
        for poly in polygons:
            xs, ys = poly[0::2], poly[1::2]
            if (max(xs) - min(xs)) < 8 or (max(ys) - min(ys)) < 8: continue
            
            crop = crop_only(img_cv, poly)
            if crop is None or crop.shape[0] < 2 or crop.shape[1] < 2: continue
            
            pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            text = _ocr_predictor.predict(pil_img) # OCR nhanh 1 lần
            
            if text.strip():
                annotations.append({
                    "box": poly, "polygon": poly, "bbox": [min(xs), min(ys), max(xs), max(ys)],
                    "text": text, "label": 4, "bbox_label": 4, "edge_label": 0, "ignore": False,
                    "crop_cache": crop # Lưu bộ đệm ảnh crop để xài ở Pass 2
                })
        
        if not annotations:
            return {"SELLER": None, "ADDRESS": None, "TIMESTAMP": None, "TOTAL_COST": None}

        # 3. KIEInferencer phân loại
        kie_input = dict(
            img=temp_img_path,
            instances=[{'bbox': ann['bbox'], 'text': ann['text']} for ann in annotations]
        )
        kie_result = _kie_inferencer(kie_input, batch_size=1)
        pred_labels = kie_result['predictions'][0]['labels']

        # 4. Pass 2: OCR kỹ (2 lần) chỉ cho các box được KIE đánh giá là QUAN TRỌNG
        grouped = {0: [], 1: [], 2: [], 3: [], 4: []}
        for ann, label in zip(annotations, pred_labels):
            if label != 4:  # Không phải OTHER (Label: 0, 1, 2, 3)
                crop = ann.pop("crop_cache") # Lấy crop ra khỏi cache
                ann["text"] = read_text_with_orientation_fix(crop, _ocr_predictor)
            else:
                ann.pop("crop_cache", None) # Xóa rác cho các box OTHER
                
            grouped[label].append(ann)
        _LAST_RAW = {"w": width, "h": height,
                     "annotations": [{"bbox": [float(v) for v in a["bbox"]], "text": a["text"]} for a in annotations],
                     "labels": [int(x) for x in pred_labels]}
        # 5. Gom dòng và áp dụng Heuristics
        seller_cluster = get_largest_cluster(grouped[0])
        address_cluster = get_largest_cluster(grouped[1])
        seller_lines = group_by_line(seller_cluster)
        address_lines = group_by_line(address_cluster)
        timestamp_lines = group_by_line(grouped[2])
        cost_lines = group_by_line(grouped[3])
        other_lines = group_by_line(grouped[4])
        seller_raw = " ".join(t[0] for t in seller_lines)
        address_raw = " ".join(t[0] for t in address_lines)
        timestamp_raw = " ".join(t[0] for t in timestamp_lines)

        seller_final, address_final = fix_seller_address_swap(seller_raw, address_raw)
        raw_timestamp = resolve_timestamp(timestamp_raw, other_lines)
        raw_total_cost = resolve_total_cost(cost_lines, other_lines)
        seller_clean = clean_extracted_text("SELLER", seller_final)
        address_clean = clean_extracted_text("ADDRESS", address_final)
        timestamp_clean = clean_extracted_text("TIMESTAMP", raw_timestamp)
        total_cost_clean = clean_extracted_text("TOTAL_COST", raw_total_cost)
        end_time = datetime.now()
        print(f"⏱ Thời gian xử lý 1 ảnh (Không tính Load Model): {(end_time - start_time).total_seconds():.2f}s")
        print("cost_lines thô:", cost_lines)
        print("other_lines có chứa 'tổng'/'thành tiền':", [t for t in other_lines if "tổng" in t[0].lower() or "thành tiền" in t[0].lower()])
        return {
            "SELLER": seller_final.strip() or None,
            "ADDRESS": address_final.strip() or None,
            "TIMESTAMP": resolve_timestamp(timestamp_raw, other_lines).strip() or None,
            "TOTAL_COST": resolve_total_cost(cost_lines, other_lines),
        }

    finally:
        os.remove(temp_img_path)

# --- KHỐI TEST ĐỘC LẬP ---
if __name__ == "__main__":
    import sys
    import time
    
    test_img_path = "hoadon3.jpg"
    if not os.path.exists(test_img_path):
        print("Không tìm thấy ảnh test!")
        sys.exit(1)
        
    print("Khởi động môi trường Test Độc Lập...")
    load_models()
    
    print(f"\nĐang xử lý ảnh: {test_img_path}")
    img = cv2.imread(test_img_path)
    
    start = time.time()
    result = process_receipt_array(img)
    end = time.time()
    
    print(f"⏱ Thời gian xử lý: {end - start:.2f}s")
    print("\n=> KẾT QUẢ TRÍCH XUẤT:")
    print(json.dumps(result, indent=4, ensure_ascii=False))