# app/pipeline_v1.py
import os
import re
import cv2
from PIL import Image
from ultralytics import YOLO
from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg

CLASS_NAMES = {0: "SELLER", 1: "ADDRESS", 2: "TIMESTAMP", 3: "TOTAL_COST"}
MERGE = {"ADDRESS", "TOTAL_COST"}   # trường có thể nhiều dòng thì gộp; còn lại lấy box tự tin nhất
DATE_RE = re.compile(r'(\d{4}[/\-]\d{1,2}[/\-]\d{1,2}|\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{1,2}\s*thg\s*\d{1,2}[, .\-]*\d{4})', re.I)
_yolo = _ocr = None

def load_models_v1(device="cuda:0"):
    global _yolo, _ocr
    yolo_path = "weights/best_yolo26.pt" if os.path.exists("weights/best_yolo26.pt") else "runs/detect/train-11/weights/best.pt"
    _yolo = YOLO(yolo_path)
    
    # Sử dụng Base Pretrained VietOCR (chống hallucination/overfitting của bản finetuned cũ)
    cfg = Cfg.load_config_from_name("vgg_transformer")
    cfg["device"] = device
    _ocr = Predictor(cfg)

def process_receipt_v1(img_cv):
    res = _yolo(img_cv, conf=0.35, verbose=False)[0]
    h, w = img_cv.shape[:2]
    found = {f: [] for f in CLASS_NAMES.values()}
    for b in res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        x1, y1, x2, y2 = max(0, x1 - 2), max(0, y1 - 2), min(w, x2 + 2), min(h, y2 + 2)
        crop = img_cv[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        text = _ocr.predict(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        found[CLASS_NAMES[int(b.cls[0])]].append((y1, float(b.conf[0]), text))

    out = {}
    for f, items in found.items():
        if not items:
            out[f] = None
        elif f in MERGE:
            out[f] = " ".join(t for _, _, t in sorted(items))
        else:
            out[f] = max(items, key=lambda x: x[1])[2]
    if out["TOTAL_COST"]:
        # 1. Vá lỗi OCR hay đọc nhầm số 0 thành chữ O/o
        t = out["TOTAL_COST"].replace("O", "0").replace("o", "0") 
        
        toks = []
        # 2. Regex nới lỏng: Bắt dấu chấm, phẩy, khoảng trắng và cho phép nhóm cuối có 2 hoặc 3 số (để bắt lỗi lẹm)
        for m in re.finditer(r"\d{1,3}(?:[.,\s]\d{2,3})+|\d{4,}", t):
            tok = m.group().strip()
            
            # 3. Vá lỗi cụt số 0: Nếu nhóm cuối cùng sau dấu chấm/phẩy/cách chỉ có 2 chữ số (VD: "1.400.00") -> tự bù thêm "0"
            if re.search(r'[.,\s]\d{2}$', tok):
                tok += "0"
                
            val = int(re.sub(r"\D", "", tok))
            
            # Bỏ qua các con số quá nhỏ (như % thuế) bị lọt vào khung
            if 1000 <= val <= 99_999_999:
                toks.append((val, tok))
                
        # Lấy số có giá trị lớn nhất trong vùng YOLO khoanh (chắc chắn là Tổng tiền)
        out["TOTAL_COST"] = max(toks, key=lambda x: x[0])[1] if toks else None
    if out["TIMESTAMP"]:
        m = DATE_RE.search(out["TIMESTAMP"])
        out["TIMESTAMP"] = m.group() if m else out["TIMESTAMP"]
    return out

if __name__ == "__main__":
    import sys
    test_img = "evaluation/set_b/hoadon1.jpg"
    if len(sys.argv) > 1:
        test_img = sys.argv[1]
    elif os.path.exists(r"C:\Users\Tran Khang\Desktop\hoadon1\hoadon1.jpg"):
        test_img = r"C:\Users\Tran Khang\Desktop\hoadon1\hoadon1.jpg"

    print("🚀 Kiểm thử Pipeline V1 với weights/best_yolo26.pt + Base VietOCR:")
    print(f"Ảnh: {test_img}")
    load_models_v1()
    img = cv2.imread(test_img)
    result = process_receipt_v1(img)
    print("\n📋 KẾT QUẢ TRÍCH XUẤT PIPELINE V1:")
    for k, v in result.items():
        print(f"  • {k:12}: {v}")
