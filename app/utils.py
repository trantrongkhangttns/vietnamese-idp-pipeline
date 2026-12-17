# app/utils.py
import re
from datetime import datetime
import os
import cv2

def parse_receipt_date(timestamp_text):
    if not timestamp_text:
        return None

    # 1. ƯU TIÊN KIỂM TRA ĐỊNH DẠNG ISO (YYYY-MM-DD) TRƯỚC
    m_iso = re.search(r'(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})', timestamp_text)
    if m_iso:
        year, month, day = m_iso.groups()
        try:
            return datetime(int(year), int(month), int(day)).date()
        except ValueError:
            return None
        
# Tái sử dụng DATE_PATTERN từ script KIE
DATE_PATTERN = re.compile(r'(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{1,2}\s*thg\s*\d{1,2}[, .\-]*\d{4})', re.IGNORECASE)



def parse_amount(amount_text: str):
    if not amount_text or amount_text == "Not Found": return None
    try:
        # Lọc bỏ chữ, dấu phẩy, dấu chấm (nếu dùng làm phân cách ngàn)
        clean_num = re.sub(r'[^\d]', '', amount_text)
        return float(clean_num) if clean_num else None
    except ValueError:
        return None

def save_image(img_cv, trip_id: int):
    upload_dir = f"uploads/trip_{trip_id}"
    os.makedirs(upload_dir, exist_ok=True)
    file_name = f"receipt_{int(datetime.now().timestamp())}.jpg"
    file_path = os.path.join(upload_dir, file_name)
    cv2.imwrite(file_path, img_cv)
    return file_path