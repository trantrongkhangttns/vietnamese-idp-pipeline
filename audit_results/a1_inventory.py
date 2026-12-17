import os, glob, json, csv
import cv2
from PIL import Image, ImageOps

# ================= 1. ĐẾM FILE & TÌM FILE THỨ 17 =================
hd_dir = "dataset/Hd"
img_exts = {".jpg", ".webp", ".png", ".jpeg"}

hd_files = os.listdir(hd_dir)
hd_images = sorted([f for f in hd_files if os.path.splitext(f)[1].lower() in img_exts])
hd_txts = sorted([f for f in hd_files if f.endswith(".txt") and f != "classes.txt"])

csv_path = "evaluation/set_b.csv"
csv_rows = []
with open(csv_path, mode="r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    for r in reader:
        csv_rows.append(r)

print("=== 1. ĐẾM FILE VÀ KIỂM TRA TẬP B ===")
print(f"- Số file ảnh trong dataset/Hd : {len(hd_images)} ảnh")
print(f"- Danh sách ảnh trong dataset/Hd: {hd_images}")
print(f"- Số file nhãn .txt trong dataset/Hd: {len(hd_txts)} file")
print(f"- Số dòng dữ liệu trong evaluation/set_b.csv: {len(csv_rows)} dòng (16 ảnh từ hoadon1.jpg đến hoadon16.jpg)")

# File thứ 17 là gì?
# Trong evaluation/set_b.csv có hoadon1 -> hoadon16.
# Trong dataset/Hd:
# Có hoadon.jpg (không có số), hoan7.jpg (bị đặt tên là hoan7 thay vì hoadon7), hoadon17.jpg, và KHÔNG CÓ hoadon10!
numbered_stems = []
for f in hd_images:
    stem = os.path.splitext(f)[0]
    numbered_stems.append(stem)
print(f"- Các stem ảnh trong dataset/Hd: {numbered_stems}")

# ================= 2. SỐ ẢNH VÀ GT BOX MỖI SCRIPT THỰC SỰ DÙNG =================
# Kiểm tra compare_yolo_dbnet_detection.py logic:
txt_files_old = sorted(glob.glob(os.path.join(hd_dir, "hoad*.txt")))
if os.path.exists(os.path.join(hd_dir, "hoan7.txt")) and os.path.join(hd_dir, "hoan7.txt") not in txt_files_old:
    txt_files_old.append(os.path.join(hd_dir, "hoan7.txt"))

total_gt_old = 0
for t in txt_files_old:
    with open(t, encoding="utf-8") as f:
        boxes = [l for l in f if len(l.strip().split()) >= 5]
        total_gt_old += len(boxes)

# Kiểm tra run_advanced_study.py logic:
# dùng dataset_b tải từ đúng 17 file txt trên
print("\n=== 2. SỐ ẢNH VÀ SỐ GT BOX TRONG CÁC SCRIPT ===")
print(f"- compare_yolo_dbnet_detection.py: duyệt {len(txt_files_old)} file nhãn txt, tổng cộng {total_gt_old} GT boxes")
print(f"- run_advanced_study.py (bbox_study): duyệt {len(txt_files_old)} file nhãn txt, tổng cộng {total_gt_old} GT boxes (lưu trong per_gt.csv là 65 dòng cho mỗi model trên Set B)")

# ================= 3. SOI KÍCH THƯỚC & TOẠ ĐỘ 3 ẢNH =================
# Chọn 3 ảnh: hoadon1, hoadon2, hoadon7 (hoan7)
v2_b = json.load(open("evaluation/raw/v2_B.json", encoding="utf-8"))

samples = [
    ("hoadon1", "hoadon1.webp", "hoadon1.txt", "hoadon1.jpg"),
    ("hoadon2", "hoadon2.jpg", "hoadon2.txt", "hoadon2.jpg"),
    ("hoadon7", "hoan7.jpg", "hoan7.txt", "hoadon7.jpg")
]

print("\n=== 3. KÍCH THƯỚC VÀ THANG TOẠ ĐỘ (3 ẢNH MẪU) ===")
for sample_id, hd_img_name, hd_txt_name, v2_key in samples:
    p_hd_img = os.path.join(hd_dir, hd_img_name)
    p_hd_txt = os.path.join(hd_dir, hd_txt_name)
    
    # PIL raw
    pil_raw = Image.open(p_hd_img)
    w_pil, h_pil = pil_raw.size
    exif_val = pil_raw.getexif().get(0x0112, None)
    
    # PIL exif transpose
    pil_trans = ImageOps.exif_transpose(pil_raw)
    w_trans, h_trans = pil_trans.size
    
    # cv2
    cv_img = cv2.imread(p_hd_img)
    h_cv, w_cv = cv_img.shape[:2]
    
    # Lấy 1 box GT (quy đổi pixel theo kích thước cv2)
    sample_gt = None
    with open(p_hd_txt, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = int((xc - bw/2.0) * w_cv)
                y1 = int((yc - bh/2.0) * h_cv)
                x2 = int((xc + bw/2.0) * w_cv)
                y2 = int((yc + bh/2.0) * h_cv)
                sample_gt = {"cls": cls_id, "box_px": [x1, y1, x2, y2], "norm": [xc, yc, bw, bh]}
                break
                
    # Lấy 1 box DBNet++ từ v2_B.json
    sample_v2_box = None
    if v2_key in v2_b and len(v2_b[v2_key].get("annotations", [])) > 0:
        sample_v2_box = v2_b[v2_key]["annotations"][0]["bbox"]
        
    print(f"\n--- Mẫu: {sample_id} ---")
    print(f"  + Đường dẫn ảnh dataset/Hd : {p_hd_img}")
    print(f"  + Kích thước PIL (raw)    : W={w_pil}, H={h_pil} (EXIF Orientation={exif_val})")
    print(f"  + Kích thước exif_transpose: W={w_trans}, H={h_trans}")
    print(f"  + Kích thước cv2.imread   : W={w_cv}, H={h_cv}")
    print(f"  + 1 Box GT (pixel theo Hd): {sample_gt['box_px']} (chuẩn hóa: {sample_gt['norm']})")
    print(f"  + 1 Box DBNet++ (v2_B.json): {sample_v2_box} (Key: {v2_key})")
    
    # Xem xét ảnh mà v2_B.json được chạy (evaluation/set_b/)
    p_setb_img = os.path.join("evaluation/set_b", v2_key)
    if os.path.exists(p_setb_img):
        cv_setb = cv2.imread(p_setb_img)
        print(f"  + [Tham chiếu] Kích thước ảnh gốc evaluation/set_b/{v2_key}: W={cv_setb.shape[1]}, H={cv_setb.shape[0]}")
