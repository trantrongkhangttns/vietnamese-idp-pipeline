import os
import json
import glob
from PIL import Image

# 1. Trỏ đúng đường dẫn thư mục chứa cả ảnh và txt trên máy bạn
SROIE_DIR = os.path.join("dataset", "sroie", "SROIE2019", "0325updated.task1train(626p)")
# 2. File JSON đầu ra sẽ lưu gọn gàng vào dataset_v2
OUTPUT_JSON = os.path.join("dataset_v2", "sroie", "sroie_textdet_train.json")

os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)

data_list = []
skipped = 0

print("Đang tiến hành đọc và chuyển đổi dữ liệu SROIE...")

# Duyệt qua tất cả các file .txt
for txt_path in sorted(glob.glob(os.path.join(SROIE_DIR, "*.txt"))):
    base_name = os.path.splitext(os.path.basename(txt_path))[0]
    img_path = os.path.join(SROIE_DIR, f"{base_name}.jpg")

    # Nếu không có file ảnh đi kèm thì bỏ qua
    if not os.path.exists(img_path):
        skipped += 1
        continue

    # Đọc kích thước ảnh (MMOCR cần thông tin width/height)
    with Image.open(img_path) as img:
        width, height = img.size

    instances = []
    # Dùng utf-8-sig để tự động bỏ các ký tự BOM ẩn ở đầu file text
    with open(txt_path, encoding="utf-8-sig") as f:
        for line in f:
            parts = line.strip().split(",", 8)
            # SROIE chuẩn có 8 tọa độ + 1 transcript
            if len(parts) < 9:
                continue
            
            try:
                coords = list(map(float, parts[:8]))
                transcript = parts[8]

                instances.append({
                    "polygon": coords,
                    "text": transcript,
                    "ignore": transcript.strip() == "###",
                })
            except ValueError:
                continue # Bỏ qua dòng nếu tọa độ bị lỗi format

    if not instances:
        skipped += 1
        continue

    data_list.append({
        # Lưu ý: Khi train MMOCR, ta sẽ copy ảnh vào folder 'images' sau
        "img_path": f"images/{base_name}.jpg", 
        "height": height,
        "width": width,
        "instances": instances,
    })

output = {
    "metainfo": {"dataset_type": "TextDetDataset", "task_name": "textdet", "category": [{"id": 0, "name": "text"}]},
    "data_list": data_list,
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False)

print(f"✅ Convert thành công: {len(data_list)} ảnh")
print(f"⚠️ Bỏ qua (thiếu ảnh/box rỗng): {skipped}")
print(f"📁 File JSON đã lưu tại: {OUTPUT_JSON}")