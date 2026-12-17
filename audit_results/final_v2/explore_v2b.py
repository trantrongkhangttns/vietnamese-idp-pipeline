"""Khám phá thêm: format bbox, labels mapping, kích thước ảnh thực."""
import json
from pathlib import Path
from PIL import Image

data = json.load(open("evaluation/raw/v2_B.json", encoding="utf-8"))

# Kiểm tra labels values
print("=== Label values có trong v2_B.json ===")
all_labels = set()
for img_name, val in data.items():
    all_labels.update(val.get("labels", []))
print(f"Tất cả label: {sorted(all_labels)}")

# Kiểm tra kích thước trong json vs ảnh thực
print("\n=== So sánh kích thước (json w,h) vs ảnh thực ===")
img_dir = Path("evaluation/set_b")
size_ok = True
for img_name, val in data.items():
    jw, jh = val["w"], val["h"]
    img_path = img_dir / img_name
    if img_path.exists():
        iw, ih = Image.open(img_path).size  # PIL: (width, height)
        match = "OK" if (jw == iw and jh == ih) else f"LỆCH!"
        if match != "OK":
            size_ok = False
        print(f"  {img_name}: json=({jw},{jh}) vs ảnh=({iw},{ih}) -> {match}")
    else:
        print(f"  {img_name}: KHÔNG TÌM THẤY ẢNH")
        size_ok = False
print(f"\nKết luận: {'TẤT CẢ KHỚP - có thể tiếp tục' if size_ok else 'CÓ LỆCH - DỪNG!'}")

# Hiển thị format bbox và ví dụ annotation
print("\n=== Ví dụ annotation hoadon1.jpg (3 box đầu) ===")
h1 = data["hoadon1.jpg"]
CLASS_MAP = {0: "SELLER", 1: "ADDRESS", 2: "TIMESTAMP", 3: "TOTAL_COST"}
for i, (ann, lbl) in enumerate(zip(h1["annotations"][:3], h1["labels"][:3])):
    print(f"  box[{i}]: bbox={ann['bbox']}, label={lbl} ({CLASS_MAP.get(lbl,'?')}), text={ann.get('text','')[:30]}")
print(f"\n  Tổng boxes hoadon1.jpg: {len(h1['annotations'])}")
print(f"  Format bbox: [x1, y1, x2, y2] in pixels (absolute coords)")
