"""Debug: kiểm tra phân phối nhãn DBNet++ trong v2_B.json"""
import json
from collections import Counter

data = json.load(open("evaluation/raw/v2_B.json", encoding="utf-8"))
CLASS_NAMES = {0:"SELLER",1:"ADDRESS",2:"TIMESTAMP",3:"TOTAL_COST",4:"OTHER"}

print("=== Phân phối nhãn DBNet++ theo ảnh ===")
total_per_lbl = Counter()
for img, val in data.items():
    cnt = Counter(val["labels"])
    total_per_lbl.update(cnt)
    n_valid = sum(v for k,v in cnt.items() if k in {0,1,2,3})
    n_other = cnt.get(4,0)
    print(f"  {img}: valid={n_valid} (class 0-3), other(4)={n_other}, total={sum(cnt.values())}")

print(f"\n=== Tổng toàn Tập B ===")
for k in sorted(total_per_lbl):
    print(f"  Label {k} ({CLASS_NAMES.get(k,'?')}): {total_per_lbl[k]}")

# Kiểm tra chi tiết: với GT YOLO label file, bao nhiêu GT box không có DB box nào cùng class?
from pathlib import Path

LBL_DIR = Path("evaluation/set_b_bbox_labels")
IMG_DIR = Path("evaluation/set_b")
from PIL import Image

print("\n=== Chi tiết per-image: GT vs DB boxes valid (class 0-3) ===")
for img_name, val in sorted(data.items()):
    img_path = IMG_DIR / img_name
    W, H = val["w"], val["h"]
    db_valid = [(lbl, ann["bbox"]) for lbl, ann in zip(val["labels"], val["annotations"]) if lbl in {0,1,2,3}]
    
    # Read GT
    lbl_path = LBL_DIR / f"{Path(img_name).stem}.txt"
    gt_boxes = []
    if lbl_path.exists():
        for line in open(lbl_path):
            v = line.split()
            if len(v) >= 5:
                c = int(v[0])
                cx, cy, w, h = map(float, v[1:5])
                gt_boxes.append((c, [((cx-w/2)*W), ((cy-h/2)*H), ((cx+w/2)*W), ((cy+h/2)*H)]))
    
    db_cls_set = {lbl for lbl, _ in db_valid}
    gt_cls_set = {c for c, _ in gt_boxes}
    print(f"  {img_name}: GT classes={sorted(gt_cls_set)}, DB valid classes={sorted(db_cls_set)}, n_gt={len(gt_boxes)}, n_db_valid={len(db_valid)}")
