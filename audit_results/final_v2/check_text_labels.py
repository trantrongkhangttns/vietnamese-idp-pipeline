"""
Việc 1: Kiểm tra nhãn chữ cho đánh giá end-to-end.
Nguồn nhãn chữ: mcocr_raw_data/mcocr_train_df.csv (giống load_gt_A trong evaluation/common.py)
Với val mới (176 ảnh) và test mới (175 ảnh): bao nhiêu ảnh có nhãn chữ trong CSV?
"""
import csv, os, ast, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import pandas as pd
from pathlib import Path

CSV = Path("mcocr_raw_data/mcocr_train_df.csv")
MANIFEST = Path("dataset_split/split_manifest.csv")
FIELDS = ["SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST"]

df = pd.read_csv(CSV).set_index("img_id")
manifest = pd.read_csv(MANIFEST)

results = {}
for split in ["val", "test"]:
    imgs = manifest[manifest["split"] == split]["image"].tolist()
    has_label = {f: 0 for f in FIELDS}
    all_fields = 0
    total = 0
    for name in imgs:
        total += 1
        if name not in df.index:
            continue
        row = df.loc[name]
        if row[["anno_labels", "anno_texts", "anno_polygons"]].isna().any():
            continue
        try:
            labels = row["anno_labels"].split("|||")
            texts = row["anno_texts"].split("|||")
        except:
            continue
        label_set = set(labels)
        for f in FIELDS:
            if f in label_set:
                has_label[f] += 1
        if any(f in label_set for f in FIELDS):
            all_fields += 1
    results[split] = {"total": total, "any_field": all_fields, "per_field": has_label}

for split, r in results.items():
    print(f"\n=== {split.upper()} (n={r['total']}) ===")
    print(f"  Có ít nhất 1 trường nhãn chữ: {r['any_field']} / {r['total']}")
    for f, cnt in r["per_field"].items():
        print(f"  {f}: {cnt}")

# Kiểm tra ảnh nào có prefix mcocr_public_ (loại mà load_gt_A đọc được)
print("\n=== Phân loại ảnh theo tiền tố ===")
for split in ["val", "test"]:
    imgs = manifest[manifest["split"] == split]["image"].tolist()
    mcocr = [n for n in imgs if n.startswith("mcocr_public_")]
    hoadon = [n for n in imgs if not n.startswith("mcocr_public_")]
    print(f"  {split}: mcocr_public_ = {len(mcocr)}, hoadon* = {len(hoadon)}, total = {len(imgs)}")
