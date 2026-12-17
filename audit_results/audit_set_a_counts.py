import os, sys
sys.path.insert(0, os.getcwd())
import pandas as pd
import ast
from evaluation.common import *

img_dir = "dataset/images/val"
all_files = sorted(os.listdir(img_dir))
print(f"Total files in {img_dir}: {len(all_files)}")

df = pd.read_csv("mcocr_raw_data/mcocr_train_df.csv").set_index("img_id")
print(f"Total rows in mcocr_train_df.csv: {len(df)}")

in_df = []
not_in_df = []
for f in all_files:
    if f in df.index:
        in_df.append(f)
    else:
        not_in_df.append(f)

print(f"Files in val dir and in CSV: {len(in_df)}")
print(f"Files in val dir BUT NOT in CSV: {len(not_in_df)} -> {not_in_df}")

# Now check load_gt_A conditions
valid_gt_A = {}
corrupted_gt = []
for name in in_df:
    row = df.loc[name]
    if row[["anno_labels", "anno_texts", "anno_polygons"]].isna().any():
        corrupted_gt.append((name, "isna"))
        continue
    labels = row["anno_labels"].split("|||")
    texts = row["anno_texts"].split("|||")
    try:
        polys = ast.literal_eval(row["anno_polygons"])
    except Exception as e:
        corrupted_gt.append((name, f"eval error: {e}"))
        continue
    if not (len(labels) == len(texts) == len(polys)):
        corrupted_gt.append((name, f"length mismatch: {len(labels)} vs {len(texts)} vs {len(polys)}"))
        continue
    valid_gt_A[name] = True

print(f"Valid GT A images (used by load_gt_A): {len(valid_gt_A)}")
print(f"Corrupted/excluded from load_gt_A: {len(corrupted_gt)} -> {corrupted_gt}")

# Now check field availability in load_gt_A
gt_A = load_gt_A()
n_seller = sum(1 for g in gt_A.values() if g.get("SELLER"))
n_address = sum(1 for g in gt_A.values() if g.get("ADDRESS"))
n_timestamp = sum(1 for g in gt_A.values() if g.get("TIMESTAMP"))
n_total_cost = sum(1 for g in gt_A.values() if g.get("TOTAL_COST"))
n_parsed_date = sum(1 for g in gt_A.values() if parse_date(g.get("TIMESTAMP")))
n_money_set = sum(1 for g in gt_A.values() if money_set(g.get("TOTAL_COST")))

print(f"\nGT field counts on {len(gt_A)} images:")
print(f"  SELLER non-empty: {n_seller}")
print(f"  ADDRESS non-empty: {n_address}")
print(f"  TIMESTAMP non-empty: {n_timestamp}")
print(f"  TIMESTAMP parse_date valid: {n_parsed_date}")
print(f"  TOTAL_COST non-empty: {n_total_cost}")
print(f"  TOTAL_COST money_set non-empty (or exact digit): {n_money_set}")
