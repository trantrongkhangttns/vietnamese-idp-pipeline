import sys, os, json
import pandas as pd
sys.path.insert(0, os.getcwd())
from evaluation.common import *

gts = load_gt_B()
outs = {s: json.load(open(f"evaluation/out/{s}_B.json", encoding="utf-8")) for s in ("v1", "v2")}

# Xử lý an toàn trường hợp thiếu cột discount trong CSV
df = pd.read_csv("evaluation/set_b.csv", dtype=str, encoding="utf-8-sig").fillna("").set_index("file")
disc = df["discount"].to_dict() if "discount" in df.columns else {}

for name, gt in gts.items():
    print(f"\n=== {name} (giảm giá: {disc.get(name, 'Không rõ')}) ===")
    print(f"  GT  total={gt['TOTAL_COST']!r}  date={gt['TIMESTAMP']!r}  seller={gt['SELLER']!r}")
    for s in ("v1", "v2"):
        p = outs[s].get(name, {}).get("pred", {})
        print(f"  {s.upper()}  total={p.get('TOTAL_COST')!r}  date={p.get('TIMESTAMP')!r}  seller={p.get('SELLER')!r}")