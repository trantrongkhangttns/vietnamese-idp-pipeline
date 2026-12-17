import sys, os, json
sys.path.insert(0, os.getcwd())
from evaluation.common import *

gts = load_gt_A()
outs = {s: json.load(open(f"evaluation/out/{s}_A.json", encoding="utf-8")) for s in ("v1", "v2")}

for s, d in outs.items():
    errs = [k for k, v in d.items() if "error" in v["pred"]]
    print(f"{s}: {len(d)} ảnh, {len(errs)} lỗi", errs[:3])

def total_ok(pred, gt):
    g = money_set(gt["TOTAL_COST"])
    return bool(money_set(pred.get("TOTAL_COST")) & g) if g else None

common = [n for n in outs["v1"] if n in outs["v2"]]
only_v1 = [n for n in common if total_ok(outs["v1"][n]["pred"], gts[n]) and total_ok(outs["v2"][n]["pred"], gts[n]) is False]
only_v2 = [n for n in common if total_ok(outs["v2"][n]["pred"], gts[n]) and total_ok(outs["v1"][n]["pred"], gts[n]) is False]
print("TOTAL_COST: chỉ V1 đúng:", len(only_v1), "| chỉ V2 đúng:", len(only_v2))
print("ví dụ chỉ V2 đúng:", only_v2[:5])