import os, sys
sys.path.insert(0, os.getcwd())
import json
from evaluation.common import load_gt_B, parse_date

gt_B = load_gt_B()

for fname in ["v2_B.json", "v2new_B.json"]:
    path = os.path.join("evaluation/out", fname)
    if not os.path.exists(path):
        continue
    data = json.load(open(path, encoding='utf-8'))
    date_matches = 0
    total_valid_dates = 0
    details = []
    for name, gt in gt_B.items():
        g_date = parse_date(gt.get("TIMESTAMP"))
        if not g_date:
            continue
        total_valid_dates += 1
        rec = data.get(name, {})
        pred = rec.get("pred", {})
        p_date = parse_date(pred.get("TIMESTAMP"))
        ok = (p_date == g_date)
        if ok:
            date_matches += 1
        details.append((name, gt.get("TIMESTAMP"), pred.get("TIMESTAMP"), ok))
    print(f"=== {fname} ===")
    print(f"Matches: {date_matches}/{total_valid_dates} = {100*date_matches/total_valid_dates:.1f}%")
    for d in details:
        if not d[3]:
            print(f"  FAIL: {d[0]} | GT: {d[1]} | Pred: {d[2]}")
