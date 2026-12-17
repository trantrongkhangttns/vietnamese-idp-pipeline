import os, sys
sys.path.insert(0, os.getcwd())
import json
from evaluation.common import load_gt_B, parse_date
from danh_gia_16_mau import normalize_text, load_gt_from_csv

gt_csv = load_gt_from_csv("evaluation/set_b.csv")
v2_b = json.load(open("evaluation/out/v2_B.json", encoding="utf-8"))

print("=== SCORING TIMESTAMP ON v2_B ===")
# Method 1: parse_date (common.py)
c1 = 0
n1 = 0
for k, gt in gt_csv.items():
    g_d = parse_date(gt['TIMESTAMP'])
    if not g_d: continue
    n1 += 1
    p = v2_b.get(k, {}).get('pred', {})
    p_d = parse_date(p.get('TIMESTAMP'))
    if p_d == g_d:
        c1 += 1
print(f"Method 1 (parse_date == g_date): {c1}/{n1} = {c1/n1*100:.1f}%")

# Method 2: exact string or substring
c2 = 0
n2 = 0
for k, gt in gt_csv.items():
    val_gt = gt['TIMESTAMP']
    if not val_gt or val_gt.lower() in ['none', '']: continue
    n2 += 1
    p = v2_b.get(k, {}).get('pred', {})
    val_pr = p.get('TIMESTAMP', '')
    if normalize_text(val_gt) == normalize_text(val_pr):
        c2 += 1
print(f"Method 2 (exact string match normalize_text): {c2}/{n2} = {c2/n2*100:.1f}%")

# Method 3: exact string or in string
c3 = 0
for k, gt in gt_csv.items():
    val_gt = gt['TIMESTAMP']
    if not val_gt or val_gt.lower() in ['none', '']: continue
    p = v2_b.get(k, {}).get('pred', {})
    val_pr = p.get('TIMESTAMP', '')
    if normalize_text(val_gt) in normalize_text(val_pr) or normalize_text(val_pr) in normalize_text(val_gt):
        c3 += 1
print(f"Method 3 (substring match): {c3}/{n2} = {c3/n2*100:.1f}%")

# Method 4: check each sample individually
for k, gt in gt_csv.items():
    val_gt = gt['TIMESTAMP']
    p = v2_b.get(k, {}).get('pred', {})
    val_pr = p.get('TIMESTAMP', '')
    g_d = parse_date(val_gt)
    p_d = parse_date(val_pr)
    print(f"{k} | GT: '{val_gt}' ({g_d}) | Pred: '{val_pr}' ({p_d}) | Match: {g_d == p_d if g_d else 'N/A'}")
