import os, sys
sys.path.insert(0, os.getcwd())
import json
import re
from evaluation.common import *

def check_perfect(out_file, set_name='A'):
    gts = load_gt_A() if set_name == 'A' else load_gt_B()
    with open(out_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    strict_perfect = 0
    relaxed_perfect = 0
    relaxed_cer01 = 0
    relaxed_cer02 = 0
    total = len(gts)
    
    for name, gt in gts.items():
        if name not in data:
            continue
        rec = data[name]
        pred = rec.get('pred', {})
        if 'error' in pred:
            pred = {}
            
        s_ok = (pred.get('SELLER') or '').strip() == (gt.get('SELLER') or '').strip()
        a_ok = (pred.get('ADDRESS') or '').strip() == (gt.get('ADDRESS') or '').strip()
        t_ok = (pred.get('TIMESTAMP') or '').strip() == (gt.get('TIMESTAMP') or '').strip()
        c_ok = (pred.get('TOTAL_COST') or '').strip() == (gt.get('TOTAL_COST') or '').strip()
        if s_ok and a_ok and t_ok and c_ok:
            strict_perfect += 1
            
        gt_t = gt.get("TOTAL_COST")
        exact_t = re.fullmatch(r"\d+", gt_t or "")
        g_money = money_set(gt_t)
        p_t = pred.get("TOTAL_COST")
        if exact_t:
            cost_pass = (re.sub(r"\D", "", p_t or "") == gt_t)
        else:
            cost_pass = bool(money_set(p_t) & g_money) if g_money else (p_t is None and gt_t is None)
            
        g_date = parse_date(gt.get("TIMESTAMP"))
        p_date = parse_date(pred.get("TIMESTAMP"))
        date_pass = (p_date == g_date) if g_date else True
        
        s_cer = cer(pred.get("SELLER"), gt.get("SELLER"))
        a_cer = cer(pred.get("ADDRESS"), gt.get("ADDRESS"))
        s_val = s_cer if s_cer is not None else 0.0
        a_val = a_cer if a_cer is not None else 0.0
        
        if s_val == 0.0 and a_val == 0.0 and cost_pass and date_pass:
            relaxed_perfect += 1
        if s_val <= 0.1 and a_val <= 0.1 and cost_pass and date_pass:
            relaxed_cer01 += 1
        if s_val <= 0.2 and a_val <= 0.2 and cost_pass and date_pass:
            relaxed_cer02 += 1

    print(f"File: {out_file} (Set {set_name}, total GT={total})")
    print(f"  Strict perfect (exact 4 fields): {strict_perfect}/{total} = {strict_perfect/total*100:.2f}%")
    print(f"  Relaxed (date/cost ok & CER=0.0): {relaxed_perfect}/{total} = {relaxed_perfect/total*100:.2f}%")
    print(f"  Relaxed (date/cost ok & CER<=0.1): {relaxed_cer01}/{total} = {relaxed_cer01/total*100:.2f}%")
    print(f"  Relaxed (date/cost ok & CER<=0.2): {relaxed_cer02}/{total} = {relaxed_cer02/total*100:.2f}%")

for f in ["evaluation/out/v1_A.json", "evaluation/out/v2_A.json", "evaluation/out/v2new_A.json", "evaluation/out/v4_A.json"]:
    if os.path.exists(f):
        check_perfect(f, 'A')

for f in ["evaluation/out/v1_B.json", "evaluation/out/v2_B.json", "evaluation/out/v2new_B.json", "evaluation/out/v4_B.json"]:
    if os.path.exists(f):
        check_perfect(f, 'B')
