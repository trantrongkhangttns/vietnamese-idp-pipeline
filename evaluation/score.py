import os, sys, json, statistics
sys.path.insert(0, os.getcwd())
from evaluation.common import *

def evaluate(system, setname, gts):
    path = f"evaluation/out/{system}_{setname}.json"
    if not os.path.exists(path):
        return None
    out = json.load(open(path, encoding="utf-8"))
    rows = {}
    for name, rec in out.items():
        # Đưa dòng gán gt, pred lên đầu tiên
        gt, pred = gts[name], rec["pred"]
        if "error" in pred: pred = {}
        
        # Sau đó mới gọi lấy TOTAL_COST
        gt_t = gt["TOTAL_COST"]
        exact = re.fullmatch(r"\d+", gt_t or "")
        g_money, g_date = money_set(gt["TOTAL_COST"]), parse_date(gt["TIMESTAMP"])
        
        rows[name] = {
            "total_ok": ((re.sub(r"\D", "", pred.get("TOTAL_COST") or "") == gt_t) if exact
                         else (bool(money_set(pred.get("TOTAL_COST")) & g_money) if g_money else None)),
            "date_ok": (parse_date(pred.get("TIMESTAMP")) == g_date) if g_date else None,
            "seller_cer": cer(pred.get("SELLER"), gt["SELLER"]),
            "addr_cer": cer(pred.get("ADDRESS"), gt["ADDRESS"]),
            "sec": rec["sec"],
        }
    return rows

def agg(rows, key, kind):
    if rows is None: return "-"
    v = [r[key] for r in rows.values() if r[key] is not None]
    if not v: return "-"
    return f"{100*sum(v)/len(v):.1f}% (n={len(v)})" if kind == "pct" else f"{sum(v)/len(v):.3f} / trung vị {statistics.median(v):.3f} (n={len(v)})"

def show(setname, gts):
    res = {s: evaluate(s, setname, gts) for s in ("v1", "v2")}
    if all(r is None for r in res.values()): return
    print(f"\n=== Tập {setname} ===")
    print(f"{'Chỉ số':26}{'V1':>20}{'V2':>20}")
    for label, key, kind in [("TOTAL_COST đúng", "total_ok", "pct"), ("TIMESTAMP đúng ngày", "date_ok", "pct"),
                             ("SELLER CER (thấp = tốt)", "seller_cer", "mean"), ("ADDRESS CER (thấp = tốt)", "addr_cer", "mean")]:
        print(f"{label:26}{agg(res['v1'], key, kind):>20}{agg(res['v2'], key, kind):>20}")
    secs = {s: ("-" if r is None or len(r) < 2 else f"{statistics.median([x['sec'] for x in list(r.values())[1:]]):.1f} s") for s, r in res.items()}
    print(f"{'Giây/ảnh (trung vị)':26}{secs['v1']:>20}{secs['v2']:>20}")

show("A", load_gt_A())
if os.path.exists("evaluation/set_b.csv"):
    show("B", load_gt_B())