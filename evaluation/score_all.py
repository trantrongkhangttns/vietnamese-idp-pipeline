# evaluation/score_all.py
import os
import sys
import json
import statistics
import re

sys.path.insert(0, os.getcwd())
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from evaluation.common import *
from tabulate import tabulate

def evaluate(system, setname, gts):
    path = f"evaluation/out/{system}_{setname}.json"
    if not os.path.exists(path):
        return None
    out = json.load(open(path, encoding="utf-8"))
    rows = {}
    for name, rec in out.items():
        if name not in gts:
            continue
        gt, pred = gts[name], rec["pred"]
        if "error" in pred:
            pred = {}
        gt_t = gt["TOTAL_COST"]
        exact = re.fullmatch(r"\d+", gt_t or "")
        g_money, g_date = money_set(gt["TOTAL_COST"]), parse_date(gt["TIMESTAMP"])
        
        rows[name] = {
            "total_ok": ((re.sub(r"\D", "", pred.get("TOTAL_COST") or "") == gt_t) if exact
                         else (bool(money_set(pred.get("TOTAL_COST")) & g_money) if g_money else None)),
            "date_ok": (parse_date(pred.get("TIMESTAMP")) == g_date) if g_date else None,
            "seller_cer": cer(pred.get("SELLER"), gt["SELLER"]),
            "addr_cer": cer(pred.get("ADDRESS"), gt["ADDRESS"]),
            "sec": rec.get("sec", 0.0),
        }
    return rows

def agg_pct(rows, key):
    if rows is None: return "N/A"
    v = [r[key] for r in rows.values() if r[key] is not None]
    if not v: return "N/A"
    return f"{100*sum(v)/len(v):.1f}% (n={len(v)})"

def agg_cer(rows, key):
    if rows is None: return "N/A"
    v = [r[key] for r in rows.values() if r[key] is not None]
    if not v: return "N/A"
    return f"{sum(v)/len(v):.3f} (tv: {statistics.median(v):.3f})"

def show_comparison(setname, gts):
    systems = [
        ("V1 (YOLOv8 + VietOCR)", "v1"),
        ("V2 (DBNet++ + SDMGR)", "v2"),
        ("V4 (YOLO26 + LayoutLMv3)", "v4")
    ]
    res = {key: evaluate(key, setname, gts) for _, key in systems}

    headers = ["Chỉ số đánh giá"] + [label for label, _ in systems]
    table = []

    # Số lượng ảnh
    table.append(["Số lượng mẫu"] + [str(len(res[k])) if res[k] else "N/A" for _, k in systems])

    # Tốc độ trung bình
    row_avg_sec = ["Tốc độ trung bình (s/ảnh)"]
    for _, k in systems:
        if res[k] and len(res[k]) > 1:
            secs = [x["sec"] for x in list(res[k].values())[1:]]
            row_avg_sec.append(f"{sum(secs)/len(secs):.2f} s")
        else:
            row_avg_sec.append("N/A")
    table.append(row_avg_sec)

    # Tốc độ trung vị
    row_med_sec = ["Tốc độ trung vị (s/ảnh)"]
    for _, k in systems:
        if res[k] and len(res[k]) > 1:
            secs = [x["sec"] for x in list(res[k].values())[1:]]
            row_med_sec.append(f"{statistics.median(secs):.2f} s")
        else:
            row_med_sec.append("N/A")
    table.append(row_med_sec)

    # TOTAL_COST
    table.append(["Độ chính xác TOTAL_COST (%)"] + [agg_pct(res[k], "total_ok") for _, k in systems])

    # TIMESTAMP
    table.append(["Độ chính xác TIMESTAMP (%)"] + [agg_pct(res[k], "date_ok") for _, k in systems])

    # SELLER CER
    table.append(["SELLER CER (thấp = tốt)"] + [agg_cer(res[k], "seller_cer") for _, k in systems])

    # ADDRESS CER
    table.append(["ADDRESS CER (thấp = tốt)"] + [agg_cer(res[k], "addr_cer") for _, k in systems])

    print(f"\n{'='*75}")
    print(f"📊 BẢNG SO SÁNH HIỆU NĂNG TOÀN DIỆN TRÊN TẬP {setname}")
    print(f"{'='*75}")
    print(tabulate(table, headers=headers, tablefmt="grid"))
    print(f"{'='*75}\n")

if __name__ == "__main__":
    gt_A = load_gt_A()
    show_comparison("A", gt_A)

    if os.path.exists("evaluation/set_b.csv"):
        gt_B = load_gt_B()
        show_comparison("B", gt_B)

