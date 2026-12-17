import sys, os, json, re
sys.path.insert(0, os.getcwd())
from evaluation.common import *
import app.postprocess_v2 as pp
def is_sdmgr_failed(text):
    if not text:
        return True
    # Bỏ hết dấu phẩy, chấm, khoảng trắng để kiểm tra số
    clean_text = re.sub(r"[.,\sđđd]", "", text.lower())
    
    # Nếu chứa chữ cái -> Tạch
    if not clean_text.isdigit():
        return True
        
    # Thêm Sanity Check (Chặn số quá nhỏ hoặc quá khổng lồ)
    try:
        val = int(clean_text)
        # Nếu bé hơn 5.000đ (như ca 2.069đ) hoặc lớn hơn 50 triệu -> Tạch
        if val < 5000 or val > 50000000:
            return True
    except:
        return True
        
    return False
def metrics(pred, gt):
    gtt = gt["TOTAL_COST"] or ""
    g_money, g_date = money_set(gtt), parse_date(gt["TIMESTAMP"])
    pt = pred.get("TOTAL_COST") or ""
    if re.fullmatch(r"\d+", gtt):
        total_ok = re.sub(r"\D", "", pt) == gtt
    else:
        total_ok = bool(money_set(pt) & g_money) if g_money else None
    return {"total_ok": total_ok,
            "date_ok": (parse_date(pred.get("TIMESTAMP")) == g_date) if g_date else None,
            "seller_cer": cer(pred.get("SELLER"), gt["SELLER"]),
            "addr_cer": cer(pred.get("ADDRESS"), gt["ADDRESS"])}

def agg(rows, key, pct):
    v = [r[key] for r in rows.values() if r[key] is not None]
    if not v: return "-"
    return f"{100*sum(v)/len(v):.1f}%" if pct else f"{sum(v)/len(v):.3f}"
def apply_hybrid(raw, old_preds, gts, **kw):
    rows_hybrid = {}
    for name, r in raw.items():
        if name not in gts or name not in old_preds: continue
        
        # 1. Lấy kết quả gốc của SDMGR (từ file JSON cũ)
        sdmgr_pred = old_preds[name]["pred"]
        sdmgr_total = sdmgr_pred.get("TOTAL_COST")
        
        # 2. Sinh kết quả từ Luật
        rule_pred = pp.extract_fields(r["annotations"], r["labels"], r["w"], r["h"], **kw) if r else {}
        
        # 3. Logic Hybrid: Nếu SDMGR fail -> Dùng Luật, ngược lại -> Giữ nguyên SDMGR
        hybrid_pred = sdmgr_pred.copy()
        if is_sdmgr_failed(sdmgr_total):
            hybrid_pred["TOTAL_COST"] = rule_pred.get("TOTAL_COST")
            
        rows_hybrid[name] = metrics(hybrid_pred, gts[name])
    return rows_hybrid
def apply(raw, gts, **kw):
    rows, preds = {}, {}
    for name, r in raw.items():
        if name not in gts: continue
        pred = pp.extract_fields(r["annotations"], r["labels"], r["w"], r["h"], **kw) if r else {}
        preds[name] = {"pred": pred, "sec": 0}
        rows[name] = metrics(pred, gts[name])
    return rows, preds

for setname, gts in (("A", load_gt_A()), ("B", load_gt_B())):
    rp = f"evaluation/raw/v2_{setname}.json"
    if not os.path.exists(rp): continue
    raw = json.load(open(rp, encoding="utf-8"))
    old = json.load(open(f"evaluation/out/v2_{setname}.json", encoding="utf-8"))
    
    # Tính toán các phiên bản
    rows_old = {n: metrics(old[n]["pred"], gts[n]) for n in raw if n in gts and n in old}
    rows_new, preds_new = apply(raw, gts)
    rows_abl, _ = apply(raw, gts, use_labels=False)
    rows_hybrid = apply_hybrid(raw, old, gts) # Chạy luồng Hybrid
    
    json.dump(preds_new, open(f"evaluation/out/v2new_{setname}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    
    # In báo cáo tổng hợp
    print(f"\n=== Tập {setname} ===")
    print(f"{'Chỉ số':15}{'V2 thuần':>15}{'V2 Hybrid (Tối ưu)':>22}{'Luật (Vỡ trận)':>20}{'Luật, no SDMGR':>20}")
    
    for label, key, pct in [("Tiền đúng", "total_ok", True), ("Ngày đúng", "date_ok", True),
                            ("SELLER CER", "seller_cer", False), ("ADDRESS CER", "addr_cer", False)]:
        # Riêng SELLER, ADDRESS, NGÀY thì Hybrid lấy nguyên gốc từ V2 thuần (vì luật chỉ can thiệp Tiền)
        hybrid_val = agg(rows_hybrid, key, pct) if key == "total_ok" else agg(rows_old, key, pct)
        
        print(f"{label:15}{agg(rows_old,key,pct):>15}{hybrid_val:>22}{agg(rows_new,key,pct):>20}{agg(rows_abl,key,pct):>20}")
    
    # In chi tiết các ca Tiền được cứu/làm hỏng bởi Hybrid
    up = [n for n in rows_hybrid if rows_hybrid[n]["total_ok"] and rows_old.get(n, {}).get("total_ok") is False]
    down = [n for n in rows_hybrid if rows_hybrid[n]["total_ok"] is False and rows_old.get(n, {}).get("total_ok")]
    print(f"\nHYBRID TỔNG TIỀN: Cứu được {len(up)} ảnh, làm hỏng {len(down)} ảnh so với V2 thuần.")
    if up: print("  -> Đã cứu:", up[:5])
    if down: print("  -> Bị hỏng:", down[:5])
    
    if setname == "B":
        print("\nChi tiết các ảnh Tập B vẫn còn sai Tổng tiền sau Hybrid:")
        for n, r in rows_hybrid.items():
            if r["total_ok"] is False:
                # Tìm text tổng tiền hybrid đã dự đoán để đối chiếu
                pred_val = old[n]["pred"].get("TOTAL_COST")
                if is_sdmgr_failed(pred_val): 
                    pred_val = preds_new[n]["pred"].get("TOTAL_COST")
                print(f"  {n}: Đáp án {gts[n]['TOTAL_COST']!r} / Mô hình đoán {pred_val!r}")