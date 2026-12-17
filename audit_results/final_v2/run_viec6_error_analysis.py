"""
Việc 6 (CPU): Phân tích nguồn lỗi cho cấu hình (a) P1' và (d) P3 trên test và Tập B,
cho 3 trường TOTAL_COST, TIMESTAMP, ADDRESS.
Dùng ĐÚNG detector Việc 3 (runs_v2/v2_v26n_s0/weights/best.pt, conf=0.5) + Base VietOCR.
Định nghĩa "sai" cố định trước:
  - TOTAL_COST: total_ok == False (khác đáp án sau chuẩn hóa check_total_cost_match)
  - TIMESTAMP:  date_ok == False (khác đáp án sau chuẩn hóa check_timestamp_match)
  - ADDRESS:    addr_cer > 0.3
Nhóm lỗi (duy nhất 1 nhóm cho mỗi ảnh sai):
  (1) YOLO không có khung nào cùng lớp đạt IoU >= 0.5 với đáp án của lớp đó (bỏ sót vùng)
  (2) Có khung IoU >= 0.5 nhưng chuỗi OCR đọc sai
  (3) OCR đọc đúng (kể cả khác định dạng) nhưng bước trích xuất/chuẩn hóa chọn hoặc xử lý sai
"""
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from PIL import Image
from ultralytics import YOLO
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor

sys.path.insert(0, os.getcwd())
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from audit_results.final_v2.run_viec3_ablation import (
    check_total_cost_match,
    check_timestamp_match,
    compute_cer,
)
from audit_results.final_v2.predict_v4_ablation import clean_total_cost

OUT_DIR = Path("audit_results/final_v2")
PREDS_DIR = OUT_DIR / "preds"
YOLO_WEIGHTS = "runs_v2/v2_v26n_s0/weights/best.pt"
CONF = 0.5
FIELDS_V6 = [("TOTAL_COST", 3), ("TIMESTAMP", 2), ("ADDRESS", 1)]

def iou_abs(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2]-a[0])*max(0.0, a[3]-a[1]) + max(0.0, b[2]-b[0])*max(0.0, b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def read_gt_boxes(lbl_path, W, H):
    out = defaultdict(list)
    if Path(lbl_path).exists():
        for line in open(lbl_path, encoding="utf-8"):
            v = line.split()
            if len(v) >= 5:
                c = int(v[0])
                cx, cy, bw, bh = map(float, v[1:5])
                out[c].append([(cx - bw/2)*W, (cy - bh/2)*H, (cx + bw/2)*W, (cy + bh/2)*H])
    return out

def is_error(field, scores):
    if field == "TOTAL_COST":
        return scores["total_ok"] is False
    if field == "TIMESTAMP":
        return scores["date_ok"] is False
    if field == "ADDRESS":
        return scores["addr_cer"] is not None and scores["addr_cer"] > 0.3
    return False

def is_ocr_correct(field, ocr_texts, gt_text):
    if not ocr_texts:
        return False
    joined = " ".join(ocr_texts).strip()
    if field == "TOTAL_COST":
        if check_total_cost_match(joined, gt_text):
            return True
        c = clean_total_cost(joined)
        if c and check_total_cost_match(c, gt_text):
            return True
        return any(check_total_cost_match(t, gt_text) for t in ocr_texts)
    if field == "TIMESTAMP":
        if check_timestamp_match(joined, gt_text):
            return True
        return any(check_timestamp_match(t, gt_text) for t in ocr_texts)
    if field == "ADDRESS":
        cer = compute_cer(joined, gt_text)
        return cer is not None and cer <= 0.3
    return False

def main():
    print("Đang nạp YOLO (v2_v26n_s0) và Base VietOCR trên CPU...", flush=True)
    yolo = YOLO(YOLO_WEIGHTS)
    ocr_cfg = Cfg.load_config_from_name("vgg_transformer")
    ocr_cfg["device"] = "cpu"
    vietocr = Predictor(ocr_cfg)

    splits = [
        ("test", Path("dataset_split/images/test"), Path("dataset_split/labels/test")),
        ("B", Path("evaluation/set_b"), Path("evaluation/set_b_bbox_labels")),
    ]
    cfgs = ["a_p1_prime", "d_p3_full"]

    all_rows = []
    summary_table = {}

    for sp_name, img_dir, lbl_dir in splits:
        preds_map = {
            c: json.load(open(PREDS_DIR / f"{sp_name}_{c}.json", encoding="utf-8"))
            for c in cfgs
        }
        names = sorted(preds_map["a_p1_prime"].keys())

        # Tìm tập ảnh có ít nhất 1 lỗi ở (a) hoặc (d) trên 3 trường
        err_imgs = set()
        for name in names:
            for c in cfgs:
                sc = preds_map[c][name]["scores"]
                if any(is_error(f, sc) for f, _ in FIELDS_V6):
                    err_imgs.add(name)

        print(f"\n[{sp_name}] Tổng ảnh: {len(names)} | Ảnh có >=1 lỗi cần chạy OCR kiểm tra: {len(err_imgs)}", flush=True)

        # Chạy YOLO conf=0.5 + OCR trên các box khớp GT IoU>=0.5 cho từng ảnh lỗi
        cache = {}
        for idx, name in enumerate(sorted(err_imgs), 1):
            img_path = img_dir / name
            img_cv = cv2.imread(str(img_path))
            H, W = img_cv.shape[:2]
            gt_boxes = read_gt_boxes(lbl_dir / f"{Path(name).stem}.txt", W, H)

            res = yolo(img_cv, conf=CONF, verbose=False)[0]
            y_boxes = defaultdict(list)
            for b in res.boxes:
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                x1, y1, x2, y2 = max(0, x1-2), max(0, y1-2), min(W, x2+2), min(H, y2+2)
                cls_id = int(b.cls[0])
                y_boxes[cls_id].append([x1, y1, x2, y2])

            field_diag = {}
            for f_name, cls_id in FIELDS_V6:
                g_list = gt_boxes.get(cls_id, [])
                p_list = sorted(y_boxes.get(cls_id, []), key=lambda bx: (bx[1], bx[0]))
                matched = [pb for pb in p_list if any(iou_abs(pb, gb) >= 0.5 for gb in g_list)]
                if not matched:
                    field_diag[f_name] = {"has_iou05": False, "ocr_texts": []}
                else:
                    txts = []
                    for bx in matched:
                        crop = img_cv[bx[1]:bx[3], bx[0]:bx[2]]
                        if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
                            continue
                        pil_c = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                        t = vietocr.predict(pil_c).strip()
                        if t:
                            txts.append(t)
                    field_diag[f_name] = {"has_iou05": True, "ocr_texts": txts}
            cache[name] = field_diag
            if idx % 20 == 0 or idx == len(err_imgs):
                print(f"  [{sp_name}] {idx}/{len(err_imgs)} ảnh lỗi", flush=True)

        # Phân loại từng lỗi
        for c in cfgs:
            for f_name, _ in FIELDS_V6:
                counts = Counter()
                examples = defaultdict(list)
                n_eval = 0
                n_err = 0
                for name in names:
                    rec = preds_map[c][name]
                    sc = rec["scores"]
                    # Kiểm tra có GT hợp lệ không
                    if f_name == "TOTAL_COST" and sc["total_ok"] is None: continue
                    if f_name == "TIMESTAMP" and sc["date_ok"] is None: continue
                    if f_name == "ADDRESS" and sc["addr_cer"] is None: continue
                    n_eval += 1
                    if not is_error(f_name, sc):
                        continue
                    n_err += 1
                    diag = cache[name][f_name]
                    gt_val = rec["gt"].get(f_name, "")
                    pred_val = rec["pred"].get(f_name, "")
                    if not diag["has_iou05"]:
                        grp = "1_YOLO_miss"
                    elif is_ocr_correct(f_name, diag["ocr_texts"], gt_val):
                        grp = "3_Extract_or_Norm"
                    else:
                        grp = "2_OCR_wrong"
                    counts[grp] += 1
                    ex = {
                        "image": str(img_dir / name).replace("\\", "/"),
                        "gt": gt_val,
                        "pred": pred_val,
                        "ocr_matched": " | ".join(diag["ocr_texts"]),
                    }
                    examples[grp].append(ex)
                    all_rows.append({
                        "config": c, "split": sp_name, "field": f_name,
                        "image": ex["image"], "group": grp,
                        "gt": gt_val, "pred": pred_val, "ocr_matched": ex["ocr_matched"],
                    })

                top_grp = max(["1_YOLO_miss", "2_OCR_wrong", "3_Extract_or_Norm"], key=lambda g: counts[g]) if n_err else None
                key = f"{c}|{sp_name}|{f_name}"
                summary_table[key] = {
                    "config": c, "split": sp_name, "field": f_name,
                    "n_eval": n_eval, "n_err": n_err,
                    "g1_yolo_miss": counts["1_YOLO_miss"],
                    "g2_ocr_wrong": counts["2_OCR_wrong"],
                    "g3_extract_norm": counts["3_Extract_or_Norm"],
                    "top_group": top_grp,
                    "top3_examples": examples[top_grp][:3] if top_grp else [],
                }

    csv_out = OUT_DIR / "viec6_error_analysis.csv"
    with open(csv_out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["config", "split", "field", "image", "group", "gt", "pred", "ocr_matched"])
        w.writeheader()
        w.writerows(all_rows)

    json_out = OUT_DIR / "viec6_error_summary.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary_table, f, ensure_ascii=False, indent=2)

    print("\n=== BẢNG PHÂN TÍCH NGUỒN LỖI (VIỆC 6) ===")
    print(f"{'Cấu hình':<11}|{'Tập':<4}|{'Trường':<10}|{'Sai/Eval':>8}|{'(1)YOLO miss':>13}|{'(2)OCR sai':>12}|{'(3)Trích/Chuẩn':>15}")
    print("-" * 80)
    for k, v in summary_table.items():
        ne = max(1, v["n_err"])
        g1 = f"{v['g1_yolo_miss']}({100*v['g1_yolo_miss']/ne:.0f}%)"
        g2 = f"{v['g2_ocr_wrong']}({100*v['g2_ocr_wrong']/ne:.0f}%)"
        g3 = f"{v['g3_extract_norm']}({100*v['g3_extract_norm']/ne:.0f}%)"
        print(f"{v['config']:<11}|{v['split']:<4}|{v['field']:<10}|{v['n_err']:>3}/{v['n_eval']:<4}|{g1:>13}|{g2:>12}|{g3:>15}")

if __name__ == "__main__":
    main()
