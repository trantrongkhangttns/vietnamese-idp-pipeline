# audit_results/bbox_study/eval_bbox_fair.py
import os
import sys
import json
import ast
import cv2
import glob
import numpy as np
import pandas as pd
from shapely.geometry import box
from shapely.ops import unary_union
from ultralytics import YOLO
from tabulate import tabulate

sys.path.insert(0, os.getcwd())
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

CLASS_MAP = {0: "SELLER", 1: "ADDRESS", 2: "TIMESTAMP", 3: "TOTAL_COST"}
REV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}

def compute_box_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    areaB = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0

def match_boxes_1to1(gt_list, pred_list, iou_thresh=0.5, class_aware=False):
    matched = 0
    used_pred = set()
    per_class_gt = {c: 0 for c in CLASS_MAP.values()}
    per_class_hit = {c: 0 for c in CLASS_MAP.values()}

    for g in gt_list:
        g_cls = CLASS_MAP.get(g['cls'], g['cls'])
        per_class_gt[g_cls] += 1
        best_iou = 0.0
        best_idx = -1
        for idx, p in enumerate(pred_list):
            if idx in used_pred:
                continue
            if class_aware:
                p_cls = CLASS_MAP.get(p.get('cls'), p.get('cls'))
                if p_cls != g_cls:
                    continue
            iou = compute_box_iou(g['box'], p['box'])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_iou >= iou_thresh:
            matched += 1
            used_pred.add(best_idx)
            per_class_hit[g_cls] += 1

    return matched, per_class_hit, per_class_gt, len(used_pred)

def evaluate_region_coverage(gt_list, pred_list, class_aware=False):
    hits_coverage = 0
    hits_merged_iou = 0
    per_class_cov_hit = {c: 0 for c in CLASS_MAP.values()}
    per_class_merged_hit = {c: 0 for c in CLASS_MAP.values()}
    per_class_gt = {c: 0 for c in CLASS_MAP.values()}
    coverage_values = []

    for g in gt_list:
        g_cls = CLASS_MAP.get(g['cls'], g['cls'])
        per_class_gt[g_cls] += 1
        gx1, gy1, gx2, gy2 = g['box']
        g_poly = box(gx1, gy1, gx2, gy2)
        g_area = g_poly.area
        if g_area <= 0:
            continue

        candidate_polys = []
        candidate_boxes = []
        for p in pred_list:
            if class_aware:
                p_cls = CLASS_MAP.get(p.get('cls'), p.get('cls'))
                if p_cls != g_cls:
                    continue
            px1, py1, px2, py2 = p['box']
            p_poly = box(px1, py1, px2, py2)
            p_area = p_poly.area
            if p_area <= 0:
                continue

            inter_area = g_poly.intersection(p_poly).area
            # Check if >= 50% of pred area is inside GT
            if (inter_area / p_area) >= 0.5:
                candidate_polys.append(p_poly)
                candidate_boxes.append([px1, py1, px2, py2])

        if not candidate_polys:
            coverage_values.append(0.0)
            continue

        union_p = unary_union(candidate_polys)
        inter_union_area = g_poly.intersection(union_p).area
        cov = inter_union_area / g_area
        coverage_values.append(cov)

        if cov >= 0.8:
            hits_coverage += 1
            per_class_cov_hit[g_cls] += 1

        min_x = min(b[0] for b in candidate_boxes)
        min_y = min(b[1] for b in candidate_boxes)
        max_x = max(b[2] for b in candidate_boxes)
        max_y = max(b[3] for b in candidate_boxes)
        merged_box = [min_x, min_y, max_x, max_y]
        box_iou = compute_box_iou(merged_box, g['box'])
        
        union_total_area = g_poly.union(union_p).area
        poly_iou = (inter_union_area / union_total_area) if union_total_area > 0 else 0.0

        if box_iou >= 0.5 or poly_iou >= 0.5:
            hits_merged_iou += 1
            per_class_merged_hit[g_cls] += 1

    return {
        "hits_coverage": hits_coverage,
        "hits_merged_iou": hits_merged_iou,
        "mean_coverage": float(np.mean(coverage_values)) if coverage_values else 0.0,
        "per_class_cov_hit": per_class_cov_hit,
        "per_class_merged_hit": per_class_merged_hit,
        "per_class_gt": per_class_gt
    }

def compute_pred_inside_gt_rate(gt_list, pred_list):
    if not pred_list or not gt_list:
        return 0.0
    gt_polys = [box(*g['box']) for g in gt_list if box(*g['box']).area > 0]
    gt_union = unary_union(gt_polys)
    
    inside_count = 0
    for p in pred_list:
        p_poly = box(*p['box'])
        p_area = p_poly.area
        if p_area <= 0:
            continue
        inter = gt_union.intersection(p_poly).area
        if (inter / p_area) >= 0.5:
            inside_count += 1
    return (inside_count / len(pred_list)) * 100.0

# ================= DATA LOADERS =================

def load_data_set_b():
    hd_dir = "dataset/Hd"
    yolo_model = YOLO("weights/best_yolo26.pt")
    dbnet_raw = json.load(open("evaluation/raw/v2_B.json", encoding="utf-8"))

    txt_files = sorted(glob.glob(os.path.join(hd_dir, "hoad*.txt")))
    if os.path.exists(os.path.join(hd_dir, "hoan7.txt")) and os.path.join(hd_dir, "hoan7.txt") not in txt_files:
        txt_files.append(os.path.join(hd_dir, "hoan7.txt"))

    dataset = []
    for txt_path in txt_files:
        stem = os.path.splitext(os.path.basename(txt_path))[0]
        img_name = "hoadon7.jpg" if stem == "hoan7" else f"{stem}.jpg"
        
        im_path = None
        for ext in [".jpg", ".webp", ".png", ".jpeg"]:
            cand = os.path.join(hd_dir, stem + ext)
            if os.path.exists(cand):
                im_path = cand
                break
        if not im_path:
            continue

        img_cv = cv2.imread(im_path)
        if img_cv is None:
            continue
        h, w = img_cv.shape[:2]

        gt_boxes = []
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:5])
                    x1 = int((xc - bw / 2.0) * w)
                    y1 = int((yc - bh / 2.0) * h)
                    x2 = int((xc + bw / 2.0) * w)
                    y2 = int((yc + bh / 2.0) * h)
                    gt_boxes.append({"box": [max(0, x1), max(0, y1), min(w, x2), min(h, y2)], "cls": cls_id})

        if not gt_boxes:
            continue

        # YOLO prediction (conf=0.35)
        yolo_res = yolo_model(img_cv, conf=0.35, verbose=False)[0]
        y_boxes = []
        for b in yolo_res.boxes:
            xyxy = [int(x) for x in b.xyxy[0]]
            cls_id = int(b.cls[0])
            conf_val = float(b.conf[0])
            y_boxes.append({"box": xyxy, "cls": cls_id, "conf": conf_val})

        # DBNet++ raw & KIE
        all_db_boxes = []
        kie_db_boxes = []
        if img_name in dbnet_raw:
            annos = dbnet_raw[img_name].get("annotations", [])
            labels = dbnet_raw[img_name].get("labels", [])
            for a, l in zip(annos, labels):
                b = list(map(int, a["bbox"]))
                all_db_boxes.append({"box": b, "cls": "RAW_TEXT"})
                if l in [0, 1, 2, 3]:
                    kie_db_boxes.append({"box": b, "cls": l})

        dataset.append({
            "name": img_name,
            "gt": gt_boxes,
            "yolo": y_boxes,
            "dbnet_all": all_db_boxes,
            "dbnet_kie": kie_db_boxes,
            "img_cv": img_cv
        })

    return dataset

def load_data_set_a():
    df = pd.read_csv("mcocr_raw_data/mcocr_train_df.csv").set_index("img_id")
    img_dir = "dataset/images/val"
    yolo_model = YOLO("weights/best_yolo26.pt")
    dbnet_raw = json.load(open("evaluation/raw/v2_A.json", encoding="utf-8"))

    img_names = sorted([f for f in os.listdir(img_dir) if f.endswith(".jpg") and f in df.index])
    dataset = []

    for img_name in img_names:
        row = df.loc[img_name]
        if pd.isna(row.get("anno_labels")) or pd.isna(row.get("anno_polygons")):
            continue

        try:
            labels = row["anno_labels"].split("|||")
            polys = ast.literal_eval(row["anno_polygons"])
        except Exception:
            continue

        im_path = os.path.join(img_dir, img_name)
        img_cv = cv2.imread(im_path)
        if img_cv is None:
            continue
        h, w = img_cv.shape[:2]

        gt_boxes = []
        for l, p in zip(labels, polys):
            lbl = l.strip()
            if lbl in ["SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST"]:
                b = p.get("bbox", [])
                if len(b) >= 4:
                    gt_boxes.append({"box": [b[0], b[1], b[0] + b[2], b[1] + b[3]], "cls": REV_CLASS_MAP[lbl]})

        if not gt_boxes:
            continue

        # YOLO prediction (conf=0.35)
        yolo_res = yolo_model(img_cv, conf=0.35, verbose=False)[0]
        y_boxes = []
        for b in yolo_res.boxes:
            xyxy = [int(x) for x in b.xyxy[0]]
            cls_id = int(b.cls[0])
            conf_val = float(b.conf[0])
            y_boxes.append({"box": xyxy, "cls": cls_id, "conf": conf_val})

        all_db_boxes = []
        kie_db_boxes = []
        if img_name in dbnet_raw:
            annos = dbnet_raw[img_name].get("annotations", [])
            labels_v2 = dbnet_raw[img_name].get("labels", [])
            for a, l in zip(annos, labels_v2):
                b = list(map(int, a["bbox"]))
                all_db_boxes.append({"box": b, "cls": "RAW_TEXT"})
                if l in [0, 1, 2, 3]:
                    kie_db_boxes.append({"box": b, "cls": l})

        dataset.append({
            "name": img_name,
            "gt": gt_boxes,
            "yolo": y_boxes,
            "dbnet_all": all_db_boxes,
            "dbnet_kie": kie_db_boxes,
            "img_cv": img_cv
        })

    return dataset

# ================= RUN EVALUATION =================

def run_study(dataset, set_name):
    total_gt = sum(len(d["gt"]) for d in dataset)
    total_imgs = len(dataset)

    all_gt = []
    for d in dataset:
        all_gt.extend(d["gt"])

    all_yolo = []
    all_db_raw = []
    all_db_kie = []
    for d in dataset:
        all_yolo.extend(d["yolo"])
        all_db_raw.extend(d["dbnet_all"])
        all_db_kie.extend(d["dbnet_kie"])

    results = {
        "set_name": set_name,
        "n_images": total_imgs,
        "total_gt": total_gt,
        "counts": {
            "yolo": len(all_yolo),
            "dbnet_raw": len(all_db_raw),
            "dbnet_kie": len(all_db_kie)
        }
    }

    # 1. PURE IOU (at 0.3, 0.5, 0.75)
    pure_iou_table = {}
    for thresh in [0.3, 0.5, 0.75]:
        # YOLO (Class-aware)
        y_aware_m = 0
        y_aware_class_hits = {c: 0 for c in CLASS_MAP.values()}
        y_aware_class_gt = {c: 0 for c in CLASS_MAP.values()}
        for d in dataset:
            m, c_hit, c_gt, _ = match_boxes_1to1(d["gt"], d["yolo"], iou_thresh=thresh, class_aware=True)
            y_aware_m += m
            for k in c_hit: y_aware_class_hits[k] += c_hit[k]
            for k in c_gt: y_aware_class_gt[k] += c_gt[k]

        # YOLO (Class-agnostic)
        y_agn_m = 0
        for d in dataset:
            m, _, _, _ = match_boxes_1to1(d["gt"], d["yolo"], iou_thresh=thresh, class_aware=False)
            y_agn_m += m

        # DBNet++ Raw (Class-agnostic)
        db_raw_m = 0
        for d in dataset:
            m, _, _, _ = match_boxes_1to1(d["gt"], d["dbnet_all"], iou_thresh=thresh, class_aware=False)
            db_raw_m += m

        # DBNet++ KIE (Class-aware)
        db_kie_aware_m = 0
        db_kie_class_hits = {c: 0 for c in CLASS_MAP.values()}
        for d in dataset:
            m, c_hit, _, _ = match_boxes_1to1(d["gt"], d["dbnet_kie"], iou_thresh=thresh, class_aware=True)
            db_kie_aware_m += m
            for k in c_hit: db_kie_class_hits[k] += c_hit[k]

        # DBNet++ KIE (Class-agnostic)
        db_kie_agn_m = 0
        for d in dataset:
            m, _, _, _ = match_boxes_1to1(d["gt"], d["dbnet_kie"], iou_thresh=thresh, class_aware=False)
            db_kie_agn_m += m

        pure_iou_table[f"iou_{thresh}"] = {
            "yolo_aware": {"matched": y_aware_m, "recall": y_aware_m / total_gt * 100, "precision": y_aware_m / max(1, len(all_yolo)) * 100},
            "yolo_agnostic": {"matched": y_agn_m, "recall": y_agn_m / total_gt * 100, "precision": y_agn_m / max(1, len(all_yolo)) * 100},
            "dbnet_raw": {"matched": db_raw_m, "recall": db_raw_m / total_gt * 100, "precision": db_raw_m / max(1, len(all_db_raw)) * 100},
            "dbnet_kie_aware": {"matched": db_kie_aware_m, "recall": db_kie_aware_m / total_gt * 100, "precision": db_kie_aware_m / max(1, len(all_db_kie)) * 100},
            "dbnet_kie_agnostic": {"matched": db_kie_agn_m, "recall": db_kie_agn_m / total_gt * 100, "precision": db_kie_agn_m / max(1, len(all_db_kie)) * 100},
            "per_class_gt": y_aware_class_gt,
            "yolo_class_hits": y_aware_class_hits,
            "dbnet_kie_class_hits": db_kie_class_hits
        }

    results["pure_iou"] = pure_iou_table

    # 2. REGION COVERAGE
    cov_results = {}
    for mod_name, pred_key, aware in [
        ("yolo_aware", "yolo", True),
        ("yolo_agnostic", "yolo", False),
        ("dbnet_raw", "dbnet_all", False),
        ("dbnet_kie_aware", "dbnet_kie", True),
        ("dbnet_kie_agnostic", "dbnet_kie", False)
    ]:
        tot_cov_hits = 0
        tot_merged_hits = 0
        c_cov_hits = {c: 0 for c in CLASS_MAP.values()}
        c_merged_hits = {c: 0 for c in CLASS_MAP.values()}
        for d in dataset:
            ev = evaluate_region_coverage(d["gt"], d[pred_key], class_aware=aware)
            tot_cov_hits += ev["hits_coverage"]
            tot_merged_hits += ev["hits_merged_iou"]
            for k in c_cov_hits:
                c_cov_hits[k] += ev["per_class_cov_hit"][k]
                c_merged_hits[k] += ev["per_class_merged_hit"][k]

        cov_results[mod_name] = {
            "hit_coverage_80": tot_cov_hits,
            "recall_coverage_80": (tot_cov_hits / total_gt) * 100,
            "hit_merged_iou_50": tot_merged_hits,
            "recall_merged_iou_50": (tot_merged_hits / total_gt) * 100,
            "per_class_cov_hit": c_cov_hits,
            "per_class_merged_hit": c_merged_hits
        }
    results["region_coverage"] = cov_results

    # 3. PREDICTIONS INSIDE GT REGIONS RATE
    inside_rates = {
        "yolo": compute_pred_inside_gt_rate(all_gt, all_yolo),
        "dbnet_raw": compute_pred_inside_gt_rate(all_gt, all_db_raw),
        "dbnet_kie": compute_pred_inside_gt_rate(all_gt, all_db_kie),
    }
    results["inside_rates"] = inside_rates

    return results

def run_yolo_conf_sweep(dataset):
    yolo_model = YOLO("weights/best_yolo26.pt")
    confs = [0.10, 0.20, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80]
    sweep_res = []
    total_gt = sum(len(d["gt"]) for d in dataset)

    for c in confs:
        tot_pred = 0
        tot_matched = 0
        for d in dataset:
            img_cv = d["img_cv"]
            y_res = yolo_model(img_cv, conf=c, verbose=False)[0]
            y_boxes = []
            for b in y_res.boxes:
                y_boxes.append({"box": [int(x) for x in b.xyxy[0]], "cls": int(b.cls[0])})
            tot_pred += len(y_boxes)
            m, _, _, _ = match_boxes_1to1(d["gt"], y_boxes, iou_thresh=0.5, class_aware=True)
            tot_matched += m

        prec = (tot_matched / tot_pred * 100) if tot_pred else 0.0
        rec = (tot_matched / total_gt * 100) if total_gt else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        sweep_res.append({"conf": c, "pred": tot_pred, "matched": tot_matched, "precision": prec, "recall": rec, "f1": f1})

    return sweep_res

def main():
    os.makedirs("audit_results/bbox_study", exist_ok=True)
    print("🚀 Bắt đầu đo đạc Bounding Box công bằng (Bước 1)...")
    
    print("\n--- 1. Nạp và đánh giá Tập B (16 ảnh) ---")
    data_b = load_data_set_b()
    res_b = run_study(data_b, "B (16 ảnh hóa đơn thực tế)")
    print("✅ Đã xử lý xong Tập B.")

    print("\n--- 2. Nạp và đánh giá Tập A (170 ảnh) ---")
    data_a = load_data_set_a()
    res_a = run_study(data_a, "A (170 ảnh MC-OCR)")
    print("✅ Đã xử lý xong Tập A.")

    print("\n--- 3. Chạy Confidence Sweep cho YOLO trên Tập A ---")
    sweep_yolo = run_yolo_conf_sweep(data_a)
    print("✅ Đã chạy xong YOLO confidence sweep.")

    final_payload = {
        "set_a": res_a,
        "set_b": res_b,
        "yolo_sweep_set_a": sweep_yolo
    }

    json_path = "audit_results/bbox_study/raw_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, ensure_ascii=False, indent=2)
    print(f"✅ Đã lưu kết quả JSON vào: {json_path}")

if __name__ == "__main__":
    main()
