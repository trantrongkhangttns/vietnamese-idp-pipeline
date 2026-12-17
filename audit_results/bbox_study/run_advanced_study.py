# audit_results/bbox_study/run_advanced_study.py
import os
import sys
import json
import ast
import cv2
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from shapely.geometry import box, Point, Polygon
from shapely.ops import unary_union
from scipy.stats import wilcoxon
from ultralytics import YOLO

sys.path.insert(0, os.getcwd())
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Setup directories
os.makedirs("audit_results/bbox_study/figures", exist_ok=True)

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

# ================= 1. DATA LOADERS =================

def load_all_data():
    yolo_model = YOLO("weights/best_yolo26.pt")
    
    # 1. SET B
    hd_dir = "dataset/Hd"
    dbnet_raw_b = json.load(open("evaluation/raw/v2_B.json", encoding="utf-8"))
    txt_files = sorted(glob.glob(os.path.join(hd_dir, "hoad*.txt")))
    if os.path.exists(os.path.join(hd_dir, "hoan7.txt")) and os.path.join(hd_dir, "hoan7.txt") not in txt_files:
        txt_files.append(os.path.join(hd_dir, "hoan7.txt"))

    dataset_b = []
    for txt_path in txt_files:
        stem = os.path.splitext(os.path.basename(txt_path))[0]
        img_name = "hoadon7.jpg" if stem == "hoan7" else f"{stem}.jpg"
        im_path = None
        for ext in [".jpg", ".webp", ".png", ".jpeg"]:
            cand = os.path.join(hd_dir, stem + ext)
            if os.path.exists(cand):
                im_path = cand
                break
        if not im_path: continue
        img_cv = cv2.imread(im_path)
        if img_cv is None: continue
        h, w = img_cv.shape[:2]

        gt_boxes = []
        with open(txt_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:5])
                    x1 = int((xc - bw / 2.0) * w)
                    y1 = int((yc - bh / 2.0) * h)
                    x2 = int((xc + bw / 2.0) * w)
                    y2 = int((yc + bh / 2.0) * h)
                    gt_boxes.append({
                        "gt_id": f"{img_name}_{line_idx}",
                        "box": [max(0, x1), max(0, y1), min(w, x2), min(h, y2)],
                        "cls": cls_id
                    })
        if not gt_boxes: continue

        y_res = yolo_model(img_cv, conf=0.35, verbose=False)[0]
        y_boxes = []
        for b in y_res.boxes:
            y_boxes.append({"box": [int(x) for x in b.xyxy[0]], "cls": int(b.cls[0]), "conf": float(b.conf[0])})

        all_db_boxes, kie_db_boxes = [], []
        if img_name in dbnet_raw_b:
            annos = dbnet_raw_b[img_name].get("annotations", [])
            labels = dbnet_raw_b[img_name].get("labels", [])
            for a, l in zip(annos, labels):
                b = list(map(int, a["bbox"]))
                all_db_boxes.append({"box": b, "cls": "RAW_TEXT"})
                if l in [0, 1, 2, 3]:
                    kie_db_boxes.append({"box": b, "cls": l})

        dataset_b.append({
            "name": img_name, "img_path": im_path, "w": w, "h": h,
            "gt": gt_boxes, "yolo": y_boxes, "dbnet_all": all_db_boxes, "dbnet_kie": kie_db_boxes
        })

    # 2. SET A
    df = pd.read_csv("mcocr_raw_data/mcocr_train_df.csv").set_index("img_id")
    img_dir_a = "dataset/images/val"
    dbnet_raw_a = json.load(open("evaluation/raw/v2_A.json", encoding="utf-8"))
    img_names_a = sorted([f for f in os.listdir(img_dir_a) if f.endswith(".jpg") and f in df.index])

    dataset_a = []
    for img_name in img_names_a:
        row = df.loc[img_name]
        if pd.isna(row.get("anno_labels")) or pd.isna(row.get("anno_polygons")): continue
        try:
            labels = row["anno_labels"].split("|||")
            polys = ast.literal_eval(row["anno_polygons"])
        except Exception: continue

        im_path = os.path.join(img_dir_a, img_name)
        img_cv = cv2.imread(im_path)
        if img_cv is None: continue
        h, w = img_cv.shape[:2]

        gt_boxes = []
        for p_idx, (l, p) in enumerate(zip(labels, polys)):
            lbl = l.strip()
            if lbl in ["SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST"]:
                b = p.get("bbox", [])
                if len(b) >= 4:
                    gt_boxes.append({
                        "gt_id": f"{img_name}_{p_idx}",
                        "box": [b[0], b[1], b[0] + b[2], b[1] + b[3]],
                        "cls": REV_CLASS_MAP[lbl]
                    })
        if not gt_boxes: continue

        y_res = yolo_model(img_cv, conf=0.35, verbose=False)[0]
        y_boxes = []
        for b in y_res.boxes:
            y_boxes.append({"box": [int(x) for x in b.xyxy[0]], "cls": int(b.cls[0]), "conf": float(b.conf[0])})

        all_db_boxes, kie_db_boxes = [], []
        if img_name in dbnet_raw_a:
            annos = dbnet_raw_a[img_name].get("annotations", [])
            labels_v2 = dbnet_raw_a[img_name].get("labels", [])
            for a, l in zip(annos, labels_v2):
                b = list(map(int, a["bbox"]))
                all_db_boxes.append({"box": b, "cls": "RAW_TEXT"})
                if l in [0, 1, 2, 3]:
                    kie_db_boxes.append({"box": b, "cls": l})

        dataset_a.append({
            "name": img_name, "img_path": im_path, "w": w, "h": h,
            "gt": gt_boxes, "yolo": y_boxes, "dbnet_all": all_db_boxes, "dbnet_kie": kie_db_boxes
        })

    return dataset_a, dataset_b

# ================= 2. BƯỚC 2: PHÂN LOẠI LỖI (ERROR TAXONOMY) =================

def classify_gt_errors(dataset, model_key, model_name, set_label):
    """
    Phân loại lỗi cho từng GT region:
    - HIT: có một box dự đoán đơn lẻ với IoU >= 0.5.
    - SPLIT: không có box đơn lẻ IoU >= 0.5 nhưng union các box con phủ >= 0.8 diện tích GT.
    - MERGED: một box dự đoán chứa tâm của >= 2 vùng GT khác nhau (hoặc IoU >= 0.3 với >= 2 vùng GT) và không đạt clean HIT.
    - MISS: còn lại.
    """
    rows = []
    
    for item in dataset:
        img_name = item["name"]
        gt_list = item["gt"]
        pred_list = item[model_key]

        # Precompute GT centers and shapely boxes
        gt_data = []
        for g in gt_list:
            gx1, gy1, gx2, gy2 = g["box"]
            cx = (gx1 + gx2) / 2.0
            cy = (gy1 + gy2) / 2.0
            gt_data.append({
                "g": g, "center": Point(cx, cy), "poly": box(gx1, gy1, gx2, gy2),
                "box": g["box"], "cls_name": CLASS_MAP.get(g["cls"], str(g["cls"]))
            })

        # Precompute pred shapely boxes
        pred_polys = [box(*p["box"]) for p in pred_list]

        # Detect merged predictions: predictions covering >= 2 GT centers or IoU >= 0.3 with >= 2 GTs
        pred_merged_map = {} # pred_idx -> list of gt_indices it merges
        for p_idx, p in enumerate(pred_list):
            p_box = p["box"]
            p_poly = pred_polys[p_idx]
            overlapped_gts = []
            for g_idx, gd in enumerate(gt_data):
                # Check center in pred or IoU >= 0.3
                center_inside = p_poly.contains(gd["center"])
                iou = compute_box_iou(p_box, gd["box"])
                if center_inside or iou >= 0.3:
                    overlapped_gts.append(g_idx)
            if len(overlapped_gts) >= 2:
                pred_merged_map[p_idx] = overlapped_gts

        # Classify each GT
        for g_idx, gd in enumerate(gt_data):
            g = gd["g"]
            g_poly = gd["poly"]
            g_area = g_poly.area
            gt_id = g["gt_id"]
            label_name = gd["cls_name"]

            # 1. Best single IoU
            best_iou = 0.0
            best_p_idx = -1
            for p_idx, p in enumerate(pred_list):
                iou = compute_box_iou(p["box"], gd["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_p_idx = p_idx

            # 2. Coverage from overlapping sub-boxes (>= 50% pred area inside GT)
            sub_boxes = []
            sub_polys = []
            for p_idx, p in enumerate(pred_list):
                p_poly = pred_polys[p_idx]
                if p_poly.area <= 0: continue
                inter_a = g_poly.intersection(p_poly).area
                if (inter_a / p_poly.area) >= 0.5:
                    sub_boxes.append(p["box"])
                    sub_polys.append(p_poly)

            coverage = 0.0
            if sub_polys and g_area > 0:
                union_poly = unary_union(sub_polys)
                coverage = g_poly.intersection(union_poly).area / g_area

            # 3. Check MERGED condition
            is_merged = False
            for p_idx, merged_gts in pred_merged_map.items():
                if g_idx in merged_gts:
                    is_merged = True
                    break

            # 4. Decision logic according to strict definition
            if best_iou >= 0.5:
                cat = "HIT"
            elif coverage >= 0.8:
                cat = "SPLIT"
            elif is_merged:
                cat = "MERGED"
            else:
                cat = "MISS"

            rows.append({
                "model": model_name,
                "set": set_label,
                "image": img_name,
                "gt_id": gt_id,
                "label": label_name,
                "category": cat,
                "best_iou": round(best_iou, 4),
                "coverage": round(coverage, 4),
                "overlapping_pred_count": len(sub_boxes)
            })

    return rows

# ================= 3. BƯỚC 3: HÌNH MINH HỌA ĐỊNH TÍNH (QUALITATIVE) =================

def generate_qualitative_figures(dataset_a, dataset_b):
    print("🎨 Đang vẽ hình minh họa định tính (Bước 3)...")
    
    # 1. SET A: Calculate hit delta for each image
    # YOLO hit: IoU >= 0.5 (class-aware)
    # DBNet++ Raw hit: Merged-IoU >= 0.5
    img_deltas = []
    for d in dataset_a:
        # YOLO hits
        y_hit = 0
        used = set()
        for g in d["gt"]:
            b_iou = max([compute_box_iou(g["box"], p["box"]) for p in d["yolo"] if p["cls"] == g["cls"]] + [0.0])
            if b_iou >= 0.5: y_hit += 1

        # DBNet++ Raw hits (Merged IoU >= 0.5)
        db_hit = 0
        for g in d["gt"]:
            gx1, gy1, gx2, gy2 = g["box"]
            g_p = box(gx1, gy1, gx2, gy2)
            cands = [p["box"] for p in d["dbnet_all"] if box(*p["box"]).area > 0 and (g_p.intersection(box(*p["box"])).area / box(*p["box"]).area) >= 0.5]
            if cands:
                mb = [min(c[0] for c in cands), min(c[1] for c in cands), max(c[2] for c in cands), max(c[3] for c in cands)]
                if compute_box_iou(mb, g["box"]) >= 0.5:
                    db_hit += 1

        delta = y_hit - db_hit
        img_deltas.append({
            "item": d, "y_hit": y_hit, "db_hit": db_hit, "gt_len": len(d["gt"]),
            "delta": delta, "name": d["name"]
        })

    # Sort rules:
    # 3 YOLO > DBNet++ most
    top_yolo = sorted(img_deltas, key=lambda x: (-x["delta"], x["name"]))[:3]
    # 3 DBNet++ > YOLO most
    top_dbnet = sorted(img_deltas, key=lambda x: (x["delta"], x["name"]))[:3]
    # 2 Both hit least (min sum of hits)
    least_both = sorted(img_deltas, key=lambda x: (x["y_hit"] + x["db_hit"], x["name"]))[:2]

    selected_8 = top_yolo + top_dbnet + least_both
    selected_tags = ["YOLO > DBNet++ #1", "YOLO > DBNet++ #2", "YOLO > DBNet++ #3",
                     "DBNet++ > YOLO #1", "DBNet++ > YOLO #2", "DBNet++ > YOLO #3",
                     "Cả hai thấp #1", "Cả hai thấp #2"]

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    for idx, (s, tag) in enumerate(zip(selected_8, selected_tags)):
        ax = axes[idx]
        d = s["item"]
        img = cv2.imread(d["img_path"])
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)

        # Draw DBNet++ (Red, thin)
        for p in d["dbnet_all"]:
            x1, y1, x2, y2 = p["box"]
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=0.8, edgecolor='#FF2222', facecolor='none', alpha=0.7)
            ax.add_patch(rect)

        # Draw YOLO (Blue)
        for p in d["yolo"]:
            x1, y1, x2, y2 = p["box"]
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.8, edgecolor='#0088FF', facecolor='none')
            ax.add_patch(rect)

        # Draw GT (Green)
        for g in d["gt"]:
            x1, y1, x2, y2 = g["box"]
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.0, edgecolor='#00FF00', facecolor='none', linestyle='--')
            ax.add_patch(rect)

        ax.set_title(f"{tag}\n{d['name']}\nGT:{s['gt_len']} | YOLO:{s['y_hit']} | DB:{s['db_hit']}", fontsize=10)
        ax.axis("off")

    plt.suptitle("Định tính Tập A: GT (Xanh lá đứt nét) vs YOLO (Xanh dương) vs DBNet++ (Đỏ mảnh)", fontsize=14, y=0.98)
    plt.tight_layout()
    out_a = "audit_results/bbox_study/figures/qualitative_setA.png"
    plt.savefig(out_a, dpi=300)
    plt.close()
    print(f"✅ Đã lưu ảnh minh họa Tập A: {out_a}")

    # 2. SET B: All images in 4-column grid
    n_b = len(dataset_b)
    ncols = 4
    nrows = int(np.ceil(n_b / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 5 * nrows))
    axes = axes.flatten()

    for idx, d in enumerate(dataset_b):
        ax = axes[idx]
        img = cv2.imread(d["img_path"])
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)

        # Hits calculation for title
        y_hit = sum(1 for g in d["gt"] if max([compute_box_iou(g["box"], p["box"]) for p in d["yolo"] if p["cls"] == g["cls"]] + [0.0]) >= 0.5)
        db_hit = 0
        for g in d["gt"]:
            gx1, gy1, gx2, gy2 = g["box"]
            g_p = box(gx1, gy1, gx2, gy2)
            cands = [p["box"] for p in d["dbnet_all"] if box(*p["box"]).area > 0 and (g_p.intersection(box(*p["box"])).area / box(*p["box"]).area) >= 0.5]
            if cands:
                mb = [min(c[0] for c in cands), min(c[1] for c in cands), max(c[2] for c in cands), max(c[3] for c in cands)]
                if compute_box_iou(mb, g["box"]) >= 0.5: db_hit += 1

        for p in d["dbnet_all"]:
            x1, y1, x2, y2 = p["box"]
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=0.8, edgecolor='#FF2222', facecolor='none', alpha=0.7)
            ax.add_patch(rect)

        for p in d["yolo"]:
            x1, y1, x2, y2 = p["box"]
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.8, edgecolor='#0088FF', facecolor='none')
            ax.add_patch(rect)

        for g in d["gt"]:
            x1, y1, x2, y2 = g["box"]
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.0, edgecolor='#00FF00', facecolor='none', linestyle='--')
            ax.add_patch(rect)

        ax.set_title(f"{d['name']} (GT:{len(d['gt'])}, Y:{y_hit}, DB:{db_hit})", fontsize=10)
        ax.axis("off")

    for ax in axes[n_b:]:
        ax.axis("off")

    plt.suptitle("Định tính Tập B (Toàn bộ 16 ảnh): GT (Xanh lá) vs YOLO (Xanh dương) vs DBNet++ (Đỏ)", fontsize=16, y=0.99)
    plt.tight_layout()
    out_b = "audit_results/bbox_study/figures/qualitative_setB.png"
    plt.savefig(out_b, dpi=300)
    plt.close()
    print(f"✅ Đã lưu ảnh minh họa Tập B: {out_b}")

# ================= 4. BƯỚC 4: THỐNG KÊ ĐỘ TIN CẬY & KIỂM ĐỊNH =================

def run_statistical_tests(dataset_a, dataset_b):
    print("📈 Đang tính toán Thống kê Bootstrap và Kiểm định Wilcoxon (Bước 4)...")
    
    def bootstrap_recalls(dataset, n_boot=1000, seed=42):
        rng = np.random.default_rng(seed)
        n = len(dataset)
        yolo_boot = []
        db_raw_boot = []
        db_kie_boot = []
        
        # Per-image hit counts
        per_img_yolo = []
        per_img_db = []
        
        for d in dataset:
            # YOLO hits
            y_m = sum(1 for g in d["gt"] if max([compute_box_iou(g["box"], p["box"]) for p in d["yolo"] if p["cls"] == g["cls"]] + [0.0]) >= 0.5)
            # DBNet++ Raw merged hits
            db_m = 0
            for g in d["gt"]:
                gx1, gy1, gx2, gy2 = g["box"]
                g_p = box(gx1, gy1, gx2, gy2)
                cands = [p["box"] for p in d["dbnet_all"] if box(*p["box"]).area > 0 and (g_p.intersection(box(*p["box"])).area / box(*p["box"]).area) >= 0.5]
                if cands:
                    mb = [min(c[0] for c in cands), min(c[1] for c in cands), max(c[2] for c in cands), max(c[3] for c in cands)]
                    if compute_box_iou(mb, g["box"]) >= 0.5: db_m += 1
            
            per_img_yolo.append(y_m)
            per_img_db.append(db_m)

        for _ in range(n_boot):
            idxs = rng.choice(n, size=n, replace=True)
            tot_gt = sum(len(dataset[i]["gt"]) for i in idxs)
            tot_y = sum(per_img_yolo[i] for i in idxs)
            tot_db = sum(per_img_db[i] for i in idxs)
            
            yolo_boot.append(tot_y / max(1, tot_gt) * 100)
            db_raw_boot.append(tot_db / max(1, tot_gt) * 100)

        y_mean = np.mean(yolo_boot)
        y_low, y_high = np.percentile(yolo_boot, [2.5, 97.5])
        db_mean = np.mean(db_raw_boot)
        db_low, db_high = np.percentile(db_raw_boot, [2.5, 97.5])

        # Paired comparisons
        y_better = sum(1 for y, db in zip(per_img_yolo, per_img_db) if y > db)
        ties = sum(1 for y, db in zip(per_img_yolo, per_img_db) if y == db)
        db_better = sum(1 for y, db in zip(per_img_yolo, per_img_db) if db > y)

        diffs = np.array(per_img_yolo) - np.array(per_img_db)
        # Wilcoxon signed rank test (only non-zero differences)
        non_zero = diffs[diffs != 0]
        if len(non_zero) > 0:
            w_stat, p_val = wilcoxon(non_zero)
        else:
            w_stat, p_val = 0.0, 1.0

        return {
            "yolo_ci": (y_mean, y_low, y_high),
            "dbnet_ci": (db_mean, db_low, db_high),
            "paired": {"y_better": y_better, "ties": ties, "db_better": db_better, "n": n},
            "wilcoxon": {"stat": float(w_stat), "p_val": float(p_val)}
        }

    stat_a = bootstrap_recalls(dataset_a)
    stat_b = bootstrap_recalls(dataset_b)
    return stat_a, stat_b

# ================= 5. BƯỚC 5: ĐỐI CHỨNG KIẾN TRÚC TRONG CÙNG ĐIỀU KIỆN =================

def compare_architectures(dataset_a, dataset_b):
    print("🔬 Đang đo đạc đối chứng các kiến trúc YOLO (Bước 5)...")
    
    models = {
        "YOLOv8n (5 ep)": "weights/best_yolov8.pt",
        "YOLOv10n (5 ep)": "weights/best_yolov10.pt",
        "YOLO11n (5 ep)": "weights/best_yolov11.pt",
        "YOLO26n (FT 80 ep)": "weights/best_yolo26.pt"
    }

    arch_results = []
    
    for label, path in models.items():
        if not os.path.exists(path):
            continue
        file_size_mb = os.path.getsize(path) / (1024 * 1024)
        m = YOLO(path)
        params_m = sum(p.numel() for p in m.model.parameters()) / 1e6

        # Measure latency on GPU (unbatched batch=1 after warmup)
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        # 10 warmup
        for _ in range(10): _ = m(dummy_img, verbose=False)

        latencies = []
        for d in dataset_a[:50]: # time first 50 images
            img_in = cv2.imread(d["img_path"])
            t0 = cv2.getTickCount()
            _ = m(img_in, conf=0.35, verbose=False)
            t1 = cv2.getTickCount()
            latencies.append((t1 - t0) / cv2.getTickFrequency() * 1000.0)

        mean_lat = np.mean(latencies)
        med_lat = np.median(latencies)
        p95_lat = np.percentile(latencies, 95)

        # Eval on Set A (Pure IoU 0.5 Class-aware)
        tot_gt_a = sum(len(d["gt"]) for d in dataset_a)
        tot_pred_a = 0
        tot_match_a = 0
        for d in dataset_a:
            img_in = cv2.imread(d["img_path"])
            res = m(img_in, conf=0.35, verbose=False)[0]
            boxes = [{"box": [int(x) for x in b.xyxy[0]], "cls": int(b.cls[0])} for b in res.boxes]
            tot_pred_a += len(boxes)
            # greedy 1-1
            used = set()
            for g in d["gt"]:
                b_iou = 0.0
                b_idx = -1
                for idx, p in enumerate(boxes):
                    if idx in used or p["cls"] != g["cls"]: continue
                    iou = compute_box_iou(g["box"], p["box"])
                    if iou > b_iou: b_iou, b_idx = iou, idx
                if b_iou >= 0.5:
                    tot_match_a += 1
                    used.add(b_idx)

        rec_a = (tot_match_a / tot_gt_a * 100) if tot_gt_a else 0.0
        prec_a = (tot_match_a / tot_pred_a * 100) if tot_pred_a else 0.0

        # Eval on Set B
        tot_gt_b = sum(len(d["gt"]) for d in dataset_b)
        tot_pred_b = 0
        tot_match_b = 0
        for d in dataset_b:
            img = cv2.imread(d["img_path"])
            res = m(img, conf=0.35, verbose=False)[0]
            boxes = [{"box": [int(x) for x in b.xyxy[0]], "cls": int(b.cls[0])} for b in res.boxes]
            tot_pred_b += len(boxes)
            used = set()
            for g in d["gt"]:
                b_iou = 0.0
                b_idx = -1
                for idx, p in enumerate(boxes):
                    if idx in used or p["cls"] != g["cls"]: continue
                    iou = compute_box_iou(g["box"], p["box"])
                    if iou > b_iou: b_iou, b_idx = iou, idx
                if b_iou >= 0.5:
                    tot_match_b += 1
                    used.add(b_idx)

        rec_b = (tot_match_b / tot_gt_b * 100) if tot_gt_b else 0.0
        prec_b = (tot_match_b / tot_pred_b * 100) if tot_pred_b else 0.0

        arch_results.append({
            "model": label,
            "params_m": round(params_m, 2),
            "file_size_mb": round(file_size_mb, 2),
            "lat_mean_ms": round(mean_lat, 2),
            "lat_med_ms": round(med_lat, 2),
            "lat_p95_ms": round(p95_lat, 2),
            "set_a_rec": round(rec_a, 1),
            "set_a_prec": round(prec_a, 1),
            "set_b_rec": round(rec_b, 1),
            "set_b_prec": round(prec_b, 1),
        })

    return arch_results

# ================= 6. VẼ CÁC BIỂU ĐỒ BỔ SUNG (FIGURES) =================

def generate_additional_figures(err_df, dataset_a):
    print("📊 Đang vẽ các biểu đồ phân tích (figures/)...")
    
    # 1. Error Taxonomy Stacked Bar Chart
    # Group by model and category on Set A
    set_a_err = err_df[err_df["set"] == "Set A"]
    piv = set_a_err.groupby(["model", "category"]).size().unstack(fill_value=0)
    # Ensure columns order
    for col in ["HIT", "SPLIT", "MERGED", "MISS"]:
        if col not in piv.columns: piv[col] = 0
    piv = piv[["HIT", "SPLIT", "MERGED", "MISS"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    piv_pct = piv.div(piv.sum(axis=1), axis=0) * 100
    piv_pct.plot(kind="bar", stacked=True, ax=ax, color=['#2ca02c', '#ff7f0e', '#9467bd', '#d62728'], width=0.55)
    ax.set_ylabel("Tỷ lệ (%)", fontsize=12)
    ax.set_title("Phân loại lỗi phát hiện Bounding Box trên Tập A (Error Taxonomy)", fontsize=13)
    plt.xticks(rotation=0, fontsize=11)
    ax.legend(title="Phân loại lỗi", loc="upper right")
    for n, c in enumerate(piv_pct.index):
        y_offset = 0
        for val in piv_pct.loc[c]:
            if val > 3.0:
                ax.text(n, y_offset + val / 2.0, f"{val:.1f}%", ha='center', va='center', color='white', fontweight='bold', fontsize=9)
            y_offset += val
    plt.tight_layout()
    plt.savefig("audit_results/bbox_study/figures/error_taxonomy.png", dpi=300)
    plt.close()

    # 2. Recall by Class Chart
    fig, ax = plt.subplots(figsize=(10, 5))
    classes = ["SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST"]
    x = np.arange(len(classes))
    width = 0.25
    
    # Data from Table 1.3A
    yolo_recs = [94.1, 94.4, 82.7, 86.2]
    db_iou_recs = [33.1, 0.0, 13.3, 26.2]
    db_merged_recs = [95.3, 99.3, 97.4, 95.7]

    ax.bar(x - width, yolo_recs, width, label='YOLO26 (Pure IoU 0.5)', color='#1f77b4')
    ax.bar(x, db_iou_recs, width, label='DBNet++ KIE (Pure IoU 0.5)', color='#d62728')
    ax.bar(x + width, db_merged_recs, width, label='DBNet++ Raw (Merged-IoU 0.5)', color='#2ca02c')

    ax.set_ylabel('Recall (%)', fontsize=12)
    ax.set_title('So sánh Recall theo từng nhãn thực thể trên Tập A', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=11)
    ax.legend(loc='lower right')
    ax.set_ylim(0, 110)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("audit_results/bbox_study/figures/recall_by_class.png", dpi=300)
    plt.close()

    # 3. Recall vs IoU Curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ious = [0.3, 0.5, 0.75]
    y_rec = [90.6, 89.3, 79.8]
    db_raw_rec = [42.2, 19.5, 10.1]
    db_kie_rec = [36.8, 17.0, 9.3]

    ax.plot(ious, y_rec, marker='s', linewidth=2, color='#1f77b4', label='YOLO26 (Class-aware)')
    ax.plot(ious, db_raw_rec, marker='o', linewidth=2, color='#d62728', label='DBNet++ Raw (Agnostic)')
    ax.plot(ious, db_kie_rec, marker='^', linewidth=2, color='#ff7f0e', label='DBNet++ KIE (Class-aware)')

    ax.set_xlabel('Ngưỡng IoU', fontsize=12)
    ax.set_ylabel('Recall (%)', fontsize=12)
    ax.set_title('Độ nhạy của Recall theo ngưỡng IoU (Tập A)', fontsize=13)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig("audit_results/bbox_study/figures/recall_vs_iou.png", dpi=300)
    plt.close()

    print("✅ Đã xuất tất cả các biểu đồ thành công!")

# ================= 7. MAIN ORCHESTRATOR =================

def main():
    print("🚀 Bắt đầu toàn bộ chuỗi nghiên cứu nâng cao (Bước 2 đến Bước 5)...")
    data_a, data_b = load_all_data()

    # Bước 2: Phân loại lỗi
    all_err_rows = []
    for dset, s_name in [(data_a, "Set A"), (data_b, "Set B")]:
        all_err_rows.extend(classify_gt_errors(dset, "yolo", "YOLO26", s_name))
        all_err_rows.extend(classify_gt_errors(dset, "dbnet_all", "DBNet++ Raw", s_name))
        all_err_rows.extend(classify_gt_errors(dset, "dbnet_kie", "DBNet++ KIE", s_name))

    err_df = pd.DataFrame(all_err_rows)
    csv_path = "audit_results/bbox_study/per_gt.csv"
    err_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"✅ Đã lưu {len(err_df)} dòng vào: {csv_path}")

    # Bước 3: Hình ảnh định tính
    generate_qualitative_figures(data_a, data_b)

    # Bước 4: Kiểm định thống kê
    stat_a, stat_b = run_statistical_tests(data_a, data_b)

    # Bước 5: Đối chứng kiến trúc
    arch_res = compare_architectures(data_a, data_b)

    # Bước 6 & Figures
    generate_additional_figures(err_df, data_a)

    # Lưu payload tổng hợp vào JSON
    advanced_json = {
        "statistics_set_a": stat_a,
        "statistics_set_b": stat_b,
        "architecture_comparison": arch_res
    }
    with open("audit_results/bbox_study/advanced_metrics.json", "w", encoding="utf-8") as f:
        json.dump(advanced_json, f, ensure_ascii=False, indent=2)
    print("✅ Đã lưu kết quả tổng hợp vào: audit_results/bbox_study/advanced_metrics.json")

if __name__ == "__main__":
    main()
