"""
Kiểm tra sâu Việc 4 (CPU only):
1. Kiểm tra hướng ảnh / tọa độ (nguyên bản vs lật 180 độ): tỷ lệ tâm khung DBNet++ nằm trong >= 1 GT box.
2. Tính lại merged-IoU đúng định nghĩa bbox_study cũ:
   - Lấy các khung DBNet++ có >= 50% diện tích nằm trong GT box g
   - Gộp thành 1 khung bao [min_x1, min_y1, max_x2, max_y2], kiểm tra IoU >= 0.5
   - Hai biến thể: Raw (nhãn 0..4) và KIE (nhãn cùng lớp GT, 0..3)
   - Bootstrap CI (2000 lần, theo ảnh n=16 / 84 GT boxes)
3. Bảng số khung DBNet++ theo nhãn (0..4) từng ảnh + kiểm tra ảnh P2 đọc đúng TIMESTAMP có khung nhãn 2 nằm trong GT TIMESTAMP không.
"""
import json, sys, os
from pathlib import Path
from collections import Counter
import numpy as np
from shapely.geometry import box, Point

sys.path.insert(0, os.getcwd())
from evaluation.common import load_gt_B, parse_date

OUT = Path("audit_results/final_v2")
LBL_DIR = Path("evaluation/set_b_bbox_labels")
DB_RAW_PATH = Path("evaluation/raw/v2_B.json")
P2_OUT_PATH = Path("evaluation/out/v2_B.json")
CLASS_NAMES = {0: "SELLER", 1: "ADDRESS", 2: "TIMESTAMP", 3: "TOTAL_COST", 4: "OTHER"}

def iou_box(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2]-a[0])*max(0.0, a[3]-a[1]) + max(0.0, b[2]-b[0])*max(0.0, b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def read_gt(lbl_path, W, H):
    gts = []
    for line in open(lbl_path, encoding="utf-8"):
        p = line.strip().split()
        if len(p) >= 5:
            c = int(p[0])
            cx, cy, bw, bh = map(float, p[1:5])
            gts.append((c, [(cx - bw/2)*W, (cy - bh/2)*H, (cx + bw/2)*W, (cy + bh/2)*H]))
    return gts

db_raw = json.load(open(DB_RAW_PATH, encoding="utf-8"))
p2_out = json.load(open(P2_OUT_PATH, encoding="utf-8"))
gts_text = load_gt_B("evaluation/set_b.csv")

img_names = [f"hoadon{i}.jpg" for i in range(1, 17)]

# ==================== PHẦN 1: HƯỚNG ẢNH / TỌA ĐỘ ====================
print("=" * 80)
print("1. KIỂM TRA HƯỚNG ẢNH / TỌA ĐỘ (tâm khung DBNet++ nằm trong >= 1 khung GT)")
print("=" * 80)
print(f"{'Ảnh':<13} | {'N_DB':>4} | {'Gốc':>14} | {'Lật 180°':>14} | {'Hướng cao hơn'}")
print("-" * 70)

tot_db_all, tot_in_orig, tot_in_flip = 0, 0, 0
per_img_data = []

for name in img_names:
    rec = db_raw[name]
    W, H = rec["w"], rec["h"]
    gts = read_gt(LBL_DIR / f"{Path(name).stem}.txt", W, H)
    gt_polys = [box(*gb) for _, gb in gts]

    annos = rec["annotations"]
    labels = rec["labels"]

    in_orig = 0
    in_flip = 0
    for ann in annos:
        x1, y1, x2, y2 = ann["bbox"]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        p_orig = Point(cx, cy)
        p_flip = Point(W - cx, H - cy)
        if any(gp.contains(p_orig) for gp in gt_polys):
            in_orig += 1
        if any(gp.contains(p_flip) for gp in gt_polys):
            in_flip += 1

    n_db = len(annos)
    tot_db_all += n_db
    tot_in_orig += in_orig
    tot_in_flip += in_flip
    r_orig = 100.0 * in_orig / n_db if n_db else 0.0
    r_flip = 100.0 * in_flip / n_db if n_db else 0.0
    better = "Gốc" if in_orig > in_flip else ("Lật 180°" if in_flip > in_orig else "Bằng nhau")
    print(f"{name:<13} | {n_db:>4} | {in_orig:>3}/{n_db:<3} ({r_orig:5.1f}%) | {in_flip:>3}/{n_db:<3} ({r_flip:5.1f}%) | {better}")

    per_img_data.append({
        "name": name, "W": W, "H": H, "gts": gts,
        "db_all": [(lbl, ann["bbox"], ann.get("text", "")) for lbl, ann in zip(labels, annos)],
        "in_orig": in_orig, "in_flip": in_flip, "n_db": n_db
    })

print("-" * 70)
print(f"{'TỔNG':<13} | {tot_db_all:>4} | {tot_in_orig:>3}/{tot_db_all:<3} ({100*tot_in_orig/tot_db_all:5.1f}%) | {tot_in_flip:>3}/{tot_db_all:<3} ({100*tot_in_flip/tot_db_all:5.1f}%) |")

# ==================== PHẦN 2: MERGED-IOU THEO BBOX_STUDY CŨ ====================
print("\n" + "=" * 80)
print("2. MERGED-IOU THEO ĐÚNG ĐỊNH NGHĨA BBOX_STUDY CŨ (Tập B, n=16 ảnh, 84 GT)")
print("=" * 80)

def calc_merged_hits(per_img_data, mode="raw"):
    """
    mode='raw': dùng mọi khung DBNet++ (0..4)
    mode='kie': chỉ dùng khung có nhãn SDMG-R == g_cls (0..3)
    Điều kiện chọn khung con: area(g ∩ p) / area(p) >= 0.5
    Gộp khung bao mb = [min x1, min y1, max x2, max y2]
    HIT nếu IoU(mb, g) >= 0.5
    """
    img_hits = []
    cls_hits = {c: [] for c in range(4)}
    all_hits = []
    for d in per_img_data:
        h_img = 0
        for g_cls, g_box in d["gts"]:
            g_poly = box(*g_box)
            cands = []
            for lbl, pb, _ in d["db_all"]:
                if mode == "kie" and lbl != g_cls:
                    continue
                p_poly = box(*pb)
                if p_poly.area <= 0:
                    continue
                if (g_poly.intersection(p_poly).area / p_poly.area) >= 0.5:
                    cands.append(pb)
            hit = 0
            if cands:
                mb = [min(c[0] for c in cands), min(c[1] for c in cands),
                      max(c[2] for c in cands), max(c[3] for c in cands)]
                if iou_box(mb, g_box) >= 0.5:
                    hit = 1
            h_img += hit
            all_hits.append(hit)
            cls_hits[g_cls].append(hit)
        img_hits.append((h_img, len(d["gts"])))
    return img_hits, all_hits, cls_hits

def calc_pure_iou_hits(per_img_data, mode="raw"):
    """Pure single-box IoU >= 0.5"""
    img_hits = []
    cls_hits = {c: [] for c in range(4)}
    all_hits = []
    for d in per_img_data:
        h_img = 0
        for g_cls, g_box in d["gts"]:
            hit = 0
            for lbl, pb, _ in d["db_all"]:
                if mode == "kie" and lbl != g_cls:
                    continue
                if iou_box(pb, g_box) >= 0.5:
                    hit = 1
                    break
            h_img += hit
            all_hits.append(hit)
            cls_hits[g_cls].append(hit)
        img_hits.append((h_img, len(d["gts"])))
    return img_hits, all_hits, cls_hits

def boot_img_ci(img_hits, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(img_hits)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        th = sum(img_hits[i][0] for i in idx)
        tg = sum(img_hits[i][1] for i in idx)
        vals.append(th / tg if tg else 0.0)
    vals.sort()
    obs = sum(h for h, _ in img_hits) / sum(g for _, g in img_hits)
    return obs, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def boot_box_ci(hits, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.array(hits)
    n = len(arr)
    vals = [rng.choice(arr, size=n, replace=True).mean() for _ in range(n_boot)]
    return float(arr.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

for label, fn, mode in [
    ("DBNet++ Pure IoU>=0.5 (Raw, 0..4, agnostic)", calc_pure_iou_hits, "raw"),
    ("DBNet++ Pure IoU>=0.5 (KIE, 0..3, class-aware)", calc_pure_iou_hits, "kie"),
    ("DBNet++ Merged-IoU>=0.5 (Raw, 0..4)", calc_merged_hits, "raw"),
    ("DBNet++ Merged-IoU>=0.5 (KIE, 0..3, cùng lớp)", calc_merged_hits, "kie"),
]:
    ih, ah, ch = fn(per_img_data, mode)
    obs, lo_i, hi_i = boot_img_ci(ih)
    _, lo_b, hi_b = boot_box_ci(ah)
    print(f"\n{label}:")
    print(f"  Tổng: {sum(ah)}/{len(ah)} = {obs*100:.1f}% | CI theo ảnh(n=16): [{lo_i*100:.1f}%–{hi_i*100:.1f}%] | CI theo box(n=84): [{lo_b*100:.1f}%–{hi_b*100:.1f}%]")
    for c in range(4):
        arr = ch[c]
        print(f"    {CLASS_NAMES[c]:<10} (n={len(arr):>2}): {sum(arr):>2}/{len(arr):<2} = {100*sum(arr)/len(arr):5.1f}%")

# ==================== PHẦN 3: BẢNG NHÃN 0..4 VÀ TIMESTAMP CỦA P2 ====================
print("\n" + "=" * 80)
print("3. PHÂN BỐ NHÃN DBNET++ (0..4) VÀ ĐỐI CHIẾU P2 ĐỌC ĐÚNG TIMESTAMP")
print("=" * 80)
print(f"{'Ảnh':<12}|{'L0':>3}|{'L1':>3}|{'L2':>3}|{'L3':>3}|{'L4':>4}|{'Tot':>4}|{'P2_TS':<6}|{'GT_TS':>5}|{'L2_in_TS':>8}|{'Any_in_TS':>9}")
print("-" * 80)

p2_correct_total = 0
p2_valid_gt = 0
p2_correct_has_l2_in_gt = 0

for d in per_img_data:
    name = d["name"]
    cnt = Counter(lbl for lbl, _, _ in d["db_all"])
    
    # Check P2 TIMESTAMP accuracy (giống score_all.py)
    gt_ts_str = gts_text[name]["TIMESTAMP"]
    g_date = parse_date(gt_ts_str)
    pred_ts_str = p2_out[name]["pred"].get("TIMESTAMP")
    p_date = parse_date(pred_ts_str)
    if g_date is None:
        p2_status = "NoGT"
    else:
        p2_valid_gt += 1
        ok = (p_date == g_date)
        p2_status = "ĐÚNG" if ok else "SAI"
        if ok:
            p2_correct_total += 1
    
    # GT TIMESTAMP bbox
    gt_ts_boxes = [box(*gb) for gc, gb in d["gts"] if gc == 2]
    
    # Count DB boxes inside GT TIMESTAMP (center inside OR >=50% area inside)
    l2_in_ts = 0
    any_in_ts = 0
    for lbl, pb, txt in d["db_all"]:
        pp = box(*pb)
        if pp.area <= 0:
            continue
        cx, cy = (pb[0]+pb[2])/2.0, (pb[1]+pb[3])/2.0
        pt = Point(cx, cy)
        in_gt = any(gp.contains(pt) or (gp.intersection(pp).area / pp.area >= 0.5) for gp in gt_ts_boxes)
        if in_gt:
            any_in_ts += 1
            if lbl == 2:
                l2_in_ts += 1

    if p2_status == "ĐÚNG":
        if l2_in_ts > 0:
            p2_correct_has_l2_in_gt += 1

    print(f"{name:<12}|{cnt[0]:>3}|{cnt[1]:>3}|{cnt[2]:>3}|{cnt[3]:>3}|{cnt[4]:>4}|{d['n_db']:>4}|{p2_status:<6}|{len(gt_ts_boxes):>5}|{l2_in_ts:>8}|{any_in_ts:>9}")

print("-" * 80)
print(f"P2 đọc đúng TIMESTAMP: {p2_correct_total}/{p2_valid_gt} ảnh có GT ngày giờ.")
print(f"Trong {p2_correct_total} ảnh P2 đọc đúng TIMESTAMP: {p2_correct_has_l2_in_gt} ảnh có khung nhãn 2 (TIMESTAMP) nằm trong GT TIMESTAMP.")
