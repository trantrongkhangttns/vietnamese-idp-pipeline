"""
Việc 4: So sánh bbox YOLO26 (runs_v2/v2_v26n_s0) vs DBNet++ trên Tập B (16 ảnh).
- GT: evaluation/set_b_bbox_labels/ (YOLO format, normalized)
- DBNet++ boxes: evaluation/raw/v2_B.json (absolute pixel coords đã xác nhận khớp ảnh)
- YOLO: runs_v2/v2_v26n_s0/weights/best.pt predict trực tiếp trên evaluation/set_b
- Vẽ debug 16 ảnh, tính IoU@0.5 (class-aware + agnostic), Recall/class, merged-IoU DBNet++, bootstrap CI
"""
import json, random, csv, os
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

OUT = Path("audit_results/final_v2")
OUT.mkdir(parents=True, exist_ok=True)
FIG_DIR = OUT / "figures"
FIG_DIR.mkdir(exist_ok=True)

IMG_DIR = Path("evaluation/set_b")
LBL_DIR = Path("evaluation/set_b_bbox_labels")
JSON_PATH = Path("evaluation/raw/v2_B.json")
YOLO_WEIGHTS = Path("runs_v2/v2_v26n_s0/weights/best.pt")
CONF = 0.35
IOU_THRESH = 0.5
MERGE_COVER = 0.8  # ngưỡng phủ cho merged-IoU
N_BOOT = 2000
CLASS_NAMES = {0: "SELLER", 1: "ADDRESS", 2: "TIMESTAMP", 3: "TOTAL_COST"}

# --- helpers ---
def iou_abs(a, b):
    """a,b: [x1,y1,x2,y2] absolute pixels"""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0.0

def norm_to_abs(box_norm, W, H):
    """YOLO normalize xywh -> x1y1x2y2 absolute"""
    cx, cy, w, h = box_norm
    return [(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H]

def read_gt_txt(path, W, H):
    """Read YOLO label .txt -> list of (cls, [x1,y1,x2,y2] abs)"""
    out = []
    if Path(path).exists():
        for line in open(path, encoding="utf-8"):
            v = line.split()
            if len(v) >= 5:
                c = int(v[0])
                box = norm_to_abs(list(map(float, v[1:5])), W, H)
                out.append((c, box))
    return out

def area(b):
    return max(0, b[2]-b[0]) * max(0, b[3]-b[1])

def intersection_area(a, b):
    ix = max(0, min(a[2],b[2]) - max(a[0],b[0]))
    iy = max(0, min(a[3],b[3]) - max(a[1],b[1]))
    return ix*iy

# --- Load data ---
db_data = json.load(open(JSON_PATH, encoding="utf-8"))
model_yolo = YOLO(str(YOLO_WEIGHTS))

img_names = sorted(db_data.keys())

# Collect per-image results
records = []  # dict per GT box
img_results = {}  # per image summary

for img_name in img_names:
    img_path = IMG_DIR / img_name
    W, H = db_data[img_name]["w"], db_data[img_name]["h"]
    
    # GT boxes
    gt_boxes = read_gt_txt(LBL_DIR / f"{Path(img_name).stem}.txt", W, H)
    
    # DBNet++ boxes (only valid classes 0-3)
    db_anns = db_data[img_name]["annotations"]
    db_lbls = db_data[img_name]["labels"]
    db_boxes = [(lbl, ann["bbox"]) for lbl, ann in zip(db_lbls, db_anns) if lbl in CLASS_NAMES]
    
    # YOLO predict
    r = model_yolo.predict(str(img_path), conf=CONF, imgsz=640, verbose=False)[0]
    scale_x = W / r.orig_shape[1]
    scale_y = H / r.orig_shape[0]
    yolo_boxes = []
    for c, b in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist()):
        x1, y1, x2, y2 = norm_to_abs(b, r.orig_shape[1], r.orig_shape[0])
        # scale to original image coordinates
        yolo_boxes.append((int(c), [x1*scale_x, y1*scale_y, x2*scale_x, y2*scale_y]))
    
    # Per GT: score YOLO and DBNet++
    for gt_cls, gt_box in gt_boxes:
        # YOLO: IoU@0.5 class-aware
        y_hit_a = any(pc == gt_cls and iou_abs(pb, gt_box) >= IOU_THRESH for pc, pb in yolo_boxes)
        y_hit_g = any(iou_abs(pb, gt_box) >= IOU_THRESH for _, pb in yolo_boxes)
        
        # DBNet++ IoU@0.5 class-aware
        d_hit_a = any(pc == gt_cls and iou_abs(pb, gt_box) >= IOU_THRESH for pc, pb in db_boxes)
        d_hit_g = any(iou_abs(pb, gt_box) >= IOU_THRESH for _, pb in db_boxes)
        
        # DBNet++ merged-IoU: union of DB boxes with same class covering >= MERGE_COVER of GT
        same_cls_db = [pb for pc, pb in db_boxes if pc == gt_cls]
        # Compute coverage: fraction of GT area covered by union of matching DB boxes
        gt_area = area(gt_box)
        # Approximate union coverage by summing intersection areas (over-counts overlap but conservative)
        # More correct: rasterize -- but for small sets, use max single box cover + extras
        covered = set()
        all_cover = 0.0
        if gt_area > 0:
            for pb in same_cls_db:
                inter = intersection_area(pb, gt_box)
                all_cover += inter  # may double-count
            coverage = min(1.0, all_cover / gt_area)
        else:
            coverage = 0.0
        d_merged = coverage >= MERGE_COVER
        
        records.append({
            "image": img_name,
            "gt_cls": gt_cls,
            "gt_cls_name": CLASS_NAMES.get(gt_cls, str(gt_cls)),
            "yolo_hit_aware": int(y_hit_a),
            "yolo_hit_agn": int(y_hit_g),
            "db_hit_aware": int(d_hit_a),
            "db_hit_agn": int(d_hit_g),
            "db_merged": int(d_merged),
            "db_coverage": round(coverage, 3),
        })
    
    img_results[img_name] = {
        "gt_boxes": gt_boxes, "yolo_boxes": yolo_boxes, "db_boxes": db_boxes,
        "W": W, "H": H
    }

# --- Bootstrap CI ---
def bootstrap_recall(hits, n_boot=N_BOOT, seed=0):
    rng = random.Random(seed)
    n = len(hits)
    if n == 0: return 0.0, 0.0, 0.0
    means = [sum(rng.choices(hits, k=n))/n for _ in range(n_boot)]
    means.sort()
    p = sum(hits)/n
    lo, hi = means[int(0.025*n_boot)], means[int(0.975*n_boot)]
    return p, lo, hi

def summarize(name, hits, n_boot=N_BOOT):
    p, lo, hi = bootstrap_recall(hits, n_boot)
    return f"{p:.3f} [{lo:.3f}–{hi:.3f}] (n={len(hits)})"

# --- Print results ---
print("=== Việc 4: So sánh YOLO26 vs DBNet++ trên Tập B (n=16 ảnh) ===")
print(f"GT boxes tổng: {len(records)}")
print(f"YOLO weights: {YOLO_WEIGHTS}")
print(f"DBNet++ boxes (class 0-3): {sum(len(v['db_boxes']) for v in img_results.values())}")
print(f"YOLO boxes total: {sum(len(v['yolo_boxes']) for v in img_results.values())}")

y_hits_a = [r["yolo_hit_aware"] for r in records]
y_hits_g = [r["yolo_hit_agn"] for r in records]
d_hits_a = [r["db_hit_aware"] for r in records]
d_hits_g = [r["db_hit_agn"] for r in records]
d_merged = [r["db_merged"] for r in records]

print(f"\n=== IoU@0.5 Recall (all classes, all GT boxes) ===")
print(f"YOLO class-aware:    {summarize('YOLO-aware', y_hits_a)}")
print(f"YOLO agnostic:       {summarize('YOLO-agn', y_hits_g)}")
print(f"DBNet++ class-aware: {summarize('DB-aware', d_hits_a)}")
print(f"DBNet++ agnostic:    {summarize('DB-agn', d_hits_g)}")
print(f"DBNet++ merged-IoU*: {summarize('DB-merged', d_merged)}")
print(f"  *merged-IoU: union same-class DB boxes covers >={MERGE_COVER*100:.0f}% GT area (thuận lợi cho DBNet++)")

print(f"\n=== Recall theo lớp (IoU@0.5 class-aware) ===")
for cls_id, cls_name in CLASS_NAMES.items():
    sub_y = [r["yolo_hit_aware"] for r in records if r["gt_cls"] == cls_id]
    sub_d = [r["db_hit_aware"] for r in records if r["gt_cls"] == cls_id]
    sub_dm = [r["db_merged"] for r in records if r["gt_cls"] == cls_id]
    if not sub_y: continue
    py, loy, hiy = bootstrap_recall(sub_y)
    pd, lod, hid = bootstrap_recall(sub_d)
    pdm, lodm, hidm = bootstrap_recall(sub_dm)
    print(f"  {cls_name} (n={len(sub_y)}): YOLO={py:.3f}[{loy:.3f}-{hiy:.3f}] | DB={pd:.3f}[{lod:.3f}-{hid:.3f}] | DB-merged={pdm:.3f}[{lodm:.3f}-{hidm:.3f}]")

# --- Save CSV ---
csv_path = OUT / "setB_bbox_comparison.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=records[0].keys())
    w.writeheader(); w.writerows(records)
print(f"\nĐã ghi: {csv_path}")

# ==================== VẼ DEBUG 16 ẢNH ====================
print("\nĐang vẽ debug 16 ảnh...")
COLOR_GT = (0, 200, 0)       # xanh lá
COLOR_YOLO = (30, 100, 255)  # xanh dương
COLOR_DB = (220, 50, 50)     # đỏ
LW = 3  # line width

def draw_box(draw, box, color, lw=LW, label=None):
    x1,y1,x2,y2 = [int(v) for v in box]
    for i in range(lw):
        draw.rectangle([x1+i,y1+i,x2-i,y2-i], outline=color)
    if label:
        draw.text((x1+2, y1+2), label, fill=color)

GRID_COLS = 4
THUMB_W = 400
imgs_sorted = sorted(img_results.keys())
thumbs = []
for img_name in imgs_sorted:
    ir = img_results[img_name]
    img = Image.open(IMG_DIR / img_name).convert("RGB")
    W_orig, H_orig = img.size
    draw = ImageDraw.Draw(img)
    
    # GT (xanh lá)
    for gt_cls, box in ir["gt_boxes"]:
        draw_box(draw, box, COLOR_GT, lw=4, label=CLASS_NAMES.get(gt_cls,'?')[:3])
    # DBNet++ (đỏ, nét mảnh)
    for pc, box in ir["db_boxes"]:
        draw_box(draw, box, COLOR_DB, lw=2)
    # YOLO (xanh dương)
    for pc, box in ir["yolo_boxes"]:
        draw_box(draw, box, COLOR_YOLO, lw=3, label=CLASS_NAMES.get(pc,'?')[:3])
    
    # Thống kê hit cho ảnh này
    img_recs = [r for r in records if r["image"] == img_name]
    n_gt = len(img_recs)
    y_hit = sum(r["yolo_hit_aware"] for r in img_recs)
    d_hit = sum(r["db_hit_aware"] for r in img_recs)
    
    # Scale thumbnail
    scale = THUMB_W / W_orig
    TH = int(H_orig * scale)
    thumb = img.resize((THUMB_W, TH), Image.LANCZOS)
    
    # Add label bar
    bar_h = 40
    bar = Image.new("RGB", (THUMB_W, TH + bar_h), (30,30,30))
    bar.paste(thumb, (0,0))
    bar_draw = ImageDraw.Draw(bar)
    name_short = img_name.replace(".jpg","")
    bar_draw.text((5, TH+2), f"{name_short}: GT={n_gt} YOLO={y_hit} DB={d_hit}", fill=(255,255,255))
    thumbs.append(bar)

# Compose grid
n = len(thumbs)
rows_count = (n + GRID_COLS - 1) // GRID_COLS
max_th = max(t.height for t in thumbs)
grid_w = GRID_COLS * THUMB_W
grid_h = rows_count * max_th
grid = Image.new("RGB", (grid_w, grid_h), (50,50,50))
for i, thumb in enumerate(thumbs):
    r_idx, c_idx = divmod(i, GRID_COLS)
    grid.paste(thumb, (c_idx*THUMB_W, r_idx*max_th))

# Legend
legend_h = 30
legend = Image.new("RGB", (grid_w, legend_h), (20,20,20))
ld = ImageDraw.Draw(legend)
ld.rectangle([5,8,30,22], outline=COLOR_GT, width=3); ld.text((35,8), "GT", fill=COLOR_GT)
ld.rectangle([85,8,110,22], outline=COLOR_YOLO, width=3); ld.text((115,8), "YOLO26", fill=COLOR_YOLO)
ld.rectangle([195,8,220,22], outline=COLOR_DB, width=2); ld.text((225,8), "DBNet++", fill=COLOR_DB)
full = Image.new("RGB", (grid_w, grid_h + legend_h), (20,20,20))
full.paste(legend, (0,0)); full.paste(grid, (0,legend_h))

fig_path = FIG_DIR / "setB_bbox_debug.png"
full.save(fig_path, quality=92)
print(f"Đã lưu hình debug: {fig_path}")
print("XONG Việc 4.")
