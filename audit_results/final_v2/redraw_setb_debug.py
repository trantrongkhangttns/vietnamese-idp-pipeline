"""Vẽ lại hình debug 16 ảnh Tập B (Việc 4): thêm nhãn 4 (OTHER) màu cam mảnh để thấy toàn bộ khung DBNet++."""
import json
from pathlib import Path
from PIL import Image, ImageDraw
from ultralytics import YOLO

OUT = Path("audit_results/final_v2")
FIG_DIR = OUT / "figures"
IMG_DIR = Path("evaluation/set_b")
LBL_DIR = Path("evaluation/set_b_bbox_labels")
JSON_PATH = Path("evaluation/raw/v2_B.json")
YOLO_WEIGHTS = Path("runs_v2/v2_v26n_s0/weights/best.pt")
CONF = 0.35
CLASS_NAMES = {0: "SELLER", 1: "ADDRESS", 2: "TIMESTAMP", 3: "TOTAL_COST"}

def iou_abs(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0.0

def norm_to_abs(b, W, H):
    cx, cy, w, h = b
    return [(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H]

db_data = json.load(open(JSON_PATH, encoding="utf-8"))
model_yolo = YOLO(str(YOLO_WEIGHTS))

COLOR_GT = (0, 210, 0)         # Xanh lá
COLOR_YOLO = (30, 120, 255)    # Xanh dương
COLOR_DB_KIE = (230, 40, 40)   # Đỏ (DBNet++ KIE nhãn 0-3)
COLOR_DB_OTH = (255, 165, 0)   # Cam (DBNet++ OTHER nhãn 4)

def draw_box(draw, box, color, lw=2, label=None):
    x1, y1, x2, y2 = [int(v) for v in box]
    for i in range(lw):
        draw.rectangle([x1+i, y1+i, x2-i, y2-i], outline=color)
    if label:
        draw.text((x1+2, y1+2), label, fill=color)

GRID_COLS = 4
THUMB_W = 420
imgs_sorted = [f"hoadon{i}.jpg" for i in range(1, 17)]
thumbs = []

for img_name in imgs_sorted:
    W, H = db_data[img_name]["w"], db_data[img_name]["h"]
    gt_boxes = []
    lbl_file = LBL_DIR / f"{Path(img_name).stem}.txt"
    if lbl_file.exists():
        for line in open(lbl_file, encoding="utf-8"):
            v = line.split()
            if len(v) >= 5:
                gt_boxes.append((int(v[0]), norm_to_abs(list(map(float, v[1:5])), W, H)))

    db_kie = []
    db_oth = []
    for lbl, ann in zip(db_data[img_name]["labels"], db_data[img_name]["annotations"]):
        if lbl in CLASS_NAMES:
            db_kie.append((lbl, ann["bbox"]))
        else:
            db_oth.append((lbl, ann["bbox"]))

    r = model_yolo.predict(str(IMG_DIR / img_name), conf=CONF, imgsz=640, verbose=False)[0]
    sx, sy = W / r.orig_shape[1], H / r.orig_shape[0]
    yolo_boxes = []
    for c, b in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist()):
        x1, y1, x2, y2 = norm_to_abs(b, r.orig_shape[1], r.orig_shape[0])
        yolo_boxes.append((int(c), [x1*sx, y1*sy, x2*sx, y2*sy]))

    # Hits: YOLO pure aware & DBNet++ Raw merged
    y_hit = sum(1 for gc, gb in gt_boxes if any(pc == gc and iou_abs(pb, gb) >= 0.5 for pc, pb in yolo_boxes))
    # DB Raw merged hits (chuẩn bbox_study)
    db_all_boxes = [b for _, b in db_kie] + [b for _, b in db_oth]
    db_merged_hit = 0
    for gc, gb in gt_boxes:
        cands = []
        for pb in db_all_boxes:
            pa = max(0.0, pb[2]-pb[0])*max(0.0, pb[3]-pb[1])
            if pa <= 0: continue
            ix = max(0.0, min(gb[2], pb[2]) - max(gb[0], pb[0]))
            iy = max(0.0, min(gb[3], pb[3]) - max(gb[1], pb[1]))
            if (ix*iy)/pa >= 0.5:
                cands.append(pb)
        if cands:
            mb = [min(c[0] for c in cands), min(c[1] for c in cands), max(c[2] for c in cands), max(c[3] for c in cands)]
            if iou_abs(mb, gb) >= 0.5:
                db_merged_hit += 1

    img = Image.open(IMG_DIR / img_name).convert("RGB")
    draw = ImageDraw.Draw(img)
    # Vẽ từ dưới lên: DB OTHER (cam mảnh) -> DB KIE (đỏ) -> YOLO (xanh dương) -> GT (xanh lá)
    for _, box in db_oth:
        draw_box(draw, box, COLOR_DB_OTH, lw=1)
    for pc, box in db_kie:
        draw_box(draw, box, COLOR_DB_KIE, lw=2)
    for pc, box in yolo_boxes:
        draw_box(draw, box, COLOR_YOLO, lw=3, label=CLASS_NAMES.get(pc, "?")[:3])
    for gc, box in gt_boxes:
        draw_box(draw, box, COLOR_GT, lw=4, label=CLASS_NAMES.get(gc, "?")[:3])

    TH = int(H * (THUMB_W / W))
    thumb = img.resize((THUMB_W, TH), Image.LANCZOS)
    bar_h = 34
    bar = Image.new("RGB", (THUMB_W, TH + bar_h), (25, 25, 25))
    bar.paste(thumb, (0, 0))
    ImageDraw.Draw(bar).text(
        (6, TH + 8),
        f"{Path(img_name).stem}: GT={len(gt_boxes)} | YOLO={y_hit} | DB_mRaw={db_merged_hit} (nDB={len(db_all_boxes)})",
        fill=(255, 255, 255)
    )
    thumbs.append(bar)

max_th = max(t.height for t in thumbs)
grid_w = GRID_COLS * THUMB_W
grid_h = ((len(thumbs) + GRID_COLS - 1) // GRID_COLS) * max_th
grid = Image.new("RGB", (grid_w, grid_h), (40, 40, 40))
for i, t in enumerate(thumbs):
    r_idx, c_idx = divmod(i, GRID_COLS)
    grid.paste(t, (c_idx * THUMB_W, r_idx * max_th))

legend_h = 36
full = Image.new("RGB", (grid_w, grid_h + legend_h), (18, 18, 18))
ld = ImageDraw.Draw(full)
items = [
    (COLOR_GT, "GT (4 lớp)"),
    (COLOR_YOLO, "YOLO26 (v2_v26n_s0)"),
    (COLOR_DB_KIE, "DBNet++ KIE (0-3)"),
    (COLOR_DB_OTH, "DBNet++ OTHER (nhãn 4)"),
]
x_cur = 15
for col, text in items:
    ld.rectangle([x_cur, 10, x_cur + 24, 24], outline=col, width=3)
    ld.text((x_cur + 30, 10), text, fill=col)
    x_cur += 220
full.paste(grid, (0, legend_h))

out_path = FIG_DIR / "setB_bbox_debug.png"
full.save(out_path, quality=92)
print(f"Đã lưu hình debug mới (có nhãn 4 OTHER): {out_path}")
