import re, os, ast
import pandas as pd
import editdistance

FIELDS = ["SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST"]
NUM_RE = re.compile(r'\d{1,3}(?:[.,\s]\d{3})+|\d+')
DATE_RES = [
    (re.compile(r'(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})'), "ymd"),
    (re.compile(r'(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})'), "dmy"),
    (re.compile(r'(\d{1,2})\s*thg\s*(\d{1,2})[, .\-]*(\d{4})', re.I), "dmy"),
]

def parse_date(s):
    if not s: return None
    for rx, order in DATE_RES:
        m = rx.search(s)
        if m:
            a, b, c = map(int, m.groups())
            y, mo, d = (a, b, c) if order == "ymd" else (c, b, a)
            if y < 100: y += 2000
            if 1 <= mo <= 12 and 1 <= d <= 31:
                return (y, mo, d)
    return None

def money_set(s):
    out = set()
    for m in NUM_RE.findall(s or ""):
        digits = re.sub(r'\D', '', m)
        if digits and int(digits) >= 1000:
            out.add(digits)
    return out

def cer(pred, gt):
    norm = lambda x: re.sub(r'\s+', ' ', (x or '').lower()).strip()
    p, g = norm(pred), norm(gt)
    return min(1.0, editdistance.eval(p, g) / len(g)) if g else None

def load_gt_A(csv_path="mcocr_raw_data/mcocr_train_df.csv", img_dir="dataset/images/val"):
    df = pd.read_csv(csv_path).set_index("img_id")
    gts = {}
    for name in sorted(os.listdir(img_dir)):
        if not (name.startswith("mcocr_public_") and name.lower().endswith(".jpg")) or name not in df.index:
            continue
        row = df.loc[name]
        if row[["anno_labels", "anno_texts", "anno_polygons"]].isna().any():
            continue
        labels, texts = row["anno_labels"].split("|||"), row["anno_texts"].split("|||")
        polys = ast.literal_eval(row["anno_polygons"])
        if not (len(labels) == len(texts) == len(polys)):
            continue
        items = {f: [] for f in FIELDS}
        for l, t, p in zip(labels, texts, polys):
            if l in items:
                items[l].append((p["bbox"][1], t))
        gts[name] = {f: " ".join(t for _, t in sorted(items[f])) for f in FIELDS}
    return gts

def load_gt_B(csv_path="evaluation/set_b.csv"):
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    return {r["file"]: {"SELLER": r["seller"], "ADDRESS": r["address"],
                        "TIMESTAMP": r["timestamp"], "TOTAL_COST": r["total_cost"]}
            for _, r in df.iterrows()}