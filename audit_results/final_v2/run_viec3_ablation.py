"""
Việc 3: Tách đóng góp của LayoutLMv3 trên Tập B (n=16) và Tập test mới (n=174).
4 cấu hình cố định (conf=0.5, YOLO=runs_v2/v2_v26n_s0/weights/best.pt, Base VietOCR):
  (a) p1_prime  : Luật + regex theo nhãn YOLO (không LayoutLMv3)
  (b) lmv3_raw  : LayoutLMv3 thô (USE_HEURISTICS=0, USE_YOLO_FALLBACK=0)
  (c) lmv3_heur : LayoutLMv3 + heuristics (USE_HEURISTICS=1, USE_YOLO_FALLBACK=0)
  (d) p3_full   : P3 đầy đủ (USE_HEURISTICS=1, USE_YOLO_FALLBACK=1)
"""
import argparse
import ast
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import Levenshtein
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.getcwd())
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from evaluation.common import load_gt_B, parse_date, money_set, FIELDS
from audit_results.final_v2.predict_v4_ablation import (
    init_models,
    extract_frontend_and_lm_raw,
    postprocess_p1_prime,
    postprocess_layoutlmv3,
)

OUT_DIR = Path("audit_results/final_v2")
PREDS_DIR = OUT_DIR / "preds"
PREDS_DIR.mkdir(parents=True, exist_ok=True)
TEST_FLAG = OUT_DIR / "viec3_test_eval_done.flag"
YOLO_WEIGHTS = "runs_v2/v2_v26n_s0/weights/best.pt"
CONF = 0.5

CONFIGS = [
    ("a_p1_prime", "P1' (YOLO + luật/regex)"),
    ("b_lmv3_raw", "LayoutLMv3 thô (no heur, no fb)"),
    ("c_lmv3_heur", "LayoutLMv3 + heuristics (no fb)"),
    ("d_p3_full", "P3 đầy đủ (+heur +YOLO fb)"),
]

# ---------- Metrics (khớp evaluate_v4_pipeline.py) ----------
def normalize_string(s):
    if not s or s == "Không tìm thấy":
        return ""
    return re.sub(r'[\s.,/\\:\-_]+', '', str(s)).strip().lower()

def check_total_cost_match(pred_cost, gt_cost):
    if not gt_cost:
        return None
    p_norm = normalize_string(pred_cost)
    g_norm = normalize_string(gt_cost)
    if p_norm and g_norm and p_norm == g_norm:
        return True
    p_digits = re.sub(r'\D', '', str(pred_cost or ''))
    g_digits = re.sub(r'\D', '', str(gt_cost or ''))
    if p_digits and g_digits:
        if p_digits == g_digits:
            return True
        g_mset = money_set(gt_cost)
        if g_mset and p_digits in g_mset:
            return True
    return False

def check_timestamp_match(pred_time, gt_time):
    if not gt_time:
        return None
    p_norm = normalize_string(pred_time)
    g_norm = normalize_string(gt_time)
    if p_norm and g_norm and (p_norm == g_norm or p_norm in g_norm or g_norm in p_norm):
        return True
    p_date = parse_date(pred_time)
    g_date = parse_date(gt_time)
    if p_date and g_date:
        return p_date == g_date
    return False

def compute_cer(pred_text, gt_text):
    if not gt_text:
        return None
    norm = lambda x: re.sub(r'\s+', ' ', (str(x) if x and x != "Không tìm thấy" else '').lower()).strip()
    p = norm(pred_text)
    g = norm(gt_text)
    if not g:
        return None
    return min(1.0, Levenshtein.distance(p, g) / len(g))

def load_gt_test():
    df = pd.read_csv("mcocr_raw_data/mcocr_train_df.csv").set_index("img_id")
    manifest = pd.read_csv("dataset_split/split_manifest.csv")
    test_names = sorted(manifest[manifest["split"] == "test"]["image"].tolist())
    gts = {}
    for name in test_names:
        if not name.startswith("mcocr_public_") or name not in df.index:
            continue
        row = df.loc[name]
        if row[["anno_labels", "anno_texts", "anno_polygons"]].isna().any():
            continue
        labels = row["anno_labels"].split("|||")
        texts = row["anno_texts"].split("|||")
        polys = ast.literal_eval(row["anno_polygons"])
        if not (len(labels) == len(texts) == len(polys)):
            continue
        items = {f: [] for f in FIELDS}
        for l, t, p in zip(labels, texts, polys):
            if l in items:
                items[l].append((p["bbox"][1], t))
        gts[name] = {f: " ".join(t for _, t in sorted(items[f])) for f in FIELDS}
    return gts, "dataset_split/images/test"

# ---------- Statistics ----------
def boot_ci(vals, n_boot=2000, seed=42):
    arr = np.array(vals, dtype=float)
    n = len(arr)
    if n == 0:
        return None, None, None, 0
    rng = np.random.default_rng(seed)
    means = [rng.choice(arr, size=n, replace=True).mean() for _ in range(n_boot)]
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), n

def paired_stats_binary(vals_x, vals_d, n_boot=2000, seed=42):
    """So sánh cặp (d - x) trên tập ảnh có nhãn cả 2. d thắng = d==1 & x==0."""
    pairs = [(x, d) for x, d in zip(vals_x, vals_d) if x is not None and d is not None]
    n = len(pairs)
    if n == 0:
        return {}
    d_win = sum(1 for x, d in pairs if d and not x)
    x_win = sum(1 for x, d in pairs if x and not d)
    ties = n - d_win - x_win
    diffs = np.array([float(d) - float(x) for x, d in pairs])
    rng = np.random.default_rng(seed)
    bmeans = [rng.choice(diffs, size=n, replace=True).mean() for _ in range(n_boot)]
    p_val = float(binomtest(d_win, d_win + x_win, 0.5).pvalue) if (d_win + x_win) > 0 else 1.0
    return {
        "n": n, "d_win": d_win, "tie": ties, "x_win": x_win,
        "diff_mean": float(diffs.mean()),
        "diff_ci": [float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))],
        "p_mcnemar": p_val,
    }

def paired_stats_cer(vals_x, vals_d, n_boot=2000, seed=42):
    """CER: thấp hơn là tốt hơn. d thắng = CER(d) < CER(x) - 1e-9. diff = CER(d) - CER(x) (âm = d tốt hơn)."""
    pairs = [(x, d) for x, d in zip(vals_x, vals_d) if x is not None and d is not None]
    n = len(pairs)
    if n == 0:
        return {}
    d_win = sum(1 for x, d in pairs if d < x - 1e-9)
    x_win = sum(1 for x, d in pairs if x < d - 1e-9)
    ties = n - d_win - x_win
    diffs = np.array([float(d) - float(x) for x, d in pairs])
    rng = np.random.default_rng(seed)
    bmeans = [rng.choice(diffs, size=n, replace=True).mean() for _ in range(n_boot)]
    nz = diffs[np.abs(diffs) > 1e-9]
    p_val = float(wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
    return {
        "n": n, "d_win": d_win, "tie": ties, "x_win": x_win,
        "diff_mean": float(diffs.mean()),
        "diff_ci": [float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))],
        "p_wilcoxon": p_val,
    }

def run_split(split_name):
    if split_name == "test" and TEST_FLAG.exists() and os.getenv("FORCE") != "1":
        raise SystemExit("Tập test đã được đánh giá ở Việc 3 (viec3_test_eval_done.flag tồn tại). Dừng!")

    if split_name == "B":
        gts, img_dir = load_gt_B("evaluation/set_b.csv"), "evaluation/set_b"
    elif split_name == "test":
        gts, img_dir = load_gt_test()
    else:
        raise ValueError(split_name)

    print(f"\n=== Đánh giá Việc 3 trên tập {split_name} (n={len(gts)} ảnh) ===")
    init_models(YOLO_WEIGHTS)

    all_preds = {cfg_id: {} for cfg_id, _ in CONFIGS}
    per_img_rows = []
    fb_trig_counts = {"any": 0, "SELLER": 0, "ADDRESS": 0, "TIMESTAMP": 0, "TOTAL_COST": 0}
    fb_chg_counts = {"any": 0, "SELLER": 0, "ADDRESS": 0, "TIMESTAMP": 0, "TOTAL_COST": 0}

    names = sorted(gts.keys())
    t_start = time.time()
    for i, name in enumerate(names, 1):
        img_path = os.path.join(img_dir, name)
        gt = gts[name]
        t0 = time.time()
        yolo_found, lm_raw = extract_frontend_and_lm_raw(img_path, conf=CONF)
        sec_fe = time.time() - t0

        res_a, meta_a = postprocess_p1_prime(yolo_found)
        res_b, meta_b = postprocess_layoutlmv3(lm_raw, yolo_found, use_heuristics=False, use_yolo_fallback=False)
        res_c, meta_c = postprocess_layoutlmv3(lm_raw, yolo_found, use_heuristics=True, use_yolo_fallback=False)
        res_d, meta_d = postprocess_layoutlmv3(lm_raw, yolo_found, use_heuristics=True, use_yolo_fallback=True)

        if meta_d["any_triggered"]:
            fb_trig_counts["any"] += 1
        if meta_d["any_changed"]:
            fb_chg_counts["any"] += 1
        for f in FIELDS:
            if meta_d["fallback_triggered"].get(f):
                fb_trig_counts[f] += 1
            if meta_d["fallback_changed"].get(f):
                fb_chg_counts[f] += 1

        variants = [
            ("a_p1_prime", res_a, meta_a),
            ("b_lmv3_raw", res_b, meta_b),
            ("c_lmv3_heur", res_c, meta_c),
            ("d_p3_full", res_d, meta_d),
        ]
        row = {"image": name, "sec_frontend": round(sec_fe, 3),
               "d_fb_any_trig": int(meta_d["any_triggered"]),
               "d_fb_any_chg": int(meta_d["any_changed"])}

        for cfg_id, pred, meta in variants:
            cost_ok = check_total_cost_match(pred.get("TOTAL_COST"), gt.get("TOTAL_COST"))
            ts_ok = check_timestamp_match(pred.get("TIMESTAMP"), gt.get("TIMESTAMP"))
            s_cer = compute_cer(pred.get("SELLER"), gt.get("SELLER"))
            a_cer = compute_cer(pred.get("ADDRESS"), gt.get("ADDRESS"))

            all_preds[cfg_id][name] = {
                "pred": pred, "gt": gt, "sec": sec_fe, "meta": meta,
                "scores": {"total_ok": cost_ok, "date_ok": ts_ok, "seller_cer": s_cer, "addr_cer": a_cer},
            }
            row[f"{cfg_id}_total_ok"] = "" if cost_ok is None else int(cost_ok)
            row[f"{cfg_id}_date_ok"] = "" if ts_ok is None else int(ts_ok)
            row[f"{cfg_id}_seller_cer"] = "" if s_cer is None else round(s_cer, 4)
            row[f"{cfg_id}_addr_cer"] = "" if a_cer is None else round(a_cer, 4)
        per_img_rows.append(row)

        if i % 10 == 0 or i == len(names):
            el = time.time() - t_start
            print(f"  [{i}/{len(names)}] {el:.1f}s ({el/i:.2f}s/ảnh)", flush=True)

    # Lưu ngay toàn bộ 4 file JSON + CSV
    for cfg_id, _ in CONFIGS:
        p = PREDS_DIR / f"{split_name}_{cfg_id}.json"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(all_preds[cfg_id], f, ensure_ascii=False, indent=2)

    csv_path = OUT_DIR / f"viec3_{split_name}_per_image.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_img_rows[0].keys()))
        w.writeheader()
        w.writerows(per_img_rows)

    if split_name == "test":
        TEST_FLAG.write_text("done", encoding="utf-8")

    # Tổng hợp thống kê & CI & paired comparisons
    summary_stats = {}
    per_cfg_vecs = {cfg_id: {"total": [], "date": [], "seller": [], "addr": []} for cfg_id, _ in CONFIGS}
    for name in names:
        for cfg_id, _ in CONFIGS:
            sc = all_preds[cfg_id][name]["scores"]
            per_cfg_vecs[cfg_id]["total"].append(None if sc["total_ok"] is None else int(sc["total_ok"]))
            per_cfg_vecs[cfg_id]["date"].append(None if sc["date_ok"] is None else int(sc["date_ok"]))
            per_cfg_vecs[cfg_id]["seller"].append(sc["seller_cer"])
            per_cfg_vecs[cfg_id]["addr"].append(sc["addr_cer"])

    for cfg_id, cfg_label in CONFIGS:
        v = per_cfg_vecs[cfg_id]
        summary_stats[cfg_id] = {
            "label": cfg_label,
            "TOTAL_COST": boot_ci([x for x in v["total"] if x is not None]),
            "TIMESTAMP": boot_ci([x for x in v["date"] if x is not None]),
            "SELLER_CER": boot_ci([x for x in v["seller"] if x is not None]),
            "ADDRESS_CER": boot_ci([x for x in v["addr"] if x is not None]),
        }

    paired = {}
    d_v = per_cfg_vecs["d_p3_full"]
    for cfg_id in ["a_p1_prime", "b_lmv3_raw", "c_lmv3_heur"]:
        x_v = per_cfg_vecs[cfg_id]
        paired[f"{cfg_id}_vs_d"] = {
            "TOTAL_COST": paired_stats_binary(x_v["total"], d_v["total"]),
            "TIMESTAMP": paired_stats_binary(x_v["date"], d_v["date"]),
            "SELLER_CER": paired_stats_cer(x_v["seller"], d_v["seller"]),
            "ADDRESS_CER": paired_stats_cer(x_v["addr"], d_v["addr"]),
        }

    stats_out = {
        "split": split_name,
        "n_images": len(names),
        "yolo_weights": YOLO_WEIGHTS,
        "conf": CONF,
        "summary": summary_stats,
        "paired_vs_d": paired,
        "fallback_d_triggered": {k: {"count": v, "pct": round(100*v/len(names), 2)} for k, v in fb_trig_counts.items()},
        "fallback_d_changed": {k: {"count": v, "pct": round(100*v/len(names), 2)} for k, v in fb_chg_counts.items()},
    }
    stats_path = OUT_DIR / f"viec3_stats_{split_name}.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_out, f, ensure_ascii=False, indent=2)

    print(f"\nĐã lưu: {stats_path}")
    for cfg_id, _ in CONFIGS:
        s = summary_stats[cfg_id]
        tc, ts, sc, ac = s["TOTAL_COST"], s["TIMESTAMP"], s["SELLER_CER"], s["ADDRESS_CER"]
        print(f"  {cfg_id:<12} | TOTAL={tc[0]*100:5.1f}% [{tc[1]*100:4.1f}-{tc[2]*100:4.1f}] (n={tc[3]})"
              f" | TS={ts[0]*100:5.1f}% [{ts[1]*100:4.1f}-{ts[2]*100:4.1f}] (n={ts[3]})"
              f" | SEL={sc[0]:.3f} [{sc[1]:.3f}-{sc[2]:.3f}]"
              f" | ADDR={ac[0]:.3f} [{ac[1]:.3f}-{ac[2]:.3f}]")
    print(f"  Fallback (d) triggered: {fb_trig_counts['any']}/{len(names)} ({100*fb_trig_counts['any']/len(names):.1f}%) | changed: {fb_chg_counts['any']}/{len(names)} ({100*fb_chg_counts['any']/len(names):.1f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["B", "test"], required=True)
    args = ap.parse_args()
    run_split(args.split)
