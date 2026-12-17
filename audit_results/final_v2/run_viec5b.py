"""
Việc 5b: Đo độ nhạy ngưỡng conf=0.35 so với conf=0.5 trên tập VAL (KHÔNG đụng test).
- Đánh giá cấu hình (a) P1' và (d) P3 đầy đủ trên các ảnh có nhãn chữ của dataset_split/images/val (n=173).
- Detector: runs_v2/v2_v26n_s0/weights/best.pt, Base VietOCR.
- Dừng ngay nếu torch.cuda.is_available() là False (trừ khi ALLOW_CPU=1).
"""
import argparse
import ast
import csv
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, os.getcwd())
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

if not torch.cuda.is_available() and os.getenv("ALLOW_CPU") != "1":
    raise SystemExit(
        "LỖI: torch.cuda.is_available() == False (không có GPU).\n"
        "Hãy chạy script này trên terminal Windows có GPU, hoặc đặt ALLOW_CPU=1 nếu chỉ muốn test."
    )

from evaluation.common import FIELDS
from audit_results.final_v2.predict_v4_ablation import (
    init_models,
    extract_frontend_and_lm_raw,
    postprocess_p1_prime,
    postprocess_layoutlmv3,
    DEVICE,
)
from audit_results.final_v2.run_viec3_ablation import (
    check_total_cost_match,
    check_timestamp_match,
    compute_cer,
)

OUT_DIR = Path("audit_results/final_v2")
YOLO_WEIGHTS = "runs_v2/v2_v26n_s0/weights/best.pt"


def load_gt_val():
    df = pd.read_csv("mcocr_raw_data/mcocr_train_df.csv").set_index("img_id")
    manifest = pd.read_csv("dataset_split/split_manifest.csv")
    val_names = sorted(manifest[manifest["split"] == "val"]["image"].tolist())
    gts = {}
    for name in val_names:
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
    return gts, "dataset_split/images/val"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="Chỉ dùng để smoke test 2-3 ảnh")
    args = ap.parse_args()

    gts, img_dir = load_gt_val()
    names = sorted(gts.keys())
    if args.limit:
        names = names[:args.limit]

    hw_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== Việc 5b: Độ nhạy conf (0.35 vs 0.5) trên VAL (n={len(names)}, {hw_name}) ===")
    init_models(YOLO_WEIGHTS)

    rows = []
    summary = {}
    for conf in [0.35, 0.5]:
        sc_a = {"total": [], "date": [], "seller": [], "addr": []}
        sc_d = {"total": [], "date": [], "seller": [], "addr": []}
        for i, name in enumerate(names, 1):
            gt = gts[name]
            yolo_found, lm_raw = extract_frontend_and_lm_raw(os.path.join(img_dir, name), conf=conf)
            pred_a, _ = postprocess_p1_prime(yolo_found)
            pred_d, _ = postprocess_layoutlmv3(lm_raw, yolo_found, use_heuristics=True, use_yolo_fallback=True)
            for sc, pred in [(sc_a, pred_a), (sc_d, pred_d)]:
                tc = check_total_cost_match(pred.get("TOTAL_COST"), gt.get("TOTAL_COST"))
                ts = check_timestamp_match(pred.get("TIMESTAMP"), gt.get("TIMESTAMP"))
                se = compute_cer(pred.get("SELLER"), gt.get("SELLER"))
                ad = compute_cer(pred.get("ADDRESS"), gt.get("ADDRESS"))
                if tc is not None: sc["total"].append(int(tc))
                if ts is not None: sc["date"].append(int(ts))
                if se is not None: sc["seller"].append(se)
                if ad is not None: sc["addr"].append(ad)
            if i % 30 == 0 or i == len(names):
                print(f"  [conf={conf}] {i}/{len(names)}", flush=True)

        for cfg_name, sc in [("a_p1_prime", sc_a), ("d_p3_full", sc_d)]:
            rec = {
                "conf": conf,
                "config": cfg_name,
                "n_images": len(names),
                "total_acc_pct": round(100.0 * sum(sc["total"]) / max(1, len(sc["total"])), 2),
                "total_n": len(sc["total"]),
                "timestamp_acc_pct": round(100.0 * sum(sc["date"]) / max(1, len(sc["date"])), 2),
                "timestamp_n": len(sc["date"]),
                "seller_cer": round(sum(sc["seller"]) / max(1, len(sc["seller"])), 4),
                "seller_n": len(sc["seller"]),
                "address_cer": round(sum(sc["addr"]) / max(1, len(sc["addr"])), 4),
                "address_n": len(sc["addr"]),
            }
            rows.append(rec)
            summary[f"{cfg_name}_conf{conf}"] = rec
            print(f"  {cfg_name:<11} conf={conf}: TOTAL={rec['total_acc_pct']:.1f}% | TS={rec['timestamp_acc_pct']:.1f}% | SEL_CER={rec['seller_cer']:.3f} | ADDR_CER={rec['address_cer']:.3f}")

    if not args.limit:
        out_json = OUT_DIR / "viec5b_conf_sensitivity.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"hardware": hw_name, "device": DEVICE, "results": summary}, f, ensure_ascii=False, indent=2)
        out_csv = OUT_DIR / "viec5b_conf_sensitivity.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nĐã lưu: {out_json} và {out_csv}")
    else:
        print("\n[Smoke test hoàn tất — không ghi đè file kết quả chính thức]")


if __name__ == "__main__":
    main()
