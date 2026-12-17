"""
Việc 5: Đo độ trễ cùng điều kiện trên GPU cho cấu hình (a) P1' và (d) P3 đầy đủ.
- Tập ảnh: 50 ảnh đầu của dataset_split/images/val (KHÔNG dùng test).
- Khởi động trước 5 ảnh (warmup), batch=1, dùng torch.cuda.synchronize() (khi chạy GPU).
- Báo trung bình / trung vị / P95 (ms) cho từng bước:
    YOLO, VietOCR, LayoutLMv3 (nếu có), Postprocess, End-to-End.
- Dừng ngay nếu torch.cuda.is_available() là False (trừ khi ALLOW_CPU=1).
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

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

import audit_results.final_v2.predict_v4_ablation as pva

OUT_DIR = Path("audit_results/final_v2")
VAL_DIR = Path("dataset_split/images/val")
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
YOLO_WEIGHTS = "runs_v2/v2_v26n_s0/weights/best.pt"
CONF = 0.5


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_one_image(img_path, mode):
    """Đo chi tiết từng bước (ms) cho mode='a_p1_prime' hoặc 'd_p3_full'."""
    img_cv = cv2.imread(str(img_path))
    pil_img = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    h, w = img_cv.shape[:2]

    sync()
    t_e2e_0 = time.perf_counter()

    # 1. YOLO
    t0 = time.perf_counter()
    yolo_res = pva.yolo_model(img_cv, conf=CONF, verbose=False)[0]
    raw_boxes = []
    for b in yolo_res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        x1, y1, x2, y2 = max(0, x1 - 2), max(0, y1 - 2), min(w, x2 + 2), min(h, y2 + 2)
        cls_id = int(b.cls[0]) if hasattr(b, "cls") and len(b.cls) > 0 else 0
        conf_val = float(b.conf[0]) if hasattr(b, "conf") and len(b.conf) > 0 else 0.5
        raw_boxes.append({"box": [x1, y1, x2, y2], "cls": cls_id, "conf": conf_val})
    raw_boxes = sorted(raw_boxes, key=lambda b: (b["box"][1], b["box"][0]))
    sync()
    dt_yolo = (time.perf_counter() - t0) * 1000.0

    # 2. VietOCR
    t1 = time.perf_counter()
    yolo_found = {f: [] for f in pva.CLASS_NAMES.values()}
    words_list, boxes_1000 = [], []
    for item in raw_boxes:
        b = item["box"]
        crop = img_cv[b[1]:b[3], b[0]:b[2]]
        if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
            continue
        pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        text = pva.vietocr.predict(pil_crop).strip()
        if not text:
            continue
        cname = pva.CLASS_NAMES.get(item["cls"])
        if cname:
            yolo_found[cname].append((b[1], item["conf"], text))
        if mode == "d_p3_full":
            words = text.split()
            total_chars = max(1, len(text))
            cur_x, bw = b[0], b[2] - b[0]
            for word in words:
                w_len = int((len(word) / total_chars) * bw)
                x1n = max(0, min(1000, int(1000 * (cur_x / w))))
                y1n = max(0, min(1000, int(1000 * (b[1] / h))))
                x2n = max(0, min(1000, int(1000 * (min(cur_x + w_len, b[2]) / w))))
                y2n = max(0, min(1000, int(1000 * (b[3] / h))))
                boxes_1000.append([x1n, y1n, max(x1n + 1, x2n), max(y1n + 1, y2n)])
                cur_x += w_len + int((1 / total_chars) * bw)
                words_list.append(word)
    sync()
    dt_ocr = (time.perf_counter() - t1) * 1000.0

    # 3. LayoutLMv3 (chỉ ở d_p3_full)
    dt_lm = 0.0
    lm_raw = None
    if mode == "d_p3_full":
        t2 = time.perf_counter()
        if not words_list:
            lm_raw = {f: "Không tìm thấy" for f in pva.CLASS_NAMES.values()}
        else:
            enc = pva.processor(
                pil_img, words_list, boxes=boxes_1000,
                return_tensors="pt", truncation=True, padding="max_length", max_length=512
            )
            word_ids = enc.word_ids(batch_index=0)
            enc = {k: v.to(pva.DEVICE) for k, v in enc.items()}
            with torch.no_grad():
                outputs = pva.layout_model(**enc)
            preds = outputs.logits.argmax(-1).squeeze().tolist()
            entities = {f: [] for f in pva.CLASS_NAMES.values()}
            word_labels = {}
            for tid, wid in enumerate(word_ids):
                if wid is not None and wid not in word_labels:
                    word_labels[wid] = pva.id2label.get(preds[tid], "O")
            for wid, lbl in word_labels.items():
                if lbl == "O" or wid >= len(words_list):
                    continue
                bl = lbl.replace("B-", "").replace("I-", "")
                if bl in entities:
                    cw = words_list[wid].strip()
                    if cw:
                        entities[bl].append(cw)
            lm_raw = {k: (" ".join(entities[k]).strip() or "Không tìm thấy") for k in pva.CLASS_NAMES.values()}
        sync()
        dt_lm = (time.perf_counter() - t2) * 1000.0

    # 4. Postprocess
    t3 = time.perf_counter()
    if mode == "a_p1_prime":
        _ = pva.postprocess_p1_prime(yolo_found)
    else:
        _ = pva.postprocess_layoutlmv3(lm_raw, yolo_found, use_heuristics=True, use_yolo_fallback=True)
    sync()
    dt_post = (time.perf_counter() - t3) * 1000.0

    dt_e2e = (time.perf_counter() - t_e2e_0) * 1000.0
    return {
        "yolo_ms": dt_yolo,
        "vietocr_ms": dt_ocr,
        "layoutlmv3_ms": dt_lm,
        "post_ms": dt_post,
        "e2e_ms": dt_e2e,
    }


def agg_stats(vals):
    a = np.array(vals, dtype=float)
    return {
        "mean_ms": round(float(a.mean()), 2),
        "median_ms": round(float(np.median(a)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_imgs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="Chỉ dùng để smoke test 2-3 ảnh")
    args = ap.parse_args()

    imgs = sorted(p for p in VAL_DIR.iterdir() if p.suffix.lower() in EXT)
    if args.limit:
        warmup_imgs = imgs[:1]
        eval_imgs = imgs[1:1 + args.limit]
    else:
        warmup_imgs = imgs[:args.warmup]
        eval_imgs = imgs[args.warmup:args.warmup + args.n_imgs]

    hw_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== Việc 5: Đo độ trễ ({hw_name}, device={pva.DEVICE}, n={len(eval_imgs)}, warmup={len(warmup_imgs)}) ===")
    pva.init_models(YOLO_WEIGHTS)

    results = {}
    csv_rows = []
    for mode, label in [("a_p1_prime", "(a) P1'"), ("d_p3_full", "(d) P3 đầy đủ")]:
        for wp in warmup_imgs:
            _ = measure_one_image(wp, mode)
        timings = []
        for idx, p in enumerate(eval_imgs, 1):
            t = measure_one_image(p, mode)
            timings.append(t)
        stages = ["yolo_ms", "vietocr_ms", "layoutlmv3_ms", "post_ms", "e2e_ms"]
        st_summary = {s: agg_stats([t[s] for t in timings]) for s in stages}
        results[mode] = {"label": label, "n": len(eval_imgs), "stages": st_summary}
        print(f"\n{label}:")
        for s in stages:
            v = st_summary[s]
            print(f"  {s:<14}: mean={v['mean_ms']:7.2f} ms | median={v['median_ms']:7.2f} ms | P95={v['p95_ms']:7.2f} ms")
            csv_rows.append({"mode": mode, "stage": s, **v})

    if not args.limit:
        out_json = OUT_DIR / "viec5_latency.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"hardware": hw_name, "device": pva.DEVICE, "results": results}, f, ensure_ascii=False, indent=2)
        out_csv = OUT_DIR / "viec5_latency.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["mode", "stage", "mean_ms", "median_ms", "p95_ms"])
            w.writeheader()
            w.writerows(csv_rows)
        print(f"\nĐã lưu: {out_json} và {out_csv}")
    else:
        print("\n[Smoke test hoàn tất — không ghi đè file kết quả chính thức]")


if __name__ == "__main__":
    main()
