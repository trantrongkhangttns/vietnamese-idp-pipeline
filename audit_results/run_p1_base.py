import os, sys, time, json, re, cv2, gc
sys.path.insert(0, os.getcwd())
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor
from evaluation.common import load_gt_A, load_gt_B

CLASS_NAMES = {0: "SELLER", 1: "ADDRESS", 2: "TIMESTAMP", 3: "TOTAL_COST"}
MERGE = {"ADDRESS", "TOTAL_COST"}
DATE_RE = re.compile(r'(\d{4}[/\-]\d{1,2}[/\-]\d{1,2}|\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{1,2}\s*thg\s*\d{1,2}[, .\-]*\d{4})', re.I)

def run_p1(use_finetuned=False, set_name='A'):
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"\n--- Running P1 ({'Finetuned' if use_finetuned else 'Base'} VietOCR) on Set {set_name} (dev={dev}) ---", flush=True)
    
    yolo = YOLO("weights/best_yolo26.pt")
    cfg = Cfg.load_config_from_name("vgg_transformer")
    if use_finetuned:
        cfg["weights"] = "weights/vietocr_finetuned.pth"
    cfg["device"] = dev
    ocr = Predictor(cfg)
    
    gts = load_gt_A() if set_name == 'A' else load_gt_B()
    img_dir = "dataset/images/val" if set_name == 'A' else "evaluation/set_b"
    
    save_path = f"audit_results/p1_{'ft' if use_finetuned else 'base'}_{set_name}.json"
    
    # Resume if partially done
    out = {}
    if os.path.exists(save_path):
        try:
            with open(save_path, 'r', encoding='utf-8') as f:
                out = json.load(f)
            print(f"Loaded {len(out)} existing predictions from {save_path}", flush=True)
        except Exception:
            out = {}

    names = sorted(gts.keys())
    time_list = [v["sec"] for v in out.values() if "sec" in v]
    
    with torch.no_grad():
        for i, name in enumerate(names, 1):
            if name in out:
                continue
                
            path = os.path.join(img_dir, name)
            try:
                img_cv = cv2.imread(path)
            except Exception as e:
                print(f"Warning: could not read {path}: {e}", flush=True)
                continue
                
            if img_cv is None:
                continue
                
            t0 = time.perf_counter()
            try:
                res = yolo(img_cv, conf=0.35, verbose=False)[0]
                h, w = img_cv.shape[:2]
                found = {f: [] for f in CLASS_NAMES.values()}
                
                for b in res.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    x1, y1, x2, y2 = max(0, x1 - 2), max(0, y1 - 2), min(w, x2 + 2), min(h, y2 + 2)
                    crop = img_cv[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    txt = ocr.predict(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                    found[CLASS_NAMES[int(b.cls[0])]].append((y1, float(b.conf[0]), txt))
                    del crop
                    
                pred = {}
                for f, items in found.items():
                    if not items:
                        pred[f] = None
                    elif f in MERGE:
                        pred[f] = " ".join(t for _, _, t in sorted(items))
                    else:
                        pred[f] = max(items, key=lambda x: x[1])[2]
                        
                if pred.get("TOTAL_COST"):
                    nums = re.findall(r'\d+(?:[.,]\d+)*', pred["TOTAL_COST"])
                    pred["TOTAL_COST"] = max(nums, key=lambda s: len(re.sub(r'\D', '', s))) if nums else None
                if pred.get("TIMESTAMP"):
                    m = DATE_RE.search(pred["TIMESTAMP"])
                    pred["TIMESTAMP"] = m.group() if m else pred["TIMESTAMP"]
            except Exception as e:
                pred = {"error": str(e)}
                
            elapsed = time.perf_counter() - t0
            time_list.append(elapsed)
            out[name] = {"pred": pred, "sec": elapsed}
            
            del img_cv, res
            if i % 10 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            if i % 20 == 0 or i == len(names):
                print(f"[{i}/{len(names)}] done... avg={np.mean(time_list):.3f}s", flush=True)
                with open(save_path, "w", encoding="utf-8") as f:
                    json.dump(out, f, ensure_ascii=False, indent=1)
                
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"Final saved {len(out)} results to {save_path}", flush=True)
    return out

if __name__ == "__main__":
    run_p1(use_finetuned=False, set_name='A')
