import sys, os, json, time, cv2
sys.path.insert(0, os.getcwd())
from evaluation.common import load_gt_A, load_gt_B

system, setname = sys.argv[1], sys.argv[2]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else None

gts, img_dir = (load_gt_A(), "dataset/images/val") if setname == "A" else (load_gt_B(), "evaluation/set_b")

if system == "v1":
    from app.pipeline_v1 import load_models_v1, process_receipt_v1
    load_models_v1(); run = process_receipt_v1
else:
    from app.pipeline import load_models, process_receipt_array
    load_models(); run = process_receipt_array

names = list(gts)[:limit] if limit else list(gts)
out = {}
raw = {}
for i, name in enumerate(names, 1):
    img = cv2.imread(os.path.join(img_dir, name))
    if img is None:
        continue
    t = time.time()
    try:
        pred = run(img)
        if system == "v2":
                from app.pipeline import get_last_raw
                raw[name] = get_last_raw()
    except Exception as e:
        pred = {"error": str(e)}
    out[name] = {"pred": pred, "sec": time.time() - t}
    print(f"[{i}/{len(names)}] {name}", end="\r")
if system == "v2":
    os.makedirs("evaluation/raw", exist_ok=True)
    json.dump(raw, open(f"evaluation/raw/v2_{setname}.json", "w", encoding="utf-8"), ensure_ascii=False)
os.makedirs("evaluation/out", exist_ok=True)
with open(f"evaluation/out/{system}_{setname}.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("\nxong")