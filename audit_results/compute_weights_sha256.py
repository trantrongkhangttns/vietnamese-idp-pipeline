import os, sys, hashlib, glob
from datetime import datetime

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(4096 * 1024):
            h.update(chunk)
    return h.hexdigest()

files = [
    "weights/best_yolo26.pt",
    "runs/detect/train-11/weights/best.pt",
    "runs/detect/train-10/weights/best.pt",
    "weights/best_yolov8.pt",
    "weights/best_yolov10.pt",
    "weights/best_yolov11.pt",
    "weights/vietocr_finetuned.pth",
    "work_dirs/dbnet_stage2_mcocr/epoch_100.pth",
    "work_dirs/sdmgr_mcocr/epoch_60.pth",
    "best_model/model.safetensors",
]

print("=== WEIGHTS SHA256 INVENTORY ===")
for p in files:
    if os.path.exists(p):
        sz = os.path.getsize(p) / (1024 * 1024)
        mtime = datetime.fromtimestamp(os.path.getmtime(p)).strftime('%Y-%m-%d %H:%M:%S')
        h = sha256(p)
        print(f"{p:<45} | {sz:8.2f} MB | {mtime} | {h}")
    else:
        print(f"{p:<45} | NOT FOUND")
