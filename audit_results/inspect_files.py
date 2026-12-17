import os
import glob
import json
import hashlib
from datetime import datetime

def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()

print("=== WEIGHT FILES ===")
weights = glob.glob("weights/*") + glob.glob("runs/detect/**/*.pt", recursive=True) + glob.glob("work_dirs/**/*.pth", recursive=True) + glob.glob("best_model/*")
for w in sorted(weights):
    if os.path.isfile(w):
        size_mb = os.path.getsize(w) / (1024 * 1024)
        mtime = datetime.fromtimestamp(os.path.getmtime(w)).strftime('%Y-%m-%d %H:%M:%S')
        print(f"{w} | {size_mb:.2f} MB | {mtime}")

print("\n=== EVALUATION FILES ===")
eval_files = glob.glob("evaluation/**/*.json", recursive=True) + glob.glob("evaluation/**/*.csv", recursive=True)
for ef in sorted(eval_files):
    if os.path.isfile(ef):
        size_kb = os.path.getsize(ef) / 1024
        mtime = datetime.fromtimestamp(os.path.getmtime(ef)).strftime('%Y-%m-%d %H:%M:%S')
        print(f"{ef} | {size_kb:.2f} KB | {mtime}")
