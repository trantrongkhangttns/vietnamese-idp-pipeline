import glob
import os
import yaml

print("=== ALL ARGS.YAML IN RUNS/DETECT ===")
for p in sorted(glob.glob('runs/detect/**/args.yaml', recursive=True)):
    try:
        with open(p, 'r', encoding='utf-8') as f:
            d = yaml.safe_load(f)
            print(f"{p} -> model: {d.get('model')}, data: {d.get('data')}, epochs: {d.get('epochs')}")
    except Exception as e:
        print(f"Error {p}: {e}")

print("\n=== ALL FILES IN RUNS/DETECT ===")
for root, dirs, files in os.walk('runs/detect'):
    for f in files:
        if f.endswith(('.pt', '.csv', '.yaml')):
            full = os.path.join(root, f)
            print(full)
