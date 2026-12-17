import os

queries = ["85.38", "44.6", "27.65", "53%", "0.9987", "0.0003", "VM+", "QNH", "27.6", "85.3"]
target_exts = {'.py', '.md', '.txt', '.json', '.csv', '.yaml', '.yml'}
skip_dirs = {'venv', '.git', 'dataset', 'dataset_v2', 'dataset_v3', 'dataset_v4', 'dataset_v4_mixed', 'work_dirs', 'mmocr_repo', 'ocr_dataset', 'uploads', 'api_temp_dir', 'runs', 'scratch'}

found_records = []
for root, dirs, files in os.walk('.'):
    dirs[:] = [d for d in dirs if d not in skip_dirs]
    for f in files:
        if os.path.splitext(f)[1].lower() in target_exts:
            p = os.path.join(root, f)
            try:
                with open(p, 'r', encoding='utf-8', errors='ignore') as file:
                    content = file.read()
                    for q in queries:
                        if q in content:
                            found_records.append((q, p))
            except Exception:
                pass

for q, p in found_records:
    print(f"[{q}] -> {p}")
