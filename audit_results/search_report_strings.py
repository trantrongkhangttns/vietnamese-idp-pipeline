import os

def search_text(query):
    print(f"=== SEARCHING FOR '{query}' ===")
    for root, dirs, files in os.walk('.'):
        if any(ignored in root for ignored in ['.git', 'venv', 'brain', '__pycache__', 'api_temp_dir']):
            continue
        for f in files:
            p = os.path.join(root, f)
            try:
                with open(p, 'r', encoding='utf-8', errors='ignore') as file:
                    content = file.read()
                    if query in content:
                        print(f"Found in {p}")
            except Exception:
                pass

search_text("85.38")
search_text("44.6")
search_text("27.65")
search_text("53%")
search_text("0.9987")
search_text("0.0003")
search_text("VM+ QNH")
