import os, json

def check_dataset_v4():
    train_path = "dataset_v4/hf_data/train.jsonl"
    val_path = "dataset_v4/hf_data/val.jsonl"
    if not os.path.exists(train_path):
        print(f"Not found: {train_path}")
        return
    
    with open(train_path, 'r', encoding='utf-8') as f:
        train_lines = [json.loads(line) for line in f if line.strip()]
    with open(val_path, 'r', encoding='utf-8') as f:
        val_lines = [json.loads(line) for line in f if line.strip()]

    print(f"Dataset V4 Synthetic:")
    print(f"  Train samples: {len(train_lines)}")
    print(f"  Val samples: {len(val_lines)}")
    
    # Check sample content
    print("Sample 0 tokens:", train_lines[0]['tokens'][:10])
    print("Sample 0 image_path:", train_lines[0]['image_path'])
    
    # Check text overlap or ID overlap
    train_ids = set(d['id'] for d in train_lines)
    val_ids = set(d['id'] for d in val_lines)
    print(f"  ID overlap: {len(train_ids & val_ids)}")
    
    train_texts = set(" ".join(d['tokens']) for d in train_lines)
    val_texts = set(" ".join(d['tokens']) for d in val_lines)
    print(f"  Exact text content overlap: {len(train_texts & val_texts)}")

check_dataset_v4()

def check_dataset_v4_mixed():
    train_path = "dataset_v4_mixed/train.jsonl"
    val_path = "dataset_v4_mixed/val.jsonl"
    if not os.path.exists(train_path):
        print(f"Not found: {train_path}")
        return
    with open(train_path, 'r', encoding='utf-8') as f:
        train_lines = [json.loads(line) for line in f if line.strip()]
    with open(val_path, 'r', encoding='utf-8') as f:
        val_lines = [json.loads(line) for line in f if line.strip()]
    print(f"\nDataset V4 Mixed:")
    print(f"  Train samples: {len(train_lines)}")
    print(f"  Val samples: {len(val_lines)}")
    train_mcocr = sum(1 for d in train_lines if "mcocr" in d.get('image_path', '').lower())
    val_mcocr = sum(1 for d in val_lines if "mcocr" in d.get('image_path', '').lower())
    print(f"  Train real MC-OCR samples: {train_mcocr}, synthetic: {len(train_lines) - train_mcocr}")
    print(f"  Val real MC-OCR samples: {val_mcocr}, synthetic: {len(val_lines) - val_mcocr}")

check_dataset_v4_mixed()
