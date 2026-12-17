import os, sys, hashlib, json
sys.path.insert(0, os.getcwd())
import cv2
import numpy as np

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def dhash(image, hash_size=16):
    resized = cv2.resize(image, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    return diff

def compute_dhash_from_file(filepath):
    im = cv2.imread(filepath)
    if im is None:
        return None
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return dhash(gray, hash_size=16)

def main():
    print("=== C0: KIỂM TRA RÒ RỈ DỮ LIỆU HUẤN LUYỆN (DATA LEAKAGE AUDIT) ===")
    
    train_dir = "dataset/images/train"
    val_dir = "dataset/images/val"
    hd_dir = "dataset/Hd"
    setb_dir = "evaluation/set_b"
    
    img_exts = {".jpg", ".jpeg", ".png", ".webp"}
    
    train_files = sorted([f for f in os.listdir(train_dir) if os.path.splitext(f)[1].lower() in img_exts])
    val_files = sorted([f for f in os.listdir(val_dir) if os.path.splitext(f)[1].lower() in img_exts])
    hd_files = sorted([f for f in os.listdir(hd_dir) if os.path.splitext(f)[1].lower() in img_exts])
    setb_files = sorted([f for f in os.listdir(setb_dir) if os.path.splitext(f)[1].lower() in img_exts])
    
    print(f"- Số ảnh trong train (`{train_dir}`) : {len(train_files)} ảnh")
    print(f"- Số ảnh trong val   (`{val_dir}`)   : {len(val_files)} ảnh")
    print(f"- Số ảnh trong Tập B-bbox (`{hd_dir}`) : {len(hd_files)} ảnh")
    print(f"- Số ảnh trong set_b (`{setb_dir}`)     : {len(setb_files)} ảnh")
    
    # Tập A đánh giá (170 ảnh trong dataset/images/val có nhãn)
    # Lấy danh sách 170 ảnh từ raw_metrics.json hoặc eval script
    from evaluation.common import load_gt_A
    gts_a = load_gt_A()
    set_a_names = sorted(list(gts_a.keys()))
    print(f"- Số ảnh Tập A đánh giá                   : {len(set_a_names)} ảnh (thuộc val)")

    print("\n⏳ Đang tính toán sha256 và dHash cho các tập...")
    
    # 1. Hashing train & val
    train_db = {}
    for f in train_files:
        p = os.path.join(train_dir, f)
        train_db[f] = {"sha256": compute_sha256(p), "dhash": compute_dhash_from_file(p), "path": p}
        
    val_db = {}
    for f in val_files:
        p = os.path.join(val_dir, f)
        val_db[f] = {"sha256": compute_sha256(p), "dhash": compute_dhash_from_file(p), "path": p}

    # 2. Hashing test sets
    hd_db = {}
    for f in hd_files:
        p = os.path.join(hd_dir, f)
        hd_db[f] = {"sha256": compute_sha256(p), "dhash": compute_dhash_from_file(p), "path": p}
        
    setb_db = {}
    for f in setb_files:
        p = os.path.join(setb_dir, f)
        setb_db[f] = {"sha256": compute_sha256(p), "dhash": compute_dhash_from_file(p), "path": p}

    # -------------------------------------------------------------
    # A. KIỂM TRA TẬP A SO VỚI TRAIN
    # -------------------------------------------------------------
    print("\n" + "="*60)
    print("A. KIỂM TRA TẬP A (170 ảnh MC-OCR) SO VỚI TẬP TRAIN:")
    a_leaks = []
    for name in set_a_names:
        sha = val_db[name]["sha256"]
        dh = val_db[name]["dhash"]
        # Check exact sha against train
        for tr_name, tr_info in train_db.items():
            if sha == tr_info["sha256"]:
                a_leaks.append((name, tr_name, "SHA256_EXACT"))
            elif dh is not None and tr_info["dhash"] is not None:
                dist = np.count_nonzero(dh != tr_info["dhash"])
                if dist <= 5: # visual duplicate
                    a_leaks.append((name, tr_name, f"dHash_dist_{dist}"))
    if not a_leaks:
        print("✅ Hoàn hảo: 170 ảnh Tập A HOÀN TOÀN TÁCH BIỆT với tập train (không có ảnh nào trùng sha256 hay dHash <= 5).")
    else:
        print(f"⚠️ CẢNH BÁO: Phát hiện {len(a_leaks)} ảnh Tập A có dấu hiệu trùng với train: {a_leaks}")

    # -------------------------------------------------------------
    # B. KIỂM TRA dataset/Hd (17 ảnh Tập B-bbox) SO VỚI TRAIN VÀ VAL
    # -------------------------------------------------------------
    print("\n" + "="*60)
    print("B. KIỂM TRA dataset/Hd (17 ảnh) SO VỚI TRAIN VÀ VAL:")
    hd_in_train = []
    hd_in_val = []
    
    for hd_name, hd_info in hd_db.items():
        sha = hd_info["sha256"]
        dh = hd_info["dhash"]
        
        # Check train
        for tr_name, tr_info in train_db.items():
            if sha == tr_info["sha256"]:
                hd_in_train.append((hd_name, tr_name, "SHA256_EXACT"))
            elif dh is not None and tr_info["dhash"] is not None:
                dist = np.count_nonzero(dh != tr_info["dhash"])
                if dist <= 8:
                    hd_in_train.append((hd_name, tr_name, f"dHash_dist_{dist}"))
                    
        # Check val
        for val_name, val_info in val_db.items():
            if sha == val_info["sha256"]:
                hd_in_val.append((hd_name, val_name, "SHA256_EXACT"))
            elif dh is not None and val_info["dhash"] is not None:
                dist = np.count_nonzero(dh != val_info["dhash"])
                if dist <= 8:
                    hd_in_val.append((hd_name, val_name, f"dHash_dist_{dist}"))

    if not hd_in_train and not hd_in_val:
        print("✅ dataset/Hd: KHÔNG CÓ BẤT KỲ ẢNH NÀO trùng (hay gần trùng) với tập Train hoặc Val của YOLO.")
    else:
        if hd_in_train:
            print(f"🚨 PHÁT HIỆN RÒ RỈ: Có {len(hd_in_train)} ảnh của dataset/Hd TRÙNG VỚI TẬP TRAIN:")
            for x in hd_in_train:
                print(f"   - {x[0]} trùng với train/{x[1]} ({x[2]})")
        if hd_in_val:
            print(f"ℹ️ Có {len(hd_in_val)} ảnh của dataset/Hd trùng với tập Val:")
            for x in hd_in_val:
                print(f"   - {x[0]} trùng với val/{x[1]} ({x[2]})")

    # -------------------------------------------------------------
    # C. KIỂM TRA evaluation/set_b (16 ảnh) SO VỚI TRAIN VÀ VAL
    # -------------------------------------------------------------
    print("\n" + "="*60)
    print("C. KIỂM TRA evaluation/set_b (16 ảnh) SO VỚI TRAIN VÀ VAL:")
    setb_in_train = []
    setb_in_val = []
    
    for b_name, b_info in setb_db.items():
        sha = b_info["sha256"]
        dh = b_info["dhash"]
        
        # Check train
        for tr_name, tr_info in train_db.items():
            if sha == tr_info["sha256"]:
                setb_in_train.append((b_name, tr_name, "SHA256_EXACT"))
            elif dh is not None and tr_info["dhash"] is not None:
                dist = np.count_nonzero(dh != tr_info["dhash"])
                if dist <= 8:
                    setb_in_train.append((b_name, tr_name, f"dHash_dist_{dist}"))
                    
        # Check val
        for val_name, val_info in val_db.items():
            if sha == val_info["sha256"]:
                setb_in_val.append((b_name, val_name, "SHA256_EXACT"))
            elif dh is not None and val_info["dhash"] is not None:
                dist = np.count_nonzero(dh != val_info["dhash"])
                if dist <= 8:
                    setb_in_val.append((b_name, val_name, f"dHash_dist_{dist}"))

    if not setb_in_train and not setb_in_val:
        print("✅ evaluation/set_b: KHÔNG CÓ BẤT KỲ ẢNH NÀO trùng (hay gần trùng) với tập Train hoặc Val của YOLO.")
    else:
        if setb_in_train:
            print(f"🚨 PHÁT HIỆN RÒ RỈ: Có {len(setb_in_train)} ảnh của set_b TRÙNG VỚI TẬP TRAIN:")
            for x in setb_in_train:
                print(f"   - {x[0]} trùng với train/{x[1]} ({x[2]})")
        if setb_in_val:
            print(f"ℹ️ Có {len(setb_in_val)} ảnh của set_b trùng với tập Val:")
            for x in setb_in_val:
                print(f"   - {x[0]} trùng với val/{x[1]} ({x[2]})")

    # Lưu kết quả ra JSON
    audit_data = {
        "train_count": len(train_files),
        "val_count": len(val_files),
        "hd_count": len(hd_files),
        "setb_count": len(setb_files),
        "set_a_eval_count": len(set_a_names),
        "a_leaks_in_train": a_leaks,
        "hd_in_train": hd_in_train,
        "hd_in_val": hd_in_val,
        "setb_in_train": setb_in_train,
        "setb_in_val": setb_in_val
    }
    out_json = "audit_results/bbox_study_v2/leakage_audit_c0.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit_data, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Đã lưu kết quả kiểm toán rò rỉ vào: {out_json}")

if __name__ == "__main__":
    main()
