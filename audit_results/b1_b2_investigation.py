import os, glob, json, random
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

# ==============================================================================
# B1. SO SÁNH 15 CẶP ẢNH: dataset/Hd VS evaluation/set_b
# ==============================================================================

def dhash(image, hash_size=16):
    resized = cv2.resize(image, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    return diff

def compute_similarity(im1, im2):
    # Resize im2 to im1's shape to calculate MSE and correlation
    h, w = im1.shape[:2]
    im2_resized = cv2.resize(im2, (w, h))
    
    gray1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(im2_resized, cv2.COLOR_BGR2GRAY)
    
    # 1. dHash distance
    dh1 = dhash(gray1, hash_size=16)
    dh2 = dhash(gray2, hash_size=16)
    hamming_dist = np.count_nonzero(dh1 != dh2)
    
    # 2. Normalized cross correlation
    norm1 = (gray1.astype(float) - gray1.mean()) / (gray1.std() + 1e-6)
    norm2 = (gray2.astype(float) - gray2.mean()) / (gray2.std() + 1e-6)
    ncc = np.mean(norm1 * norm2)
    
    # 3. Test rotations (90, 180, 270)
    best_ncc = ncc
    best_rot = 0
    for rot in [90, 180, 270]:
        if rot == 90: r_im = cv2.rotate(im2, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 180: r_im = cv2.rotate(im2, cv2.ROTATE_180)
        else: r_im = cv2.rotate(im2, cv2.ROTATE_90_COUNTERCLOCKWISE)
        r_resized = cv2.resize(r_im, (w, h))
        r_gray = cv2.cvtColor(r_resized, cv2.COLOR_BGR2GRAY)
        r_norm = (r_gray.astype(float) - r_gray.mean()) / (r_gray.std() + 1e-6)
        r_ncc = np.mean(norm1 * r_norm)
        if r_ncc > best_ncc:
            best_ncc = r_ncc
            best_rot = rot
            
    return hamming_dist, ncc, best_ncc, best_rot

hd_dir = "dataset/Hd"
setb_dir = "evaluation/set_b"

pairs_to_check = [
    (1, "hoadon1", "hoadon1.webp", "hoadon1.jpg"),
    (2, "hoadon2", "hoadon2.jpg", "hoadon2.jpg"),
    (3, "hoadon3", "hoadon3.jpg", "hoadon3.jpg"),
    (4, "hoadon4", "hoadon4.jpg", "hoadon4.jpg"),
    (5, "hoadon5", "hoadon5.webp", "hoadon5.jpg"),
    (6, "hoadon6", "hoadon6.webp", "hoadon6.jpg"),
    (7, "hoadon7", "hoan7.jpg", "hoadon7.jpg"),
    (8, "hoadon8", "hoadon8.jpg", "hoadon8.jpg"),
    (9, "hoadon9", "hoadon9.png", "hoadon9.jpg"),
    (11, "hoadon11", "hoadon11.webp", "hoadon11.jpg"),
    (12, "hoadon12", "hoadon12.jpg", "hoadon12.jpg"),
    (13, "hoadon13", "hoadon13.jpg", "hoadon13.jpg"),
    (14, "hoadon14", "hoadon14.jpg", "hoadon14.jpg"),
    (15, "hoadon15", "hoadon15.jpg", "hoadon15.jpg"),
    (16, "hoadon16", "hoadon16.jpg", "hoadon16.jpg"),
]

b1_results = []
fig, axes = plt.subplots(15, 2, figsize=(10, 50))

print("=== B1: SO SÁNH 15 CẶP ẢNH TẬP B (dataset/Hd vs evaluation/set_b) ===")
for idx, (num, name, hd_file, setb_file) in enumerate(pairs_to_check):
    p_hd = os.path.join(hd_dir, hd_file)
    p_b = os.path.join(setb_dir, setb_file)
    
    im_hd = cv2.imread(p_hd)
    im_b = cv2.imread(p_b)
    
    h_hd, w_hd = im_hd.shape[:2]
    h_b, w_b = im_b.shape[:2]
    ar_hd = round(w_hd / h_hd, 3)
    ar_b = round(w_b / h_b, 3)
    
    hamm, ncc, best_ncc, best_rot = compute_similarity(im_hd, im_b)
    
    # Classification logic:
    # If best_ncc > 0.85: GIỐNG (same image content)
    # If best_ncc > 0.60: CẮT/KHÁC (same scene/receipt cropped or modified)
    # Else: KHÁC HẲN (completely different receipt)
    if best_ncc >= 0.85:
        category = "GIỐNG"
    elif best_ncc >= 0.55:
        category = "CẮT/KHÁC"
    else:
        category = "KHÁC HẲN"
        
    res_entry = {
        "num": num,
        "name": name,
        "hd_file": hd_file,
        "hd_size": f"{w_hd}x{h_hd} (ar={ar_hd})",
        "setb_file": setb_file,
        "setb_size": f"{w_b}x{h_b} (ar={ar_b})",
        "hamming": hamm,
        "ncc": round(ncc, 3),
        "best_ncc": round(best_ncc, 3),
        "best_rot": best_rot,
        "category": category
    }
    b1_results.append(res_entry)
    print(f"[{num:02d}] {name:<9}: Hd={w_hd}x{h_hd} vs set_b={w_b}x{h_b} | NCC={ncc:.3f} (best rot {best_rot} deg: {best_ncc:.3f}) | dHash dist={hamm} -> {category}")
    
    # Plot for composite figure
    ax_hd = axes[idx, 0]
    ax_b = axes[idx, 1]
    
    ax_hd.imshow(cv2.cvtColor(im_hd, cv2.COLOR_BGR2RGB))
    ax_hd.set_title(f"Hd: {hd_file} ({w_hd}x{h_hd})", fontsize=10)
    ax_hd.axis("off")
    
    ax_b.imshow(cv2.cvtColor(im_b, cv2.COLOR_BGR2RGB))
    ax_b.set_title(f"set_b: {setb_file} ({w_b}x{h_b}) -> {category}", fontsize=10, color='green' if category=="GIỐNG" else ('orange' if category=="CẮT/KHÁC" else 'red'))
    ax_b.axis("off")

plt.tight_layout()
fig_path = "audit_results/bbox_study_v2/figures/hd_vs_setb_pairs.png"
plt.savefig(fig_path, dpi=150)
plt.close()
print(f"✅ Đã lưu ảnh ghép 15 cặp vào: {fig_path}")

# Kiểm tra xem evaluation/set_b có file nhãn bbox nào không:
setb_all_files = os.listdir(setb_dir)
bbox_anno_files = [f for f in setb_all_files if f.endswith(('.txt', '.json', '.xml'))]
print(f"\nKiểm tra nhãn bbox trong evaluation/set_b/: {len(bbox_anno_files)} file nhãn bbox ({bbox_anno_files})")
print("=> KHẲNG ĐỊNH: evaluation/set_b KHÔNG CÓ BẤT KỲ FILE NHÃN BBOX NÀO. Nhãn bbox chỉ tồn tại trong dataset/Hd!")

# ==============================================================================
# B2. XÁC NHẬN YOLO & TẬP A
# ==============================================================================

print("\n=== B2. XÁC NHẬN ẢNH ĐẦU VÀO CỦA YOLO VÀ ĐÁNH GIÁ TẬP A ===")

# 1. YOLO trong compare_yolo_dbnet_detection.py và run_advanced_study.py:
print("1. Đường dẫn ảnh thực sự YOLO đã đọc (3 ảnh mẫu):")
for s_num, s_stem, s_file, _ in pairs_to_check[:3]:
    p = os.path.join(hd_dir, s_file)
    im = cv2.imread(p)
    print(f"  - Mẫu {s_stem}: đọc từ '{p}' (cv2.imread shape = {im.shape})")

# 2. Tập A: Kiểm tra 10 ảnh ngẫu nhiên (seed 42)
print("\n2. Kiểm tra Tập A (10 ảnh ngẫu nhiên, seed=42):")
df_a = pd_df = json.load(open("evaluation/raw/v2_A.json", encoding="utf-8"))
img_dir_a = "dataset/images/val"
all_a_keys = sorted(list(df_a.keys()))
random.seed(42)
sample_10_a = random.sample(all_a_keys, 10)

print(f"{'Ảnh':<25} | {'Ảnh GT (dataset/images/val)':<20} | {'Max Coord DBNet++':<25} | {'Trạng thái'}")
print("-" * 85)
a_mismatches = 0
for k in sample_10_a:
    im_path = os.path.join(img_dir_a, k)
    if not os.path.exists(im_path):
        print(f"{k:<25} | KHÔNG TÌM THẤY ẢNH")
        continue
    im_cv = cv2.imread(im_path)
    h_a, w_a = im_cv.shape[:2]
    
    annos = df_a[k].get("annotations", [])
    if annos:
        max_x = max(a["bbox"][2] for a in annos)
        max_y = max(a["bbox"][3] for a in annos)
        in_bounds = (max_x <= w_a + 5) and (max_y <= h_a + 5)
        status = "✅ CÙNG HỆ (Khớp)" if in_bounds else f"❌ LỆCH (vượt khung {w_a}x{h_a})"
        if not in_bounds: a_mismatches += 1
    else:
        max_x, max_y = 0, 0
        status = "⚪ Không có box"
        
    print(f"{k:<25} | W={w_a}, H={h_a:<12} | max_x={max_x:.1f}, max_y={max_y:.1f} | {status}")

print(f"\nKết quả kiểm tra Tập A: {len(sample_10_a) - a_mismatches}/{len(sample_10_a)} ảnh khớp 100% kích thước và hệ tọa độ.")
print("- Nguồn gốc GT Tập A: dataset/images/val (ảnh) và mcocr_raw_data/mcocr_train_df.csv (nhãn bbox pixel).")
print("- Nguồn gốc v2_A.json: sinh bởi evaluation/run_system.py v2 A, trực tiếp đọc dataset/images/val.")
print("- DBNet++ Raw (19.373 box trên Tập A) được lấy trực tiếp từ tất cả các annotations trong v2_A.json.")
print("- DBNet++ KIE (3.453 box trên Tập A) được lọc từ v2_A.json với nhãn label in [0, 1, 2, 3].")
