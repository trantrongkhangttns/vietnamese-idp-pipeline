import os
import glob
import random
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw, ImageFont

CLASS_NAMES = {0: 'SELLER', 1: 'ADDRESS', 2: 'TIMESTAMP', 3: 'TOTAL_COST'}

# Define distinct, professional colors for classes
# SELLER: Orange/Amber (#FF7F0E)
# ADDRESS: Green (#2CA02C)
# TIMESTAMP: Purple (#9467BD)
# TOTAL_COST: Red (#D62728)
COLORS = {
    0: '#FF7F0E',  # SELLER: Orange
    1: '#2CA02C',  # ADDRESS: Green
    2: '#9467BD',  # TIMESTAMP: Purple
    3: '#D62728'   # TOTAL_COST: Red
}

def pick_6_images():
    val_files = sorted(glob.glob('dataset/labels/val/mcocr_public_*.txt'))
    candidates = []
    
    for f in val_files:
        stem = os.path.splitext(os.path.basename(f))[0]
        img_path = os.path.join('dataset/images/val', f"{stem}.jpg")
        if not os.path.exists(img_path):
            continue
            
        boxes = []
        counts = {0: 0, 1: 0, 2: 0, 3: 0}
        with open(f, encoding='utf-8') as fp:
            for l in fp:
                parts = l.strip().split()
                if len(parts) >= 5:
                    c = int(parts[0])
                    if c in CLASS_NAMES:
                        counts[c] += 1
                        boxes.append((c, list(map(float, parts[1:5]))))
                        
        if counts[1] >= 2 and counts[0] >= 1 and counts[2] >= 1 and counts[3] >= 1:
            candidates.append({
                'stem': stem,
                'img_path': img_path,
                'lbl_path': f,
                'counts': counts,
                'boxes': boxes
            })
            
    print(f"Total qualified candidates (has all 4 classes & address >= 2 boxes): {len(candidates)}")
    
    # Use fixed seed 42 to pick 6 images
    random.seed(42)
    selected = random.sample(candidates, 6)
    # Sort for deterministic display
    selected = sorted(selected, key=lambda x: x['stem'])
    
    for idx, s in enumerate(selected):
        c = s['counts']
        print(f"[{idx+1}] {s['stem']}.jpg -> SELLER:{c[0]}, ADDRESS:{c[1]}, TIME:{c[2]}, TOTAL:{c[3]}")
        
    return selected

def draw_gt_examples(selected, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, item in enumerate(selected):
        ax = axes[idx]
        img = cv2.imread(item['img_path'])
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        
        ax.imshow(img_rgb)
        
        # Draw boxes
        for cls_id, (xc, yc, bw, bh) in item['boxes']:
            x1 = (xc - bw / 2.0) * w
            y1 = (yc - bh / 2.0) * h
            box_w = bw * w
            box_h = bh * h
            
            color = COLORS[cls_id]
            cls_name = CLASS_NAMES[cls_id]
            
            # Rectangle
            rect = patches.Rectangle(
                (x1, y1), box_w, box_h,
                linewidth=2.2, edgecolor=color, facecolor='none', linestyle='-'
            )
            ax.add_patch(rect)
            
            # Label banner
            ax.text(
                x1, max(0, y1 - 4), cls_name,
                color='white', fontsize=8, fontweight='bold',
                bbox=dict(boxstyle='square,pad=0.15', facecolor=color, edgecolor='none', alpha=0.9)
            )
            
        c = item['counts']
        ax.set_title(
            f"{item['stem']}.jpg\n"
            f"SELLER: {c[0]} | ADDRESS: {c[1]} (đa dòng) | TIME: {c[2]} | TOTAL: {c[3]}",
            fontsize=10, pad=6
        )
        ax.axis('off')
        
    # Legend
    legend_patches = [
        patches.Patch(facecolor=COLORS[0], edgecolor='none', label='SELLER (Tên người bán)'),
        patches.Patch(facecolor=COLORS[1], edgecolor='none', label='ADDRESS (Địa chỉ - mỗi dòng 1 khung)'),
        patches.Patch(facecolor=COLORS[2], edgecolor='none', label='TIMESTAMP (Thời gian / Ngày)'),
        patches.Patch(facecolor=COLORS[3], edgecolor='none', label='TOTAL_COST (Tổng tiền - nhãn & số)')
    ]
    fig.legend(
        handles=legend_patches, loc='lower center', ncol=4,
        fontsize=12, frameon=True, bbox_to_anchor=(0.5, 0.02)
    )
    
    plt.suptitle(
        "Quy Ước Nhãn Bounding Box Ground Truth (Tập A - MC-OCR)\n"
        "Minh họa 6 hóa đơn mẫu: Địa chỉ nhiều dòng được gán mỗi dòng một khung riêng biệt",
        fontsize=14, y=0.98, fontweight='bold'
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"✅ Đã tạo và lưu thành công ảnh minh họa tại: {out_path}")

if __name__ == "__main__":
    selected = pick_6_images()
    out_file = "audit_results/bbox_study_v2/figures/gt_examples.png"
    draw_gt_examples(selected, out_file)
