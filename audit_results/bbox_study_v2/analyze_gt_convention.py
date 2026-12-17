import os
import glob
import json
from collections import defaultdict

CLASS_NAMES = {0: 'SELLER', 1: 'ADDRESS', 2: 'TIMESTAMP', 3: 'TOTAL_COST'}

def analyze_split(lbl_dir, filter_mcocr=False):
    files = sorted(glob.glob(os.path.join(lbl_dir, '*.txt')))
    if filter_mcocr:
        files = [f for f in files if os.path.basename(f).startswith('mcocr_public_')]
    
    total_imgs = len(files)
    cls_img_counts = defaultdict(int)
    cls_box_counts = defaultdict(int)
    cls_multi_counts = defaultdict(int)
    
    img_details = []
    
    for f in files:
        fname = os.path.basename(f)
        boxes_per_cls = defaultdict(int)
        with open(f, encoding='utf-8') as fp:
            for l in fp:
                parts = l.strip().split()
                if len(parts) >= 5:
                    c = int(parts[0])
                    if c in CLASS_NAMES:
                        boxes_per_cls[c] += 1
                        
        img_details.append((fname, boxes_per_cls))
        for c, count in boxes_per_cls.items():
            cls_img_counts[c] += 1
            cls_box_counts[c] += count
            if count >= 2:
                cls_multi_counts[c] += 1
                
    stats = {}
    for c, cname in CLASS_NAMES.items():
        n_imgs = cls_img_counts[c]
        tot_boxes = cls_box_counts[c]
        n_multi = cls_multi_counts[c]
        avg_boxes = (tot_boxes / n_imgs) if n_imgs > 0 else 0.0
        pct_multi = (n_multi / n_imgs * 100) if n_imgs > 0 else 0.0
        stats[cname] = {
            'class_id': c,
            'images_with_class': n_imgs,
            'total_boxes': tot_boxes,
            'avg_boxes_per_img': round(avg_boxes, 3),
            'images_ge_2_boxes': n_multi,
            'pct_ge_2_boxes': round(pct_multi, 2)
        }
    return total_imgs, stats, img_details

def main():
    val_n, val_stats, val_details = analyze_split('dataset/labels/val', filter_mcocr=True)
    train_n, train_stats, train_details = analyze_split('dataset/labels/train')

    print(f"=== TẬP A (Val, n = {val_n} ảnh) ===")
    for k, v in val_stats.items():
        print(f"  {k:12s}: Số khung TB = {v['avg_boxes_per_img']:.3f} | >=2 khung: {v['images_ge_2_boxes']}/{v['images_with_class']} ({v['pct_ge_2_boxes']:.1f}%) | Tổng khung = {v['total_boxes']}")

    print(f"\n=== TẬP TRAIN (n = {train_n} ảnh) ===")
    for k, v in train_stats.items():
        print(f"  {k:12s}: Số khung TB = {v['avg_boxes_per_img']:.3f} | >=2 khung: {v['images_ge_2_boxes']}/{v['images_with_class']} ({v['pct_ge_2_boxes']:.1f}%) | Tổng khung = {v['total_boxes']}")

    # Save to json
    payload = {
        "set_a_val": {
            "total_images": val_n,
            "classes": val_stats
        },
        "train": {
            "total_images": train_n,
            "classes": train_stats
        }
    }
    with open("audit_results/bbox_study_v2/gt_convention_stats.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # Find candidates for 6 images in val with >= 2 ADDRESS boxes
    candidates = []
    for fname, b_dict in val_details:
        addr_cnt = b_dict.get(1, 0)
        sel_cnt = b_dict.get(0, 0)
        time_cnt = b_dict.get(2, 0)
        cost_cnt = b_dict.get(3, 0)
        stem = os.path.splitext(fname)[0]
        # check image exists in dataset/images/val
        im_path = os.path.join("dataset/images/val", f"{stem}.jpg")
        if os.path.exists(im_path):
            candidates.append({
                "stem": stem,
                "img_path": im_path,
                "lbl_path": os.path.join("dataset/labels/val", fname),
                "addr_cnt": addr_cnt,
                "sel_cnt": sel_cnt,
                "time_cnt": time_cnt,
                "cost_cnt": cost_cnt,
                "total_boxes": sum(b_dict.values()),
                "has_all_4": (addr_cnt > 0 and sel_cnt > 0 and time_cnt > 0 and cost_cnt > 0)
            })

    print(f"\nTổng số ảnh val có địa chỉ >= 2 khung: {sum(1 for c in candidates if c['addr_cnt'] >= 2)}")
    print(f"Tổng số ảnh val có đủ 4 trường VÀ địa chỉ >= 2 khung: {sum(1 for c in candidates if c['has_all_4'] and c['addr_cnt'] >= 2)}")

if __name__ == "__main__":
    main()
