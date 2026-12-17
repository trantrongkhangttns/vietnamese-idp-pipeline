import json
import pandas as pd
import numpy as np

def main():
    print("=== D2. RE-EVALUATING YOLO26 ON SET A (EXCLUDING TRAIN-LEAKED IMAGES) ===")
    
    # 1. Load leaked images list
    with open("audit_results/bbox_study_v2/leakage_audit_c0.json", "r", encoding="utf-8") as f:
        c0_data = json.load(f)
    
    leaked_pairs = c0_data.get("a_leaks_in_train", [])
    leaked_images = sorted(list(set(p[0] for p in leaked_pairs)))
    print(f"Number of leaked images in Set A matching train: {len(leaked_images)}")
    for img in leaked_images:
        print(f"  - {img}")
        
    # 2. Load per-GT evaluation from bbox_study
    per_gt_path = "audit_results/bbox_study/per_gt.csv"
    df = pd.read_csv(per_gt_path)
    
    df_yolo_a = df[(df["model"] == "YOLO26") & (df["set"] == "Set A")].copy()
    print(f"\nTotal GT boxes on Full Set A: {len(df_yolo_a)} across {df_yolo_a['image'].nunique()} images")
    
    # Check leaked vs clean split
    df_leaked = df_yolo_a[df_yolo_a["image"].isin(leaked_images)].copy()
    df_clean = df_yolo_a[~df_yolo_a["image"].isin(leaked_images)].copy()
    
    print(f"Leaked GT boxes: {len(df_leaked)} across {df_leaked['image'].nunique()} images")
    print(f"Clean/Filtered GT boxes: {len(df_clean)} across {df_clean['image'].nunique()} images")
    
    # Let's inspect category counts
    # In per_gt.csv: category == 'HIT' means best_iou >= 0.5
    # Let's verify class-aware vs agnostic in the raw results if available,
    # or calculate pure Recall based on best_iou >= 0.5.
    
    def compute_metrics(sub_df):
        total = len(sub_df)
        if total == 0:
            return {}
        hits = (sub_df["best_iou"] >= 0.5).sum()
        rec_overall = hits / total * 100
        
        # Per class
        cls_metrics = {}
        for cls_name in ["SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST"]:
            cls_sub = sub_df[sub_df["label"] == cls_name]
            cls_tot = len(cls_sub)
            cls_hit = (cls_sub["best_iou"] >= 0.5).sum()
            cls_rec = (cls_hit / cls_tot * 100) if cls_tot > 0 else 0.0
            cls_metrics[cls_name] = {
                "total": int(cls_tot),
                "hits": int(cls_hit),
                "recall": round(cls_rec, 2)
            }
        
        return {
            "images_count": int(sub_df["image"].nunique()),
            "gt_total": int(total),
            "hits_total": int(hits),
            "recall_overall": round(rec_overall, 2),
            "by_class": cls_metrics
        }

    full_metrics = compute_metrics(df_yolo_a)
    leaked_metrics = compute_metrics(df_leaked)
    clean_metrics = compute_metrics(df_clean)

    comparison = {
        "full_set_a_170": full_metrics,
        "leaked_subset": leaked_metrics,
        "clean_set_a_filtered": clean_metrics,
        "optimism_margin": {
            "overall_recall_diff": round(full_metrics["recall_overall"] - clean_metrics["recall_overall"], 2),
            "SELLER_diff": round(full_metrics["by_class"]["SELLER"]["recall"] - clean_metrics["by_class"]["SELLER"]["recall"], 2),
            "ADDRESS_diff": round(full_metrics["by_class"]["ADDRESS"]["recall"] - clean_metrics["by_class"]["ADDRESS"]["recall"], 2),
            "TIMESTAMP_diff": round(full_metrics["by_class"]["TIMESTAMP"]["recall"] - clean_metrics["by_class"]["TIMESTAMP"]["recall"], 2),
            "TOTAL_COST_diff": round(full_metrics["by_class"]["TOTAL_COST"]["recall"] - clean_metrics["by_class"]["TOTAL_COST"]["recall"], 2),
        }
    }

    print("\n--- RESULTS COMPARISON ---")
    print(f"Full Set A (170 imgs, {full_metrics['gt_total']} GTs): Overall Recall = {full_metrics['recall_overall']}%")
    print(f"Leaked Subset ({leaked_metrics['images_count']} imgs, {leaked_metrics['gt_total']} GTs): Overall Recall = {leaked_metrics['recall_overall']}%")
    print(f"Clean Set A ({clean_metrics['images_count']} imgs, {clean_metrics['gt_total']} GTs): Overall Recall = {clean_metrics['recall_overall']}%")
    print(f"Optimism Margin (Chênh lệch độ lạc quan): {comparison['optimism_margin']['overall_recall_diff']}%")
    
    for c in ["SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST"]:
        f_r = full_metrics['by_class'][c]['recall']
        c_r = clean_metrics['by_class'][c]['recall']
        l_r = leaked_metrics['by_class'][c]['recall']
        print(f"  {c:12s}: Full={f_r}% | Clean={c_r}% | Leaked={l_r}% | Margin={f_r - c_r:+.2f}%")

    # Validation split confirmation
    # Check dataset/images/val
    import os
    val_files = os.listdir("dataset/images/val")
    mcocr_val = [f for f in val_files if f.startswith("mcocr_public_")]
    val_total = len(val_files)
    mcocr_total = len(mcocr_val)
    pct = (mcocr_total / val_total) * 100
    
    validation_split_info = {
        "val_dir": "dataset/images/val",
        "total_images_in_val": val_total,
        "set_a_mcocr_images_in_val": mcocr_total,
        "set_a_percentage_of_val": round(pct, 2),
        "non_set_a_images_in_val": [f for f in val_files if not f.startswith("mcocr_public_")],
        "checkpoint_selection": "Ultralytics YOLO uses val loss/mAP to select best.pt. Since Set A represents 98.3% of val, best.pt was explicitly chosen on Set A."
    }
    comparison["validation_split_analysis"] = validation_split_info

    out_json = "audit_results/bbox_study_v2/d2_seta_reevaluation.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    print(f"\nSaved detailed D2 analysis to {out_json}")

if __name__ == "__main__":
    main()
