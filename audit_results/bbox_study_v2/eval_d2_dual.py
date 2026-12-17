import json
import pandas as pd
from ultralytics import YOLO
import cv2
import ast
import os

def compute_box_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    areaB = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0

def main():
    with open("audit_results/bbox_study_v2/leakage_audit_c0.json", "r", encoding="utf-8") as f:
        c0_data = json.load(f)
    leaked_images = set(p[0] for p in c0_data.get("a_leaks_in_train", []))
    
    df = pd.read_csv("mcocr_raw_data/mcocr_train_df.csv").set_index("img_id")
    img_dir_a = "dataset/images/val"
    img_names_a = sorted([f for f in os.listdir(img_dir_a) if f.endswith(".jpg") and f in df.index])
    
    yolo_model = YOLO("weights/best_yolo26.pt")
    REV_CLASS_MAP = {"SELLER": 0, "ADDRESS": 1, "TIMESTAMP": 2, "TOTAL_COST": 3}
    
    results_all = []
    
    for img_name in img_names_a:
        row = df.loc[img_name]
        if pd.isna(row.get("anno_labels")) or pd.isna(row.get("anno_polygons")): continue
        try:
            labels = row["anno_labels"].split("|||")
            polys = ast.literal_eval(row["anno_polygons"])
        except Exception: continue
        
        im_path = os.path.join(img_dir_a, img_name)
        img_cv = cv2.imread(im_path)
        if img_cv is None: continue
        h, w = img_cv.shape[:2]
        
        gt_boxes = []
        for p_idx, (l, p) in enumerate(zip(labels, polys)):
            lbl = l.strip()
            if lbl in REV_CLASS_MAP:
                b = p.get("bbox", [])
                if len(b) >= 4:
                    gt_boxes.append({
                        "gt_id": f"{img_name}_{p_idx}",
                        "box": [b[0], b[1], b[0] + b[2], b[1] + b[3]],
                        "cls": REV_CLASS_MAP[lbl],
                        "lbl": lbl
                    })
        if not gt_boxes: continue
        
        y_res = yolo_model(img_cv, conf=0.35, verbose=False)[0]
        y_boxes = []
        for b in y_res.boxes:
            y_boxes.append({"box": [int(x) for x in b.xyxy[0]], "cls": int(b.cls[0]), "conf": float(b.conf[0])})
            
        for g in gt_boxes:
            # Class-aware best IoU
            ca_iou = max([compute_box_iou(g["box"], p["box"]) for p in y_boxes if p["cls"] == g["cls"]] + [0.0])
            # Agnostic best IoU
            ag_iou = max([compute_box_iou(g["box"], p["box"]) for p in y_boxes] + [0.0])
            
            results_all.append({
                "image": img_name,
                "is_leaked": img_name in leaked_images,
                "label": g["lbl"],
                "ca_hit": ca_iou >= 0.5,
                "ag_hit": ag_iou >= 0.5
            })
            
    res_df = pd.DataFrame(results_all)
    
    def calc_summary(sub):
        tot = len(sub)
        ca_h = sub["ca_hit"].sum()
        ag_h = sub["ag_hit"].sum()
        out = {
            "images": int(sub["image"].nunique()),
            "gt_count": int(tot),
            "class_aware_recall": round(ca_h / tot * 100, 2),
            "agnostic_recall": round(ag_h / tot * 100, 2),
            "by_class_ca": {},
            "by_class_ag": {}
        }
        for lbl in ["SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST"]:
            csub = sub[sub["label"] == lbl]
            ctot = len(csub)
            out["by_class_ca"][lbl] = round(csub["ca_hit"].sum() / ctot * 100, 2) if ctot else 0.0
            out["by_class_ag"][lbl] = round(csub["ag_hit"].sum() / ctot * 100, 2) if ctot else 0.0
        return out

    full_res = calc_summary(res_df)
    clean_res = calc_summary(res_df[~res_df["is_leaked"]])
    leaked_res = calc_summary(res_df[res_df["is_leaked"]])
    
    final_payload = {
        "full_set_a_170": full_res,
        "clean_set_a_164": clean_res,
        "leaked_set_a_6": leaked_res,
        "optimism_margin": {
            "class_aware_diff": round(full_res["class_aware_recall"] - clean_res["class_aware_recall"], 2),
            "agnostic_diff": round(full_res["agnostic_recall"] - clean_res["agnostic_recall"], 2),
            "ca_by_class_diff": {k: round(full_res["by_class_ca"][k] - clean_res["by_class_ca"][k], 2) for k in full_res["by_class_ca"]},
            "ag_by_class_diff": {k: round(full_res["by_class_ag"][k] - clean_res["by_class_ag"][k], 2) for k in full_res["by_class_ag"]}
        }
    }
    
    with open("audit_results/bbox_study_v2/d2_dual_eval.json", "w", encoding="utf-8") as f:
        json.dump(final_payload, f, ensure_ascii=False, indent=2)
    print("Dual Evaluation Complete!")
    print("Full Set A:", full_res)
    print("Clean Set A:", clean_res)
    print("Leaked Subset:", leaked_res)

if __name__ == "__main__":
    main()
