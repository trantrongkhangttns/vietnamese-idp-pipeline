# audit_results/bbox_study/print_results.py
import json

data = json.load(open('audit_results/bbox_study/raw_metrics.json', encoding='utf-8'))

def print_set(s_data):
    name = s_data['set_name']
    total_gt = s_data['total_gt']
    counts = s_data['counts']
    print(f"\n=======================================================")
    print(f"📊 {name} (Total GT = {total_gt} boxes)")
    print(f"Counts: YOLO={counts['yolo']}, DBNet++ Raw={counts['dbnet_raw']}, DBNet++ KIE={counts['dbnet_kie']}")
    print(f"=======================================================")
    
    print("\n--- 1. PURE IOU AT THRESHOLDS (0.3, 0.5, 0.75) ---")
    for thresh in ['0.3', '0.5', '0.75']:
        t_data = s_data['pure_iou'][f'iou_{thresh}']
        print(f"\n[IoU >= {thresh}]")
        for k in ['yolo_aware', 'yolo_agnostic', 'dbnet_raw', 'dbnet_kie_aware', 'dbnet_kie_agnostic']:
            v = t_data[k]
            print(f"  {k:22s}: Matched={v['matched']:4d} | Recall={v['recall']:5.1f}% | Precision={v['precision']:5.1f}%")

    print("\n--- 2. REGION COVERAGE & MERGED-IOU ---")
    cov = s_data['region_coverage']
    for k in cov:
        v = cov[k]
        print(f"  {k:22s}: Hit_Cov>=80%={v['hit_coverage_80']:4d} ({v['recall_coverage_80']:5.1f}%) | Hit_MergedIoU>=50%={v['hit_merged_iou_50']:4d} ({v['recall_merged_iou_50']:5.1f}%)")

    print("\n--- 3. PER-CLASS RECALL BREAKDOWN ---")
    per_gt = s_data['pure_iou']['iou_0.5']['per_class_gt']
    y_hits = s_data['pure_iou']['iou_0.5']['yolo_class_hits']
    db_hits = s_data['pure_iou']['iou_0.5']['dbnet_kie_class_hits']
    cov_db_hits = cov['dbnet_raw']['per_class_cov_hit']
    merged_db_hits = cov['dbnet_raw']['per_class_merged_hit']

    print(f"{'Class':12s} | {'GT':4s} | {'YOLO IoU50':10s} | {'DB_KIE IoU50':12s} | {'DB_Raw Cov80':12s} | {'DB_Raw Merged50':14s}")
    print("-" * 75)
    for c in ['SELLER', 'ADDRESS', 'TIMESTAMP', 'TOTAL_COST']:
        g_c = per_gt[c]
        y_c = y_hits[c]
        db_c = db_hits[c]
        c_cov = cov_db_hits[c]
        c_mer = merged_db_hits[c]
        print(f"{c:12s} | {g_c:4d} | {y_c:4d} ({y_c/max(1,g_c)*100:4.1f}%) | {db_c:4d} ({db_c/max(1,g_c)*100:4.1f}%) | {c_cov:4d} ({c_cov/max(1,g_c)*100:4.1f}%) | {c_mer:4d} ({c_mer/max(1,g_c)*100:4.1f}%)")

    print("\n--- 4. BOXES INSIDE ANY GT REGION (PRECISION INSIGHT) ---")
    ins = s_data['inside_rates']
    print(f"  YOLO boxes inside GT      : {ins['yolo']:.1f}%")
    print(f"  DBNet++ Raw boxes inside GT: {ins['dbnet_raw']:.1f}% (chỉ 4 vùng thông tin là GT, ~85% còn lại là text khác)")
    print(f"  DBNet++ KIE boxes inside GT: {ins['dbnet_kie']:.1f}%")

print_set(data['set_a'])
print_set(data['set_b'])

print("\n=======================================================")
print("📊 YOLO CONFIDENCE SWEEP (SET A)")
print("=======================================================")
print(f"{'Conf':6s} | {'Pred':5s} | {'Matched':7s} | {'Precision':10s} | {'Recall':8s} | {'F1-Score':8s}")
print("-" * 55)
for r in data['yolo_sweep_set_a']:
    print(f"{r['conf']:6.2f} | {r['pred']:5d} | {r['matched']:7d} | {r['precision']:8.1f}% | {r['recall']:6.1f}% | {r['f1']:6.1f}%")
