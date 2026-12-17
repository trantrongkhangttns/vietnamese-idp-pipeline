import os, sys, json, re, csv, math, statistics
sys.path.insert(0, os.getcwd())
import numpy as np
from evaluation.common import load_gt_A, load_gt_B, parse_date, money_set, cer

# ================= 1. STATISTICAL CONFIDENCE INTERVALS =================

def wilson_score_interval(successes, total, conf=0.95):
    """
    Computes 95% Wilson score confidence interval for a binomial proportion.
    """
    if total == 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    z = 1.959964 # 95% normal quantile
    denom = 1 + (z**2) / total
    center = (p + (z**2) / (2 * total)) / denom
    margin = (z * math.sqrt((p * (1 - p) / total) + (z**2) / (4 * (total**2)))) / denom
    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return p, lower, upper

def bootstrap_cer_ci(cer_list, conf=0.95, n_resamples=1000, seed=42):
    """
    Computes bootstrap 95% confidence interval for mean CER.
    """
    if not cer_list:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(cer_list))
    if len(cer_list) < 2:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    boot_means = []
    arr = np.array(cer_list)
    for _ in range(n_resamples):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot_means.append(np.mean(sample))
    alpha = (1.0 - conf) / 2.0
    lower = float(np.percentile(boot_means, alpha * 100))
    upper = float(np.percentile(boot_means, (1.0 - alpha) * 100))
    return mean_val, lower, upper

# ================= 2. EVALUATOR PER PIPELINE =================

def evaluate_pipeline_output(json_path, gts, set_name, pipeline_id):
    if not os.path.exists(json_path):
        print(f"Warning: File {json_path} does not exist.")
        return None, []
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    per_image_rows = []
    total_cost_results = []
    timestamp_results = []
    seller_cer_list = []
    address_cer_list = []
    latencies = []

    for name in sorted(gts.keys()):
        gt = gts[name]
        rec = data.get(name, {})
        pred = rec.get("pred", {})
        if "error" in pred:
            pred = {}
        sec = rec.get("sec", None)
        if sec is not None:
            latencies.append(sec)

        # 1. TOTAL_COST
        gt_t = gt.get("TOTAL_COST")
        exact_t = re.fullmatch(r"\d+", gt_t or "")
        g_money = money_set(gt_t)
        p_t = pred.get("TOTAL_COST")
        if exact_t:
            cost_pass = (re.sub(r"\D", "", str(p_t or "")) == gt_t)
        else:
            cost_pass = bool(money_set(str(p_t or "")) & g_money) if g_money else None
        
        if cost_pass is not None:
            total_cost_results.append(cost_pass)
            per_image_rows.append({
                "pipeline": pipeline_id, "set": set_name, "image": name, "field": "TOTAL_COST",
                "pred": p_t, "gt": gt_t, "correct_or_cer": 1 if cost_pass else 0
            })

        # 2. TIMESTAMP
        gt_time = gt.get("TIMESTAMP")
        g_date = parse_date(gt_time)
        p_time = pred.get("TIMESTAMP")
        p_date = parse_date(p_time)
        time_pass = (p_date == g_date) if g_date else None
        if time_pass is not None:
            timestamp_results.append(time_pass)
            per_image_rows.append({
                "pipeline": pipeline_id, "set": set_name, "image": name, "field": "TIMESTAMP",
                "pred": p_time, "gt": gt_time, "correct_or_cer": 1 if time_pass else 0
            })

        # 3. SELLER
        gt_s = gt.get("SELLER")
        p_s = pred.get("SELLER")
        s_cer = cer(p_s, gt_s)
        if s_cer is not None:
            seller_cer_list.append(s_cer)
            per_image_rows.append({
                "pipeline": pipeline_id, "set": set_name, "image": name, "field": "SELLER",
                "pred": p_s, "gt": gt_s, "correct_or_cer": f"{s_cer:.4f}"
            })

        # 4. ADDRESS
        gt_a = gt.get("ADDRESS")
        p_a = pred.get("ADDRESS")
        a_cer = cer(p_a, gt_a)
        if a_cer is not None:
            address_cer_list.append(a_cer)
            per_image_rows.append({
                "pipeline": pipeline_id, "set": set_name, "image": name, "field": "ADDRESS",
                "pred": p_a, "gt": gt_a, "correct_or_cer": f"{a_cer:.4f}"
            })

    # Summary metrics
    # Latency: ignore 1st sample if > 1 sample
    warmup_lats = latencies[1:] if len(latencies) > 1 else latencies
    mean_lat = float(np.mean(warmup_lats)) if warmup_lats else 0.0
    med_lat = float(np.median(warmup_lats)) if warmup_lats else 0.0
    p95_lat = float(np.percentile(warmup_lats, 95)) if warmup_lats else 0.0

    cost_p, cost_l, cost_u = wilson_score_interval(sum(total_cost_results), len(total_cost_results))
    time_p, time_l, time_u = wilson_score_interval(sum(timestamp_results), len(timestamp_results))
    s_mean, s_l, s_u = bootstrap_cer_ci(seller_cer_list)
    a_mean, a_l, a_u = bootstrap_cer_ci(address_cer_list)

    summary = {
        "pipeline": pipeline_id,
        "set": set_name,
        "n_images": len(data),
        "latency_mean": mean_lat,
        "latency_med": med_lat,
        "latency_p95": p95_lat,
        "total_cost": {
            "acc": cost_p * 100, "lower": cost_l * 100, "upper": cost_u * 100,
            "n": len(total_cost_results), "correct": sum(total_cost_results)
        },
        "timestamp": {
            "acc": time_p * 100, "lower": time_l * 100, "upper": time_u * 100,
            "n": len(timestamp_results), "correct": sum(timestamp_results)
        },
        "seller": {
            "cer_mean": s_mean, "lower": s_l, "upper": s_u,
            "cer_median": float(np.median(seller_cer_list)) if seller_cer_list else 0.0,
            "n": len(seller_cer_list)
        },
        "address": {
            "cer_mean": a_mean, "lower": a_l, "upper": a_u,
            "cer_median": float(np.median(address_cer_list)) if address_cer_list else 0.0,
            "n": len(address_cer_list)
        }
    }
    return summary, per_image_rows

def main():
    gt_A = load_gt_A()
    gt_B = load_gt_B()

    # Define all pipeline configurations to audit
    pipelines = [
        ("P1 (V1 - YOLO26 + VietOCR FT)", "evaluation/out/v1_{set}.json"),
        ("P1' (YOLO26 + VietOCR Base)", "audit_results/p1_base_{set}.json"),
        ("P2 (V2 - DBNet++ + VietOCR FT + SDMGR)", "evaluation/out/v2_{set}.json"),
        ("P2h (V2 Hybrid - DBNet++ + SDMGR + Rules)", "evaluation/out/v2new_{set}.json"),
        ("P3 (V4 - YOLO26 + VietOCR Base + LayoutLMv3)", "evaluation/out/v4_{set}.json"),
    ]

    all_per_image = []
    summary_results = []

    for pipe_name, path_pattern in pipelines:
        for s_name, gts in [("A", gt_A), ("B", gt_B)]:
            target_path = path_pattern.format(set=s_name)
            if not os.path.exists(target_path):
                print(f"Skipping {pipe_name} on Set {s_name} (File not found: {target_path})")
                continue
            res, p_rows = evaluate_pipeline_output(target_path, gts, s_name, pipe_name)
            if res:
                summary_results.append(res)
                all_per_image.extend(p_rows)

    # Save per_image.csv
    csv_out_path = "audit_results/per_image.csv"
    with open(csv_out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["pipeline", "set", "image", "field", "pred", "gt", "correct_or_cer"])
        writer.writeheader()
        writer.writerows(all_per_image)
    print(f"\n✅ Successfully saved per-image audit results to: {csv_out_path} ({len(all_per_image)} rows)")

    # Save summary json
    summary_json_path = "audit_results/summary_metrics.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, ensure_ascii=False, indent=2)
    print(f"✅ Saved metrics summary to: {summary_json_path}")

    # Print markdown table
    print("\n" + "=" * 100)
    print("📊 UNIFIED BENCHMARK RESULTS")
    print("=" * 100)
    for res in summary_results:
        p = res["pipeline"]
        s = res["set"]
        tc = res["total_cost"]
        tm = res["timestamp"]
        se = res["seller"]
        ad = res["address"]
        print(f"[{p} | Set {s}] (n_img={res['n_images']}, lat_mean={res['latency_mean']:.2f}s, med={res['latency_med']:.2f}s, p95={res['latency_p95']:.2f}s)")
        print(f"  • TOTAL_COST : {tc['acc']:.1f}% [{tc['lower']:.1f}% - {tc['upper']:.1f}%] (n={tc['n']}, {tc['correct']}/{tc['n']})")
        print(f"  • TIMESTAMP  : {tm['acc']:.1f}% [{tm['lower']:.1f}% - {tm['upper']:.1f}%] (n={tm['n']}, {tm['correct']}/{tm['n']})")
        print(f"  • SELLER CER : {se['cer_mean']:.3f} [{se['lower']:.3f} - {se['upper']:.3f}] (median={se['cer_median']:.3f}, n={se['n']})")
        print(f"  • ADDRESS CER: {ad['cer_mean']:.3f} [{ad['lower']:.3f} - {ad['upper']:.3f}] (median={ad['cer_median']:.3f}, n={ad['n']})")

if __name__ == "__main__":
    main()
