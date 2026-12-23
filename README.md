# Vietnamese IDP Pipeline

English | [Tiếng Việt](README.vi.md)

Vietnamese Invoice Information Extraction (IDP) is an end-to-end document AI system that extracts four key fields (`SELLER`, `ADDRESS`, `TIMESTAMP`, `TOTAL_COST`) from Vietnamese receipt images. The default production pipeline (**P1'**) combines **YOLO26n** region detection, **Base VietOCR** (`vgg_transformer`) text recognition, and deterministic regex/rule post-processing, achieving **617.34 ms/image** mean latency on an RTX 4050 Laptop GPU (`1.77x` faster than the LayoutLMv3-augmented **P3** branch). On the held-out in-domain MC-OCR test set (`n=174`), P1' reaches **73.0%** `TOTAL_COST` and **77.0%** `TIMESTAMP` accuracy, while out-of-domain evaluation on real-world receipts (**Set B**, `n=16`) reveals a substantial domain shift (**37.5%** `TOTAL_COST`, **42.9%** `TIMESTAMP`) driven primarily by detector missed regions.

---

## Demo & Pipeline Overview

<img width="800" height="500" alt="ScreenRecording2026-12-22183402-ezgif com-video-to-gif-converter" src="https://github.com/user-attachments/assets/0b8dd223-93c5-4269-9d26-7bbe1f9d1b9a" />

```text
Image -> YOLO26n -> Crop -> VietOCR -> Rule/LayoutLMv3 -> JSON
```

**Sample JSON output** (returned by [`app/pipeline_v4.py`](app/pipeline_v4.py) — each field returns a string or `null` if not found):
```json
{
  "SELLER": "MINIMART ANAN",
  "ADDRESS": "Chợ Sủi Phú Thị Gia Lâm",
  "TIMESTAMP": "11/08/2020",
  "TOTAL_COST": "74,000"
}
```

---

## TL;DR — Key Findings

- **Clear domain shift between `test` (`MC-OCR`) and `Set B` (real-world photos):**
  - `TOTAL_COST` accuracy drops from **73.6% $\rightarrow$ 37.5%** on **`d_p3_full`**, and from **73.0% $\rightarrow$ 37.5%** on the **`a_p1_prime`** baseline.
  - Across **4 YOLO architectures** (`v8n`, `v10n`, `v11n`, `v26n`, 80 epochs $\times$ 3 seeds), **all 4 show a similar Recall drop** on **Set B** (from `0.869–0.876` on `test` to `0.401–0.456` on `setB`), confirming that the bottleneck is data distribution shift rather than detector architecture choice.
- **LayoutLMv3 contribution (`P3` vs `P1'`):** Adding LayoutLMv3 **yields no statistically significant difference** (paired McNemar/Wilcoxon tests, overlapping 95% CIs; `p >= 0.24` for `a vs d`, and `p >= 0.125` — i.e., `p > 0.12` across all `a/b/c vs d` comparisons), while running **`1.77x` slower** (`1092.82 ms` vs `617.34 ms` on an RTX 4050 GPU).
- **Latency bottleneck:** `Base VietOCR` accounts for **89.7%–97.3%** of total end-to-end inference time.

---

## Standardized Evaluation Results

### Table 1: 4 YOLO Architectures Comparison (80 epochs $\times$ 3 seeds, `conf=0.35`)
*Source: [`audit_results/final_v2/results.csv`](audit_results/final_v2/results.csv) (mean $\pm$ std across 3 seeds `0, 1, 2`).*

| Split | Architecture | Params (M) | Size (MB) | `mAP50` | `mAP50-95` | `recall_aware` | `prec_aware` | Latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `test` (n=175) | `YOLOv8n` | 3.01 | 6.23 | 0.8948 ± 0.0054 | 0.6100 ± 0.0037 | 0.8701 ± 0.0015 | 0.8644 ± 0.0099 | 14.45 ± 3.21 |
| `test` (n=175) | `YOLOv10n` | 2.71 | 5.73 | 0.8956 ± 0.0027 | 0.6137 ± 0.0039 | 0.8697 ± 0.0051 | 0.8719 ± 0.0048 | 12.50 ± 0.08 |
| `test` (n=175) | `YOLO11n` | 2.59 | 5.45 | 0.8943 ± 0.0038 | 0.6099 ± 0.0031 | 0.8757 ± 0.0051 | 0.8654 ± 0.0115 | 13.17 ± 0.06 |
| `test` (n=175) | `YOLO26n` | **2.51** | **5.36** | 0.8952 ± 0.0018 | 0.6103 ± 0.0021 | 0.8694 ± 0.0061 | 0.8773 ± 0.0039 | 14.29 ± 0.53 |
| `setB` (n=16) | `YOLOv8n` | 3.01 | 6.23 | N/A | N/A | 0.4008 ± 0.0182 | 0.5463 ± 0.0407 | 13.66 ± 0.79 |
| `setB` (n=16) | `YOLOv10n` | 2.71 | 5.73 | N/A | N/A | 0.4167 ± 0.0119 | 0.5403 ± 0.0168 | 15.18 ± 0.91 |
| `setB` (n=16) | `YOLO11n` | 2.59 | 5.45 | N/A | N/A | 0.4564 ± 0.0182 | 0.5524 ± 0.0517 | 16.09 ± 1.14 |
| `setB` (n=16) | `YOLO26n` | 2.51 | 5.36 | N/A | N/A | 0.4127 ± 0.0364 | 0.5267 ± 0.0284 | 17.27 ± 0.70 |

### Table 2: End-to-End Evaluation & LayoutLMv3 Ablation (`v2_v26n_s0`, `conf=0.5`, Base VietOCR)
*Source: [`viec3_stats_test.json`](audit_results/final_v2/viec3_stats_test.json), [`viec3_stats_B.json`](audit_results/final_v2/viec3_stats_B.json), [`viec5_latency.json`](audit_results/final_v2/viec5_latency.json).*

| Split | Config | `TOTAL_COST` | `TIMESTAMP` | `SELLER CER` | `ADDRESS CER` | Latency GPU mean (ms) |
|---|---|---:|---:|---:|---:|---:|
| `test` (n=174) | `(a) a_p1_prime` (YOLO + rule/regex) | 73.0% [66.0–79.9] | 77.0% [70.2–83.2] | 0.198 [0.148–0.252] | **0.214** [0.168–0.263] | **617.34** *(measured on val n=50)* |
| `test` (n=174) | `(b) b_lmv3_raw` | **73.6%** [66.7–80.5] | 75.8% [68.9–82.0] | 0.193 [0.143–0.245] | 0.218 [0.172–0.269] | — |
| `test` (n=174) | `(c) c_lmv3_heur` | **73.6%** [66.7–80.5] | 77.0% [70.2–83.2] | 0.193 [0.143–0.245] | 0.218 [0.172–0.269] | — |
| `test` (n=174) | `(d) d_p3_full` (+heur +fallback) | **73.6%** [66.7–80.5] | **78.3%** [72.0–84.5] | **0.192** [0.143–0.244] | 0.218 [0.172–0.268] | 1092.82 *(measured on val n=50)* |
| `Set B` (n=16) | `(a) a_p1_prime` | **37.5%** [12.5–62.5] | 42.9% [14.3–71.4] | **0.506** [0.256–0.769] | **0.923** [0.827–1.000] | — |
| `Set B` (n=16) | `(d) d_p3_full` | **37.5%** [12.5–62.5] | 42.9% [14.3–71.4] | 0.624 [0.333–0.855] | **0.923** [0.827–1.000] | — |

> **Why does Table 1 use `conf=0.35` while Table 2 uses `conf=0.5`?**  
> - **Table 1 (`conf=0.35`)** uses the default threshold of the standalone detection benchmark (`eval_final.py`) to measure raw bounding-box recall and precision across YOLO architectures.  
> - **Table 2 (`conf=0.5`)** uses the default threshold of the end-to-end pipeline (`predict_v4_pipeline.py`, `demo_app.py`, `app/pipeline_v4.py`) to filter out noisy detections before cropping and passing regions to VietOCR and LayoutLMv3. *(See `audit_results/final_v2/viec5b_conf_sensitivity.json` for threshold sensitivity on `val` n=173.)*

---

## Data Sources, Leakage Audit & Limitations

### Data Sources
- **Main dataset (`dataset_split/`):** Derived from **MC-OCR 2021** (`mcocr_raw_data/mcocr_train_df.csv`), re-split by duplicate/near-duplicate groups (`70/15/15`, seed `42`): **train 819 images**, **val 176 images** (`173` with text labels), **test 175 images** (`174` with text labels).
- **Real-world test set (`Set B`, `evaluation/set_b/`):** **16** real-world receipt photos (84 line/field-level bounding boxes), completely independent from MC-OCR.
- **MC-OCR 2021 License:** VNDAG dataset (Xuan-Son Vu et al., RIVF 2021) — *research purposes only* (raw dataset is not redistributed in this repository).

### Data Leakage Audit
- **Audit scope:** Checked all `train`/`val`/`test` and `Set B` images using exact **SHA-256** and perceptual **dHash 256-bit** (Hamming threshold $\le 10$), as well as training sources for VietOCR fine-tune, SDMG-R, DBNet++, and LayoutLMv3 (`dataset_v4`).
- **Findings & fix:** The legacy split (`dataset/` + `dataset/Hd`) had 14/17 `Hd` images leaked into the old YOLO `train` set and duplicate receipts across MC-OCR `train`/`val`. The dataset was re-split by image cluster into `dataset_split/` (`make_split.py`), removing all overlaps with `Set B`.
- **Set B cleanliness:** **100% clean (0/16 duplicates)** against all training and validation splits of YOLO26n, Base VietOCR, and LayoutLMv3.

### Limitations
1. **Small `Set B` sample size (`n=16`):** 95% bootstrap confidence intervals are wide (e.g., `TOTAL_COST`: `[12.5%–62.5%]`), limiting statistical power for fine-grained out-of-domain comparisons.
2. **End-to-end evaluation ran on 1 seed (`v2_v26n_s0`):** Full E2E metrics were not repeated across YOLO seeds `1` and `2` (multi-seed variance was measured in Table 1 for detection).
3. **Same MC-OCR 2021 distribution for `train`/`test`:** Strong `test` accuracy (`73.0%–78.3%`) reflects in-domain performance and does not generalize directly to unconstrained real-world photos like `Set B`.
4. **Context-blind regex in `clean_total_cost`:** Selecting the largest number within `[1,000, 99,999,999]` (with trailing `'0'` padding if only 2 digits follow the last separator) cannot distinguish *Total*, *Cash Tendered*, or *Change* if they appear in the same merged region.

---

## Repository Structure
- `demo_app.py` — Gradio demo UI (switch between `P1'` and `P3`, displays colored bboxes, 4-field table, JSON, and per-stage latency).
- `demo_examples/` — Public sample receipt images for the demo.
- `app/` — FastAPI backend (`main.py`, `pipeline_v4.py`, legacy P2 `pipeline.py`, `pipeline_v1.py`, `database.py`, `models.py`, `policy.py`).
- `predict_v4_pipeline.py`, `predict_v4_vietocr.py` — Original V4 inference scripts.
- `audit_results/final_v2/` — Final evaluation reports, stats JSON/CSV, debug figures, and ablation scripts (`predict_v4_ablation.py`, `summary.md`, `results.csv`).
- `runs_v2/v2_v26n_s0/weights/best.pt` — YOLO26n weights used by `demo_app.py` and `app/pipeline_v4.py`.
- `Dockerfile`, `requirements.txt`, `vietocr_vgg_transformer.yml` — CPU Docker deployment and local VietOCR config.

---

## Setup & Usage

### 1. Install dependencies & download YOLO26n weights
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

Download the YOLO26n weights (`best.pt`) and place it at `runs_v2/v2_v26n_s0/weights/best.pt`:

- **Windows (PowerShell):**
```powershell
New-Item -ItemType Directory -Force -Path runs_v2/v2_v26n_s0/weights
curl.exe -L -o runs_v2/v2_v26n_s0/weights/best.pt https://github.com/trantrongkhangttns/vietnamese-idp-pipeline/releases/download/v1.0.0/best.pt
```

- **Linux / macOS / Git Bash:**
```bash
mkdir -p runs_v2/v2_v26n_s0/weights
curl -L -o runs_v2/v2_v26n_s0/weights/best.pt https://github.com/trantrongkhangttns/vietnamese-idp-pipeline/releases/download/v1.0.0/best.pt
```

### 2. Option 1: Run Gradio Demo UI
> *Note:* `requirements.txt` is trimmed for the Docker API, so install `gradio` (and `transformers` if you select P3 mode):
```powershell
pip install gradio
# Optional if running P3 (LayoutLMv3) mode:
pip install transformers

.\venv\Scripts\python.exe demo_app.py
```
- Open in browser: `http://127.0.0.1:7860`
- Supports switching between **P1'** (YOLO26n + Base VietOCR + rule/regex) and **P3** (lazy-loads LayoutLMv3 from `best_model/` when selected).

### 3. Option 2: Run Local FastAPI Server
```powershell
.\venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```
- Runs `app/pipeline_v4.py` in `p1_prime` mode by default (configurable via `PIPELINE_MODE`, `YOLO_WEIGHTS_PATH`, `VIETOCR_CONFIG_PATH`).

### 4. Option 3: Run with Docker (CPU)
```bash
docker build -t vietnamese-idp .
docker run --rm -p 8000:8000 vietnamese-idp
```
- *Note:* On the first run, the container takes ~45 seconds to download `vgg19_bn` and `vgg_transformer.pth` unless cached weights are mounted to `/tmp/vgg_transformer.pth` (`-v /path/to/vgg_transformer.pth:/tmp/vgg_transformer.pth`).

### 5. Quick API Health Check
```bash
curl http://127.0.0.1:8000/health
```
- Expected response: `{"status":"ok","mode":"p1_prime"}`
- Swagger UI docs: `http://127.0.0.1:8000/docs`
