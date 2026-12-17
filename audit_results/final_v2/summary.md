# Báo cáo tổng hợp đánh giá cuối cùng (`audit_results/final_v2`)

---

## Việc 1: Kiểm tra nhãn chữ cho đánh giá End-to-End (đã duyệt)
Nguồn nhãn chữ Tập A/val/test: `mcocr_raw_data/mcocr_train_df.csv`. Nguồn Tập B: `evaluation/set_b.csv` (16 ảnh).

| Split | Tổng ảnh | Có nhãn chữ | SELLER | ADDRESS | TIMESTAMP | TOTAL_COST |
|-------|---------|-------------|--------|---------|-----------|------------|
| `dataset_split/val` | 176 | 173 (98.3%) | 164 | 159 | 166 | 162 |
| `dataset_split/test` | 175 | **174 (99.4%)** | 163 | 163 | 161 | 159 |

- Chỉ 3 ảnh val và 1 ảnh test là `hoadon*` không có nhãn chữ trong CSV. Tập test mới đủ điều kiện đánh giá End-to-End (n=174).

---

## Việc 4: So sánh Bounding Box YOLO26 vs DBNet++ trên Tập B (đã duyệt)
- **Detector YOLO:** `runs_v2/v2_v26n_s0/weights/best.pt` (`conf=0.35`).
- **DBNet++ & SDMG-R:** `evaluation/raw/v2_B.json` (1833 khung: L0=31, L1=58, L2=46, L3=60, L4/OTHER=1638). Đã kiểm tra khớp kích thước 16/16 ảnh với `evaluation/set_b/`.
- **GT bbox:** `evaluation/set_b_bbox_labels/` (16 ảnh, 84 GT boxes mức dòng/cụm).
- **Hướng ảnh & hệ tọa độ:** Trong `app/pipeline.py`, DBNet++ chạy trên ảnh gốc và lưu tọa độ gốc vào `_LAST_RAW`; hàm `read_text_with_orientation_fix` chỉ xoay 180° từng ảnh crop nhỏ để OCR, không đổi hệ tọa độ. Thực nghiệm tâm khung DBNet++ nằm trong ≥1 GT box: hướng Gốc **276/1833 (15.1%)** vs lật 180° **105/1833 (5.7%)**, 14/16 ảnh hướng Gốc cao hơn (2 ảnh còn lại thắng ở nhãn 0–3 cùng lớp theo hướng Gốc) → **hệ tọa độ khớp 100%, không lật**.

| Phương pháp | Đạt/84 | Recall | Bootstrap 95% CI (ảnh n=16 / box n=84) | SELLER (13) | ADDRESS (12) | TIMESTAMP (27) | TOTAL_COST (32) |
|---|---:|---:|---|---:|---:|---:|---:|
| YOLO26 Pure IoU≥0.5 (class-aware) | 34/84 | **0.405** | — / [0.310–0.512] | 0.538 | 0.500 | 0.370 | 0.344 |
| YOLO26 Pure IoU≥0.5 (agnostic) | 37/84 | **0.440** | — / [0.345–0.548] | — | — | — | — |
| DBNet++ Pure IoU≥0.5 (Raw, 0..4) | 7/84 | 0.083 | [0.038–0.127] / [0.024–0.143] | 0.154 | 0.083 | 0.000 | 0.125 |
| DBNet++ Pure IoU≥0.5 (KIE, 0..3) | 3/84 | 0.036 | [0.000–0.068] / [0.000–0.083] | 0.000 | 0.083 | 0.000 | 0.062 |
| DBNet++ **Merged-IoU (Raw, 0..4)*** | 68/84 | **81.0%** | [69.5–91.1%] / [72.6–89.3%] | 53.8% | **100.0%** | **92.6%** | 75.0% |
| DBNet++ **Merged-IoU (KIE, 0..3)*** | 31/84 | **36.9%** | [22.1–51.2%] / [26.2–47.6%] | 7.7% | 58.3% | 44.4% | 34.4% |

- \* *Ghi chú Merged-IoU (chuẩn `bbox_study` cũ):* gom các khung DBNet++ có ≥50% diện tích nằm trong GT thành 1 khung bao, tính IoU ≥ 0.5. **Cách này dùng vị trí khung đáp án để chọn/gom nên thuận lợi cho DBNet++.** (Tiêu chí `coverage ≥ 80%` quá khắt khe vì chữ in chỉ chiếm ~55–75% diện tích khung GT, chỉ đạt Raw 3.6%, KIE 2.4%).
- **Đối chiếu P2 `TIMESTAMP`:** P2 đọc đúng **10/14** ảnh có GT ngày giờ; **9/10 ảnh** đó có khung nhãn `2` nằm trong GT `TIMESTAMP` (`hoadon16` không có nhãn 2 nhưng có nhãn 4 được `resolve_timestamp` vớt).
- **Hình debug (gồm cả nhãn 4 OTHER màu cam):** [`audit_results/final_v2/figures/setB_bbox_debug.png`](figures/setB_bbox_debug.png).

---

## Việc 3: Tách đóng góp của LayoutLMv3 (đã hoàn thành)
- **Script:** [`audit_results/final_v2/predict_v4_ablation.py`](predict_v4_ablation.py) (bản sao `predict_v4_pipeline.py` có công tắc `USE_HEURISTICS`, `USE_YOLO_FALLBACK`, `USE_LAYOUTLMV3`).
- **Cấu hình chung:** Detector `runs_v2/v2_v26n_s0/weights/best.pt` (`conf=0.5`), Base VietOCR (`vgg_transformer`). Đánh giá đúng 1 lần trên `test` (cờ `viec3_test_eval_done.flag`), lưu toàn bộ dự đoán tại `audit_results/final_v2/preds/`.

### 3.1. Kết quả trên Tập test mới (`dataset_split/test`, n=174 ảnh có nhãn chữ, 95% Boot CI)
| Cấu hình | TOTAL_COST (n=159) | TIMESTAMP (n=161) | SELLER CER (n=163) | ADDRESS CER (n=163) |
|---|---|---|---|---|
| **(a) P1' (YOLO + luật/regex)** | 73.0% [66.0–79.9] | 77.0% [70.2–83.2] | 0.198 [0.148–0.252] | **0.214** [0.168–0.263] |
| **(b) LayoutLMv3 thô** | **73.6%** [66.7–80.5] | 75.8% [68.9–82.0] | 0.193 [0.143–0.245] | 0.218 [0.172–0.269] |
| **(c) LayoutLMv3 + heuristics** | **73.6%** [66.7–80.5] | 77.0% [70.2–83.2] | 0.193 [0.143–0.245] | 0.218 [0.172–0.269] |
| **(d) P3 đầy đủ (+heur +fb)** | **73.6%** [66.7–80.5] | **78.3%** [72.0–84.5] | **0.192** [0.143–0.244] | 0.218 [0.172–0.268] |

- **So sánh cặp từng ảnh trên `test` (thắng/hòa/thua của `d`, p-value McNemar / Wilcoxon):**
  - **a vs d:** TOTAL `1/158/0` (`p=1.00`), TS `2/159/0` (`p=0.50`), SELLER `13/144/6` (`Δ=-0.006`, `p=0.24`), ADDR `3/155/5` (`Δ=+0.004`, `p=0.74`).
  - **b vs d:** TOTAL `3/153/3` (`p=1.00`), TS `5/155/1` (`p=0.22`), SELLER `2/161/0` (`p=0.50`), ADDR `4/159/0` (`p=0.13`).
  - **c vs d:** TOTAL `0/159/0` (`p=1.00`), TS `2/159/0` (`p=0.50`), SELLER `2/161/0` (`p=0.50`), ADDR `4/159/0` (`p=0.13`).
- **Tỷ lệ dùng fallback YOLO trong (d):** nhánh fallback kích hoạt ở **27/174 (15.5%)** ảnh (SELLER 4.6%, ADDR 5.2%, TS 9.2%, TOTAL 5.7%); thực sự làm thay đổi đầu ra ở **12/174 (6.9%)** ảnh.

### 3.2. Kết quả trên Tập B (`evaluation/set_b`, n=16 ảnh thực tế, 95% Boot CI)
| Cấu hình | TOTAL_COST (n=16) | TIMESTAMP (n=14) | SELLER CER (n=13) | ADDRESS CER (n=7) |
|---|---|---|---|---|
| **(a) P1' (YOLO + luật/regex)** | **37.5%** [12.5–62.5] | 42.9% [14.3–71.4] | **0.506** [0.256–0.769] | **0.923** [0.827–1.000] |
| **(b) LayoutLMv3 thô** | 31.2% [12.5–56.2] | 42.9% [14.3–71.4] | 0.692 [0.385–0.923] | 0.931 [0.836–1.000] |
| **(c) LayoutLMv3 + heuristics** | **37.5%** [12.5–62.5] | 42.9% [14.3–71.4] | 0.692 [0.385–0.923] | 0.931 [0.836–1.000] |
| **(d) P3 đầy đủ (+heur +fb)** | **37.5%** [12.5–62.5] | 42.9% [14.3–71.4] | 0.624 [0.333–0.855] | **0.923** [0.827–1.000] |

- **So sánh cặp từng ảnh trên Tập B:** **a vs d** hòa 100% ở TOTAL (`0/16/0`), TS (`0/14/0`), ADDR (`0/7/0`), và ở SELLER P1' thắng 2/13 ảnh (`0/11/2`, `Δ=+0.118`, `p=0.50`). **b vs d:** TOTAL `1/15/0` (`p=1.0`), SELLER `1/12/0`, ADDR `1/6/0`. **c vs d:** TOTAL/TS hòa `100%`, SELLER `1/12/0`, ADDR `1/6/0`.
- **Fallback YOLO trong (d):** kích hoạt **5/16 (31.2%)** ảnh (TOTAL 4, TS 2, SELLER 1, ADDR 1); thực sự đổi đầu ra **2/16 (12.5%)** ảnh.
- **Nhận xét đóng góp LayoutLMv3:** Không có khác biệt có ý nghĩa thống kê (`p > 0.12` trên mọi phép thử) giữa `P1'` (chỉ nhãn YOLO + luật) và `P3` (thêm LayoutLMv3) khi cả hai dùng chung đầu vào vùng chữ của YOLO.

---

## Ghi chú cấu hình thiết bị / Docker của P2 (MMOCR + DBNet++ + SDMG-R)
- **Thực thi đánh giá P2 (`evaluation/out/v2_A.json`, `v2_B.json`):** [`evaluation/run_system.py`](../../evaluation/run_system.py#L14-L15) gọi `load_models()` trong [`app/pipeline.py`](../../app/pipeline.py#L183-L200) với mặc định `device="cuda:0"` cho cả 3 thành phần (`MMOCRInferencer(det='dbnetpp', ..., device=device)`, `VietOCR`, `KIEInferencer(..., device=device)`). Lịch sử shell ghi nhận chạy `python evaluation/run_system.py v2 A` / `v2 B` trực tiếp trên máy host Windows (GPU).
- **Docker trong repo:** [`dockerfile`](../../dockerfile#L1-L19) ở gốc dùng `FROM python:3.10-slim` (không cài CUDA base) và lịch sử `docker run -p 8000:8000 telco-churn-api:v1` không có `--gpus all` (cho bài API cũ; nếu chạy `app/main.py` với `load_models()` mặc định `cuda:0` bên trong image đó sẽ cần CUDA + `--gpus all`). [`mmocr_repo/docker/Dockerfile`](../../mmocr_repo/docker/Dockerfile#L1-L21) là image gốc MMOCR (`pytorch/pytorch:1.9.0-cuda11.1-cudnn8-devel`, `FORCE_CUDA="1"`).

---

## Việc 6: Phân tích nguồn lỗi cho (a) P1' và (d) P3 (CPU, dùng kết quả Việc 3, `conf=0.5`)
- **Định nghĩa "sai" cố định trước:** `TOTAL_COST` sai khi `total_ok == False` (khác đáp án sau chuẩn hóa `check_total_cost_match`); `TIMESTAMP` sai khi `date_ok == False` (`check_timestamp_match`); `ADDRESS` sai khi `CER > 0.3`.
- **3 nhóm lỗi (gán đúng 1 nhóm/ảnh sai):** **(1) YOLO bỏ sót vùng** (không có khung YOLO cùng lớp đạt `IoU >= 0.5` với GT lớp đó); **(2) OCR đọc sai** (có khung `IoU >= 0.5` nhưng chuỗi VietOCR sai); **(3) Trích xuất / chuẩn hóa sai** (OCR đọc đúng — kể cả khác định dạng — nhưng bước sau chọn/chuẩn hóa sai).

| Cấu hình | Tập | Trường | Sai / Eval | (1) YOLO miss | (2) OCR sai | (3) Trích/Chuẩn |
|---|---|---|---:|---:|---:|---:|
| `(a) P1'` | `test` | `TOTAL_COST` | 43/159 | 16 (37%) | **19 (44%)** | 8 (19%) |
| `(a) P1'` | `test` | `TIMESTAMP` | 37/161 | **20 (54%)** | 15 (41%) | 2 (5%) |
| `(a) P1'` | `test` | `ADDRESS` | 33/163 | 8 (24%) | **22 (67%)** | 3 (9%) |
| `(d) P3` | `test` | `TOTAL_COST` | 42/159 | 16 (38%) | **19 (45%)** | 7 (17%) |
| `(d) P3` | `test` | `TIMESTAMP` | 35/161 | **20 (57%)** | 15 (43%) | 0 (0%) |
| `(d) P3` | `test` | `ADDRESS` | 33/163 | 8 (24%) | **22 (67%)** | 3 (9%) |
| `(a) P1'` & `(d) P3` | `B` | `TOTAL_COST` | 10/16 | **7 (70%)** | 2 (20%) | 1 (10%) |
| `(a) P1'` & `(d) P3` | `B` | `TIMESTAMP` | 8/14 | **7 (88%)** | 1 (12%) | 0 (0%) |
| `(a) P1'` & `(d) P3` | `B` | `ADDRESS` | 7/7 | **4 (57%)** | 3 (43%) | 0 (0%) |

- **Ví dụ tiêu biểu (chi tiết đủ ở `audit_results/final_v2/viec6_error_summary.json` & `.csv`):**
  - `test | TOTAL_COST` — nhóm **(2) OCR sai**: `mcocr_public_145013bomoz.jpg` (GT: `149.585.00...` | P3: `Tong so tien thanh toan:`), `...cleap.jpg` (GT: `222.000` | Pred: `22.000`), `...cllbf.jpg` (GT: `253.000 253.000...` | Pred: `253.000` — mất số đầu hoặc khác tổng).
  - `test | TIMESTAMP` — nhóm **(1) YOLO miss**: `...aagqw.jpg`, `...cllbf.jpg`, `...unjxn.jpg` (cả P1' và P3 đều `"Không tìm thấy"`).
  - `test | ADDRESS` — nhóm **(2) OCR sai**: `...dxngu.jpg` (GT có `VM+ HNI CC Nàng Hương...`, OCR thiếu & sai dấu `Trái/Đồng`), `...jiksh.jpg` (GT `TP.Cẩm Phả...`, OCR `019`), `...sqona.jpg` (GT `248 Có Bi - Gio Lâm - Hà Nội`, OCR `248 Phúc Anh Năm Hà Nội`).
  - `B` — nhóm **(1) YOLO miss**: `TOTAL_COST` (`hoadon10.jpg` GT `81000` vs `90,000`, `hoadon11.jpg` `210000`, `hoadon15.jpg` `73600`), `TIMESTAMP` (`hoadon10, 13, 14.jpg`), `ADDRESS` (`hoadon10, 11, 12.jpg`).

---

## Việc 5 & 5b: Script sẵn sàng chạy trên GPU
- [`audit_results/final_v2/run_viec5.py`](run_viec5.py) (đo độ trễ 50 ảnh `val`, warmup 5, `batch=1`, `torch.cuda.synchronize()`).
- [`audit_results/final_v2/run_viec5b.py`](run_viec5b.py) (độ nhạy `conf` 0.35 vs 0.5 trên `val` có nhãn chữ, không đụng `test`).


