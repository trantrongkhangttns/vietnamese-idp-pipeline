# Trích xuất thông tin hóa đơn tiếng Việt (Vietnamese IDP Pipeline)

Hệ thống trích xuất 4 trường thông tin trên hóa đơn tiếng Việt (`SELLER`, `ADDRESS`, `TIMESTAMP`, `TOTAL_COST`) sử dụng **YOLO26n**, **Base VietOCR** và tùy chọn **LayoutLMv3** + hậu xử lý. Repo này tập trung vào **đánh giá trung thực trên tập test held-out**, **kiểm tra rò rỉ dữ liệu (leakage audit)** và **đo mức suy giảm khi gặp domain shift**.


<img width="800" height="500" alt="ScreenRecording2026-12-22183402-ezgif com-video-to-gif-converter" src="https://github.com/user-attachments/assets/0b8dd223-93c5-4269-9d26-7bbe1f9d1b9a" />

## Tóm tắt kết quả chính (TL;DR)
- **Độ chính xác tương đương giữa các dòng YOLO:** Trên tập `test` in-domain (`n=175`), YOLOv8n / v10n / v11n / v26n nằm trong cùng biên độ nhiễu seed (~`0.895` mAP@50, `0.610` mAP@50-95). Chọn **YOLO26n** vì nhẹ nhất (`2.51M` params, `5.36 MB`).
- **Rule-based vs. LayoutLMv3:** Thêm LayoutLMv3 + hậu xử lý (`d_p3_full`) chỉ nhỉnh hơn rất ít so với baseline (`a_p1_prime`) trên dữ liệu in-domain (`73.6%` vs `73.0%` `TOTAL_COST`; `78.3%` vs `77.0%` `TIMESTAMP`), nhưng **chậm hơn ~1.77×** (`1,093 ms` vs `617 ms`).
- **Domain shift rõ rệt:** Trên 16 ảnh hóa đơn thực tế độc lập (**Tập B**, out-of-domain), recall của YOLO26n tụt từ **`0.869` → `0.413`**, kéo độ chính xác `TOTAL_COST` từ **`73.6%` → `37.5%`**.
- **Nút thắt tốc độ:** **Base VietOCR** chiếm **89.7% – 97.3%** tổng thời gian suy luận trên GPU.

## Kết quả thực nghiệm

### 1. So sánh mô hình Detection (80 epochs, 3 seeds `[0, 1, 2]`, `conf=0.35`)

| Tập | Model | Params (M) | Size (MB) | mAP@50 | mAP@50-95 | Recall (class-aware) | Precision (class-aware) | Latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `test` (n=175) | `v8n` | 3.01 | 6.23 | 0.8948 ± 0.0054 | 0.6100 ± 0.0037 | 0.8701 ± 0.0015 | 0.8644 ± 0.0099 | 14.45 ± 3.21 |
| `test` (n=175) | `v10n` | 2.71 | 5.73 | 0.8956 ± 0.0027 | 0.6137 ± 0.0039 | 0.8697 ± 0.0051 | 0.8719 ± 0.0048 | 12.50 ± 0.08 |
| `test` (n=175) | `v11n` | 2.59 | 5.45 | 0.8943 ± 0.0038 | 0.6099 ± 0.0031 | 0.8757 ± 0.0051 | 0.8654 ± 0.0115 | 13.17 ± 0.06 |
| `test` (n=175) | **`v26n`** | **2.51** | **5.36** | 0.8952 ± 0.0018 | 0.6103 ± 0.0021 | 0.8694 ± 0.0061 | 0.8773 ± 0.0039 | 14.29 ± 0.53 |
| `setB` (n=16, OOD) | `v8n` | 3.01 | 6.23 | N/A | N/A | 0.4008 ± 0.0182 | 0.5463 ± 0.0407 | 13.66 ± 0.79 |
| `setB` (n=16, OOD) | `v10n` | 2.71 | 5.73 | N/A | N/A | 0.4167 ± 0.0119 | 0.5403 ± 0.0168 | 15.18 ± 0.91 |
| `setB` (n=16, OOD) | `v11n` | 2.59 | 5.45 | N/A | N/A | 0.4564 ± 0.0182 | 0.5524 ± 0.0517 | 16.09 ± 1.14 |
| `setB` (n=16, OOD) | **`v26n`** | **2.51** | **5.36** | N/A | N/A | 0.4127 ± 0.0364 | 0.5267 ± 0.0284 | 17.27 ± 0.70 |

### 2. Hiệu năng End-to-End (`v2_v26n_s0`, `conf=0.5`, Base VietOCR)

| Tập | Cấu hình | `TOTAL_COST` | `TIMESTAMP` | `SELLER` CER ↓ | `ADDRESS` CER ↓ |
|---|---|---:|---:|---:|---:|
| `test` | `a_p1_prime` (YOLO + VietOCR + Rule) | 73.0% [66.0–79.9] | 77.0% [70.2–83.2] | 0.198 [0.148–0.252] | **0.214** [0.168–0.263] |
| `test` | `b_lmv3_raw` (LayoutLMv3 raw) | **73.6%** [66.7–80.5] | 75.8% [68.9–82.0] | 0.193 [0.143–0.245] | 0.218 [0.172–0.269] |
| `test` | `c_lmv3_heur` (LayoutLMv3 + Heuristic) | **73.6%** [66.7–80.5] | 77.0% [70.2–83.2] | 0.193 [0.143–0.245] | 0.218 [0.172–0.269] |
| `test` | `d_p3_full` (Full Pipeline) | **73.6%** [66.7–80.5] | **78.3%** [72.0–84.5] | **0.192** [0.143–0.244] | 0.218 [0.172–0.268] |
| `setB` | `a_p1_prime` | **37.5%** [12.5–62.5] | 42.9% [14.3–71.4] | **0.506** [0.256–0.769] | **0.923** [0.827–1.000] |
| `setB` | `b_lmv3_raw` | 31.2% [12.5–56.2] | 42.9% [14.3–71.4] | 0.692 [0.385–0.923] | 0.931 [0.836–1.000] |
| `setB` | `c_lmv3_heur` | **37.5%** [12.5–62.5] | 42.9% [14.3–71.4] | 0.692 [0.385–0.923] | 0.931 [0.836–1.000] |
| `setB` | `d_p3_full` | **37.5%** [12.5–62.5] | 42.9% [14.3–71.4] | 0.624 [0.333–0.855] | **0.923** [0.827–1.000] |

*Trong ngoặc vuông là khoảng tin cậy bootstrap 95%. Số mẫu: `test` (`TOTAL_COST`: 159, `TIMESTAMP`: 161, `SELLER`/`ADDRESS`: 163); `setB` (`TOTAL_COST`: 16, `TIMESTAMP`: 14, `SELLER`: 13, `ADDRESS`: 7).*

### 3. Độ trễ từng bước (`RTX 4050 Laptop GPU`, `batch=1`, `n=50` ảnh `val`)

| Bước | `a_p1_prime` (mean / median / p95 ms) | `d_p3_full` (mean / median / p95 ms) |
|---|---:|---:|
| YOLO Detection | 16.57 / 12.81 / 35.20 | 21.55 / 21.70 / 34.07 |
| **Base VietOCR** | **600.72 / 581.62 / 983.33** | **980.40 / 992.20 / 1676.34** |
| LayoutLMv3 | — | 90.80 / 91.28 / 125.47 |
| Hậu xử lý | 0.05 / 0.05 / 0.05 | 0.07 / 0.06 / 0.12 |
| **End-to-End** | **617.34 / 595.81 / 1000.61** | **1092.82 / 1100.17 / 1805.16** |

## Phân tích lỗi & Domain Shift
- **In-domain (`test`):**
  - **OCR đọc sai (`2_OCR_wrong`)** chiếm **67%** lỗi `ADDRESS` (`22/33`) và **44–45%** lỗi `TOTAL_COST` (`19/43`, `19/42`), ví dụ `222.000` → `22.000`.
  - **YOLO bỏ sót vùng (`1_YOLO_miss`)** chiếm **54–57%** lỗi `TIMESTAMP` (`20/37`, `20/35`).
  - Lỗi trích xuất/chuẩn hóa chỉ chiếm `0–19%`.
- **Out-of-domain (`setB`):**
  - **`1_YOLO_miss` là nguyên nhân chính ở cả 3 trường:** `TOTAL_COST` **7/10 (70%)**, `TIMESTAMP` **7/8 (88%)**, `ADDRESS` **4/7 (57%)**.
  - Kiểm tra đối chứng trên tập `dataset/Hd` cũ cho thấy YOLO26 đạt Recall `70.6%` ở 14 ảnh lọt vào `train` nhưng tụt còn `35.7%` ở 3 ảnh chưa thấy ở `val` — xác nhận nguyên nhân do **domain shift**, không phải kiến trúc.

## Cấu trúc thư mục chính
- `demo_app.py` — Giao diện Gradio demo (chọn `P1'` hoặc `P3`, hiển thị bbox, bảng 4 trường, JSON & độ trễ từng bước).
- `demo_examples/` — 4 ảnh hóa đơn mẫu dùng cho demo.
- `app/` — Backend FastAPI và các module pipeline (`pipeline.py`, `pipeline_v1.py`, `main.py`).
- `predict_v4_pipeline.py`, `predict_v4_vietocr.py` — Script suy luận pipeline V4.
- `audit_results/final_v2/` — Báo cáo đánh giá, thống kê, hình debug và script ablation (`predict_v4_ablation.py`, `summary.md`).
- `runs_v2/v2_v26n_s0/weights/best.pt` — Trọng số YOLO26n sử dụng cho `demo_app.py` *(không commit lên Git do dung lượng; cần tải/đặt đúng đường dẫn khi chạy local)*.
- `dockerfile`, `requirements.txt`, `expense_system.db` — Cấu hình triển khai và CSDL.

## Cài đặt
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
