# Trích xuất thông tin hóa đơn tiếng Việt (Vietnamese IDP Pipeline)

[English](README.md) | Tiếng Việt

Vietnamese Invoice Information Extraction (IDP) is an end-to-end document AI system that extracts four key fields (`SELLER`, `ADDRESS`, `TIMESTAMP`, `TOTAL_COST`) from Vietnamese receipt images. The default production pipeline (**P1'**) combines **YOLO26n** region detection, **Base VietOCR** (`vgg_transformer`) text recognition, and deterministic regex/rule post-processing, achieving **617.34 ms/image** mean latency on an RTX 4050 Laptop GPU (`1.77x` faster than the LayoutLMv3-augmented **P3** branch). On the held-out in-domain MC-OCR test set (`n=174`), P1' reaches **73.0%** `TOTAL_COST` and **77.0%** `TIMESTAMP` accuracy, while out-of-domain evaluation on real-world receipts (**Set B**, `n=16`) reveals a substantial domain shift (**37.5%** `TOTAL_COST`, **42.9%** `TIMESTAMP`) driven primarily by detector missed regions.

---

## Demo & Pipeline tổng quan

<img width="800" height="500" alt="ScreenRecording2026-12-22183402-ezgif com-video-to-gif-converter" src="https://github.com/user-attachments/assets/0b8dd223-93c5-4269-9d26-7bbe1f9d1b9a" />

```text
Image -> YOLO26n -> Crop -> VietOCR -> Rule/LayoutLMv3 -> JSON
```

**Ví dụ JSON output thực tế** (format trả về từ [`app/pipeline_v4.py`](app/pipeline_v4.py) — mỗi trường nhận chuỗi kết quả hoặc `null` nếu không tìm thấy):
```json
{
  "SELLER": "MINIMART ANAN",
  "ADDRESS": "Chợ Sủi Phú Thị Gia Lâm",
  "TIMESTAMP": "11/08/2020",
  "TOTAL_COST": "74,000"
}
```

---

## TL;DR — Kết quả cốt lõi

- **Domain shift rõ rệt giữa `test` (`MC-OCR`) và `Set B` (ảnh chụp thực tế):**
  - Độ chính xác `TOTAL_COST` giảm từ **73.6% $\rightarrow$ 37.5%** ở cấu hình **`d_p3_full`**, và từ **73.0% $\rightarrow$ 37.5%** ở baseline **`a_p1_prime`**.
  - Bằng chứng từ bảng so sánh **4 kiến trúc YOLO** (`v8n`, `v10n`, `v11n`, `v26n`, 80 epochs $\times$ 3 seeds) trên **Set B** cho thấy **cả 4 kiến trúc đều tụt Recall tương tự nhau** (từ `0.869–0.876` trên `test` xuống `0.401–0.456` trên `setB`), khẳng định nguyên nhân chính là lệch phân phối dữ liệu (domain shift) chứ không phải do chọn sai kiến trúc detector.
- **Đóng góp của LayoutLMv3 (`P3` vs `P1'`):** Thêm LayoutLMv3 **không tạo ra khác biệt có ý nghĩa thống kê** (kiểm định ghép cặp McNemar/Wilcoxon, khoảng tin cậy 95% chồng nhau; `p >= 0.24` cho `a vs d`, và `p >= 0.125` — tức `p > 0.12` trên mọi phép so `a/b/c vs d`), nhưng **chậm hơn `1.77x`** (`1092.82 ms` so với `617.34 ms` trên GPU RTX 4050).
- **Nút thắt tốc độ:** `Base VietOCR` chiếm **89.7%–97.3%** tổng thời gian suy luận end-to-end.

---

## Kết quả đánh giá chuẩn hóa

### Bảng 1: So sánh 4 kiến trúc YOLO (80 epochs $\times$ 3 seeds, `conf=0.35`)
*Nguồn: [`audit_results/final_v2/results.csv`](audit_results/final_v2/results.csv) (trung bình $\pm$ độ lệch chuẩn trên 3 seed `0, 1, 2`).*

| Tập | Kiến trúc | Params (M) | Size (MB) | `mAP50` | `mAP50-95` | `recall_aware` | `prec_aware` | Latency median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `test` (n=175) | `YOLOv8n` | 3.01 | 6.23 | 0.8948 ± 0.0054 | 0.6100 ± 0.0037 | 0.8701 ± 0.0015 | 0.8644 ± 0.0099 | 14.45 ± 3.21 |
| `test` (n=175) | `YOLOv10n` | 2.71 | 5.73 | 0.8956 ± 0.0027 | 0.6137 ± 0.0039 | 0.8697 ± 0.0051 | 0.8719 ± 0.0048 | 12.50 ± 0.08 |
| `test` (n=175) | `YOLO11n` | 2.59 | 5.45 | 0.8943 ± 0.0038 | 0.6099 ± 0.0031 | 0.8757 ± 0.0051 | 0.8654 ± 0.0115 | 13.17 ± 0.06 |
| `test` (n=175) | `YOLO26n` | **2.51** | **5.36** | 0.8952 ± 0.0018 | 0.6103 ± 0.0021 | 0.8694 ± 0.0061 | 0.8773 ± 0.0039 | 14.29 ± 0.53 |
| `setB` (n=16) | `YOLOv8n` | 3.01 | 6.23 | N/A | N/A | 0.4008 ± 0.0182 | 0.5463 ± 0.0407 | 13.66 ± 0.79 |
| `setB` (n=16) | `YOLOv10n` | 2.71 | 5.73 | N/A | N/A | 0.4167 ± 0.0119 | 0.5403 ± 0.0168 | 15.18 ± 0.91 |
| `setB` (n=16) | `YOLO11n` | 2.59 | 5.45 | N/A | N/A | 0.4564 ± 0.0182 | 0.5524 ± 0.0517 | 16.09 ± 1.14 |
| `setB` (n=16) | `YOLO26n` | 2.51 | 5.36 | N/A | N/A | 0.4127 ± 0.0364 | 0.5267 ± 0.0284 | 17.27 ± 0.70 |

### Bảng 2: Đánh giá End-to-End & Tách đóng góp LayoutLMv3 (`v2_v26n_s0`, `conf=0.5`, Base VietOCR)
*Nguồn: [`viec3_stats_test.json`](audit_results/final_v2/viec3_stats_test.json), [`viec3_stats_B.json`](audit_results/final_v2/viec3_stats_B.json), [`viec5_latency.json`](audit_results/final_v2/viec5_latency.json).*

| Tập | Cấu hình | `TOTAL_COST` | `TIMESTAMP` | `SELLER CER` | `ADDRESS CER` | Latency GPU mean (ms) |
|---|---|---:|---:|---:|---:|---:|
| `test` (n=174) | `(a) a_p1_prime` (YOLO + luật/regex) | 73.0% [66.0–79.9] | 77.0% [70.2–83.2] | 0.198 [0.148–0.252] | **0.214** [0.168–0.263] | **617.34** *(đo trên val n=50)* |
| `test` (n=174) | `(b) b_lmv3_raw` | **73.6%** [66.7–80.5] | 75.8% [68.9–82.0] | 0.193 [0.143–0.245] | 0.218 [0.172–0.269] | — |
| `test` (n=174) | `(c) c_lmv3_heur` | **73.6%** [66.7–80.5] | 77.0% [70.2–83.2] | 0.193 [0.143–0.245] | 0.218 [0.172–0.269] | — |
| `test` (n=174) | `(d) d_p3_full` (+heur +fallback) | **73.6%** [66.7–80.5] | **78.3%** [72.0–84.5] | **0.192** [0.143–0.244] | 0.218 [0.172–0.268] | 1092.82 *(đo trên val n=50)* |
| `Set B` (n=16) | `(a) a_p1_prime` | **37.5%** [12.5–62.5] | 42.9% [14.3–71.4] | **0.506** [0.256–0.769] | **0.923** [0.827–1.000] | — |
| `Set B` (n=16) | `(d) d_p3_full` | **37.5%** [12.5–62.5] | 42.9% [14.3–71.4] | 0.624 [0.333–0.855] | **0.923** [0.827–1.000] | — |

> **Vì sao Bảng 1 dùng `conf=0.35` còn Bảng 2 dùng `conf=0.5`?**  
> - **Bảng 1 (`conf=0.35`)** dùng ngưỡng mặc định của script đánh giá detection độc lập (`eval_final.py`) để đánh giá khả năng phủ vùng (recall/precision bbox) của các kiến trúc YOLO.  
> - **Bảng 2 (`conf=0.5`)** dùng ngưỡng mặc định của pipeline end-to-end (`predict_v4_pipeline.py`, `demo_app.py`, `app/pipeline_v4.py`) nhằm lọc bớt khung dự đoán nhiễu trước khi cắt ảnh đưa vào VietOCR và LayoutLMv3. *(Độ nhạy ngưỡng trên `val` n=173 xem thêm tại `audit_results/final_v2/viec5b_conf_sensitivity.json`.)*

---

## Nguồn dữ liệu, Kiểm tra rò rỉ & Hạn chế

### Nguồn dữ liệu
- **Bộ dữ liệu chính (`dataset_split/`):** Trích xuất từ **MC-OCR 2021** (`mcocr_raw_data/mcocr_train_df.csv`), chia lại theo nhóm chống rò rỉ (tỷ lệ `70/15/15`, seed `42`): **train 819 ảnh**, **val 176 ảnh** (`173` ảnh có nhãn chữ), **test 175 ảnh** (`174` ảnh có nhãn chữ).
- **Tập kiểm thử thực tế (`Set B`, `evaluation/set_b/`):** **16 ảnh** hóa đơn chụp thực tế ngoài miền phân phối (84 bounding boxes mức dòng/cụm), độc lập hoàn toàn với MC-OCR.
- **Giấy phép bộ dữ liệu MC-OCR 2021:** VNDAG dataset (Xuan-Son Vu et al., RIVF 2021) — *research purposes only* (không phân phối lại dữ liệu gốc trong repo).

### Kiểm tra rò rỉ dữ liệu (Data Leakage Audit)
- **Phạm vi kiểm tra:** Đối chiếu toàn bộ ảnh `train`/`val`/`test` và `Set B` bằng mã băm chính xác **SHA-256** và băm tri giác **dHash 256-bit** (ngưỡng Hamming $\le 10$), đồng thời kiểm tra nguồn dữ liệu của VietOCR fine-tune, SDMG-R, DBNet++ và LayoutLMv3 (`dataset_v4`).
- **Phát hiện & xử lý:** Phát hiện bộ dữ liệu cũ (`dataset/` + `dataset/Hd`) có 14/17 ảnh `Hd` lọt vào `train` YOLO cũ và một số ảnh trùng lặp giữa `train`/`val` MC-OCR. Toàn bộ bộ dữ liệu đã được chia lại thành `dataset_split/` theo từng cụm trùng/gần trùng (`make_split.py`), loại bỏ toàn bộ ảnh trùng với `Set B`.
- **Tình trạng sạch của `Set B`:** **100% sạch (0/16 ảnh trùng lặp)** với bất kỳ tập huấn luyện hay validation nào của YOLO26n, Base VietOCR và LayoutLMv3.

### Hạn chế (Limitations)
1. **Kích thước `Set B` nhỏ (`n=16` ảnh):** Khoảng tin cậy 95% bootstrap rất rộng (ví dụ `TOTAL_COST`: `[12.5%–62.5%]`), không đủ lực thống kê cho các kết luận tinh vi ngoài miền.
2. **Đánh giá end-to-end mới chạy 1 seed (`v2_v26n_s0`):** Chưa lặp lại toàn bộ pipeline E2E trên seed `1` và `2` của YOLO (chỉ kiểm tra đa seed ở bước detection Bảng 1).
3. **Phân phối `train`/`test` cùng nguồn MC-OCR 2021:** Kết quả cao trên `test` (`73.0%–78.3%`) phản ánh hiệu năng trong cùng phân phối (in-domain), chưa đại diện cho hóa đơn chụp thực tế đa dạng ánh sáng/bố cục như `Set B`.
4. **Hàm `clean_total_cost` dùng regex mù ngữ cảnh:** Quy tắc chọn giá trị số lớn nhất trong khoảng `[1.000, 99.999.999]` (kèm bù `'0'` nếu sau dấu phân cách cuối chỉ có 2 chữ số) không phân biệt được ngữ cảnh giữa *Tổng tiền thanh toán*, *Tiền khách đưa* hay *Tiền thối lại* nếu cùng nằm trong vùng gộp.

---

## Cấu trúc thư mục chính
- `demo_app.py` — Giao diện Gradio demo (chọn `P1'` hoặc `P3`, hiển thị bbox, bảng 4 trường, JSON & độ trễ từng bước).
- `demo_examples/` — Ảnh hóa đơn mẫu công khai dùng cho demo.
- `app/` — Backend FastAPI (`main.py`, `pipeline_v4.py`, `pipeline.py` P2 cũ, `pipeline_v1.py`, `database.py`, `models.py`, `policy.py`).
- `predict_v4_pipeline.py`, `predict_v4_vietocr.py` — Script suy luận pipeline V4 gốc.
- `audit_results/final_v2/` — Báo cáo đánh giá cuối, thống kê, hình debug và script ablation (`predict_v4_ablation.py`, `summary.md`, `results.csv`).
- `runs_v2/v2_v26n_s0/weights/best.pt` — Trọng số YOLO26n sử dụng cho `demo_app.py` và `app/pipeline_v4.py`.
- `Dockerfile`, `requirements.txt`, `vietocr_vgg_transformer.yml` — Cấu hình triển khai Docker CPU và cấu hình VietOCR nội bộ.

---

## Cài đặt & Chạy

### 1. Cài đặt môi trường & tải trọng số YOLO26n
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

Tải file trọng số YOLO26n (`best.pt`) và đặt đúng vào `runs_v2/v2_v26n_s0/weights/best.pt`:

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

### 2. Cách 1: Chạy giao diện Demo (Gradio)
> *Lưu ý:* `requirements.txt` đã được gọn hóa cho Docker API nên cần cài thêm `gradio` (và `transformers` nếu chọn chế độ P3):
```powershell
pip install gradio
# Tùy chọn nếu chạy chế độ P3 (LayoutLMv3):
pip install transformers

.\venv\Scripts\python.exe demo_app.py
```
- Truy cập trình duyệt tại: `http://127.0.0.1:7860`
- Hỗ trợ chuyển đổi giữa **P1'** (YOLO26n + Base VietOCR + luật/regex) và **P3** (nạp thêm LayoutLMv3 từ `best_model/` khi chọn).

### 3. Cách 2: Chạy API FastAPI local
```powershell
.\venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```
- Mặc định chạy `app/pipeline_v4.py` ở chế độ `p1_prime` (có thể đổi bằng biến môi trường `PIPELINE_MODE`, `YOLO_WEIGHTS_PATH`, `VIETOCR_CONFIG_PATH`).

### 4. Cách 3: Chạy bằng Docker (CPU)
```bash
docker build -t vietnamese-idp .
docker run --rm -p 8000:8000 vietnamese-idp
```
- *Lưu ý:* Ở lần chạy đầu tiên, container sẽ mất khoảng **~45 giây** để tải trọng số `vgg19_bn` và `vgg_transformer.pth` nếu chưa mount cache vào `/tmp/vgg_transformer.pth` (có thể mount qua `-v /duong/dan/vgg_transformer.pth:/tmp/vgg_transformer.pth`).

### 5. Kiểm tra nhanh API
```bash
curl http://127.0.0.1:8000/health
```
- Kết quả mong đợi: `{"status":"ok","mode":"p1_prime"}`
- Tài liệu Swagger UI: `http://127.0.0.1:8000/docs`
