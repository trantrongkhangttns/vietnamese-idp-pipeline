# PROJECT_MAP — Bản đồ cấu trúc & nguồn gốc số liệu (`Vietnamese_IDP_Pipeline`)

> Tài liệu ánh xạ toàn bộ file/thư mục chính, luồng xử lý của `P1'` (và khác biệt với `P3`), cùng nguồn gốc từng con số trong báo cáo. Mọi đường dẫn và số dòng đều đối chiếu trực tiếp từ mã nguồn hiện hành.

---

## 1. Bảng ánh xạ File & Thư mục

| File / Thư mục | Mục đích | Đầu vào | Đầu ra | Liên quan | Trạng thái |
|---|---|---|---|---|---|
| `demo_app.py` | Giao diện web Gradio quay demo (`P1'` / `P3`, lazy-load LayoutLMv3) | Ảnh tải lên hoặc `demo_examples/*.jpg`, `runs_v2/v2_v26n_s0/weights/best.pt`, `best_model/` | Ảnh vẽ bbox 4 màu, bảng 4 trường, JSON, bảng ms | `P1'`, `P3`, Demo | **Đang dùng chính** |
| `demo_examples/` | 4 ảnh mẫu cho Gradio Examples (2 đúng, 1 sai `test`, 1 sai `set_b`) | Sao chép từ `dataset_split/images/test/` và `evaluation/set_b/` | 4 file `.jpg` | Demo | **Đang dùng chính** |
| `predict_v4_pipeline.py` | Bản suy luận V4 gốc (YOLO + Base VietOCR + LayoutLMv3 + heuristics + fallback) | Đường dẫn ảnh, `weights/best_yolo26.pt` (cũ), `best_model/` | Dict 4 trường + ảnh `result_v4_pipeline.jpg` | `P3` | Bản gốc (đã tách bản ablation trong `final_v2`) |
| `predict_v4_vietocr.py` | Thử nghiệm V4 dùng OpenCV Morphology + `vietocr_finetuned.pth` + LayoutLMv3 | Ảnh hóa đơn, `weights/vietocr_finetuned.pth`, `layoutlmv3_v4_best_model/` | Dict 4 trường + `result_v4_vietocr.jpg` | `P3` (thử nghiệm) | **Giai đoạn đầu / lỗi thời** |
| `app/main.py` | Backend FastAPI quản lý chuyến công tác & trích xuất hóa đơn | Ảnh upload, SQLite `expense_system.db`, gọi `app/pipeline.py` | REST JSON, lưu DB & `uploads/` | `P2`, Backend | Backend (dùng P2) |
| `app/pipeline.py` | Pipeline P2 (DBNet++ pretrained + `vietocr_finetuned.pth` + SDMG-R `epoch_60.pth`) | Ảnh `np.ndarray`, trọng số trong `work_dirs/sdmgr_mcocr/` & `weights/` | Dict 4 trường + `_LAST_RAW` | `P2` | **Đối chứng cũ (P2)** |
| `app/pipeline_v1.py` | Pipeline V1 cũ (YOLOv8/YOLO26 cũ `conf=0.35` + Base VietOCR + regex) | Ảnh `np.ndarray`, `weights/best_yolo26.pt` | Dict 4 trường | `P1` (tiền thân `P1'`) | **Giai đoạn đầu** |
| `app/database.py`, `models.py`, `policy.py`, `postprocess_v2.py`, `utils.py` | ORM SQLite, kiểm tra chính sách chi phí, tiện ích phụ cho FastAPI | Dữ liệu DB & JSON hóa đơn | Bản ghi DB / kiểm tra policy | Backend | Phụ trợ Backend (`policy.py`, `postprocess_v2.py` không thuộc luồng `P1'`/`P3`) |
| `dockerfile`, `requirements.txt`, `expense_system.db` | Đóng gói FastAPI (`python:3.10-slim`), danh sách thư viện, file SQLite | Code `app/`, `weights/` | Container FastAPI cổng 8000 | Backend / Triển khai | Hiện hành |
| `evaluation/common.py` | Hàm chuẩn hóa & nạp nhãn chữ `load_gt_A`, `load_gt_B`, `parse_date`, `money_set`, `cer` | `mcocr_raw_data/mcocr_train_df.csv`, `evaluation/set_b.csv` | Dict GT 4 trường | Đánh giá | **Đang dùng (chuẩn chấm)** |
| `evaluation/run_system.py`, `score_all.py` | Chạy và chấm điểm V1/V2/V4 cũ trên Tập A (`dataset/images/val`) và Tập B | Ảnh Tập A/B, `evaluation/out/*.json` | `evaluation/out/`, `evaluation/raw/v2_{A,B}.json` | `P1`, `P2`, Đánh giá | **Giai đoạn đầu** (riêng `raw/v2_B.json` dùng lại ở Việc 4) |
| `evaluation/set_b/`, `set_b.csv`, `set_b_bbox_labels/` | 16 ảnh hóa đơn thực tế ngoài miền, GT chữ và 16 file GT bbox (84 boxes) | Ảnh chụp thực tế & gán nhãn thủ công | GT chuẩn Tập B | Dữ liệu, Đánh giá | **Đang dùng chính** |
| `audit_results/final_v2/` | Toàn bộ nghiên cứu cuối: script ablation, benchmark độ trễ/nhạy, lỗi, `results.csv`, `summary.md` | `dataset_split/`, `evaluation/set_b*`, `runs_v2/`, `evaluation/raw/v2_B.json` | JSON/CSV/PNG báo cáo cuối | `P1'`, `P2`, `P3`, Đánh giá | **Kết quả cuối cùng** |
| `audit_results/bbox_study/` & `bbox_study_v2/` | Nghiên cứu bbox giai đoạn 1–2, điều tra sai lệch `dataset/Hd` vs `set_b` và rò rỉ dữ liệu | `dataset/Hd`, `dataset/images/val`, `v2_A.json`, `v2_B.json` | `summary.md`, `leakage_audit_d1.json`, `gt_examples.png` | Đánh giá (lịch sử) | **Giai đoạn trước** |
| `audit_results/*.py` (cấp 1) | Các script kiểm tra ad-hoc giai đoạn trước (`a1_inventory.py`, `c0_leakage_check.py`, `p1_base_*.json`...) | Dữ liệu & log cũ | JSON/CSV trung gian | Đánh giá (lịch sử) | **Giai đoạn trước** |
| `dataset_split/` | Bộ MC-OCR chia lại chống rò rỉ (SHA-256 + dHash): train 819, val 176, test 175 | `dataset/`, `evaluation/set_b/` | `images/`, `labels/`, `split_manifest.csv`, `test_manifest.sha256` | Dữ liệu | **Đang dùng chính** |
| `dataset/` | Bộ dữ liệu train/val gốc cũ (có trùng lặp và lẫn `dataset/Hd`) | MC-OCR + `dataset/Hd` | Ảnh & nhãn YOLO cũ | Dữ liệu | **Giai đoạn đầu (đã thay bởi `dataset_split/`)** |
| `dataset_v2/`, `dataset_v3/`, `dataset_v4/`, `dataset_v4_mixed/` | Dữ liệu KIE/synthetics tạo cho SDMG-R và LayoutLMv3 (`dataset_v4/hf_data/`) | Corpora `dataset_v3/corpora/`, MC-OCR | Ảnh giả lập & JSONL huấn luyện LayoutLMv3 | Dữ liệu (`P2`, `P3`) | Huấn luyện cũ (`dataset_v4` dùng train `best_model/`) |
| `notebooks/` (`01`..`05`) | 5 notebook khám phá MC-OCR, crop VietOCR, đo baseline, fine-tune VietOCR, test pipeline | `mcocr_raw_data/`, `dataset/` | Crop ảnh, checkpoint cũ | Dữ liệu, Thử nghiệm | **Giai đoạn đầu** |
| `_archive/make_split.py` | Chia lại `dataset/` → `dataset_split/` (70/15/15, loại trùng Tập B, gom nhóm SHA-256 + dHash) | `dataset/`, `evaluation/set_b/` | `dataset_split/` | Dữ liệu | Đã lưu trữ (đã chạy xong) |
| `_archive/train_fair.py` | Huấn luyện công bằng 4 kiến trúc (`v8n, v10n, v11n, v26n`) × 3 seed × 80 epochs | `dataset_split/data.yaml` | `runs_v2/v2_{tag}_s{0,1,2}/` | `P1'`, Huấn luyện | Đã lưu trữ (đã chạy xong) |
| `_archive/eval_final.py` | Đánh giá 12 model `runs_v2/` trên `val`, `test`, `setB` (bảo vệ bằng `test_eval_done.flag`) | `runs_v2/`, `dataset_split/`, `evaluation/set_b*` | `results.csv` (đã chuyển vào `audit_results/final_v2/results.csv`) | Đánh giá | Đã lưu trữ (đã chạy xong) |
| `_archive/train_layoutlmv3_v4.py`, `train_layoutlmv3_v4_mixed.py` | Huấn luyện `LayoutLMv3ForTokenClassification` trên Colab (`max_steps=5000`, `lr=3e-5`, `fp16`) | `dataset_v4/hf_data/` (hoặc mixed) | `best_model/` | `P3` | Đã lưu trữ |
| `_archive/generate_synthetic_data_v4.py`, `generate_synthetic_data.py`, `prepare_*.py`, `extract_corpora.py` | Sinh ảnh hóa đơn giả lập & chuyển sang định dạng HuggingFace JSONL | `dataset_v3/corpora/` | `dataset_v4/`, `hf_data/*.jsonl` | `P3`, Dữ liệu | Đã lưu trữ |
| `_archive/predict_v3.py`, `check_*.py`, `compare_*.py`, `evaluate_*.py`, `train_yolo_comparison.py`, `danh_gia_16_mau.py` | Các script thử nghiệm V3 (Tesseract + LayoutLMv3), đối chứng YOLO 5 epoch, kiểm tra nhãn cũ | `dataset/`, `evaluation/` | Console / báo cáo cũ | Đánh giá cũ | **Giai đoạn đầu / lỗi thời** (đã lưu trữ) |

---

## 2. Luồng một ảnh qua `P1'` (và khác biệt với `P3`)

Luồng chuẩn của `P1'` hiện hành được thực thi thống nhất trong **`demo_app.py`** và **`audit_results/final_v2/predict_v4_ablation.py`** (sử dụng detector `runs_v2/v2_v26n_s0/weights/best.pt` và **Base VietOCR `vgg_transformer`**):

1. **Đọc & chuẩn bị ảnh đầu vào:**
   - **Hàm:** `run_demo_inference(img_input, mode_choice, conf_thresh)` (`demo_app.py`, dòng `108–120`) hoặc `extract_frontend_and_lm_raw(img_path, conf=0.5)` (`audit_results/final_v2/predict_v4_ablation.py`, dòng `187–201`).
   - **Đầu vào:** Đường dẫn ảnh hoặc mảng RGB từ Gradio. **Đầu ra:** `pil_img` (RGB), `img_cv` (BGR), kích thước `(h, w)`.
2. **Phát hiện vùng thực thể bằng YOLO26n:**
   - **Hàm / lệnh:** `yolo_model(img_cv, conf=..., verbose=False)[0]` (`demo_app.py` dòng `129–140`; `predict_v4_ablation.py` dòng `202–213`).
   - **Đầu vào:** `img_cv`, ngưỡng `conf` (mặc định `0.5`).
   - **Đầu ra:** Danh sách `raw_boxes` gồm `{"box": [x1, y1, x2, y2], "cls": cls_id, "conf": conf_val}` đã nới padding `+2px` và sắp xếp từ trên xuống dưới, trái sang phải (`key=lambda b: (b["box"][1], b["box"][0])`).
3. **Cắt vùng ảnh (`crop`) & nhận dạng chữ bằng Base VietOCR:**
   - **Hàm / lệnh:** vòng lặp cắt `img_cv[b[1]:b[3], b[0]:b[2]]` (bỏ qua nếu cạnh `< 5px`) → `vietocr.predict(pil_crop).strip()` (`demo_app.py` dòng `146–154`; `predict_v4_ablation.py` dòng `217–223`).
   - **Đầu vào:** từng vùng cắt `pil_crop` (RGB). **Đầu ra:** chuỗi tiếng Việt `text`.
4. **Gom khung theo 4 lớp YOLO (`yolo_found`):**
   - **Đoạn xử lý:** ánh xạ `cls_id` qua `CLASS_NAMES = {0: "SELLER", 1: "ADDRESS", 2: "TIMESTAMP", 3: "TOTAL_COST"}` và lưu tuple `(y1, conf, text)` vào `yolo_found[cname]` (`demo_app.py` dòng `155–157`; `predict_v4_ablation.py` dòng `224–226`).
   - **Đầu vào:** `(b[1], item["conf"], text)`. **Đầu ra:** dict `yolo_found` theo 4 lớp.
5. **Tổng hợp theo luật & Regex chuẩn hóa (`postprocess_p1_prime`):**
   - **Hàm:** `postprocess_p1_prime(yolo_found)` (`audit_results/final_v2/predict_v4_ablation.py`, dòng `93–111`), được gọi từ `demo_app.py` (dòng `213`) và `run_viec3_ablation.py`.
   - **Xử lý chọn/gộp:**
     - `ADDRESS`, `TOTAL_COST` (`MERGE`): sắp xếp theo `(y1, conf, text)` rồi nối bằng `" "` (dòng `101–102`).
     - `SELLER`, `TIMESTAMP`: chọn phần tử có `conf` (`x[1]`) cao nhất (dòng `103–104`).
   - **Chuẩn hóa `TOTAL_COST`:** gọi `clean_total_cost(...)` (`predict_v4_ablation.py`, dòng `71–83`) — đổi `O/o → 0`, bắt số tiền bằng regex, bù thêm `'0'` nếu sau dấu phân cách cuối chỉ có 2 chữ số, lọc khoảng `[1.000, 99.999.999]`, lấy số lớn nhất.
   - **Chuẩn hóa `TIMESTAMP`:** tìm khớp `DATE_RE` (`predict_v4_ablation.py`, dòng `42–45`, `108–110`).
6. **Xuất JSON & vẽ minh họa (trên Demo):**
   - **Đoạn xử lý:** `draw_annotations(pil_img, raw_boxes)` và đóng gói `clean_json` 4 trường (`demo_app.py`, dòng `92–105`, `218–228`).

### Điểm dùng chung và khác biệt giữa `P1'` và `P3`
- **Dùng chung hoàn toàn:** Bước 1–4 (`YOLO26n` + cắt vùng + `Base VietOCR` + tạo `yolo_found`), cùng 2 hàm chuẩn hóa `clean_total_cost` và `DATE_RE` / `clean_timestamp`.
- **Khác biệt ở bước 5:**
  - **`P1'`:** Không tách từ, không gọi `LayoutLMv3`, đi thẳng từ `yolo_found` vào `postprocess_p1_prime`.
  - **`P3`:** Tách mỗi box OCR thành các từ đơn với tọa độ chuẩn hóa `[0..1000]` (`demo_app.py` dòng `158–170`; `predict_v4_ablation.py` dòng `228–244`) → chạy `LayoutLMv3ForTokenClassification` lấy nhãn BIO cho từng `word_idx` (`demo_app.py` dòng `177–206`; `predict_v4_ablation.py` dòng `250–281`) → đi qua `postprocess_layoutlmv3(..., use_heuristics=True, use_yolo_fallback=True)` (`predict_v4_ablation.py` dòng `114–184`) để chuẩn hóa và fallback về `yolo_found` khi cần.
- *(Ghi chú: `app/pipeline_v1.py` hàm `process_receipt_v1` dòng `25–70` là phiên bản V1 cũ có logic tương tự `P1'`, nhưng nạp `weights/best_yolo26.pt` cũ và dùng `conf=0.35`.)*

---

## 3. Mỗi con số trong báo cáo đến từ đâu

| Nhóm số liệu | Các con số chính | File kết quả lưu trữ | Script tạo ra |
|---|---|---|---|
| **Phân bố nhãn chữ `val` / `test`** | `val`: 173/176, `test`: 174/175 ảnh có nhãn chữ | `audit_results/final_v2/summary.md` (Việc 1) | `audit_results/final_v2/check_text_labels.py` |
| **So sánh 4 YOLO × 3 seeds** | `mAP50` test: `0.8943–0.8956` (`v26n`: `0.8952 ± 0.0018`, `2.51M` params, `5.36 MB`, median `14.29 ms`; `setB` recall `0.4127 ± 0.0364`) | `audit_results/final_v2/results.csv` | `_archive/eval_final.py` (chạy trên GPU của máy host, `conf=0.35`) |
| **Tách đóng góp LayoutLMv3 (`test`, n=174)** | `P1'` vs `P3`: `TOTAL_COST` **73.0%** vs **73.6%**, `TIMESTAMP` **77.0%** vs **78.3%**, `SELLER CER` `0.198` vs `0.192`, `ADDR CER` `0.214` vs `0.218`; `p ≥ 0.13`; fallback kích hoạt `15.5%`, đổi `6.9%` | `audit_results/final_v2/viec3_stats_test.json`, `viec3_test_per_image.csv`, `preds/test_*.json` | `audit_results/final_v2/run_viec3_ablation.py --split test` (`conf=0.5`) |
| **Tách đóng góp LayoutLMv3 (`set_b`, n=16)** | `P1'` vs `P3`: `TOTAL_COST` **37.5%** vs **37.5%**, `TIMESTAMP` **42.9%** vs **42.9%**, `SELLER CER` `0.506` vs `0.624`, `ADDR CER` `0.923` vs `0.923`; fallback kích hoạt `31.2%`, đổi `12.5%` | `audit_results/final_v2/viec3_stats_B.json`, `viec3_B_per_image.csv`, `preds/B_*.json` | `audit_results/final_v2/run_viec3_ablation.py --split B` (`conf=0.5`) |
| **Bbox YOLO26 vs DBNet++ trên Tập B (n=16, 84 GT)** | YOLO Pure IoU@0.5: **0.405** (aware), **0.440** (agnostic); DBNet++ Pure: `0.083` (Raw) / `0.036` (KIE); DBNet++ Merged-IoU: **81.0%** (Raw) / **36.9%** (KIE); P2 đúng `10/14` TIMESTAMP | `audit_results/final_v2/setB_bbox_comparison.csv`, `viec4_bbox_summary.md`, `figures/setB_bbox_debug.png` | `audit_results/final_v2/run_bbox_comparison.py`, `check_viec4_deep.py`, `redraw_setb_debug.py` |
| **Độ trễ GPU RTX 4050 (n=50 `val`, `batch=1`)** | `P1'`: mean **617.34 ms** (median `595.81`, P95 `1000.61`, VietOCR `97.3%`); `P3`: mean **1092.82 ms** (median `1100.17`, P95 `1805.16`, VietOCR `89.7%`) | `audit_results/final_v2/viec5_latency.json`, `viec5_latency.csv` | `audit_results/final_v2/run_viec5.py` (chạy trên GPU host) |
| **Độ nhạy ngưỡng `conf` trên `val` (n=173)** | `P1'` (`0.35` vs `0.50`): `TOTAL` `77.78%` vs `77.78%`, `TS` `84.34%` vs `83.13%`, `ADDR CER` `0.2158` vs `0.2236` | `audit_results/final_v2/viec5b_conf_sensitivity.json`, `viec5b_conf_sensitivity.csv` | `audit_results/final_v2/run_viec5b.py` (chạy trên GPU host) |
| **Phân tích nguồn lỗi (`test` & `B`, `conf=0.5`)** | `test`: `TOTAL` OCR sai **44–45%**, `TS` YOLO miss **54–57%**, `ADDR` OCR sai **67%**; `B`: YOLO miss **70% / 88% / 57%** | `audit_results/final_v2/viec6_error_summary.json`, `viec6_error_analysis.csv` | `audit_results/final_v2/run_viec6_error_analysis.py` |
| **Kiểm toán rò rỉ dữ liệu cũ (Tập A & `dataset/Hd`)** | 14/17 ảnh `dataset/Hd` rò rỉ vào train YOLO cũ; 6 ảnh Tập A trùng train (gây lệch +0.44%) | `audit_results/bbox_study_v2/leakage_audit_d1.json`, `summary_d1_d2.md` | `audit_results/c0_leakage_check.py`, `bbox_study_v2/check_d1_leakage.py`, `eval_d2_dual.py` |
