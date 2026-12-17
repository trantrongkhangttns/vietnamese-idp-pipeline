# 📋 KIỂM KÊ TOÀN DIỆN CÁC PIPELINE VÀ TRỌNG SỐ (AUDIT INVENTORY)

> **Dự án:** Trích xuất thông tin hóa đơn tiếng Việt (IDP)  
> **Thời điểm kiểm toán:** 10/11/2026  
> **Trạng thái Git:** `master` (Uncommitted working tree / Local untracked)  
> **Môi trường:** Windows 10/11 x64, Python 3.10.x, PyTorch 2.6.0+cu124, GPU NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)

---

## 1. Bảng kiểm kê trọng số mô hình (Weights Inventory & Checksums)

Tất cả các file trọng số trong hệ thống được định danh duy nhất thông qua mã băm SHA256 để đảm bảo tính toàn vẹn:

| Tên file trọng số | Đường dẫn thực tế | Kích thước | Ngày sửa gần nhất | SHA256 Checksum | Vai trò & Kiến trúc |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `best_yolo26.pt` | `weights/best_yolo26.pt` | 5.11 MB | 2026-09-13 16:08:43 | `404183847e789ca0042c15a2646e9482e738a0af3cb998977ea2bbe4f5b9dfe3` | YOLO26 nano (`yolo26n.yaml`), fine-tune 80 epochs trên `dataset/data.yaml` |
| `train-11/best.pt` | `runs/detect/train-11/weights/best.pt` | 5.11 MB | 2026-09-13 16:08:43 | `404183847e789ca0042c15a2646e9482e738a0af3cb998977ea2bbe4f5b9dfe3` | **Trùng khớp 100%** bit-for-bit với `weights/best_yolo26.pt` |
| `train-10/best.pt` | `runs/detect/train-10/weights/best.pt` | 5.11 MB | 2026-09-08 21:31:15 | `049a762a95f9df78f71662b33f425a77e584c0e1c74fc927cd1bcae9efc6f522` | Checkpoint 50 epochs đầu tiên từ `yolo26n.pt` trước khi train tiếp 30 epochs ở `train-11` |
| `best_yolov8.pt` | `weights/best_yolov8.pt` | 5.93 MB | 2026-11-03 10:27:10 | `d9c377a3d0605b15296b30d0bc7f7109e0b3e1a7ca2ce7191751257abc013896` | YOLOv8 nano, chỉ train **5 epochs** (`train_compare_v8`) để lập bảng so sánh |
| `best_yolov10.pt` | `weights/best_yolov10.pt` | 5.45 MB | 2026-11-03 10:29:40 | `928bcf3232dce07b3764f7e4a418b4e136eafc8999fac0e0ad5c08dd4588c2d3` | YOLOv10 nano, chỉ train **5 epochs** (`train_compare_v10`) để lập bảng so sánh |
| `best_yolov11.pt` | `weights/best_yolov11.pt` | 5.19 MB | 2026-11-03 10:31:56 | `8f5a460ed8616e8b04765b5e48306d596d940d4982c603dd575f7fcfee2bc39f` | YOLO11 nano, chỉ train **5 epochs** (`train_compare_v11`) để lập bảng so sánh |
| `vietocr_finetuned.pth` | `weights/vietocr_finetuned.pth` | 144.78 MB | 2026-09-10 19:52:42 | `5349733372e0694a3363bf5b17be9cb5ad701aa0c737c90c92718f700ca3ff2e` | VietOCR Transformer fine-tune trên dữ liệu mẫu hóa đơn (gặp lỗi ảo giác "VM+ QNH") |
| `vgg_transformer.pth` | `%TEMP%/vgg_transformer.pth` (Torch cache) | 137.60 MB | N/A (Pretrained) | Official VietOCR Base Pretrained weights |
| `dbnet_epoch_100.pth` | `work_dirs/dbnet_stage2_mcocr/epoch_100.pth` | 96.70 MB | 2026-09-28 08:49:34 | `ffec84e8a7ff4959696c4cf77f69b99f91d06692049a1f210ca611dc60724b73` | DBNet++ ResNet50-DCNv2 fine-tune Stage 2 trên MC-OCR (100 epochs) |
| `sdmgr_epoch_60.pth` | `work_dirs/sdmgr_mcocr/epoch_60.pth` | 19.65 MB | 2026-10-02 19:09:01 | `66a96e6f6f43d2e34bcca611682d1f152ddcdb295835aadb22ae0ba2fec31364` | SDMG-R KIE model fine-tune trên MC-OCR (60 epochs, 5 classes) |
| `model.safetensors` | `best_model/model.safetensors` | 478.14 MB | 2026-11-03 21:31:06 | `1f27055f35c232b236888d229201275ab8609f2d2948c4f89d4e729f14485c29` | LayoutLMv3-base fine-tune Token Classification trên 8.000 mẫu synthetic hóa đơn |

---

## 2. Kiểm kê cấu hình chi tiết từng Pipeline

### 2.1 Pipeline P1 (V1 - YOLOv8/YOLO26 + VietOCR Heuristic)
- **Script chạy:** `app/pipeline_v1.py`, gọi qua `evaluation/run_system.py v1 A` / `evaluation/run_system.py v1 B`.
- **Detector:** `runs/detect/train-11/weights/best.pt` (thực chất là `best_yolo26.pt`, conf=0.35, axis-aligned crop xyxy có padding ±2px).
- **OCR:** `weights/vietocr_finetuned.pth` (bản fine-tune gốc, tạo ra ảo giác VM+ QNH).
- **Bộ trích xuất:** Logic luật trong `pipeline_v1.py`:
  - `MERGE = {"ADDRESS", "TOTAL_COST"}`: gom các box theo thứ tự tọa độ Y từ trên xuống.
  - `SELLER, TIMESTAMP`: chọn box có điểm tự tin (`conf`) cao nhất của YOLO.
  - Hậu xử lý Regex: `DATE_RE` trích ngày; `re.findall(r'\d+(?:[.,]\d+)*')` chọn số có nhiều chữ số nhất.
- **File kết quả hiện có:** `evaluation/out/v1_A.json` (27/10/2026 16:53), `evaluation/out/v1_B.json` (27/10/2026 17:08).

### 2.2 Pipeline P1' (YOLO26 + VietOCR Base + Heuristics)
- **Nguồn gốc trong báo cáo:** Cột mang tên *"YOLO26 (Pipeline V4)"* trong bảng so sánh sơ khởi.
- **Detector:** `weights/best_yolo26.pt`.
- **OCR:** Base VietOCR (`vgg_transformer`).
- **Bộ trích xuất:** Thuật toán lọc luật Regex tương tự V1 nhưng chuyển sang Base OCR để loại bỏ tiền tố ảo giác "VM+ QNH".

### 2.3 Pipeline P2 (V2 - DBNet++ + VietOCR + SDMG-R Standard)
- **Script chạy:** `app/pipeline.py` (hàm `load_models()`, `process_receipt_array()`), gọi qua `evaluation/run_system.py v2 A` / `evaluation/run_system.py v2 B`.
- **Detector:** MMOCR `dbnetpp` pretrained (`_det_inferencer = MMOCRInferencer(det='dbnetpp')`), phát hiện toàn bộ text polygons, crop bằng `cv2.minAreaRect` + perspective transform.
- **OCR:** `weights/vietocr_finetuned.pth` kết hợp `read_text_with_orientation_fix` (chạy OCR 2 lần: ảnh thường và ảnh xoay 180°, chọn kết quả có `prob` cao hơn).
- **Bộ trích xuất:** MMOCR `KIEInferencer` với `sdmgr_mcocr.py` và weights `work_dirs/sdmgr_mcocr/epoch_60.pth`.
  - Phân loại 5 class: 0: SELLER, 1: ADDRESS, 2: TIMESTAMP, 3: TOTAL_COST, 4: OTHER.
- **File kết quả hiện có:** `evaluation/out/v2_A.json` (27/10/2026 09:45), `evaluation/out/v2_B.json` (27/10/2026 09:12), `evaluation/raw/v2_A.json`, `evaluation/raw/v2_B.json`.

### 2.4 Pipeline P2h (V2 Hybrid - DBNet++ + VietOCR + SDMG-R + Heuristics)
- **Script chạy:** `evaluation/tune_post.py` (chạy hậu xử lý trên raw dump `evaluation/raw/v2_*.json`).
- **Bộ trích xuất:** SDMG-R kết hợp:
  - Red Flag Policy: kiểm tra tính hợp lệ của trường tiền và ngày.
  - Heuristic `resolve_total_cost`: tìm kiếm từ khóa `PAID_KEYWORDS` ("khách trả", "thực thu") và `SUBTOTAL_KEYWORDS` ("tổng cộng") ưu tiên trong `cost_lines` trước khi fallback sang `other_lines`.
  - Heuristic `resolve_timestamp`: vá ngày bị gán sang OTHER.
- **File kết quả hiện có:** `evaluation/out/v2new_A.json` (27/10/2026 15:26), `evaluation/out/v2new_B.json` (27/10/2026 15:26).

### 2.5 Pipeline P3 (V4 - YOLO26 + VietOCR Base + LayoutLMv3)
- **Script chạy:** `predict_v4_pipeline.py`, `evaluate_v4_pipeline.py`.
- **Detector:** `weights/best_yolo26.pt` (hoặc `runs/detect/train-11/weights/best.pt`).
- **OCR:** **VietOCR Base Pretrained** (`USE_FINETUNED_VIETOCR = False`).
- **Bộ trích xuất:** `LayoutLMv3ForTokenClassification` (`best_model/model.safetensors`) phân loại nhãn token (BIO tags: B/I cho SELLER, ADDRESS, TIMESTAMP, TOTAL_COST, O).
- **Hậu xử lý:** `clean_total_cost` (lọc regex, sửa lỗi O/o thành 0, bù số 0 cụt đuôi) và `clean_timestamp` (regex trích ngày chuẩn).
- **File kết quả hiện có:** `evaluation/out/v4_A.json` (04/11/2026 19:16), `evaluation/out/v4_B.json` (04/11/2026 19:16).

---

## 3. Bản đồ truy nguồn số liệu trong báo cáo cũ (Report Figure Traceability)

| Con số trong báo cáo cũ | Mục / Vị trí xuất hiện | File dữ liệu gốc sinh ra con số | Cấu hình thực tế phát hiện được qua kiểm toán |
| :--- | :--- | :--- | :--- |
| **82.3%** TOTAL_COST Tập A | Bảng so sánh V1 | `evaluation/out/v1_A.json` | P1: YOLO26 + VietOCR finetuned (n=141) |
| **81.0%** TIMESTAMP Tập A | Bảng so sánh V1 | `evaluation/out/v1_A.json` | P1: YOLO26 + VietOCR finetuned (n=158) |
| **0.167 / 0.197** CER Tập A | Bảng so sánh V1 | `evaluation/out/v1_A.json` | P1: SELLER CER = 0.167, ADDRESS CER = 0.197 |
| **2.44 s/ảnh** Tốc độ Tập A | Bảng so sánh V1 | `evaluation/out/v1_A.json` | P1: Trung bình cộng thời gian tính từ mẫu thứ 2 |
| **50.0%** TOTAL_COST Tập B | Bảng V1 & Cột "YOLO26" | `evaluation/out/v1_B.json` | P1: 8/16 hóa đơn khớp số tiền (YOLO26 + VietOCR finetuned) |
| **1.19 s/ảnh** Tốc độ Tập B | Cột "YOLO26 (Pipeline V4)" | `evaluation/out/v1_B.json` | **Bị gắn nhãn sai:** Đây là tốc độ của V1 trên Tập B, không phải Pipeline V4 thật |
| **43.8%** TOTAL_COST Tập B | Báo cáo V4 ban đầu | Kết quả ban đầu của `evaluate_v4_pipeline.py` | P3 (V4) trước khi bổ sung hàm regex `clean_total_cost` (7/16 = 43.75%) |
| **71.4%** TIMESTAMP Tập B | Bảng tổng hợp V2 | `evaluation/out/v2_B.json` & `v2new_B.json` | P2/P2h: 10/14 hóa đơn khớp ngày (2 hóa đơn hoadon3, hoadon7 không có GT) |
| **64.3%** TIMESTAMP Tập B | Một mục khác trong V2 | Tính toán từ 9/14 mẫu khớp ngày | Khác biệt 1 mẫu (`hoadon13.jpg` do định dạng dấu gạch ngang) |
| **27.65%** Hoàn hảo | Báo cáo ghi trên Tập B | Phân tích lỗi Tập A (`v1_A.json`) | **Sai lệch nghiêm trọng về tên tập:** $47 / 170 = 27.647\% \approx 27.65\%$ trên **Tập A**, không thể thuộc Tập B (16 ảnh) |
| **~53%** Nới lỏng | Phân tích hoàn hảo nới lỏng | `v1_A.json` với ngưỡng CER $\le 0.1$ | $94 / 170 = 55.29\%$ trên Tập A khi chấp nhận CER $\le 0.1$ cho SELLER và ADDRESS |
| **mAP50 = 85.38%** | Mục đánh giá YOLOv8 | `yolo_v1_evaluation_report.md` | Kết quả `model.val()` của `runs/detect/train-11` trên 173 ảnh val set |
| **AP small = 44.6%** | Mục đánh giá YOLOv8 | `yolo_v1_evaluation_report.md` | Chỉ số COCO AP cho object kích thước nhỏ của `train-11` |
| **5.0 ms/ảnh** | Mục YOLOv8 | `yolo_v1_evaluation_report.md` | Tốc độ batch GPU val mode của `train-11` trên RTX 4050 Laptop |
| **0.05 s/ảnh** | Mục so sánh YOLO vs DBNet | Đo lường unbatched đơn lẻ | Tốc độ single-image inference của YOLO26 (chạy OpenCV + letterbox + CUDA sync) |
| **19.373 box vs 991 box** | So sánh Detector | `compare_yolo_dbnet_detection.py` | Tổng số box DBNet++ thô toàn văn (114 box/ảnh) vs YOLO (5.8 box/ảnh) trên Tập A |
| **3.453 box vs 991 box** | So sánh Detector | `compare_yolo_dbnet_detection.py` | Tổng số box DBNet++ sau khi lọc nhãn KIE 4 trường (20.3 box/ảnh) vs YOLO (5.8 box/ảnh) |
| **F1 = 0.9987, Loss = 0.0003** | Đánh giá LayoutLMv3 | `train_layoutlmv3_v4.py` log | Đo trên tập `val.jsonl` nhân tạo (Synthetic Validation Set), không phải dữ liệu thực tế |
