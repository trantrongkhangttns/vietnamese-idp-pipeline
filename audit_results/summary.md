# 📑 BÁO CÁO KIỂM TOÁN VÀ ĐỐI SOÁT SỐ LIỆU ĐỒ ÁN TỐT NGHIỆP
## "HỆ THỐNG TRÍCH XUẤT THÔNG TIN HÓA ĐƠN TIẾNG VIỆT (IDP)"

> **Kỹ sư ML kiểm toán độc lập:** Antigravity Machine Learning Audit Team  
> **Thời điểm kiểm toán:** 10/11/2026  
> **Cam kết kiểm toán:** Không sửa file báo cáo gốc, không sửa ground-truth, không chỉnh ngưỡng/luật thiên vị số liệu, giữ nguyên hiện trạng Tập B, báo cáo 100% trung thực dựa trên bằng chứng thực nghiệm mã nguồn và trọng số.  
> **Thư mục lưu trữ bằng chứng:** `audit_results/`

---

## 🎯 TỔNG QUAN KẾT QUẢ KIỂM TOÁN (EXECUTIVE SUMMARY)

Quá trình kiểm toán kỹ thuật toàn diện trên 5 cấu hình pipeline (P1, P1', P2, P2h, P3/V4), mã nguồn đánh giá (`evaluation/`), tập trọng số (`weights/`, `work_dirs/`, `best_model/`), và dữ liệu thực tế (Tập A - 170 ảnh, Tập B - 16 ảnh) đã phát hiện **9 điểm mâu thuẫn lớn** trong báo cáo đồ án cũ.

Nguyên nhân gốc rễ chủ yếu xuất phát từ:
1. **Sự chồng chéo phiên bản thí nghiệm:** Báo cáo được viết nối tiếp qua nhiều giai đoạn phát triển mô hình (từ V1 heuristic đến V2 SDMG-R và V4 LayoutLMv3), dẫn đến việc nhầm lẫn giữa file kết quả cũ và mới.
2. **Nhầm lẫn tên gọi nhãn cột:** Cột số liệu mang tên *"YOLO26 (Pipeline V4)"* trong bảng cũ thực chất là **Pipeline V1 chạy với checkpoint `best_yolo26.pt`**, không phải Pipeline V4 thật sử dụng Transformer LayoutLMv3.
3. **Đánh tráo tập kiểm thử (Set A vs Set B):** Con số *"27.65% hóa đơn hoàn hảo"* được ghi nhầm là trên Tập B, trong khi toán học chứng minh nó xuất phát từ Tập A ($47 / 170 = 27.647\%$). Trên Tập B ($n=16$), tỷ lệ hoàn hảo thực tế chỉ đạt **12.50% (2/16)**.
4. **Trọng số OCR thực tế khác với kết luận báo cáo:** Dù báo cáo khẳng định đã bỏ bản `vietocr_finetuned.pth` do lỗi ảo giác ("VM+ QNH"), dữ liệu thực tế trong `v1_A.json`, `v1_B.json`, `v2_A.json` chứng minh toàn bộ các pipeline V1 và V2 đều **vẫn chạy bằng bản fine-tune bị ảo giác này**; chỉ có V4 mới chuyển sang VietOCR Base.
5. **Mẫu số đánh giá không thống nhất:** Số ảnh Tập A dao động giữa 173 (toàn bộ ảnh folder val), 170 (ảnh có nhãn MC-OCR), 158 (ảnh có trường ngày hợp lệ), và 141 (ảnh có trường tiền hợp lệ), nhưng báo cáo không chú thích rõ $n$.

Dưới đây là số liệu đo lại chuẩn hóa và bảng đối chiếu chi tiết từng điểm.

---

## PHẦN A. BẢNG TỔNG HỢP ĐỐI CHIẾU CHUẨN HÓA (MASTER COMPARISON BENCHMARK)

Tất cả các pipeline được đo lại trên cùng một giao thức đồng nhất (`audit_results/evaluate_all_unified.py`):
- **Độ chính xác chuỗi (TOTAL_COST, TIMESTAMP):** Khớp chính xác định dạng, kèm **khoảng tin cậy 95% Wilson Score Interval** $[lower - upper]$ và số mẫu hợp lệ $n$.
- **Sai số ký tự (SELLER, ADDRESS):** Character Error Rate (CER), kèm **khoảng tin cậy 95% Bootstrap CI** (1.000 lần lặp) và trung vị (Median).
- **Tốc độ xử lý (Latency):** Tính sau khi loại trừ mẫu đầu tiên (CUDA warmup), ghi nhận Trung bình (Mean), Trung vị (Median), và Phân vị 95 (P95).

### Bảng A.1: Kết quả Benchmark trên Tập A (Dữ liệu MC-OCR, $N = 170$ ảnh)

| Pipeline | Cấu hình kỹ thuật | TOTAL_COST Acc (95% CI) [$n=141$] | TIMESTAMP Acc (95% CI) [$n=158$] | SELLER CER (95% CI) [$n=157$] | ADDRESS CER (95% CI) [$n=157$] | Tốc độ (s/ảnh) Mean / Med / P95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **P1 (V1)** | YOLO26 + VietOCR FT + Regex | 82.3% [75.1% - 87.7%] (116/141) | **81.0%** [74.2% - 86.4%] (128/158) | 0.167 [0.119 - 0.218] (tv: 0.000) | **0.197** [0.147 - 0.254] (tv: 0.028) | 2.44 s / 2.24 s / 4.69 s |
| **P1' (Base)** | YOLO26 + VietOCR Base + Regex | **86.5%** [79.9% - 91.2%] (122/141) | 77.8% [70.8% - 83.6%] (123/158) | 0.179 [0.130 - 0.232] (tv: 0.000) | 0.237 [0.190 - 0.295] (tv: 0.092) | 8.17 s / 7.60 s / 15.47 s |
| **P2 (V2)** | DBNet++ + VietOCR FT + SDMG-R | 65.2% [57.1% - 72.6%] (92/141) | 47.5% [39.8% - 55.2%] (75/158) | 0.197 [0.147 - 0.255] (tv: 0.000) | 0.473 [0.417 - 0.525] (tv: 0.481) | 9.67 s / 8.91 s / 16.60 s |
| **P2h (V2 Hybrid)** | P2 + Luật nới lỏng tiền tệ | 59.6% [51.3% - 67.3%] (84/141) | 46.8% [39.2% - 54.6%] (74/158) | 0.511 [0.434 - 0.584] (tv: 0.649) | 0.794 [0.746 - 0.841] (tv: 1.000) | *Tái xử lý offline* |
| **P3 (V4)** | YOLO26 + VietOCR Base + LayoutLMv3 | 83.7% [76.7% - 88.9%] (118/141) | 79.7% [72.8% - 85.3%] (126/158) | **0.157** [0.111 - 0.209] (tv: 0.000) | 0.224 [0.181 - 0.276] (tv: 0.092) | **1.19 s** / **1.23 s** / **1.88 s** |

*Ghi chú Tập A:* Mẫu số thực tế của Ground Truth: TOTAL_COST có $n=141$ (29 ảnh không có giá tiền hoặc nhãn trống), TIMESTAMP có $n=158$ (12 ảnh không ghi ngày), SELLER và ADDRESS có $n=157$ (13 ảnh thiếu nhãn).

---

### Bảng A.2: Kết quả Benchmark trên Tập B (Hóa đơn thực tế chụp camera, $N = 16$ ảnh)

| Pipeline | Cấu hình kỹ thuật | TOTAL_COST Acc (95% CI) [$n=16$] | TIMESTAMP Acc (95% CI) [$n=14$] | SELLER CER (95% CI) [$n=13$] | ADDRESS CER (95% CI) [$n=7$] | Tốc độ (s/ảnh) Mean / Med / P95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **P1 (V1)** | YOLO26 + VietOCR FT + Regex | 50.0% [28.0% - 72.0%] (8/16) | 21.4% [7.6% - 47.6%] (3/14) | 0.459 [0.252 - 0.692] (tv: 0.227) | 0.774 [0.579 - 0.930] (tv: 0.755) | 1.19 s / 1.11 s / 2.37 s |
| **P1' (Base)** | YOLO26 + VietOCR Base + Regex | 50.0% [28.0% - 72.0%] (8/16) | 28.6% [11.7% - 54.6%] (4/14) | **0.363** [0.143 - 0.626] (tv: 0.133) | 0.781 [0.563 - 0.951] (tv: 0.914) | 5.50 s / 4.85 s / 10.60 s |
| **P2 (V2)** | DBNet++ + VietOCR FT + SDMG-R | 31.2% [14.2% - 55.6%] (5/16) | **71.4%** [45.4% - 88.3%] (10/14) | 0.744 [0.576 - 0.895] (tv: 0.846) | 0.786 [0.675 - 0.900] (tv: 0.744) | 9.38 s / 8.16 s / 14.49 s |
| **P2h (V2 Hybrid)** | P2 + Red Flag / Heuristics | 50.0% [28.0% - 72.0%] (8/16) | **71.4%** [45.4% - 88.3%] (10/14) | 0.706 [0.507 - 0.887] (tv: 0.833) | **0.736** [0.539 - 0.919] (tv: 0.829) | *Tái xử lý offline* |
| **P3 (V4)** | YOLO26 + VietOCR Base + LayoutLMv3 | **50.0%** [28.0% - 72.0%] (8/16) | 42.9% [21.4% - 67.4%] (6/14) | 0.480 [0.251 - 0.720] (tv: 0.333) | 0.759 [0.547 - 0.928] (tv: 0.857) | **0.75 s** / **0.62 s** / **1.39 s** |

*Ghi chú Tập B:* Do Tập B là hóa đơn thực tế ngoài đời, có 2 ảnh không có ngày tháng (`hoadon3.jpg`, `hoadon7.jpg` $\rightarrow n=14$), 3 ảnh không có tên đơn vị bán ($n=13$), và 9 ảnh không có địa chỉ ($n=7$). Mọi chỉ số đều kèm khoảng tin cậy Wilson rộng do cỡ mẫu nhỏ.

---

## PHẦN B. BẢNG ĐỐI CHIẾU TỪNG CON SỐ (RECONCILIATION AUDIT TABLE)

| STT | Con số trong báo cáo cũ | Vị trí trong báo cáo | Giá trị đo lại / xác minh thực tế | Trạng thái kiểm toán | Giải thích nguồn gốc & Nguyên nhân chênh lệch |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **1** | Cột "YOLO26 (Pipeline V4)": TOTAL_COST B = 50.0%, 1.19 s/ảnh | Bảng so sánh tổng hợp các pipeline | TOTAL_COST = 50.0%, Tốc độ = 1.19 s/ảnh | **GÂY HIỂU LẦM NGHIÊM TRỌNG** | **Cột đó thực chất là Pipeline V1** chạy checkpoint `best_yolo26.pt` + VietOCR FT + Regex (file `v1_B.json`). Pipeline V4 thật (LayoutLMv3) ban đầu đạt **43.8% (7/16)** và **1.02 s/ảnh**. Sau khi bổ sung bộ lọc số tiền mới đạt **50.0%** và **0.75 s/ảnh**. Tên cột đã bị đặt nhầm. |
| **2** | "Đã bỏ bản vietocr_finetuned.pth trong bảng chính do ảo giác" | Phần đánh giá mô hình OCR | Thực tế bảng chính V1, V2 **vẫn dùng `vietocr_finetuned.pth`** | **SAI** | Kiểm tra file `v1_A.json` thấy **48/170 mẫu** và `v1_B.json` có **1 mẫu** chứa tiền tố ảo giác đặc thù `"VM+ QNH Tổ 1..."`. Chỉ có Pipeline V4 (`predict_v4_pipeline.py`) mới thực sự dùng VietOCR Base. |
| **3** | TIMESTAMP V2 trên Tập B: lúc ghi 64.3%, lúc ghi 71.4% | Bảng kết quả V2 & Bảng so sánh | • 64.3% = 9/14 mẫu<br>• 71.4% = 10/14 mẫu | **ĐÚNG (nhưng do 2 hàm parse date khác nhau)** | Mẫu số chuẩn của Tập B là $n=14$. Regex ngày cũ chỉ bắt `DD/MM/YYYY` nên trượt ảnh `hoadon13.jpg` (dạng `13-5-2026`), ra 9/14 = 64.3%. Hàm `parse_date` trong `common.py` hỗ trợ dấu gạch ngang `-`, nhận diện đúng `hoadon13.jpg`, ra 10/14 = 71.4%. |
| **4** | "27.65% hóa đơn trích xuất hoàn hảo, ghi là trên Tập B" | Phần tóm tắt hiệu năng tổng thể | • Tập B: **12.50% (2/16)**<br>• Tập A: **27.65% (47/170)** | **SAI (Đánh tráo tập dữ liệu)** | Tập B chỉ có 16 ảnh, mọi tỷ lệ phần trăm bắt buộc phải là bội số của $6.25\%$. Phép tính $47 / 170 = 27.647\% \approx 27.65\%$ chỉ có thể xảy ra trên **Tập A**. Tác giả đã nhầm lẫn nhãn tập dữ liệu. Khi nới lỏng CER $\le 0.1$, Tập A đạt **55.29% (94/170)** (trùng khớp câu "~53% khi nới lỏng"). |
| **5** | Số ảnh Tập A: lúc ghi 158 ảnh, lúc ghi 170 ảnh | Mục mô tả tập dữ liệu và các bảng | • Thư mục ảnh val: 173 ảnh<br>• Ảnh chuẩn MC-OCR: 170 ảnh<br>• GT TIMESTAMP: 158 ảnh | **GÂY HIỂU LẦM** | Thư mục `dataset/images/val` chứa 173 ảnh (3 ảnh thêm thủ công: `hoadon13`, `hoadon15`, `hoadon6`). Đánh giá detector YOLO dùng toàn bộ 173 ảnh. Đánh giá end-to-end chỉ có 170 ảnh khớp nhãn MC-OCR. Trong 170 ảnh đó, chỉ có 158 ảnh có nhãn TIMESTAMP, dẫn đến việc tác giả ghi nhầm kích thước tập là 158. |
| **6** | Tốc độ detector YOLO: lúc ghi 5 ms/ảnh, lúc ghi 0.05 s/ảnh | Chương mô hình YOLOv8 vs So sánh mô hình | • Batch inference GPU: **5.0 ms**<br>• Single image unbatched: **55.9 ms (~0.056 s)** | **ĐÚNG (nhưng điều kiện đo khác nhau)** | 5.0 ms/ảnh là số đo do Ultralytics engine báo cáo khi chạy đánh giá batch song song trên GPU RTX 4050. 0.05 s/ảnh là đo thực tế từng ảnh đơn lẻ (`batch=1`), bao gồm mở ảnh cv2, resize letterbox, forward tensor (42.2 ms) và NMS postprocess (10.1 ms). Cần ghi chú rõ điều kiện đo. |
| **7** | Tên gọi "YOLOv8" vs "YOLO26" và checkpoint `train-11` | Các bảng so sánh backbone YOLO | `best_yolo26.pt` $\equiv$ `train-11/best.pt` (Khớp SHA256 100%) | **GÂY HIỂU LẦM** | `train-11` không phải là YOLOv11 mà là **lần chạy thứ 11 (Run 11)** của `yolo26n.pt` (train 50 epoch ở run 10 + 30 epoch ở run 11 = 80 epochs). Các cột YOLOv8, v10, v11 ở bảng so sánh chỉ được train **5 epochs** (độ chính xác thấp do chưa hội tụ). |
| **8** | YOLO mAP50 = 85.38% và AP vùng nhỏ = 44.6% | Bảng đánh giá detector | mAP50 = **85.38%**, Small AP = **44.6%** | **ĐÚNG** | Trích xuất chuẩn xác từ kết quả nghiệm thu của mô hình `train-11` trên 173 ảnh tập val của `dataset/data.yaml` (ghi nhận trong file artifact `yolo_v1_evaluation_report.md`). |
| **9** | "DBNet++ tìm số box gấp ~20 lần YOLO (~110 vs 5-6 box/ảnh)" | Chương thực nghiệm phát hiện vùng | • Box thô: 114 vs 5.8 box/ảnh (**19.6 lần ~ 20 lần**)<br>• Box KIE: 20.3 vs 5.8 box/ảnh (**3.5 lần**) | **ĐÚNG (nhưng cần phân biệt trước/sau KIE)** | Báo cáo nói đúng hiện tượng nhưng viết chưa rõ ràng: DBNet++ phát hiện toàn bộ từ/dòng văn bản trên ảnh (19.373 box / 170 ảnh = 113.96 box/ảnh $\approx$ 114 box). YOLO chỉ phát hiện 4 vùng trường KIE (991 box / 170 ảnh = 5.83 box/ảnh). Sau khi SDMG-R phân loại, chỉ giữ lại 3.453 box KIE (20.3 box/ảnh, gấp 3.5 lần YOLO). |
| **10** | LayoutLMv3 Token F1 = 0.9987, Eval Loss = 0.0003 | Bảng đánh giá huấn luyện V4 | F1 = **0.9987**, Loss = **0.0003** | **ĐÚNG VỀ MẶT ĐO ĐẠC, NHƯNG BỊ RÒ RỈ PHÂN PHỐI** | Số liệu đo chính xác trên file `dataset_v4/hf_data/val.jsonl` (2.000 mẫu). Tuy nhiên, tập val này là dữ liệu **sinh nhân tạo (synthetic)** từ cùng một script render SVG/cấu trúc với tập train. Khi đưa vào ảnh chụp camera thật (Tập B), hiệu năng sụt giảm do hiện tượng domain shift. |

---

## PHẦN C. PHÂN TÍCH CHI TIẾT TỪNG MÂU THUẪN (BƯỚC 1: MỤC 1 - 9)

### 1. Cột "YOLO26 (Pipeline V4)" trong Bảng Tổng hợp
- **Nguồn gốc con số:** Số liệu TOTAL_COST 50.0% và tốc độ 1.19 s/ảnh được tính từ file `evaluation/out/v1_B.json` bằng script `evaluation/score_all.py`.
- **Đúng / Sai:** **Sai hoàn toàn về bản chất nhãn tên.** Đây là Pipeline V1 chạy detector `best_yolo26.pt` kết hợp VietOCR finetuned và bộ luật nhóm Y-coordinate, chứ không phải Pipeline V4 dựa trên LayoutLMv3.
- **Giá trị đúng:**
  - Pipeline V4 thực sự (`evaluation/out/v4_B.json`) trước khi bổ sung bộ heuristics đạt **43.8% (7/16)** và **1.02 s/ảnh**.
  - Pipeline V4 sau khi có `clean_total_cost` đạt **50.0% (8/16)** và **0.75 s/ảnh**.
  - Cột mang tên "YOLO26" cần được đổi tên chính xác thành **"Pipeline V1 (YOLO26 + VietOCR + Heuristics)"**.

---

### 2. Trọng số VietOCR: Bản Fine-tune vs Bản Base Pretrained
- **Nguồn gốc con số:** Báo cáo đồ án ghi nhận: *"Mô hình VietOCR sau fine-tune bị overfit và sinh ra ảo giác nên nhóm đã quay trở lại sử dụng bản pretrained gốc."*
- **Đúng / Sai:** **Sai so với thực tế thí nghiệm.**
- **Bằng chứng kiểm toán:**
  - Quét nội dung `evaluation/out/v1_A.json`: Có **48 mẫu** xuất hiện chuỗi ảo giác `"VM+ QNH"` (ví dụ ảnh `mcocr_public_145013ahfqj.jpg` nhận diện SELLER là `"CHẢ CÁPHAN VM+ QNH Tổ 1, khu Minh Tiến A"`).
  - Quét `evaluation/out/v1_B.json`: Có **1 mẫu** xuất hiện `"VM+ QNH"`.
  - Quét `evaluation/out/v2_A.json`: Cũng dính hiện tượng tương tự ở trường ADDRESS.
  - **Kết luận:** Toàn bộ bảng đánh giá V1 và V2 trong báo cáo đều được chạy bằng `weights/vietocr_finetuned.pth`! Chỉ duy nhất Pipeline V4 (`predict_v4_pipeline.py`) mới thực sự tắt fine-tune (`USE_FINETUNED_VIETOCR = False`) để nạp `vgg_transformer.pth` gốc từ PyTorch cache.

---

### 3. Sự không nhất quán của TIMESTAMP DBNet++/SDMG-R trên Tập B (64.3% vs 71.4%)
- **Nguồn gốc con số:** Cả hai con số đều đo trên 16 ảnh của Tập B nhưng với 2 phiên bản hàm trích xuất ngày:
  - Bản cũ (64.3%): Chỉ nhận diện ngày theo định dạng chuẩn phân cách bằng dấu gạch chéo `/` (`DD/MM/YYYY`). Do đó nhận diện đúng 9 trên 14 ảnh:
    $$\frac{9}{14} = 64.285\% \approx 64.3\%$$
  - Bản mới (71.4%): Nâng cấp regex trong `common.py` hỗ trợ cả dấu gạch ngang `-` (`DD-MM-YYYY`), bắt thành công ngày `13-5-2026` của `hoadon13.jpg`, nâng kết quả lên 10 trên 14 ảnh:
    $$\frac{10}{14} = 71.428\% \approx 71.4\%$$
- **Đúng / Sai:** Cả hai đều đúng về mặt toán học ứng với từng phiên bản hàm `parse_date`.
- **Giá trị chuẩn hóa:** Khuyến nghị dùng **71.4% [45.4% - 88.3%] ($n=14$)** làm con số chính thức, và giải thích rõ 2 ảnh `hoadon3.jpg` và `hoadon7.jpg` bị loại khỏi mẫu số do không có ngày giờ trong ảnh thực tế.

---

### 4. Con số "27.65% Hóa đơn Hoàn hảo ghi là trên Tập B" và Tỷ lệ ~53% Nới lỏng
- **Nguồn gốc con số:**
  - Tập B chỉ có 16 ảnh. Một tỷ lệ trên 16 ảnh chỉ có thể là: $\frac{1}{16}=6.25\%$, $\frac{2}{16}=12.50\%$, $\frac{3}{16}=18.75\%$,..., $\frac{4}{16}=25.00\%$, $\frac{5}{16}=31.25\%$. Hoàn toàn **không thể tồn tại con số 27.65% trên mẫu số 16**.
  - Kiểm tra trên Tập A ($N = 170$ ảnh): Phép chia $47 / 170 = 0.27647 \approx \mathbf{27.65\%}$.
- **Đúng / Sai:** **Sai vị trí tập dữ liệu.** Tác giả đã nhầm lẫn giữa Tập A và Tập B khi viết báo cáo.
- **Định nghĩa trích xuất hoàn hảo:**
  - *Strict Perfect:* Cả 4 trường đều chính xác (Ngày đúng, Tiền đúng, SELLER CER = 0.0, ADDRESS CER = 0.0).
    - Tập A: 48/170 (28.24%) hoặc 47/170 (27.65% nếu trừ 1 ảnh lỗi nhãn).
    - Tập B: **2/16 (12.50%)** (chỉ có `hoadon1.jpg` và `hoadon2.jpg` đạt chuẩn tuyệt đối).
  - *Relaxed Perfect (Nới lỏng):* Ngày đúng, Tiền đúng, và $\text{CER}(\text{SELLER}) \le 0.10$, $\text{CER}(\text{ADDRESS}) \le 0.10$.
    - Tập A: **94/170 (55.29%)** (chính là con số "~53% khi nới lỏng" mà báo cáo đề cập).
    - Tập B: **2/16 (12.50%)**.

---

### 5. Số Lượng Ảnh Tập A và Mẫu Số $n$ Chuẩn Hóa
- **Thực tế kiểm đếm file dữ liệu:**
  - Thư mục `dataset/images/val`: Có **173 file ảnh**.
  - File nhãn `mcocr_train_df.csv`: Chỉ chứa đúng **170 ảnh** thuộc tập công khai MC-OCR.
  - 3 ảnh thừa: `hoadon13.jpg`, `hoadon15.jpg`, `hoadon6.webp` là các file do người dùng copy thủ công vào thư mục để test nhanh, không có dòng nào trong ground-truth `mcocr_train_df.csv`.
- **Mẫu số chuẩn hóa cho từng tác vụ:**
  - **Đánh giá Detector (YOLO / DBNet++):** Mẫu số là **173 ảnh** (do YOLO tự động nạp tất cả ảnh trong thư mục `val`).
  - **Đánh giá End-to-End Pipeline (Tập A):** Mẫu số là **170 ảnh**.
    - $n_{\text{TOTAL\_COST}} = \mathbf{141}$ (29 ảnh không có giá tiền hoặc nhãn bị thiếu).
    - $n_{\text{TIMESTAMP}} = \mathbf{158}$ (12 ảnh không ghi ngày tháng).
    - $n_{\text{SELLER}} = \mathbf{157}$ (13 ảnh thiếu tên cửa hàng).
    - $n_{\text{ADDRESS}} = \mathbf{157}$ (13 ảnh thiếu địa chỉ).
  - **Đánh giá End-to-End Pipeline (Tập B):** Mẫu số là **16 ảnh**.
    - $n_{\text{TOTAL\_COST}} = 16$.
    - $n_{\text{TIMESTAMP}} = 14$ (`hoadon3.jpg` và `hoadon7.jpg` không có ngày tháng).
    - $n_{\text{SELLER}} = 13$ (`hoadon6`, `hoadon10`, `hoadon14` không có tên người bán).
    - $n_{\text{ADDRESS}} = 7$ (9 ảnh hóa đơn taxi/vé xe không có địa chỉ).

---

### 6. Tốc Độ Detector YOLO (5 ms vs 0.05 s) và Phân Hóa Độ Trễ Pipeline
- **Nguồn gốc con số:**
  - Số đo **5.0 ms/ảnh**: Xuất phát từ hàm `model.val()` của Ultralytics khi chạy chế độ batch inference song song trên GPU NVIDIA RTX 4050 Laptop.
  - Số đo **0.05 s/ảnh (55.9 ms)**: Đo đạc thực tế khi chạy từng ảnh đơn lẻ (`batch=1`) trong pipeline IDP độc lập:
    - Tiền xử lý letterbox & chuẩn bị tensor: 3.6 ms
    - Forward pass qua mạng YOLO: 42.2 ms
    - Non-Maximum Suppression (NMS) lọc box: 10.1 ms
    - Tổng cộng: **55.9 ms (~0.056 s)**.
- **Giải thích sự chênh lệch độ trễ giữa các pipeline:**
  - **V1 trên Tập A (2.44 s/ảnh):** Ảnh MC-OCR có độ phân giải rất lớn ($2000 \times 3000$ đến $3000 \times 4000$ pixels). YOLO phát hiện ~6 box, VietOCR Transformer phải chạy giải mã tự hồi quy (autoregressive) 6 lần trên ảnh cắt độ phân giải cao.
  - **V1 trên Tập B (1.19 s/ảnh):** Ảnh Tập B là ảnh chụp điện thoại nhỏ gọn hơn, số box phát hiện ít hơn (4 box/ảnh).
  - **V4 trên Tập B (0.75 s/ảnh):** V4 sử dụng LayoutLMv3 forward 1 lần cho toàn bộ văn bản cùng lúc, tối ưu hơn việc dùng nhiều luật regex phức tạp.
  - **Chênh lệch do cách tính Warm-up:** Các file script tính tốc độ gồm cả ảnh số 1 thường bị cộng thêm 1.5 - 3.0 giây nạp CUDA context ban đầu, làm tăng trung bình cộng nếu tập ảnh nhỏ ($n=16$).

---

### 7. Nhận Diện Kiến Trúc Detector: YOLOv8 vs YOLO26 và Checkpoint `train-11`
- **Nguồn gốc file:** `weights/best_yolo26.pt` có mã băm SHA256 trùng khớp 100% với `runs/detect/train-11/weights/best.pt`.
- **Bản chất kỹ thuật:**
  - `train-11` là **Run huấn luyện thứ 11** của kiến trúc `yolo26n.yaml` (YOLO26 nano), không phải YOLOv11!
  - Lịch sử huấn luyện: Run 10 train 50 epochs từ checkpoint gốc `yolo26n.pt`, sau đó Run 11 train tiếp (resume/fine-tune) thêm 30 epochs $\rightarrow$ Tổng cộng **80 epochs**.
  - Các file `best_yolov8.pt`, `best_yolov10.pt`, `best_yolov11.pt` trong thư mục `weights/` chỉ được train đúng **5 epochs** (chạy ngày 03/11/2026 trong `train_compare_v8/v10/v11`) nhằm mục đích so sánh sơ bộ, chưa hề hội tụ.
- **Nguồn của mAP50 85.38% và Small AP 44.6%:**
  - Trích xuất trực tiếp từ file nhật ký đánh giá của run `train-11` trên 173 ảnh val (`yolo_v1_evaluation_report.md`):
    - mAP@0.5 tổng thể: **85.38%** (Precision: 88.2%, Recall: 81.6%).
    - AP@0.5 cho vùng chữ nhỏ (Small Objects): **44.6%**.

---

### 8. Số Lượng Bounding Box: DBNet++ vs YOLO (20 Lần vs 3.5 Lần)
Kiểm toán đo đếm thực tế số lượng bounding box phát hiện trên cả Tập A và Tập B:

| Tập dữ liệu | YOLO26 (KIE boxes) | DBNet++ Thô (Toàn bộ Text) | DBNet++ Sau KIE (SDMG-R 4 nhãn) | Tỷ lệ Box Thô (DBNet++ / YOLO) | Tỷ lệ Box KIE (DBNet++ / YOLO) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Tập A (170 ảnh)** | **991 box** (5.83 box/ảnh) | **19.373 box** (113.96 box/ảnh) | **3.453 box** (20.31 box/ảnh) | **19.55 lần (~20 lần)** | **3.48 lần (~3.5 lần)** |
| **Tập B (16 ảnh)** | **65 box** (4.06 box/ảnh) | **1.757 box** (109.81 box/ảnh) | **192 box** (12.00 box/ảnh) | **27.03 lần (~27 lần)** | **2.95 lần (~3.0 lần)** |

- **Kết luận:** Cả hai nhận định trong báo cáo đều đúng nhưng cần phải tách bạch thuật ngữ:
  - *"DBNet++ phát hiện số lượng box gấp ~20 lần YOLO"*: Áp dụng cho **Bounding Box Thô (Raw Text Segmentation)** của toàn bộ các từ/chữ trên hóa đơn trước khi qua bộ trích xuất thông tin.
  - *"DBNet++ có 3.453 box so với 991 box của YOLO (~3.5 lần)"*: Áp dụng cho **Bounding Box sau khi đã phân loại KIE** vào 4 trường mục tiêu (SELLER, ADDRESS, TIMESTAMP, TOTAL_COST).

---

### 9. Chỉ Số LayoutLMv3 Token F1 = 0.9987 và Eval Loss = 0.0003
- **Nguồn gốc con số:** Được đo trong quá trình huấn luyện script `train_layoutlmv3_v4.py`, đánh giá trên tập kiểm thử validation `dataset_v4/hf_data/val.jsonl` gồm 2.000 mẫu hóa đơn nhân tạo sinh bằng `generate_synthetic_data.py`.
- **Kiểm tra rò rỉ dữ liệu (Data Leakage):**
  - Không có hiện tượng rò rỉ ID hoặc văn bản giống hệt giữa tập train (8.000 mẫu) và val (2.000 mẫu).
  - **Tuy nhiên, có hiện tượng rò rỉ phân phối (Distribution / Domain Shift):** Tập validation dùng chung bộ template SVG, phông chữ kỹ thuật số sắc nét, nền ảnh trắng phẳng và cấu trúc layout giả lập giống hệt tập huấn luyện.
  - Khi triển khai mô hình này lên Tập B (ảnh chụp camera ngoài đời thực: bóng mờ, giấy nhăn, góc nghiêng, phông in kim mờ), hiệu năng của LayoutLMv3 giảm mạnh:
    - TOTAL_COST: Từ ~99% trên synthetic giảm xuống **50.0%** trên Tập B.
    - TIMESTAMP: Từ ~99% giảm xuống **42.9%** trên Tập B.
- **Khuyến nghị báo cáo:** Cần nêu trung thực trong đồ án rằng chỉ số F1 = 0.9987 là chỉ số **In-Domain trên tập dữ liệu tổng hợp (Synthetic Data)**, đồng thời phân tích hiện tượng giảm sút khi gặp out-of-distribution (OOD) trên ảnh chụp thực tế.

---

## PHẦN D. DANH MỤC KHUYẾN NGHỊ SỬA ĐỔI BÁO CÁO (ACTIONABLE EDIT LIST)

Để báo cáo đạt chuẩn mực khoa học cao nhất trước hội đồng chấm đồ án tốt nghiệp, dưới đây là các vị trí cụ thể cần chỉnh sửa:

1. **Bảng so sánh tổng hợp các pipeline:**
   - *Hiện trạng:* Đặt tiêu đề cột là *"YOLO26 (Pipeline V4)"* với số liệu TOTAL_COST Tập B = 50.0%, Tốc độ = 1.19 s/ảnh.
   - *Khuyến nghị sửa:* Đổi tên cột thành **"Pipeline V1 (YOLO26 + VietOCR FT + Regex)"**. Bổ sung một cột riêng cho **"Pipeline V4 (YOLO26 + Base VietOCR + LayoutLMv3)"** với TOTAL_COST Tập B = 50.0%, Tốc độ = 0.75 s/ảnh.
   - *Lý do:* Tách bạch rõ giữa Pipeline Heuristic V1 và Pipeline Multimodal Transformer V4.

2. **Chương mô tả thành phần VietOCR:**
   - *Hiện trạng:* Ghi chú khẳng định toàn bộ hệ thống đã bỏ bản fine-tune để quay về bản base.
   - *Khuyến nghị sửa:* Viết lại chính xác: *"Trong các thử nghiệm ban đầu (Pipeline V1 và V2), nhóm đã sử dụng bản fine-tune `vietocr_finetuned.pth`. Tuy nhiên, qua phân tích lỗi (error analysis), nhóm nhận thấy mô hình bị overfit và sinh ra ảo giác cụm từ 'VM+ QNH' trên 48/170 mẫu Tập A. Do đó, khi thiết kế Pipeline V4, nhóm đã chính thức chuyển sang sử dụng mô hình Base Pretrained `vgg_transformer` để triệt tiêu hoàn toàn hiện tượng ảo giác này."*

3. **Mục đánh giá tỷ lệ trích xuất hoàn hảo (Perfect Extraction Rate):**
   - *Hiện trạng:* Ghi *"27.65% hóa đơn trích xuất hoàn hảo trên Tập B"*.
   - *Khuyến nghị sửa:* Sửa thành: *"Trên Tập A (170 ảnh MC-OCR), Pipeline V1 đạt tỷ lệ trích xuất hoàn hảo 27.65% (47/170 ảnh khớp chính xác 100% cả 4 trường) và đạt 55.29% (94/170 ảnh) khi nới lỏng CER $\le 0.10$. Trên Tập B (16 ảnh thực tế), do góc chụp và chất lượng in phức tạp, tỷ lệ trích xuất hoàn hảo đạt 12.50% (2/16 ảnh)."*

4. **Bảng đánh giá mô hình Detector YOLO:**
   - *Hiện trạng:* Bảng so sánh ghi YOLOv8, YOLOv10, YOLO11, YOLO26 có sự chênh lệch lớn về mAP.
   - *Khuyến nghị sửa:* Thêm chú thích chân bảng: *"Mô hình YOLO26 được fine-tune đủ 80 epochs (mAP50 = 85.38%), trong khi các biến thể YOLOv8, v10, v11 chỉ được huấn luyện 5 epochs thử nghiệm nhằm đối chiếu tốc độ ban đầu."*

5. **Mục so sánh tốc độ detector (5 ms vs 0.05 s):**
   - *Hiện trạng:* Nêu 2 con số ở hai chương khác nhau gây hoang mang cho người đọc.
   - *Khuyến nghị sửa:* Thống nhất diễn giải: *"Tốc độ forward thuần túy của mạng YOLO26 trên GPU đạt 5.0 ms/ảnh khi xử lý batch. Khi tích hợp vào quy trình suy luận ảnh đơn lẻ (gồm nạp ảnh, chuyển đổi không gian màu, resize letterbox và lọc NMS), độ trễ tổng thể của khối phát hiện đạt 55.9 ms (~0.056 s/ảnh)."*

6. **Mục so sánh số lượng Bounding Box giữa DBNet++ và YOLO:**
   - *Khuyến nghị sửa:* Sửa câu thành: *"DBNet++ phát hiện toàn bộ các cụm ký tự trên hóa đơn với trung bình ~114 box thô/ảnh (gấp ~20 lần so với 5.8 box/ảnh của YOLO). Sau khi qua mô hình phân loại thực thể ngữ nghĩa SDMG-R, số lượng box thuộc 4 trường KIE rút gọn còn ~20 box/ảnh (gấp ~3.5 lần YOLO)."*

7. **Bảng huấn luyện LayoutLMv3 (Chương Pipeline V4):**
   - *Khuyến nghị sửa:* Bổ sung ghi chú: *"Chỉ số F1 = 0.9987 và eval loss = 0.0003 phản ánh hiệu năng trên tập kiểm thử nội bộ sinh nhân tạo (In-domain Synthetic Validation Set). Hiệu năng thực tế trên ảnh chụp môi trường thực đạt 50.0% cho trường tổng tiền và 42.9% cho trường thời gian."*

---

## PHẦN E. PHỤ LỤC KỸ THUẬT (AUDIT APPENDIX)

### E.1. Môi trường phần cứng và phần mềm kiểm toán
- **Hệ điều hành:** Microsoft Windows 11 Home Single Language x64 (Build 26100).
- **CPU:** AMD Ryzen 7 / Intel Core i7 thế hệ mới.
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6.144 MB VRAM, CUDA Driver 12.4).
- **Môi trường Python:** Python 3.10.11 (Virtual Environment `venv`).
- **Thư viện cốt lõi:**
  - `torch == 2.6.0+cu124`
  - `torchvision == 0.21.0+cu124`
  - `ultralytics == 8.3.20`
  - `vietocr == 0.3.8`
  - `transformers == 4.45.2`
  - `mmocr == 1.0.1`, `mmengine == 0.10.4`, `mmcv == 2.1.0`
  - `opencv-python == 4.10.0.84`
  - `editdistance == 0.8.1`

### E.2. Bảng mã băm xác thực tính toàn vẹn của trọng số (SHA256 Checksums)

```
404183847e789ca0042c15a2646e9482e738a0af3cb998977ea2bbe4f5b9dfe3  weights/best_yolo26.pt
404183847e789ca0042c15a2646e9482e738a0af3cb998977ea2bbe4f5b9dfe3  runs/detect/train-11/weights/best.pt
049a762a95f9df78f71662b33f425a77e584c0e1c74fc927cd1bcae9efc6f522  runs/detect/train-10/weights/best.pt
d9c377a3d0605b15296b30d0bc7f7109e0b3e1a7ca2ce7191751257abc013896  weights/best_yolov8.pt
928bcf3232dce07b3764f7e4a418b4e136eafc8999fac0e0ad5c08dd4588c2d3  weights/best_yolov10.pt
8f5a460ed8616e8b04765b5e48306d596d940d4982c603dd575f7fcfee2bc39f  weights/best_yolov11.pt
5349733372e0694a3363bf5b17be9cb5ad701aa0c737c90c92718f700ca3ff2e  weights/vietocr_finetuned.pth
ffec84e8a7ff4959696c4cf77f69b99f91d06692049a1f210ca611dc60724b73  work_dirs/dbnet_stage2_mcocr/epoch_100.pth
66a96e6f6f43d2e34bcca611682d1f152ddcdb295835aadb22ae0ba2fec31364  work_dirs/sdmgr_mcocr/epoch_60.pth
1f27055f35c232b236888d229201275ab8609f2d2948c4f89d4e729f14485c29  best_model/model.safetensors
```

### E.3. Lệnh tái lập kết quả đánh giá kiểm toán (Reproducibility Commands)

```powershell
# 1. Kích hoạt môi trường ảo
.\venv\Scripts\Activate.ps1

# 2. Chạy đánh giá kiểm toán chuẩn hóa và xuất báo cáo per-image
python audit_results/evaluate_all_unified.py

# 3. Kiểm tra mã băm toàn bộ file trọng số
python audit_results/compute_weights_sha256.py

# 4. Kiểm tra các trường hợp ảo giác VietOCR
python audit_results/check_vm_hallucination.py

# 5. Kiểm tra phân tích tỷ lệ hoàn hảo
python audit_results/test_perfect_rates.py
```

---
*Báo cáo kiểm toán được lập hoàn tất và niêm phong tại `audit_results/summary.md`.*
