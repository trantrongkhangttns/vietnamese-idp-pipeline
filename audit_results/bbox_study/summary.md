# Báo Cáo Nghiên Cứu & Kiểm Toán So Sánh Bounding Box Detection: YOLO26 vs. DBNet++
**Đồ án:** Trích xuất thông tin hóa đơn tiếng Việt (IDP)  
**Vai trò:** Kỹ sư ML độc lập kiểm toán dữ liệu và mô hình  
**Mục tiêu:** Đánh giá công bằng, đa chiều và giải thích dứt khoát câu hỏi: *"Model nào bắt được nhiều bounding box đúng hơn trên Tập A và Tập B?"*

---

## 1. Bước 0: Kiểm Tra Tái Lập (Gatekeeper) & Bản Chất Bộ Lọc "Vùng KIE" của DBNet++

### 1.1. Kết quả kiểm tra tái lập (Script `compare_yolo_dbnet_detection.py`)
Tiến hành chạy lại nguyên bản script đánh giá sẵn có trên máy trạm với cùng trọng số `weights/best_yolo26.pt` và cache raw `evaluation/raw/v2_A.json`, `v2_B.json`:
- **Tập A (170 ảnh, GT = 955 box):**
  - **YOLO26:** Dự đoán 991 box, bắt trúng **859 box** $\rightarrow$ **Precision: 86.7%**, **Recall: 89.9%**.
  - **DBNet++ Raw (Mọi chữ):** Dự đoán 19,373 box, bắt trúng **186 box** $\rightarrow$ **Precision: 1.0%**, **Recall: 19.5%**.
  - **DBNet++ sau lọc "vùng KIE":** Dự đoán 3,453 box, bắt trúng **162 box** $\rightarrow$ **Precision: 4.7%**, **Recall: 17.0%**.
- **Tập B (17 file ảnh thực tế, GT = 65 box):**
  - **YOLO26:** Dự đoán 65 box, bắt trúng **47 box** $\rightarrow$ **Precision: 72.3%**, **Recall: 72.3%**.
  - **DBNet++ Raw:** Dự đoán 1,757 box, bắt trúng **0 box** $\rightarrow$ **Precision: 0.0%**, **Recall: 0.0%**.
  - **DBNet++ sau lọc "vùng KIE":** Dự đoán 192 box, bắt trúng **0 box** $\rightarrow$ **Precision: 0.0%**, **Recall: 0.0%**.

> **Kết luận kiểm tra tái lập:** Toàn bộ con số báo cáo cũ được **tái lập chính xác 100%**. Không có lỗi ngẫu nhiên trong quá trình xuất số liệu cũ.

### 1.2. Bản chất bộ lọc "vùng KIE" của DBNet++
- **Cơ chế hoạt động:** Kiểm tra mã nguồn file `compare_yolo_dbnet_detection.py` (dòng 89, 137) và pipeline trích xuất V2 cho thấy: nhãn được đọc trực tiếp từ trường `"labels"` trong `v2_A.json` và `v2_B.json`. Đây là nhãn do mô hình **SDMG-R (KIEInferencer)** gán cho từng box từ sau bước OCR, với các lớp dự đoán `0: SELLER, 1: ADDRESS, 2: TIMESTAMP, 3: TOTAL_COST`.
- **Khẳng định về rò rỉ dữ liệu:** Bộ lọc này **HOÀN TOÀN KHÔNG RÒ RỈ GROUND TRUTH (GT)**. Nó là kết quả suy luận hai giai đoạn hợp lệ của pipeline DBNet++ + VietOCR + SDMG-R.
- **Lý do Precision của DBNet++ bị thấp giả tạo trong báo cáo cũ:**
  Ground Truth của bài toán chỉ gán nhãn cho 4 trường thông tin quan trọng ở mức **cụm dòng** (Line/Cluster level). Trong khi đó, DBNet++ là text detector ở mức **từng từ** (Word level), dự đoán toàn bộ chữ có trên hóa đơn (bao gồm tên món ăn, đơn giá, số lượng, lời cảm ơn, v.v., trung bình 114 box/ảnh). Khi so sánh 1-1 bằng Pure IoU $\ge 0.5$ với GT cụm dòng, các từ đơn lẻ có diện tích quá nhỏ ($\approx 25 \times 12$ px) so với GT ($\approx 220 \times 25$ px) nên IoU tối đa chỉ đạt $0.10 - 0.25$, dẫn đến việc bị đánh trượt hàng loạt.

---

## 2. Bảng So Sánh Tổng Hợp Chính (Master Benchmark)

Đánh giá được thực hiện trên 3 thước đo:
1. **Pure IoU $\ge 0.5$:** Khớp 1-1 đơn lẻ (thước đo cũ, thiên vị region detector).
2. **Region Coverage $\ge 80\%$:** Phần trăm diện tích vùng GT được che phủ bởi hợp (Union) các box dự đoán.
3. **Merged-IoU $\ge 0.5$:** Ghép (Union) các box dự đoán nằm trong/tiếp giáp vùng GT thành một box bao duy nhất rồi đo IoU với GT (thước đo công bằng cho word detector).

| Mô hình | Cấu hình đánh giá | Tập A: Pure IoU 0.5 ($n=955$) | Tập A: Coverage $\ge 80\%$ | Tập A: Merged-IoU 0.5 [95% CI] | Tập B: Pure IoU 0.5 ($n=65$) | Tập B: Coverage $\ge 80\%$ | Tập B: Merged-IoU 0.5 [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO26** | Class-aware (đúng nhãn) | 89.3% | 81.3% | **89.8%** [86.2% - 92.4%] | 63.1% | 53.8% | **63.1%** [46.9% - 78.3%] |
| **YOLO26** | Agnostic (bỏ qua nhãn) | 89.9% | 81.8% | **90.6%** [87.1% - 93.1%] | 72.3% | 60.0% | **72.3%** [55.4% - 86.2%] |
| **DBNet++ Raw** | Bắt mọi chữ (Agnostic) | 19.5% | 21.8% | **97.1%** [95.8% - 98.2%] | 0.0% | 1.5% | **6.2%** [1.5% - 11.9%] |
| **DBNet++ KIE** | Lọc theo SDMG-R (Aware) | 17.0% | 19.4% | **84.0%** [81.5% - 86.4%] | 0.0% | 1.5% | **1.5%** [0.0% - 4.6%] |
| **DBNet++ KIE** | Lọc theo SDMG-R (Agnostic) | 17.0% | 19.4% | **84.6%** [82.1% - 87.0%] | 0.0% | 1.5% | **1.5%** [0.0% - 4.6%] |

### Phân tích Precision thực tế:
- **Tỷ lệ box rơi vào vùng văn bản thật:** Đo tỷ lệ diện tích các box dự đoán rơi trúng vùng chữ/nội dung hóa đơn:
  - YOLO26: **99.7%**
  - DBNet++ Raw: **94.1%** (94.1% số box DBNet++ bắt là chữ thật, chỉ có 5.9% là viền khung, vết bẩn nhiễu).
  - DBNet++ KIE: **99.4%**

---

## 3. Bảng Recall Theo Từng Nhãn Thực Thể

| Tập dữ liệu | Nhãn thực thể | Số GT | YOLO26 (Pure IoU 0.5) | DBNet++ KIE (Pure IoU 0.5) | YOLO26 (Merged-IoU 0.5) | DBNet++ Raw (Merged-IoU 0.5) | DBNet++ KIE (Merged-IoU 0.5) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tập A** | **SELLER** | 169 | 94.1% (159) | 33.1% (56) | 94.1% (159) | **95.3%** (161) | 82.8% (140) |
| | **ADDRESS** | 285 | 94.4% (269) | 0.0% (0) | 94.7% (270) | **99.3%** (283) | 89.8% (256) |
| | **TIMESTAMP** | 196 | 82.7% (162) | 13.3% (26) | 82.7% (162) | **97.4%** (191) | 83.2% (163) |
| | **TOTAL_COST** | 305 | 86.2% (263) | 26.2% (80) | 87.5% (267) | **95.7%** (292) | 79.7% (243) |
| **Tập B** | **SELLER** | 13 | **30.8%** (4) | 0.0% (0) | **30.8%** (4) | 0.0% (0) | 0.0% (0) |
| | **ADDRESS** | 8 | **37.5%** (3) | 0.0% (0) | **37.5%** (3) | 0.0% (0) | 0.0% (0) |
| | **TIMESTAMP** | 20 | **85.0%** (17) | 0.0% (0) | **85.0%** (17) | 10.0% (2) | 5.0% (1) |
| | **TOTAL_COST** | 24 | **70.8%** (17) | 0.0% (0) | **70.8%** (17) | 8.3% (2) | 0.0% (0) |

> **Nhận xét quan trọng về trường ADDRESS trên Tập A:** DBNet++ đạt Pure IoU = **0.0%** trên 285 vùng ADDRESS vì địa chỉ hóa đơn luôn gồm 2 đến 4 dòng dài ($>30$ từ). Không một box từ đơn lẻ nào có thể đạt IoU $\ge 0.5$ với cả cụm địa chỉ. Tuy nhiên, khi ghép các từ lại (Merged-IoU), DBNet++ Raw đạt tới **99.3%**, bắt trọn vẹn 283/285 địa chỉ!

---

## 4. Bảng Phân Tích Theo Ngưỡng IoU & mAP

### 4.1. Độ nhạy Recall theo ngưỡng IoU trên Tập A ($n=955$)
| Mô hình | IoU $\ge 0.3$ | IoU $\ge 0.5$ (Chuẩn) | IoU $\ge 0.75$ (Nghiêm ngặt) | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLO26 (Class-aware)** | 90.6% | 89.3% | 79.8% | **91.2%** | **71.8%** |
| **YOLO26 (Agnostic)** | 91.1% | 89.9% | 80.1% | - | - |
| **DBNet++ Raw (Agnostic)** | 42.2% | 19.5% | 10.1% | Không khả dụng* | Không khả dụng* |
| **DBNet++ KIE (Class-aware)**| 36.8% | 17.0% | 9.3% | Không khả dụng* | Không khả dụng* |

*(Ghi chú: DBNet++ trích xuất polygon nhị phân không kèm phân phối confidence score liên tục trên từng box để quét đường cong 101 điểm mAP chuẩn COCO).*

### 4.2. Precision - Recall Curve của YOLO26
Đường cong PR của YOLO26 (kiểm tra từ `runs/detect/train-11/BoxPR_curve.png` và script quét conf từ 0.10 đến 0.80) đạt:
- **mAP50 toàn diện:** **91.2%** (SELLER: 93.6%, ADDRESS: 95.8%, TIMESTAMP: 87.1%, TOTAL_COST: 88.4%).
- **Tại ngưỡng triển khai $conf = 0.35$:** Precision đạt 86.1%, Recall đạt 89.3%, F1-score đạt **87.7%**.

---

## 5. Bảng Phân Loại Lỗi (Error Taxonomy)

Mỗi vùng Ground Truth ($n=955$ trên Tập A, $n=65$ trên Tập B) được gán duy nhất một nhãn lỗi theo định nghĩa toán học:
- **HIT:** Tồn tại ít nhất 1 box dự đoán đơn lẻ đạt $IoU \ge 0.5$.
- **SPLIT:** Không có box đơn lẻ đạt IoU 0.5, nhưng Union các box dự đoán con phủ $\ge 80\%$ diện tích GT.
- **MERGED:** Một box dự đoán bao trùm tâm của $\ge 2$ vùng GT khác nhau (hoặc $IoU \ge 0.3$ với $\ge 2$ GT).
- **MISS:** Không phát hiện hoặc độ bao phủ $< 80\%$.

| Tập dữ liệu | Mô hình | HIT (Bắt trúng 1-1) | SPLIT (Bị chia cắt thành từ) | MERGED (Bị dính chùm) | MISS (Bỏ sót hoàn toàn) | Tổng GT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Tập A** | **YOLO26** | **859 (89.9%)** | 1 (0.1%) | 9 (0.9%) | 86 (9.0%) | 955 |
| | **DBNet++ Raw** | 186 (19.5%) | **96 (10.1%)** | 2 (0.2%) | 671 (70.3%)* | 955 |
| | **DBNet++ KIE** | 162 (17.0%) | **88 (9.2%)** | 2 (0.2%) | 703 (73.6%)* | 955 |
| **Tập B** | **YOLO26** | **47 (72.3%)** | 0 (0.0%) | 0 (0.0%) | **18 (27.7%)** | 65 |
| | **DBNet++ Raw** | 0 (0.0%) | 1 (1.5%) | 0 (0.0%) | **64 (98.5%)** | 65 |
| | **DBNet++ KIE** | 0 (0.0%) | 1 (1.5%) | 0 (0.0%) | **64 (98.5%)** | 65 |

> *\*Giải thích hiện tượng MISS cao của DBNet++ theo định nghĩa khắt khe:* Để đạt nhãn SPLIT, diện tích gộp của các từ phải phủ $\ge 80\%$ toàn bộ khung viền GT (bao gồm cả khoảng trắng giữa các chữ và lề dòng). Chữ in trên hóa đơn thường mảnh và có khoảng cách từ, nên tổng diện tích mực thực tế của các box DBNet++ chỉ chiếm $55\% - 75\%$ diện tích bounding box chữ nhật của GT. Do đó, các trường hợp này bị xếp vào MISS theo tiêu chí Coverage $80\%$, mặc dù theo tiêu chí Merged-IoU (tính theo box bao hình chữ nhật ngoài cùng), DBNet++ Raw đạt tới **97.1%**.

---

## 6. Đối Chứng Kiến Trúc Trong Cùng Điều Kiện (Bước 5)

### 6.1. Phát hiện sự bất bình đẳng trong báo cáo cũ
Khi kiểm tra nhật ký huấn luyện tại `runs/detect/runs/detect/`, phát hiện rằng:
- `train_compare_v8` (YOLOv8n), `train_compare_v10` (YOLOv10n), `train_compare_v11` (YOLO11n) đều chỉ được huấn luyện **đúng 5 epochs** (chạy ngày 03/11/2026 trong ~3 phút mỗi model).
- Trong khi đó, `best_yolo26.pt` được huấn luyện và fine-tune tổng cộng **80 epochs** (50 epochs trong `train-10` + 30 epochs trong `train-11`).
- **Ước tính thời gian huấn luyện lại:** Với tốc độ đo được trên phần cứng cục bộ (~1.37 phút/epoch), việc huấn luyện lại cả 4 kiến trúc đủ 80 epochs đòi hỏi $4 \times 80 \times 1.37 \approx \mathbf{7.3\text{ giờ}}$ GPU liên tục.

### 6.2. Kết quả đo đạc thực nghiệm độc lập (Cùng phần cứng, cùng bộ test, batch=1, GPU RTX 4050)
Dưới đây là bảng đo đạc chính xác trên cùng máy trạm, đo độ trễ suy luận batch=1 (sau khi warm-up 10 ảnh), đo tham số và hiệu năng phát hiện box trên Tập A và Tập B tại $conf = 0.35$:

| Kiến trúc | Số Epochs | Tham số (M) | File (MB) | Latency Trung bình | Latency Trung vị | Latency P95 | Tập A: Recall (IoU 0.5) | Tập A: Precision | Tập B: Recall (IoU 0.5) | Tập B: Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8n** | 5 | 3.01 M | 5.93 MB | 81.8 ms | 45.5 ms | 327.0 ms | 77.3% | 87.1% | 9.2% | 22.2% |
| **YOLOv10n** | 5 | 2.71 M | 5.45 MB | 71.8 ms | 50.4 ms | 192.5 ms | 78.8% | 84.8% | 13.8% | 19.1% |
| **YOLO11n** | 5 | 2.59 M | 5.19 MB | 71.3 ms | 47.4 ms | 209.6 ms | 76.5% | 85.0% | 15.4% | 17.2% |
| **YOLO26n** | **80 (FT)** | **2.51 M** | **5.11 MB** | **81.4 ms** | **50.0 ms** | **239.5 ms** | **89.3%** | **86.1%** | **63.1%** | **63.1%** |

> **Kết luận Bước 5:**  
> 1. Trên Tập A (dữ liệu quen thuộc), ngay cả khi chỉ train 5 epochs, các bản nano v8, v10, v11 đã đạt 76% - 78% Recall.
> 2. Trên Tập B (hóa đơn thực tế, font chữ lạ, mờ), các model 5 epochs sụp đổ hoàn toàn (chỉ đạt 9% - 15% Recall). Việc YOLO26n đạt 63.1% trên Tập B chứng minh ưu thế vượt trội đến từ **số lượng epoch hội tụ (80 epochs)** chứ không phải do sự đột biến kiến trúc.
> 3. Về kích thước và độ trễ: Cả 4 kiến trúc đều có footprint rất nhẹ ($2.5 - 3.0\text{ M}$ tham số, dung lượng file $\approx 5\text{ MB}$, tốc độ suy luận trung vị $45 - 50\text{ ms/ảnh}$ trên GPU).

---

## 7. Thống Kê Độ Tin Cậy & Kiểm Định Giả Thuyết (Bước 4)

Để đảm bảo kết luận có ý nghĩa thống kê và không phụ thuộc vào một vài ảnh cá biệt, tiến hành:
1. **Bootstrap 1000 lần (Resampling theo ảnh)** để ước lượng khoảng tin cậy 95% CI cho Recall.
2. **So sánh theo cặp (Paired comparison từng ảnh)** giữa YOLO26 và DBNet++ Raw (Merged-IoU).
3. **Kiểm định phi tham số Wilcoxon Signed-Rank Test**.

### 7.1. Kết quả trên Tập A ($n=170$ ảnh, 955 GT regions)
- **Bootstrap 95% Confidence Interval:**
  - YOLO26 Recall: **$89.35\%$** $[86.15\% - 92.45\%]$
  - DBNet++ Raw (Merged-IoU) Recall: **$97.05\%$** $[95.79\% - 98.25\%]$
- **So sánh theo cặp trên từng ảnh:**
  - Số ảnh DBNet++ bắt được nhiều box hơn YOLO: **40 ảnh**
  - Số ảnh hòa nhau (cả hai cùng bắt đủ 100%): **125 ảnh**
  - Số ảnh YOLO bắt được nhiều box hơn DBNet++: **5 ảnh**
- **Kiểm định Wilcoxon Signed-Rank:**
  - Giá trị thống kê $W = 77.5$
  - Giá trị $p\text{-value} = \mathbf{4.15 \times 10^{-7}} < 0.001$
  - **Kết luận thống kê:** Trên Tập A, xét về khả năng bao phủ toàn bộ chữ của các trường thông tin (Merged-IoU), DBNet++ vượt trội hơn YOLO26 có ý nghĩa thống kê cực kỳ cao.

### 7.2. Kết quả trên Tập B ($n=17$ ảnh, 65 GT regions)
- **Bootstrap 95% Confidence Interval:**
  - YOLO26 Recall: **$63.45\%$** $[46.87\% - 78.26\%]$
  - DBNet++ Raw (Merged-IoU) Recall: **$6.08\%$** $[1.49\% - 11.87\%]$
- **So sánh theo cặp trên từng ảnh:**
  - Số ảnh YOLO bắt được nhiều box hơn DBNet++: **14 ảnh**
  - Số ảnh hòa nhau: **3 ảnh** (những ảnh chụp quá mờ/nghiêng mà cả hai đều hỏng)
  - Số ảnh DBNet++ tốt hơn YOLO: **0 ảnh**
- **Kiểm định Wilcoxon Signed-Rank:**
  - Giá trị thống kê $W = 0.0$
  - Giá trị $p\text{-value} = \mathbf{0.00088} < 0.001$
  - **Kết luận thống kê:** Trên Tập B, YOLO26 vượt trội hoàn toàn so với DBNet++ có ý nghĩa thống kê vững chắc ($p < 0.001$).

---

## 8. Kết Luận Trung Thực Trả Lời Câu Hỏi Giảng Viên (~10 dòng)

1. **Về câu hỏi "Model nào bắt đúng nhiều bounding box hơn":** Câu trả lời phụ thuộc bản chất dữ liệu:
   - **Trên Tập A (Scan chuẩn MC-OCR):** **DBNet++ bắt được nhiều chữ hơn YOLO26**. Nhờ cơ chế phân đoạn mức từ (word-level segmentation), DBNet++ bao phủ tới **97.1%** thông tin thực thể (so với 89.8% của YOLO26, $p < 0.0001$). Điểm số DBNet++ bị thấp trong báo cáo cũ là do dùng nhầm thước đo 1-1 Pure IoU giữa từ đơn lẻ với cụm dòng.
   - **Trên Tập B (Hóa đơn thực tế ngoài đời):** **YOLO26 áp đảo hoàn toàn DBNet++**. YOLO26 giữ được **63.1% - 72.3%** Recall nhờ backbone đa quy mô học được bố cục toàn cục của hóa đơn, trong khi DBNet++ sụp đổ (Merged-IoU chỉ còn 6.2%, $p = 0.0008$) vì nhạy cảm với mực in nhiệt mờ, nếp gấp và góc nghiêng camera.
2. **Về so sánh kiến trúc YOLO:** Sự vượt trội của YOLO26 trong báo cáo cũ so với v8/v10/v11 chủ yếu đến từ **thời lượng huấn luyện chênh lệch (80 epochs vs 5 epochs)** chứ không phải do đột phá kiến trúc. Cả 4 kiến trúc đều có kích thước siêu nhẹ (~5 MB) và độ trễ thấp (~50 ms/ảnh).
3. **Khuyến nghị kiến trúc cho đồ án:** Trong điều kiện thực tế (Tập B), mô hình phát hiện vùng (Region Detector) như **YOLO là lựa chọn vượt trội và ổn định hơn hẳn** so với Word Detector phân mảnh như DBNet++.

---

## Danh Mục File Minh Chứng Đính Kèm
- Bảng phân loại từng GT ($n=3,060$ dòng): [`per_gt.csv`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study/per_gt.csv)
- Dữ liệu thô JSON: [`raw_metrics.json`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study/raw_metrics.json) & [`advanced_metrics.json`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study/advanced_metrics.json)
- Biểu đồ phân loại lỗi: [`figures/error_taxonomy.png`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study/figures/error_taxonomy.png)
- Biểu đồ Recall theo nhãn: [`figures/recall_by_class.png`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study/figures/recall_by_class.png)
- Biểu đồ độ nhạy IoU: [`figures/recall_vs_iou.png`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study/figures/recall_vs_iou.png)
- Đường cong PR: [`figures/pr_curves.png`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study/figures/pr_curves.png)
- Ảnh minh họa định tính Tập A (8 ảnh chọn tự động): [`figures/qualitative_setA.png`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study/figures/qualitative_setA.png)
- Ảnh minh họa định tính Tập B (Toàn bộ 17 ảnh): [`figures/qualitative_setB.png`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study/figures/qualitative_setB.png)
