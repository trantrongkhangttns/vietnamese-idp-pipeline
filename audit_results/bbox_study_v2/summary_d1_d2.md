# Báo Cáo Kiểm Toán ML: Rò Rỉ Dữ Liệu Toàn Diện (D1) & Đánh Giá Lại YOLO26 Trên Tập A (D2)

**Thư mục lưu trữ:** `audit_results/bbox_study_v2/`  
**Ngày thực hiện kiểm toán:** 13/11/2026  
**Kỹ sư ML độc lập:** Antigravity Audit Engine  
**Nguyên tắc tuân thủ:** READ-ONLY tuyệt đối với ground truth, code nguồn pipeline, và các checkpoint mô hình. Mọi kết quả mới ghi độc lập vào `audit_results/bbox_study_v2/`.

---

## 1. PHẦN D1: KIỂM TOÁN RÒ RỈ DỮ LIỆU TRÊN CÁC THÀNH PHẦN CỦA PIPELINE

Đối chiếu mã băm nội dung ảnh (SHA-256) và Perceptual Hash (dHash 16x16) giữa toàn bộ dữ liệu huấn luyện của từng thành phần với **Tập A (170 ảnh MC-OCR)** và **Tập B (`evaluation/set_b`, 16 ảnh thực tế)**:

| Thành phần Pipeline | Checkpoint / File trọng số | Nguồn dữ liệu huấn luyện | Số lượng ảnh Set A bị rò rỉ (Train / Val) | Số lượng ảnh Set B (`evaluation/set_b`) bị rò rỉ | Mức độ rò rỉ trên `dataset/Hd` (Tập B-bbox cũ) | Tác động lên số liệu báo cáo |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **YOLO26 Detector** | `weights/best_yolo26.pt` (`train-10`, `train-11`) | `dataset/data.yaml`<br>(Train: 997, Val: 173) | **Train: 6 ảnh** (8 cặp trùng exact)<br>**Val: 170 ảnh (98.3%)** | **0 ảnh** (100% Clean) | **14 ảnh Train (78.5% GT)**<br>3 ảnh Val (21.5% GT) | • Recall trên Set A bị lạc quan nhẹ (+0.44%).<br>• Recall trên `dataset/Hd` (72.3%) bị thổi phồng nặng do học vẹt (ảnh Unseen Val chỉ đạt 35.7%). |
| **VietOCR Fine-tune** | `weights/vietocr_finetuned.pth` | `ocr_dataset/`<br>(Train: 5,609 dòng từ 983 ảnh MC-OCR; Val: 945 dòng từ 170 ảnh) | **Train: 0 ảnh (0%)**<br>**Val: 170 ảnh (100%)** | **0 ảnh (0%)**<br>(100% Clean) | **0 ảnh (0%)** | • VietOCR fine-tune bị overfit theo mẫu chuỗi MC-OCR (sinh ra chuỗi ảo giác `"VM+ QNH..."`).<br>• Đã được thay thế bằng VietOCR Base (`vgg_transformer.pth`) trong V4. |
| **SDMG-R (KIE)** | `work_dirs/sdmgr_mcocr/epoch_60.pth` | `dataset_v2/kie/`<br>(Train: 993 mẫu, Val: 172 mẫu) | **Train: 0 ảnh (0%)**<br>**Val: 170 ảnh (100%)** | **0 ảnh (0%)**<br>(100% Clean) | **10 ảnh Train**<br>2 ảnh Val | • Kết quả V2/V3 trên Tập A là đo trên tập val (không phải test độc lập).<br>• Trên Tập B (`evaluation/set_b`) là kiểm thử hoàn toàn khách quan. |
| **DBNet++ Detector** | `dbnetpp_resnet50-oclip_...pth` | Pretrained OpenMMLab trên ICDAR 2015 | **0 ảnh (0%)**<br>(Pretrained gốc) | **0 ảnh (0%)**<br>(Pretrained gốc) | **0 ảnh (0%)** | • DBNet++ là mô hình Zero-shot hoàn toàn với hóa đơn tiếng Việt.<br>• Không có bất kỳ rò rỉ nào. |
| **LayoutLMv3 (V4)** | `best_model` | `dataset_v4/hf_data/`<br>(Train: 9,000, Val: 1,000) | **0 ảnh (0%)**<br>(100% Synthetic) | **0 ảnh (0%)**<br>(100% Synthetic) | **0 ảnh (0%)** | • Dữ liệu V4 là 100% ảnh nhân tạo tự sinh (Pillow + Faker vi_VN + Albumentations).<br>• Tuyệt đối không lẫn ảnh thật của Tập A hay Tập B. |

> **KẾT LUẬN KIỂM TOÁN D1:**  
> 1. Tập B thực tế (`evaluation/set_b`, 16 ảnh) là tập kiểm thử **hoàn toàn trong sạch (100% Unseen)** đối với tất cả các thành phần trong toàn bộ đồ án (YOLO26, VietOCR, SDMG-R, DBNet++, LayoutLMv3).  
> 2. Thư mục `dataset/Hd` (17 ảnh) đã bị rò rỉ nặng nề vào tập huấn luyện của YOLO (14/17 ảnh) và SDMG-R (10/17 ảnh). Do đó, quyết định dừng đánh giá C1 trên `dataset/Hd` của bạn là hoàn toàn chính xác.

---

## 2. PHẦN D2: TÍNH LẠI BBOX RECALL CỦA YOLO26 TRÊN TẬP A (LOẠI BỎ ẢNH TRÙNG TRAIN)

### 2.1. Xác minh Tập Val và Checkpoint `best_yolo26.pt`
- Kiểm tra thư mục `dataset/images/val/`: Tổng cộng có **173 ảnh**.
- Trong đó, **170 ảnh là Set A** (`mcocr_public_*.jpg`), chiếm đúng:
  $$\frac{170}{173} = 98.2658\% \approx \mathbf{98.3\%}$$
- 3 ảnh còn lại là ảnh từ `dataset/Hd` (`hoadon6.webp`, `hoadon13.jpg`, `hoadon15.jpg`).
- Quá trình huấn luyện Ultralytics YOLO (`runs/detect/train-10` và `train-11`) tự động lưu `best.pt` dựa trên chỉ số fitness cao nhất (kết hợp mAP50 và mAP50-95) tính trên chính thư mục `dataset/images/val/`.
- **Kết luận:** Trọng số `best_yolo26.pt` được chọn trực tiếp để tối ưu hóa trên Tập A (chiếm 98.3% tập val). Do đó, Tập A về bản chất kỹ thuật là **Validation Set dùng để model selection**, không phải Unseen Test Set.

### 2.2. Danh sách 6 ảnh Tập A bị trùng lặp chính xác (8 cặp) với Tập Train
Do tập dữ liệu MC-OCR gốc có nhiều hóa đơn cùng loại được chụp nhiều lần, 6 file ảnh sau trong Set A có SHA-256 trùng 100% với ảnh trong `dataset/images/train/`:
1. `mcocr_public_145013aaprl.jpg` (trùng `train/mcocr_public_145014lopme.jpg`)
2. `mcocr_public_145013nsktd.jpg` (trùng `train/mcocr_public_145013sxjox.jpg`)
3. `mcocr_public_145014gkduf.jpg` (trùng `train/mcocr_public_145014ytzcj.jpg`)
4. `mcocr_public_145014mtbhi.jpg` (trùng 3 ảnh train: `145013atlmq`, `145014irdab`, `145014odboi`)
5. `mcocr_public_145014orfyr.jpg` (trùng `train/mcocr_public_145014itwqb.jpg`)
6. `mcocr_public_145014ykqth.jpg` (trùng `train/mcocr_public_145013xczvp.jpg`)

### 2.3. Bảng đối chiếu số liệu trước và sau khi lọc bỏ ảnh trùng (IoU $\ge$ 0.5)

| Chỉ số đánh giá | Full Tập A (Cũ)<br>(170 ảnh, 955 GT) | Tập con bị rò rỉ<br>(6 ảnh, 38 GT) | Tập A Đã lọc sạch (Mới)<br>(164 ảnh, 917 GT) | Độ lạc quan bị thổi phồng<br>(Optimism Margin) |
| :--- | :---: | :---: | :---: | :---: |
| **Class-aware Recall (Tổng thể)** | **89.32%** | **100.0%** (38/38) | **88.88%** | **+0.44%** |
| • SELLER Recall | 94.08% | 100.0% (7/7) | 93.87% | +0.21% |
| • ADDRESS Recall | 94.39% | 100.0% (11/11) | 94.10% | +0.29% |
| • TIMESTAMP Recall | 82.65% | 100.0% (8/8) | 82.11% | +0.54% |
| • TOTAL_COST Recall | 86.23% | 100.0% (12/12) | 85.67% | +0.56% |
| **Agnostic Recall (Tổng thể)** | **89.95%** | **100.0%** (38/38) | **89.53%** | **+0.42%** |
| • SELLER Agnostic | 95.27% | 100.0% | 95.09% | +0.18% |
| • ADDRESS Agnostic | 94.74% | 100.0% | 94.46% | +0.28% |
| • TIMESTAMP Agnostic | 83.67% | 100.0% | 83.16% | +0.51% |
| • TOTAL_COST Agnostic | 86.56% | 100.0% | 86.01% | +0.55% |

> **NHẬN XÉT KIỂM TOÁN D2:**  
> - Trên 6 ảnh bị rò rỉ từ tập train, YOLO26 đạt độ chính xác hoàn hảo **100.0% (38/38 bounding box)**.  
> - Tuy nhiên, do số lượng ảnh rò rỉ chỉ chiếm 6 / 170 ảnh (3.5% số ảnh, 3.9% số box), mức độ thổi phồng (Optimism Margin) trên Tập A là **rất nhỏ: chỉ +0.44% với Class-aware Recall và +0.42% với Agnostic Recall**.  
> - Điểm cốt lõi cần lưu ý trong báo cáo đồ án: Con số Recall ~89% của YOLO trên Tập A thực chất là hiệu năng trên **Validation Set**, và khi sang dữ liệu thực tế ngoài đời (Tập B), hiệu năng phát hiện sẽ có sự suy giảm tương ứng với phân phối thực tế.

---

## 3. CÂU HỎI 1: BỘ LUẬT HẬU XỬ LÝ HEURISTICS CỦA PIPELINE V4 (LAYOUTLMV3)

- **File chứa bộ luật chính:**  
  [`predict_v4_pipeline.py`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/predict_v4_pipeline.py#L76-L98) (dòng 76 - 98) và [`predict_v4_pipeline.py`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/predict_v4_pipeline.py#L278-L307) (dòng 278 - 307).  
  (Được gọi gián tiếp để chấm điểm trong `evaluate_v4_pipeline.py`).

- **Chi tiết các luật và trường áp dụng:**
  1. **Trường `TOTAL_COST` (Hàm `clean_total_cost`):**
     - **Luật 1 (Sửa lỗi ký tự OCR):** Thay thế chữ cái `O` hoặc `o` bị đọc nhầm thành chữ số `0` (`t = str(cost_str).replace("O", "0").replace("o", "0")`).
     - **Luật 2 (Regex định dạng tiền tệ):** Áp dụng regex `\d{1,3}(?:[.,\s]\d{2,3})+|\d{4,}` để bắt các chuỗi có định dạng tiền Việt Nam.
     - **Luật 3 (Vá lỗi cụt số 0):** Nếu đuôi chuỗi tiền có 2 chữ số sau dấu chấm/phẩy/cách (ví dụ `1.120.00` do OCR làm mất số 0 cuối), tự động bù thêm `'0'` thành `1.120.000` (`if re.search(r'[.,\s]\d{2}$', tok): tok += "0"`).
     - **Luật 4 (Ngưỡng giá trị hợp lý & chọn Max):** Lọc bỏ các số nhỏ hơn 1,000đ hoặc lớn hơn 99,999,999đ, sau đó chọn số tiền lớn nhất trong các ứng viên.
     - **Luật 5 (Fallback YOLO):** Nếu LayoutLMv3 không nhận diện được tiền hợp lệ, pipeline tự động lấy text từ các box được YOLO phát hiện mang nhãn `TOTAL_COST`.
  2. **Trường `TIMESTAMP` (Hàm `clean_timestamp`):**
     - **Luật 6 (Regex ngày tháng tiếng Việt):** Dùng biểu thức chính quy `DATE_RE = re.compile(r'(\d{4}[/\-]\d{1,2}[/\-]\d{1,2}|\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{1,2}\s*thg\s*\d{1,2}[, .\-]*\d{4})', re.I)` để bóc tách ngày sạch, loại bỏ các chữ thừa xung quanh.
     - **Luật 7 (Fallback YOLO):** Nếu LayoutLMv3 trả về rỗng hoặc không khớp ngày, tự động fallback sang lấy box có nhãn `TIMESTAMP` có confidence cao nhất từ YOLO detector.
  3. **Trường `SELLER` & `ADDRESS`:**
     - **Luật 8 (Fallback YOLO khi rỗng):** Nếu LayoutLMv3 hoàn toàn không trích xuất được ("Không tìm thấy"), tự động lấy text của box `SELLER` có confidence cao nhất từ YOLO và ghép các box `ADDRESS` từ YOLO.

---

## 4. CÂU HỎI 2: TRUY NGUỒN GỐC CON SỐ TRÊN TẬP B
**Con số cần truy vết:** `"TOTAL_COST 43.8%, TIMESTAMP 21.4%, SELLER CER 0.692, ADDRESS CER 0.889, 1.02 s/img"` trên Tập B.

- **Nguồn gốc sinh ra:**  
  Con số này sinh ra từ **lần chạy thử nghiệm đầu tiên của script `evaluate_v4_pipeline.py` trên 16 ảnh của Tập B**, được lưu trong file kết quả thô ban đầu [`evaluation/out/v4_B.json`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/evaluation/out/v4_B.json).
- **Cấu hình Pipeline tạo ra số liệu:**  
  Đó là cấu hình **Pipeline V4 thô (Raw LayoutLMv3 V4)**, cụ thể:
  - **Detector:** YOLO26 (`weights/best_yolo26.pt`, conf=0.5).
  - **OCR:** VietOCR Base Pretrained (`vgg_transformer.pth`).
  - **KIE:** LayoutLMv3 V4 (`best_model`) **trước khi tích hợp các luật hậu xử lý và fallback heuristics**.
- **Giải mã chi tiết từng thành phần số liệu:**
  1. **TOTAL_COST 43.8%:** LayoutLMv3 thô đoán đúng chính xác 7 trên 16 hóa đơn:
     $$\frac{7}{16} = 43.75\% \approx \mathbf{43.8\%}$$
     *(Sau khi bổ sung hàm regex `clean_total_cost` bù số 0 cụt, kết quả tăng lên 8/16 = 50.0%).*
  2. **TIMESTAMP 21.4%:** LayoutLMv3 thô chỉ đoán đúng 3 trên 14 hóa đơn có nhãn ngày:
     $$\frac{3}{14} = 21.428\% \approx \mathbf{21.4\%}$$
     *(Sau khi có regex làm sạch ngày tháng và fallback từ YOLO, kết quả tăng lên 6/14 = 42.9%).*
  3. **Tốc độ 1.02 s/ảnh:** Thời gian suy luận trung bình mỗi ảnh đo lần đầu trên GPU khi chưa tối ưu hóa pipeline và chưa chạy warm-up đủ số vòng lặp (về sau khi đo ổn định sau warm-up đạt 0.75 s/ảnh).
  4. **SELLER CER 0.692 & ADDRESS CER 0.889:** Đây chính là **cận trên của khoảng tin cậy 95% Bootstrap (Upper 95% CI)** của sai số CER trên Tập B khi không có bộ lọc (SELLER CER đạt $0.459 \; [0.252 - 0.692]$ và ADDRESS CER đạt $0.774 \; [0.579 - 0.889 / 0.930]$). Do Tập B mẫu số quá nhỏ ($n=16$), việc báo cáo số lẻ không kèm giải thích cận CI đã dẫn đến sự nhầm lẫn giữa giá trị trung bình và cận trên của khoảng tin cậy.

---

## 5. CÁC TỆP DỮ LIỆU ĐÃ TẠO MỚI (TRONG `audit_results/bbox_study_v2/`)
1. [`audit_results/bbox_study_v2/leakage_audit_c0.json`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study_v2/leakage_audit_c0.json): Dữ liệu đối soát mã băm rò rỉ YOLO26 trên train/val.
2. [`audit_results/bbox_study_v2/leakage_audit_d1.json`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study_v2/leakage_audit_d1.json): Dữ liệu kiểm toán rò rỉ VietOCR, SDMG-R, DBNet++, LayoutLMv3.
3. [`audit_results/bbox_study_v2/d2_dual_eval.json`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study_v2/d2_dual_eval.json): Dữ liệu tính toán chi tiết Class-aware và Agnostic Recall trước và sau khi lọc 6 ảnh trùng.
4. [`audit_results/bbox_study_v2/summary_d1_d2.md`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study_v2/summary_d1_d2.md): Báo cáo chi tiết toàn văn của đợt kiểm toán D1 và D2.
