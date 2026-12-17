# Hướng Dẫn Tái Lập Kết Quả Nghiên Cứu Bounding Box Detection
**Thư mục nghiên cứu:** `audit_results/bbox_study/`  
**Ngày thực hiện kiểm toán:** 10/11/2026

---

## 1. Môi Trường Thực Nghiệm & Phần Cứng

- **Hệ điều hành:** Windows 11 Home / Pro (x64)
- **CPU / GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM, Compute Capability 8.9)
- **CUDA / Driver:** CUDA 11.8 / Driver 550+
- **Python:** 3.10.x Virtual Environment (`c:\Users\Tran Khang\repos\Vietnamese_IDP_Pipeline\venv`)
- **Git State:** Repository đã khởi tạo, nhánh `master` (chưa commit lần đầu / uncommitted working tree).

### Danh mục thư viện chính:
```text
torch==2.7.1+cu118
ultralytics==8.4.147
opencv-python==5.0.0
shapely==2.1.2
scipy==1.15.3
pandas==2.2.3
numpy==1.26.4
matplotlib==3.10.0
```

---

## 2. Tham Số Khởi Chạy Của Các Detector

### 2.1. YOLO26 (`weights/best_yolo26.pt`)
- **Cấu trúc:** YOLOv11 nano backbone custom, 2.51M parameters.
- **Kích thước ảnh đầu vào (`imgsz`):** 640
- **Ngưỡng tin cậy (`conf`):** `0.35` (ngưỡng hoạt động mặc định của toàn bộ pipeline V4)
- **Ngưỡng NMS IoU:** `0.70` (mặc định Ultralytics)
- **Lớp phát hiện:** 4 lớp (`0: SELLER`, `1: ADDRESS`, `2: TIMESTAMP`, `3: TOTAL_COST`).

### 2.2. DBNet++ (`evaluation/raw/v2_A.json`, `v2_B.json`)
- **Cấu trúc:** ResNet50-dcnv2 + DBNet++ (MMOCR framework).
- **Phát hiện text mức từ (Raw Text):**
  - Text threshold: 0.3
  - Binarize box threshold: 0.6
  - Unclip ratio: 1.5
- **Bộ lọc vùng KIE:**
  - Nhãn được gán bởi mô hình quan hệ đồ thị **SDMG-R (KIEInferencer)**.
  - Điều kiện lọc: Các box có nhãn dự đoán `label in [0, 1, 2, 3]`.
  - Không sử dụng bất kỳ thông tin Ground Truth nào trong quá trình lọc.

### 2.3. Tham số kiểm định thống kê
- **Bootstrap iterations:** 1000 lần resample theo ảnh.
- **Random seed:** `42` (cố định để kết quả hoàn toàn xác định).
- **Kiểm định phi tham số:** Wilcoxon signed-rank test (two-sided) áp dụng trên số lượng box hit chênh lệch từng ảnh.

---

## 3. Các Lệnh Tái Lập (Reproduction Commands)

Tất cả các lệnh được thực thi từ thư mục gốc của repository: `c:\Users\Tran Khang\repos\Vietnamese_IDP_Pipeline`.

### Bước 0: Tái lập kiểm tra Gatekeeper
```powershell
.\venv\Scripts\python.exe compare_yolo_dbnet_detection.py
```
*Kết quả kỳ vọng:*
- Tập A: YOLO Pred 991, Trúng 859 (Prec 86.7%, Rec 89.9%); DBNet Raw Pred 19,373, Trúng 186 (Prec 1.0%, Rec 19.5%); DBNet KIE Pred 3,453, Trúng 162 (Prec 4.7%, Rec 17.0%).
- Tập B: YOLO Pred 65, Trúng 47 (Prec 72.3%, Rec 72.3%); DBNet Trúng 0 (Prec 0.0%, Rec 0.0%).

### Bước 1: Đo lường đa chiều công bằng (Pure IoU, Coverage 80%, Merged-IoU 50%)
```powershell
.\venv\Scripts\python.exe audit_results/bbox_study/eval_bbox_fair.py
```
*Đầu ra tạo thành:* `audit_results/bbox_study/raw_metrics.json` và biểu đồ PR `audit_results/bbox_study/yolo_pr_curve.png`.

### Bước 2 đến Bước 5: Phân loại lỗi, thống kê Bootstrap, đo kiến trúc và xuất biểu đồ
```powershell
.\venv\Scripts\python.exe audit_results/bbox_study/run_advanced_study.py
```
*Đầu ra tạo thành:*
- Bảng phân loại từng GT ($n=3,060$ dòng): `audit_results/bbox_study/per_gt.csv`
- Dữ liệu Bootstrap & Wilcoxon & Đối chứng kiến trúc: `audit_results/bbox_study/advanced_metrics.json`
- Hình định tính Tập A (8 ảnh chọn khách quan theo chênh lệch hit): `audit_results/bbox_study/figures/qualitative_setA.png`
- Hình định tính Tập B (Toàn bộ ảnh thực tế): `audit_results/bbox_study/figures/qualitative_setB.png`
- Biểu đồ phân bổ lỗi Error Taxonomy: `audit_results/bbox_study/figures/error_taxonomy.png`
- Biểu đồ Recall theo nhãn thực thể: `audit_results/bbox_study/figures/recall_by_class.png`
- Biểu đồ độ nhạy Recall theo IoU: `audit_results/bbox_study/figures/recall_vs_iou.png`
- Đường cong PR: `audit_results/bbox_study/figures/pr_curves.png`

---

## 4. Ghi Chú Kỹ Thuật Về Hạn Chế Không Thể Chạy Live
1. **MMOCR / MMCV live inference:** Gặp lỗi `ImportError: DLL load failed while importing _ext: The specified procedure could not be found` do binary C++ extension của `mmcv` được biên dịch sẵn cho phiên bản CUDA khác và không tương thích với Windows PyTorch hiện hành. Toàn bộ suy luận DBNet++ được truy xuất chính xác từ cache kết quả raw `v2_A.json` và `v2_B.json`.
2. **PaddleOCR:** Không có trong môi trường ảo của dự án.
3. **Huấn luyện lại 80 epochs cho YOLOv8/v10/v11:** Cần khoảng 7.3 giờ GPU liên tục. Báo cáo giữ nguyên tính trung thực, đối chứng trực tiếp các bản cân nặng hiện có trong `weights/` và chỉ rõ số epoch huấn luyện tương ứng.
