# Báo Cáo Điều Tra Kiểm Toán: Rò Rỉ Dữ Liệu Huấn Luyện (Bước C0)
**Thư mục nghiên cứu:** `audit_results/bbox_study_v2/`  
**Ngày thực hiện kiểm toán:** 11/11/2026  
**Trạng thái:** Hoàn tất kiểm tra C0. **Dừng khẩn cấp báo cáo rò rỉ dữ liệu huấn luyện để xin ý kiến chỉ đạo.**

---

## 1. Cấu Hình Huấn Luyện Của YOLO26 (`train-10` & `train-11`)
- Kiểm tra file `runs/detect/train-10/args.yaml` và `runs/detect/train-11/args.yaml`:
  - Tham số cấu hình dữ liệu: `data: dataset/data.yaml`
  - Nội dung file `dataset/data.yaml`:
    ```yaml
    path: ./dataset
    train: images/train  # 997 ảnh
    val: images/val      # 173 ảnh
    names:
      0: SELLER
      1: ADDRESS
      2: TIMESTAMP
      3: TOTAL_COST
    ```

---

## 2. Kết Quả Kiểm Tra Trùng Khớp Bằng Mã Băm (SHA-256 & dHash 16x16)

Đối chiếu toàn bộ ảnh đánh giá với 997 ảnh `train` và 173 ảnh `val` của YOLO:

### 2.1. Tập A (170 ảnh đánh giá MC-OCR trong `val/`)
- Toàn bộ 170 ảnh nằm trong thư mục `dataset/images/val/`.
- Phát hiện **8 ảnh** có nội dung trùng lặp (SHA-256 exact) với các ảnh khác trong `dataset/images/train/` (do bản thân tập dữ liệu gốc MC-OCR có các hóa đơn cùng loại được chụp/scan nhiều lần).

### 2.2. Thư mục `evaluation/set_b/` (16 ảnh hóa đơn thực tế của Pipeline)
- ✅ **HOÀN TOÀN TRONG SẠCH (0/16 ảnh trùng lặp):**
  - Không có bất kỳ ảnh nào trong `evaluation/set_b/` xuất hiện trong `train` hoặc `val` của YOLO.
  - Đây là tập kiểm thử thực tế độc lập (Unseen Test Set) 100%.

### 2.3. Thư mục `dataset/Hd/` (17 ảnh dùng làm "Tập B-bbox")
- 🚨 **PHÁT HIỆN RÒ RỈ DỮ LIỆU CỰC KỲ NGHIÊM TRỌNG (DATA CONTAMINATION):**
  - **14 / 17 ảnh của `dataset/Hd` (chiếm 51/65 GT boxes = 78.5% dữ liệu) TRÙNG CHÍNH XÁC 100% SHA-256 VỚI ẢNH TRONG TẬP TRAIN (`dataset/images/train/`)!**
    - `hoadon.jpg` $\rightarrow$ `train/hoadon.jpg`
    - `hoadon1.webp` $\rightarrow$ `train/hoadon1.webp`
    - `hoadon2.jpg` $\rightarrow$ `train/hoadon2.jpg`
    - `hoadon3.jpg` $\rightarrow$ `train/hoadon3.jpg`
    - `hoadon4.jpg` $\rightarrow$ `train/hoadon4.jpg`
    - `hoadon5.webp` $\rightarrow$ `train/hoadon5.webp`
    - `hoan7.jpg` $\rightarrow$ `train/hoan7.jpg`
    - `hoadon8.jpg` $\rightarrow$ `train/hoadon8.jpg`
    - `hoadon9.png` $\rightarrow$ `train/hoadon9.png`
    - `hoadon11.webp` $\rightarrow$ `train/hoadon11.webp`
    - `hoadon12.jpg` $\rightarrow$ `train/hoadon12.jpg`
    - `hoadon14.jpg` $\rightarrow$ `train/hoadon14.jpg`
    - `hoadon16.jpg` $\rightarrow$ `train/hoadon16.jpg`
    - `hoadon17.jpg` $\rightarrow$ `train/hoadon17.jpg`
  - **3 / 17 ảnh còn lại của `dataset/Hd` (14/65 GT boxes = 21.5% dữ liệu) trùng SHA-256 với ảnh trong tập Val (`dataset/images/val/`):**
    - `hoadon6.webp` $\rightarrow$ `val/hoadon6.webp`
    - `hoadon13.jpg` $\rightarrow$ `val/hoadon13.jpg`
    - `hoadon15.jpg` $\rightarrow$ `val/hoadon15.jpg`

---

## 3. Ảnh Hưởng Lên Chỉ Số Recall Của YOLO Trên Tập B-bbox

Khi chuẩn bị dữ liệu cho `train-10` và `train-11`, toàn bộ 17 ảnh của `dataset/Hd` đã được đưa vào bộ dữ liệu huấn luyện của YOLO (14 ảnh vào `train`, 3 ảnh vào `val`). Mô hình YOLO26 đã được huấn luyện qua **80 epochs** trên chính các ảnh này!

Khi tách riêng hiệu năng của YOLO26 trên 14 ảnh `train` và 3 ảnh `val`:
- **Trên 14 ảnh đã học trong tập Train ($n=51$ GT boxes):**
  - Bắt trúng: 36 / 51 box $\rightarrow$ **Recall = 70.6%**.
- **Trên 3 ảnh chưa học trong tập Val ($n=14$ GT boxes):**
  - Bắt trúng: 5 / 14 box $\rightarrow$ **Recall sụt giảm nghiêm trọng xuống chỉ còn 35.7%** (giảm một nửa!).

> **KẾT LUẬN KIỂM TOÁN VỀ YOLO:**  
> Con số Recall 72.3% (Agnostic) hay 63.1% (Class-aware) của YOLO26 trên Tập B-bbox trong báo cáo cũ là **kết quả bị thổi phồng do rò rỉ dữ liệu huấn luyện (Train-Test Contamination)**. Mô hình chỉ "học vẹt" (overfit) trên 14 ảnh quen thuộc trong tập train, và khi gặp ảnh chưa học trong tập val, độ chính xác sụt giảm chỉ còn ~35%.

---

## 4. Quyết Định Của Người Dùng & Các Bước Tiếp Theo (D1, D2)
- Theo chỉ đạo của bạn: **KHÔNG chạy C1 trên `dataset/Hd`** vì 14/17 ảnh đã bị rò rỉ vào tập train của YOLO26. Bạn sẽ tự gán nhãn bbox chuẩn cho 16 ảnh thực tế của `evaluation/set_b` (tập 100% sạch).
- Trong lúc chờ, đã hoàn thành toàn bộ các bước kiểm toán chỉ đọc D1, D2 và giải đáp 2 câu hỏi truy nguồn.
- Chi tiết toàn văn xem tại: [`audit_results/bbox_study_v2/summary_d1_d2.md`](file:///c:/Users/Tran%20Khang/repos/Vietnamese_IDP_Pipeline/audit_results/bbox_study_v2/summary_d1_d2.md).
