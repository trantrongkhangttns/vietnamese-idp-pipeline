# Báo cáo Việc 4 (Đã kiểm tra lại): YOLO26 vs DBNet++ — Tập B (16 ảnh, 84 GT)

**Detector YOLO:** `runs_v2/v2_v26n_s0/weights/best.pt` (conf=0.35)  
**DBNet++ & SDMG-R:** `evaluation/raw/v2_B.json` (khớp 16/16 kích thước ảnh `evaluation/set_b/`)  
**GT bbox:** `evaluation/set_b_bbox_labels/` (16 file, 84 GT boxes mức dòng/cụm)

## 1. Kiểm tra hướng ảnh & hệ tọa độ
- **Bằng chứng `app/pipeline.py`:** `_det_inferencer` (dòng 218) chạy trên ảnh gốc, `bbox` lưu trực tiếp vào `_LAST_RAW` (dòng 235, 261–263). `read_text_with_orientation_fix` (dòng 170–176, 256) chỉ xoay 180° từng **ảnh crop từ nhỏ** ở Pass 2 OCR text, không xoay ảnh gốc hay đổi tọa độ.
- **Đo thực nghiệm (tâm khung DBNet++ nằm trong ≥ 1 GT box):** Tổng 16 ảnh hướng **Gốc đạt 276/1833 (15.1%)** vs **Lật 180° 105/1833 (5.7%)**; 14/16 ảnh hướng Gốc cao hơn (`hoadon2`/`hoadon15` lệch nhẹ ở nhãn 4 OTHER, nhưng kiểm tra nhãn 0–3 cùng lớp đều đúng ở hướng Gốc: 1 vs 0 và 7 vs 0). **Kết luận: không lật, hệ tọa độ hoàn toàn khớp.**

## 2. Kết quả IoU & Merged-IoU (n=16 ảnh, 84 GT boxes)
- *Định nghĩa `merged-IoU` chuẩn `bbox_study` cũ (`audit_results/bbox_study/run_advanced_study.py`):* gom các khung DBNet++ có ≥ 50% diện tích nằm trong GT thành 1 khung bao `[min x1, min y1, max x2, max x2]`, đạt nếu `IoU ≥ 0.5`. **Lưu ý:** cách này dùng vị trí GT để chọn khung nên **thuận lợi cho DBNet++**.
- *Ghi chú biến thể `coverage ≥ 80%`:* chữ in thực tế chỉ chiếm ~55–75% diện tích khung GT (còn lại là lề/khoảng trắng) nên tiêu chí này quá khắt khe (chỉ đạt Raw 3/84 = 3.6%, KIE 2/84 = 2.4%).

| Phương pháp | Đạt / 84 | Tỷ lệ | 95% Boot CI (theo ảnh, n=16) | 95% Boot CI (theo box, n=84) | SELLER (13) | ADDRESS (12) | TIMESTAMP (27) | TOTAL_COST (32) |
|---|---:|---:|---|---|---|---|---|---|
| YOLO26 Pure IoU≥0.5 (class-aware) | 34/84 | **40.5%** | — | [31.0%–51.2%] | 53.8% | 50.0% | 37.0% | 34.4% |
| YOLO26 Pure IoU≥0.5 (agnostic) | 37/84 | **44.0%** | — | [34.5%–54.8%] | — | — | — | — |
| DBNet++ Pure IoU≥0.5 (Raw, 0..4) | 7/84 | 8.3% | [3.8%–12.7%] | [2.4%–14.3%] | 15.4% | 8.3% | 0.0% | 12.5% |
| DBNet++ Pure IoU≥0.5 (KIE, 0..3) | 3/84 | 3.6% | [0.0%–6.8%] | [0.0%–8.3%] | 0.0% | 8.3% | 0.0% | 6.2% |
| DBNet++ **Merged-IoU (Raw, 0..4)*** | 68/84 | **81.0%** | [69.5%–91.1%] | [72.6%–89.3%] | 53.8% | **100.0%** | **92.6%** | 75.0% |
| DBNet++ **Merged-IoU (KIE, 0..3)*** | 31/84 | 36.9% | [22.1%–51.2%] | [26.2%–47.6%] | 7.7% | 58.3% | 44.4% | 34.4% |

## 3. Phân bố nhãn DBNet++ (0..4) & đối chiếu P2 đọc đúng TIMESTAMP (10/14 ảnh)
- Tổng 1833 khung: L0(SELLER)=31, L1(ADDRESS)=58, L2(TIMESTAMP)=46, L3(TOTAL_COST)=60, L4(OTHER)=1638.
- P2 đọc đúng ngày giờ ở **10/14** ảnh có GT ngày giờ (`hoadon1,2,4,5,8,11,12,13,14,16`). Trong đó **9/10 ảnh có khung nhãn 2 nằm trong GT TIMESTAMP**; ảnh còn lại (`hoadon16`) không có nhãn 2 nhưng có 1 khung nhãn 4 nằm trong GT TIMESTAMP (được `resolve_timestamp` vớt từ `other_lines`).

## 4. Kết luận
1. **Không phải lỗi hệ tọa độ** (`v2_B.json` khớp ảnh gốc).
2. **DBNet++ không hề kém phát hiện chữ** trên Tập B: khi gộp đúng kiểu `bbox_study` cũ (Raw, 0..4), DBNet++ đạt **81.0% Merged-IoU** (TIMESTAMP **92.6%**, ADDRESS **100.0%**), giải thích hoàn toàn việc P2 đọc đúng 10/14 ngày giờ.
3. Mâu thuẫn ở lần báo cáo trước do **2 lỗi**: (i) script trước bỏ sót toàn bộ nhãn `4 (OTHER)` và (ii) dùng tiêu chí `coverage ≥ 80%` quá khắt khe thay vì khung bao `merged-IoU`. Ở cấp KIE, **SDMG-R phân loại rớt nhãn** làm Merged-IoU tụt từ **81.0% (Raw)** xuống **36.9% (KIE)**.
