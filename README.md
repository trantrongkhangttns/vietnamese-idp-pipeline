# Trích xuất thông tin hóa đơn tiếng Việt (Vietnamese IDP Pipeline)

Hệ thống trích xuất 4 trường thông tin trên hóa đơn tiếng Việt (`SELLER`, `ADDRESS`, `TIMESTAMP`, `TOTAL_COST`) sử dụng **YOLO26n**, **Base VietOCR** và tùy chọn **LayoutLMv3** + hậu xử lý.

## Cấu trúc thư mục chính
- `demo_app.py` — Giao diện Gradio demo (chọn `P1'` hoặc `P3`, hiển thị bbox, bảng 4 trường, JSON & độ trễ từng bước).
- `demo_examples/` — 4 ảnh hóa đơn mẫu dùng cho demo.
- `app/` — Backend FastAPI và các module pipeline (`pipeline.py`, `pipeline_v1.py`, `main.py`).
- `predict_v4_pipeline.py`, `predict_v4_vietocr.py` — Script suy luận pipeline V4.
- `audit_results/final_v2/` — Báo cáo đánh giá, thống kê, hình debug và script ablation (`predict_v4_ablation.py`, `summary.md`).
- `runs_v2/v2_v26n_s0/weights/best.pt` — Trọng số YOLO26n sử dụng cho `demo_app.py`.
- `dockerfile`, `requirements.txt`, `expense_system.db` — Cấu hình triển khai và CSDL.

## Cài đặt
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

## Chạy Demo (Gradio)
```powershell
.\venv\Scripts\python.exe demo_app.py
```
Truy cập trình duyệt tại: `http://127.0.0.1:7860`

## Chạy Backend API (FastAPI)
```powershell
.\venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```
