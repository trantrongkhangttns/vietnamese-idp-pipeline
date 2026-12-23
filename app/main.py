# app/main.py
from fastapi import FastAPI, Depends, UploadFile, File, HTTPException
from sqlalchemy.orm import Session
import json
from datetime import datetime
from app.database import get_db, init_db
from app.models import Trip, Receipt, ApprovalLog, ReceiptStatus, TripStatus, User
from app.pipeline_v4 import process_receipt_array, load_models, get_active_mode
from app.policy import check_policy
from app.utils import save_image, parse_amount
import cv2
import numpy as np
import os
from fastapi.staticfiles import StaticFiles 
from fastapi.middleware.cors import CORSMiddleware
# Thêm vào đầu main.py hoặc 1 file schemas.py riêng
from pydantic import BaseModel
from datetime import datetime
from typing import Optional
class ApprovalAction(BaseModel):
    approver_id: int
    comment: Optional[str] = None
class TripCreate(BaseModel):
    employee_id: int
    purpose: str
    start_date: datetime
    end_date: datetime

class ReceiptUpdate(BaseModel):
    seller: Optional[str] = None
    address: Optional[str] = None
    timestamp_text: Optional[str] = None
    total_cost: Optional[float] = None
app = FastAPI(title="Hệ thống duyệt chi phí công tác nội bộ")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
os.makedirs("uploads", exist_ok=True)
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
@app.on_event("startup")
def startup():
    init_db()
    load_models()  # nạp YOLO26n + Base VietOCR 1 lần (mặc định P1')


@app.get("/health")
def health():
    return {"status": "ok", "mode": get_active_mode()}


# --- Nhân viên: tạo chuyến công tác ---
@app.post("/trips")
def create_trip(payload: TripCreate, db: Session = Depends(get_db)):
    trip = Trip(**payload.dict())
    db.add(trip)
    db.commit()
    db.refresh(trip)
    return trip


# --- Nhân viên: upload hóa đơn, chạy AI ---
@app.post("/trips/{trip_id}/receipts")
async def upload_receipt(trip_id: int, file: UploadFile = File(...), db: Session = Depends(get_db)):
    trip = db.query(Trip).get(trip_id)
    if not trip:
        raise HTTPException(404, "Không tìm thấy chuyến công tác")

    contents = await file.read()
    img_cv = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)

    image_path = save_image(img_cv, trip_id)  # lưu file, trả về đường dẫn
    extraction = process_receipt_array(img_cv)  # trả về dict 4 field, đúng pipeline đã có

    receipt = Receipt(
        trip_id=trip_id,
        image_path=image_path,
        seller=extraction.get("SELLER"),
        address=extraction.get("ADDRESS"),
        timestamp_text=extraction.get("TIMESTAMP"),
        total_cost=parse_amount(extraction.get("TOTAL_COST")),
        raw_extraction_json=json.dumps(extraction, ensure_ascii=False),
        status=ReceiptStatus.PENDING_CONFIRMATION,
    )
    db.add(receipt)
    db.commit()
    db.refresh(receipt)
    return receipt

# --- Nhân viên: sửa lại field nếu AI đọc sai ---
@app.patch("/receipts/{receipt_id}")
def correct_receipt(receipt_id: int, payload: ReceiptUpdate, db: Session = Depends(get_db)):
    receipt = db.query(Receipt).get(receipt_id)
    if not receipt:
        raise HTTPException(404, "Không tìm thấy hóa đơn")

    for field, value in payload.dict(exclude_unset=True).items():
        setattr(receipt, field, value)
    receipt.is_manually_corrected = True
    db.commit()
    return receipt

# --- Nhân viên: gửi duyệt — kích hoạt kiểm tra chính sách ---
@app.post("/receipts/{receipt_id}/submit")
def submit_receipt(receipt_id: int, db: Session = Depends(get_db)):
    receipt = db.query(Receipt).get(receipt_id)
    trip = receipt.trip

    flags = check_policy(receipt, trip)
    receipt.policy_flags = json.dumps(flags)
    receipt.status = ReceiptStatus.AUTO_FLAGGED if flags else ReceiptStatus.PENDING_APPROVAL
    db.commit()
    db.refresh(receipt)
    return receipt


# --- Quản lý: xem danh sách chờ duyệt ---
@app.get("/approvals/pending")
def list_pending(manager_id: int, db: Session = Depends(get_db)):
    return db.query(Receipt).join(Trip).filter(
        Trip.employee_id.in_(
            db.query(User.id).filter(User.manager_id == manager_id)
        ),
        Receipt.status.in_([ReceiptStatus.PENDING_APPROVAL, ReceiptStatus.AUTO_FLAGGED]),
    ).all()


# --- Quản lý: duyệt / từ chối ---
@app.post("/receipts/{receipt_id}/approve")
def approve_receipt(receipt_id: int, approver_id: int, comment: str = None, db: Session = Depends(get_db)):
    receipt = db.query(Receipt).get(receipt_id)
    receipt.status = ReceiptStatus.APPROVED
    db.add(ApprovalLog(receipt_id=receipt_id, approver_id=approver_id, action="APPROVED", comment=comment))
    db.commit()
    db.refresh(receipt)
    return receipt


@app.post("/receipts/{receipt_id}/reject")
def reject_receipt(receipt_id: int, approver_id: int, comment: str = None, db: Session = Depends(get_db)):
    receipt = db.query(Receipt).get(receipt_id)
    receipt.status = ReceiptStatus.REJECTED
    db.add(ApprovalLog(receipt_id=receipt_id, approver_id=approver_id, action="REJECTED", comment=comment))
    db.commit()
    db.refresh(receipt)
    return receipt


# --- Lịch sử ---
@app.get("/trips/{trip_id}/receipts")
def get_trip_receipts(trip_id: int, db: Session = Depends(get_db)):
    return db.query(Receipt).filter(Receipt.trip_id == trip_id).all()

@app.get("/trips")
def list_trips(employee_id: int, db: Session = Depends(get_db)):
    return db.query(Trip).filter(Trip.employee_id == employee_id).order_by(Trip.created_at.desc()).all()

@app.get("/trips/{trip_id}")
def get_trip(trip_id: int, db: Session = Depends(get_db)):
    trip = db.query(Trip).get(trip_id)
    if not trip:
        raise HTTPException(404, "Không tìm thấy chuyến công tác")
    return trip