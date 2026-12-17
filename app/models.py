# app/models.py
from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Enum, Text, Boolean
from sqlalchemy.orm import relationship, declarative_base
import enum
import datetime

Base = declarative_base()


class UserRole(str, enum.Enum):
    EMPLOYEE = "EMPLOYEE"
    MANAGER = "MANAGER"


class TripStatus(str, enum.Enum):
    OPEN = "OPEN"
    SUBMITTED = "SUBMITTED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class ReceiptStatus(str, enum.Enum):
    UPLOADED = "UPLOADED"
    PROCESSING = "PROCESSING"
    PENDING_CONFIRMATION = "PENDING_CONFIRMATION"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    AUTO_FLAGGED = "AUTO_FLAGGED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    email = Column(String, unique=True, nullable=False)
    role = Column(Enum(UserRole), nullable=False, default=UserRole.EMPLOYEE)
    manager_id = Column(Integer, ForeignKey("users.id"), nullable=True)


class Trip(Base):
    __tablename__ = "trips"
    id = Column(Integer, primary_key=True)
    employee_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    purpose = Column(String, nullable=False)
    start_date = Column(DateTime, nullable=False)
    end_date = Column(DateTime, nullable=False)
    status = Column(Enum(TripStatus), default=TripStatus.OPEN)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    receipts = relationship("Receipt", back_populates="trip")


class Receipt(Base):
    __tablename__ = "receipts"
    id = Column(Integer, primary_key=True)
    trip_id = Column(Integer, ForeignKey("trips.id"), nullable=False)
    image_path = Column(String, nullable=False)

    seller = Column(String, nullable=True)
    address = Column(String, nullable=True)
    timestamp_text = Column(String, nullable=True)
    total_cost = Column(Float, nullable=True)

    raw_extraction_json = Column(Text, nullable=True)  # lưu nguyên output AI gốc, trước khi nhân viên sửa
    is_manually_corrected = Column(Boolean, default=False)
    policy_flags = Column(Text, nullable=True)  # JSON list các cờ vi phạm, VD ["OVER_LIMIT", "DATE_OUT_OF_RANGE"]

    status = Column(Enum(ReceiptStatus), default=ReceiptStatus.UPLOADED)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    trip = relationship("Trip", back_populates="receipts")


class ApprovalLog(Base):
    __tablename__ = "approval_logs"
    id = Column(Integer, primary_key=True)
    receipt_id = Column(Integer, ForeignKey("receipts.id"), nullable=False)
    approver_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    action = Column(String, nullable=False)  # APPROVED / REJECTED / REQUEST_CHANGES
    comment = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)