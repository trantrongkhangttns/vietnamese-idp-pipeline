# Chạy 1 lần, script riêng hoặc thêm vào init_db()
from app.database import SessionLocal, init_db
from app.models import User, UserRole

init_db()
db = SessionLocal()

if not db.query(User).first():
    db.add(User(id=1, name="Quản lý Minh", email="minh@company.com", role=UserRole.MANAGER))
    db.add(User(id=2, name="Trần Khang", email="khang@company.com", role=UserRole.EMPLOYEE, manager_id=1))
    db.commit()
    print("Đã seed user")
else:
    print("Đã có user, bỏ qua")