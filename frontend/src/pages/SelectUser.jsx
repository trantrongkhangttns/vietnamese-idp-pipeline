import { useNavigate } from "react-router-dom";

// Hardcode tạm vài user demo — khớp với dữ liệu seed sẵn trong DB
const USERS = [
  { id: 2, name: "Trần Khang", role: "EMPLOYEE" },
  { id: 1, name: "Quản lý Minh", role: "MANAGER" },
];

export default function SelectUser() {
  const navigate = useNavigate();

  const selectUser = (user) => {
    localStorage.setItem("currentUser", JSON.stringify(user));
    navigate(user.role === "MANAGER" ? "/approvals" : "/trips");
  };

  return (
    <div style={{ padding: 40 }}>
      <h2>Chọn tài khoản</h2>
      {USERS.map((u) => (
        <button key={u.id} onClick={() => selectUser(u)} style={{ display: "block", margin: "8px 0", padding: 12 }}>
          {u.name} ({u.role === "MANAGER" ? "Quản lý" : "Nhân viên"})
        </button>
      ))}
    </div>
  );
}