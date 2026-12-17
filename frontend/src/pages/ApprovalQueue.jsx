import { useEffect, useState } from "react";
import { listPendingApprovals, approveReceipt, rejectReceipt } from "../api/client";

export default function ApprovalQueue() {
  const user = JSON.parse(localStorage.getItem("currentUser"));
  const [receipts, setReceipts] = useState([]);
  const [comment, setComment] = useState("");

  const fetchQueue = () => listPendingApprovals(user.id).then((res) => setReceipts(res.data));
  useEffect(() => { fetchQueue(); }, []);

  const handleAction = async (id, action) => {
    if (action === "approve") await approveReceipt(id, user.id, comment);
    else await rejectReceipt(id, user.id, comment);
    setComment("");
    fetchQueue();
  };

  return (
    <div style={{ padding: 24 }}>
      <h2>Hàng chờ duyệt</h2>
      {receipts.map((r) => (
        <div key={r.id} style={{ border: "1px solid #ccc", padding: 12, marginBottom: 12 }}>
          <img src={`http://localhost:8000/${r.image_path}`} style={{ maxWidth: 200 }} />
          <p><strong>{r.seller}</strong> — {r.total_cost?.toLocaleString()}đ — {r.timestamp_text}</p>
          {r.status === "AUTO_FLAGGED" && <p style={{ color: "red" }}>⚠ {r.policy_flags}</p>}
          <input placeholder="Ghi chú" value={comment} onChange={(e) => setComment(e.target.value)} />
          <button onClick={() => handleAction(r.id, "approve")}>Duyệt</button>
          <button onClick={() => handleAction(r.id, "reject")}>Từ chối</button>
        </div>
      ))}
    </div>
  );
}