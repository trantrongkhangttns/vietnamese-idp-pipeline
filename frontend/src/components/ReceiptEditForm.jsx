import { useState } from "react";
import { correctReceipt, submitReceipt } from "../api/client";

export default function ReceiptEditForm({ receipt, onChanged }) {
  const [form, setForm] = useState({
    seller: receipt.seller || "",
    address: receipt.address || "",
    timestamp_text: receipt.timestamp_text || "",
    total_cost: receipt.total_cost || "",
  });

  const handleSave = async () => {
    const res = await correctReceipt(receipt.id, form);
    onChanged(res.data);
  };

  const handleSubmit = async () => {
    await handleSave();
    const res = await submitReceipt(receipt.id);
    onChanged(res.data);
  };

  return (
    <div style={{ border: "1px solid #ccc", padding: 12, marginBottom: 12 }}>
      <img src={`http://localhost:8000/${receipt.image_path}`} alt="receipt" style={{ maxWidth: 200 }} />
      <div>
        <label>Tên cửa hàng: <input value={form.seller} onChange={(e) => setForm({ ...form, seller: e.target.value })} /></label>
        <label>Địa chỉ: <input value={form.address} onChange={(e) => setForm({ ...form, address: e.target.value })} /></label>
        <label>Ngày: <input value={form.timestamp_text} onChange={(e) => setForm({ ...form, timestamp_text: e.target.value })} /></label>
        <label>Số tiền: <input type="number" value={form.total_cost} onChange={(e) => setForm({ ...form, total_cost: e.target.value })} /></label>
      </div>
      <p>Trạng thái: <strong>{receipt.status}</strong></p>
      {receipt.policy_flags && receipt.policy_flags !== "[]" && (
        <p style={{ color: "red" }}>⚠ Cảnh báo: {receipt.policy_flags}</p>
      )}
      <button onClick={handleSave}>Lưu thay đổi</button>
      {receipt.status === "PENDING_CONFIRMATION" && <button onClick={handleSubmit}>Gửi duyệt</button>}
    </div>
  );
}