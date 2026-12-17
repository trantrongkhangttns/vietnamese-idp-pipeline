import { useEffect, useState } from "react";
import { useParams, Link } from "react-router-dom";
import { getTrip, getTripReceipts } from "../api/client";
import ReceiptUpload from "../components/ReceiptUpload";
import ReceiptEditForm from "../components/ReceiptEditForm";

export default function TripDetail() {
  const { tripId } = useParams();
  const [trip, setTrip] = useState(null);
  const [receipts, setReceipts] = useState([]);
  const [loading, setLoading] = useState(true);

  const fetchAll = async () => {
    const [tripRes, receiptsRes] = await Promise.all([
      getTrip(tripId),
      getTripReceipts(tripId),
    ]);
    setTrip(tripRes.data);
    setReceipts(receiptsRes.data);
    setLoading(false);
  };

  useEffect(() => {
    fetchAll();
  }, [tripId]);

  // Sau khi upload xong 1 hóa đơn mới, thêm nó vào danh sách ngay, không cần fetch lại toàn bộ
  const handleUploaded = (newReceipt) => {
    setReceipts((prev) => [...prev, newReceipt]);
  };

  // Sau khi sửa/gửi duyệt 1 hóa đơn, cập nhật đúng đúng item đó trong danh sách
  const handleReceiptChanged = (updatedReceipt) => {
    setReceipts((prev) =>
      prev.map((r) => (r.id === updatedReceipt.id ? updatedReceipt : r))
    );
  };

  const totalAmount = receipts.reduce((sum, r) => sum + (r.total_cost || 0), 0);

  if (loading) return <p style={{ padding: 24 }}>Đang tải...</p>;
  if (!trip) return <p style={{ padding: 24 }}>Không tìm thấy chuyến công tác.</p>;

  return (
    <div style={{ padding: 24 }}>
    <div style={{ marginBottom: 16 }}>
  <Link to="/trips">← Quay lại danh sách chuyến công tác</Link>
  {" | "}
  <Link to="/">Đổi tài khoản</Link>
</div>
      <h2>{trip.purpose}</h2>
      <p>
        {trip.start_date.slice(0, 10)} → {trip.end_date.slice(0, 10)} —{" "}
        <strong>{trip.status}</strong>
      </p>
      <p>Tổng chi phí hiện tại: <strong>{totalAmount.toLocaleString()}đ</strong></p>

      <h3>Thêm hóa đơn mới</h3>
      <ReceiptUpload tripId={tripId} onUploaded={handleUploaded} />

      <h3 style={{ marginTop: 24 }}>Danh sách hóa đơn ({receipts.length})</h3>
      {receipts.length === 0 && <p>Chưa có hóa đơn nào trong chuyến này.</p>}
      {receipts.map((r) => (
        <ReceiptEditForm key={r.id} receipt={r} onChanged={handleReceiptChanged} />
      ))}
    </div>
  );
}