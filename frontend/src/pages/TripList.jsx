import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { createTrip, listTrips } from "../api/client";

export default function TripList() {
  const user = JSON.parse(localStorage.getItem("currentUser"));
  const navigate = useNavigate();
  const [trips, setTrips] = useState([]);
  const [form, setForm] = useState({ purpose: "", start_date: "", end_date: "" });

  const fetchTrips = () => listTrips(user.id).then((res) => setTrips(res.data));

  useEffect(() => { fetchTrips(); }, []);

  const handleCreate = async (e) => {
  e.preventDefault();
  try {
    await createTrip({ employee_id: user.id, ...form });
    setForm({ purpose: "", start_date: "", end_date: "" });
    fetchTrips();
  } catch (err) {
    alert("Tạo chuyến thất bại: " + (err.response?.data?.detail || err.message));
  }
};
  
  return (
    <div style={{ padding: 24 }}>
      <h2>Chuyến công tác của {user.name}</h2>

      <form onSubmit={handleCreate} style={{ marginBottom: 24 }}>
        <input placeholder="Mục đích" value={form.purpose}
               onChange={(e) => setForm({ ...form, purpose: e.target.value })} required />
        <input type="date" value={form.start_date}
               onChange={(e) => setForm({ ...form, start_date: e.target.value })} required />
        <input type="date" value={form.end_date}
               onChange={(e) => setForm({ ...form, end_date: e.target.value })} required />
        <button type="submit">Tạo chuyến mới</button>
      </form>

      <ul>
        {trips.map((t) => (
          <li key={t.id} onClick={() => navigate(`/trips/${t.id}`)} style={{ cursor: "pointer", padding: 8 }}>
            <strong>{t.purpose}</strong> — {t.start_date.slice(0,10)} → {t.end_date.slice(0,10)} — <em>{t.status}</em>
          </li>
        ))}
      </ul>
    </div>
  );
}