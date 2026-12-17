import axios from "axios";

const api = axios.create({ baseURL: "http://localhost:8000" });

export const createTrip = (data) => api.post("/trips", data);
export const listTrips = (employeeId) => api.get("/trips", { params: { employee_id: employeeId } });
export const getTripReceipts = (tripId) => api.get(`/trips/${tripId}/receipts`);
export const uploadReceipt = (tripId, file) => {
  const formData = new FormData();
  formData.append("file", file);
  return api.post(`/trips/${tripId}/receipts`, formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
};
export const correctReceipt = (receiptId, data) => api.patch(`/receipts/${receiptId}`, data);
export const submitReceipt = (receiptId) => api.post(`/receipts/${receiptId}/submit`);
export const listPendingApprovals = (managerId) => api.get("/approvals/pending", { params: { manager_id: managerId } });
export const approveReceipt = (receiptId, approverId, comment) =>
  api.post(`/receipts/${receiptId}/approve`, null, { params: { approver_id: approverId, comment } });
export const rejectReceipt = (receiptId, approverId, comment) =>
  api.post(`/receipts/${receiptId}/reject`, null, { params: { approver_id: approverId, comment } });
export const getTrip = (tripId) => api.get(`/trips/${tripId}`);
export default api;