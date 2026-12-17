import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import SelectUser from "./pages/SelectUser";
import TripList from "./pages/TripList";
import TripDetail from "./pages/TripDetail";
import ApprovalQueue from "./pages/ApprovalQueue";

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<SelectUser />} />
        <Route path="/trips" element={<TripList />} />
        <Route path="/trips/:tripId" element={<TripDetail />} />
        <Route path="/approvals" element={<ApprovalQueue />} />
      </Routes>
    </BrowserRouter>
  );
}