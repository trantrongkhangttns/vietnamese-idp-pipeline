import { useState } from "react";
import { uploadReceipt } from "../api/client";

export default function ReceiptUpload({ tripId, onUploaded }) {
  const [uploading, setUploading] = useState(false);

  const handleFile = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setUploading(true);
    try {
      const res = await uploadReceipt(tripId, file);
      onUploaded(res.data);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  return (
    <div>
      {/* capture="environment" mở thẳng camera sau trên điện thoại, không cần app riêng */}
      <input type="file" accept="image/*" capture="environment" onChange={handleFile} disabled={uploading} />
      {uploading && <p>Đang xử lý ảnh...</p>}
    </div>
  );
}