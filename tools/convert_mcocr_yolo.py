import os
import json
import glob

CLASS_NAMES = {0: "SELLER", 1: "ADDRESS", 2: "TIMESTAMP", 3: "TOTAL_COST"}

def yolo_to_polygon(x_center, y_center, w, h, img_width, img_height):
    """Quy đổi YOLO box (normalize) -> 4 góc polygon tuyệt đối (pixel)."""
    abs_x = x_center * img_width
    abs_y = y_center * img_height
    abs_w = w * img_width
    abs_h = h * img_height

    x1, y1 = abs_x - abs_w / 2, abs_y - abs_h / 2  # trên-trái
    x2, y2 = abs_x + abs_w / 2, abs_y - abs_h / 2  # trên-phải
    x3, y3 = abs_x + abs_w / 2, abs_y + abs_h / 2  # dưới-phải
    x4, y4 = abs_x - abs_w / 2, abs_y + abs_h / 2  # dưới-trái

    return [x1, y1, x2, y2, x3, y3, x4, y4]


def convert_split(split: str, img_dir: str, label_dir: str, output_json: str):
    from PIL import Image

    data_list = []
    skipped_missing_img = 0
    skipped_bad_label = 0

    label_files = sorted(glob.glob(os.path.join(label_dir, "*.txt")))
    print(f"[{split}] Tổng số file nhãn: {len(label_files)}")

    for label_path in label_files:
        base_name = os.path.splitext(os.path.basename(label_path))[0]
        img_path = os.path.join(img_dir, f"{base_name}.jpg")

        if not os.path.exists(img_path):
            skipped_missing_img += 1
            continue

        with Image.open(img_path) as img:
            width, height = img.size

        instances = []
        with open(label_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                try:
                    cls_id = int(parts[0])
                    x_c, y_c, w, h = map(float, parts[1:])
                except ValueError:
                    skipped_bad_label += 1
                    continue

                if cls_id not in CLASS_NAMES:
                    skipped_bad_label += 1
                    continue

                polygon = yolo_to_polygon(x_c, y_c, w, h, width, height)

                instances.append({
                    "polygon": polygon,
                    "text": "",              # MC-OCR YOLO label không có sẵn transcript, để trống
                    "ignore": False,
                    "kie_label": CLASS_NAMES[cls_id],  # giữ lại field ngữ nghĩa cho KIE dùng sau
                })

        if not instances:
            skipped_bad_label += 1
            continue

        data_list.append({
            "img_path": f"images/{base_name}.jpg",
            "height": height,
            "width": width,
            "instances": instances,
        })

    output = {
        "metainfo": {"dataset_type": "TextDetDataset", "task_name": "textdet", "category": [{"id": 0, "name": "text"}]},
        "data_list": data_list,
    }

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)

    print(f"[{split}] ✅ Convert thành công: {len(data_list)} ảnh")
    print(f"[{split}] ⚠️ Bỏ qua (thiếu ảnh): {skipped_missing_img}")
    print(f"[{split}] ⚠️ Bỏ qua (nhãn lỗi/rỗng): {skipped_bad_label}")
    return len(data_list), skipped_missing_img, skipped_bad_label


# Chạy cho cả train và val — giữ đúng split đã có, không random lại
convert_split(
    "train",
    img_dir="dataset/images/train",
    label_dir="dataset/labels/train",
    output_json="dataset_v2/mcocr/mcocr_textdet_train.json",
)
convert_split(
    "val",
    img_dir="dataset/images/val",
    label_dir="dataset/labels/val",
    output_json="dataset_v2/mcocr/mcocr_textdet_val.json",
)