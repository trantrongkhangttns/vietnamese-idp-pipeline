import shutil, os, json

def copy_images_for_dataset(json_path, src_img_dir, dst_root):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    # Đưa tất cả vào thư mục 'images' nằm ngang hàng với file JSON
    dst_img_dir = os.path.join(dst_root, "images")
    os.makedirs(dst_img_dir, exist_ok=True)

    copied, missing = 0, 0
    for item in data["data_list"]:
        img_name = os.path.basename(item["img_path"])
        src = os.path.join(src_img_dir, img_name)
        dst = os.path.join(dst_img_dir, img_name)
        
        # Nếu không có file .jpg, thử tìm .png (phòng hờ MC-OCR có ảnh PNG)
        if not os.path.exists(src):
            src_png = os.path.join(src_img_dir, img_name.replace('.jpg', '.png'))
            if os.path.exists(src_png):
                src = src_png
                
        if os.path.exists(src):
            if not os.path.exists(dst):
                shutil.copy(src, dst)
            copied += 1
        else:
            missing += 1

    print(f"Hoàn tất copy vào {dst_img_dir}: Thành công {copied} ảnh, Thiếu {missing} ảnh.")

print("1. Đang copy ảnh SROIE (Pre-train)...")
copy_images_for_dataset(
    json_path="dataset_v2/sroie/sroie_textdet_train.json",
    src_img_dir="dataset/sroie/SROIE2019/0325updated.task1train(626p)",
    dst_root="dataset_v2/sroie"
)

print("\n2. Đang copy ảnh MC-OCR Train (Fine-tune)...")
copy_images_for_dataset(
    json_path="dataset_v2/mcocr/mcocr_textdet_train.json",
    src_img_dir="dataset/images/train",
    dst_root="dataset_v2/mcocr"
)

print("\n3. Đang copy ảnh MC-OCR Val (Đánh giá)...")
copy_images_for_dataset(
    json_path="dataset_v2/mcocr/mcocr_textdet_val.json",
    src_img_dir="dataset/images/val",
    dst_root="dataset_v2/mcocr"
)