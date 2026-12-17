import json
import os

def patch_json(json_path):
    if not os.path.exists(json_path):
        print(f"Bỏ qua (không tìm thấy): {json_path}")
        return
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    for item in data['data_list']:
        for inst in item['instances']:
            poly = inst['polygon']
            # Trích xuất tọa độ x và y từ mảng polygon [x1, y1, x2, y2, x3, y3, x4, y4]
            xs = poly[0::2]
            ys = poly[1::2]
            
            # Tính bounding box bao ngoài
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            
            # Bổ sung 2 trường MMOCR yêu cầu
            inst['bbox'] = [xmin, ymin, xmax, ymax]
            inst['bbox_label'] = 0  # 0 mặc định là class "text"
            
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"Đã vá thành công: {json_path}")

# Vá cho cả tập SROIE (Stage 1) và MC-OCR (Stage 2)
patch_json('dataset_v2/sroie/sroie_textdet_train.json')
patch_json('dataset_v2/mcocr/mcocr_textdet_train.json')
patch_json('dataset_v2/mcocr/mcocr_textdet_val.json')