import os, cv2, json
from PIL import Image
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor

config = Cfg.load_config_from_name('vgg_transformer')
config['device'] = 'cpu'
detector = Predictor(config)

set_b_dir = 'evaluation/set_b'
hd_dir = 'dataset/Hd'

print("=== OCR ON FIRST 300 PIXELS (HEADER) OF BOTH FOLDERS ===")
for i in range(1, 17):
    name = f"hoadon{i}"
    p_b = os.path.join(set_b_dir, f"{name}.jpg")
    p_hd = None
    for ext in ['.jpg', '.webp', '.png', '.jpeg']:
        cand = os.path.join(hd_dir, f"{name}{ext}")
        if os.path.exists(cand): p_hd = cand; break
    if not p_hd and name == 'hoadon7':
        p_hd = os.path.join(hd_dir, 'hoan7.jpg')

    ocr_b, ocr_hd = "N/A", "N/A"
    if os.path.exists(p_b):
        im_b = cv2.imread(p_b)
        h, w = im_b.shape[:2]
        crop_b = Image.fromarray(cv2.cvtColor(im_b[:min(h, 400), :], cv2.COLOR_BGR2RGB))
        ocr_b = detector.predict(crop_b)

    if p_hd and os.path.exists(p_hd):
        im_hd = cv2.imread(p_hd)
        h, w = im_hd.shape[:2]
        crop_hd = Image.fromarray(cv2.cvtColor(im_hd[:min(h, 400), :], cv2.COLOR_BGR2RGB))
        ocr_hd = detector.predict(crop_hd)

    print(f"[{i:02d}] {name}:")
    print(f"     set_b : {ocr_b}")
    print(f"     Hd    : {ocr_hd}")
