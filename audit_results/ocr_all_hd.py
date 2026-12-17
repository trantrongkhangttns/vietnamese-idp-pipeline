import os, glob, cv2
from PIL import Image
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor

config = Cfg.load_config_from_name('vgg_transformer')
config['device'] = 'cpu'
detector = Predictor(config)

hd_dir = 'dataset/Hd'
txt_files = sorted(glob.glob(os.path.join(hd_dir, 'hoad*.txt')))
if os.path.exists(os.path.join(hd_dir, 'hoan7.txt')) and os.path.join(hd_dir, 'hoan7.txt') not in txt_files:
    txt_files.append(os.path.join(hd_dir, 'hoan7.txt'))

print(f"Total txt files: {len(txt_files)}")
for t in txt_files:
    stem = os.path.splitext(os.path.basename(t))[0]
    im_path = None
    for ext in ['.jpg', '.webp', '.png', '.jpeg']:
        cand = os.path.join(hd_dir, stem + ext)
        if os.path.exists(cand): im_path = cand; break
    if not im_path:
        print(f"{stem}: NO IMAGE FOUND!")
        continue
    img = cv2.imread(im_path)
    h, w = img.shape[:2]
    print(f"\n=== {stem} (Image: {os.path.basename(im_path)}, W={w}, H={h}) ===")
    with open(t, encoding='utf-8') as f:
        for line_idx, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = max(0, int((xc - bw/2)*w))
                y1 = max(0, int((yc - bh/2)*h))
                x2 = min(w, int((xc + bw/2)*w))
                y2 = min(h, int((yc + bh/2)*h))
                crop = Image.fromarray(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
                text = detector.predict(crop)
                print(f"  Box {line_idx} (Cls {cls_id}): \"{text}\"")
