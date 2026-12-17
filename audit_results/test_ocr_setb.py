import cv2, json, os
from PIL import Image
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor

config = Cfg.load_config_from_name('vgg_transformer')
config['device'] = 'cpu'
detector = Predictor(config)

# 1. OCR GT boxes from dataset/Hd/hoadon1.webp
im_hd = cv2.imread('dataset/Hd/hoadon1.webp')
h, w = im_hd.shape[:2]
print('=== OCR ON dataset/Hd/hoadon1.webp GT BOXES ===')
with open('dataset/Hd/hoadon1.txt') as f:
    for line in f:
        cls, xc, yc, bw, bh = map(float, line.split())
        x1 = max(0, int((xc - bw/2)*w))
        y1 = max(0, int((yc - bh/2)*h))
        x2 = min(w, int((xc + bw/2)*w))
        y2 = min(h, int((yc + bh/2)*h))
        crop = Image.fromarray(cv2.cvtColor(im_hd[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
        text = detector.predict(crop)
        print(f'  Cls {int(cls)} [{x1},{y1},{x2},{y2}]: "{text}"')

# 2. OCR DBNet++ boxes from evaluation/set_b/hoadon1.jpg
v2_b = json.load(open('evaluation/raw/v2_B.json', encoding='utf-8'))
im_b = cv2.imread('evaluation/set_b/hoadon1.jpg')
hb, wb = im_b.shape[:2]
print('\n=== OCR ON evaluation/set_b/hoadon1.jpg DBNET++ KIE BOXES ===')
annos = v2_b['hoadon1.jpg']['annotations']
labels = v2_b['hoadon1.jpg']['labels']
for a, l in zip(annos, labels):
    if l in [0, 1, 2, 3]:
        b = [int(x) for x in a['bbox']]
        crop = Image.fromarray(cv2.cvtColor(im_b[max(0,b[1]):min(hb,b[3]), max(0,b[0]):min(wb,b[2])], cv2.COLOR_BGR2RGB))
        text = detector.predict(crop)
        print(f'  DBNet++ Label {l} {b}: "{text}"')
