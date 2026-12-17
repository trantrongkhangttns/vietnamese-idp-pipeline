import sys, os, json, re, io, base64, html
sys.path.insert(0, os.getcwd())
from PIL import Image, ImageOps
from evaluation.common import *

system = sys.argv[1] if len(sys.argv) > 1 else "v1"
gts = load_gt_B()
out = json.load(open(f"evaluation/out/{system}_B.json", encoding="utf-8"))
NOTES = {
    "hoadon5.jpg": "Chọn nhầm 'Thành tiền' (trước phí dịch vụ)",
    "hoadon7.jpg": "Chọn nhầm tiền hàng (chưa cộng phí dịch vụ)",
}  # bạn bổ sung nguyên nhân cho các ảnh khác

def thumb(name, w=190):
    p = os.path.join("evaluation/set_b", name)
    if not os.path.exists(p):
        return ""
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    im.thumbnail((w, int(w * 1.8)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

def g_text(pred, gt):
    if not gt: return "na"
    if not pred: return "none"
    c = cer(pred, gt)
    return "ok" if c <= 0.15 else ("near" if c <= 0.5 else "bad")

def g_total(pred, gt):
    if not gt: return "na"
    if not pred: return "none"
    ok = (re.sub(r"\D", "", pred) == gt) if re.fullmatch(r"\d+", gt) else bool(money_set(pred) & money_set(gt))
    return "ok" if ok else "bad"

def g_date(pred, gt):
    g = parse_date(gt)
    if not g: return "na"
    if not pred: return "none"
    return "ok" if parse_date(pred) == g else "bad"

FIELDS_G = [("SELLER", g_text), ("ADDRESS", g_text), ("TIMESTAMP", g_date), ("TOTAL_COST", g_total)]
COLOR = {"ok": "#d4edda", "near": "#fff3cd", "bad": "#f8d7da", "none": "#e2d5f3", "na": "#f2f2f2"}
LABEL = {"ok": "✓ Đúng", "near": "~ Gần đúng", "bad": "✗ Sai", "none": "∅ Không phát hiện", "na": "— Không có đáp án"}

rows, tally = [], {f: [0, 0] for f, _ in FIELDS_G}
for name in sorted(gts, key=lambda n: int(re.search(r"\d+", n).group())):
    gt, pred = gts[name], out.get(name, {}).get("pred", {})
    cells = []
    for f, fn in FIELDS_G:
        p = pred.get(f)
        s = fn(p, gt[f])
        if s != "na":
            tally[f][1] += 1
            tally[f][0] += s == "ok"
        cells.append(
            f'<td style="background:{COLOR[s]}"><b>{LABEL[s]}</b>'
            f'<br><small>Đáp án: {html.escape(gt[f] or "—")}</small>'
            f'<br><small>{system.upper()}: {html.escape(str(p) if p else "—")}</small></td>')
    cells_html = "".join(cells)
    note = html.escape(NOTES.get(name, ""))
    rows.append(f'<tr><td><img src="{thumb(name)}"><br><b>{name}</b></td>{cells_html}<td>{note}</td></tr>')

body = "".join(rows)
summary = "".join(f"<td><b>{a}/{b}</b></td>" for a, b in tally.values())
page = f"""<html><head><meta charset="utf-8"><style>
body{{font-family:Arial;margin:16px}} table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #999;padding:6px;vertical-align:top;font-size:13px}} th{{background:#1F4E79;color:#fff}}
img{{max-width:190px}} @media print{{@page{{size:A4 landscape;margin:8mm}}}}</style></head><body>
<h2>Pipeline {system.upper()} trên tập B: đúng/sai theo từng hóa đơn và từng trường</h2>
<p>Quy ước: tên/địa chỉ "Đúng" khi lệch ≤15% ký tự, "Gần đúng" khi ≤50%; ngày đúng khi trùng ngày-tháng-năm; tiền đúng khi trùng đủ chữ số.</p>
<table><tr><th>Hóa đơn</th><th>SELLER</th><th>ADDRESS</th><th>TIMESTAMP (ngày)</th><th>TOTAL_COST</th><th>Ghi chú</th></tr>
{body}
<tr><td><b>Tổng đúng</b></td>{summary}<td></td></tr></table></body></html>"""
path = f"evaluation/out/report_b_{system}.html"
open(path, "w", encoding="utf-8").write(page)
print({f: f"{a}/{b}" for f, (a, b) in tally.items()}, "->", path)