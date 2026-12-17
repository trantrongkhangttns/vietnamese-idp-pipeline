import re
from statistics import median

FIELDS = ["SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST"]
ADDR_CUE = re.compile(r"(địa\s*chỉ|đ/c|\bđc\b)", re.I)
ADDR_KW = re.compile(r"(đường|phường|quận|huyện|thị\s*xã|tỉnh|khu\s*phố|\bxã\b|\btp\b|\bp\.\s*\d|\bq\.\s*\d)", re.I)
PHONE = re.compile(r"(\b0\d{8,10}\b|hotline|\bđt\b|\btel\b|sđt|điện\s*thoại|\bmst\b|mã\s*số\s*thuế)", re.I)
DOC_WORDS = re.compile(r"(hóa\s*đơn|hoá\s*đơn|phiếu|invoice|receipt|\bbill\b|\bvat\b|số\s*hđ|mã\s*hđ|\bbàn\b|thu\s*ngân|nhân\s*viên|khách\s*hàng|cảm\s*ơn|thanh\s*toán|tổng)", re.I)
PAY_KW = re.compile(r"(phải\s*(thu|trả|thanh\s*toán)|cần\s*(thu|thanh\s*toán|trả)|thực\s*(thu|trả)|thanh\s*toán|tổng\s*cộng|tổng\s*tiền|\btotal\b)", re.I)
SUBTOTAL_KW = re.compile(r"(thành\s*tiền|tạm\s*tính|tiền\s*hàng)", re.I)
TENDER_KW = re.compile(r"(khách\s*(trả|đưa)|tiền\s*khách|tiền\s*mặt)", re.I)
CHANGE_KW = re.compile(r"(tiền\s*thừa|tiền\s*thối|trả\s*lại|\bchange\b)", re.I)
DISCOUNT_KW = re.compile(r"(giảm|chiết\s*khấu|voucher|khuyến\s*mãi|discount)", re.I)
AFTER_DISCOUNT = re.compile(r"sau\s*(khi\s*)?(giảm|chiết\s*khấu|khuyến\s*mãi)", re.I)
METHOD_KW = re.compile(r"(hình\s*thức|phương\s*thức)\s*thanh\s*toán", re.I)
MONEY_RE = re.compile(r"\d{1,3}(?:[.,\s]\d{3})+|\d{4,}")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
DATE_RES = [
    (re.compile(r"(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})"), "ymd"),
    (re.compile(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})"), "dmy"),
    (re.compile(r"(\d{1,2})\s*thg\s*(\d{1,2})[, .\-]*(\d{4})", re.I), "dmy"),
]
TAX_KW = re.compile(r"(thuế|vat|gtgt)", re.I)
def _valid(m, order):
    a, b, c = map(int, m.groups())
    y, mo, d = (a, b, c) if order == "ymd" else (c, b, a)
    if y < 100:
        y += 2000
    return (y, mo, d) if 2015 <= y <= 2030 and 1 <= mo <= 12 and 1 <= d <= 31 else None

def has_date(t):
    return any(_valid(m, o) for rx, o in DATE_RES for m in rx.finditer(t))

def money_tokens(text, lo=1000, hi=99_999_999):
    out = []
    for m in MONEY_RE.finditer(text):
        tok = m.group().strip()
        val = int(re.sub(r"\D", "", tok))
        if lo <= val <= hi:
            out.append((val, tok))
    return out

def _prep(annotations, labels, use_labels):
    out = []
    for a, lab in zip(annotations, labels):
        t = (a.get("text") or "").strip()
        x0, y0, x1, y1 = a["bbox"]
        if t and x1 > x0 and y1 > y0:
            out.append({"text": t, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "h": y1 - y0,
                        "yc": (y0 + y1) / 2, "label": lab if use_labels else None})
    return out

def dedup_boxes(boxes, thr=0.7):
    """Bỏ khung nhỏ nằm gần hết trong khung lớn hơn (DBNet++ hay trả khung chồng nhau)."""
    kept = []
    for b in sorted(boxes, key=lambda b: -(b["x1"] - b["x0"]) * (b["y1"] - b["y0"])):
        area = max((b["x1"] - b["x0"]) * (b["y1"] - b["y0"]), 1e-6)
        dup = False
        for k in kept:
            ix = max(0, min(b["x1"], k["x1"]) - max(b["x0"], k["x0"]))
            iy = max(0, min(b["y1"], k["y1"]) - max(b["y0"], k["y0"]))
            if ix * iy / area >= thr:
                dup = True
                break
        if not dup:
            kept.append(b)
    return kept

def group_lines(boxes):
    mh = median(b["h"] for b in boxes)
    tol = 0.6 * mh
    boxes = sorted(boxes, key=lambda b: b["yc"])
    groups, cur = [], [boxes[0]]
    for b in boxes[1:]:
        if abs(b["yc"] - sum(x["yc"] for x in cur) / len(cur)) <= tol:
            cur.append(b)
        else:
            groups.append(cur)
            cur = [b]
    groups.append(cur)
    lines = []
    for g in groups:
        g = sorted(g, key=lambda b: b["x0"])
        lines.append({"text": " ".join(b["text"] for b in g), "boxes": g,
                      "y": sum(b["yc"] for b in g) / len(g), "h": median(b["h"] for b in g)})
    return lines

def resolve_total(lines, boxes):
    
    has_change = any(CHANGE_KW.search(l["text"]) for l in lines)
    cands = []
    for l in lines:
        t = l["text"]
        toks = money_tokens(t)
        if not toks or METHOD_KW.search(t):
            continue
        pay, tender = bool(PAY_KW.search(t)), bool(TENDER_KW.search(t))
        if tender and has_change:            # "tiền khách đưa", không phải số phải trả
            continue
        if DISCOUNT_KW.search(t) and not AFTER_DISCOUNT.search(t):
            continue
        if TAX_KW.search(t): # Bỏ qua các dòng chứa chữ Thuế, VAT
            continue
        if pay or tender:
            pri = 2
        elif SUBTOTAL_KW.search(t):
            pri = 1
        else:
            continue
        cands.append((pri, l["y"], max(toks)[1]))   # số lớn nhất trên dòng
    if cands:
        top = max(c[0] for c in cands)
        return max((c for c in cands if c[0] == top), key=lambda c: c[1])[2]  # dòng thấp nhất
    for b in sorted((b for b in boxes if b["label"] == 3), key=lambda b: -b["yc"]):
        toks = money_tokens(b["text"])
        if toks:
            return max(toks)[1]
    return None   # không bao giờ trả chữ: để hệ thống gắn cờ "không đọc được"

def find_timestamp(lines):
    best = None
    for l in lines:
        t = l["text"]
        for rx, order in DATE_RES:
            for m in rx.finditer(t):
                if not _valid(m, order):
                    continue
                kw = 2 if re.search(r"(ngày|date|giờ\s*(vào|ra)|thời\s*gian|in\s*lúc)", t, re.I) else 1
                tm = TIME_RE.search(t)
                key = (kw, -l["y"])
                if best is None or key > best[0]:
                    best = (key, m.group() + (" " + tm.group() if tm else ""))
    return best[1] if best else None

def pick_seller(lines, mh, H):
    best, best_s = None, -1e9
    for l in lines:
        t = l["text"]
        letters = [c for c in t if c.isalpha()]
        if len(t) < 3 or not letters or ADDR_KW.search(t) or ADDR_CUE.search(t) \
           or PHONE.search(t) or DOC_WORDS.search(t) or has_date(t):
            continue
        digit = sum(c.isdigit() for c in t) / len(t)
        upper = sum(c.isupper() for c in letters) / len(letters)
        size = min(l["h"] / mh, 2.0) / 2.0
        pos = 1 - min(l["y"] / H, 1.0)
        vote = sum(1 for b in l["boxes"] if b["label"] == 0) / len(l["boxes"])
        s = 2.0 * vote + size + 0.8 * pos + 0.5 * upper - 1.5 * digit
        if s > best_s:
            best, best_s = t, s
    return best

def pick_address(lines, mh):
    start = next((i for i, l in enumerate(lines) if ADDR_CUE.search(l["text"])), None)
    if start is None:
        start = next((i for i, l in enumerate(lines)
                      if ADDR_KW.search(l["text"]) and not PHONE.search(l["text"])), None)
    if start is None:
        return None
    parts = [lines[start]["text"]]
    for j in range(start + 1, min(start + 3, len(lines))):
        cur, prev = lines[j], lines[j - 1]
        t = cur["text"]
        if cur["y"] - prev["y"] > 2.2 * mh or PHONE.search(t) or DOC_WORDS.search(t) or has_date(t):
            break
        parts.append(t)
    addr = re.sub(r"^\s*(địa\s*chỉ|đ/c|đc)\s*[:.\-]?\s*", "", " ".join(parts), flags=re.I)
    return addr.strip() or None

def extract_fields(annotations, labels, img_w=None, img_h=None, use_labels=True):
    boxes = dedup_boxes(_prep(annotations, labels, use_labels))
    if not boxes:
        return {k: None for k in FIELDS}
    lines = group_lines(boxes)
    mh = median(b["h"] for b in boxes)
    H = img_h or max(b["y1"] for b in boxes)
    return {"SELLER": pick_seller(lines, mh, H), "ADDRESS": pick_address(lines, mh),
            "TIMESTAMP": find_timestamp(lines), "TOTAL_COST": resolve_total(lines, boxes)}