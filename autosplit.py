"""自动分话：只看 PDF 本身，判断每话从哪一页开始。

顺序：
1. PDF 书签（第一层）。
2. 没有书签：在前几页里用 OCR 找目录页（CONTENTS / 目录 / 目次，或一列递增的页码），读出每话的印刷页码；
   漏读的页码按同页其他条目学到的位置裁小块放大再认。
3. 印刷页码 → PDF 页：OCR 正文页角上的页码，取最多的差值作偏移。
4. 到算出的起始页上找章节标记（FILE:xx、第x话、Chapter x …），只用来提示，不挪动。
找不到目录或偏移时返回 None，调用方整本输出一个 CBZ。
"""
import io, re, statistics
from collections import Counter

import numpy as np
from PIL import Image, ImageOps

_ENGINE = None
THREADS = -1  # 并行跑多个 PDF 时由调用方设成 CPU 核数 / 进程数，免得互相抢


def engine():
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        kw = {}
        if THREADS > 0:
            kw = {"intra_op_num_threads": THREADS, "inter_op_num_threads": 1,
                  "det_intra_op_num_threads": THREADS, "rec_intra_op_num_threads": THREADS,
                  "cls_intra_op_num_threads": THREADS}
        try:
            _ENGINE = RapidOCR(**kw)
        except TypeError:
            _ENGINE = RapidOCR()
    return _ENGINE


def ocr(img):
    """返回 [(x0, y0, x1, y1, text)]。"""
    res, _ = engine()(np.asarray(img.convert("RGB")))
    out = []
    for box, text, _score in res or []:
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        out.append((min(xs), min(ys), max(xs), max(ys), text.strip()))
    return out


def raw_page(doc, i):
    page = doc[i]
    imgs = page.get_images(full=True)
    if len(imgs) == 1:
        try:
            return Image.open(io.BytesIO(doc.extract_image(imgs[0][0])["image"])).convert("L")
        except Exception:
            pass
    r = page.rect
    z = 1920 / max(r.height, 1)
    import pymupdf
    pix = page.get_pixmap(matrix=pymupdf.Matrix(z, z), colorspace=pymupdf.csGRAY, alpha=False)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


NUM = re.compile(r"^\D{0,1}(\d{1,3})\D{0,1}$")
TOC_WORD = re.compile(r"CONTEN|目[录錄次]|もくじ|INDEX", re.I)
# 章节标记（OCR 常把 FILE 认成 EILE / HILL / LE 之类，所以只要求以 ILE/LE 结尾）
LABEL = re.compile(r"(?:[A-Z]{0,2}I?L[EL]|chapter|ch\.?|episode|ep\.?|act|#)\s*[:：.．]?\s*(\d{1,3})|最[终終][话話]|[第]\s*\d{1,3}\s*[话話回章]", re.I)


def as_num(text):
    m = NUM.match(text.replace(" ", ""))
    return int(m.group(1)) if m else None


# ---------- 1. 书签 ----------

def from_outline(doc):
    toc = doc.get_toc()
    if not toc:
        return None
    lvl = min(t[0] for t in toc)
    items = [(t[1], t[2]) for t in toc if t[0] == lvl and t[2] >= 1]
    if len(items) < 2:
        return None
    return [dict(title=t, start=p, label=label_number(t), final=bool(re.search(r"最[终終]", t))) for t, p in items]


def label_number(text):
    m = LABEL.search(text or "")
    if not m:
        return None
    d = re.search(r"\d{1,3}", m.group(0))
    return int(d.group(0)) if d else None


# ---------- 2. 目录页 ----------

def rows_of(tokens, tol=18):
    """把同一行的字块并起来：[(x0, y0, x1, y1, text)]，按 y 排。"""
    rows = []
    for t in sorted(tokens, key=lambda t: (t[1] + t[3]) / 2):
        cy = (t[1] + t[3]) / 2
        if rows and abs(cy - rows[-1]["cy"]) < tol:
            rows[-1]["toks"].append(t); continue
        rows.append(dict(cy=cy, toks=[t]))
    out = []
    for r in rows:
        ts = sorted(r["toks"])
        out.append((min(t[0] for t in ts), min(t[1] for t in ts), max(t[2] for t in ts), max(t[3] for t in ts),
                    " ".join(t[4] for t in ts)))
    return out


def _inline(t, texts):
    """数字和某块文字在同一行、而且在那块文字右边（比如标题“003”，或“第 1 话 …… 5”这种版式）。"""
    h = t[3] - t[1]
    for x in texts:
        ov = min(t[3], x[3]) - max(t[1], x[1])
        if ov > 0.5 * min(h, x[3] - x[1]) and x[0] < t[0]:
            return True
    return False


def _read_crop(img, box, lo, hi):
    """裁小块，用几种放大倍数、反色、加边距分别认，取 lo < 值 < hi 里票数最多的。"""
    crop = img.crop(tuple(int(v) for v in box))
    if crop.width < 4 or crop.height < 4:
        return None
    votes = Counter()
    for sc in (2, 3, 4):
        big = crop.resize((crop.width * sc, crop.height * sc), Image.LANCZOS)
        auto = ImageOps.autocontrast(big, cutoff=1)
        for im in (big, ImageOps.invert(auto)):
            med = int(np.median(np.asarray(im)))
            for c in (im, ImageOps.expand(im, border=40 * sc, fill=med)):
                v = as_num("".join(t[4] for t in sorted(ocr(c))).replace("O", "0").replace("o", "0"))
                if v is not None and lo < v < hi:
                    votes[v] += 1
    return votes.most_common(1)[0][0] if votes else None


def parse_toc(img, toks, npages):
    raw_nums = [t for t in toks if as_num(t[4]) is not None and as_num(t[4]) <= npages + 20]
    texts = [t for t in toks if as_num(t[4]) is None and not TOC_WORD.search(t[4]) and len(t[4]) >= 2]
    # 版式：页码多数自成一行（标题下面）还是跟在标题同一行右边
    inline = [t for t in raw_nums if _inline(t, texts)]
    own = [t for t in raw_nums if t not in inline]
    if len(own) >= len(inline):
        nums, texts = own, texts + inline  # 同一行里的数字算标题的一部分
        same_line = False
    else:
        nums, same_line = inline, True
    nums = [(t, as_num(t[4])) for t in nums]
    if len(nums) < 2:
        return None
    rows = rows_of(texts)
    pairs, used = [], set()
    for t, v in sorted(nums, key=lambda p: p[0][1]):
        if same_line:
            cands = [r for r in rows if r[1] - 10 <= t[1] <= r[3] and r[0] < t[0] and id(r) not in used]
        else:
            cands = [r for r in rows if r[1] <= t[1] + 5 and t[1] - r[3] < 70 and id(r) not in used]
        if not cands:
            continue
        r = max(cands, key=lambda r: r[1])
        used.add(id(r))
        pairs.append((r, t, v))
    if len(pairs) < 2:
        return None
    # 学位置：页码相对标题行的 dy，页码列的 x，字高
    dy = statistics.median(t[1] - (r[1] if same_line else r[3]) for r, t, _ in pairs)
    nx0 = statistics.median(t[0] for _, t, _ in pairs)
    nh = statistics.median(t[3] - t[1] for _, t, _ in pairs)
    gap = statistics.median(b[0][1] - a[0][1] for a, b in zip(pairs, pairs[1:]))
    paired = {id(r): (r, t) for r, t, _ in pairs}
    entries = [dict(row=r, num=v) for r, t, v in pairs]
    top, bottom = min(p[0][1] for p in pairs), max(p[0][1] for p in pairs)
    for r in rows:
        if id(r) in paired:
            continue
        if any(pr[1] < r[1] < pt[1] for pr, pt in paired.values()):  # 上一条标题的续行
            continue
        if r[1] < top - gap * 1.5 or r[1] > bottom + gap * 1.5:
            continue
        y0 = (r[1] if same_line else r[3]) + dy - nh * 0.4
        lo = max([v for pr, _, v in pairs if pr[1] < r[1]], default=0)
        hi = min([v for pr, _, v in pairs if pr[1] > r[1]], default=npages + 20)
        v = _read_crop(img, (nx0 - nh, y0, nx0 + nh * 4, y0 + nh * 1.8), lo, hi)
        if v is not None:
            entries.append(dict(row=r, num=v))
    entries.sort(key=lambda e: e["row"][1])
    out, last = [], 0
    for e in entries:
        if e["num"] > last:
            out.append(e); last = e["num"]
    if len(out) < 2:
        return None
    return [dict(title=e["row"][4], printed=e["num"], label=label_number(e["row"][4]),
                 final=bool(re.search(r"最[终終]", e["row"][4]))) for e in out]


def find_toc(doc, max_pages=12):
    n = doc.page_count
    for i in range(min(max_pages, n)):
        img = raw_page(doc, i)
        toks = ocr(img)
        has_word = any(TOC_WORD.search(t[4]) for t in toks)
        nums = [as_num(t[4]) for t in toks]
        if not has_word and sum(v is not None for v in nums) < 3:
            continue
        entries = parse_toc(img, toks, n)
        if entries and (has_word or len(entries) >= 3):
            return i, entries
    return None, None


# ---------- 3. 印刷页码 → PDF 页 ----------

def folio_offset(doc, toc_page, samples=14):
    n = doc.page_count
    lo = max(toc_page + 3, int(n * 0.1))
    idx = sorted(set(int(x) for x in np.linspace(lo, int(n * 0.9), samples)))
    votes = Counter()
    for i in idx:
        img = raw_page(doc, i)
        w, h = img.size
        for box in ((0, int(h * 0.92), w, h), (0, 0, w, int(h * 0.06))):
            strip = img.crop(box)
            for x0, y0, x1, y1, text in ocr(strip):
                v = as_num(text)
                if v is None or not (x1 < w * 0.3 or x0 > w * 0.7):
                    continue
                votes[(i + 1) - v] += 1
        # 同一个偏移已经有 4 票、而且比第二名多 3 票，就不用再看了
        top = votes.most_common(2)
        if top and top[0][1] >= 4 and (len(top) == 1 or top[0][1] - top[1][1] >= 3):
            break
    if not votes:
        return None
    off, c = votes.most_common(1)[0]
    return off if c >= 3 else None


# ---------- 4. 起始页上找章节标记 ----------

def has_label(doc, i):
    img = raw_page(doc, i)
    w, h = img.size
    small = img.resize((w * 1280 // h, 1280)) if h > 1280 else img
    return any(LABEL.search(t[4]) for t in ocr(small))


def check(doc, starts):
    """只核对，不挪动：每卷偏移是固定的，起始页上没有带数字的标记也不代表算错（有的标题页没有标记）。"""
    return [k == 0 or has_label(doc, s - 1) for k, s in enumerate(starts)]


# ---------- 入口 ----------

def detect(doc, log=print):
    """返回 [dict(start=PDF 页(从 1 起), label=章节号或 None, final=是否最终话, sure=是否在页上找到标记)] 或 None。"""
    items = from_outline(doc)
    if items:
        log(f"  用书签：{len(items)} 话")
        return [dict(start=it["start"], label=it["label"], final=it["final"], sure=True) for it in items]
    tp, entries = find_toc(doc)
    if entries is None:
        log("  没有书签，也没找到目录页")
        return None
    off = folio_offset(doc, tp)
    if off is None:
        log(f"  目录在第 {tp+1} 页（{len(entries)} 话），但读不出正文页码，算不出偏移")
        return None
    starts = [e["printed"] + off for e in entries]
    if starts[-1] > doc.page_count or starts[0] < 1:
        log(f"  目录页码加偏移 {off} 超出范围")
        return None
    oks = check(doc, starts)
    res = [dict(start=s, label=e["label"], final=e["final"], sure=ok, printed=e["printed"])
           for e, s, ok in zip(entries, starts, oks)]
    unsure = [r["start"] for r in res if not r["sure"]]
    log(f"  目录在第 {tp+1} 页，{len(res)} 话，PDF 页 = 印刷页 + {off}" +
        (f"；这些起始页上没认出章节标记（按目录算）：{unsure}" if unsure else "；每话起始页都认出了章节标记"))
    return res


def number_chapters(per_pdf):
    """per_pdf：[(pdf, [条目] 或 None)]。按章节标记定话号：每个 PDF 取最多的“标记号 − 序号”；
    对不上的（比如 FILE:00）算前一话的番外；没有标记的接着上一话编号。返回 [(pdf, [(名字后缀, 起始页)] 或 None)]。"""
    out, last = [], 0
    for pdf, items in per_pdf:
        if not items:
            out.append((pdf, None)); continue
        diffs = Counter(it["label"] - k for k, it in enumerate(items) if it["label"] is not None)
        base = diffs.most_common(1)[0][0] if diffs and diffs.most_common(1)[0][1] >= 2 else last + 1
        if base <= last:
            base = last + 1
        res = []
        extra = 0
        for k, it in enumerate(items):
            num = base + k - extra
            if it["label"] is not None and it["label"] != num and it["label"] < num - 1 and k > 0:
                res.append((f"第{num-1:03d}话_番外", it["start"])); extra += 1; continue
            res.append((f"第{num:03d}话", it["start"]))
            last = num
        out.append((pdf, res))
    return out
