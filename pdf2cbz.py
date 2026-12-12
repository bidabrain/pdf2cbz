#!/usr/bin/env python3
"""pdf2cbz：把漫画 PDF 转成适合电子墨水屏的 CBZ。

每页：取 PDF 内嵌的扫描图（不是单张图的页按需要的分辨率渲染）→ 跨页拆分/旋转 → 切白边 → 等比缩进屏幕
→ 色阶和 gamma → 按灰度级数抖动量化 → 基线灰度 JPEG（或 PNG）→ 每话 / 每本一个 CBZ。
原 PDF 只读。

例子：
  python pdf2cbz.py 漫画文件夹 -o 输出文件夹                       # 每个 PDF 一个 CBZ，默认 684×1216、16 级灰
  python pdf2cbz.py a.pdf -o out --width 1072 --height 1448        # 换屏幕尺寸
  python pdf2cbz.py 亚人 -o 亚人_CBZ                                 # 整卷 PDF 自动按话拆分（书签或 OCR 目录）
  python pdf2cbz.py 亚人 -o 亚人_CBZ --detect-only                   # 只看分话结果，不转换
"""
import argparse, glob, io, json, os, re, sys, time, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pymupdf.TOOLS.mupdf_display_errors(False)


# ---------- 每页处理 ----------

def page_image(doc, i, opt):
    """优先取整页那一张内嵌图；否则按目标屏幕高度的 2 倍渲染。"""
    page = doc[i]
    imgs = page.get_images(full=True)
    if len(imgs) == 1:
        try:
            info = doc.extract_image(imgs[0][0])
            im = Image.open(io.BytesIO(info["image"]))
            if im.width * im.height >= 0.25 * opt["width"] * opt["height"]:
                return im.convert("L")
        except Exception:
            pass
    r = page.rect
    zoom = max(opt["width"] / r.width, opt["height"] / r.height) * 2
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY, alpha=False)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


def trim_box(im, white, max_cut, keep=8):
    """只切接近纸白的外缘，每边最多 max_cut，留 keep 像素；黑底页不动。"""
    a = np.asarray(im.filter(ImageFilter.MedianFilter(3)), dtype=np.uint8)
    h, w = a.shape
    ink = a < white
    rows = np.where(ink.sum(1) > w * 0.004)[0]
    cols = np.where(ink.sum(0) > h * 0.004)[0]
    if len(rows) == 0 or len(cols) == 0:
        return (0, 0, w, h)
    x0 = max(0, min(cols[0] - keep, int(w * max_cut)))
    x1 = min(w, max(cols[-1] + 1 + keep, int(w * (1 - max_cut))))
    y0 = max(0, min(rows[0] - keep, int(h * max_cut)))
    y1 = min(h, max(rows[-1] + 1 + keep, int(h * (1 - max_cut))))
    return (x0, y0, x1, y1)


def split_spread(im, opt):
    """横的跨页：拆成两页（rtl 先右后左 / ltr 先左后右）、转 90°，或原样。"""
    mode = opt["spread"]
    if mode == "none" or im.width <= im.height * 1.15:
        return [im]
    if mode == "rotate":
        return [im.transpose(Image.Transpose.ROTATE_270)]
    w = im.width // 2
    left, right = im.crop((0, 0, w, im.height)), im.crop((w, 0, im.width, im.height))
    return [right, left] if mode == "rtl" else [left, right]


def level_tables(levels):
    """抖动用等距灰；写出时换成设备那一档的中点（设备取高 log2(levels) 位），JPEG 小误差不会跨档。"""
    step = 256 // levels
    out = np.array([step * k + step // 2 for k in range(levels)], dtype=np.float32)
    out[0], out[-1] = 0, 255
    pal = Image.new("P", (1, 1))
    pal.putpalette(sum(([round(255 * k / (levels - 1))] * 3 for k in range(levels)), []))
    return out, pal


def render_page(im, opt):
    if opt["trim"]:
        im = im.crop(trim_box(im, opt["trim_white"], opt["trim_max"]))
    W, H = opt["width"], opt["height"]
    s = min(W / im.width, H / im.height)
    if not opt["upscale"]:
        s = min(s, 1.0)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)

    a = np.asarray(im, dtype=np.float32)
    lo = min(np.percentile(a, opt["black_pct"]), 40.0)
    hi = max(np.percentile(a, 100 - opt["white_pct"]), 200.0)
    a = 255.0 * np.clip((a - lo) / max(hi - lo, 1.0), 0, 1) ** opt["gamma"]

    levels = opt["levels"]
    if levels < 256:
        out_vals, pal = level_tables(levels)
        g = Image.fromarray(a.round().astype(np.uint8), "L")
        if opt["dither"] == "fs":
            idx = np.asarray(g.convert("RGB").quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG), dtype=np.int32)
            idx = np.where(idx >= levels, 0, idx)
        else:
            idx = np.clip(np.rint(a / (255 / (levels - 1))), 0, levels - 1).astype(np.int32)
        a = out_vals[idx]
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "L")

    if opt["pad"]:
        canvas = Image.new("L", (W, H), 255)
        canvas.paste(out, ((W - out.width) // 2, (H - out.height) // 2))
        out = canvas
    buf = io.BytesIO()
    if opt["format"] == "png":
        out.save(buf, "PNG", optimize=True)
    else:
        out.save(buf, "JPEG", quality=opt["quality"], optimize=True, progressive=False, subsampling=0)
    return buf.getvalue()


# ---------- 一个 CBZ ----------

def build_cbz(pdf, name, first, end, out_dir, opt):
    """把 PDF 的第 first..end-1 页（从 0 起）写成 out_dir/name.cbz，返回 (name, pdf 页数, 输出页数, 字节数)。"""
    t0 = time.time()
    doc = pymupdf.open(pdf)
    dst = os.path.join(out_dir, name + ".cbz")
    tmp = dst + ".part"
    n = 0
    ext = "png" if opt["format"] == "png" else "jpg"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        pages = []
        for i in range(first, end):
            pages.extend(split_spread(page_image(doc, i, opt), opt))
        digits = max(3, len(str(len(pages))))
        for im in pages:
            n += 1
            z.writestr(f"{n:0{digits}d}.{ext}", render_page(im, opt))
    os.replace(tmp, dst)
    return name, end - first, n, os.path.getsize(dst), time.time() - t0


# ---------- 任务列表 ----------

def collect_pdfs(inputs):
    pdfs = []
    for p in inputs:
        if os.path.isdir(p):
            pdfs += sorted(glob.glob(os.path.join(p, "*.pdf")))
        else:
            pdfs.append(p)
    return pdfs


def plan_jobs(pdfs, chapters):
    """chapters：{PDF 文件名: [[CBZ 名, 起始页(从 1 起)], ...]}。第一话之前的页并进第一话，最后一话到 PDF 末尾。"""
    jobs = []
    for pdf in pdfs:
        n = pymupdf.open(pdf).page_count
        key = os.path.basename(pdf)
        spec = chapters.get(key) if chapters else None
        if not spec:
            jobs.append((pdf, os.path.splitext(key)[0], 0, n))
            continue
        starts = [s for _, s in spec]
        if starts != sorted(starts) or starts[-1] > n:
            sys.exit(f"{key}: 起始页必须递增且不超过 {n}")
        for k, (name, s) in enumerate(spec):
            a = 0 if k == 0 else s - 1
            b = n if k == len(spec) - 1 else spec[k + 1][1] - 1
            jobs.append((pdf, name, a, b))
    return jobs


def _detect_one(pdf, threads=-1):
    import autosplit
    autosplit.THREADS = threads
    logs = []
    doc = pymupdf.open(pdf)
    try:
        items = autosplit.detect(doc, log=logs.append)
    except Exception as e:  # OCR 出错就整本一个 CBZ
        items, logs = None, logs + [f"  自动分话出错：{e}"]
    return pdf, items, logs


def series_name(inputs, pdfs):
    if len(inputs) == 1 and os.path.isdir(inputs[0]):
        return os.path.basename(os.path.normpath(inputs[0]))
    stems = [os.path.splitext(os.path.basename(p))[0] for p in pdfs]
    pre = os.path.commonprefix(stems) if len(stems) > 1 else re.sub(r"[\s_\-]*(vol\.?|v|卷)?\s*\d+\s*$", "", stems[0], flags=re.I)
    return pre.rstrip(" _-（(第0123456789") or stems[0]


def auto_chapters(pdfs, series, workers):
    """{PDF 文件名: [[CBZ 名, 起始页], ...]}；认不出的 PDF 不放进去（整本一个 CBZ）。"""
    import autosplit
    found = {}
    procs = max(1, min(workers, len(pdfs), 4))
    threads = max(1, (os.cpu_count() or 4) // procs)
    with ProcessPoolExecutor(max_workers=procs) as ex:
        for pdf, items, logs in ex.map(_detect_one, pdfs, [threads] * len(pdfs)):
            print(os.path.basename(pdf), flush=True)
            for line in logs:
                print(line, flush=True)
            found[pdf] = items
    spec = {}
    for pdf, res in autosplit.number_chapters([(p, found[p]) for p in pdfs]):
        if res:
            spec[os.path.basename(pdf)] = [[f"{series}_{suffix}", start] for suffix, start in res]
    return spec


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="漫画 PDF → 电子墨水屏用的 CBZ", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("inputs", nargs="+", help="PDF 文件或文件夹（文件夹里的 *.pdf 按文件名排序）")
    p.add_argument("-o", "--out", required=True, help="输出文件夹（会新建）")
    g = p.add_argument_group("屏幕")
    g.add_argument("--width", type=int, default=684, help="屏幕宽（像素，按阅读方向）")
    g.add_argument("--height", type=int, default=1216, help="屏幕高")
    g.add_argument("--levels", type=int, default=16, choices=[2, 4, 8, 16, 256], help="灰度级数（256 = 不量化）")
    g.add_argument("--pad", action="store_true", help="补白到正好屏幕大小（默认不补，阅读器自己居中）")
    g.add_argument("--upscale", action=argparse.BooleanOptionalAction, default=True, help="小图放大到屏幕大小")
    g = p.add_argument_group("画面")
    g.add_argument("--gamma", type=float, default=1.2, help=">1 压暗中间调（墨水屏中灰偏浅），1 不变")
    g.add_argument("--black-pct", type=float, default=0.5, help="最暗的这些百分比拉到纯黑")
    g.add_argument("--white-pct", type=float, default=0.5, help="最亮的这些百分比拉到纯白")
    g.add_argument("--dither", choices=["fs", "none"], default="fs", help="fs = Floyd–Steinberg 抖动，none = 直接分档")
    g.add_argument("--trim", action=argparse.BooleanOptionalAction, default=True, help="切白边")
    g.add_argument("--trim-white", type=int, default=235, help="比这更亮的算白边")
    g.add_argument("--trim-max", type=float, default=0.12, help="每边最多切掉的比例")
    g.add_argument("--spread", choices=["rtl", "ltr", "rotate", "none"], default="rtl",
                   help="横向跨页：rtl 拆两页先右后左（日漫）/ ltr 先左后右 / rotate 转 90° / none 不处理")
    g = p.add_argument_group("输出")
    g.add_argument("--format", choices=["jpg", "png"], default="jpg", help="jpg = 基线灰度 JPEG（推荐）")
    g.add_argument("--quality", type=int, default=85, help="JPEG 质量")
    g.add_argument("--chapters", default="auto",
                   help="auto = 自动分话（书签，没有就 OCR 目录页），none = 一个 PDF 一个 CBZ，或分话表 JSON 的路径")
    g.add_argument("--name", help="系列名（CBZ 名前缀），默认取输入文件夹名")
    g.add_argument("--detect-only", action="store_true", help="只输出分话表（_分话表.json），不转换")
    g.add_argument("--only", nargs="*", help="只生成这些 CBZ 名（试样用）")
    g.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="并行进程数")
    args = p.parse_args()

    opt = dict(width=args.width, height=args.height, levels=args.levels, pad=args.pad, upscale=args.upscale,
               gamma=args.gamma, black_pct=args.black_pct, white_pct=args.white_pct, dither=args.dither,
               trim=args.trim, trim_white=args.trim_white, trim_max=args.trim_max, spread=args.spread,
               format=args.format, quality=args.quality)
    pdfs = collect_pdfs(args.inputs)
    if not pdfs:
        sys.exit("没找到 PDF")
    os.makedirs(args.out, exist_ok=True)
    if args.chapters == "auto":
        chapters = auto_chapters(pdfs, args.name or series_name(args.inputs, pdfs), args.jobs)
        path = os.path.join(args.out, "_分话表.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write("{\n" + ",\n".join(f" {json.dumps(k, ensure_ascii=False)}: [" + ", ".join(json.dumps(c, ensure_ascii=False) for c in v) + "]"
                                     for k, v in chapters.items()) + "\n}\n")
        n = sum(len(v) for v in chapters.values())
        print(f"分话：{n} 话（{len(chapters)}/{len(pdfs)} 个 PDF 拆了话，其余整本一个 CBZ），表存在 {path}"
              "；有错可以改这个文件，再用 --chapters 指定它重跑", flush=True)
        if args.detect_only:
            return
    elif args.chapters == "none":
        chapters = None
    else:
        chapters = json.load(open(args.chapters, encoding="utf-8"))
    jobs = plan_jobs(pdfs, chapters)
    if args.only:
        jobs = [j for j in jobs if j[1] in args.only]
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(build_cbz, pdf, name, a, b, args.out, opt) for pdf, name, a, b in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(f"[{len(results)}/{len(jobs)}] {r[0]}: PDF {r[1]} 页 → {r[2]} 张, {r[3]/1e6:.1f} MB, {r[4]:.0f}s", flush=True)

    results.sort(key=lambda r: r[0])
    total_pdf = sum(r[1] for r in results)
    total_out = sum(r[2] for r in results)
    total_b = sum(r[3] for r in results)
    with open(os.path.join(args.out, "_pdf2cbz.json"), "w", encoding="utf-8") as f:
        json.dump({"options": opt, "cbz": [dict(name=r[0], pdf_pages=r[1], images=r[2], bytes=r[3]) for r in results],
                   "total": dict(cbz=len(results), pdf_pages=total_pdf, images=total_out, bytes=total_b)},
                  f, ensure_ascii=False, indent=1)
    print(f"完成：{len(results)} 个 CBZ，PDF {total_pdf} 页 → {total_out} 张，共 {total_b/1e6:.0f} MB，"
          f"{time.time()-t0:.0f}s，输出在 {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
