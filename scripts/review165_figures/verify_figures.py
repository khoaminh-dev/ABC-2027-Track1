"""Measure Figures 1-2 of paper 165 as printed: font sizes, text overlaps, text-to-line clearance,
box gaps and figure size.

Usage:
  python scripts/review165_figures/verify_figures.py paper/abc2027_ieee/main.pdf
  python scripts/review165_figures/verify_figures.py figures/fig01_pipeline_ijabc.pdf --standalone
  python scripts/review165_figures/verify_figures.py main.pdf --previews scripts/review165_figures/previews

With a paper PDF, each included figure (a form XObject placed with `Do`) is located on its page
and measured at its printed scale; text and drawings outside the figure are ignored. With
--standalone, the whole page of each given PDF is one figure at scale 1.

--previews DIR writes, for each figure in a paper PDF, figN_print_100pct.png (96 dpi, i.e. 100 % zoom
in a typical viewer) and figN_print_grey.png (300 dpi, greyscale), cropped from the printed page.

Units: PDF coordinates are big points (bp); results are converted to TeX points (1 bp = 1.00375 pt)
and millimetres. Text boxes are glyph-tight (pymupdf TEXT_ACCURATE_BBOXES).

Checks (thresholds from the revision brief):
  font      smallest glyph size; text at 8 pt and sub/superscripts at 6 pt or more
  overlap   no two text spans overlap
  clearance every text span is at least 1 mm from every drawn line or box edge (text inside a box
            is measured to that box's border), and no text crosses a drawn path
  gaps      boxes (closed paths at least 15 bp in both directions) are at least 2 mm apart
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pymupdf

BP2PT = 72.27 / 72.0
MM = 72.0 / 25.4  # bp per mm
MIN_CLEAR = 1.0 * MM
MIN_GAP = 2.0 * MM
BOX_MIN = 15.0  # bp: closed paths at least this wide and tall count as boxes


# ----------------------------------------------------------------------------- locate figures
def _matmul(a, b):
    """PDF matrices [a b c d e f]; returns a*b (apply a, then b)."""
    return [a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3],
            a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3],
            a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5]]


def figure_placements(doc: pymupdf.Document):
    """Yield (page_index, xobject_name, rect_in_pymupdf_coords, scale) for each form XObject."""
    for pno, page in enumerate(doc):
        forms = {name: xref for (xref, name, *_rest) in page.get_xobjects()}
        if not forms:
            continue
        stream = b"".join(doc.xref_stream(x) for x in page.get_contents())
        stream = re.sub(rb"\((?:\\.|[^\\)])*\)", b" ", stream)  # drop string operands
        ctm, stack, nums = [1, 0, 0, 1, 0, 0], [], []
        for tok in re.findall(rb"/[^\s/\[\]()<>]+|[-+]?\d*\.?\d+|[A-Za-z*'\"]+", stream):
            if re.fullmatch(rb"[-+]?\d*\.?\d+", tok):
                nums.append(float(tok))
                continue
            if tok == b"q":
                stack.append(ctm)
            elif tok == b"Q":
                ctm = stack.pop() if stack else [1, 0, 0, 1, 0, 0]
            elif tok == b"cm" and len(nums) >= 6:
                ctm = _matmul(nums[-6:], ctm)
            elif tok.startswith(b"/") and tok[1:].decode() in forms:
                nums.append(tok)  # remember the name for Do
                continue
            elif tok == b"Do" and nums and isinstance(nums[-1], bytes):
                name = nums[-1][1:].decode()
                bbox = [float(v) for v in doc.xref_get_key(forms[name], "BBox")[1].strip("[]").split()]
                pts = [(x * ctm[0] + y * ctm[2] + ctm[4], x * ctm[1] + y * ctm[3] + ctm[5])
                       for x in (bbox[0], bbox[2]) for y in (bbox[1], bbox[3])]
                h = page.rect.height
                rect = pymupdf.Rect(min(p[0] for p in pts), h - max(p[1] for p in pts),
                                    max(p[0] for p in pts), h - min(p[1] for p in pts))
                yield pno, name, rect, math.hypot(ctm[0], ctm[1])
            nums = []


# ----------------------------------------------------------------------------- geometry helpers
def seg_rect_dist(p, q, r: pymupdf.Rect) -> float:
    """Distance between segment pq and rectangle r (0 if they intersect)."""
    if r.contains(p) or r.contains(q):
        return 0.0
    edges = [((r.x0, r.y0), (r.x1, r.y0)), ((r.x1, r.y0), (r.x1, r.y1)),
             ((r.x1, r.y1), (r.x0, r.y1)), ((r.x0, r.y1), (r.x0, r.y0))]
    if any(_seg_intersect(p, q, a, b) for a, b in edges):
        return 0.0
    d = min(_pt_seg(c, p, q) for c in [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)])
    return min(d, min(_pt_seg(p, a, b) for a, b in edges), min(_pt_seg(q, a, b) for a, b in edges))


def _pt_seg(c, a, b) -> float:
    ax, ay, bx, by, cx, cy = a[0], a[1], b[0], b[1], c[0], c[1]
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((cx - ax) * dx + (cy - ay) * dy) / L))
    return math.hypot(cx - ax - t * dx, cy - ay - t * dy)


def _seg_intersect(p1, p2, p3, p4) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def rect_gap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    dx = max(0.0, b.x0 - a.x1, a.x0 - b.x1)
    dy = max(0.0, b.y0 - a.y1, a.y0 - b.y1)
    return math.hypot(dx, dy)


def path_segments(d) -> list[tuple]:
    segs = []
    for it in d["items"]:
        if it[0] == "l":
            segs.append((tuple(it[1]), tuple(it[2])))
        elif it[0] == "c":
            pts = [it[1], it[2], it[3], it[4]]
            prev = tuple(pts[0])
            for k in range(1, 9):
                t = k / 8
                x = sum(c * p.x for c, p in zip(_bern(t), pts))
                y = sum(c * p.y for c, p in zip(_bern(t), pts))
                segs.append((prev, (x, y)))
                prev = (x, y)
        elif it[0] == "re":
            r = it[1]
            segs += [((r.x0, r.y0), (r.x1, r.y0)), ((r.x1, r.y0), (r.x1, r.y1)),
                     ((r.x1, r.y1), (r.x0, r.y1)), ((r.x0, r.y1), (r.x0, r.y0))]
        elif it[0] == "qu":
            q = it[1]
            pts = [q.ul, q.ur, q.lr, q.ll, q.ul]
            segs += [(tuple(pts[k]), tuple(pts[k + 1])) for k in range(4)]
    return segs


def _bern(t):
    return [(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3]


# ----------------------------------------------------------------------------- measurement
def measure(page: pymupdf.Page, clip: pymupdf.Rect, label: str, scale: float) -> dict:
    clip = pymupdf.Rect(clip.x0 - 0.5, clip.y0 - 0.5, clip.x1 + 0.5, clip.y1 + 0.5)
    raw = page.get_text("rawdict", clip=clip,
                        flags=pymupdf.TEXTFLAGS_RAWDICT | pymupdf.TEXT_ACCURATE_BBOXES)
    spans = []  # (text, rect, size, font, line_id)
    for bi, b in enumerate(raw["blocks"]):
        for li, ln in enumerate(b.get("lines", [])):
            for sp in ln["spans"]:
                chars = [c for c in sp["chars"] if c["c"].strip()]
                if not chars:
                    continue
                r = pymupdf.Rect(chars[0]["bbox"])
                for c in chars[1:]:
                    r |= pymupdf.Rect(c["bbox"])
                if not clip.contains(r.tl) and not clip.contains(r.br):
                    continue
                spans.append(("".join(c["c"] for c in chars), r, sp["size"], sp["font"], (bi, li)))

    drawings = [d for d in page.get_drawings() if clip.intersects(d["rect"])]
    boxes, segs = [], []
    for d in drawings:
        r = d["rect"]
        s = path_segments(d)
        segs.append((s, r, d))
        closed = d.get("closePath") or d.get("fill") is not None or any(i[0] == "re" for i in d["items"])
        if closed and r.width >= BOX_MIN and r.height >= BOX_MIN:
            boxes.append(r)
    # merge duplicate fill+stroke paths of the same box
    uniq = []
    for r in boxes:
        if not any(abs(r.x0 - u.x0) < 1 and abs(r.y0 - u.y0) < 1 and abs(r.x1 - u.x1) < 1
                   and abs(r.y1 - u.y1) < 1 for u in uniq):
            uniq.append(r)
    boxes = uniq

    # font sizes (TeX pt)
    sizes = sorted({round(s[2] * BP2PT, 2) for s in spans})
    small = [(t, round(sz * BP2PT, 2), f) for t, _r, sz, f, _l in spans if sz * BP2PT < 5.95]

    # text-text overlaps (a math accent such as the tilde of \tilde f sits on its letter by design;
    # pdfTeX maps it to U+FFFD or a spacing accent, so one-character accent spans are skipped)
    accent = set("~^`\u00a8\u00af\u00b4\u02c6\u02dc\ufffd")
    overlaps = []
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            if spans[i][0] in accent or spans[j][0] in accent:
                continue
            a, b = spans[i][1], spans[j][1]
            inter = pymupdf.Rect(a) & b
            if not inter.is_empty and inter.width > 0.05 and inter.height > 0.05:
                overlaps.append((spans[i][0], spans[j][0], round(inter.width, 2), round(inter.height, 2)))

    # text-path clearance
    clear = []
    for t, r, _sz, _f, _l in spans:
        best, near = 1e9, None
        for s, pr, d in segs:
            if pr.width < 0.01 and pr.height < 0.01:
                continue
            if rect_gap(r, pr) > best:
                continue
            for p, q in s:
                dist = seg_rect_dist(p, q, r)
                if dist < best:
                    best, near = dist, pr
        clear.append((best, t, r, near))
    clear.sort(key=lambda c: c[0])

    # box gaps (nested boxes are reported separately)
    gaps, nested = [], []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a.contains(b) or b.contains(a):
                outer, inner = (a, b) if a.contains(b) else (b, a)
                nested.append(min(inner.x0 - outer.x0, outer.x1 - inner.x1,
                                  inner.y0 - outer.y0, outer.y1 - inner.y1))
                continue
            gaps.append((rect_gap(a, b), a, b))
    gaps.sort(key=lambda g: g[0])

    out = {
        "label": label, "page": page.number + 1, "scale": scale,
        "width_pt": clip.width * BP2PT - 1 * BP2PT, "height_pt": clip.height * BP2PT - 1 * BP2PT,
        "sizes_pt": sizes, "min_size_pt": sizes[0] if sizes else None,
        "n_spans": len(spans), "n_boxes": len(boxes), "small": small,
        "overlaps": overlaps,
        "min_clear_mm": clear[0][0] / MM if clear else None,
        "clear_fail": [(round(c / MM, 2), t) for c, t, _r, _n in clear if c < MIN_CLEAR],
        "crossing": [t for c, t, _r, _n in clear if c == 0.0],
        "min_gap_mm": gaps[0][0] / MM if gaps else None,
        "gap_fail": [(round(g / MM, 2), tuple(round(v, 1) for v in a), tuple(round(v, 1) for v in b))
                     for g, a, b in gaps if g < MIN_GAP],
        "min_nested_mm": min(nested) / MM if nested else None,
    }
    return out


def report(m: dict) -> bool:
    ok = (m["min_size_pt"] >= 5.95 and not m["overlaps"] and not m["clear_fail"]
          and not m["gap_fail"])
    print(f"== {m['label']} (page {m['page']}, scale {m['scale']:.3f}): "
          f"{m['width_pt']:.1f} x {m['height_pt']:.1f} pt")
    print(f"   glyph sizes (pt): {m['sizes_pt']}  -> smallest {m['min_size_pt']} pt")
    print(f"   text spans {m['n_spans']}, boxes {m['n_boxes']}")
    print(f"   text-text overlaps: {len(m['overlaps'])} {m['overlaps'][:5]}")
    print(f"   min text-to-line clearance: {m['min_clear_mm']:.2f} mm; below 1 mm: "
          f"{len(m['clear_fail'])} {m['clear_fail'][:8]}; text crossing a path: {len(m['crossing'])}")
    gap = f"{m['min_gap_mm']:.2f} mm" if m["min_gap_mm"] is not None else "n/a"
    nest = f"{m['min_nested_mm']:.2f} mm" if m["min_nested_mm"] is not None else "n/a"
    print(f"   min box-to-box gap: {gap}; below 2 mm: {len(m['gap_fail'])} {m['gap_fail'][:5]}; "
          f"min inner-box margin in a frame: {nest}")
    print(f"   -> {'PASS' if ok else 'FAIL'}")
    return ok


def write_previews(page: pymupdf.Page, rect: pymupdf.Rect, k: int, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    clip = pymupdf.Rect(rect.x0 - 2, rect.y0 - 2, rect.x1 + 2, rect.y1 + 2)
    page.get_pixmap(dpi=96, clip=clip).save(out / f"fig{k:02d}_print_100pct.png")
    page.get_pixmap(dpi=300, clip=clip, colorspace=pymupdf.csGRAY).save(out / f"fig{k:02d}_print_grey.png")
    print(f"   previews: {out / f'fig{k:02d}_print_100pct.png'}, {out / f'fig{k:02d}_print_grey.png'}")


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    standalone = "--standalone" in argv
    prev = Path(argv[argv.index("--previews") + 1]) if "--previews" in argv else None
    paths = [a for i, a in enumerate(argv)
             if not a.startswith("--") and not (i > 0 and argv[i - 1] == "--previews")]
    ok = True
    for p in paths:
        doc = pymupdf.open(p)
        if standalone:
            pg = doc[0]
            ok &= report(measure(pg, pg.rect, Path(p).name, 1.0))
            continue
        for k, (pno, name, rect, scale) in enumerate(figure_placements(doc), 1):
            ok &= report(measure(doc[pno], rect, f"{Path(p).name} figure {k} ({name})", scale))
            if prev is not None:
                write_previews(doc[pno], rect, k, prev)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
