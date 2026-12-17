"""Developer tooling: measure the curated Illustrator figures so code can reproduce them.

The final figures were finished by hand in Illustrator. These helpers read an .ai page
(PDF-compatible, opened read-only) and report what is there -- text runs with font,
size, colour and position; marker / line / fill styles; long straight strokes (axis
spines, ticks) -- inside a region of the page, so a plotting function can be written to
match it point for point. Nothing here writes to the .ai files.

Coordinates are PDF points with the origin at the TOP-LEFT of the page (PyMuPDF's
convention); `utils.exactfig` uses the same convention.
"""
from __future__ import annotations

import collections
from pathlib import Path

import fitz  # PyMuPDF


def open_page(ai_path, page_index):
    doc = fitz.open(str(ai_path))
    return doc, doc[page_index]


def _in(rect, region, tol=0.5):
    if region is None:
        return True
    x0, y0, x1, y1 = region
    return rect.x0 >= x0 - tol and rect.y0 >= y0 - tol and rect.x1 <= x1 + tol and rect.y1 <= y1 + tol


def _rgb(c):
    if c is None:
        return None
    return '#%02x%02x%02x' % tuple(int(round(v * 255)) for v in c[:3])


def texts(page, region=None):
    """Text runs: (string, font, size, colour, bbox, direction)."""
    out = []
    for b in page.get_text('dict')['blocks']:
        for line in b.get('lines', []):
            for s in line['spans']:
                r = fitz.Rect(s['bbox'])
                if s['text'].strip() and _in(r, region):
                    out.append(dict(text=s['text'], font=s['font'], size=round(s['size'], 2),
                                    color='#%06x' % s['color'], bbox=tuple(round(v, 1) for v in r),
                                    origin=tuple(round(v, 1) for v in s['origin']),
                                    dir=tuple(round(v, 2) for v in line['dir'])))
    return out


def drawings(page, region=None):
    return [d for d in page.get_drawings() if _in(d['rect'], region)]


def style_summary(page, region=None, top=30):
    """Most common (type, fill, stroke, width, size) combinations -> markers, lines, fills."""
    k = collections.Counter()
    for d in drawings(page, region):
        r = d['rect']
        k[(d['type'], _rgb(d.get('fill')), _rgb(d.get('color')), round(d.get('width') or 0, 2),
           round(r.width, 1), round(r.height, 1), round(d.get('fill_opacity') or 1, 2))] += 1
    return k.most_common(top)


def straight_lines(page, region=None, min_len=8):
    """Long horizontal / vertical stroked segments (axis spines, grid, reference lines)."""
    out = []
    for d in drawings(page, region):
        if d.get('color') is None:
            continue
        for it in d['items']:
            if it[0] != 'l':
                continue
            p, q = it[1], it[2]
            if abs(p.x - q.x) < 0.2 and abs(p.y - q.y) >= min_len:
                out.append(('v', round(p.x, 2), round(min(p.y, q.y), 2), round(max(p.y, q.y), 2),
                            _rgb(d['color']), round(d['width'] or 0, 2), d.get('dashes')))
            elif abs(p.y - q.y) < 0.2 and abs(p.x - q.x) >= min_len:
                out.append(('h', round(p.y, 2), round(min(p.x, q.x), 2), round(max(p.x, q.x), 2),
                            _rgb(d['color']), round(d['width'] or 0, 2), d.get('dashes')))
    return out


def ticks(page, region=None, max_len=6):
    """Short stroked segments (tick marks): orientation, position, length, width."""
    out = []
    for d in drawings(page, region):
        if d.get('color') is None:
            continue
        for it in d['items']:
            if it[0] != 'l':
                continue
            p, q = it[1], it[2]
            L = abs(p.x - q.x) + abs(p.y - q.y)
            if 0.5 <= L <= max_len and (abs(p.x - q.x) < 0.1 or abs(p.y - q.y) < 0.1):
                out.append(('v' if abs(p.x - q.x) < 0.1 else 'h', round(p.x, 2), round(p.y, 2),
                            round(q.x, 2), round(q.y, 2), round(d['width'] or 0, 2)))
    return out


def render(page, region=None, dpi=300, out=None):
    clip = fitz.Rect(region) if region else None
    pix = page.get_pixmap(dpi=dpi, clip=clip, alpha=False)
    if out:
        pix.save(str(out))
    return pix


def report(ai_path, page_index, region=None, out_png=None):
    """Print a human-readable spec of one region (typically one panel)."""
    doc, page = open_page(ai_path, page_index)
    print(f'== {Path(ai_path).name} p{page_index} region={region} page={tuple(page.rect)}')
    print('-- texts (text | font size colour | bbox | dir)')
    for t in texts(page, region):
        print(f"  {t['text']!r:40.40} | {t['font']} {t['size']} {t['color']} | {t['bbox']} | {t['dir']}")
    print('-- styles (type fill stroke width w h opacity): count')
    for k, v in style_summary(page, region):
        print(f'  {v:5d}  {k}')
    print('-- straight lines (orient pos from to colour width dashes)')
    for s in straight_lines(page, region):
        print('  ', s)
    if out_png:
        render(page, region, out=out_png)
        print('-- rendered ->', out_png)
    doc.close()


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    a = sys.argv[1:]
    region = tuple(float(v) for v in a[2].split(',')) if len(a) > 2 else None
    report(a[0], int(a[1]), region, a[3] if len(a) > 3 else None)


def opacities(page):
    """Opacity values (/ca fill, /CA stroke) of the page's ExtGState resources.

    PyMuPDF's drawing dicts do not always carry transparency, so read the graphics
    states directly; match them to elements by value (e.g. 0.27 shading, 0.55 dots).
    """
    import re
    doc = page.parent
    out = {}
    res = doc.xref_get_key(page.xref, 'Resources')
    txt = doc.xref_object(page.xref) + (doc.xref_object(int(res[1].split()[0])) if res[0] == 'xref' else res[1])
    m = re.search(r'/ExtGState\s*(<<.*?>>|\d+ 0 R)', txt, re.S)
    if not m:
        return out
    block = m.group(1)
    if block.endswith('R'):
        block = doc.xref_object(int(block.split()[0]))
    for nm, ref in re.findall(r'/(\w+)\s+(\d+) 0 R', block):
        o = doc.xref_object(int(ref))
        ca = re.search(r'/ca\s+([\d.]+)', o)
        CA = re.search(r'/CA\s+([\d.]+)', o)
        out[nm] = (float(ca.group(1)) if ca else None, float(CA.group(1)) if CA else None)
    return out
