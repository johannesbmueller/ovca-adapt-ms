"""Assemble the per-panel outputs into multipanel figures laid out like the manuscript.

Legacy tool of the default (pre-recal) figure set. Its layouts, keys (S05-S11), panel folders
and output names follow the ORIGINAL numbering of the curated Illustrator artboards in
manuscript/supplement/, not the published numbering (supplement renumbered 2026-12-17 and
2026-12-22; see PIPELINE.md section 6). The published figures come from src/exact/.

The layouts (page size and one box per panel, in pt, origin top-left) were measured from
the author's final Illustrator artboards (panel-letter positions and content extents);
the Illustrator files themselves are never modified. Each panel PDF is placed as vector
art, scaled to fit its box with the aspect ratio kept, anchored top-left -- so the panel
letter that every panel carries lands where the letter sits in the published figure.

Static artwork that is not data-dependent (the Figure 3A schematic) is copied from the
author's artboard if it is present (read-only), otherwise the pipeline panel is used.

Reads   config.PANELS/<Figure>/<letter>_*.pdf
        manuscript/figures/Figure3.ai (optional, Figure 3A only)
Writes  manuscript/figures_updated/<name>.{pdf,png}

  python assemble_figures.py              # all figures
  python assemble_figures.py Figure2 S05  # selected
"""
import glob
import os
import sys

import fitz

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config  # noqa: E402

OUT = config.MANUSCRIPT / 'figures_updated'
DPI = 300


def grid(cols, rows, letters, right, bottom):
    """Boxes for a regular grid: cols = left edges, rows = top edges (row-major letters)."""
    xs = list(cols) + [right]
    ys = list(rows) + [bottom]
    out, k = {}, 0
    for r in range(len(rows)):
        for c in range(len(cols)):
            if k < len(letters):
                out[letters[k]] = (xs[c], ys[r], xs[c + 1], ys[r + 1])
                k += 1
    return out


# name: (panel folder, page (w, h), {panel key: box}, output stem)
LAYOUTS = {
    'Figure2': ('Figure2', (534, 781), {
        'A': (10, 2, 534, 220),
        'BCD': (10, 220, 534, 612),        # composite, placed at its exact size
        'E': (317, 410, 426, 514), 'F': (426, 410, 534, 514),
        'G': (316, 514, 425, 612), 'H': (425, 514, 534, 612),
    }, 'Figure2'),
    'Figure3': ('Figure3', (534, 781), {
        'A': (0, 0, 534, 214),          # author artwork, copied at 1:1
        'B': (6, 201, 260, 448), 'C': (260, 201, 534, 448),
        'D': (6, 448, 261, 674), 'E': (261, 448, 394, 674), 'F': (394, 448, 534, 674),
    }, 'Figure3'),
    'Figure4': ('Figure4', (534, 781), {
        'A': (4, 4, 197, 205), 'B': (197, 4, 351, 205), 'C': (351, 4, 534, 205),
        'D': (4, 205, 170, 287), 'E': (5, 287, 170, 422),
        'F': (170, 205, 362, 422), 'G': (362, 205, 534, 422),
    }, 'Figure4'),
    'S01': ('SupplFigureS01', (493, 748),
            grid([7, 171, 334], [-2, 197, 357], 'ABCDEFGHI', 493, 514),
            'Supplementary_Figure_S01'),
    'S02': ('SupplFigureS02', (534, 781), {
        'A': (3, 0, 534, 220), 'B': (3, 220, 534, 481)}, 'Supplementary_Figure_S02'),
    'S03': ('SupplFigureS03', (534, 781), {'A': (0, 0, 534, 536)}, 'Supplementary_Figure_S03'),
    'S04': ('SupplFigureS04', (534, 781), {
        'A': (3, -2, 171, 155), 'B': (171, -2, 342, 155), 'E': (342, -2, 534, 201),
        'C': (3, 155, 169, 323), 'D': (169, 156, 342, 323),
        'H': (407, 201, 534, 295), 'I': (407, 295, 534, 389), 'J': (407, 389, 534, 498),
        'F': (7, 323, 166, 498), 'G': (166, 323, 407, 498)}, 'Supplementary_Figure_S04'),
    'S05': ('SupplFigureS05', (493, 748), {
        **grid([5, 152], [0, 117, 219, 321, 424], 'ABCDEFGHIJ', 295, 561),
        'K': (295, 40, 493, 307), 'L': (295, 307, 493, 561)}, 'Supplementary_Figure_S05'),
    'S06': ('SupplFigureS06', (493, 748),
            grid([8, 256], [6, 159, 314, 474], 'ABCDEFGH', 493, 625),
            'Supplementary_Figure_S06'),
    'S07': ('SupplFigureS07', (493, 762),
            grid([5, 254], [-1, 149, 300, 452, 603], 'ABCDEFGHIJ', 493, 759),
            'Supplementary_Figure_S07'),
    'S08': ('SupplFigureS08', (493, 748), {
        'A': (11, 6, 493, 93), 'B': (11, 93, 493, 270),
        'C': (11, 270, 185, 424), 'D': (185, 270, 346, 424), 'E': (346, 270, 493, 424),
        'F': (12, 424, 343, 579), 'G': (343, 424, 493, 579)}, 'Supplementary_Figure_S08'),
    'S09': ('SupplFigureS09', (493, 748),
            grid([14, 268], [5, 253], 'ABCD', 493, 476), 'Supplementary_Figure_S09'),
    'S10': ('SupplFigureS10', (493, 748), {
        'A': (16, 27, 345, 226), 'B': (345, 27, 493, 226),
        'C': (16, 226, 277, 451), 'D': (277, 226, 493, 451),
        'E': (16, 451, 277, 672), 'F': (277, 448, 493, 672)}, 'Supplementary_Figure_S10'),
    'S11': ('SupplFigureS11', (493, 748),
            grid([4, 253], [2, 151, 309], 'ABCDEF', 493, 450), 'Supplementary_Figure_S11'),
}
# The analysis without metastasis to the ovary uses the main-figure layouts.
LAYOUTS['Figure3_noMtO'] = ('Figure3_noMtO',) + LAYOUTS['Figure3'][1:3] + ('Figure3_noMtO',)
LAYOUTS['Figure4_noMtO'] = ('Figure4_noMtO',) + LAYOUTS['Figure4'][1:3] + ('Figure4_noMtO',)

# (figure, key): (artboard file, page index, clip rects copied 1:1). The schematic's mini
# ROC axes reach a few pt below the top of panels B/C (whose PDFs have a white background),
# so author artwork is drawn last, as the main block plus two strips that skip the
# artboard's own B/C letters.
_F3A = (config.FIGURES / 'Figure3.ai', 2,
        [(0, 0, 534, 199), (40, 199, 250, 210), (275, 199, 534, 210)])
STATIC = {('Figure3', 'A'): _F3A, ('Figure3_noMtO', 'A'): _F3A}


# Panel-letter positions (top-left of the glyph, pt) from the published artboards.
LETTERS = {
    'Figure2': {'A': (10, 2), 'D': (10, 220), 'B': (300, 220), 'C': (10, 412),
                'E': (317, 410), 'F': (426, 410), 'G': (316, 514), 'H': (425, 514)},
    'Figure3': {'B': (6, 201), 'C': (260, 201), 'D': (6, 448), 'E': (261, 448),
                'F': (394, 448)},
    'Figure4': {'A': (4, 4), 'B': (197, 4), 'C': (351, 4), 'D': (4, 205), 'E': (5, 287),
                'F': (170, 205), 'G': (362, 205)},
    'S01': {k: (x, y) for k, x, y in zip('ABCDEFGHI', [7, 171, 334] * 3,
                                          [-2] * 3 + [197] * 3 + [357] * 3)},
    'S02': {'A': (3, 0), 'B': (3, 220)},
    'S03': {},
    'S04': {'A': (3, -2), 'B': (171, -2), 'C': (3, 155), 'D': (169, 156), 'E': (342, -2),
            'F': (7, 323), 'G': (166, 323), 'H': (407, 201), 'I': (407, 295), 'J': (407, 389)},
    'S05': {'A': (5, 15), 'B': (152, 15), 'C': (5, 117), 'D': (152, 117), 'E': (6, 219),
            'F': (155, 223), 'G': (5, 321), 'H': (152, 321), 'I': (7, 424), 'J': (153, 424),
            'K': (295, 52), 'L': (302, 307)},
    'S06': {k: (x, y) for k, x, y in zip('ABCDEFGH', [8, 256] * 4,
                                          [6, 6, 159, 159, 314, 314, 474, 474])},
    'S07': {k: (x, y) for k, x, y in zip('ABCDEFGHIJ', [5, 254] * 5,
                                          [-1, -1, 149, 149, 300, 300, 452, 452, 603, 603])},
    'S08': {'A': (11, 6), 'B': (11, 93), 'C': (11, 270), 'D': (185, 270), 'E': (346, 270),
            'F': (12, 424), 'G': (343, 424)},
    'S09': {'A': (14, 5), 'B': (268, 5), 'C': (12, 253), 'D': (268, 253)},
    'S10': {'A': (16, 27), 'B': (345, 27), 'C': (16, 226), 'D': (277, 226), 'E': (16, 451),
            'F': (277, 448)},
    'S11': {k: (x, y) for k, x, y in zip('ABCDEF', [4, 253] * 3, [2, 2, 151, 151, 309, 309])},
}
LETTERS['Figure3_noMtO'] = LETTERS['Figure3']
LETTERS['Figure4_noMtO'] = LETTERS['Figure4']
LETTER_SIZE = 9
INSET = (6, 4)        # panel content starts this far right/down of its letter


def panel_file(folder, key):
    hits = sorted(glob.glob(str(config.PANELS / folder / f'{key}_*.pdf')))
    return hits[0] if hits else None


def place(page, src_pdf, box, exact=False, src_page=0, clip=None):
    """Draw page `src_page` of `src_pdf` into `box`, aspect kept, anchored top-left."""
    src = fitz.open(src_pdf)
    r = fitz.Rect(clip) if clip else src[src_page].rect
    x0, y0, x1, y1 = box
    s = 1.0 if exact else min((x1 - x0) / r.width, (y1 - y0) / r.height)
    target = fitz.Rect(x0, y0, x0 + r.width * s, y0 + r.height * s)
    page.show_pdf_page(target, src, src_page, clip=r if clip else None, keep_proportion=True)
    return s


def assemble(name):
    folder, (w, h), boxes, stem = LAYOUTS[name]
    doc = fitz.open()
    page = doc.new_page(width=w, height=h)
    report = []
    for key, box in boxes.items():
        st = STATIC.get((name, key))
        if st and os.path.exists(st[0]):
            continue                                   # drawn last, see below
        f = panel_file(folder, key)
        if f is None:
            report.append(f'{key}: MISSING')
            continue
        if key == 'BCD':
            s = place(page, f, box, exact=True)
        else:
            dx, dy = INSET if key in LETTERS.get(name, {}) else (0, 0)
            s = place(page, f, (box[0] + dx, box[1] + dy, box[2], box[3]))
        report.append(f'{key}: x{s:.2f}')
    for key in boxes:
        st = STATIC.get((name, key))
        if st and os.path.exists(st[0]):
            for c in st[2]:
                place(page, str(st[0]), c[:2] + c[2:], exact=True, src_page=st[1], clip=c)
            report.append(f'{key}: author artwork')
    for key, (x, y) in LETTERS.get(name, {}).items():
        if name.startswith('Figure2') and key in 'BCD':
            continue                                   # the composite carries B, C, D
        if (name, key) in STATIC:
            continue
        page.insert_text((x, max(y, 0) + LETTER_SIZE * 0.86), key, fontsize=LETTER_SIZE,
                         fontname='hebo', color=(0, 0, 0))
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f'{stem}.pdf'
    doc.save(pdf, deflate=True)
    page.get_pixmap(dpi=DPI, alpha=False).save(OUT / f'{stem}.png')
    print(f'{stem}: ' + ', '.join(report))


if __name__ == '__main__':
    names = sys.argv[1:] or list(LAYOUTS)
    for n in names:
        assemble(n if n in LAYOUTS else f'S{n[1:].zfill(2)}' if n.startswith('S') else n)
    print(f'\nwritten to {OUT}')
