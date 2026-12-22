"""Draw manuscript figures at their final page size, matching the curated Illustrator files.

Every figure is ONE matplotlib figure the size of the Illustrator artboard (in points), and
every axes is placed at the rectangle measured from the .ai page with `utils.aispec`.
Nothing is rescaled afterwards, so a 7 pt label in code is a 7 pt label on the page.

Coordinates: points, origin at the TOP-LEFT of the page (same as PyMuPDF / aispec).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

PT = 1 / 72  # inch per point

# House style measured from the curated figures (Figure 2-4, S1-S11; .ai numbering).
INK = '#231f20'          # Illustrator's CMYK black as it appears in the files
FONT = 'Arial'
FS = 7.0                 # body text: tick labels, axis labels, legends
FS_LETTER = 9.0          # panel letters, Arial Bold
MARKER_EDGE_W = 0.25     # dot outline width (pt)
MARKER_EDGE = INK


def rc():
    """rcParams for the curated style (call once before drawing)."""
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': [FONT, 'Helvetica', 'DejaVu Sans'],
        'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS,
        'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS,
        'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5, 'axes.labelpad': 2.0,
        'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
        'xtick.color': INK, 'ytick.color': INK,
        'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'legend.handlelength': 1.2, 'legend.borderaxespad': 0.2,
        'legend.handletextpad': 0.4, 'legend.labelspacing': 0.25,
        'lines.linewidth': 0.75, 'patch.linewidth': 0.5,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.transparent': False, 'figure.dpi': 100,
    })


class Page:
    """A figure the size of an Illustrator artboard; place axes in page points."""

    def __init__(self, width_pt, height_pt):
        rc()
        self.w, self.h = float(width_pt), float(height_pt)
        self.fig = plt.figure(figsize=(self.w * PT, self.h * PT))

    def rect(self, x0, y0, x1, y1):
        """Top-left page points -> matplotlib figure fraction [left, bottom, width, height]."""
        return [x0 / self.w, 1 - y1 / self.h, (x1 - x0) / self.w, (y1 - y0) / self.h]

    def axes(self, x0, y0, x1, y1, **kw):
        """Axes whose PLOT AREA (the spine box) is exactly (x0, y0)-(x1, y1)."""
        return self.fig.add_axes(self.rect(x0, y0, x1, y1), **kw)

    def text(self, x, y, s, size=FS, weight='normal', ha='left', va='baseline', **kw):
        """Text at page points; default anchor is the baseline, as aispec reports `origin`."""
        return self.fig.text(x / self.w, 1 - y / self.h, s, fontsize=size, fontweight=weight,
                             ha=ha, va=va, **kw)

    def letter(self, x, y, s):
        """Panel letter; (x, y) = baseline origin measured from the .ai."""
        return self.text(x, y, s, size=FS_LETTER, weight='bold')

    def save(self, stem, dpi=300):
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(stem.with_suffix('.pdf'))
        self.fig.savefig(stem.with_suffix('.png'), dpi=dpi)
        return stem


def compare(generated_pdf, ai_path, ai_page, out_png, region=None, dpi=200):
    """Side-by-side + overlay of a generated page and the curated .ai page (same size).

    Left: .ai; middle: generated; right: overlay (.ai in red, generated in blue; black =
    both). Use it to check alignment, sizes and styles panel by panel.
    """
    import fitz
    import numpy as np
    from PIL import Image

    def grab(path, idx):
        d = fitz.open(str(path))
        p = d[idx]
        clip = fitz.Rect(region) if region else None
        pix = p.get_pixmap(dpi=dpi, clip=clip, alpha=False)
        im = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
        d.close()
        return im

    a = grab(ai_path, ai_page)
    g = grab(generated_pdf, 0).resize(a.size)
    ga = np.asarray(a.convert('L'), float) / 255
    gg = np.asarray(g.convert('L'), float) / 255
    ov = np.stack([gg, np.minimum(ga, gg), ga], -1)  # red where only .ai ink, blue where only generated
    ov = Image.fromarray((ov * 255).astype('uint8'))
    W, H = a.size
    S = Image.new('RGB', (3 * W, H), 'white')
    for i, im in enumerate((a, g, ov)):
        S.paste(im, (i * W, 0))
    S.save(out_png)
    return out_png
