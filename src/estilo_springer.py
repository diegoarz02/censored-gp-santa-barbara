"""Figure style and export for the Springer artwork guidelines (Environmental Monitoring and Assessment).

Kept apart from `estilo_figuras.py` on purpose: the Spanish figures are not touched. Writes only to `figuras/springer/`.

- Final width exactly 84 mm (one column) or 174 mm (full width), height at most 234 mm; the figure is created at that size
  (`figsize` in inches) and never rescaled.
- Arial/Helvetica everywhere, including mathtext; one size, 9 pt, for every text element (sub/superscripts 8.1 pt);
  fonts embedded (`pdf.fonttype` / `ps.fonttype` = 42).
- No titles or captions inside the figure, only (a), (b) labels.
- Each category has a line style or marker (or hatch) besides its colour, so it survives greyscale.
- Output per figure: EPS, PDF, TIFF (600 dpi, RGB 8 bit), PNG (300 dpi) and a greyscale control copy.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import PROJ  # noqa: E402
import estilo_figuras as ef  # noqa: E402

# --------------------------------------------------------------------------------- page geometry
MM = 1 / 25.4
SPRINGER_FIG = PROJ / "figuras" / "springer"
SPRINGER_FIG.mkdir(parents=True, exist_ok=True)

W1_SPRINGER = 84 * MM     # one column, 3.3071 in
W2_SPRINGER = 174 * MM    # full width, 6.8504 in
MAX_H_SPRINGER = 234 * MM  # 9.2126 in

FS_TICK = 9
FS_LABEL = 9
FS_LEGEND = 9
FS_PANEL = 9

# Same hues as estilo_figuras.py (rule 2 of H2.0: one colour per entity across the whole
# manuscript) -- Springer only changes typography/layout/accessibility, not the colour identity a
# reader already learned from the Spanish-language figures.
C_CENSORED, C_SUB_GP, C_KRIGING, C_REF = ef.C_CENSORED, ef.C_SUB_GP, ef.C_KRIGING, ef.C_REF
MODEL_COLOR = ef.MODEL_COLOR
MODEL_SHORT = ef.MODEL_SHORT
METAL_MARKER = ef.METAL_MARKER
METAL_COLOR = ef.METAL_COLOR
CMAP_MAG = ef.CMAP_MAG

# Accessibility (Springer rule 5): each MODEL gets its own line style and marker, not colour alone --
# verified by converting to greyscale (see `grayscale_thumbnail` below).
MODEL_LINESTYLE = {
    "censored GP": "-",
    "GP with L/2": "--",
    "ordinary kriging L/2": ":",
    "global mean with L/2": "-.",
    "intercept (detections)": (0, (1, 1)),
}
MODEL_MARKER = {
    "censored GP": "o",
    "GP with L/2": "s",
    "ordinary kriging L/2": "^",
    "global mean with L/2": "D",
    "intercept (detections)": "v",
}

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": FS_LABEL, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_LABEL,
    "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_LEGEND,
    "hatch.linewidth": 0.6, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.direction": "out", "ytick.direction": "out",
    "lines.linewidth": 1.2, "lines.markersize": 3.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": "#dedbd6", "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "savefig.dpi": 600, "savefig.bbox": "standard", "figure.dpi": 140,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.prop_cycle": mpl.cycler(color=[C_CENSORED, C_SUB_GP, C_KRIGING, C_REF]),
}


def apply_style_springer() -> None:
    plt.rcParams.update(RC)


apply_style_springer()


def panel_label(ax, letter: str, dx: float = -0.02, dy: float = 1.06) -> None:
    """(a), (b), ... only -- Springer forbids a descriptive title inside the figure."""
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=FS_PANEL,
            fontweight="bold", ha="left", va="bottom")


def save_fig_springer(fig, stem: str, width_mm: float, verify: bool = True, title: str | None = None, outdir=None) -> dict:
    """EPS + PDF (vector, embedded fonts), TIFF (600 dpi, RGB 8 bit), PNG (300 dpi) and a greyscale copy.

    The figure must already be at final size (`figsize` set before this call); nothing is rescaled. Metadata are neutral:
    the title of the figure and nothing about the author or the journal. Sizes are measured from what reached disk.
    """
    from PIL import Image
    apply_style_springer()
    out = Path(outdir) if outdir else SPRINGER_FIG
    out.mkdir(parents=True, exist_ok=True)
    title = title or stem
    pdf, eps, tif, png = (out / f"{stem}.{e}" for e in ("pdf", "eps", "tif", "png"))
    fig.savefig(pdf, dpi=300, metadata={"Title": title, "Creator": "matplotlib", "Producer": "matplotlib", "CreationDate": None})
    eps_ok = True
    try:
        fig.savefig(eps, dpi=300, metadata={"Creator": "matplotlib"})   # rasterised map layers at 300 dpi (halftone); vectors stay vectors
        raw = eps.read_bytes()
        raw = re.sub(rb"%%Title: [^\r\n]*", ("%%Title: " + title).encode("ascii", "replace"), raw, count=1)
        eps.write_bytes(raw)
    except Exception as exc:                                        # noqa: BLE001
        eps_ok = False
        print(f"  EPS FAILED for {stem}: {exc!r}")
    fig.savefig(tif, dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    # the Agg TIFF comes out as RGBA; the guidelines ask for 8-bit RGB
    im = Image.open(tif).convert("RGB")
    im.save(tif, compression="tiff_lzw", dpi=(600, 600), description=title, software="matplotlib")
    fig.savefig(png, dpi=300, metadata={"Title": title, "Software": "matplotlib"})
    Image.open(png).convert("RGB").convert("L").save(out / f"{stem}_gray.png", dpi=(300, 300))
    declared = fig.get_size_inches() * 25.4
    info = {"stem": stem, "declared_w_mm": float(declared[0]), "declared_h_mm": float(declared[1]), "eps_ok": eps_ok}
    if verify:
        im = Image.open(tif)
        actual_w, actual_h = im.size[0] / 600 * 25.4, im.size[1] / 600 * 25.4
        info.update(actual_w_mm=actual_w, actual_h_mm=actual_h, width_ok=abs(actual_w - width_mm) <= 0.6, height_ok=actual_h <= 234.6)
        print(f"saved: {stem} | {actual_w:.0f}x{actual_h:.0f} mm | eps={'ok' if eps_ok else 'FAIL'} | "
              f"eps {eps.stat().st_size / 1e6:.1f} MB, tif {tif.stat().st_size / 1e6:.1f} MB"
              + ("" if info["width_ok"] else f"  <-- CHECK width, declared {width_mm:.0f} mm"))
    return info
