"""Checks of the article figures in figuras/springer/ against the Springer artwork guidelines.

  python src/verify_figspringer.py          format checks only (works from a fresh clone)
  python src/verify_figspringer.py --data   also compares the drawn data with the audited Spanish figures (needs the
                                            checkpoints under outputs/, which are not versioned)

Format checks: text size (>= 8 pt, sub/superscripts included), Arial embedded, width 84 or 174 mm and height <= 234 mm,
line widths >= 0.3 pt, text contrast >= 4.5:1 against white, EPS with embedded fonts, TIFF 600 dpi RGB, PNG and greyscale copy.
Writes figuras/springer/_verify_fonts.csv, _verify_rasters.csv and (with --data) _verify_data.csv.
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks" / "_src"))

import fitz  # PyMuPDF  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from config import PROJ  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
FIGDIR = PROJ / "figuras" / "springer"
STEMS = [f"Fig{i}" for i in range(1, 13)]


def _lum(rgb_int):
    def ch(v):
        v /= 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (rgb_int >> 16) & 255, (rgb_int >> 8) & 255, rgb_int & 255
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def font_report(stem):
    doc = fitz.open(FIGDIR / f"{stem}.pdf")
    page = doc[0]
    sizes, base, colors = [], [], []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            top = max(s["size"] for s in spans)
            for s in spans:
                sizes.append(s["size"])
                colors.append(s["color"])
                if s["size"] >= top - 0.01:
                    base.append(s["size"])
    fonts = page.get_fonts(full=True)
    names = sorted({f[3].split("+")[-1] for f in fonts})
    embedded = all(len(doc.extract_font(f[0])[-1]) > 0 for f in fonts) if fonts else False
    widths = [d["width"] for d in page.get_drawings() if d.get("type") in ("s", "fs") and d.get("width") is not None]
    w_mm, h_mm = page.rect.width / 72 * 25.4, page.rect.height / 72 * 25.4
    meta = doc.metadata
    doc.close()
    contrast = min((1.05 / (_lum(c) + 0.05) for c in colors), default=21.0)
    eps = (FIGDIR / f"{stem}.eps").read_bytes()
    return dict(figure=stem, width_mm=round(w_mm, 1), height_mm=round(h_mm, 1), text_min_pt=round(min(sizes), 2), text_max_pt=round(max(sizes), 2),
                base_min_pt=round(min(base), 2), fonts=" ".join(names), all_arial=all("Arial" in n for n in names), pdf_fonts_embedded=embedded,
                eps_fonts_embedded=(b"sfnts" in eps or b"FontType 3" in eps or b"/FontType 42" in eps), eps_mb=round(len(eps) / 1e6, 1),
                line_min_pt=round(min(widths), 2) if widths else None, text_contrast_min=round(contrast, 1), pdf_title=meta.get("title", ""))


def raster_report(stem):
    tif = Image.open(FIGDIR / f"{stem}.tif")
    png = Image.open(FIGDIR / f"{stem}.png")
    dpi = tif.info.get("dpi", (0, 0))
    return dict(figure=stem, tif_mode=tif.mode, tif_dpi=round(float(dpi[0])), tif_px=f"{tif.size[0]}x{tif.size[1]}",
                tif_width_mm=round(tif.size[0] / 600 * 25.4, 1), tif_mb=round((FIGDIR / f"{stem}.tif").stat().st_size / 1e6, 1),
                png_dpi=round(float(png.info.get("dpi", (0, 0))[0])), gray_copy=(FIGDIR / f"{stem}_gray.png").exists())


def check_format():
    fonts = pd.DataFrame([font_report(s) for s in STEMS])
    rasters = pd.DataFrame([raster_report(s) for s in STEMS])
    pd.set_option("display.width", 220)
    print("=== TEXT, FONTS, SIZE AND LINES ===")
    print(fonts.drop(columns=["pdf_title"]).to_string(index=False))
    print("\n=== RASTERS ===")
    print(rasters.to_string(index=False))
    fonts.to_csv(FIGDIR / "_verify_fonts.csv", index=False, encoding="utf-8")
    rasters.to_csv(FIGDIR / "_verify_rasters.csv", index=False, encoding="utf-8")
    checks = {
        "text >= 8 pt (sub/superscripts included)": fonts.text_min_pt >= 7.99,
        "text <= 12 pt": fonts.text_max_pt <= 12.01,
        "Arial only, embedded in PDF": fonts.all_arial & fonts.pdf_fonts_embedded,
        "fonts embedded in EPS": fonts.eps_fonts_embedded,
        "width 84 or 174 mm": ((fonts.width_mm - 84).abs() < 0.6) | ((fonts.width_mm - 174).abs() < 0.6),
        "height <= 234 mm": fonts.height_mm <= 234,
        "line width >= 0.3 pt": fonts.line_min_pt.fillna(1) >= 0.299,
        "text contrast >= 4.5:1": fonts.text_contrast_min >= 4.5,
        "TIFF RGB at 600 dpi": (rasters.tif_mode == "RGB") & (rasters.tif_dpi == 600),
        "PNG 300 dpi and greyscale copy": (rasters.png_dpi == 300) & rasters.gray_copy,
    }
    print()
    ok_all = True
    for name, series in checks.items():
        ok = bool(series.all())
        ok_all &= ok
        print(f"{'OK  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  -> {[STEMS[i] for i, v in enumerate(series) if not v]}"))
    return ok_all


def check_data():
    """Same data, colour scales and axis limits as the audited Spanish figures (outputs/v18_figuras)."""
    import matplotlib.pyplot as plt

    import figspringer as F
    import v18_figuras_rotulos as R
    V = R.V
    captured = {}
    real = F.es.save_fig_springer
    F.es.save_fig_springer = lambda fig, stem, width, *a, **k: (captured.__setitem__(stem, fig), {"stem": stem})[1]
    D = V.maps_data()
    refs = {
        "Fig1": [R.fig1], "Fig2": [R.fig27], "Fig4": [R.fig5b], "Fig5": [R.fig37], "Fig6": [R.fig29], "Fig7": [R.fig36],
        "Fig8": [V.fig28_es], "Fig9": [R.fig35b], "Fig10": [lambda: R.fig17(D, "Hg")], "Fig11": [lambda: R.fig17(D, "Cd")],
        "Fig12": [lambda: R.fig18(D, "Cd", "agricultural"), lambda: R.fig18(D, "Cd", "residential")],
    }
    ignore = {"Fig2": ("rect",), "Fig10": ("rect",), "Fig11": ("rect",), "Fig12": ("rect",)}
    rows = []
    for stem, fns in refs.items():
        getattr(F, "fig" + stem[3:])()
        new = captured[stem]
        s_new, l_new, n_new = V.signature(new)
        s_ref, l_ref, n_ref = Counter(), [], []
        for fn in fns:
            s, l, n = V.signature(fn())
            s_ref += s
            l_ref += l
            n_ref += n
        drop = ignore.get(stem, ())
        s_new = Counter({k: v for k, v in s_new.items() if k[0] not in drop})
        s_ref = Counter({k: v for k, v in s_ref.items() if k[0] not in drop})
        rows.append({"figure": stem, "v18_source": " + ".join(getattr(f, "__name__", "fig18 (Cd)") for f in fns).replace("<lambda>", "map"),
                     "data_artists_v18": sum(s_ref.values()), "data_artists_new": sum(s_new.values()), "data_identical": s_new == s_ref,
                     "colour_scales_identical": sorted(n_new) == sorted(n_ref), "axis_limits_identical": l_new == l_ref})
        plt.close("all")
    F.es.save_fig_springer = real
    rows.insert(2, {"figure": "Fig3", "v18_source": "plate diagram (no data)", "data_identical": "not applicable"})
    t = pd.DataFrame(rows)
    t.to_csv(FIGDIR / "_verify_data.csv", index=False, encoding="utf-8")
    print("\n=== DATA AGAINST THE AUDITED SPANISH FIGURES ===")
    print(t.to_string(index=False))
    d = t[t.figure != "Fig3"]
    ok = bool(d.data_identical.astype(bool).all() and d.colour_scales_identical.astype(bool).all() and d.axis_limits_identical.astype(bool).all())
    print(f"{'OK  ' if ok else 'FAIL'} same data, colour scales and axis limits in {len(d)} figures with data")
    return ok


def main():
    ok = check_format()
    if "--data" in sys.argv:
        ok = check_data() and ok
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
