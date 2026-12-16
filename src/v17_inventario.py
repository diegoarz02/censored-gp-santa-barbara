"""V17 T1 -- inventario de las 13 figuras del articulo v16: medidas de los PDF del manuscrito, fuentes al ancho final y rotulos en ingles."""
import os
import re
import sys
from pathlib import Path

import fitz
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
OUTD = PROJ / "outputs" / "v17_auditoria"
IMG = Path(os.environ.get("V16_IMG", str(PROJ / "manuscript" / "imagenes")))   # figures of the manuscript, not included
COL, TEXTW, TEXTH = 88.0, 181.0, 241.0      # columna IEEE, ancho de texto y alto de texto supuestos (IEEEtran, carta)

# (numero en el PDF, archivo, ancho final en mm segun main.tex, como se obtiene)
FIGS = [
    (1, "FIG1_sampling_design_and_mercury", COL, "\\columnwidth"),
    (2, "FIG27_censura_espacial", COL, "\\columnwidth"),
    (3, "FIG30_plate_diagram", COL, "\\columnwidth"),
    (4, "FIG5b_prior_predictive_concentrations", COL, "\\columnwidth"),
    (5, "FIG37_trazas_sitio", 0.92 * TEXTW, "0.92\\textwidth (figure*)"),
    (6, "FIG29_trazas_no_convergencia", COL, "\\columnwidth"),
    (7, "FIG36_ppc_final", COL, "\\columnwidth"),
    (8, "FIG28_coverage_three_models", None, "\\columnwidth con height=0.22\\textheight, keepaspectratio"),
    (9, "FIG35b_sbc_ranks_5param", 0.92 * TEXTW, "0.92\\textwidth (figure*)"),
    (10, "FIG17_Hg_mean_and_uncertainty", COL, "1\\linewidth"),
    (11, "FIG17_Cd_mean_and_uncertainty", COL, "1\\linewidth"),
    ("12a", "FIG18_Cd_exceedance", 0.70 * COL, "subfloat 0.70\\linewidth"),
    ("12b", "FIG18_Cd_exceedance_residential", 0.70 * COL, "subfloat 0.70\\linewidth"),
]
ENG = re.compile(r"\b(the|of|and|exceed|standard|posterior|median|predictive|probability|prior|mean|uncertainty|sampling|design|mercury|cadmium|iteration|chain|trace|coverage|censor|detect|observed|replicat|rank|count|density|concentration|red line|distance|mining|feature|sites?|location|dump|background|simple|composite|unlabelled|waste)\b", re.I)


def medir(stem, final_mm):
    d = fitz.open(IMG / f"{stem}.pdf")
    pg = d[0]
    w_mm, h_mm = pg.rect.width / 72 * 25.4, pg.rect.height / 72 * 25.4
    if final_mm is None:                    # FIG28: width=columnwidth, height<=0.22 textheight
        s = min(COL / w_mm, 0.22 * TEXTH / h_mm)
        final_mm = w_mm * s
    s = final_mm / w_mm
    spans = []
    for b in pg.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for sp in ln["spans"]:
                if sp["text"].strip():
                    spans.append((sp["size"], sp["text"].strip()))
    d.close()
    if not spans:
        return dict(w_mm=w_mm, h_mm=h_mm, final_mm=final_mm, escala=s, fmin=None, fmin_txt="", fonts_n=0, textos=[])
    top = min(spans, key=lambda x: x[0])
    sizes = sorted(set(round(x[0], 1) for x in spans))
    texts = []
    for sz, t in spans:
        if t not in texts:
            texts.append(t)
    return dict(w_mm=w_mm, h_mm=h_mm, final_mm=final_mm, escala=s, fmin=top[0] * s, fmin_txt=top[1], fonts_n=len(spans), nativo_min=top[0], tamanos=sizes, textos=texts)


def main():
    rows, md = [], []
    es = pd.read_csv(OUTD / "verificacion_figuras.csv")
    for num, stem, fm, ancho_txt in FIGS:
        m = medir(stem, fm)
        topo = {"Santa Bárbara", "Yanamina", "Suytococha", "Carnicería"}
        eng = [t for t in m["textos"] if re.search(r"[A-Za-z]{4,}", t) and t not in topo]
        rows.append({"fig": num, "archivo": stem + ".pdf", **{k: m[k] for k in ("w_mm", "h_mm", "final_mm", "escala", "fmin", "fmin_txt")}, "n_rotulos_en_ingles": len(eng), "rotulos_en_ingles": " | ".join(eng)})
    inv = pd.DataFrame(rows)
    inv.to_csv(OUTD / "T1_medidas_originales.csv", index=False)
    print(inv[["fig", "archivo", "w_mm", "h_mm", "final_mm", "escala", "fmin", "fmin_txt", "n_rotulos_en_ingles"]].round(2).to_string())


if __name__ == "__main__":
    main()
