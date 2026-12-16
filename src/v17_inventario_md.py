"""V17 T1 -- escribe outputs/v17_auditoria/inventario_figuras.md a partir de las medidas de los PDF (v17_inventario.py) y de verificacion_figuras.csv."""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v17_inventario as I  # noqa: E402

OUTD = I.OUTD
ver = pd.read_csv(OUTD / "verificacion_figuras.csv").set_index("figura")

# numero de figura en el PDF = orden de \begin{figure} en main.tex; script y funcion; datos; problemas
INFO = {
    "FIG1_sampling_design_and_mercury": dict(
        script="`src/fig1_control.py::main` (escribe `figuras/FIG1_sampling_design_and_mercury.pdf/.tif`)",
        datos="`data/final/santa_barbara_soil.csv` (114 ubicaciones; concentraciones de Hg; estrato), `data/final/mine_workings.csv` (botaderos)",
        problemas=["La flecha de norte («N») cae encima de los cuadrados del estrato de fondo en los dos paneles, es decir, tapa datos.",
                   "Rótulo del eje este con «EPSG:32718» incluido: largo para el ancho de columna.",
                   "Texto de 8 pt a 140 mm de ancho que en la columna de 88 mm queda a la escala 0.63."]),
    "FIG27_censura_espacial": dict(
        script="`src/figspringer.py::fig2` (usa `src/mapas_f3.py::load` para el relieve sombreado)",
        datos="`data/final/santa_barbara_soil.csv` (censura del Cd, `dist_any_working_m` de Cd, Sb y Ag); DEM de `mapas_f3.load`",
        problemas=["Texto de 8 a 10 pt en 174 mm de ancho: a 88 mm queda a la escala 0.51.",
                   "La leyenda del panel (a) y la del (b) comparten espacio con los ejes; los rótulos están en inglés."]),
    "FIG30_plate_diagram": dict(
        script="`src/c2_plate_diagram.py` (diagrama dibujado a mano; no lee el modelo)",
        datos="ninguno (diagrama); el modelo de referencia es `notebooks/_src/sbmodel.py::build_censored_gp`",
        problemas=["No coincide con `build_censored_gp`: el nodo se llama LOD (el código usa LD, `reported_limit`); la placa se indexa con N y s (el texto usa n = 114 e i).",
                   "Omite log τ y m_i, que sí entran en σ_i = σ_n·exp(log τ·m_i) (ec. 7 del texto).",
                   "σ_n aparece como raíz, pero en el código es determinista: σ_n = σ_tot·√(1−ρ). Lo mismo vale para σ_f.",
                   "β agrupa a β0, que tiene su propio prior N(ȳ, 0.7²); el nodo r y el umbral L figuran como si fueran parte de la especificación principal, que usa L = LD fijo.",
                   "El predictor se llama η(s) en el texto, pero en el código `eta` es σ_f y el predictor es `mu`.",
                   "El pie de la figura reconoce que está en inglés y que omite nodos."]),
    "FIG5b_prior_predictive_concentrations": dict(
        script="`src/figspringer.py::fig4` (`_prior_predictive_concentrations`)",
        datos="priors de `sbmodel` (SD_BETA, SD_SIGMA, SD_BETA0, `ell_prior_params`), valores observados de `data/final/santa_barbara_soil.csv`",
        problemas=["El eje y llega a −0.24 porque las marcas de los valores observados se dibujan debajo de cero dentro de los mismos ejes: parece una densidad negativa. Ninguna curva es negativa (son histogramas de densidad; mínimo 0.0).",
                   "190 mm de ancho reducidos a 88: texto a la escala 0.46, 2.6 pt."]),
    "FIG37_trazas_sitio": dict(
        script="`src/v16_ppc.py::fig_traces`",
        datos="`outputs/idata/main_{As,Ba,Pb}.nc`, `probe_Hg_strict_2026-10-26_ta0999.nc` (Hg reforzado), `flip_LD_Cd.nc` (Cd)",
        problemas=["main.tex la incluye con 0.92\\textwidth (≈ 166.5 mm, no 181 mm): el texto de 8 pt queda a 7.4 pt y los subíndices a 5.1 pt (tamaño nativo 5.6 pt × 0.88).",
                   "Los rótulos de eje y de iteración están en inglés (`Draw (after warm-up)`)."]),
    "FIG29_trazas_no_convergencia": dict(
        script="`src/a2_baseline_no_convergencia.py` (líneas 96-112)",
        datos="`outputs/a2_stress_test/As_baseline_std.nc` y `As_censored_std.nc`",
        problemas=["El eje se rotula «eta», que en el código es σ_f (`sbmodel.py:167`) y en el texto es σ_f: debe leerse σ_f.",
                   "190 mm reducidos a 88: texto a 3.7 pt; rótulos en inglés."]),
    "FIG36_ppc_final": dict(
        script="`src/v16_ppc.py::fig_ppc`",
        datos="`outputs/v16_ppc/TABLE_PPC_final.csv`",
        problemas=["Ya se genera a 88 mm y 8 pt: el único problema es el idioma (rótulos en inglés)."]),
    "FIG28_coverage_three_models": dict(
        script="`src/a1_kriging_deep.py` (líneas 100-128)",
        datos="`figuras/TABLE_H6_MAIN_con_kriging.csv` (picp95 medio por modelo, metal y nivel de censura)",
        problemas=["Se incluye con `width=\\columnwidth,height=0.22\\textheight,keepaspectratio`: el alto limita y la figura de 140×100.8 mm queda de ≈ 74 mm de ancho (escala 0.53), con texto a 4.2 pt.",
                   "Rótulos y leyendas en inglés."]),
    "FIG35b_sbc_ranks_5param": dict(
        script="`src/v16_ppc.py::fig_sbc`",
        datos="`outputs/c1_sbc/*.json` (200 réplicas; rangos por parámetro) y `outputs/v16_ppc/TABLE_SBC_chi2_5param.csv`",
        problemas=["Igual que FIG37: 0.92\\textwidth (≈ 166.5 mm), con subíndices a 5.1 pt y texto base a 7.4 pt.", "Rótulos en inglés."]),
    "FIG17_Hg_mean_and_uncertainty": dict(
        script="`src/mapas_f3.py::mean_and_uncertainty` (llamado desde `src/springer_r2_figuras.py` para el Hg reforzado)",
        datos="`outputs/springer_r2/posterior_maps_Hg_refuerzo.npz` (Hg_median, Hg_sd_y); relieve y botaderos de `mapas_f3.load`",
        problemas=["190 mm reducidos a 88: texto a 2.6 pt (escala 0.46).",
                   "El rótulo de la barra de color es una sola línea vertical, «posterior median Hg (mg kg⁻¹), red line = ECA 6.6», más larga que la barra (≈ 278 px frente a ≈ 233 px de barra): se corta al montarla en columna.",
                   "El panel (b) rotula «predictive sd (log units)» sin decir que se trata de la desviación de una observación nueva (ver T3).",
                   "La leyenda «extrapolation» está dentro del mapa (b)."]),
    "FIG17_Cd_mean_and_uncertainty": dict(
        script="`src/mapas_f3.py::mean_and_uncertainty` (`src/flip_ld_cd_f2_f4.py` genera los mapas del Cd con L = LD)",
        datos="`outputs/flip_ld_cd/maps_50m.npz` (median, sd_y); relieve y botaderos de `mapas_f3.load`",
        problemas=["Los mismos que FIG17_Hg: 2.6 pt al ancho final; rótulo de la barra de color («red line = ECA 1.4») más largo que la barra; rótulos en inglés."]),
    "FIG18_Cd_exceedance": dict(
        script="`src/mapas_f3.py::exceedance`",
        datos="`outputs/flip_ld_cd/maps_50m.npz` (p_agri); relieve y botaderos de `mapas_f3.load`",
        problemas=["Se incluye como subfloat de 0.70\\linewidth (61.6 mm): el PDF de 140×179 mm queda a la escala 0.44 y el texto a 2.5 pt.", "Rótulos en inglés; el contorno P = 0.5 no está en la leyenda."]),
    "FIG18_Cd_exceedance_residential": dict(
        script="`src/mapas_f3.py::exceedance`",
        datos="`outputs/flip_ld_cd/maps_50m.npz` (p_resid); relieve y botaderos de `mapas_f3.load`",
        problemas=["Los mismos que FIG18_Cd_exceedance."]),
}


def main():
    med = pd.read_csv(OUTD / "T1_medidas_originales.csv", dtype={"fig": str})
    L = ["# T1. Inventario de las 13 figuras del artículo v16",
         "",
         "Las 13 figuras son los 13 archivos de `imagenes/` del zip de la v16 (FIG18 son dos archivos, los subpaneles a y b de la Fig. 12). El número de figura sigue el orden de `\\begin{figure}` en `main.tex`.",
         "Las medidas salen de los PDF del zip (tamaño de página y de cada fragmento de texto) multiplicadas por la escala de inclusión de `main.tex`: 88 mm para `\\columnwidth` y `1\\linewidth`, 0.92·181 = 166.5 mm para `figure*` con `0.92\\textwidth`, 0.70·88 = 61.6 mm para los subfloats de FIG18, y para FIG28 el menor de 88 mm de ancho o 0.22·241 mm de alto (supuesto: alto de texto IEEE de 241 mm). Script: `src/v17_inventario.py`.",
         "",
         "El recuento de rótulos en inglés cuenta los fragmentos de texto del PDF original con al menos cuatro letras seguidas, sin los topónimos (Santa Bárbara, Yanamina, Suytococha, Carnicería).",
         "",
         "## Resumen",
         "",
         "| Fig. | Archivo | PDF original (mm) | Ancho final en v16 (mm) | Escala | Fuente mín. original al ancho final (pt) | Fuente mín. versión en español (pt) | Rótulos en inglés (originales) |",
         "|---|---|---|---|---:|---:|---:|---:|"]
    for _, r in med.iterrows():
        stem = r.archivo.replace(".pdf", "")
        v = ver.loc[stem]
        L.append(f"| {r.fig} | `{r.archivo}` | {r.w_mm:.1f} × {r.h_mm:.1f} | {r.final_mm:.1f} | {r.escala:.2f} | {r.fmin:.1f} | {v.fuente_min_texto_pt:.1f} (subíndices {v.fuente_min_con_subindices_pt:.1f}) | {int(r.n_rotulos_en_ingles)} |")
    L += ["", "Ninguna de las 13 originales llega a 7 pt al ancho final salvo FIG36 (nace a 88 mm y 8 pt). Las versiones en español nacen al ancho final y no bajan de 7.2 pt (el mínimo son los subíndices de mathtext a 0.9 × 8 pt).", ""]
    L += ["## Detalle por figura", ""]
    for _, r in med.iterrows():
        stem = r.archivo.replace(".pdf", "")
        inf = INFO[stem]
        v = ver.loc[stem]
        textos = [t for t in str(r.rotulos_en_ingles).split(" | ") if t and t != "nan"]
        L += [f"### Fig. {r.fig} — `{r.archivo}`", "",
              f"- **Script y función:** {inf['script']}",
              f"- **Datos de entrada:** {inf['datos']}",
              f"- **Dimensiones:** PDF original {r.w_mm:.1f} × {r.h_mm:.1f} mm; en la v16 se imprime a {r.final_mm:.1f} mm de ancho (escala {r.escala:.2f}).",
              f"- **Tamaño mínimo de fuente al ancho final:** {r.fmin:.1f} pt en el original (fragmento «{r.fmin_txt}»); en la versión en español, {v.fuente_min_texto_pt:.1f} pt en texto base y {v.fuente_min_con_subindices_pt:.1f} pt en subíndices.",
              f"- **Etiquetas en inglés (originales):** " + ("; ".join(f"«{t}»" for t in textos[:12]) if textos else "ninguna detectada por palabra clave (revisar a ojo los rótulos de eje)") + ".",
              "- **Problemas:**"]
        L += [f"  - {p}" for p in inf["problemas"]]
        incl = v.ancho_inclusion_recomendado
        L += [f"- **Versión en español:** `outputs/v17_auditoria/figuras_es/{stem}_es.pdf` (+ `.png` 300 dpi), {v.ancho_mm:.0f} × {v.alto_mm:.1f} mm; incluir con {incl}.",
              f"- **Verificación de datos:** `datos_identicos` = {v.datos_identicos}; escalas de color idénticas = {v.escalas_color_identicas}; límites de ejes idénticos = {v.limites_ejes_identicos}.", ""]
    L += ["## Notas sobre cómo incluir las figuras nuevas en `main.tex`", "",
          "- FIG37 y FIG35b: usar `width=\\textwidth` (181 mm). Con el `0.92\\textwidth` de la v16 (166.5 mm) los subíndices bajan a 6.6 pt.",
          "- FIG18 (dos archivos): usar `width=\\linewidth` (88 mm) en cada subfloat. Con el `0.70\\linewidth` de la v16 el texto baja a 5.3 pt. Cada archivo mide 88 × 96 mm.",
          "- FIG28: ya mide 88 × 50 mm; cabe en `height=0.22\\textheight` si el alto de texto es de 227 mm o más; si no, se reduce un poco (el texto de 8 pt solo baja por debajo de 7 pt si el alto de texto es menor que 199 mm).",
          "- FIG30 mide 88 × 148 mm (19 nodos con sus priors); FIG38 (mapa de los bloques de CV, nueva) mide 88 × 90 mm.", ""]
    (OUTD / "inventario_figuras.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("escrito inventario_figuras.md")


if __name__ == "__main__":
    I.main()
    main()
