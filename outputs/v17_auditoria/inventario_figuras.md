# T1. Inventario de las 13 figuras del artículo v16

Las 13 figuras son los 13 archivos de `imagenes/` del zip de la v16 (FIG18 son dos archivos, los subpaneles a y b de la Fig. 12). El número de figura sigue el orden de `\begin{figure}` en `main.tex`.
Las medidas salen de los PDF del zip (tamaño de página y de cada fragmento de texto) multiplicadas por la escala de inclusión de `main.tex`: 88 mm para `\columnwidth` y `1\linewidth`, 0.92·181 = 166.5 mm para `figure*` con `0.92\textwidth`, 0.70·88 = 61.6 mm para los subfloats de FIG18, y para FIG28 el menor de 88 mm de ancho o 0.22·241 mm de alto (supuesto: alto de texto IEEE de 241 mm). Script: `src/v17_inventario.py`.

El recuento de rótulos en inglés cuenta los fragmentos de texto del PDF original con al menos cuatro letras seguidas, sin los topónimos (Santa Bárbara, Yanamina, Suytococha, Carnicería).

## Resumen

| Fig. | Archivo | PDF original (mm) | Ancho final en v16 (mm) | Escala | Fuente mín. original al ancho final (pt) | Fuente mín. versión en español (pt) | Rótulos en inglés (originales) |
|---|---|---|---|---:|---:|---:|---:|
| 1 | `FIG1_sampling_design_and_mercury.pdf` | 140.0 × 147.0 | 88.0 | 0.63 | 3.5 | 8.0 (subíndices 7.2) | 7 |
| 2 | `FIG27_censura_espacial.pdf` | 174.0 × 90.5 | 88.0 | 0.51 | 4.0 | 8.0 (subíndices 8.0) | 7 |
| 3 | `FIG30_plate_diagram.pdf` | 132.4 × 104.2 | 88.0 | 0.66 | 3.7 | 7.2 (subíndices 7.2) | 3 |
| 4 | `FIG5b_prior_predictive_concentrations.pdf` | 190.0 × 79.8 | 88.0 | 0.46 | 2.6 | 8.0 (subíndices 7.2) | 9 |
| 5 | `FIG37_trazas_sitio.pdf` | 190.0 × 148.2 | 166.5 | 0.88 | 4.9 | 8.0 (subíndices 7.2) | 1 |
| 6 | `FIG29_trazas_no_convergencia.pdf` | 190.0 × 79.8 | 88.0 | 0.46 | 3.7 | 8.0 (subíndices 7.2) | 3 |
| 7 | `FIG36_ppc_final.pdf` | 88.0 × 98.6 | 88.0 | 1.00 | 8.0 | 8.0 (subíndices 8.0) | 7 |
| 8 | `FIG28_coverage_three_models.pdf` | 140.0 × 100.8 | 73.6 | 0.53 | 4.2 | 8.0 (subíndices 8.0) | 7 |
| 9 | `FIG35b_sbc_ranks_5param.pdf` | 190.0 × 51.3 | 166.5 | 0.88 | 4.9 | 8.0 (subíndices 7.2) | 2 |
| 10 | `FIG17_Hg_mean_and_uncertainty.pdf` | 190.0 × 117.8 | 88.0 | 0.46 | 2.6 | 7.5 (subíndices 7.2) | 6 |
| 11 | `FIG17_Cd_mean_and_uncertainty.pdf` | 190.0 × 117.8 | 88.0 | 0.46 | 2.6 | 7.5 (subíndices 7.2) | 6 |
| 12a | `FIG18_Cd_exceedance.pdf` | 140.0 × 179.2 | 61.6 | 0.44 | 2.5 | 7.5 (subíndices 7.2) | 2 |
| 12b | `FIG18_Cd_exceedance_residential.pdf` | 140.0 × 179.2 | 61.6 | 0.44 | 2.5 | 7.5 (subíndices 7.2) | 2 |

Ninguna de las 13 originales llega a 7 pt al ancho final salvo FIG36 (nace a 88 mm y 8 pt). Las versiones en español nacen al ancho final y no bajan de 7.2 pt (el mínimo son los subíndices de mathtext a 0.9 × 8 pt).

## Detalle por figura

### Fig. 1 — `FIG1_sampling_design_and_mercury.pdf`

- **Script y función:** `src/fig1_control.py::main` (escribe `figuras/FIG1_sampling_design_and_mercury.pdf/.tif`)
- **Datos de entrada:** `data/final/santa_barbara_soil.csv` (114 ubicaciones; concentraciones de Hg; estrato), `data/final/mine_workings.csv` (botaderos)
- **Dimensiones:** PDF original 140.0 × 147.0 mm; en la v16 se imprime a 88.0 mm de ancho (escala 0.63).
- **Tamaño mínimo de fuente al ancho final:** 3.5 pt en el original (fragmento «−1»); en la versión en español, 8.0 pt en texto base y 7.2 pt en subíndices.
- **Etiquetas en inglés (originales):** «Easting UTM 18S, EPSG:32718 (km)»; «Northing UTM 18S (km)»; «Potential interest (simple)»; «Background (composite)»; «Unlabelled»; «Waste dump»; «Above ECA 6.6 mg kg».
- **Problemas:**
  - La flecha de norte («N») cae encima de los cuadrados del estrato de fondo en los dos paneles, es decir, tapa datos.
  - Rótulo del eje este con «EPSG:32718» incluido: largo para el ancho de columna.
  - Texto de 8 pt a 140 mm de ancho que en la columna de 88 mm queda a la escala 0.63.
- **Versión en español:** `outputs/v17_auditoria/figuras_es/FIG1_sampling_design_and_mercury_es.pdf` (+ `.png` 300 dpi), 88 × 118.0 mm; incluir con \columnwidth (88 mm), tamano natural.
- **Verificación de datos:** `datos_identicos` = True; escalas de color idénticas = True; límites de ejes idénticos = nan.

### Fig. 2 — `FIG27_censura_espacial.pdf`

- **Script y función:** `src/figspringer.py::fig2` (usa `src/mapas_f3.py::load` para el relieve sombreado)
- **Datos de entrada:** `data/final/santa_barbara_soil.csv` (censura del Cd, `dist_any_working_m` de Cd, Sb y Ag); DEM de `mapas_f3.load`
- **Dimensiones:** PDF original 174.0 × 90.5 mm; en la v16 se imprime a 88.0 mm de ancho (escala 0.51).
- **Tamaño mínimo de fuente al ancho final:** 4.0 pt en el original (fragmento «503»); en la versión en español, 8.0 pt en texto base y 8.0 pt en subíndices.
- **Etiquetas en inglés (originales):** «Easting UTM 18S (km)»; «Northing UTM 18S (km)»; «Detected (n=23)»; «Censored (n=91)»; «distance to nearest mine working (m)»; «Detected»; «Censored».
- **Problemas:**
  - Texto de 8 a 10 pt en 174 mm de ancho: a 88 mm queda a la escala 0.51.
  - La leyenda del panel (a) y la del (b) comparten espacio con los ejes; los rótulos están en inglés.
- **Versión en español:** `outputs/v17_auditoria/figuras_es/FIG27_censura_espacial_es.pdf` (+ `.png` 300 dpi), 88 × 86.0 mm; incluir con \columnwidth (88 mm), tamano natural.
- **Verificación de datos:** `datos_identicos` = True; escalas de color idénticas = True; límites de ejes idénticos = nan.

### Fig. 3 — `FIG30_plate_diagram.pdf`

- **Script y función:** `src/c2_plate_diagram.py` (diagrama dibujado a mano; no lee el modelo)
- **Datos de entrada:** ninguno (diagrama); el modelo de referencia es `notebooks/_src/sbmodel.py::build_censored_gp`
- **Dimensiones:** PDF original 132.4 × 104.2 mm; en la v16 se imprime a 88.0 mm de ancho (escala 0.66).
- **Tamaño mínimo de fuente al ancho final:** 3.7 pt en el original (fragmento «f»); en la versión en español, 7.2 pt en texto base y 7.2 pt en subíndices.
- **Etiquetas en inglés (originales):** «latent (has a prior, estimated)»; «observed»; «deterministic (function of its parents)».
- **Problemas:**
  - No coincide con `build_censored_gp`: el nodo se llama LOD (el código usa LD, `reported_limit`); la placa se indexa con N y s (el texto usa n = 114 e i).
  - Omite log τ y m_i, que sí entran en σ_i = σ_n·exp(log τ·m_i) (ec. 7 del texto).
  - σ_n aparece como raíz, pero en el código es determinista: σ_n = σ_tot·√(1−ρ). Lo mismo vale para σ_f.
  - β agrupa a β0, que tiene su propio prior N(ȳ, 0.7²); el nodo r y el umbral L figuran como si fueran parte de la especificación principal, que usa L = LD fijo.
  - El predictor se llama η(s) en el texto, pero en el código `eta` es σ_f y el predictor es `mu`.
  - El pie de la figura reconoce que está en inglés y que omite nodos.
- **Versión en español:** `outputs/v17_auditoria/figuras_es/FIG30_plate_diagram_es.pdf` (+ `.png` 300 dpi), 88 × 148.0 mm; incluir con \columnwidth (88 mm), tamano natural.
- **Verificación de datos:** `datos_identicos` = no aplica (figura nueva); escalas de color idénticas = no aplica; límites de ejes idénticos = no aplica.

### Fig. 4 — `FIG5b_prior_predictive_concentrations.pdf`

- **Script y función:** `src/figspringer.py::fig4` (`_prior_predictive_concentrations`)
- **Datos de entrada:** priors de `sbmodel` (SD_BETA, SD_SIGMA, SD_BETA0, `ell_prior_params`), valores observados de `data/final/santa_barbara_soil.csv`
- **Dimensiones:** PDF original 190.0 × 79.8 mm; en la v16 se imprime a 88.0 mm de ancho (escala 0.46).
- **Tamaño mínimo de fuente al ancho final:** 2.6 pt en el original (fragmento «10»); en la versión en español, 8.0 pt en texto base y 7.2 pt en subíndices.
- **Etiquetas en inglés (originales):** «concentration (mg kg»; «Prior predictive density»; «Ticks below the axis are the observed values»; «Hg prior»; «Pb prior»; «As prior»; «Ba prior»; «Cd prior»; «Physical bound (10».
- **Problemas:**
  - El eje y llega a −0.24 porque las marcas de los valores observados se dibujan debajo de cero dentro de los mismos ejes: parece una densidad negativa. Ninguna curva es negativa (son histogramas de densidad; mínimo 0.0).
  - 190 mm de ancho reducidos a 88: texto a la escala 0.46, 2.6 pt.
- **Versión en español:** `outputs/v17_auditoria/figuras_es/FIG5b_prior_predictive_concentrations_es.pdf` (+ `.png` 300 dpi), 88 × 100.3 mm; incluir con \columnwidth (88 mm), tamano natural.
- **Verificación de datos:** `datos_identicos` = True; escalas de color idénticas = True; límites de ejes idénticos = nan.

### Fig. 5 — `FIG37_trazas_sitio.pdf`

- **Script y función:** `src/v16_ppc.py::fig_traces`
- **Datos de entrada:** `outputs/idata/main_{As,Ba,Pb}.nc`, `probe_Hg_strict_2026-10-26_ta0999.nc` (Hg reforzado), `flip_LD_Cd.nc` (Cd)
- **Dimensiones:** PDF original 190.0 × 148.2 mm; en la v16 se imprime a 166.5 mm de ancho (escala 0.88).
- **Tamaño mínimo de fuente al ancho final:** 4.9 pt en el original (fragmento «f»); en la versión en español, 8.0 pt en texto base y 7.2 pt en subíndices.
- **Etiquetas en inglés (originales):** «Draw (after warm-up)».
- **Problemas:**
  - main.tex la incluye con 0.92\textwidth (≈ 166.5 mm, no 181 mm): el texto de 8 pt queda a 7.4 pt y los subíndices a 5.1 pt (tamaño nativo 5.6 pt × 0.88).
  - Los rótulos de eje y de iteración están en inglés (`Draw (after warm-up)`).
- **Versión en español:** `outputs/v17_auditoria/figuras_es/FIG37_trazas_sitio_es.pdf` (+ `.png` 300 dpi), 181 × 144.8 mm; incluir con \textwidth (181 mm).
- **Verificación de datos:** `datos_identicos` = True; escalas de color idénticas = True; límites de ejes idénticos = True.

### Fig. 6 — `FIG29_trazas_no_convergencia.pdf`

- **Script y función:** `src/a2_baseline_no_convergencia.py` (líneas 96-112)
- **Datos de entrada:** `outputs/a2_stress_test/As_baseline_std.nc` y `As_censored_std.nc`
- **Dimensiones:** PDF original 190.0 × 79.8 mm; en la v16 se imprime a 88.0 mm de ancho (escala 0.46).
- **Tamaño mínimo de fuente al ancho final:** 3.7 pt en el original (fragmento «0»); en la versión en español, 8.0 pt en texto base y 7.2 pt en subíndices.
- **Etiquetas en inglés (originales):** «iteration»; «GP with L/2 (baseline)»; «Censored GP».
- **Problemas:**
  - El eje se rotula «eta», que en el código es σ_f (`sbmodel.py:167`) y en el texto es σ_f: debe leerse σ_f.
  - 190 mm reducidos a 88: texto a 3.7 pt; rótulos en inglés.
- **Versión en español:** `outputs/v17_auditoria/figuras_es/FIG29_trazas_no_convergencia_es.pdf` (+ `.png` 300 dpi), 88 × 83.6 mm; incluir con \columnwidth (88 mm), tamano natural.
- **Verificación de datos:** `datos_identicos` = True; escalas de color idénticas = True; límites de ejes idénticos = nan.

### Fig. 7 — `FIG36_ppc_final.pdf`

- **Script y función:** `src/v16_ppc.py::fig_ppc`
- **Datos de entrada:** `outputs/v16_ppc/TABLE_PPC_final.csv`
- **Dimensiones:** PDF original 88.0 × 98.6 mm; en la v16 se imprime a 88.0 mm de ancho (escala 1.00).
- **Tamaño mínimo de fuente al ancho final:** 8.0 pt en el original (fragmento «0»); en la versión en español, 8.0 pt en texto base y 8.0 pt en subíndices.
- **Etiquetas en inglés (originales):** «Median of detected log c»; «SD of detected log c»; «Maximum of detected log c»; «Censored (%)»; «Replicated 95% interval»; «Observed, compatible»; «Observed, incompatible (p ≤ 0.025 or ≥ 0.975)».
- **Problemas:**
  - Ya se genera a 88 mm y 8 pt: el único problema es el idioma (rótulos en inglés).
- **Versión en español:** `outputs/v17_auditoria/figuras_es/FIG36_ppc_final_es.pdf` (+ `.png` 300 dpi), 88 × 114.4 mm; incluir con \columnwidth (88 mm), tamano natural.
- **Verificación de datos:** `datos_identicos` = True; escalas de color idénticas = True; límites de ejes idénticos = True.

### Fig. 8 — `FIG28_coverage_three_models.pdf`

- **Script y función:** `src/a1_kriging_deep.py` (líneas 100-128)
- **Datos de entrada:** `figuras/TABLE_H6_MAIN_con_kriging.csv` (picp95 medio por modelo, metal y nivel de censura)
- **Dimensiones:** PDF original 140.0 × 100.8 mm; en la v16 se imprime a 73.6 mm de ancho (escala 0.53).
- **Tamaño mínimo de fuente al ancho final:** 4.2 pt en el original (fragmento «20»); en la versión en español, 8.0 pt en texto base y 8.0 pt en subíndices.
- **Etiquetas en inglés (originales):** «imposed censoring (%)»; «95% interval coverage»; «nominal 0.95»; «model»; «censored GP»; «kriging, L/2»; «metal».
- **Problemas:**
  - Se incluye con `width=\columnwidth,height=0.22\textheight,keepaspectratio`: el alto limita y la figura de 140×100.8 mm queda de ≈ 74 mm de ancho (escala 0.53), con texto a 4.2 pt.
  - Rótulos y leyendas en inglés.
- **Versión en español:** `outputs/v17_auditoria/figuras_es/FIG28_coverage_three_models_es.pdf` (+ `.png` 300 dpi), 88 × 50.0 mm; incluir con \columnwidth (88 mm), tamano natural.
- **Verificación de datos:** `datos_identicos` = True; escalas de color idénticas = True; límites de ejes idénticos = nan.

### Fig. 9 — `FIG35b_sbc_ranks_5param.pdf`

- **Script y función:** `src/v16_ppc.py::fig_sbc`
- **Datos de entrada:** `outputs/c1_sbc/*.json` (200 réplicas; rangos por parámetro) y `outputs/v16_ppc/TABLE_SBC_chi2_5param.csv`
- **Dimensiones:** PDF original 190.0 × 51.3 mm; en la v16 se imprime a 166.5 mm de ancho (escala 0.88).
- **Tamaño mínimo de fuente al ancho final:** 4.9 pt en el original (fragmento «f»); en la versión en español, 8.0 pt en texto base y 7.2 pt en subíndices.
- **Etiquetas en inglés (originales):** «Normalised rank»; «Replicates».
- **Problemas:**
  - Igual que FIG37: 0.92\textwidth (≈ 166.5 mm), con subíndices a 5.1 pt y texto base a 7.4 pt.
  - Rótulos en inglés.
- **Versión en español:** `outputs/v17_auditoria/figuras_es/FIG35b_sbc_ranks_5param_es.pdf` (+ `.png` 300 dpi), 181 × 51.6 mm; incluir con \textwidth (181 mm).
- **Verificación de datos:** `datos_identicos` = True; escalas de color idénticas = True; límites de ejes idénticos = True.

### Fig. 10 — `FIG17_Hg_mean_and_uncertainty.pdf`

- **Script y función:** `src/mapas_f3.py::mean_and_uncertainty` (llamado desde `src/springer_r2_figuras.py` para el Hg reforzado)
- **Datos de entrada:** `outputs/springer_r2/posterior_maps_Hg_refuerzo.npz` (Hg_median, Hg_sd_y); relieve y botaderos de `mapas_f3.load`
- **Dimensiones:** PDF original 190.0 × 117.8 mm; en la v16 se imprime a 88.0 mm de ancho (escala 0.46).
- **Tamaño mínimo de fuente al ancho final:** 2.6 pt en el original (fragmento «1»); en la versión en español, 7.5 pt en texto base y 7.2 pt en subíndices.
- **Etiquetas en inglés (originales):** «Easting UTM 18S (km)»; «Northing UTM 18S (km)»; «extrapolation (0.8 %)»; «posterior median Hg (mg kg»; «), red line = ECA 6.6»; «predictive sd (log units)».
- **Problemas:**
  - 190 mm reducidos a 88: texto a 2.6 pt (escala 0.46).
  - El rótulo de la barra de color es una sola línea vertical, «posterior median Hg (mg kg⁻¹), red line = ECA 6.6», más larga que la barra (≈ 278 px frente a ≈ 233 px de barra): se corta al montarla en columna.
  - El panel (b) rotula «predictive sd (log units)» sin decir que se trata de la desviación de una observación nueva (ver T3).
  - La leyenda «extrapolation» está dentro del mapa (b).
- **Versión en español:** `outputs/v17_auditoria/figuras_es/FIG17_Hg_mean_and_uncertainty_es.pdf` (+ `.png` 300 dpi), 88 × 118.0 mm; incluir con \columnwidth (88 mm), tamano natural.
- **Verificación de datos:** `datos_identicos` = True; escalas de color idénticas = True; límites de ejes idénticos = True.

### Fig. 11 — `FIG17_Cd_mean_and_uncertainty.pdf`

- **Script y función:** `src/mapas_f3.py::mean_and_uncertainty` (`src/flip_ld_cd_f2_f4.py` genera los mapas del Cd con L = LD)
- **Datos de entrada:** `outputs/flip_ld_cd/maps_50m.npz` (median, sd_y); relieve y botaderos de `mapas_f3.load`
- **Dimensiones:** PDF original 190.0 × 117.8 mm; en la v16 se imprime a 88.0 mm de ancho (escala 0.46).
- **Tamaño mínimo de fuente al ancho final:** 2.6 pt en el original (fragmento «−2»); en la versión en español, 7.5 pt en texto base y 7.2 pt en subíndices.
- **Etiquetas en inglés (originales):** «Easting UTM 18S (km)»; «Northing UTM 18S (km)»; «extrapolation (0.8 %)»; «posterior median Cd (mg kg»; «), red line = ECA 1.4»; «predictive sd (log units)».
- **Problemas:**
  - Los mismos que FIG17_Hg: 2.6 pt al ancho final; rótulo de la barra de color («red line = ECA 1.4») más largo que la barra; rótulos en inglés.
- **Versión en español:** `outputs/v17_auditoria/figuras_es/FIG17_Cd_mean_and_uncertainty_es.pdf` (+ `.png` 300 dpi), 88 × 118.0 mm; incluir con \columnwidth (88 mm), tamano natural.
- **Verificación de datos:** `datos_identicos` = True; escalas de color idénticas = True; límites de ejes idénticos = True.

### Fig. 12a — `FIG18_Cd_exceedance.pdf`

- **Script y función:** `src/mapas_f3.py::exceedance`
- **Datos de entrada:** `outputs/flip_ld_cd/maps_50m.npz` (p_agri); relieve y botaderos de `mapas_f3.load`
- **Dimensiones:** PDF original 140.0 × 179.2 mm; en la v16 se imprime a 61.6 mm de ancho (escala 0.44).
- **Tamaño mínimo de fuente al ancho final:** 2.5 pt en el original (fragmento «−1»); en la versión en español, 7.5 pt en texto base y 7.2 pt en subíndices.
- **Etiquetas en inglés (originales):** «Easting UTM 18S (km)»; «Northing UTM 18S (km)».
- **Problemas:**
  - Se incluye como subfloat de 0.70\linewidth (61.6 mm): el PDF de 140×179 mm queda a la escala 0.44 y el texto a 2.5 pt.
  - Rótulos en inglés; el contorno P = 0.5 no está en la leyenda.
- **Versión en español:** `outputs/v17_auditoria/figuras_es/FIG18_Cd_exceedance_es.pdf` (+ `.png` 300 dpi), 88 × 96.0 mm; incluir con \linewidth (88 mm).
- **Verificación de datos:** `datos_identicos` = True; escalas de color idénticas = True; límites de ejes idénticos = True.

### Fig. 12b — `FIG18_Cd_exceedance_residential.pdf`

- **Script y función:** `src/mapas_f3.py::exceedance`
- **Datos de entrada:** `outputs/flip_ld_cd/maps_50m.npz` (p_resid); relieve y botaderos de `mapas_f3.load`
- **Dimensiones:** PDF original 140.0 × 179.2 mm; en la v16 se imprime a 61.6 mm de ancho (escala 0.44).
- **Tamaño mínimo de fuente al ancho final:** 2.5 pt en el original (fragmento «−1»); en la versión en español, 7.5 pt en texto base y 7.2 pt en subíndices.
- **Etiquetas en inglés (originales):** «Easting UTM 18S (km)»; «Northing UTM 18S (km)».
- **Problemas:**
  - Los mismos que FIG18_Cd_exceedance.
- **Versión en español:** `outputs/v17_auditoria/figuras_es/FIG18_Cd_exceedance_residential_es.pdf` (+ `.png` 300 dpi), 88 × 96.0 mm; incluir con \linewidth (88 mm).
- **Verificación de datos:** `datos_identicos` = True; escalas de color idénticas = True; límites de ejes idénticos = True.

## Notas sobre cómo incluir las figuras nuevas en `main.tex`

- FIG37 y FIG35b: usar `width=\textwidth` (181 mm). Con el `0.92\textwidth` de la v16 (166.5 mm) los subíndices bajan a 6.6 pt.
- FIG18 (dos archivos): usar `width=\linewidth` (88 mm) en cada subfloat. Con el `0.70\linewidth` de la v16 el texto baja a 5.3 pt. Cada archivo mide 88 × 96 mm.
- FIG28: ya mide 88 × 50 mm; cabe en `height=0.22\textheight` si el alto de texto es de 227 mm o más; si no, se reduce un poco (el texto de 8 pt solo baja por debajo de 7 pt si el alto de texto es menor que 199 mm).
- FIG30 mide 88 × 148 mm (19 nodos con sus priors); FIG38 (mapa de los bloques de CV, nueva) mide 88 × 90 mm.

