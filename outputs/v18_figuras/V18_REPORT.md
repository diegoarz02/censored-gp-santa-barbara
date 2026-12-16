# V18 — rótulos sin repetir y anchos finales (2026-11-23)

Figuras en español regeneradas a su ancho impreso en `main_FINAL_v18.tex` (`src/v18_figuras_rotulos.py`, que reutiliza los datos de `src/v17_figuras_es.py`). Salidas en `outputs/v18_figuras/`, con los mismos nombres que usa el main, en PDF vectorial y PNG de 300 dpi. Sin cambios en datos, semillas, escalas de color, límites de ejes ni resultados; no se tocó ningún `main.tex`.

`datos_identicos`: huellas SHA-1 de los datos de cada artista (líneas, dispersiones, imágenes, polígonos, contornos) de la figura nueva frente a la de la V17 (`outputs/v17_auditoria/figuras_es/`), más escalas de color y límites de los ejes de datos. FIG30 y FIG28 no cambian respecto de la V17 (ya medían su ancho final y no repiten rótulos): se regeneran con la misma función.

**13 de 13 figuras con `datos_identicos=True`.** Fuente mínima de todo el conjunto: 7.2 pt (subíndices de mathtext; el texto base es de 7.2 pt o más).

| Figura | Ancho impreso (mm) | PDF (mm) | Fuente mín. texto / con subíndices (pt) | datos_identicos | Rótulos unificados o quitados |
|---|---:|---|---|---|---|
| `FIG1_sampling_design_and_mercury` | 75 | 75 × 108 | 8.0 / 7.2 | True | «Este (km)» 2 veces → 1 centrado bajo los dos paneles; «Norte UTM 18S (km)» 1 vez (panel a) |
| `FIG27_censura_espacial` | 79 | 79 × 75 | 8.0 / 8.0 | True | sin repeticiones (cada panel tiene rótulos distintos); re-maquetada a 79 mm |
| `FIG30_plate_diagram` | 88 | 88 × 148 | 7.2 / 7.2 | True | sin cambios respecto de la V17 (ya medía el ancho final y no repite rótulos) |
| `FIG5b_prior_predictive_concentrations` | 75 | 75 × 100 | 8.0 / 7.2 | True | sin repeticiones en v17 (un solo eje x); se mantiene; leyenda en dos columnas al ancho de 75 mm |
| `FIG37_trazas_sitio` | 84 | 84 × 148 | 8.0 / 7.2 | True | «Iteración (tras el calentamiento)» 2 veces → 1 (supxlabel); «σ_n» sin repetir el nombre del metal en la columna derecha |
| `FIG29_trazas_no_convergencia` | 79 | 79 × 76 | 8.0 / 7.2 | True | «σ_f» 2 veces → 1 (supylabel); «iteración» solo en el panel inferior |
| `FIG36_ppc_final` | 88 | 88 × 114 | 8.0 / 8.0 | True | nombres de metal del eje y en (b) quitados (iguales a los de (a), misma fila); cada eje x tiene un rótulo distinto |
| `FIG28_coverage_three_models` | 88 | 88 × 50 | 8.0 / 8.0 | True | sin cambios respecto de la V17 (ya medía el ancho final y no repite rótulos) |
| `FIG35b_sbc_ranks_5param` | 181 | 181 × 54 | 8.0 / 7.2 | True | «Rango normalizado» 5 veces → 1 (supxlabel); «Réplicas» 1 vez (eje y compartido) |
| `FIG17_Hg_mean_and_uncertainty` | 88 | 88 × 118 | 7.5 / 7.2 | True | «Este UTM 18S (km)» 2 veces → 1 centrado bajo los dos paneles; «Norte UTM 18S (km)» 1 vez (panel a) |
| `FIG17_Cd_mean_and_uncertainty` | 88 | 88 × 118 | 7.5 / 7.2 | True | «Este UTM 18S (km)» 2 veces → 1 centrado bajo los dos paneles; «Norte UTM 18S (km)» 1 vez (panel a) |
| `FIG18_Cd_exceedance` | 72 | 72 × 84 | 7.5 / 7.2 | True | un solo «Este UTM 18S (km)» y un solo «Norte UTM 18S (km)» (ya era así); re-maquetada a 72 mm |
| `FIG18_Cd_exceedance_residential` | 72 | 72 × 84 | 7.5 / 7.2 | True | un solo «Este UTM 18S (km)» y un solo «Norte UTM 18S (km)» (ya era así); re-maquetada a 72 mm |

## Cambios de fondo

- FIG37 pasa a una columna de 84 mm (5 filas × 2 columnas, 148 mm de alto): una sola «Iteración (tras el calentamiento)», el R̂ sube al título de cada panel y la columna derecha rotula solo «σ_n» (el metal ya está en la fila).
- FIG35b: una sola «Rango normalizado» (supxlabel) y una sola «Réplicas».
- FIG1 y FIG17 (Hg, Cd): un solo «Este» centrado bajo los dos paneles y un solo «Norte».
- FIG29: una sola « σ_f » (supylabel); FIG36: el panel (b) ya no repite los nombres de metal del (a).
- FIG1 a 75 mm, FIG27 a 79 mm, FIG5b a 75 mm y FIG18 a 72 mm se re-maquetaron a mano para que el texto siga en 8 pt (7.5 pt en los nombres de lugar de los mapas); en FIG1 la flecha de norte es más larga para que no se funda con la «N».
- Ninguna fuente baja de 7.2 pt al tamaño final.
