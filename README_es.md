# Geoestadística bayesiana con datos censurados para el mapeo de metales pesados en suelo — Santa Bárbara, Huancavelica (Perú)

**English documentation: [README.md](README.md)**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24347679.svg)](https://doi.org/10.5281/zenodo.24347679)

## Acerca de este trabajo

Código y datos analíticos del artículo **«Bayesian geostatistics with censored data for mapping heavy-metal soil contamination around the Santa Bárbara mine (Huancavelica, Peru)»**. Autor: Diego Alonso Araujo Villegas, Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Perú — diego.araujo1@unmsm.edu.pe.

El artículo ajusta un proceso gaussiano espacial con verosimilitud censurada por intervalo (Tobit) a 114 ubicaciones de suelo en el entorno de la mina de mercurio histórica de Santa Bárbara, donde la proporción de mediciones por debajo del límite de detección $L$ va de 0 a 93 % según el metal. Lo compara con la práctica habitual de sustituir los valores censurados por $L/2$ (en un proceso gaussiano y en kriging ordinario) mediante un experimento de enmascaramiento sobre tres metales sin censura real y mediante validación cruzada espacial por bloques. La sustitución conserva la precisión puntual pero degrada la calibración de la incertidumbre (con 80 % de censura, la cobertura de los intervalos al 95 % del arsénico cae a 0.68 y a 0.53, frente a 0.94 del modelo censurado). Con el modelo calibrado se producen los mapas de concentración, de incertidumbre predictiva y de probabilidad de excedencia de los estándares de calidad ambiental (ECA) peruanos, con el cadmio, censurado en 79.8 %, como caso de aplicación.

El trabajo nació como proyecto del curso *Análisis Bayesiano* (Escuela Profesional de Estadística, Facultad de Ciencias Matemáticas, UNMSM, 2026-II).

## Cambios desde v2.0.1

- Las doce figuras del artículo se redibujaron en inglés según las normas de ilustración de Springer (`figuras/springer/`, `Fig1`-`Fig12`). Los datos, las escalas de color y los límites de ejes son los mismos que en las versiones de las figuras ya auditadas.
- La carpeta de figuras, las carpetas de evidencia y sus scripts comparten ahora el prefijo neutro `springer` (`src/figspringer.py`, `src/springer_r1_*.py`, `outputs/springer_r1/`, etc.).
- Se añadieron: la verificación predictiva posterior de los ajustes finales (`outputs/v16_ppc/`), una auditoría de figuras, validación cruzada, verosimilitud y un prior (`outputs/v17_auditoria/`) y las figuras en español de la versión del curso (`outputs/v18_figuras/`).
- `requirements.txt` incluye ahora PyMuPDF y pillow, que usan las comprobaciones de las figuras.
- No cambió ningún dato, semilla, prior ni resultado ya reportado.

## Estructura del repositorio

```
README.md, README_es.md     este archivo (español) y su equivalente en inglés
CITATION.cff, .zenodo.json  metadatos de cita y de archivo
LICENSE                     MIT (código); ver «Licencia» para los datos
requirements.txt            dependencias con versiones

data/final/                 dataset analítico y su diccionario
    santa_barbara_soil.csv  114 ubicaciones x 10 analitos, formato largo (también en .parquet)
    DATA_DICTIONARY.md      descripción de cada columna
    mine_workings.csv       21 labores mineras (bocaminas, desmonteras), para las covariables de distancia
notebooks/                  01_dataset_construction.ipynb, 02_bayesian_model.ipynb
notebooks/_src/             el código de ambos notebooks (sbmodel.py = el modelo) y los workers
                            del experimento de enmascaramiento
src/                        pipeline, experimentos, scripts de figuras y tablas; config.py guarda las semillas
figuras/                    figuras y tablas (CSV/TEX) del pipeline
figuras/springer/           las figuras del artículo Fig1-Fig12 en EPS/PDF/TIFF/PNG, copias de control en
                            gris y comprobaciones de formato
outputs/springer_r1/        evidencia del Online Resource 1 (CSV, logs, informe, Fig. S1)
outputs/springer_r2/        resultados de mercurio recalculados con el ajuste reforzado (CSV, logs, informe)
outputs/v16_ppc/            verificación predictiva posterior, tabla posterior y SBC de los ajustes finales
outputs/v17_auditoria/      tablas de auditoría: figuras, bloques de CV, verosimilitud, sensibilidad
outputs/v18_figuras/        figuras en español de la versión del curso
```

Las demás carpetas (checkpoints de MCMC, cachés, salidas intermedias) no se versionan a propósito: ver *Reproducibilidad*.

## Reproducibilidad

### Entorno

```bash
python -m venv .venv && source .venv/bin/activate    # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Se requiere Python 3.12 o posterior (algunos scripts usan sintaxis de f-strings introducida en 3.12, y varios paquetes fijados lo exigen). El código se desarrolló y se corrió con Python 3.14.5 en Windows, sin compilador de C: PyMC 6 corre sobre **nutpie con el backend numba** (NUTS), ArviZ hace el diagnóstico (R-hat, ESS de cuerpo y de cola, divergencias, LOO), PyKrige da el baseline de kriging y geopandas/rasterio/pyproj manejan lo espacial. Las versiones exactas están en `requirements.txt`.

### Semillas y checkpoints

- Construcción del dataset: semilla 20260906 (notebook 1). Corrida de modelos: `SEED = 20260923`, `RUN_ID = F4-20260923` (`src/config.py`). Mapas posteriores: 4000 muestras, semilla 20260906.
- Los resultados publicados usaron semillas que, en algunos scripts, dependían de `hash()` de Python (cambiaban entre procesos); se reconstruyeron 138 y los demás resultados se reproducen desde los archivos archivados. Desde v2.2.0 esos scripts usan semillas deterministas (`zlib.crc32`), así que una corrida nueva no repite las muestras publicadas. La sensibilidad a la semilla (12 reajustes) está en `outputs/sens_r3/`. `outputs/v17_auditoria/hashes_entrada.txt` registra los insumos tal como se auditaron en v2.0.x; tras el cambio de semillas el hash de `notebooks/_src/masking_worker.py` ya no coincide.
- Los checkpoints de MCMC (`.nc`, `.npz`, `.json`) son voluminosos y **no se versionan**. Los scripts los escriben bajo `outputs/` y son reanudables: una unidad que ya tiene su checkpoint se omite.
- Rutas absolutas: `PROJ` está escrito a mano al inicio de `notebooks/_src/nb01_dataset.py`, `nb02.py` y `nb02_*.py` (y en los notebooks): edítalo a la ubicación de tu clon. Los scripts de `src/` encuentran la raíz del proyecto desde su propia ubicación.
- Entradas que no se versionan: las tablas Excel del OEFA (`data/fase1/oefa/suelo__*.xlsx`) y el modelo de elevación SRTM de 30 m (`data/fase1/covariables/santa_barbara_dem_srtm30.tif`), que necesitan el notebook 1, los mapas sobre la grilla de predicción y los scripts de Cd/Hg que reconstruyen las covariables de la grilla; los límites administrativos de los mapas (INEI) y los mosaicos del mapa base (OpenStreetMap vía `contextily`, requiere red).

### Orden de ejecución

No hay un único script maestro; las etapas siguientes se corren en este orden y cada una lee los checkpoints de las anteriores.

| # | Etapa | Cómo | Costo (medido en una estación de 20 núcleos) |
|---|---|---|---|
| 1 | Dataset | `notebooks/01_dataset_construction.ipynb` | minutos; necesita las entradas no versionadas de arriba (el CSV resultante ya está versionado) |
| 2 | Análisis exploratorio, chequeos de priors, ajustes principales, validación cruzada, mapas, coregionalización | `notebooks/02_bayesian_model.ipynb` | unos 10 min por ajuste principal; 13 min el notebook completo con todo en caché |
| 3 | Experimento de enmascaramiento: 240 ajustes MCMC (GP censurado y GP con $L/2$) más las 120 celdas de kriging | `python src/run_h31_h45.py`, luego `python src/a1_kriging_deep.py` | **caro**: unas 12 h con 10 procesos; el kriging es instantáneo |
| 4 | Calibración y recuperación: 200 réplicas de SBC, 50 de recuperación | `python src/c1_sbc.py`, `python src/c2_recovery_reps.py` | **caro**: unos 74 s por réplica, unas 5 h en total |
| 5 | Ajustes y chequeos del caso de aplicación: cadmio con $L$ = LOD, validación cruzada espacial, sensibilidad al prior, mezcla, ajuste reforzado de mercurio | `src/flip_ld_cd_f2_f4.py`, `src/cv_cd_LD.py`, `src/prior_sens_cd_LD.py`, `src/b3_mezcla_censurada.py`, `src/h_hg_strict_probe.py` | ajustes individuales del orden de 10 min o más (el de mercurio reforzado es el más lento); los mapas de los cinco metales tardan unos 35 min |
| 6 | Evidencia de reproducibilidad del Online Resource 1 y recálculo de mercurio | `src/springer_r1_*.py`, `src/springer_r2_*.py` | **rápido**: posprocesamiento de las posteriores guardadas, sin MCMC nuevo |
| 7 | Verificación predictiva posterior y auditoría | `python src/v16_ppc.py`, `python src/v16_verificar.py`, `src/v17_*.py` | **rápido** (posprocesamiento), salvo `src/v17_sens_beta0.py`, que corre tres ajustes nuevos de cadmio |
| 8 | Figuras del artículo y sus comprobaciones | `python src/figspringer.py`, `python src/verify_figspringer.py`, `python src/springer_r2_verificar.py` | **rápido** una vez existen los checkpoints de las etapas anteriores: redibujo desde arrays ya existentes, unos minutos |

Las figuras en español del pipeline en `figuras/` (`FIG*.pdf`) salen de los mismos resultados: `python src/mapas_f3.py` dibuja los mapas de media, incertidumbre y excedencia, y `python src/fig9_crps.py` las curvas de CRPS del experimento de enmascaramiento (la cabecera de cada script de `src/` indica la figura que escribe). Cada salida lleva su `RUN_ID` en los metadatos.

Solo las etapas 3 y 4 necesitan horas; todo lo que viene después de tener las posteriores es rápido. Para comprobar las cifras sin reajustar nada, dos scripts funcionan directamente desde un clon nuevo: `python src/springer_r1_tabla6.py` recalcula la Tabla 7 (cobertura) y los tests de Wilcoxon desde el `figuras/TABLE_H6_MAIN_con_kriging.csv` versionado, y `python src/verify_figspringer.py` comprueba fuentes, tamaños, grosores, contraste y rásteres de las figuras de `figuras/springer/` (con `--data` compara además los datos dibujados, lo que requiere los checkpoints). Las 42 comprobaciones del recálculo de mercurio (`src/springer_r2_verificar.py`) leen los checkpoints de las posteriores, que no se versionan; su resultado registrado está en `outputs/springer_r2/verificacion_R2.csv`.

## Mapa de resultados

La numeración de tablas y figuras sigue la versión actual del artículo. Los nombres de archivo de las figuras siguen `src/figspringer.py`.

### Tablas del artículo

| Elemento del artículo | Script(s) | Salida |
|---|---|---|
| Tabla 1, dataset por analito | `notebooks/_src/nb01_dataset.py` (notebook 1) | `figuras/TABLE1_dataset_summary.csv` |
| Tabla 2, distancia a las labores de ubicaciones censuradas vs detectadas | `src/a0_eda_consolidado.py` | `figuras/TABLE_A0_censura_espacial.csv` |
| Tabla 3, indicador ECA/LOD | `notebooks/_src/nb01_dataset.py` | `figuras/TABLE3_eca_lod_criterion.csv` |
| Tabla 4, priors del modelo censurado | `notebooks/_src/sbmodel.py` | definidos en el código |
| Tabla 5, diagnósticos de convergencia | `notebooks/_src/nb02_c_main.py`; fila de mercurio con el ajuste reforzado: `src/h_hg_strict_probe.py`, `src/springer_r2_hg_refuerzo.py` | `figuras/TABLE10_convergence.csv`, `outputs/springer_r2/tabla4_convergencia_articulo.csv` |
| Tabla 6, recuperación de parámetros (50 réplicas) | `src/c2_recovery_reps.py` | `figuras/TABLE9b_recovery_reps.csv` |
| Tabla 7, cobertura por metal y nivel de censura (360 filas) | `src/run_h31_h45.py` con `notebooks/_src/worker_v4.py`; `src/a1_kriging_deep.py`; recálculo independiente y tests de Wilcoxon: `src/springer_r1_tabla6.py` | `figuras/TABLE_H6_MAIN_con_kriging.csv`; `outputs/springer_r1/T6_recalculo.csv`, `T6_diff.csv`, `T6_wilcoxon.csv` |
| Tabla 8, validación cruzada espacial por bloques | `notebooks/_src/nb02_e_cv.py`; cadmio con $L$ = LOD: `src/cv_cd_LD.py`; auditoría de bloques: `src/v17_t4_bloques.py` | `figuras/TABLE17_cross_validation.csv`; `outputs/v17_auditoria/T4_*.csv` |
| Tabla 9, posterior de los parámetros | `notebooks/_src/nb02_c_main.py`, `src/v16_ppc.py` | `figuras/TABLE11_posterior_parameters.csv`, `outputs/v16_ppc/TABLE_posterior_final.csv` |
| Tabla 10, sensibilidad al prior | `src/prior_sens_cd_LD.py`; centro del prior del intercepto: `src/v17_sens_beta0.py` | `figuras/TABLE_prior_sens_Cd_LD.csv`; `outputs/v17_auditoria/sens_beta0_resultados.csv` |
| Tabla 11, excedencia por umbral y uso de suelo | `src/t2_1_area_excedida_posterior.py`, `notebooks/_src/nb02_f_maps.py`; cadmio: `src/flip_ld_cd_f2_f4.py`; mercurio: `src/springer_r2_hg_refuerzo.py` | `figuras/TABLE_area_excedida_posterior.csv`, `figuras/TABLE20_exceedance_summary.csv`, `outputs/springer_r2/hg_antes_despues.csv`; comprobaciones en `outputs/springer_r2/verificacion_R2.csv` |
| Tabla 12, coregionalización | `notebooks/_src/nb02_g_design_lmc.py` | `figuras/TABLE23_lmc_cross_correlation.csv` |
| Tabla 13, componentes de la mezcla | `src/b3_mezcla_censurada.py` | `figuras/TABLE_B3_mixture_components.csv` |

### Figuras del artículo

Todas las dibuja `src/figspringer.py` en `figuras/springer/` (EPS, PDF, TIFF y PNG, de 84 o 174 mm de ancho, Arial, sin títulos dentro de la figura); `src/verify_figspringer.py` comprueba el formato (`_verify_fonts.csv`, `_verify_rasters.csv`) y, con `--data`, los datos dibujados (`_verify_data.csv`).

| Elemento del artículo | Archivo | Datos de entrada |
|---|---|---|
| Fig. 1, sitio de estudio, diseño de muestreo y mercurio | `figuras/springer/Fig1.pdf` | `data/final/` |
| Fig. 2, patrón espacial de la censura | `figuras/springer/Fig2.pdf` | `data/final/` y el modelo de elevación (sombreado) |
| Fig. 3, diagrama de placas | `figuras/springer/Fig3.pdf` | los nodos siguen `notebooks/_src/sbmodel.py`; correspondencia en `outputs/v17_auditoria/FIG30_correspondencia.md` |
| Fig. 4, chequeo predictivo a priori | `figuras/springer/Fig4.pdf` | muestras predictivas a priori simuladas en `src/figspringer.py` con los priors de `sbmodel.py` y `data/final/` |
| Fig. 5, trazas de los cinco ajustes del sitio | `figuras/springer/Fig5.pdf` | posteriores finales (checkpoints, no versionados) |
| Fig. 6, trazas de la prueba de estrés del arsénico | `figuras/springer/Fig6.pdf` | los dos ajustes de `src/a2_baseline_no_convergencia.py` (`outputs/a2_stress_test/`, no versionados) |
| Fig. 7, verificación predictiva posterior | `figuras/springer/Fig7.pdf` | `outputs/v16_ppc/TABLE_PPC_final.csv` |
| Fig. 8, cobertura frente al nivel de censura | `figuras/springer/Fig8.pdf` | `figuras/TABLE_H6_MAIN_con_kriging.csv` |
| Fig. 9, histogramas de rangos de SBC | `figuras/springer/Fig9.pdf` | `figuras/TABLE_C1_sbc_ranks.csv` (`src/c1_sbc.py`) |
| Fig. 10, mapas de mercurio | `figuras/springer/Fig10.pdf` | `outputs/springer_r2/posterior_maps_Hg_refuerzo.npz` |
| Fig. 11, mapas de cadmio | `figuras/springer/Fig11.pdf` | mapas de cadmio de `src/flip_ld_cd_f2_f4.py` (checkpoint, no versionado) |
| Fig. 12, excedencia de cadmio por uso de suelo | `figuras/springer/Fig12.pdf` | los mismos mapas de cadmio |

Los mapas (Figs. 1, 2 y 10-12) necesitan además las entradas no versionadas que se listan en *Semillas y checkpoints*.

### Online Resource 1 y los informes

| Elemento | Script | Salida |
|---|---|---|
| Sec. 1, Tabla S1: umbral de enmascaramiento con y sin el bloque de prueba | `src/springer_r1_umbral.py` | `outputs/springer_r1/umbral_fuga.csv` |
| Sec. 2, Tablas S2–S3 y Fig. S1: convergencia del campo latente y de las cantidades de los mapas | `src/springer_r1_campo_latente.py` | `outputs/springer_r1/campo_latente_diag.csv`, `campo_latente_por_dimension.csv`, `cantidades_mapa_diag*.csv`; `outputs/springer_r1/FigS1_latent_diagnostics.pdf` |
| Sec. 3, Tabla S4: estabilidad del baseline $L/2$ | `src/springer_r1_baseline.py` | `outputs/springer_r1/baseline_diag.csv`, `baseline_cobertura_restringida.csv`, `baseline_mecanismo_ties.csv`, `baseline_diff_implementacion.md` |
| Sec. 4: SBC de cantidades derivadas (no disponible, con su motivo) | `src/springer_r1_sbc.py` | `outputs/springer_r1/sbc_derivadas.csv`, `sbc_derivadas_nota.md` |
| Mercurio con el ajuste reforzado: resultados, análisis de ruido, figuras, 42 comprobaciones | `src/springer_r2_inventario.py`, `springer_r2_hg_refuerzo.py`, `springer_r2_figuras.py`, `springer_r2_verificar.py` | `outputs/springer_r2/` |
| Informes de evidencia (originales en español e inglés) | `src/springer_r2_informe.py` (R2 en español) | `outputs/springer_r1/SPRINGER_R1_INFORME.md` (`SPRINGER_R1_REPORT.md`), `outputs/springer_r2/SPRINGER_R2_INFORME.md` (`SPRINGER_R2_REPORT.md`) |

## Comprobaciones añadidas después de v2.0.1

**Verificación predictiva posterior** (`outputs/v16_ppc/`, `src/v16_ppc.py`, comprobada por `src/v16_verificar.py`). Sin reajustes: 600 conjuntos replicados por metal a partir de los cinco ajustes finales. 14 de 16 estadísticos son compatibles con los datos. Los dos que no lo son son la mediana y la desviación estándar del logaritmo de la concentración de las detecciones de cadmio con $L$ = LOD: no hay ningún valor de cadmio entre el límite de detección (0.5 mg/kg) y la detección más pequeña (2.3 mg/kg), mientras que las réplicas ponen ahí cerca de la mitad de sus detecciones. En la misma carpeta están la tabla posterior de los cinco ajustes y la calibración basada en simulación de cinco parámetros (cuatro son uniformes; el intercepto no).

**Auditoría** (`outputs/v17_auditoria/`, `src/v17_*.py`). El inventario de las figuras del manuscrito (`src/v17_inventario.py`) espera sus imágenes en `manuscript/imagenes/` (no incluidas; variable de entorno `V16_IMG`).

- Los paneles de incertidumbre de los mapas muestran la desviación estándar predictiva posterior de una **observación nueva** (campo más ruido de medición), no la del campo latente solo.
- Los bloques de validación cruzada tienen 26, 36, 12, 33 y 7 ubicaciones. Las covariables se estandarizan, y el prior del rango se fija, con las 114 ubicaciones (coordenadas y covariables, no las respuestas del bloque de prueba), y el umbral de enmascaramiento usa todos los valores; el tamaño de cada efecto está en `T4_*.csv`. La validación cruzada del cadmio se evalúa sobre solo 23 detecciones, y un bloque de 12 ubicaciones concentra el 57 % del error cuadrático.
- Pruebas unitarias de la verosimilitud censurada (`test_verosimilitud.txt`): 15 de 20 pasan con tolerancia 1e-8; las otras cinco difieren en alrededor de 1e-7 o menos, la precisión numérica de la log-CDF, y pasan con 1e-5.
- Se rastrearon hasta su fuente 832 cifras de la versión en español del texto: 818 exactas, 10 de redondeo, 3 de Monte Carlo, 1 diferencia de definición y ninguna sin explicar. Esa tabla y los scripts que la construyen citan el manuscrito y no se distribuyen aquí.
- **La excedencia del cadmio depende del centro del prior del intercepto.** La proporción del dominio con probabilidad de excedencia mayor que 0.5 es 38.2 % con la especificación principal (prior centrado en la media del logaritmo de las detecciones), 16.4 % con el centro en el logaritmo del límite de detección y 20.4 % con el centro en la media del logaritmo de la concentración de las 114 ubicaciones, con los censurados puestos en el límite (`sens_beta0_resultados.csv`).

**Figuras de la versión del curso** (`outputs/v18_figuras/`, `src/v18_figuras_rotulos.py`): las figuras en español a su ancho impreso, sin rótulos repetidos y con los mismos datos dibujados.

## Análisis de sensibilidad (v2.2.0)

Análisis adicionales, cada uno con su propio script (`src/sens_r3_*.py`, `src/sens_r4_*.py`) y sus salidas en `outputs/sens_r3/` y `outputs/sens_r4/` (tablas CSV; cada cifra de abajo figura con su archivo de origen en `outputs/sens_r4/T2_cifras_readme.csv`). El análisis principal, los datos publicados, las semillas y los priors no cambian: usa las 114 ubicaciones de `data/final/`.

- **Umbral de enmascaramiento calculado solo con las ubicaciones de entrenamiento** (`T3_*.csv`). Con 80 % de censura y 10 réplicas por metal, el modelo censurado mejora la cobertura frente a las dos referencias de sustitución en 15 de 15 pares metal × bloque (ventaja mediana 0.286 frente al proceso gaussiano con L/2 y 0.318 frente al kriging ordinario; 0.289 y 0.323 con el umbral publicado). Al 20, 40 y 60 % solo se recalculó el kriging.
- **Semilla** (`T1_*.csv`). Doce reajustes con semillas nuevas cambian la cobertura de una celda en 0.016 en promedio (máximo 0.056). Algunos scripts publicados derivaban la semilla de `hash()` de Python, que cambia entre procesos; las semillas efectivas no se registraron y se reconstruyeron 138 (`T1_semillas_efectivas.csv`). Esos scripts ahora usan semillas deterministas (`src/sens_r3_seeds.py`, `zlib.crc32`) **solo para corridas futuras**. Los resultados publicados salen de los archivos archivados, que no cambian.
- **Cuatro puntos junto a los hornos HPA (sin estrato en la tabla de origen) y el dominio** (`T2_*.csv`). Sin ellos, la proporción del dominio con probabilidad de excedencia del cadmio mayor que 0.5 (norma agrícola) es 14.8 % en lugar de 38.2 %; sin el punto L072 solo, 34.7 %, y sin L011 y L012, 31.8 %. Restringir el dominio al casco convexo de las 114 ubicaciones da 27.6 %. El mercurio pasa de 99.8 % a 99.7 %.
- **Asociación entre censura y distancia a las labores** (`T4_*.csv`). Los p de Mann–Whitney de una cola (0.0002, 0.0009 y 0.0005 para Cd, Sb y Ag) pasan a 0.23, 0.81 y 0.073 al permutar las etiquetas dentro de cada bloque espacial: casi toda la diferencia está entre bloques.
- **Desviación estándar posterior del campo latente** (`T5_sd_mu.csv`, `figuras/springer/OR_Fig_S1_latent_sd.*`): de 0.28 a 1.84 para el mercurio y de 0.59 a 3.65 para el cadmio.
- **Parcelas de fondo** (`T6_*.csv`): 30 parcelas con cinco submuestras cada una; la mayor distancia entre submuestras de una parcela tiene mediana de 29 m y máximo de 50 m.
- **Calibración basada en simulación** (`outputs/sens_r4/T2_sbc_diagnosticos.csv`): 200 réplicas, 133 divergencias en total, R̂ máximo 1.18 y 15 réplicas con R̂ mayor que 1.05.
- **Ubicación de un punto de muestreo** (`outputs/sens_r4/T1_*.csv`, `datos_variante_n115.csv`). En la tabla de datos abiertos del OEFA el punto HPA-07/S-1 tiene el mismo este, norte y altitud que HPA-03/S-2 (504131, 8581424, 4414 m), a 3.87 km del horno HPA-07 (502838, 8585074; informe del OEFA, tabla 6-30); el análisis principal promedia los dos (ubicación L072). Un reajuste con HPA-07/S-1 junto al horno (115 ubicaciones; covariables recalculadas, altitud estimada con el modelo de elevación: 4170 m, el valor del DEM, 4160 m, más la mediana de la diferencia campo menos DEM de las 114 ubicaciones, 10 m; los 4414 m de la tabla son de HPA-03/S-2) da, para la proporción del dominio con probabilidad de excedencia mayor que 0.5 (norma agrícola): cadmio 38.0 % (38.7 % con el mismo código sobre las 114; 38.2 % publicado), mercurio 99.8 % (99.8 %; 99.8 %), arsénico 90.9 % (92.3 %; 92.2 %), plomo 98.8 % (98.6 %; 98.7 %) y bario 14.4 % (15.6 %; 15.5 %). El cadmio sin los cinco puntos de los hornos HPA (L011, L012, L071, L072 y el punto reubicado) da 14.9 %. El análisis principal se mantiene con las 114 ubicaciones porque mover el punto obligaría a repetir el experimento de enmascaramiento.

## Procedencia de los datos

- **Fuente.** Informe OEFA *N.º 00341-2018-OEFA/DEAM-STEC* (evaluación ambiental de la unidad minera Santa Bárbara, Huancavelica, 2018). Se obtuvo por solicitud de acceso a la información pública al amparo de la Ley de Transparencia y Acceso a la Información Pública (Ley N.º 27806), expediente **2026-E01-114527**, y lo entregó la Dirección de Evaluación Ambiental (DEAM) del OEFA en <https://drive.google.com/drive/folders/1Vq_lQpRip0Q1i-UiC1JqNYwl4iyh9V6Z>.
- **Portales.** Datos abiertos del OEFA: <https://datosabiertos.oefa.gob.pe>; portal nacional, conjunto «OEFA – Evaluación ambiental»: <https://www.datosabiertos.gob.pe/dataset/oefa-evaluacion-ambiental>.
- **Lo que se redistribuye aquí.** El dataset analítico `data/final/santa_barbara_soil.csv` (114 ubicaciones, 10 analitos; también en `.parquet`) con su diccionario de variables `data/final/DATA_DICTIONARY.md` (cada columna, con unidades y fuente), y `data/final/mine_workings.csv`. Los datos crudos completos del OEFA no se versionan aquí (ver los portales).
- **Lo que no va en GitHub.** El informe escaneado (unos 666 MB) es demasiado grande para el repositorio. Se archiva en Zenodo junto con este código (ver *Cita*).
- **Coordenadas.** UTM zona 18S (EPSG:32718) y WGS84 (EPSG:4326).

## Cita

Si usas el código o los datos analíticos, cita la versión archivada de este repositorio y el informe fuente.

> Araujo Villegas, D. A. (2026). *censored-gp-santa-barbara: code and analytical data for "Bayesian geostatistics with censored data for mapping heavy-metal soil contamination around the Santa Bárbara mine (Huancavelica, Peru)"* (v2.2.0) [Software]. Zenodo. <https://doi.org/10.5281/zenodo.24347679>

- DOI de concepto, resuelve a la versión más reciente (v2.2.0): [10.5281/zenodo.24347679](https://doi.org/10.5281/zenodo.24347679)
- DOI de la versión (v2.1.0, versión anterior): [10.5281/zenodo.25308644](https://doi.org/10.5281/zenodo.25308644)
- DOI de la versión (v2.0.0, versión previa): [10.5281/zenodo.24347680](https://doi.org/10.5281/zenodo.24347680)

Los metadatos para gestores de citas están en [`CITATION.cff`](CITATION.cff). **Cita de los datos:** Organismo de Evaluación y Fiscalización Ambiental (OEFA), Informe N.º 00341-2018-OEFA/DEAM-STEC, evaluación ambiental de la unidad minera Santa Bárbara, Huancavelica, 2018.

## Licencia

Código bajo licencia MIT (ver [`LICENSE`](LICENSE)). Los datos ambientales provienen del OEFA (organismo del Estado peruano) y se redistribuyen citando la fuente; el informe escaneado del OEFA archivado en Zenodo es un documento del OEFA y no está cubierto por la licencia MIT del código.
