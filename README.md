# Censored Bayesian geostatistics for heavy-metal soil mapping — Santa Bárbara, Huancavelica (Peru)

**Spanish documentation: [README_es.md](README_es.md)**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24347679.svg)](https://doi.org/10.5281/zenodo.24347679)

## About

Code and analytical data for the article **"Bayesian geostatistics with censored data for mapping heavy-metal soil contamination around the Santa Bárbara mine (Huancavelica, Peru)"**. Author: Diego Alonso Araujo Villegas, Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Peru — diego.araujo1@unmsm.edu.pe.

The article fits a spatial Gaussian process with an interval-censored (Tobit) likelihood to 114 soil locations around the historical Santa Bárbara mercury mine, where the share of measurements below the limit of detection $L$ ranges from 0 to 93 % depending on the metal. It compares the model against the usual practice of substituting censored values by $L/2$ (in a Gaussian process and in ordinary kriging) through a masking experiment on three metals without real censoring and through spatial block cross-validation. Substitution preserves point accuracy but degrades the calibration of the uncertainty (at 80 % censoring the coverage of the 95 % intervals for arsenic falls to 0.68 and 0.53, against 0.94 for the censored model). The calibrated model is then used to map concentration, predictive uncertainty and the probability of exceeding the Peruvian environmental quality standards (ECA), with cadmium, 79.8 % censored, as the application case.

The work started as a project of the course *Análisis Bayesiano* (Escuela Profesional de Estadística, Facultad de Ciencias Matemáticas, UNMSM, 2026-II).

## Changes since v2.0.1

- The twelve figures of the article were redrawn in English to the Springer artwork guidelines (`figuras/springer/`, `Fig1`-`Fig12`). Data, colour scales and axis limits are the same as in the previously audited versions of the figures.
- The figure folder, the evidence folders and the related scripts now share the neutral prefix `springer` (`src/figspringer.py`, `src/springer_r1_*.py`, `outputs/springer_r1/`, and so on).
- Added: the posterior predictive check of the final fits (`outputs/v16_ppc/`), an audit of figures, cross-validation, likelihood and one prior (`outputs/v17_auditoria/`), and the Spanish class-version figures (`outputs/v18_figuras/`).
- `requirements.txt` now lists PyMuPDF and pillow, used by the figure checks.
- No data, seed, prior or previously reported result changed.

## Repository structure

```
README.md, README_es.md     this file (English) and its Spanish equivalent
CITATION.cff, .zenodo.json  citation and archive metadata
LICENSE                     MIT (code); see "License" for the data
requirements.txt            pinned dependencies

data/final/                 analytical data set and its dictionary
    santa_barbara_soil.csv  114 locations x 10 analytes, long format (also as .parquet)
    DATA_DICTIONARY.md      description of every column
    mine_workings.csv       21 mine workings (adits, waste dumps), used for distance covariates
notebooks/                  01_dataset_construction.ipynb, 02_bayesian_model.ipynb
notebooks/_src/             the code behind both notebooks (sbmodel.py = the model) and the
                            workers of the masking experiment
src/                        pipeline, experiments, figure and table scripts; config.py holds the seeds
figuras/                    figures and tables (CSV/TEX) of the pipeline
figuras/springer/           the article figures Fig1-Fig12 in EPS/PDF/TIFF/PNG, greyscale control copies
                            and the format checks
outputs/springer_r1/        evidence behind Online Resource 1 (CSV, logs, report, Fig. S1)
outputs/springer_r2/        mercury results recomputed with the strengthened fit (CSV, logs, report)
outputs/v16_ppc/            posterior predictive check, posterior table and SBC of the final fits
outputs/v17_auditoria/      audit tables: figures, CV blocks, likelihood tests, prior sensitivity
outputs/v18_figuras/        class-version figures in Spanish
```

Every other folder (MCMC checkpoints, caches, intermediate outputs) is deliberately not versioned: see *How to reproduce*.

## How to reproduce

### Environment

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.12 or later is required (some scripts use f-string syntax introduced in 3.12, and several pinned packages need it). The code was developed and run with Python 3.14.5 on Windows without a C compiler: PyMC 6 runs on **nutpie with the numba backend** (NUTS), ArviZ does the diagnostics (R-hat, bulk and tail ESS, divergences, LOO), PyKrige gives the kriging baseline and geopandas/rasterio/pyproj handle the spatial data. Exact versions are in `requirements.txt`.

### Seeds and checkpoints

- Dataset construction: seed 20260906 (notebook 1). Model runs: `SEED = 20260923`, `RUN_ID = F4-20260923` (`src/config.py`). Posterior maps: 4000 draws, seed 20260906.
- The published results used seeds that, in some scripts, depended on Python's `hash()` (they changed between processes); 138 of them were reconstructed and the other results are reproduced from the archived files. From v2.2.0 those scripts use deterministic seeds (`zlib.crc32`), so a new run does not repeat the published draws. The sensitivity to the seed (12 refits) is in `outputs/sens_r3/`. `outputs/v17_auditoria/hashes_entrada.txt` records the inputs as audited in v2.0.x; after the seed change the hash of `notebooks/_src/masking_worker.py` no longer matches.
- The MCMC checkpoints (`.nc`, `.npz`, `.json`) are large and are **not versioned**. The scripts write them under `outputs/` and are resumable: a unit that already has its checkpoint is skipped.
- Absolute paths: `PROJ` is hard-coded at the top of `notebooks/_src/nb01_dataset.py`, `nb02.py` and `nb02_*.py` (and in the notebooks): edit it to the location of your clone. The scripts in `src/` find the project root from their own location.
- Inputs that are not versioned: the OEFA Excel tables (`data/fase1/oefa/suelo__*.xlsx`) and the SRTM 30 m elevation model (`data/fase1/covariables/santa_barbara_dem_srtm30.tif`), needed by notebook 1, by the prediction-grid maps and by the Cd/Hg scripts that rebuild the grid covariates; the administrative boundaries of the maps (INEI) and the basemap tiles (OpenStreetMap through `contextily`, needs network).

### Order of execution

There is no single driver script; the stages below are run in this order, and each stage reads the checkpoints of the previous ones.

| # | Stage | How | Cost (measured on a 20-core workstation) |
|---|---|---|---|
| 1 | Data set | `notebooks/01_dataset_construction.ipynb` | minutes; needs the unversioned inputs above (the resulting CSV is already versioned) |
| 2 | Exploratory analysis, prior checks, the main model fits, cross-validation, maps, coregionalisation | `notebooks/02_bayesian_model.ipynb` | about 10 min per main fit; 13 min for the whole notebook with everything cached |
| 3 | Masking experiment: 240 MCMC fits (censored GP and GP with $L/2$) plus the 120 kriging cells | `python src/run_h31_h45.py`, then `python src/a1_kriging_deep.py` | **expensive**: about 12 h with 10 processes; kriging is instantaneous |
| 4 | Calibration and recovery: 200 SBC replicates, 50 recovery replicates | `python src/c1_sbc.py`, `python src/c2_recovery_reps.py` | **expensive**: about 74 s per replicate, about 5 h in total |
| 5 | Application fits and checks: cadmium with $L$ = LOD, spatial cross-validation, prior sensitivity, mixture, strengthened mercury fit | `src/flip_ld_cd_f2_f4.py`, `src/cv_cd_LD.py`, `src/prior_sens_cd_LD.py`, `src/b3_mezcla_censurada.py`, `src/h_hg_strict_probe.py` | single fits of the order of 10 min or more (the strengthened mercury fit is the slowest); the maps of the five metals take about 35 min |
| 6 | Reproducibility evidence of Online Resource 1 and mercury recomputation | `src/springer_r1_*.py`, `src/springer_r2_*.py` | **fast**: post-processing of the stored posteriors, no new MCMC |
| 7 | Posterior predictive check and audit | `python src/v16_ppc.py`, `python src/v16_verificar.py`, `src/v17_*.py` | **fast** (post-processing), except `src/v17_sens_beta0.py`, which runs three new cadmium fits |
| 8 | Article figures and their checks | `python src/figspringer.py`, `python src/verify_figspringer.py`, `python src/springer_r2_verificar.py` | **fast** once the checkpoints of the earlier stages exist: redrawing from arrays that already exist, a few minutes |

The Spanish-language figures of the pipeline in `figuras/` (`FIG*.pdf`) come from the same results: `python src/mapas_f3.py` draws the maps of mean, uncertainty and exceedance, and `python src/fig9_crps.py` the CRPS curves of the masking experiment (the header of each script in `src/` names the figure it writes). Every output carries its `RUN_ID` in the metadata.

Stages 3 and 4 are the only ones that need hours; everything after the posteriors exist is quick. To check the numbers without refitting anything, two scripts work straight from a fresh clone: `python src/springer_r1_tabla6.py` recomputes Table 7 (coverage) and the Wilcoxon tests from the versioned `figuras/TABLE_H6_MAIN_con_kriging.csv`, and `python src/verify_figspringer.py` checks fonts, sizes, line widths, contrast and rasters of the figures in `figuras/springer/` (with `--data` it also compares the plotted data, which needs the checkpoints). The 42 checks of the mercury recomputation (`src/springer_r2_verificar.py`) read the posterior checkpoints, which are not versioned; their recorded result is `outputs/springer_r2/verificacion_R2.csv`.

## Results map

Table and figure numbers follow the current version of the article. File names of the figures follow `src/figspringer.py`.

### Tables of the article

| Article item | Script(s) | Output |
|---|---|---|
| Table 1, data set by analyte | `notebooks/_src/nb01_dataset.py` (notebook 1) | `figuras/TABLE1_dataset_summary.csv` |
| Table 2, distance of censored vs detected locations to the workings | `src/a0_eda_consolidado.py` | `figuras/TABLE_A0_censura_espacial.csv` |
| Table 3, ECA/LOD indicator | `notebooks/_src/nb01_dataset.py` | `figuras/TABLE3_eca_lod_criterion.csv` |
| Table 4, priors of the censored model | `notebooks/_src/sbmodel.py` | defined in the code |
| Table 5, convergence diagnostics | `notebooks/_src/nb02_c_main.py`; mercury row with the strengthened fit: `src/h_hg_strict_probe.py`, `src/springer_r2_hg_refuerzo.py` | `figuras/TABLE10_convergence.csv`, `outputs/springer_r2/tabla4_convergencia_articulo.csv` |
| Table 6, parameter recovery (50 replicates) | `src/c2_recovery_reps.py` | `figuras/TABLE9b_recovery_reps.csv` |
| Table 7, coverage by metal and censoring level (360 rows) | `src/run_h31_h45.py` with `notebooks/_src/worker_v4.py`; `src/a1_kriging_deep.py`; independent recomputation and Wilcoxon tests: `src/springer_r1_tabla6.py` | `figuras/TABLE_H6_MAIN_con_kriging.csv`; `outputs/springer_r1/T6_recalculo.csv`, `T6_diff.csv`, `T6_wilcoxon.csv` |
| Table 8, spatial block cross-validation | `notebooks/_src/nb02_e_cv.py`; cadmium with $L$ = LOD: `src/cv_cd_LD.py`; block audit: `src/v17_t4_bloques.py` | `figuras/TABLE17_cross_validation.csv`; `outputs/v17_auditoria/T4_*.csv` |
| Table 9, posterior of the parameters | `notebooks/_src/nb02_c_main.py`, `src/v16_ppc.py` | `figuras/TABLE11_posterior_parameters.csv`, `outputs/v16_ppc/TABLE_posterior_final.csv` |
| Table 10, prior sensitivity | `src/prior_sens_cd_LD.py`; centre of the intercept prior: `src/v17_sens_beta0.py` | `figuras/TABLE_prior_sens_Cd_LD.csv`; `outputs/v17_auditoria/sens_beta0_resultados.csv` |
| Table 11, exceedance by threshold and land use | `src/t2_1_area_excedida_posterior.py`, `notebooks/_src/nb02_f_maps.py`; cadmium: `src/flip_ld_cd_f2_f4.py`; mercury: `src/springer_r2_hg_refuerzo.py` | `figuras/TABLE_area_excedida_posterior.csv`, `figuras/TABLE20_exceedance_summary.csv`, `outputs/springer_r2/hg_antes_despues.csv`; checks in `outputs/springer_r2/verificacion_R2.csv` |
| Table 12, coregionalisation | `notebooks/_src/nb02_g_design_lmc.py` | `figuras/TABLE23_lmc_cross_correlation.csv` |
| Table 13, mixture components | `src/b3_mezcla_censurada.py` | `figuras/TABLE_B3_mixture_components.csv` |

### Figures of the article

All are drawn by `src/figspringer.py` into `figuras/springer/` (EPS, PDF, TIFF and PNG, 84 or 174 mm wide, Arial, no titles inside the figure); `src/verify_figspringer.py` checks the format (`_verify_fonts.csv`, `_verify_rasters.csv`) and, with `--data`, the plotted data (`_verify_data.csv`).

| Article item | File | Input data |
|---|---|---|
| Fig. 1, study site, sampling design and mercury | `figuras/springer/Fig1.pdf` | `data/final/` |
| Fig. 2, spatial pattern of censoring | `figuras/springer/Fig2.pdf` | `data/final/` and the elevation model (hillshade) |
| Fig. 3, plate diagram | `figuras/springer/Fig3.pdf` | nodes follow `notebooks/_src/sbmodel.py`; correspondence in `outputs/v17_auditoria/FIG30_correspondencia.md` |
| Fig. 4, prior predictive check | `figuras/springer/Fig4.pdf` | prior predictive draws simulated in `src/figspringer.py` from the priors of `sbmodel.py` and `data/final/` |
| Fig. 5, traces of the five site fits | `figuras/springer/Fig5.pdf` | final posterior draws (checkpoints, not versioned) |
| Fig. 6, traces of the arsenic stress test | `figuras/springer/Fig6.pdf` | the two fits of `src/a2_baseline_no_convergencia.py` (`outputs/a2_stress_test/`, not versioned) |
| Fig. 7, posterior predictive check | `figuras/springer/Fig7.pdf` | `outputs/v16_ppc/TABLE_PPC_final.csv` |
| Fig. 8, coverage against censoring level | `figuras/springer/Fig8.pdf` | `figuras/TABLE_H6_MAIN_con_kriging.csv` |
| Fig. 9, SBC rank histograms | `figuras/springer/Fig9.pdf` | `figuras/TABLE_C1_sbc_ranks.csv` (`src/c1_sbc.py`) |
| Fig. 10, mercury maps | `figuras/springer/Fig10.pdf` | `outputs/springer_r2/posterior_maps_Hg_refuerzo.npz` |
| Fig. 11, cadmium maps | `figuras/springer/Fig11.pdf` | cadmium maps of `src/flip_ld_cd_f2_f4.py` (checkpoint, not versioned) |
| Fig. 12, cadmium exceedance by land use | `figuras/springer/Fig12.pdf` | same cadmium maps |

The maps (Figs. 1, 2, 10-12) also need the unversioned map inputs listed under *Seeds and checkpoints*.

### Online Resource 1 and the reports

| Item | Script | Output |
|---|---|---|
| Sect. 1, Table S1: masking threshold with and without the test block | `src/springer_r1_umbral.py` | `outputs/springer_r1/umbral_fuga.csv` |
| Sect. 2, Tables S2–S3 and Fig. S1: convergence of the latent field and of the map quantities | `src/springer_r1_campo_latente.py` | `outputs/springer_r1/campo_latente_diag.csv`, `campo_latente_por_dimension.csv`, `cantidades_mapa_diag*.csv`; `outputs/springer_r1/FigS1_latent_diagnostics.pdf` |
| Sect. 3, Table S4: stability of the $L/2$ baseline | `src/springer_r1_baseline.py` | `outputs/springer_r1/baseline_diag.csv`, `baseline_cobertura_restringida.csv`, `baseline_mecanismo_ties.csv`, `baseline_diff_implementacion.md` |
| Sect. 4: SBC of derived quantities (not available, with the reason) | `src/springer_r1_sbc.py` | `outputs/springer_r1/sbc_derivadas.csv`, `sbc_derivadas_nota.md` |
| Mercury with the strengthened fit: results, noise analysis, figures, 42 checks | `src/springer_r2_inventario.py`, `springer_r2_hg_refuerzo.py`, `springer_r2_figuras.py`, `springer_r2_verificar.py` | `outputs/springer_r2/` |
| Evidence reports (English, with the Spanish originals alongside) | `src/springer_r2_informe.py` (R2 Spanish) | `outputs/springer_r1/SPRINGER_R1_REPORT.md` (`SPRINGER_R1_INFORME.md`), `outputs/springer_r2/SPRINGER_R2_REPORT.md` (`SPRINGER_R2_INFORME.md`) |

## Checks added after v2.0.1

**Posterior predictive check** (`outputs/v16_ppc/`, `src/v16_ppc.py`, checked by `src/v16_verificar.py`). No refit: 600 replicated data sets per metal from the five final fits. 14 of 16 statistics are compatible with the data. The two that are not are the median and the standard deviation of the log concentration of the cadmium detections under $L$ = LOD: no cadmium value lies between the limit of detection (0.5 mg/kg) and the smallest detection (2.3 mg/kg), while the replicates place about half of their detections there. The same folder holds the posterior table of the five fits and the simulation-based calibration of five parameters (four are uniform; the intercept is not).

**Audit** (`outputs/v17_auditoria/`, `src/v17_*.py`). The inventory of the figures of the manuscript (`src/v17_inventario.py`) expects its image files in `manuscript/imagenes/` (not included; environment variable `V16_IMG`).

- The uncertainty panels of the maps show the posterior predictive standard deviation of a **new observation** (field plus measurement noise), not of the latent field alone.
- Cross-validation blocks have 26, 36, 12, 33 and 7 locations. Covariates are standardised, and the range prior is set, with all 114 locations (coordinates and covariates, not the responses of the test block), and the masking threshold uses all values; the size of each effect is in `T4_*.csv`. The cadmium cross-validation is evaluated on only 23 detections, and one block of 12 locations carries 57 % of the squared error.
- Unit tests of the censored likelihood (`test_verosimilitud.txt`): 15 of 20 pass at a tolerance of 1e-8; the other five differ by about 1e-7 or less, the numerical precision of the log-CDF, and pass at 1e-5.
- 832 numbers of the Spanish version of the text were traced to their sources: 818 exact, 10 rounding, 3 Monte Carlo, 1 difference of definition, none unexplained. That table and the scripts that build it quote the manuscript and are not distributed here.
- **The cadmium exceedance depends on the centre of the intercept prior.** The share of the domain with exceedance probability above 0.5 is 38.2 % with the main specification (prior centred at the mean of the log detections), 16.4 % with the centre at the log of the limit of detection and 20.4 % with the centre at the mean log concentration of the 114 locations, censored values set at the limit (`sens_beta0_resultados.csv`).

**Class-version figures** (`outputs/v18_figuras/`, `src/v18_figuras_rotulos.py`): the Spanish figures at their printed width, without repeated labels, with the same plotted data.

## Sensitivity analyses (v2.2.0)

Additional analyses, each in its own script (`src/sens_r3_*.py`, `src/sens_r4_*.py`) with its outputs in `outputs/sens_r3/` and `outputs/sens_r4/` (CSV tables; every figure quoted below is listed with its source file in `outputs/sens_r4/T2_cifras_readme.csv`). The main analysis, published data, seeds and priors are unchanged: it uses the 114 locations of `data/final/`.

- **Masking threshold from the training locations only** (`T3_*.csv`). At 80 % censoring, with 10 replicates per metal, the censored model improves the coverage over both substitution baselines in 15 of 15 metal-by-block pairs (median advantage 0.286 against the Gaussian process with L/2 and 0.318 against ordinary kriging; 0.289 and 0.323 with the published threshold). Only kriging was recomputed at 20, 40 and 60 %.
- **Seed** (`T1_*.csv`). Twelve refits with new seeds change the coverage of a cell by 0.016 on average (at most 0.056). Some published scripts derived the seed from Python's `hash()`, which changes between processes; the effective seeds were not logged and 138 of them were reconstructed (`T1_semillas_efectivas.csv`). Those scripts now use deterministic seeds (`src/sens_r3_seeds.py`, `zlib.crc32`) **for future runs only**. The published results come from the archived files, which are unchanged.
- **Four sampling points next to the HPA kilns (no stratum label in the source table), and the domain** (`T2_*.csv`). Without them the share of the domain with cadmium exceedance probability above 0.5 (agricultural standard) is 14.8 % instead of 38.2 %; without the point L072 alone it is 34.7 %, and without L011 and L012, 31.8 %. Restricting the domain to the convex hull of the 114 locations gives 27.6 %. Mercury changes from 99.8 % to 99.7 %.
- **Association between censoring and distance to the workings** (`T4_*.csv`). The one-sided Mann-Whitney p values (0.0002, 0.0009 and 0.0005 for Cd, Sb and Ag) become 0.23, 0.81 and 0.073 when the labels are permuted within each spatial block: most of the difference is between blocks.
- **Posterior standard deviation of the latent field** (`T5_sd_mu.csv`, `figuras/springer/OR_Fig_S1_latent_sd.*`): 0.28 to 1.84 for mercury and 0.59 to 3.65 for cadmium.
- **Background plots** (`T6_*.csv`): 30 plots with five subsamples each; the largest distance between subsamples of a plot has a median of 29 m and a maximum of 50 m.
- **Simulation-based calibration** (`outputs/sens_r4/T2_sbc_diagnosticos.csv`): 200 replicates, 133 divergences in total, maximum R-hat 1.18, 15 replicates with R-hat above 1.05.
- **Location of one sampling point** (`outputs/sens_r4/T1_*.csv`, `datos_variante_n115.csv`). In the OEFA open-data table the point HPA-07/S-1 has the same easting, northing and altitude as HPA-03/S-2 (504131, 8581424, 4414 m), 3.87 km from the HPA-07 kiln (502838, 8585074; OEFA report, table 6-30); the main analysis averages the two (location L072). A refit with HPA-07/S-1 moved next to the kiln (115 locations; covariates recomputed, altitude estimated from the elevation model: 4170 m, the DEM value, 4160 m, plus the median field-minus-DEM difference of the 114 locations, 10 m; the 4414 m of the table belongs to HPA-03/S-2) gives, for the share of the domain with exceedance probability above 0.5 (agricultural standard), cadmium 38.0 % (38.7 % with the same code on the 114 locations; 38.2 % published), mercury 99.8 % (99.8 %; 99.8 %), arsenic 90.9 % (92.3 %; 92.2 %), lead 98.8 % (98.6 %; 98.7 %) and barium 14.4 % (15.6 %; 15.5 %). Cadmium without the five points of the HPA kilns (L011, L012, L071, L072 and the relocated point) gives 14.9 %. The main analysis is kept with the 114 locations because moving the point would mean repeating the masking experiment.

## Data provenance

- **Source.** OEFA report *Informe N.º 00341-2018-OEFA/DEAM-STEC* (environmental assessment of the Santa Bárbara mining unit, Huancavelica, 2018). It was obtained through a public-records request under Peru's Law on Transparency and Access to Public Information (Ley N.º 27806), case file **2026-E01-114527**, and delivered by OEFA's Environmental Assessment Directorate (DEAM) at <https://drive.google.com/drive/folders/1Vq_lQpRip0Q1i-UiC1JqNYwl4iyh9V6Z>.
- **Portals.** OEFA open data: <https://datosabiertos.oefa.gob.pe>; national portal, dataset "OEFA – Evaluación ambiental": <https://www.datosabiertos.gob.pe/dataset/oefa-evaluacion-ambiental>.
- **Redistributed here.** The analytical data set `data/final/santa_barbara_soil.csv` (114 locations, 10 analytes; also as `.parquet`) with its data dictionary `data/final/DATA_DICTIONARY.md` (every column, with units and source), and `data/final/mine_workings.csv`.
- **Not in GitHub.** The scanned report itself (about 666 MB) is too large for the repository. It is archived in the Zenodo record together with this code (see *Citation*).
- **Coordinates.** UTM zone 18S (EPSG:32718) and WGS84 (EPSG:4326).

## Citation

If you use the code or the analytical data, please cite the archived version of this repository and the source report.

> Araujo Villegas, D. A. (2026). *censored-gp-santa-barbara: code and analytical data for "Bayesian geostatistics with censored data for mapping heavy-metal soil contamination around the Santa Bárbara mine (Huancavelica, Peru)"* (v2.2.0) [Software]. Zenodo. <https://doi.org/10.5281/zenodo.24347679>

- Concept DOI, resolves to the latest version (v2.2.0): [10.5281/zenodo.24347679](https://doi.org/10.5281/zenodo.24347679)
- Version DOI (v2.1.0, earlier version): [10.5281/zenodo.25308644](https://doi.org/10.5281/zenodo.25308644)
- Version DOI (v2.0.0, earlier version): [10.5281/zenodo.24347680](https://doi.org/10.5281/zenodo.24347680)

The metadata for citation managers are in [`CITATION.cff`](CITATION.cff). Data source: Organismo de Evaluación y Fiscalización Ambiental (OEFA), *Informe N.º 00341-2018-OEFA/DEAM-STEC*, evaluación ambiental de la unidad minera Santa Bárbara, Huancavelica, 2018.

## License

The code is released under the MIT licence (see [`LICENSE`](LICENSE)). The environmental data come from OEFA, an agency of the Peruvian State, and are redistributed citing the source; the scanned OEFA report archived in Zenodo is an OEFA document and is not covered by the MIT licence of the code.
