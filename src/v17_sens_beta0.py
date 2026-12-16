"""V17 T7 -- sensibilidad del centro del prior de beta0 en el cadmio (L = LD).

Unico computo nuevo de la ronda. NO reemplaza ningun resultado: los idata nuevos se guardan en
outputs/v17_auditoria/sens_beta0/ y flip_LD_Cd.nc no se toca.

Protocolo = el de flip_LD_Cd (F1 de FLIP_LD_PRINCIPAL.md): Cd con L = LD = 0.5 fijo (sin razon libre), anisotropico,
4 cadenas, 1500 de calentamiento, 1000 draws, target_accept 0.99, semilla 20260906. Unico cambio: el centro del
prior beta0 ~ N(y_bar, 0.7^2).
  (a) y_bar = log(LD) = log 0.5
  (b) y_bar = media de log c de los 114 puntos, con los censurados en log(LD)
  (c) control: y_bar por defecto (media de las log-detecciones), para comprobar que el protocolo reproduce flip_LD_Cd
Prediccion: la misma grilla de 50 m (7381 celdas) y 4000 muestras por celda (flip_ld_cd_f2_f4.predict_at_resolution).
"""
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks" / "_src"))

import arviz as az  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import flip_ld_cd_f2_f4 as f2f4  # noqa: E402
import masking_worker as mw  # noqa: E402

PROJ = Path(__file__).resolve().parent.parent
OUTD = PROJ / "outputs" / "v17_auditoria"
CK = OUTD / "sens_beta0"
CK.mkdir(parents=True, exist_ok=True)
SEED = 20260906
KW = dict(draws=1000, tune=1500, chains=4, target_accept=0.99, cores=4)


def fit(tag, y_bar_rule):
    nc = CK / f"Cd_beta0_{tag}.nc"
    ctx = mw._context()
    sb = ctx["sb"]
    g = ctx["df"][ctx["df"].analyte == "Cd"].set_index("location_id").loc[ctx["loc"].index]
    value = g["value"].to_numpy(float)
    censored = g["censored"].to_numpy(bool)
    resolution = float(g["resolution"].iloc[0])
    lod = float(g["reported_limit"].iloc[0])
    min_det = float(np.nanmin(value))
    det_mean = float(np.mean(np.log(value[~censored])))
    if y_bar_rule == "logLD":
        y_bar = float(np.log(lod))
    elif y_bar_rule == "mean114":
        y_bar = float(np.mean(np.where(censored, np.log(lod), np.log(np.where(censored, 1.0, value)))))
    else:
        y_bar = None                      # el valor por defecto de build_censored_gp
    center = det_mean if y_bar is None else y_bar
    if nc.exists():
        print(f"[cache] {tag}")
        idata = az.from_netcdf(nc)
        return idata, {"seconds": np.nan}, center
    t0 = time.time()
    model = sb.build_censored_gp(
        ctx["xy"], ctx["cov"], np.where(censored, np.nan, value), censored, resolution, lod,
        ell_params=ctx["ell_params"], is_background=ctx["is_bg"], is_composite=ctx["is_comp"],
        anisotropic=True, limit_as_parameter=False, min_detected=min_det, y_bar=y_bar)
    idata = sb.fit_model(model, seed=SEED, **KW)
    dt = time.time() - t0
    idata.to_netcdf(nc)
    print(f"{tag}: {dt:.0f} s", flush=True)
    return idata, {"seconds": dt}, center


def main():
    df, workings, loc, xy, cov_mean, cov_std, xy_center = f2f4.shared_setup()
    sb = mw._context()["sb"]
    rows = []
    for tag, rule, label in [("a_logLD", "logLD", "(a) centro = log(LD) = log 0.5"),
                             ("b_mean114", "mean114", "(b) centro = media de log c de los 114 (censurados en log LD)"),
                             ("c_control", None, "(c) control: centro por defecto (media de log-detecciones), reproduce flip_LD_Cd")]:
        idata, meta, center = fit(tag, rule)
        d = sb.diagnose(idata)
        b0 = idata.posterior["beta0"].values.ravel()
        f2f4.N_MAP_SAMPLES = idata.posterior.sizes["chain"] * idata.posterior.sizes["draw"]
        assert f2f4.N_MAP_SAMPLES == 4000
        r50 = f2f4.predict_at_resolution(idata, xy, loc, workings, cov_mean, cov_std, xy_center, 50.0)
        assert r50["n_cells"] == 7381
        q = f2f4.three_quantities_row(50, r50)
        rows.append({"especificacion": label, "centro_prior_beta0": center, "rhat_max": d["rhat_max"],
                     "ess_bulk_min": d["ess_bulk_min"], "ess_tail_min": d["ess_tail_min"], "divergencias": d["divergences"],
                     "segundos_ajuste": meta["seconds"], "beta0_media": b0.mean(), "beta0_ic95_bajo": np.quantile(b0, 0.025),
                     "beta0_ic95_alto": np.quantile(b0, 0.975), "pct_dominio_P_gt_0.5": q["pct_domain_agri_gt_0.5"],
                     "area_excedida_mediana_pct": q["area_frac_agri_median_pct"],
                     "area_excedida_ic95_bajo_pct": q["area_frac_agri_ci95_lo_pct"],
                     "area_excedida_ic95_alto_pct": q["area_frac_agri_ci95_hi_pct"], "E_area_agri_pct": q["E_area_agri_pct"]})
        print(pd.DataFrame(rows).tail(1).T.to_string(), flush=True)
    # especificacion principal: lo ya guardado
    main_idata = az.from_netcdf(PROJ / "outputs" / "idata" / "flip_LD_Cd.nc")
    d = sb.diagnose(main_idata)
    b0 = main_idata.posterior["beta0"].values.ravel()
    t = pd.read_csv(PROJ / "figuras" / "TABLE_LD_principal_Cd.csv")
    q = t[t.resolucion_m == 50].iloc[0]
    det_mean = float(np.mean(np.log(df[(df.analyte == "Cd") & (~df.censored)]["value"])))
    rows.insert(0, {"especificacion": "principal (flip_LD_Cd.nc, ya publicado)", "centro_prior_beta0": det_mean,
                    "rhat_max": d["rhat_max"], "ess_bulk_min": d["ess_bulk_min"], "ess_tail_min": d["ess_tail_min"],
                    "divergencias": d["divergences"], "segundos_ajuste": 155.66, "beta0_media": b0.mean(),
                    "beta0_ic95_bajo": np.quantile(b0, 0.025), "beta0_ic95_alto": np.quantile(b0, 0.975),
                    "pct_dominio_P_gt_0.5": q["pct_domain_agri_gt_0.5"], "area_excedida_mediana_pct": q["area_frac_agri_median_pct"],
                    "area_excedida_ic95_bajo_pct": q["area_frac_agri_ci95_lo_pct"],
                    "area_excedida_ic95_alto_pct": q["area_frac_agri_ci95_hi_pct"], "E_area_agri_pct": q["E_area_agri_pct"]})
    out = pd.DataFrame(rows)
    out.to_csv(OUTD / "sens_beta0_resultados.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
