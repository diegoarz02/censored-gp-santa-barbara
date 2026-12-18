"""Sensibilidad R4, paso 2: reajuste de los cinco modelos finales con HPA-07/S-1 en su ubicacion (n = 115).

    python src/sens_r4_t1_ajustes.py <metal> <variante>      # un ajuste + su mapa
    python src/sens_r4_t1_ajustes.py tabla                   # tabla comparativa con lo ya ajustado

metal: Cd | Hg | As | Pb | Ba.  variante:
  control114  mismo codigo con los 114 de data/final (control: debe reproducir lo publicado)
  n115        datos_variante_n115.csv (HPA-07/S-1 junto al horno HPA-07)
  sin5        solo Cd: n115 sin los 5 puntos HPA (L011, L012, L071, L072 y L115)

Protocolo y priors de los analisis publicados, sin cambios: Hg reforzado (2000 muestras, 3000 de calentamiento,
target_accept 0.999); Cd con L = LD (1000/1500, 0.99, beta0 centrado con la regla de siempre); As, Pb y Ba con el
protocolo estandar (1000/1500, 0.99); semilla 20260906. La estandarizacion de las covariables y el prior de ell se
recalculan con la regla de siempre sobre las ubicaciones de cada variante. La grilla es la oficial (7381 celdas).
Salidas en outputs/sens_r4/ (ajustes en fits_r4/).
"""
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "notebooks" / "_src"))

import arviz as az  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import flip_ld_cd_f2_f4 as f2f4  # noqa: E402
import sbmodel as sb  # noqa: E402

OUTD = PROJ / "outputs" / "sens_r4"
FITS = OUTD / "fits_r4"
FITS.mkdir(parents=True, exist_ok=True)
SEED = 20260906
HPA = ["L011", "L012", "L071", "L072", "L115"]
ECA = {"Cd": (1.4, 10.0), "Hg": (6.6, 6.6), "As": (50.0, 50.0), "Pb": (70.0, 140.0), "Ba": (750.0, 500.0)}
KW = {"Cd": dict(draws=1000, tune=1500, chains=4, target_accept=0.99, cores=4),
      "Hg": dict(draws=2000, tune=3000, chains=4, target_accept=0.999, cores=4),
      "As": dict(draws=1000, tune=1500, chains=4, target_accept=0.99, cores=4),
      "Pb": dict(draws=1000, tune=1500, chains=4, target_accept=0.99, cores=4),
      "Ba": dict(draws=1000, tune=1500, chains=4, target_accept=0.99, cores=4)}
COVARS = ["elev_oefa", "slope_deg", "log_dist_dump", "log_dist_city"]
ARCHIVADO = {"Cd": ("flip_ld_cd/maps_50m.npz", "p_agri", "p_resid"), "Hg": ("springer_r2/posterior_maps_Hg_refuerzo.npz", "Hg_p_agri", None),
             "As": ("posterior_maps.npz", "As_p_agri", "As_p_resid"), "Pb": ("posterior_maps.npz", "Pb_p_agri", "Pb_p_resid"),
             "Ba": ("posterior_maps.npz", "Ba_p_agri", "Ba_p_resid")}
IDATA_ARCH = {"Cd": "flip_LD_Cd.nc", "Hg": "probe_Hg_strict_2026-10-26_ta0999.nc", "As": "main_As.nc", "Pb": "main_Pb.nc", "Ba": "main_Ba.nc"}


def contexto(variante):
    """Datos, covariables estandarizadas y prior de ell de una variante (misma construccion que masking_worker._context)."""
    ruta = (PROJ / "data" / "final" / "santa_barbara_soil.csv") if variante == "control114" else OUTD / "datos_variante_n115.csv"
    df = pd.read_csv(ruta)
    loc = df.drop_duplicates("location_id").set_index("location_id").sort_index()
    xy = np.c_[loc["easting"].to_numpy(float), loc["northing"].to_numpy(float)] / 1000.0
    xy_center = xy.mean(0)
    xy = xy - xy_center
    loc = loc.assign(log_dist_dump=np.log(loc["dist_waste_dump_m"].clip(lower=1.0)), log_dist_city=np.log(loc["dist_city_m"]))
    raw = loc[COVARS].to_numpy(float)
    cov_mean, cov_std = raw.mean(0), raw.std(0)
    cov = (raw - cov_mean) / cov_std
    ell_params, _, _ = sb.ell_prior_params(xy)
    return dict(df=df, loc=loc, xy=xy, xy_center=xy_center, cov=cov, cov_mean=cov_mean, cov_std=cov_std,
                is_bg=(loc["stratum"] == "background").to_numpy(), is_comp=(loc["sample_type"] == "composite").to_numpy(),
                ell_params=ell_params)


def ajustar(metal, variante):
    ctx = contexto(variante)
    loc = ctx["loc"]
    keep = ~loc.index.isin(HPA) if variante == "sin5" else np.ones(len(loc), bool)
    g = ctx["df"][ctx["df"].analyte == metal].set_index("location_id").loc[loc.index]
    value, cens = g["value"].to_numpy(float), g["censored"].to_numpy(bool)
    resolution = float(g["resolution"].iloc[0])
    rep = g["reported_limit"].iloc[0]
    lod = float(rep) if np.isfinite(rep) else np.nan
    nc = FITS / f"{metal}_{variante}.nc"
    t0 = time.time()
    if nc.exists():
        idata, secs = az.from_netcdf(nc), np.nan
    else:
        model = sb.build_censored_gp(
            ctx["xy"][keep], ctx["cov"][keep], np.where(cens[keep], np.nan, value[keep]), cens[keep], resolution, lod,
            ell_params=ctx["ell_params"], is_background=ctx["is_bg"][keep], is_composite=ctx["is_comp"][keep],
            anisotropic=True, limit_as_parameter=(metal != "Cd"), min_detected=float(np.nanmin(value)), y_bar=None)
        idata = sb.fit_model(model, seed=SEED, **KW[metal])
        idata.to_netcdf(nc)
        secs = time.time() - t0
    return ctx, idata, keep, secs


def mapa(metal, ctx, idata, keep):
    """Prediccion en la grilla oficial (7381 celdas) con las covariables de la variante; solo cambia el entrenamiento."""
    loc_oficial = f2f4.shared_setup()[2]
    workings = pd.read_csv(PROJ / "data" / "final" / "mine_workings.csv")
    f2f4.ECA_AGRI, f2f4.ECA_RESID, f2f4.N_MAP_SAMPLES = ECA[metal][0], ECA[metal][1], 4000
    r = f2f4.predict_at_resolution(idata, ctx["xy"][keep], loc_oficial, workings, ctx["cov_mean"], ctx["cov_std"],
                                   ctx["xy_center"], 50.0)
    oficial = np.load(PROJ / "outputs" / "posterior_maps.npz")
    assert r["n_cells"] == 7381 and np.allclose(r["grid_e"], oficial["easting"]) and np.allclose(r["grid_n"], oficial["northing"])
    return r


def fila(metal, variante, ctx, idata, keep, r, secs):
    d = sb.diagnose(idata)
    q = f2f4.three_quantities_row(50, r)
    p = idata.posterior
    mean = lambda nm: p[nm].mean(("chain", "draw")).values if nm in p else None  # noqa: E731
    b, ell = mean("beta"), mean("ell")
    out = {"metal": metal, "variante": variante, "n": int(keep.sum()), "n_censurados": int(
        ctx["df"][ctx["df"].analyte == metal].set_index("location_id").loc[ctx["loc"].index]["censored"].to_numpy()[keep].sum()),
        "rhat_max": d["rhat_max"], "ess_bulk_min": d["ess_bulk_min"], "ess_tail_min": d["ess_tail_min"],
        "divergencias": d["divergences"], "segundos_ajuste": secs,
        "ell_prior_alpha": ctx["ell_params"]["alpha"], "ell_prior_beta": ctx["ell_params"]["beta"],
        "beta0": float(mean("beta0")), "eta": float(mean("eta")), "sigma_n": float(mean("sigma_n")),
        "b_background": float(mean("b_background")) if mean("b_background") is not None else np.nan,
        "ell_E_km": float(ell[0]), "ell_N_km": float(ell[1])}
    for i, nm in enumerate(COVARS):
        out[f"beta_{nm}"] = float(b[i])
    out.update({"pct_P_gt_0.5_agricola": q["pct_domain_agri_gt_0.5"], "pct_P_gt_0.5_residencial": q["pct_domain_resid_gt_0.5"],
                "area_mediana_agri_pct": q["area_frac_agri_median_pct"], "area_ic95_bajo_pct": q["area_frac_agri_ci95_lo_pct"],
                "area_ic95_alto_pct": q["area_frac_agri_ci95_hi_pct"]})
    arch = ARCHIVADO[metal]
    z = np.load(PROJ / "outputs" / arch[0])
    pa = z[arch[1]]
    out["pct_P_gt_0.5_agricola_archivado"] = 100 * float((pa > 0.5).mean())
    if arch[2]:
        out["pct_P_gt_0.5_residencial_archivado"] = 100 * float((z[arch[2]] > 0.5).mean())
    out["max_abs_dif_p_agri_vs_archivado"] = float(np.abs(r["p_agri"] - pa).max())
    idata_arch = az.from_netcdf(PROJ / "outputs" / "idata" / IDATA_ARCH[metal])
    out["beta0_archivado"] = float(idata_arch.posterior["beta0"].mean())
    return out


def tabla():
    fs = sorted(OUTD.glob("ajuste_*.csv"))
    t = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    orden = {"control114": 0, "n115": 1, "sin5": 2}
    t = t.sort_values(["metal", "variante"], key=lambda s: s.map(orden) if s.name == "variante" else s)
    t.to_csv(OUTD / "T1_comparativa_n115.csv", index=False)
    cols = ["metal", "variante", "n", "pct_P_gt_0.5_agricola", "pct_P_gt_0.5_residencial", "area_mediana_agri_pct",
            "area_ic95_bajo_pct", "area_ic95_alto_pct", "rhat_max", "divergencias"]
    print(t[cols].round(2).to_string(index=False))
    print(t[["metal", "variante", "pct_P_gt_0.5_agricola_archivado", "max_abs_dif_p_agri_vs_archivado", "beta0", "beta0_archivado"]].round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "tabla":
        tabla()
        sys.exit(0)
    metal, variante = sys.argv[1], sys.argv[2]
    assert metal in ECA and variante in ("control114", "n115", "sin5") and (variante != "sin5" or metal == "Cd")
    ctx, idata, keep, secs = ajustar(metal, variante)
    r = mapa(metal, ctx, idata, keep)
    np.savez_compressed(FITS / f"{metal}_{variante}_mapa.npz", p_agri=r["p_agri"], p_resid=r["p_resid"], median=r["median"], sd_y=r["sd_y"])
    f = fila(metal, variante, ctx, idata, keep, r, secs)
    pd.DataFrame([f]).to_csv(OUTD / f"ajuste_{metal}_{variante}.csv", index=False)
    print(pd.Series(f).to_string())
