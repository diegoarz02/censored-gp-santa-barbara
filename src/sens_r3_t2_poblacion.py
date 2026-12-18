"""T2. Poblacion objetivo: los 4 puntos 'unlabelled' y la definicion del dominio.

    python src/sens_r3_t2_poblacion.py doc       # ficha de los 4 puntos (sin MCMC)
    python src/sens_r3_t2_poblacion.py dominio   # P>0.5 por dominio con los mapas ya guardados (sin MCMC)
    python src/sens_r3_t2_poblacion.py cd        # Cd L=LD sin los 4 puntos (2 ajustes)
    python src/sens_r3_t2_poblacion.py hg        # Hg reforzado sin los 4 puntos (1 ajuste)
    python src/sens_r3_t2_poblacion.py atribucion # Cd sin L072, y sin L011 y L012 (2 ajustes)

Los reajustes usan el prior, el protocolo, la semilla y la grilla del analisis principal. La
estandarizacion de covariables y el prior de ell se mantienen como se calcularon con los 114, para que
el prior sea el mismo. Salidas en outputs/sens_r3/.
"""
import sys
import time

import numpy as np
import pandas as pd

from sens_r3_common import OUTD, PROJ, mw

import arviz as az  # noqa: E402
import flip_ld_cd_f2_f4 as f2f4  # noqa: E402

PUNTOS = ["L011", "L012", "L071", "L072"]
SEED = 20260906
EXTRAPOLACION_M = 1545.0
FITS = OUTD / "t2_fits"


def doc():
    ctx = mw._context()
    df, loc = ctx["df"], ctx["loc"]
    s = df[df.location_id.isin(PUNTOS)]
    cols = ["point_name", "easting", "northing", "lon", "lat", "stratum", "sample_type", "sector", "description",
            "date", "coord_flag", "dist_waste_dump_m", "dist_adit_m"]
    t = s.drop_duplicates("location_id").set_index("location_id")[cols].copy()
    for a in ["Cd", "Hg", "As", "Pb", "Ba"]:
        g = s[s.analyte == a].set_index("location_id")
        t[f"{a}_mg_kg"] = g["value"]
        t[f"{a}_censurado"] = g["censored"]
    t.to_csv(OUTD / "T2_cuatro_puntos.csv")
    print(t.T.to_string())
    cd = df[df.analyte == "Cd"]
    det = cd[~cd.censored]
    resto = det[~det.location_id.isin(PUNTOS)]
    print(f"\nCd detectados: {len(det)} de 114; entre los 4 puntos: {int((~cd[cd.location_id.isin(PUNTOS)].censored).sum())}")
    print(f"media de ln Cd detectado: {np.log(det.value).mean():.3f} (114) vs {np.log(resto.value).mean():.3f} (sin los 4)")
    n1 = loc.loc[PUNTOS, "northing"]
    print("norte UTM de los puntos:", n1.round().to_dict())


def grid_and_sets():
    """Grilla oficial (construida con los 114) y mascaras de dominio."""
    from scipy.spatial import Delaunay
    z = np.load(PROJ / "outputs" / "posterior_maps.npz")
    G = np.c_[z["easting"], z["northing"]]
    loc = mw._context()["loc"]
    XY = loc[["easting", "northing"]].to_numpy(float)
    d = np.sqrt(((G[:, None] - XY[None]) ** 2).sum(-1)).min(1)
    hull = Delaunay(XY).find_simplex(G) >= 0
    return G, {"grilla completa": np.ones(len(G), bool), "sin extrapolacion (<=1545 m)": d <= EXTRAPOLACION_M,
               "casco convexo de los 114": hull}


def dominio():
    G, sets = grid_and_sets()
    pm_ = np.load(PROJ / "outputs" / "posterior_maps.npz")
    hg = np.load(PROJ / "outputs" / "springer_r2" / "posterior_maps_Hg_refuerzo.npz")
    cd = np.load(PROJ / "outputs" / "flip_ld_cd" / "maps_50m.npz")
    assert np.allclose(np.c_[cd["grid_e"], cd["grid_n"]], G) and np.allclose(np.c_[hg["easting"], hg["northing"]], G)
    mapas = [("Hg", "agricola", hg["Hg_p_agri"]), ("Pb", "agricola", pm_["Pb_p_agri"]), ("As", "agricola", pm_["As_p_agri"]),
             ("Cd", "agricola", cd["p_agri"]), ("Ba", "agricola", pm_["Ba_p_agri"]), ("Cd", "residencial", cd["p_resid"])]
    rows = []
    for metal, uso, p in mapas:
        for nombre, m in sets.items():
            rows.append({"metal": metal, "uso": uso, "dominio": nombre, "celdas": int(m.sum()),
                         "pct_P_gt_0.5": 100 * (p[m] > 0.5).mean(), "pct_P_gt_0.8": 100 * (p[m] > 0.8).mean(),
                         "pct_P_gt_0.95": 100 * (p[m] > 0.95).mean(), "area_esperada_pct": 100 * p[m].mean()})
    t = pd.DataFrame(rows)
    t.to_csv(OUTD / "T2_sensibilidad_dominio.csv", index=False)
    print(t.round(2).to_string(index=False))


def fit_sin(metal, etiqueta, y_bar, kw, puntos=PUNTOS):
    """Ajuste principal de `metal` sin los 4 puntos y su prediccion en la grilla oficial."""
    FITS.mkdir(parents=True, exist_ok=True)
    nc = FITS / f"{metal}_sin{len(puntos)}_{etiqueta}.nc"
    ctx = mw._context()
    sb, loc = ctx["sb"], ctx["loc"]
    keep = ~loc.index.isin(puntos)
    assert keep.sum() == len(loc) - len(puntos)
    g = ctx["df"][ctx["df"].analyte == metal].set_index("location_id").loc[loc.index]
    value, cens = g["value"].to_numpy(float), g["censored"].to_numpy(bool)
    resolution = float(g["resolution"].iloc[0])
    rep = g["reported_limit"].iloc[0]
    lod = float(rep) if np.isfinite(rep) else np.nan
    t0 = time.time()
    if nc.exists():
        idata = az.from_netcdf(nc)
        secs = np.nan
    else:
        model = sb.build_censored_gp(
            ctx["xy"][keep], ctx["cov"][keep], np.where(cens[keep], np.nan, value[keep]), cens[keep], resolution,
            lod, ell_params=ctx["ell_params"], is_background=ctx["is_bg"][keep], is_composite=ctx["is_comp"][keep],
            anisotropic=True, limit_as_parameter=(metal != "Cd"), min_detected=float(np.nanmin(value)), y_bar=y_bar)
        idata = sb.fit_model(model, seed=SEED, **kw)
        idata.to_netcdf(nc)
        secs = time.time() - t0
    return idata, keep, secs


def mapa(idata, keep, eca_agri, eca_resid):
    df, workings, loc, xy, cov_mean, cov_std, xy_center = f2f4.shared_setup()
    f2f4.ECA_AGRI, f2f4.ECA_RESID, f2f4.N_MAP_SAMPLES = eca_agri, eca_resid, 4000
    sb = mw._context()["sb"]
    original = sb.predict_field

    def solo_entrenamiento(idata_, xy_tr, *a, **k):     # la grilla sigue siendo la de los 114
        return original(idata_, xy_tr[keep], *a, **k)

    f2f4.sb.predict_field = solo_entrenamiento
    try:
        r = f2f4.predict_at_resolution(idata, xy, loc, workings, cov_mean, cov_std, xy_center, 50.0)
    finally:
        f2f4.sb.predict_field = original
    assert r["n_cells"] == 7381
    return r


def fila(metal, etiqueta, idata, r, secs, n):
    sb = mw._context()["sb"]
    d = sb.diagnose(idata)
    q = f2f4.three_quantities_row(50, r)
    _, sets = grid_and_sets()
    out = {"metal": metal, "especificacion": etiqueta, "n": n, "rhat_max": d["rhat_max"], "ess_bulk_min": d["ess_bulk_min"],
           "ess_tail_min": d["ess_tail_min"], "divergencias": d["divergences"], "segundos_ajuste": secs,
           "beta0_media": float(idata.posterior["beta0"].mean()), "sigma_f_media": float(idata.posterior["eta"].mean()),
           "sigma_n_media": float(idata.posterior["sigma_n"].mean()),
           "pct_P_gt_0.5_agricola": q["pct_domain_agri_gt_0.5"], "pct_P_gt_0.5_residencial": q["pct_domain_resid_gt_0.5"],
           "area_mediana_agri_pct": q["area_frac_agri_median_pct"], "area_ic95_bajo_pct": q["area_frac_agri_ci95_lo_pct"],
           "area_ic95_alto_pct": q["area_frac_agri_ci95_hi_pct"]}
    for nombre, m in sets.items():
        out[f"pct_P_gt_0.5 ({nombre})"] = 100 * (r["p_agri"][m] > 0.5).mean()
    return out


def guardar(rows, nombre):
    t = pd.DataFrame(rows)
    t.to_csv(OUTD / nombre, index=False)
    print(t.T.to_string())


def cd():
    kw = dict(draws=1000, tune=1500, chains=4, target_accept=0.99, cores=4)
    base = mw._context()["df"]
    det = base[(base.analyte == "Cd") & (~base.censored)]
    principal = float(np.log(det.value).mean())
    rows = []
    for etiqueta, y_bar, texto in [("regla", None, "sin los 4; beta0 con la misma regla (media de las 19 detecciones)"),
                                   ("centro_fijo", principal, "sin los 4; beta0 centrado como en el ajuste principal")]:
        idata, keep, secs = fit_sin("Cd", etiqueta, y_bar, kw)
        r = mapa(idata, keep, 1.4, 10.0)
        rows.append(fila("Cd", texto, idata, r, secs, int(keep.sum())))
        np.savez_compressed(FITS / f"Cd_sin4_{etiqueta}_mapa.npz", p_agri=r["p_agri"], p_resid=r["p_resid"])
    guardar(rows, "T2_sin_puntos_Cd.csv")


def atribucion():
    """Que puntos explican el cambio: el de coordenada repetida (L072) o los dos del noroeste (L011, L012)."""
    kw = dict(draws=1000, tune=1500, chains=4, target_accept=0.99, cores=4)
    rows = []
    for etiqueta, puntos in [("L072", ["L072"]), ("L011_L012", ["L011", "L012"])]:
        idata, keep, secs = fit_sin("Cd", etiqueta, None, kw, puntos)
        r = mapa(idata, keep, 1.4, 10.0)
        np.savez_compressed(FITS / f"Cd_sin_{etiqueta}_mapa.npz", p_agri=r["p_agri"], p_resid=r["p_resid"])
        f = fila("Cd", f"sin {' y '.join(puntos)}; beta0 con la misma regla", idata, r, secs, int(keep.sum()))
        x = idata.posterior
        f["beta_log_dist_dump_media"] = float(x["beta"].mean(("chain", "draw")).values[2])
        f["ell_E_media_km"] = float(x["ell"].mean(("chain", "draw")).values[0])
        rows.append(f)
        guardar(rows, "T2_atribucion_Cd.csv")


def hg():
    kw = dict(draws=2000, tune=3000, chains=4, target_accept=0.999, cores=4)
    idata, keep, secs = fit_sin("Hg", "reforzado", None, kw)
    r = mapa(idata, keep, 6.6, 6.6)
    np.savez_compressed(FITS / "Hg_sin4_mapa.npz", p_agri=r["p_agri"])
    guardar([fila("Hg", "sin los 4; protocolo reforzado", idata, r, secs, int(keep.sum()))], "T2_sin_puntos_Hg.csv")


if __name__ == "__main__":
    {"doc": doc, "dominio": dominio, "cd": cd, "hg": hg, "atribucion": atribucion}[sys.argv[1]]()
