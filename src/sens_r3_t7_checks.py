"""T7. Verificaciones de texto que requieren mirar codigo y archivos guardados (sin MCMC).

    python src/sens_r3_t7_checks.py sbc | l2 | beta0 | mapas

sbc    recalcula las pruebas chi2 de outputs/c1_sbc/
l2     ajustes del GP con L/2 con R-hat>1.05 o divergencias, y R-hat por parametro donde hay idata
beta0  reconstruye cada modelo con el centro declarado del prior de beta0 y comprueba que reproduce la
       log-densidad guardada por el muestreador; recalcula las cifras de excedencia desde los .nc
mapas  dominio y mascara usados para los porcentajes de area
Salidas en outputs/sens_r3/T7_*.
"""
import json
import sys

import numpy as np
import pandas as pd

from sens_r3_common import OUTD, PROJ, mw

import arviz as az  # noqa: E402


def sbc():
    from scipy import stats
    reps = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((PROJ / "outputs" / "c1_sbc").glob("rep_*.json"))]
    ok = [r for r in reps if r.get("ok")]
    rows = []
    for p in ["eta", "ell_0", "ell_1", "sigma_n", "beta0"]:
        obs, _ = np.histogram([r["ranks"][p] for r in ok], bins=np.linspace(0, ok[0]["n_draws_total"], 11))
        c = stats.chisquare(obs)
        rows.append({"parametro": p, "replicas": len(ok), "chi2": c.statistic, "p": c.pvalue, "conteos": " ".join(map(str, obs))})
    t = pd.DataFrame(rows)
    t.to_csv(OUTD / "T7_sbc.csv", index=False)
    print(t.round(3).to_string(index=False))
    print("divergencias totales", sum(r["divergences"] for r in ok), "| R-hat max", round(max(r["rhat_max"] for r in ok), 3),
          "| replicas con R-hat>1.01:", sum(r["rhat_max"] > 1.01 for r in ok), "| >1.05:", sum(r["rhat_max"] > 1.05 for r in ok))


def l2():
    d = pd.DataFrame([json.loads(p.read_text(encoding="utf-8")) for p in (PROJ / "outputs" / "h6_deep").glob("*_sub.json")])
    malos = d[(d.rhat_max > 1.05) | (d.divergences > 0)]
    malos = malos.assign(frac_empatada_en_L2=lambda x: np.nan)
    for i, r in malos.iterrows():
        ctx = mw._context()
        g = ctx["df"][ctx["df"].analyte == r.metal].set_index("location_id").loc[ctx["loc"].index]
        v = g["value"].to_numpy(float)
        train = ctx["sb"].spatial_blocks(ctx["xy"], k=5, seed=20260906) != r.block
        malos.loc[i, "frac_empatada_en_L2"] = (v[train] < np.quantile(v, r.level)).mean()
    cols = ["metal", "level", "replicate", "block", "rhat_max", "ess_bulk_min", "divergences", "frac_empatada_en_L2"]
    malos[cols].sort_values(["level", "metal", "replicate"]).to_csv(OUTD / "T7_l2_ajustes_problematicos.csv", index=False)
    print(f"GP L/2: {len(d)} ajustes, {len(malos)} con R-hat>1.05 o divergencias ({int((malos.rhat_max > 1.05).sum())} por R-hat, "
          f"{int((malos.divergences > 0).sum())} con divergencias), {int(d.divergences.sum())} divergencias, R-hat max {d.rhat_max.max():.2f}, "
          f"fraccion empatada {malos.frac_empatada_en_L2.min():.2f}-{malos.frac_empatada_en_L2.max():.2f}")
    print(malos.level.value_counts().sort_index().to_dict())
    print("Los JSON solo guardan rhat_max; claves:", sorted(d.columns.tolist()))
    rows = []
    for nc in sorted((PROJ / "outputs" / "a2_stress_test").glob("*.nc")):
        i = az.from_netcdf(nc)
        nombres = [v for v in ["beta0", "beta", "b_background", "ell", "sigma_tot", "rho", "eta", "sigma_n", "log_tau", "f", "mu"] if v in i.posterior]
        rh = az.rhat(i, var_names=nombres)
        for v in nombres:
            rows.append({"archivo": nc.stem, "parametro": v, "rhat_max": float(np.max(rh[v].values))})
    t = pd.DataFrame(rows).pivot(index="parametro", columns="archivo", values="rhat_max")
    t.to_csv(OUTD / "T7_l2_rhat_por_parametro_As80.csv")
    print(t.round(3).to_string())


def beta0():
    import flip_ld_cd_f2_f4 as f2f4
    ctx = mw._context()
    sb = ctx["sb"]
    g = ctx["df"][ctx["df"].analyte == "Cd"].set_index("location_id").loc[ctx["loc"].index]
    value, cens = g["value"].to_numpy(float), g["censored"].to_numpy(bool)
    res, lod = float(g["resolution"].iloc[0]), float(g["reported_limit"].iloc[0])
    lv = np.log(np.where(cens, 1.0, value))
    centros = {"principal": float(lv[~cens].mean()), "a_logLD": float(np.log(lod)),
               "b_mean114": float(np.mean(np.where(cens, np.log(lod), lv))), "c_control": float(lv[~cens].mean())}
    rutas = {"principal": PROJ / "outputs" / "idata" / "flip_LD_Cd.nc"}
    for k in ("a_logLD", "b_mean114", "c_control"):
        rutas[k] = PROJ / "outputs" / "v17_auditoria" / "sens_beta0" / f"Cd_beta0_{k}.nc"

    def modelo(y_bar):
        m = sb.build_censored_gp(ctx["xy"], ctx["cov"], np.where(cens, np.nan, value), cens, res, lod, ell_params=ctx["ell_params"],
                                 is_background=ctx["is_bg"], is_composite=ctx["is_comp"], anisotropic=True,
                                 limit_as_parameter=False, min_detected=float(np.nanmin(value)), y_bar=y_bar)
        return m, m.compile_logp()

    modelos = {k: modelo(v) for k, v in centros.items() if k != "c_control"}
    modelos["c_control"] = modelos["principal"]

    def punto(m, post, c, d):
        out = {}
        for vv in m.value_vars:
            n = vv.name
            if n.endswith("_log__"):
                out[n] = np.log(post[n[:-6]].values[c, d])
            elif n.endswith("_logodds__"):
                x = post[n[:-10]].values[c, d]
                out[n] = np.log(x / (1 - x))
            else:
                out[n] = post[n].values[c, d]
        return out

    rows = []
    muestras = [(c, d) for c in range(4) for d in (0, 333, 666, 999)]
    for k, ruta in rutas.items():
        i = az.from_netcdf(ruta)
        guardado = i.sample_stats["logp"].values
        for otro in ["principal", "a_logLD", "b_mean114"]:
            m, f = modelos[otro]
            dif = np.array([float(f(punto(m, i.posterior, c, d))) - guardado[c, d] for c, d in muestras])
            rows.append({"archivo": ruta.name, "centro_probado": otro, "valor_centro": centros[otro], "max_abs_dif_logp": np.abs(dif).max()})
    t = pd.DataFrame(rows)
    t.to_csv(OUTD / "T7_beta0_logp.csv", index=False)
    print(t.to_string(index=False))

    df, workings, loc, xy, cov_mean, cov_std, xy_center = f2f4.shared_setup()
    cifras = []
    for k, ruta in rutas.items():
        r = f2f4.predict_at_resolution(az.from_netcdf(ruta), xy, loc, workings, cov_mean, cov_std, xy_center, 50.0)
        q = f2f4.three_quantities_row(50, r)
        cifras.append({"especificacion": k, "centro": centros[k], "pct_P_gt_0.5": q["pct_domain_agri_gt_0.5"],
                       "area_mediana_pct": q["area_frac_agri_median_pct"], "ic95_bajo": q["area_frac_agri_ci95_lo_pct"],
                       "ic95_alto": q["area_frac_agri_ci95_hi_pct"],
                       "beta0_media": float(az.from_netcdf(ruta).posterior["beta0"].mean())})
    c = pd.DataFrame(cifras)
    c.to_csv(OUTD / "T7_beta0_cifras_recalculadas.csv", index=False)
    print(c.round(3).to_string(index=False))


def mapas():
    z = np.load(PROJ / "outputs" / "posterior_maps.npz")
    ne, nn = len(np.unique(z["easting"])), len(np.unique(z["northing"]))
    print(f"grilla {ne} x {nn} = {len(z['easting'])} celdas")
    cd = np.load(PROJ / "outputs" / "flip_ld_cd" / "maps_50m.npz")
    print(f"Cd: 100*mean(p_agri>0.5) sobre todas las celdas = {100 * (cd['p_agri'] > 0.5).mean():.2f}")
    pats = ("*uso*", "*land*", "*cobertura*", "*cover*", "*corine*", "*vegetac*")
    hits = sorted({p.relative_to(PROJ).as_posix() for pat in pats for p in (PROJ / "data").rglob(pat)})
    print("archivos de uso/cobertura de suelo en data/:", hits or "ninguno")
    print("capas en data/fase1:", sorted(p.relative_to(PROJ / "data" / "fase1").as_posix() for p in (PROJ / "data" / "fase1").rglob("*")
                                          if p.suffix.lower() in (".tif", ".shp", ".gpkg", ".geojson", ".zip")))


if __name__ == "__main__":
    {"sbc": sbc, "l2": l2, "beta0": beta0, "mapas": mapas}[sys.argv[1]]()
