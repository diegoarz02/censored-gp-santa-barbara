"""V17 T4 -- auditoria de los bloques de validacion cruzada y del enmascaramiento, y busqueda de fuga de informacion.

Todo se calcula desde los datos, el codigo y las salidas ya guardadas. No se reajusta nada.
Salidas en outputs/v17_auditoria/: T4_bloques_tamanos.csv, T4_fuga_covariables.csv, T4_fuga_prior_ell.csv, T4_fuga_otros.csv,
T4_contribucion_cv_cd.csv, T4_contribucion_enmascaramiento_80.csv, T4_bloques_coordenadas.csv, T4_log.txt
"""
import subprocess
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks" / "_src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import cv_cd_LD as cvld  # noqa: E402
import masking_worker as mw  # noqa: E402

PROJ = Path(__file__).resolve().parent.parent
OUTD = PROJ / "outputs" / "v17_auditoria"
OUTD.mkdir(parents=True, exist_ok=True)
log = []


def say(s=""):
    print(s)
    log.append(s)


def main():
    ctx = mw._context()
    sb = ctx["sb"]
    xy, cov, loc, df = ctx["xy"], ctx["cov"], ctx["loc"], ctx["df"]
    n = len(xy)

    # ------------------------------------------------------------------ 1-3. bloques
    say("== 1. Bloques de k-medias (k=5, n_init=20, semilla 20260906) ==")
    labels = sb.spatial_blocks(xy, k=5, seed=20260906)
    sizes = np.bincount(labels)
    say(f"tamanos por bloque (etiquetas 0-4): {sizes.tolist()} | esperado 26, 36, 12, 33, 7 -> {'coincide' if sizes.tolist() == [26, 36, 12, 33, 7] else 'NO coincide'}")
    # las mismas particiones por los otros caminos de codigo
    xy_nb = np.c_[loc["easting"].to_numpy(float), loc["northing"].to_numpy(float)] / 1000.0
    xy_nb = xy_nb - xy_nb.mean(0)
    same_xy = bool(np.allclose(xy_nb, xy))
    cvctx = cvld.build_context()
    same_cv = bool(np.allclose(cvctx["xy"], xy)) and cvld.SEED0 == 20260906
    lab_nb = sb.spatial_blocks(xy_nb, k=5, seed=20260906)
    lab_cv = sb.spatial_blocks(cvctx["xy"], k=cvld.K_BLOCKS, seed=cvld.SEED0)
    say(f"xy de nb02 (nb02_e_cv.py: XY, SEED 20260906) = xy del contexto del enmascaramiento: {same_xy}; "
        f"xy y semilla de cv_cd_LD.py = los mismos: {same_cv}")
    say(f"etiquetas identicas por los tres caminos (masking_worker/worker_v4, nb02_e_cv, cv_cd_LD): {bool((lab_nb == labels).all() and (lab_cv == labels).all())}")
    # tamanos vistos por las salidas guardadas
    h6 = pd.read_csv(PROJ / "figuras" / "TABLE_H6_MAIN_con_kriging.csv")
    nt_h6 = h6.groupby("block")["n_test"].agg(lambda s: sorted(set(s))).to_dict()
    cvr = pd.read_csv(PROJ / "outputs" / "cv_real_data.csv")
    nt_cv = cvr.groupby("block")["n_test"].agg(lambda s: sorted(set(s))).to_dict()
    say(f"n_test por bloque en TABLE_H6_MAIN_con_kriging.csv (enmascaramiento): {nt_h6}")
    say(f"n_test por bloque en outputs/cv_real_data.csv (validacion cruzada): {nt_cv}")
    ok_sizes = all(nt_h6[b] == [int(sizes[b])] for b in range(5)) and all(nt_cv[b] == [int(sizes[b])] for b in range(5))
    say(f"los n_test guardados coinciden con los tamanos reproducidos: {ok_sizes}")
    mem = pd.Series(labels, index=loc.index)
    say(f"cada punto en un unico bloque: {len(mem)} ubicaciones, {mem.index.is_unique and mem.isin(range(5)).all() and int(sizes.sum()) == n} "
        f"(suma de tamanos {int(sizes.sum())} = n {n}; ids unicos {mem.index.is_unique})")
    bsum = []
    for b in range(5):
        m = labels == b
        bsum.append({"bloque": b, "n": int(m.sum()), "n_fondo_compuestas": int(ctx["is_bg"][m].sum()),
                     "este_km_min": float(loc.loc[m, "easting"].min() / 1000), "este_km_max": float(loc.loc[m, "easting"].max() / 1000),
                     "norte_km_min": float(loc.loc[m, "northing"].min() / 1000), "norte_km_max": float(loc.loc[m, "northing"].max() / 1000),
                     "n_cd_detectados": int((~df[(df.analyte == "Cd")].set_index("location_id").loc[loc.index, "censored"].to_numpy(bool)[m]).sum())})
    pd.DataFrame(bsum).to_csv(OUTD / "T4_bloques_tamanos.csv", index=False)
    say(pd.DataFrame(bsum).round(2).to_string(index=False))
    out = loc[["easting", "northing"]].copy()
    out["bloque"] = labels
    out["fondo_compuesta"] = ctx["is_bg"]
    out.to_csv(OUTD / "T4_bloques_coordenadas.csv")

    # ------------------------------------------------------------------ 4. fuga de informacion
    say("\n== 4a. Estandarizacion de covariables (ctx['cov'] se estandariza con los 114 puntos, incluidos los de prueba) ==")
    COV = ["elev_oefa", "slope_deg", "log_dist_dump", "log_dist_city"]
    raw = loc.assign(log_dist_dump=np.log(loc["dist_waste_dump_m"].clip(lower=1.0)),
                     log_dist_city=np.log(loc["dist_city_m"]))[COV].to_numpy(float)
    gm, gs = raw.mean(0), raw.std(0)
    rows = []
    for b in range(5):
        tr = labels != b
        tm, ts = raw[tr].mean(0), raw[tr].std(0)
        for j, c in enumerate(COV):
            rows.append({"bloque_de_prueba": b, "covariable": c, "media_global": gm[j], "media_sin_prueba": tm[j],
                         "dif_media_en_sd_global": (tm[j] - gm[j]) / gs[j], "sd_global": gs[j], "sd_sin_prueba": ts[j],
                         "razon_sd": ts[j] / gs[j]})
    cf = pd.DataFrame(rows)
    cf.to_csv(OUTD / "T4_fuga_covariables.csv", index=False)
    say(cf.round(4).to_string(index=False))
    say(f"maximo |dif. de media| = {cf.dif_media_en_sd_global.abs().max():.3f} sd globales (bloque {int(cf.loc[cf.dif_media_en_sd_global.abs().idxmax(), 'bloque_de_prueba'])}, "
        f"{cf.loc[cf.dif_media_en_sd_global.abs().idxmax(), 'covariable']}); razon de sd entre {cf.razon_sd.min():.3f} y {cf.razon_sd.max():.3f}")

    say("\n== 4b. Prior de la escala de longitud ell (ell_prior_params usa las distancias de los 114 puntos) ==")
    rows = []
    a0, lo0, hi0 = None, None, None
    p0, lo0, hi0 = sb.ell_prior_params(xy)
    rows.append({"bloque_de_prueba": "ninguno (todos)", "alpha": p0["alpha"], "beta": p0["beta"], "limite_inferior_km": lo0, "limite_superior_km": hi0,
                 "mediana_prior_ell_km": float(p0["beta"] / (p0["alpha"] - 1 / 3))})
    for b in range(5):
        tr = labels != b
        p, lo, hi = sb.ell_prior_params(xy[tr])
        rows.append({"bloque_de_prueba": b, "alpha": p["alpha"], "beta": p["beta"], "limite_inferior_km": lo, "limite_superior_km": hi,
                     "mediana_prior_ell_km": float(p["beta"] / (p["alpha"] - 1 / 3))})
    ell = pd.DataFrame(rows)
    ell.to_csv(OUTD / "T4_fuga_prior_ell.csv", index=False)
    say(ell.round(4).to_string(index=False))
    say("(mediana aproximada de una InverseGamma = beta/(alpha-1/3); solo para comparar magnitudes). Se usan solo COORDENADAS de los puntos de prueba, nunca sus respuestas.")

    say("\n== 4c. Otros usos de datos de prueba ==")
    other = []
    g = df[df.analyte == "Cd"].set_index("location_id").loc[loc.index]
    val, cens = g["value"].to_numpy(float), g["censored"].to_numpy(bool)
    det_all = np.log(val[~cens])
    for b in range(5):
        tr = labels != b
        dtr = np.log(val[tr & ~cens])
        other.append({"item": "centro del prior de beta0 (y_bar, Cd)", "bloque_de_prueba": b, "valor_global": float(det_all.mean()),
                      "valor_sin_prueba": float(dtr.mean()), "diferencia": float(dtr.mean() - det_all.mean()),
                      "ocurre_en": "NO: build_censored_gp recibe solo los valores de entrenamiento (cv_cd_LD.py, worker_v4.py, masking_worker.py)"})
        mn_tr = float(np.nanmin(val[tr])) if np.isfinite(val[tr]).any() else float("nan")
        other.append({"item": "min_detected (cota de la razon limit_ratio), Cd", "bloque_de_prueba": b, "valor_global": float(np.nanmin(val)),
                      "valor_sin_prueba": mn_tr, "diferencia": mn_tr - float(np.nanmin(val)),
                      "ocurre_en": "SI en masking_worker.run_cv_fold con 'censored GP' (limit_as_parameter=True, min_det sobre los 114); NO en cv_cd_LD.py (L=LD fijo)"})
    mu = pd.read_csv(PROJ / "outputs" / "springer_r1" / "umbral_fuga.csv")
    tot = mu[["n_test", "n_test_cambia_estado"]].sum()
    other.append({"item": "umbral de censura del enmascaramiento (cuantil de los 114 valores)", "bloque_de_prueba": "todos",
                  "valor_global": float(tot["n_test"]), "valor_sin_prueba": float(tot["n_test_cambia_estado"]),
                  "diferencia": float(100 * tot["n_test_cambia_estado"] / tot["n_test"]),
                  "ocurre_en": "SI en worker_v4.run_deep (limit = np.quantile(value, level) antes de separar entrenamiento y prueba); columnas: puntos de prueba, los que cambian de estado, % (outputs/springer_r1/umbral_fuga.csv)"})
    oth = pd.DataFrame(other)
    oth.to_csv(OUTD / "T4_fuga_otros.csv", index=False)
    say(oth.round(4).to_string(index=False))
    h = [subprocess.check_output([sys.executable, "-c", 'print(hash("Cd") % 100)']).decode().strip() for _ in range(3)]
    say(f"\nSemillas por hash(): worker_v4.py:128 usa 13*(hash(metal)%1000) y cv_cd_LD.py:110 / masking_worker.py usan 7*(hash(metal)%100). hash() de un str cambia en cada proceso "
        f"(PYTHONHASHSEED no esta fijada en el repo): hash('Cd')%100 en tres procesos = {h}. Los resultados ya guardados no cambian, pero reejecutar esos ajustes usaria otras semillas.")

    # ------------------------------------------------------------------ 5. contribucion de cada bloque
    say("\n== 5a. Validacion cruzada del Cd (L=LD): contribucion de cada bloque (desde outputs/cv_cd_LD/*.npz, sin reajustar) ==")
    rows = []
    for b in range(5):
        z = np.load(PROJ / "outputs" / "cv_cd_LD" / f"Cd_b{b}_LD.npz")
        te = labels == b
        sc = cvld.score_fold(z["samples"], cvctx["value"], cvctx["censored"], te, cvctx["lod"])
        sc["block"] = b
        rows.append(sc)
    f = pd.DataFrame(rows)
    nd, nt = f["n_detected"].to_numpy(float), f["n_test"].to_numpy(float)

    def pooled(mask):
        w, wt = nd * mask, nt * mask
        return {"rmse_det": float(np.sqrt(np.sum(w * f["rmse_det"] ** 2) / w.sum())), "picp95_det": float(np.sum(w * f["picp95_det"]) / w.sum()),
                "joint_log_score": float(np.sum(wt * f["joint_log_score"]) / wt.sum())}
    full = pooled(np.ones(5))
    pub = pd.read_csv(PROJ / "figuras" / "TABLE_CV_Cd_LD.csv").iloc[0]
    say(f"agregado reproducido: RMSE {full['rmse_det']:.4f}, PICP95 {full['picp95_det']:.4f}, log-score {full['joint_log_score']:.4f} | publicado en TABLE_CV_Cd_LD.csv: "
        f"{pub.rmse_det:.4f}, {pub.picp95_det:.4f}, {pub.joint_log_score:.4f}")
    contrib = []
    se_tot = float(np.sum(nd * f["rmse_det"] ** 2))
    for b in range(5):
        m = np.ones(5)
        m[b] = 0
        lo = pooled(m)
        contrib.append({"bloque": b, "n_prueba": int(nt[b]), "n_detectados": int(nd[b]), "rmse_det": f.loc[b, "rmse_det"], "picp95_det": f.loc[b, "picp95_det"],
                        "joint_log_score": f.loc[b, "joint_log_score"], "pct_del_error_cuadratico_total": 100 * nd[b] * f.loc[b, "rmse_det"] ** 2 / se_tot,
                        "pct_de_las_detecciones": 100 * nd[b] / nd.sum(),
                        "rmse_sin_este_bloque": lo["rmse_det"], "picp95_sin_este_bloque": lo["picp95_det"], "log_score_sin_este_bloque": lo["joint_log_score"]})
    cc = pd.DataFrame(contrib)
    cc.to_csv(OUTD / "T4_contribucion_cv_cd.csv", index=False)
    say(cc.round(4).to_string(index=False))

    say("\n== 5b. Enmascaramiento al 80 % (modelo censurado; PICP95 por bloque, promedio de las 2 replicas de cada bloque) ==")
    rows = []
    cen = h6[(h6.model == "censored GP") & (h6.level == 0.8)]
    for metal in ["As", "Hg", "Pb"]:
        c = cen[cen.metal == metal]
        by = c.groupby("block").agg(n_test=("n_test", "first"), n_test_censored=("n_test_censored", "first"), picp95=("picp95", "mean"),
                                    rhat_max=("rhat_max", "max"), n_rep=("replicate", "count"))
        tot_n = by["n_test"].sum()
        pooled_all = float((by["picp95"] * by["n_test"]).sum() / tot_n)
        for b, r in by.iterrows():
            rest = by.drop(index=b)
            rows.append({"metal": metal, "bloque": int(b), "n_prueba": int(r.n_test), "n_prueba_censurados": int(r.n_test_censored), "replicas": int(r.n_rep),
                         "picp95_media": r.picp95, "picp95_agregado_ponderado": pooled_all,
                         "picp95_agregado_sin_este_bloque": float((rest["picp95"] * rest["n_test"]).sum() / rest["n_test"].sum()),
                         "media_simple_de_bloques": float(by["picp95"].mean()), "pct_de_los_puntos_de_prueba": 100 * r.n_test / tot_n})
    mm = pd.DataFrame(rows)
    mm.to_csv(OUTD / "T4_contribucion_enmascaramiento_80.csv", index=False)
    say(mm.round(4).to_string(index=False))
    (OUTD / "T4_log.txt").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    main()
