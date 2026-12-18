"""T3 (y los ajustes de T1 y T2). Umbral de enmascaramiento calculado solo con el entrenamiento.

    python src/sens_r3_t3_umbral.py krig      # kriging L/2, 4 niveles x 10 replicas, instantaneo
    python src/sens_r3_t3_umbral.py mcmc 4    # cola de ajustes MCMC con 4 procesos (reanudable)
    python src/sens_r3_t3_umbral.py tabla     # tablas comparativas

Version reducida por costo: censurado y GP L/2 solo al 80 % (medido: 204 s y 1652 s por ajuste; 60 % + 80 %
no caben en ~4 h). Protocolo y priors de notebooks/_src/worker_v4.py. Salidas en outputs/sens_r3/.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from sens_r3_common import (MODEL_NAMES, N_BLOCKS, OUTD, PROJ, blocks, data, fit_unit, threshold)
from sens_r3_seeds import seed_for

METALS, LEVELS, REPS = ["As", "Hg", "Pb"], [0.2, 0.4, 0.6, 0.8], range(10)


def krig():
    semillas = pd.read_csv(OUTD / "T1_semillas_efectivas.csv")
    semillas = semillas[semillas.experimento == "enmascaramiento (kriging)"].set_index(["metal", "nivel", "replica"])["semilla"]
    lab = blocks()
    rows, cambios = [], []
    for metal in METALS:
        ctx, value, _ = data(metal)
        sb, xy = ctx["sb"], ctx["xy"]
        for level in LEVELS:
            for b in range(N_BLOCKS):                                  # conteo de cambios de estado en prueba
                test = lab == b
                g = value[test] < threshold(value, ~test, level, "global")
                t = value[test] < threshold(value, ~test, level, "train")
                cambios.append({"metal": metal, "level": level, "block": b, "n_test": int(test.sum()),
                                "umbral_global": threshold(value, ~test, level, "global"),
                                "umbral_entrenamiento": threshold(value, ~test, level, "train"),
                                "cambian_de_estado": int((g != t).sum())})
            for rep in REPS:
                b = rep % N_BLOCKS
                test, train = lab == b, lab != b
                seed = int(semillas.loc[(metal, level, rep)])          # la misma semilla del resultado archivado
                for rule in ("global", "train"):
                    limit = threshold(value, train, level, rule)
                    cens = value < limit
                    y_sub = np.log(np.where(cens[train], limit / 2, value[train]))
                    draws, _ = sb.ordinary_kriging(xy[train], y_sub, xy[test], seed=seed)
                    m = sb.metrics(np.log(value[test]), draws, censored=cens[test], log_limit=np.log(limit))
                    rows.append({"metal": metal, "level": level, "replicate": rep, "block": b, "rule": rule, "limit": limit, **m})
    t = pd.DataFrame(rows)
    t.to_csv(OUTD / "T3_kriging_por_replica.csv", index=False)
    c = pd.DataFrame(cambios)
    c.to_csv(OUTD / "T3_cambios_de_estado.csv", index=False)
    arch = pd.DataFrame([json.loads(p.read_text(encoding="utf-8")) for p in (PROJ / "outputs" / "h6_deep").glob("*_krig.json")])
    j = t[t.rule == "global"].merge(arch[["metal", "level", "replicate", "picp95", "width95"]], on=["metal", "level", "replicate"], suffixes=("", "_arch"))
    print(f"control: kriging con umbral global vs archivado, max|dif| picp95={np.abs(j.picp95 - j.picp95_arch).max():.2e}, "
          f"width95={np.abs(j.width95 - j.width95_arch).max():.2e} en {len(j)} celdas")
    print(f"puntos de prueba que cambian de estado: {c.cambian_de_estado.sum()} de {c.n_test.sum()}")
    print(t.groupby(["metal", "level", "rule"]).picp95.mean().unstack().round(3))


def unidades():
    u = []
    for metal in METALS:                                        # T1: semillas nuevas, umbral publicado
        for rep in (0, 1):
            for model in ("cens", "sub"):
                u.append(dict(metal=metal, level=0.8, replicate=rep, block=rep, model=model, rule="global",
                              seed=seed_for(metal, rep, rep, 0.8), tag="t1_fits"))
    for metal in METALS:                                        # T3: umbral del entrenamiento
        for rep in REPS:
            for model in ("cens", "sub"):
                u.append(dict(metal=metal, level=0.8, replicate=rep, block=rep % N_BLOCKS, model=model, rule="train",
                              seed=seed_for(metal, rep % N_BLOCKS, rep, 0.8), tag="t3_fits"))
    return sorted(u, key=lambda x: x["model"] != "cens")        # primero los censurados (rapidos)


def _prioridad_baja():
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def mcmc(n_jobs):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import sens_r3_t2_poblacion as t2
    cola = unidades()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_jobs, initializer=_prioridad_baja) as ex:
        futs = {}
        if not (OUTD / "T2_sin_puntos_Cd.csv").exists():
            futs[ex.submit(t2.cd)] = "T2 Cd"
        if not (OUTD / "T2_sin_puntos_Hg.csv").exists():
            futs[ex.submit(t2.hg)] = "T2 Hg"
        for u in cola:
            futs[ex.submit(fit_unit, u)] = f"{u['tag']} {u['metal']} r{u['replicate']} {u['model']}"
        for i, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
                extra = "" if r is None else f"picp95={r['picp95']:.3f} rhat={r['rhat_max']:.3f} div={r['divergences']} s={r['seconds']:.0f}"
                print(f"{i}/{len(futs)} {futs[f]} {extra} [{(time.time() - t0) / 60:.1f} min]", flush=True)
            except Exception as exc:                            # noqa: BLE001
                print(f"{i}/{len(futs)} {futs[f]} ERROR {exc!r}", flush=True)
    print(f"total {(time.time() - t0) / 60:.1f} min", flush=True)


def tabla():
    from scipy import stats
    lee = lambda pat: pd.DataFrame([json.loads(p.read_text(encoding="utf-8")) for p in pat])   # noqa: E731
    arch = lee((PROJ / "outputs" / "h6_deep").glob("*.json"))
    new = lee((OUTD / "t3_fits").glob("*.json"))
    new["model"] = new["model"].map(MODEL_NAMES)
    kr = pd.read_csv(OUTD / "T3_kriging_por_replica.csv")
    kr = kr[kr.rule == "train"].assign(model=MODEL_NAMES["krig"])
    cols = ["metal", "level", "replicate", "block", "model", "picp95"]
    nuevo = pd.concat([new[cols], kr[cols]])
    a = arch.groupby(["metal", "level", "model"]).picp95.mean().rename("picp95_publicado")
    b = nuevo.groupby(["metal", "level", "model"]).picp95.agg(["mean", "count"]).rename(columns={"mean": "picp95_umbral_entrenamiento", "count": "replicas"})
    t = b.join(a).reset_index()
    t["diferencia"] = t.picp95_umbral_entrenamiento - t.picp95_publicado
    t.to_csv(OUTD / "T3_umbral_entrenamiento.csv", index=False)
    print(t.round(3).to_string(index=False))

    pares = []
    for origen, d in (("publicado", arch), ("umbral entrenamiento", nuevo)):
        d = d.assign(desv=(d.picp95 - 0.95).abs())
        w = d.groupby(["level", "metal", "block", "model"]).desv.mean().unstack()
        for lv in sorted(d.level.unique()):
            for ref in (MODEL_NAMES["sub"], MODEL_NAMES["krig"]):
                if lv not in w.index.get_level_values(0) or "censored GP" not in w or w.loc[lv][["censored GP", ref]].isna().any().any():
                    continue
                x = (w.loc[lv][ref] - w.loc[lv]["censored GP"]).round(12)
                pares.append({"umbral": origen, "nivel": lv, "referencia": ref, "pares": len(x), "favorecen_censurado": int((x > 0).sum()),
                              "empates": int((x == 0).sum()), "mediana_ventaja": x.median(), "min": x.min(), "max": x.max(),
                              "p_wilcoxon": stats.wilcoxon(x).pvalue if (x != 0).any() else 1.0})
    p = pd.DataFrame(pares)
    p.to_csv(OUTD / "T3_pares.csv", index=False)
    print(p.round(4).to_string(index=False))
    diag = new.groupby("model").agg(ajustes=("picp95", "size"), rhat_max=("rhat_max", "max"), divergencias=("divergences", "sum"),
                                    rhat_gt_105=("rhat_max", lambda s: int((s > 1.05).sum())), segundos_medios=("seconds", "mean"))
    diag.to_csv(OUTD / "T3_diagnosticos.csv")
    print(diag.round(3).to_string())


def t1_tabla():
    lee = lambda pat: pd.DataFrame([json.loads(p.read_text(encoding="utf-8")) for p in pat])   # noqa: E731
    new = lee((OUTD / "t1_fits").glob("*.json"))
    new["model"] = new["model"].map(MODEL_NAMES)
    arch = lee((PROJ / "outputs" / "h6_deep").glob("*.json"))
    rows = []
    for _, r in new.sort_values(["metal", "model", "replicate"]).iterrows():
        s = arch[(arch.metal == r.metal) & (arch.level == r.level) & (arch.model == r.model)]
        v = s.set_index("replicate").picp95
        rows.append({"metal": r.metal, "bloque": r.block, "modelo": r.model, "picp95_semilla_nueva": r.picp95,
                     "picp95_archivado_replica": v[r.replicate], "picp95_archivado_replica_hermana": v[r.replicate + 5],
                     "min_10_replicas": v.min(), "max_10_replicas": v.max(), "media_10": v.mean(), "desv_10": v.std(),
                     "rhat_max": r.rhat_max, "divergencias": r.divergences})
    t = pd.DataFrame(rows)
    t.to_csv(OUTD / "T1_sensibilidad_semilla.csv", index=False)
    print(t.round(3).to_string(index=False))
    # cuanto cambia la media de 10 replicas si se sustituyen las 2 reajustadas
    for (metal, model), g in t.groupby(["metal", "modelo"]):
        delta = (g.picp95_semilla_nueva - g.picp95_archivado_replica).sum() / 10
        print(f"{metal} {model}: media de 10 replicas {g.media_10.iloc[0]:.3f} -> {g.media_10.iloc[0] + delta:.3f}")
    # dispersion entre replicas hermanas ya archivadas (mismo bloque y mascara, solo cambia la semilla)
    a = arch[arch.model != MODEL_NAMES["krig"]].copy()
    w = a.assign(hermana=a.replicate // 5).pivot_table(index=["metal", "level", "block", "model"], columns="hermana", values="picp95")
    d = (w[0] - w[1]).abs()
    h = d.groupby(["model", "level"]).agg(["mean", "max"])
    h.to_csv(OUTD / "T1_dispersion_replicas_hermanas.csv")
    print(h.round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "mcmc":
        mcmc(int(sys.argv[2]))
    else:
        {"krig": krig, "tabla": tabla, "t1": t1_tabla}[sys.argv[1]]()
