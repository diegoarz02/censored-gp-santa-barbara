"""T4. Pruebas que respetan la dependencia espacial (sin MCMC).

(1) Distancia a la labor de censurados vs detectados (Cd, Sb, Ag): permutacion de las etiquetas solo
    dentro de cada uno de los 5 bloques k-means de la validacion cruzada, 9999 permutaciones,
    estadistico = mediana(censurados) - mediana(detectados), una cola (censurados mas lejos, como el
    Mann-Whitney del manuscrito). Holm sobre los 3 metales.
(2) Coberturas archivadas (outputs/h6_deep): tabla descriptiva de los 15 pares metal x bloque.

Salidas: outputs/sens_r3/T4_permutacion_bloques.csv, T4_bloques_composicion.csv,
T4_pares_cobertura.csv, T4_resumen_pares.csv
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from sens_r3_common import OUTD, PROJ, blocks, mw

N_PERM = 9999
SEED = 20260923


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def permutacion():
    ctx = mw._context()
    lab = blocks()
    dist = ctx["loc"]["dist_any_working_m"].to_numpy(float)
    rows, comp = [], []
    for metal in ("Cd", "Sb", "Ag"):
        g = ctx["df"][ctx["df"].analyte == metal].set_index("location_id").loc[ctx["loc"].index]
        cens = g["censored"].to_numpy(bool)
        obs = np.median(dist[cens]) - np.median(dist[~cens])
        mwu = stats.mannwhitneyu(dist[cens], dist[~cens], alternative="greater").pvalue
        rng = np.random.default_rng(SEED)
        idx = [np.flatnonzero(lab == b) for b in range(5)]
        ge = ge2 = 0
        null = np.empty(N_PERM)
        for k in range(N_PERM):
            perm = cens.copy()
            for i in idx:
                perm[i] = rng.permutation(cens[i])
            null[k] = np.median(dist[perm]) - np.median(dist[~perm])
        ge = int((null >= obs - 1e-9).sum())
        ge2 = int((np.abs(null - null.mean()) >= abs(obs - null.mean()) - 1e-9).sum())
        rows.append({"metal": metal, "n_censurados": int(cens.sum()), "n_detectados": int((~cens).sum()),
                     "mediana_censurados_m": np.median(dist[cens]), "mediana_detectados_m": np.median(dist[~cens]),
                     "diferencia_m": obs, "diferencia_nula_media_m": null.mean(),
                     "p_mann_whitney_1cola": mwu, "p_permutacion_bloques_1cola": (1 + ge) / (1 + N_PERM),
                     "p_permutacion_bloques_2colas": (1 + ge2) / (1 + N_PERM)})
        for b, i in enumerate(idx):
            comp.append({"metal": metal, "bloque": b, "n": len(i), "detectados": int((~cens[i]).sum()),
                         "censurados": int(cens[i].sum()),
                         "mediana_dist_censurados_m": np.median(dist[i][cens[i]]) if cens[i].any() else np.nan,
                         "mediana_dist_detectados_m": np.median(dist[i][~cens[i]]) if (~cens[i]).any() else np.nan})
    t = pd.DataFrame(rows)
    t["p_holm_permutacion_1cola"] = holm(t["p_permutacion_bloques_1cola"])
    t["p_holm_mann_whitney_1cola"] = holm(t["p_mann_whitney_1cola"])
    t.to_csv(OUTD / "T4_permutacion_bloques.csv", index=False)
    pd.DataFrame(comp).to_csv(OUTD / "T4_bloques_composicion.csv", index=False)
    print(t.round(5).to_string(index=False))
    print(pd.DataFrame(comp).to_string(index=False))


def pares():
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in (PROJ / "outputs" / "h6_deep").glob("*.json")]
    d = pd.DataFrame(rows)
    assert len(d) == 360
    d["desv"] = (d["picp95"] - 0.95).abs()
    m = d.groupby(["level", "metal", "block", "model"])[["desv", "picp95"]].mean().reset_index()
    w = m.pivot(index=["level", "metal", "block"], columns="model", values="desv").reset_index()
    largo, res = [], []
    for ref in ("GP with L/2", "ordinary kriging L/2"):
        dif = w[ref] - w["censored GP"]                       # > 0 favorece al censurado
        for (lv, metal, block), a, c, x in zip(w[["level", "metal", "block"]].itertuples(index=False),
                                              w["censored GP"], w[ref], dif):
            largo.append({"nivel": lv, "metal": metal, "bloque": block, "referencia": ref,
                          "desv_censurado": a, "desv_referencia": c, "ventaja_censurado": x})
        for lv in sorted(w.level.unique()):
            x = dif[w.level == lv].round(12).to_numpy()
            p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
            res.append({"nivel": lv, "referencia": ref, "pares": len(x), "favorecen_censurado": int((x > 0).sum()),
                        "empates": int((x == 0).sum()), "favorecen_referencia": int((x < 0).sum()),
                        "mediana_ventaja": np.median(x), "min": x.min(), "max": x.max(),
                        "p_wilcoxon_referencia": p})
    pd.DataFrame(largo).to_csv(OUTD / "T4_pares_cobertura.csv", index=False)
    r = pd.DataFrame(res)
    r.to_csv(OUTD / "T4_resumen_pares.csv", index=False)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    permutacion()
    pares()
