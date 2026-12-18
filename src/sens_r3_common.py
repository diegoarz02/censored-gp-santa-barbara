"""Piezas compartidas por los analisis de sensibilidad src/sens_r3_*.py.

`fit_unit` replica el protocolo de notebooks/_src/worker_v4.run_deep (mismo modelo, priors,
particion espacial, muestreador y prediccion) con dos diferencias: la semilla la da quien llama y el
umbral puede calcularse solo con el entrenamiento. Escribe unicamente bajo outputs/sens_r3/.
"""
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "notebooks" / "_src"))

import numpy as np  # noqa: E402

import masking_worker as mw  # noqa: E402

OUTD = PROJ / "outputs" / "sens_r3"
OUTD.mkdir(parents=True, exist_ok=True)

PARTITION_SEED = 20260906           # particion k-means de los 5 bloques, la de todo el estudio
N_BLOCKS = 5
N_PRED = 800
DEEP = dict(draws=1000, tune=2000, chains=4, target_accept=0.99, cores=4)
MODELS = {"cens": dict(limit_as_parameter=False), "sub": dict(substitute_half_lod=True)}
MODEL_NAMES = {"cens": "censored GP", "sub": "GP with L/2", "krig": "ordinary kriging L/2"}


def data(metal):
    """(ctx, valores, resolucion) de un metal en el orden de location_id que usa el estudio."""
    ctx = mw._context()
    g = ctx["df"][ctx["df"].analyte == metal].set_index("location_id").loc[ctx["loc"].index]
    return ctx, g["value"].to_numpy(float), float(g["resolution"].iloc[0])


def blocks():
    ctx = mw._context()
    return ctx["sb"].spatial_blocks(ctx["xy"], k=N_BLOCKS, seed=PARTITION_SEED)


def threshold(value, train, level, rule):
    """'global' = cuantil de los 114 (regla publicada); 'train' = cuantil del entrenamiento."""
    return float(np.quantile(value if rule == "global" else value[train], level))


def fit_unit(u):
    """u: dict con metal, level, replicate, block, model ('cens'|'sub'), rule, seed, tag."""
    ck = OUTD / u["tag"] / (f"{u['metal']}_{int(round(u['level'] * 100)):03d}_r{u['replicate']:02d}"
                            f"_b{u['block']}_{u['model']}.json")
    if ck.exists():
        return json.loads(ck.read_text(encoding="utf-8"))
    ck.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ctx, value, resolution = data(u["metal"])
    sb, xy, cov, is_bg, is_comp = ctx["sb"], ctx["xy"], ctx["cov"], ctx["is_bg"], ctx["is_comp"]
    test = blocks() == u["block"]
    train = ~test
    limit = threshold(value, train, u["level"], u["rule"])
    censored = value < limit
    y_true_log = np.log(value)
    obs = censored[train]
    min_det = float(value[train][~obs].min()) if (~obs).any() else None

    model = sb.build_censored_gp(
        xy[train], cov[train], np.where(obs, np.nan, value[train]), obs, resolution, limit,
        ell_params=ctx["ell_params"], is_background=is_bg[train], is_composite=is_comp[train],
        anisotropic=True, min_detected=min_det, **MODELS[u["model"]])
    idata = sb.fit_model(model, seed=u["seed"], **DEEP)
    pred = sb.predict_field(idata, xy[train], xy[test], cov[test], is_background_new=is_bg[test],
                            n_samples=N_PRED, seed=u["seed"], anisotropic=True)
    row = {**u, "limit": limit, "n_train": int(train.sum()), "n_test": int(test.sum()),
           "n_train_censored": int(obs.sum()), "n_test_censored": int(censored[test].sum()),
           **sb.metrics(y_true_log[test], pred["y"], censored=censored[test], log_limit=np.log(limit))}
    d = sb.diagnose(idata)
    row.update(rhat_max=d["rhat_max"], ess_bulk_min=d["ess_bulk_min"],
               ess_tail_min=d["ess_tail_min"], divergences=d["divergences"],
               seconds=time.time() - t0)
    tmp = ck.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, default=float), encoding="utf-8")
    os.replace(tmp, ck)
    return row


def run_units(units, n_jobs, label):
    """Ajusta en paralelo (cada ajuste usa 4 hilos) e informa el avance."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        futs = {ex.submit(fit_unit, u): u for u in units}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            print(f"[{label}] {i}/{len(units)} {r['metal']} {r['level']} r{r['replicate']} {r['model']} "
                  f"picp95={r['picp95']:.3f} rhat={r['rhat_max']:.3f} div={r['divergences']} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return rows
