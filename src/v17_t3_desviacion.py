"""V17 T3 -- que desviacion dibuja el panel (b) de FIG17 (mapas de Hg y Cd). Solo informa; no cambia ningun mapa.

Tres candidatas: sd de f(s) (campo latente puro), sd de eta(s) (predictor lineal = media + campo) o sd de una observacion
nueva y(s) = eta(s) + eps, eps ~ N(0, sigma_n^2). Se lee el codigo (sbmodel.predict_field) y se comprueba con numeros:
  * Hg: posterior_maps_Hg_refuerzo.npz trae Hg_sd_f y Hg_sd_y.
  * Cd (L=LD): maps_50m.npz trae solo sd_y; sd_f se recalcula con la misma prediccion (misma semilla) y se verifica que el sd_y
    recalculado coincide con el guardado.
"""
import os
import sys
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
OUTD.mkdir(parents=True, exist_ok=True)


def summ(a):
    return {"media": float(np.mean(a)), "minimo": float(np.min(a)), "maximo": float(np.max(a))}


def main():
    sb = mw._context()["sb"]
    rows, log = [], []

    def say(s=""):
        print(s)
        log.append(s)

    # ---- Hg reforzado (npz guardado)
    hg = np.load(PROJ / "outputs" / "springer_r2" / "posterior_maps_Hg_refuerzo.npz")
    ih = az.from_netcdf(PROJ / "outputs" / "idata" / "probe_Hg_strict_2026-10-26_ta0999.nc")
    sn_hg = float(ih.posterior["sigma_n"].values.mean())
    for k, lab in [("Hg_sd_f", "sd de eta(s) (clave 'f' de predict_field)"), ("Hg_sd_y", "sd de y(s) (observacion nueva)")]:
        rows.append({"metal": "Hg", "cantidad": lab, "clave": k, **summ(hg[k]), "fuente": "outputs/springer_r2/posterior_maps_Hg_refuerzo.npz"})
    chk_hg = float(np.sqrt(np.maximum(hg["Hg_sd_y"] ** 2 - hg["Hg_sd_f"] ** 2, 0)).mean())
    say(f"Hg: sqrt(sd_y^2 - sd_f^2) medio sobre la grilla = {chk_hg:.4f}; sigma_n posterior medio = {sn_hg:.4f} (la diferencia es el ruido de observacion)")

    # ---- Cd (L=LD): recalcular sd_f con la misma semilla y comprobar sd_y contra lo guardado
    idata = az.from_netcdf(PROJ / "outputs" / "idata" / "flip_LD_Cd.nc")
    df, workings, loc, xy, cov_mean, cov_std, xy_center = f2f4.shared_setup()
    grid_e, grid_n, xy_grid, cov_grid, is_bg_grid = f2f4.build_grid(loc, workings, 50.0, 300.0, cov_mean, cov_std, xy_center)
    n = len(grid_e)
    sd_f, sd_y = np.zeros(n), np.zeros(n)
    for b0 in range(0, n, f2f4.CELL_BLOCK):
        b1 = min(b0 + f2f4.CELL_BLOCK, n)
        pr = sb.predict_field(idata, xy, xy_grid[b0:b1], cov_grid[b0:b1], is_background_new=is_bg_grid[b0:b1],
                              n_samples=f2f4.N_MAP_SAMPLES, seed=f2f4.SEED, anisotropic=True)
        sd_f[b0:b1] = pr["f"].std(0)
        sd_y[b0:b1] = pr["y"].std(0)
    saved = np.load(PROJ / "outputs" / "flip_ld_cd" / "maps_50m.npz")["sd_y"]
    dif = float(np.abs(saved - sd_y).max())
    say(f"Cd: sd_y recalculado vs outputs/flip_ld_cd/maps_50m.npz: max |diferencia| = {dif:.3e} (0 = misma cantidad y mismo flujo aleatorio)")
    sn_cd = float(idata.posterior["sigma_n"].values.mean())
    for k, a, lab in [("Cd_sd_f", sd_f, "sd de eta(s) (clave 'f' de predict_field)"), ("Cd_sd_y", sd_y, "sd de y(s) (observacion nueva)")]:
        rows.append({"metal": "Cd", "cantidad": lab, "clave": k, **summ(a), "fuente": "recalculado con predict_field (semilla 20260906, 4000 muestras) y verificado contra maps_50m.npz"})
    chk_cd = float(np.sqrt(np.maximum(sd_y ** 2 - sd_f ** 2, 0)).mean())
    say(f"Cd: sqrt(sd_y^2 - sd_f^2) medio = {chk_cd:.4f}; sigma_n posterior medio = {sn_cd:.4f}")
    tab = pd.DataFrame(rows)
    tab.to_csv(OUTD / "T3_desviacion_resumen.csv", index=False)
    say(tab.round(4).to_string(index=False))
    pd.DataFrame([{"metal": "Hg", "sigma_n_medio": sn_hg, "raiz_sdy2_menos_sdf2_medio": chk_hg},
                  {"metal": "Cd", "sigma_n_medio": sn_cd, "raiz_sdy2_menos_sdf2_medio": chk_cd, "max_dif_sd_y_vs_guardado": dif}]
                 ).to_csv(OUTD / "T3_comprobacion_ruido.csv", index=False)
    (OUTD / "T3_log.txt").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    main()
