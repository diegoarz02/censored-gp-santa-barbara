"""T5. Figura suplementaria: desviacion posterior de la media latente mu(s), sin sigma_n, para Hg y Cd.

Sin reajustar. Hg: outputs/springer_r2/posterior_maps_Hg_refuerzo.npz (ajuste reforzado). Cd (L = LD): se recalcula
con sb.predict_field sobre las muestras guardadas (misma grilla, semilla y numero de muestras que el mapa publicado)
y se comprueba que la desviacion predictiva coincide con la archivada.

Salidas: figuras/springer/OR_Fig_S1_latent_sd.{pdf,eps,tif,png}, outputs/sens_r3/T5_sd_mu.{npz,csv}.
"""
import numpy as np
import pandas as pd

from sens_r3_common import OUTD, PROJ, mw

import arviz as az  # noqa: E402

import figspringer as fs  # noqa: E402
import flip_ld_cd_f2_f4 as f2f4  # noqa: E402

STEM = "OR_Fig_S1_latent_sd"


def sd_cd():
    sb = mw._context()["sb"]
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
    print(f"Cd: max |sd_y recalculado - archivado| = {dif:.3e}")
    assert dif < 1e-6
    return sd_f, sd_y


def main():
    D = fs.maps_data()
    cd_f, cd_y = sd_cd()
    hg = np.load(PROJ / "outputs" / "springer_r2" / "posterior_maps_Hg_refuerzo.npz")
    campos = {"Hg": (hg["Hg_sd_f"], hg["Hg_sd_y"], "probe_Hg_strict_2026-10-26_ta0999.nc"),
              "Cd": (cd_f, cd_y, "flip_LD_Cd.nc")}
    np.savez_compressed(OUTD / "T5_sd_mu.npz", Hg_sd_mu=campos["Hg"][0], Cd_sd_mu=cd_f)
    rows = []
    for m, (f, y, nc) in campos.items():
        sn = float(az.from_netcdf(PROJ / "outputs" / "idata" / nc).posterior["sigma_n"].values.mean())
        rows.append({"metal": m, "sd_mu_min": f.min(), "sd_mu_mediana": np.median(f), "sd_mu_max": f.max(),
                     "sd_pred_min": y.min(), "sd_pred_max": y.max(), "sigma_n_media": sn})
    t = pd.DataFrame(rows)
    t.to_csv(OUTD / "T5_sd_mu.csv", index=False)
    print(t.round(4).to_string(index=False))

    sh = D["shape"]
    e0, e1, n0, n1 = D["extent"]
    fig = fs.figure(fs.W2, 168)
    for letter, metal, left in [("a", "Hg", 19), ("b", "Cd", 101)]:
        ax = fs.axmm(fig, left, 46, 58, 116)
        fs.base_map(D, ax, ylabel=(letter == "a"))
        im = ax.imshow(campos[metal][0].reshape(sh), cmap="cividis", extent=(e0, e1, n0, n1), origin="lower", zorder=2,
                       interpolation="bilinear", alpha=0.85)
        frac = fs.M.extrapolation_overlay(ax, D)
        ax.scatter(D["loc"].easting, D["loc"].northing, s=6, facecolor="none", edgecolor="k", linewidth=0.35, zorder=7)
        fs.panel(ax, letter)
        cax = fs.axmm(fig, left, 24, 58, 3.2)
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.solids.set_alpha(1.0)
        cb.set_label(f"posterior SD of latent " + r"$\mu(\mathbf{s})$" + f", {metal} (ln)")
    fs.textmm(fig, 89, 36, "Easting UTM 18S (km)", ha="center", va="bottom")
    fs._map_legend(fig, 87, 9, frac, ncol=3)
    info = fs.finish(fig, STEM, fs.W2)
    print(info)


if __name__ == "__main__":
    main()
