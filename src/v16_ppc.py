"""V16 -- verificacion predictiva posterior (PPC), tabla posterior, trazas y SBC con los ajustes FINALES.

Solo lee los InferenceData guardados (cero ajustes nuevos). Escribe unicamente en outputs/v16_ppc/ y
las figuras FIG36_ppc_final, FIG37_trazas_sitio y FIG35b_sbc_ranks_5param de figuras/.

Ajustes finales (los de outputs/springer_r2/tabla4_convergencia_articulo.csv):
  As main_As.nc | Ba main_Ba.nc | Pb main_Pb.nc | Hg probe_Hg_strict_2026-10-26_ta0999.nc | Cd flip_LD_Cd.nc

Uso:  python src/v16_ppc.py            (todo)
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks" / "_src"))

import arviz as az  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sps  # noqa: E402

import estilo_figuras as ef  # noqa: E402
import sbmodel as sb  # noqa: E402
from config import DATA, FIG, OUT  # noqa: E402

OUTD = OUT / "v16_ppc"
OUTD.mkdir(parents=True, exist_ok=True)
SEED = 20260906            # la misma semilla de nb02.py (SEED) con la que se generó TABLE14
N_REP = 600
FINAL = {"As": "main_As.nc", "Ba": "main_Ba.nc", "Pb": "main_Pb.nc",
         "Hg": "probe_Hg_strict_2026-10-26_ta0999.nc", "Cd": "flip_LD_Cd.nc"}
ORDER = ["Hg", "Pb", "As", "Ba", "Cd"]          # MAIN_METALS de nb02.py
COVARS = ["elev_oefa", "slope_deg", "log_dist_dump", "log_dist_city"]


def load_idata(analyte):
    return az.from_netcdf(OUT / "idata" / FINAL[analyte])


# ------------------------------------------------------------------------------------- datos
df = pd.read_csv(DATA / "final" / "santa_barbara_soil.csv")
loc = (df.drop_duplicates("location_id").set_index("location_id")[["sample_type"]].sort_index())
IS_COMPOSITE = (loc["sample_type"] == "composite").to_numpy()


def metal_arrays(analyte):
    g = df[df.analyte == analyte].set_index("location_id").loc[loc.index]
    lod = float(g["reported_limit"].iloc[0]) if np.isfinite(g["reported_limit"].iloc[0]) else np.nan
    return dict(value=g["value"].to_numpy(float), censored=g["censored"].to_numpy(bool), lod=lod)


# --------------------------------------------------------------------------------------- PPC
def threshold_rule(analyte, idata):
    """Cual umbral de censura aplica a las replicas, y por que (se registra en el informe)."""
    p = idata.posterior
    m = metal_arrays(analyte)
    if "log_limit" in p:
        return "log_limit del posterior", None
    if np.isfinite(m["lod"]):
        return f"log(LOD) fijo = log({m['lod']}) (el idata no tiene log_limit)", np.log(m["lod"])
    return "sin censura (-inf)", -np.inf


def ppc_rows(analyte, idata, idata_name, n_rep=N_REP, seed=SEED):
    """Misma logica que posterior_predictive_stats de nb02.py (7.5): replica el mecanismo de
    observacion (ruido con tau en las muestras compuestas, censura bajo el umbral del ajuste)."""
    m = metal_arrays(analyte)
    r = np.random.default_rng(seed)
    p = idata.posterior
    flat = p.sizes["chain"] * p.sizes["draw"]
    idx = r.choice(flat, n_rep, replace=n_rep > flat)
    mu = p["mu"].values.reshape(flat, -1)[idx]
    sn = p["sigma_n"].values.reshape(flat)[idx]
    tau = np.exp(p["log_tau"].values.reshape(flat)[idx])
    sd = sn[:, None] * np.where(IS_COMPOSITE[None, :], tau[:, None], 1.0)
    yrep = mu + r.standard_normal(mu.shape) * sd
    _, fixed = threshold_rule(analyte, idata)
    loglim = (p["log_limit"].values.reshape(flat)[idx] if "log_limit" in p
              else np.full(n_rep, fixed))
    cens_rep = yrep < loglim[:, None]
    obs_det = np.log(m["value"][~m["censored"]])
    obs = {"median_log": np.median(obs_det), "sd_log": np.std(obs_det), "max_log": obs_det.max(),
           "pct_censored": 100 * m["censored"].mean()}
    rows = []
    for k, fn in [("median_log", np.median), ("sd_log", np.std), ("max_log", np.max)]:
        rep = np.array([fn(yrep[s][~cens_rep[s]]) if (~cens_rep[s]).any() else np.nan
                        for s in range(n_rep)])
        pb = float(np.nanmean(rep >= obs[k]))
        rows.append({"analyte": analyte, "statistic": k, "observed": obs[k], "replicated_mean": np.nanmean(rep),
                     "rep_ci95_low": np.nanquantile(rep, 0.025), "rep_ci95_high": np.nanquantile(rep, 0.975),
                     "p_bayes": pb, "compatible": bool(0.025 < pb < 0.975), "idata": idata_name})
    if analyte == "Cd":                        # en los demas la censura es 0 por construccion
        rc = 100 * cens_rep.mean(1)
        pb = float(np.mean(rc >= obs["pct_censored"]))
        rows.append({"analyte": analyte, "statistic": "pct_censored", "observed": obs["pct_censored"],
                     "replicated_mean": rc.mean(), "rep_ci95_low": np.quantile(rc, 0.025),
                     "rep_ci95_high": np.quantile(rc, 0.975), "p_bayes": pb,
                     "compatible": bool(0.025 < pb < 0.975), "idata": idata_name})
    return rows


# ------------------------------------------------------------------------------ tabla posterior
def posterior_rows(analyte, idata, idata_name):
    p = idata.posterior
    summ_r = az.rhat(idata, var_names=["beta0", "beta", "b_background", "ell", "sigma_tot", "rho", "eta",
                                      "sigma_n", "log_tau"])
    summ_b = az.ess(idata, var_names=list(summ_r.data_vars), method="bulk")
    summ_t = az.ess(idata, var_names=list(summ_r.data_vars), method="tail")
    rows = []

    def add(name, v, var, comp=None, zero_check=False):
        v = np.asarray(v).ravel()
        lo, hi = np.quantile(v, [0.025, 0.975])
        sel = (lambda ds: float(ds[var].values[comp])) if comp is not None else (lambda ds: float(ds[var].values))
        rows.append({"analyte": analyte, "idata": idata_name, "parameter": name, "mean": v.mean(), "sd": v.std(ddof=1),
                     "ci95_low": lo, "ci95_high": hi, "rhat": sel(summ_r) if var else np.nan,
                     "ess_bulk": sel(summ_b) if var else np.nan, "ess_tail": sel(summ_t) if var else np.nan,
                     "excludes_zero": bool(lo > 0 or hi < 0) if zero_check else np.nan})

    def col(var, j=None):
        a = p[var].values
        a = a.reshape(-1, *a.shape[2:])
        return a if j is None else a[:, j]

    add("beta0", col("beta0"), "beta0")
    add("b_background", col("b_background"), "b_background", zero_check=True)
    for j, nm in enumerate(COVARS):
        add(f"beta_{nm}", col("beta", j), "beta", j, zero_check=True)
    add("ell_E_km", col("ell", 0), "ell", 0)
    add("ell_N_km", col("ell", 1), "ell", 1)
    add("sigma_tot", col("sigma_tot"), "sigma_tot")
    add("rho", col("rho"), "rho")
    add("sigma_f(eta)", col("eta"), "eta")
    add("sigma_n", col("sigma_n"), "sigma_n")
    add("log_tau", col("log_tau"), "log_tau", zero_check=True)
    tau = np.exp(col("log_tau"))
    add("tau", tau, None)
    rows.append({"analyte": analyte, "idata": idata_name, "parameter": "P(tau<1)", "mean": float((tau < 1).mean()),
                 "sd": np.nan, "ci95_low": np.nan, "ci95_high": np.nan, "rhat": np.nan, "ess_bulk": np.nan,
                 "ess_tail": np.nan, "excludes_zero": np.nan})
    return rows


# ------------------------------------------------------------------------------------- SBC
def sbc_table():
    rk = pd.read_csv(FIG / "TABLE_C1_sbc_ranks.csv")
    n_total = int(rk["n_draws_total"].iloc[0])
    names = {"eta": "sigma_f", "ell_0": "ell_1", "ell_1": "ell_2", "sigma_n": "sigma_n", "beta0": "beta_0"}
    rows = []
    for p in names:
        obs, _ = np.histogram(rk[p].to_numpy(), bins=np.linspace(0, n_total, 11))
        chi2, pv = sps.chisquare(obs, f_exp=np.full(10, len(rk) / 10))
        rows.append({"param": p, "label": names[p], "n_replicates": len(rk), "chi2": chi2, "p_value": pv,
                     "uniform_p_gt_0.05": bool(pv > 0.05), "counts_10_bins": " ".join(map(str, obs))})
    return rk, n_total, pd.DataFrame(rows)


# ---------------------------------------------------------------------------------- figuras
def fig_ppc(ppc):
    ef.apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(88 / 25.4, 88 / 25.4 * 1.12), constrained_layout=True)
    spec = [("median_log", "Median of detected log c", "(a)"), ("sd_log", "SD of detected log c", "(b)"),
            ("max_log", "Maximum of detected log c", "(c)"), ("pct_censored", "Censored (%)", "(d)")]
    for ax, (st, lab, letter) in zip(axes.ravel(), spec):
        d = ppc[ppc.statistic == st].set_index("analyte")
        mets = [m for m in ORDER if m in d.index]
        for i, m in enumerate(mets):
            r = d.loc[m]
            ax.hlines(i, r.rep_ci95_low, r.rep_ci95_high, color=ef.C_REF, lw=2.2, alpha=0.55, zorder=2)
            ax.plot(r.observed, i, marker="o" if r.compatible else "X", ms=4.5 if r.compatible else 6,
                    color=ef.C_CENSORED if r.compatible else ef.C_SUB_GP, mec="k", mew=0.4, zorder=3, ls="none")
        ax.set_yticks(range(len(mets)))
        ax.set_yticklabels(mets)
        ax.invert_yaxis()
        ax.set_xlabel(lab)
        ef.soft_grid(ax, "x")
        ax.text(0.02, 1.02, letter, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold")
    h = [plt.Line2D([], [], color=ef.C_REF, lw=2.2, alpha=0.55, label="Replicated 95% interval"),
         plt.Line2D([], [], marker="o", color=ef.C_CENSORED, mec="k", mew=0.4, ls="none", label="Observed, compatible"),
         plt.Line2D([], [], marker="X", ms=6, color=ef.C_SUB_GP, mec="k", mew=0.4, ls="none",
                    label="Observed, incompatible (p ≤ 0.025 or ≥ 0.975)")]
    fig.legend(handles=h, loc="outside lower center", ncol=1, frameon=False, handlelength=1.6)
    return ef.save_fig(fig, "FIG36_ppc_final")


def fig_traces(fits):
    ef.apply_style()
    fig, axes = plt.subplots(5, 2, figsize=(ef.W2, ef.W2 * 0.78), constrained_layout=True, sharex=False)
    cols = [ef.C_CENSORED, ef.C_SUB_GP, ef.C_KRIGING, "#8c6bb1"]
    for i, m in enumerate(ORDER):
        idata, diag = fits[m]
        for j, (var, lab) in enumerate([("eta", r"$\sigma_f$"), ("sigma_n", r"$\sigma_n$")]):
            ax = axes[i, j]
            v = idata.posterior[var].values
            for c in range(v.shape[0]):
                ax.plot(v[c], color=cols[c % 4], lw=0.45, alpha=0.9)
            ax.set_ylabel(f"{m}: {lab}")
            ax.text(0.99, 0.97, rf"$\hat{{R}}$ = {float(az.rhat(idata, var_names=[var])[var].values):.4f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8,
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.8))
            if i == 4:
                ax.set_xlabel("Draw (after warm-up)")
    axes[0, 0].text(0.01, 1.04, "(a)", transform=axes[0, 0].transAxes, fontweight="bold", va="bottom")
    axes[0, 1].text(0.01, 1.04, "(b)", transform=axes[0, 1].transAxes, fontweight="bold", va="bottom")
    return ef.save_fig(fig, "FIG37_trazas_sitio")


def fig_sbc(rk, n_total, tab):
    ef.apply_style()
    fig, axes = plt.subplots(1, 5, figsize=(ef.W2, ef.W2 * 0.27), constrained_layout=True, sharey=True)
    lab = {"eta": r"$\sigma_f$", "ell_0": r"$\ell_1$", "ell_1": r"$\ell_2$", "sigma_n": r"$\sigma_n$", "beta0": r"$\beta_0$"}
    for k, (ax, p) in enumerate(zip(axes, lab)):
        ax.hist(rk[p].to_numpy() / n_total, bins=10, range=(0, 1), color=ef.C_CENSORED, edgecolor="k", lw=0.4, alpha=0.85)
        ax.axhline(len(rk) / 10, color=ef.C_REF, lw=1.0, ls="--")
        r = tab[tab.param == p].iloc[0]
        ptxt = "p < 0.001" if r.p_value < 0.001 else f"p = {r.p_value:.3f}"
        ax.set_title("(" + "abcde"[k] + ") " + lab[p] + "\n" + rf"$\chi^2$ = {r.chi2:.1f}, {ptxt}", fontsize=8)
        ax.set_xlabel("Normalised rank")
        ef.soft_grid(ax)
    axes[0].set_ylabel("Replicates")
    return ef.save_fig(fig, "FIG35b_sbc_ranks_5param")


# ------------------------------------------------------------------------------------- main
def main():
    log = []

    def say(s=""):
        print(s)
        log.append(s)

    # 1) idata finales vs tabla 4 del articulo
    t4 = pd.read_csv(OUT / "springer_r2" / "tabla4_convergencia_articulo.csv").set_index("metal")
    fits, conv = {}, []
    say("== 1. idata finales y su convergencia (vs outputs/springer_r2/tabla4_convergencia_articulo.csv) ==")
    for m in ORDER:
        idata = load_idata(m)
        d = sb.diagnose(idata)
        fits[m] = (idata, d)
        ok = (t4.loc[m, "idata"] == FINAL[m] and abs(d["rhat_max"] - t4.loc[m, "rhat_max_calculado"]) < 1e-9
              and abs(d["ess_bulk_min"] - t4.loc[m, "ess_bulk_calculado"]) < 1e-6
              and abs(d["ess_tail_min"] - t4.loc[m, "ess_tail_calculado"]) < 1e-6)
        conv.append({"analyte": m, "idata": FINAL[m], "chains": idata.posterior.sizes["chain"],
                     "draws_per_chain": idata.posterior.sizes["draw"], "rhat_max": d["rhat_max"],
                     "ess_bulk_min": d["ess_bulk_min"], "ess_tail_min": d["ess_tail_min"], "divergences": d["divergences"],
                     "tabla4_rhat": t4.loc[m, "rhat_max_articulo"], "tabla4_ess_bulk": t4.loc[m, "ess_bulk_articulo"],
                     "tabla4_ess_tail": t4.loc[m, "ess_tail_articulo"], "coincide_tabla4": bool(ok)})
        say(f"{m}: {FINAL[m]} | R-hat {d['rhat_max']:.4f} (art. {t4.loc[m, 'rhat_max_articulo']}) | ESS bulk {d['ess_bulk_min']:.1f} "
            f"(art. {t4.loc[m, 'ess_bulk_articulo']}) | ESS tail {d['ess_tail_min']:.1f} (art. {t4.loc[m, 'ess_tail_articulo']}) "
            f"| div {d['divergences']} | coincide: {ok}")
    pd.DataFrame(conv).to_csv(OUTD / "TABLE_idata_convergencia_verificada.csv", index=False)

    # 2) PPC
    say("\n== 2. PPC (n_rep=600, semilla 20260906) ==")
    for m in ORDER:
        rule, _ = threshold_rule(m, fits[m][0])
        say(f"{m}: umbral de censura de las replicas -> {rule}")
    ppc = pd.DataFrame([r for m in ORDER for r in ppc_rows(m, fits[m][0], FINAL[m])]).round(4)
    ppc.to_csv(OUTD / "TABLE_PPC_final.csv", index=False)
    say(ppc.to_string(index=False))
    say(f"\ncompatibles: {int(ppc.compatible.sum())} de {len(ppc)}")
    for r in ppc[~ppc.compatible].itertuples():
        say(f"INCOMPATIBLE: {r.analyte} {r.statistic}: observado {r.observed}, replicado {r.replicated_mean} "
            f"[{r.rep_ci95_low}, {r.rep_ci95_high}], p = {r.p_bayes}")

    # 3) tabla posterior
    say("\n== 3. tabla posterior ==")
    post = pd.DataFrame([r for m in ORDER for r in posterior_rows(m, fits[m][0], FINAL[m])])
    post.round(4).to_csv(OUTD / "TABLE_posterior_final.csv", index=False)
    say(post.round(4).to_string(index=False))

    # 4) SBC
    say("\n== 4. SBC de los 5 parametros (TABLE_C1_sbc_ranks.csv, 200 replicas, chi-cuadrado sobre 10 bins) ==")
    rk, n_total, sbc = sbc_table()
    sbc.round(6).to_csv(OUTD / "TABLE_SBC_chi2_5param.csv", index=False)
    say(sbc.round(4).to_string(index=False))

    # 5) figuras
    say("\n== 5. figuras ==")
    figs = [fig_ppc(ppc), fig_traces(fits), fig_sbc(rk, n_total, sbc)]
    for f in figs:
        say(str(f))
    (OUTD / "v16_ppc_log.txt").write_text("\n".join(log), encoding="utf-8")
    plt.close("all")


if __name__ == "__main__":
    main()
