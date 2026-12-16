"""The twelve figures of the article, drawn to the Springer artwork guidelines (Environmental Monitoring and Assessment).

Redrawing only: no model is refitted and no prediction is new; every array, idata and CSV already exists on disk. Output goes to
figuras/springer/ as Fig1..Fig12 in EPS (fonts embedded), PDF, TIFF (600 dpi, RGB 8 bit) and PNG (300 dpi), plus a greyscale
control copy. All text is Arial at 9 pt (mathtext sub/superscripts 8.1 pt); widths are 84 or 174 mm; no titles or captions
inside the figures; panel labels are (a), (b).

Usage:  python src/figspringer.py            (all)        python src/figspringer.py 3 10 12     (some)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks" / "_src"))

import arviz as az  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib._mathtext as _mt  # noqa: E402
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm, to_rgb  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import estilo_figuras as ef  # noqa: E402
import estilo_springer as es  # noqa: E402
import mapas_f3 as M  # noqa: E402
import masking_worker as mw  # noqa: E402
import sbmodel as sb  # noqa: E402
import v16_ppc  # noqa: E402
from config import DATA, FIG, OUT  # noqa: E402

_mt.SHRINK_FACTOR = 0.9                       # sub/superscripts: 0.9 x 9 pt = 8.1 pt
MM = 1 / 25.4
FS = es.FS_LABEL                              # one single size for all the text
W1, W2 = 84, 174
ECA_HG_AGRI = 6.6
# Plate-diagram notation. "v18" = the latest audited text (mu_i, y*_i, m_i); "envio1" = the first English manuscript (eta_i, y_i, c_i).
NOTATION = "v18"

TITLES = {
    "Fig1": "Fig1 - Study site, sampling design and mercury concentration",
    "Fig2": "Fig2 - Spatial pattern of censoring",
    "Fig3": "Fig3 - Plate diagram of the generative model",
    "Fig4": "Fig4 - Prior predictive check",
    "Fig5": "Fig5 - Traces of the site fits",
    "Fig6": "Fig6 - Traces of the arsenic stress test",
    "Fig7": "Fig7 - Posterior predictive check",
    "Fig8": "Fig8 - Coverage against imposed censoring",
    "Fig9": "Fig9 - Simulation-based calibration rank histograms",
    "Fig10": "Fig10 - Mercury maps",
    "Fig11": "Fig11 - Cadmium maps",
    "Fig12": "Fig12 - Cadmium exceedance probability",
}

RESULTS = []


def record(info, width_mm):
    info["width_mm_target"] = width_mm
    RESULTS.append(info)
    return info


def style():
    es.apply_style_springer()


def figure(width_mm, height_mm, **kw):
    style()
    return plt.figure(figsize=(width_mm * MM, height_mm * MM), **kw)


def axmm(fig, left, bottom, width, height):
    Wf, Hf = fig.get_size_inches() / MM
    return fig.add_axes([left / Wf, bottom / Hf, width / Wf, height / Hf])


def textmm(fig, x, y, s, **kw):
    Wf, Hf = fig.get_size_inches() / MM
    kw.setdefault("fontsize", FS)
    return fig.text(x / Wf, y / Hf, s, **kw)


def legendmm(fig, x, y, handles, loc="upper left", **kw):
    Wf, Hf = fig.get_size_inches() / MM
    kw.setdefault("fontsize", FS)
    kw.setdefault("frameon", False)
    kw.setdefault("borderaxespad", 0)
    return fig.legend(handles=handles, loc=loc, bbox_to_anchor=(x / Wf, y / Hf), **kw)


def panel(ax, letter, x=0.0, y=1.0):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=FS, fontweight="bold", ha="left", va="bottom")


def panel_in(ax, letter):
    ax.text(0.03, 0.985, f"({letter})", transform=ax.transAxes, fontsize=FS, fontweight="bold", ha="left", va="top", zorder=12,
            bbox=dict(fc="white", ec="none", pad=1.0))


def blend(color, alpha):
    """Opaque equivalent of `color` with `alpha` over white (the EPS format has no transparency)."""
    r, g, b = to_rgb(color)
    return (1 - alpha + alpha * r, 1 - alpha + alpha * g, 1 - alpha + alpha * b)


def finish(fig, stem, width):
    info = es.save_fig_springer(fig, stem, width, title=TITLES.get(stem, stem))
    plt.close(fig)
    return record(info, width)


def scale_bar_km(ax, x_frac, y_frac=0.035, unit=1000.0, label="1 km"):
    """1 km scale bar. `unit` is the length of 1 km in data units (1000 for metres, 1 for kilometres)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xa, ya = x0 + x_frac * (x1 - x0), y0 + y_frac * (y1 - y0)
    ax.plot([xa, xa + unit], [ya, ya], color="k", lw=1.6, solid_capstyle="butt", zorder=10)
    ax.text(xa + unit / 2, ya + 0.012 * (y1 - y0), label, ha="center", va="bottom", fontsize=FS, zorder=10, bbox=dict(fc="white", ec="none", pad=0.6))


def north(ax, x=0.90, y=0.82, length=0.08):
    ax.annotate("N", xy=(x, y + length), xytext=(x, y), xycoords="axes fraction", textcoords="axes fraction", ha="center", va="center",
                fontsize=FS, fontweight="bold", zorder=11, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.0, mutation_scale=9))


# ============================================================================================= Fig1: site and mercury
def fig1():
    final = pd.read_csv(DATA / "final" / "santa_barbara_soil.csv")
    workings = pd.read_csv(DATA / "final" / "mine_workings.csv")
    loc1 = final.drop_duplicates("location_id")
    hg = final[final.analyte == "Hg"].set_index("location_id")
    fig = figure(W2, 116)
    axa = axmm(fig, 17, 13, 44, 99)
    axb = axmm(fig, 76, 13, 44, 99)
    for ax in (axa, axb):
        ax.set_anchor("N")
    ax = axa
    strata = [("potential_interest", "o", es.C_CENSORED, "potential interest\n(single sample)"),
              ("background", "s", es.C_KRIGING, "background\n(composite sample)"),
              ("unlabelled", "^", es.C_REF, "environmental liability\n(unassigned)")]
    for st, mk, col, lab in strata:
        s = loc1[loc1.stratum == st]
        ax.scatter(s.easting / 1000, s.northing / 1000, marker=mk, s=14, facecolor=col, edgecolor="k", linewidth=0.35, label=lab, zorder=3)
    w = workings[workings.feature_type == "waste_dump"]
    ax.scatter(w.easting / 1000, w.northing / 1000, marker="x", s=18, c="0.2", linewidth=0.9, label="waste dump", zorder=4)
    ax.set_aspect("equal")
    ax.set_ylabel("Northing UTM 18S (km)")
    scale_bar_km(ax, 0.06, y_frac=0.03, unit=1.0)
    north(ax, 0.86, 0.46)
    panel(ax, "a")
    handles_a = ax.get_legend_handles_labels()[0]

    ax = axb
    v = hg.loc[loc1.location_id, "value"].to_numpy()
    over = v > ECA_HG_AGRI
    sc = ax.scatter(loc1.easting / 1000, loc1.northing / 1000, c=np.log10(v), cmap="viridis", s=16, edgecolor="k", linewidth=0.35, zorder=3)
    ax.scatter(loc1.easting[over] / 1000, loc1.northing[over] / 1000, marker="o", s=44, facecolor="none", edgecolor="#D55E00", linewidth=0.7,
               zorder=4, label=f"above ECA {ECA_HG_AGRI:g} mg kg$^{{-1}}$\n(n = {int(over.sum())})")
    ax.set_aspect("equal")
    scale_bar_km(ax, 0.06, y_frac=0.03, unit=1.0)
    north(ax, 0.86, 0.46)
    panel(ax, "b")
    handles_b = ax.get_legend_handles_labels()[0]
    textmm(fig, 68.5, 3.5, "Easting UTM 18S (km)", ha="center", va="bottom")
    legendmm(fig, 124, 112, handles_a, handletextpad=0.3, labelspacing=0.6)
    legendmm(fig, 124, 68, handles_b, handletextpad=0.3)
    cax = axmm(fig, 127, 14, 3.5, 42)
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label(r"$\log_{10}$ Hg (mg kg$^{-1}$)")
    cb.set_ticks([0, 1, 2, 3])
    info = finish(fig, "Fig1", W2)
    info["n_over_eca"] = int(over.sum())
    return info


# ============================================================================================= Fig2: censoring pattern
def fig2():
    CENSORED_METALS = ["Cd", "Sb", "Ag"]
    df = pd.read_csv(DATA / "final" / "santa_barbara_soil.csv")
    loc = df.drop_duplicates("location_id").set_index("location_id").sort_index()
    D = M.load()
    e0, e1, n0, n1 = D["extent"]
    fig = figure(W2, 110)
    ax = axmm(fig, 17, 22, 42, 84)
    ax.add_patch(mpatches.Rectangle((e0, n0), e1 - e0, n1 - n0, fc="white", ec="none", zorder=0.2))
    if D["hill"] is not None:
        ax.imshow(D["hill"], cmap="gray", extent=(e0, e1, n0, n1), origin="lower", alpha=0.22, zorder=0.5, interpolation="bilinear")
    ax.set_rasterization_zorder(0.8)
    gcd = df[df.analyte == "Cd"].set_index("location_id").loc[loc.index]
    cen = gcd["censored"].to_numpy(bool)
    ax.scatter(loc.easting[~cen], loc.northing[~cen], s=20, facecolor=es.C_CENSORED, edgecolor="k", linewidth=0.35, zorder=4, label=f"detected (n = {int((~cen).sum())})")
    ax.scatter(loc.easting[cen], loc.northing[cen], s=20, facecolor=es.C_REF, edgecolor="k", linewidth=0.8, zorder=3, marker="x", label=f"censored (n = {int(cen.sum())})")
    ax.set_xlim(e0, e1)
    ax.set_ylim(n0, n1)
    ax.set_aspect("equal")
    ax.set_xlabel("Easting UTM 18S (km)")
    ax.set_ylabel("Northing UTM 18S (km)")
    ef.utm_km_ticks(ax, explicit_ticks=True)
    panel(ax, "a")
    legendmm(fig, 17, 10, ax.get_legend_handles_labels()[0], ncol=1, handletextpad=0.3, labelspacing=0.3)
    ax = axmm(fig, 83, 22, 87, 84)
    positions, centers, labels, data, censored_box = [], [], [], [], []
    pos = 0
    for a in CENSORED_METALS:
        p0 = pos
        for estado in ["detected", "censored"]:
            vals = df[(df.analyte == a) & (df.censored == (estado == "censored"))]["dist_any_working_m"].dropna()
            positions.append(pos)
            data.append(vals.to_numpy())
            censored_box.append(estado == "censored")
            pos += 1
        centers.append((p0 + pos - 1) / 2)
        labels.append(a)
        pos += 1.0
    bp = ax.boxplot(data, positions=positions, widths=0.75, patch_artist=True, showfliers=False, medianprops=dict(color="k", lw=1.25))
    for patch, is_cen in zip(bp["boxes"], censored_box):
        patch.set_facecolor(blend(es.C_REF if is_cen else es.C_CENSORED, 0.45))
        patch.set_edgecolor("k")
        if is_cen:
            patch.set_hatch("///")                    # pattern in addition to colour (greyscale reading)
    ax.set_xticks(centers)
    ax.set_xticklabels(labels)
    ax.set_xlim(positions[0] - 1.0, positions[-1] + 1.0)
    ax.set_ylabel("distance to nearest mine working (m)")
    ax.grid(True, axis="y", color="#dedbd6", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    panel(ax, "b")
    h = [mpatches.Patch(facecolor=blend(es.C_CENSORED, 0.45), edgecolor="k", label="detected"),
         mpatches.Patch(facecolor=blend(es.C_REF, 0.45), edgecolor="k", hatch="///", label="censored")]
    legendmm(fig, 126.5, 10, h, loc="upper center", ncol=2, handletextpad=0.5)
    return finish(fig, "Fig2", W2)


# ============================================================================================= Fig3: plate diagram
def _node(ax, x, y, label, kind="latent", w=13.0, h=9.0):
    face = "#d9d9d9" if kind in ("data", "const") else "white"
    if kind == "const":
        ax.add_patch(mpatches.Rectangle((x - w / 2, y - h / 2), w, h, fc=face, ec="k", lw=0.8, zorder=3))
    else:
        ax.add_patch(mpatches.Ellipse((x, y), w, h, fc=face, ec="k", lw=0.8, zorder=3))
        if kind == "det":
            ax.add_patch(mpatches.Ellipse((x, y), w - 1.8, h - 1.8, fc="none", ec="k", lw=0.6, zorder=4))
    ax.text(x, y, label, ha="center", va="center", fontsize=FS, zorder=5)


def _edge(ax, p, q, rp, rq):
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    u = d / np.hypot(*d)

    def cut(r):
        a, b = r
        return 1.0 / np.sqrt((u[0] / a) ** 2 + (u[1] / b) ** 2)

    ax.add_patch(mpatches.FancyArrowPatch(p + u * (cut(rp) + 0.2), q - u * (cut(rq) + 0.6), arrowstyle="-|>", mutation_scale=7, lw=0.7, color="k",
                                          shrinkA=0, shrinkB=0, zorder=2))


def fig3():
    v18 = NOTATION == "v18"
    mu = r"$\mu_i$" if v18 else r"$\eta_i$"
    ystar = r"$y_i^{*}$" if v18 else r"$y_i$"
    ystar_t = r"y_i^{*}" if v18 else r"y_i"
    comp = r"$m_i$" if v18 else r"$c_i$"
    comp_t = r"m_i" if v18 else r"c_i"
    fig = figure(W2, 122)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W2)
    ax.set_ylim(0, 122)
    ax.axis("off")
    N = {}

    def put(name, x, y, label, kind="latent", w=13.0, h=9.0):
        N[name] = (x, y, w / 2, h / 2)
        _node(ax, x, y, label, kind, w, h)

    def link(a, b):
        pa, pb = N[a], N[b]
        _edge(ax, pa[:2], pb[:2], pa[2:], pb[2:])

    def note(x, y, s, ha="center", va="center", spacing=1.25):
        ax.text(x, y, s, ha=ha, va=va, fontsize=FS, linespacing=spacing, zorder=6)

    # global nodes, outside the plate
    put("stot", 108, 112, r"$\sigma_{\mathrm{tot}}$", w=14)
    note(108, 117.2, "HalfNormal(0.7)", va="bottom")
    put("rho", 146, 112, r"$\rho$")
    note(146, 117.2, "Beta(2, 2)", va="bottom")
    put("sf", 34, 95, r"$\sigma_f$", "det", w=14)
    note(25.5, 95, r"$\sigma_{\mathrm{tot}}\,\rho^{1/2}$", ha="right")
    put("sn", 158, 89, r"$\sigma_n$", "det", w=14)
    note(150, 87, r"$\sigma_{\mathrm{tot}}(1-\rho)^{1/2}$", ha="right")
    put("s", 9, 76, r"$s$", "data", w=10)
    note(9, 70.5, "coordinates", va="top")
    put("ell", 55, 76, r"$\ell_1,\ell_2$", w=15)
    note(55, 70.5, "InvGamma", va="top")
    put("f", 29, 72, r"$f$", w=15)
    note(22, 65, "Gaussian process\nMatérn 5/2", ha="center", va="top")
    put("b0", 72, 82, r"$\beta_0$", w=12)
    note(72, 87.5, r"N($\bar{y}$, 0.7$^2$)", va="bottom")
    put("beta", 91, 82, r"$\boldsymbol{\beta}$", w=12)
    note(91, 87.5, "N(0, 0.5$^2$)", va="bottom")
    put("bbg", 110, 82, r"$b_{\mathrm{bg}}$", w=13)
    note(110, 87.5, "N(0, 0.5$^2$)", va="bottom")
    put("ltau", 134, 72, r"$\log\tau$", w=13)
    note(126.5, 72, "N(0, 0.5$^2$)", ha="right")
    # plate
    ax.add_patch(mpatches.FancyBboxPatch((48, 3), 123, 57, boxstyle="round,pad=0,rounding_size=2", fc="none", ec="k", lw=0.9, zorder=1))
    note(168.5, 4.5, r"$i = 1,\ldots,n$   ($n = 114$)", ha="right", va="bottom")
    put("x", 62, 40, r"$\mathbf{x}_i$", "data", w=12)
    note(62, 34.5, "covariates", va="top")
    put("z", 62, 20, r"$z_i$", "data", w=12)
    note(62, 14.5, "background", va="top")
    put("mu", 90, 33, mu, "det", w=13)
    note(88, 26.5, r"$\beta_0+\mathbf{x}_i^{\mathrm{T}}\boldsymbol{\beta}$" + "\n" + r"$+\,b_{\mathrm{bg}}z_i+f(s_i)$", ha="left", va="top", spacing=1.6)
    put("sdi", 134, 48, r"$\sigma_i$", "det", w=13)
    note(126.5, 46.5, rf"$\sigma_n\exp(\log\tau\,{comp_t})$", ha="right")
    put("m", 160, 48, comp, "data", w=11)
    note(160, 42.5, "composite", va="top")
    put("ystar", 134, 29, ystar, w=13)
    note(141.5, 29, "latent\nlog-conc.", ha="left")
    put("v", 134, 12, r"$v_i$", "data", w=13)
    note(126.5, 11, "detected: interval of width " + r"$\delta$" + "\n" + rf"censored: ${ystar_t}<\ln$ LOD", ha="right", spacing=1.8)
    put("lim", 158, 16.5, r"LOD, $\delta$", "const", w=16, h=7.5)
    for a, b in [("stot", "sf"), ("rho", "sf"), ("stot", "sn"), ("rho", "sn"), ("sf", "f"), ("ell", "f"), ("s", "f"), ("f", "mu"), ("b0", "mu"),
                 ("beta", "mu"), ("bbg", "mu"), ("x", "mu"), ("z", "mu"), ("sn", "sdi"), ("ltau", "sdi"), ("m", "sdi"), ("mu", "ystar"),
                 ("sdi", "ystar"), ("ystar", "v"), ("lim", "v")]:
        link(a, b)
    # node key
    lx, ly = 4.0, 25.0
    for k, (lab, face, det) in enumerate([("latent", "white", False), ("deterministic", "white", True), ("data", "#d9d9d9", False)]):
        y = ly - 7 * k
        ax.add_patch(mpatches.Ellipse((lx + 3, y), 6, 4.2, fc=face, ec="k", lw=0.7))
        if det:
            ax.add_patch(mpatches.Ellipse((lx + 3, y), 4.4, 2.8, fc="none", ec="k", lw=0.5))
        ax.text(lx + 7.5, y, lab, fontsize=FS, va="center")
    return finish(fig, "Fig3", W2)


# ============================================================================================= Fig4: prior predictive
def _stats_invgamma_rvs(alpha, beta, rng):
    return beta / rng.gamma(alpha, 1.0)


def _prior_predictive_concentrations(ctx, analyte, sd_beta, sd_sigma, sd_beta0, ell_params, n_sim=400, seed=20260906):
    xy, cov, is_bg = ctx["xy"], ctx["cov"], ctx["is_bg"]
    g = ctx["df"][ctx["df"].analyte == analyte].set_index("location_id").loc[ctx["loc"].index]
    value = g["value"].to_numpy(float)
    censored = g["censored"].to_numpy(bool)
    y_bar = float(np.mean(np.log(value[~censored])))
    rng = np.random.default_rng(seed)
    out = np.empty((n_sim, len(xy)))
    for s in range(n_sim):
        beta0 = rng.normal(y_bar, sd_beta0)
        beta = rng.normal(0, sd_beta, size=cov.shape[1])
        b_bg = rng.normal(0, sd_beta)
        ell = np.array([_stats_invgamma_rvs(ell_params["alpha"], ell_params["beta"], rng),
                        _stats_invgamma_rvs(ell_params["alpha"], ell_params["beta"], rng)])
        sigma_tot = abs(rng.normal(0, sd_sigma))
        rho = rng.beta(2, 2)
        eta, sn = sigma_tot * np.sqrt(rho), sigma_tot * np.sqrt(1 - rho)
        a = xy / ell
        K = eta ** 2 * sb._matern52(((a[:, None] - a[None]) ** 2).sum(-1), ell)
        K[np.diag_indices(len(xy))] += 1e-8
        f = np.linalg.cholesky(K) @ rng.standard_normal(len(xy))
        out[s] = beta0 + cov @ beta + b_bg * is_bg.astype(float) + f + rng.standard_normal(len(xy)) * sn
    return np.exp(out)


def fig4():
    ctx = mw._context()
    ell_params, _, _ = sb.ell_prior_params(ctx["xy"])
    metals = ["Hg", "Pb", "As", "Ba", "Cd"]
    pp = {a: _prior_predictive_concentrations(ctx, a, sb.SD_BETA, sb.SD_SIGMA, sb.SD_BETA0, ell_params) for a in metals}
    fig = figure(W1, 106)
    ax = axmm(fig, 14, 50, 66, 51)
    axr = axmm(fig, 14, 27, 66, 20)
    styles = {"Hg": "-", "Pb": "--", "As": "-.", "Ba": ":", "Cd": (0, (5, 1, 1, 1, 1, 1))}      # pattern + colour
    for a in metals:
        ax.hist(np.log10(pp[a].ravel()), bins=60, histtype="step", density=True, color=es.METAL_COLOR[a], lw=1.1, ls=styles[a], label=f"{a} prior")
    ax.axvline(np.log10(1e6), color="k", lw=1.6, ls=(0, (1, 1)), label=r"physical bound, $10^6$ mg kg$^{-1}$")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("prior predictive density")
    for k, a in enumerate(metals):
        o = np.log10(ctx["df"][ctx["df"].analyte == a]["value"].dropna())
        axr.plot(np.sort(o), np.full(len(o), k), "|", color=es.METAL_COLOR[a], ms=5.5, mew=0.8)
    axr.set_ylim(-0.7, 4.7)
    axr.set_yticks(range(5))
    axr.set_yticklabels(metals)
    axr.set_ylabel("observed")
    axr.set_xlim(ax.get_xlim())
    plt.setp(ax.get_xticklabels(), visible=False)
    axr.set_xlabel(r"concentration, $\log_{10}$ (mg kg$^{-1}$)")
    h = ax.get_legend_handles_labels()[0]
    legendmm(fig, 3, 16, h[:-1], ncol=3, handlelength=2.4, handletextpad=0.4, columnspacing=0.9, labelspacing=0.4)
    legendmm(fig, 3, 6, h[-1:], handlelength=2.4, handletextpad=0.4)
    return finish(fig, "Fig4", W1)


# ============================================================================================= Fig5: site traces
def fig5():
    fig = figure(W2, 176, constrained_layout=True)
    axes = fig.subplots(5, 2)
    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.03, wspace=0.05, hspace=0.03)
    cols = [es.C_CENSORED, es.C_SUB_GP, es.C_KRIGING, "#8c6bb1"]
    for i, m in enumerate(v16_ppc.ORDER):
        idata = v16_ppc.load_idata(m)
        for j, (var, lab) in enumerate([("eta", r"$\sigma_f$"), ("sigma_n", r"$\sigma_n$")]):
            ax = axes[i, j]
            v = idata.posterior[var].values
            for c in range(v.shape[0]):
                ax.plot(v[c], color=cols[c % 4], lw=0.45)
            ax.set_ylabel(f"{m}: {lab}" if j == 0 else lab)
            ax.set_title(rf"$\hat{{R}}$ = {float(az.rhat(idata, var_names=[var])[var].values):.4f}", loc="right", fontsize=FS, pad=2)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(3))
    for j, letter in enumerate(["(a)", "(b)"]):
        axes[0, j].set_title(letter, loc="left", fontweight="bold", fontsize=FS, pad=2)
    fig.supxlabel("iteration (after warm-up)", fontsize=FS)
    return finish(fig, "Fig5", W2)


# ============================================================================================= Fig6: stress-test traces
def fig6():
    stress = OUT / "a2_stress_test"
    fig = figure(W1, 96, constrained_layout=True)
    axes = fig.subplots(2, 1, sharex=True)
    for ax, tag, letter in [(axes[0], "baseline_std", "a"), (axes[1], "censored_std", "b")]:
        vals = az.from_netcdf(stress / f"As_{tag}.nc").posterior["eta"].values
        for c in range(vals.shape[0]):
            ax.plot(vals[c], lw=0.5)
        ax.set_title(f"({letter})", loc="left", fontweight="bold", fontsize=FS, pad=2)
        ax.grid(True, axis="y", color="#dedbd6", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
    fig.supylabel(r"$\sigma_f$", fontsize=FS)
    axes[1].set_xlabel("iteration (after warm-up)")
    return finish(fig, "Fig6", W1)


# ============================================================================================= Fig7: posterior predictive check
PPC_LABEL = {"median_log": r"median of detected $\log c$", "sd_log": r"SD of detected $\log c$", "max_log": r"maximum of detected $\log c$",
             "pct_censored": "censored (%)"}


def fig7():
    ppc = pd.read_csv(OUT / "v16_ppc" / "TABLE_PPC_final.csv")
    fig = figure(W2, 110)
    geo = {"median_log": (14, 70, 70, 33), "sd_log": (100, 70, 70, 33), "max_log": (14, 23, 70, 33), "pct_censored": (100, 23, 70, 33)}
    for (st, g), letter in zip(geo.items(), "abcd"):
        ax = axmm(fig, *g)
        d = ppc[ppc.statistic == st].set_index("analyte")
        mets = [m for m in v16_ppc.ORDER if m in d.index]
        for i, m in enumerate(mets):
            r = d.loc[m]
            ax.hlines(i, r.rep_ci95_low, r.rep_ci95_high, color=blend(es.C_REF, 0.55), lw=2.4, zorder=2)
            ax.plot(r.observed, i, marker="o" if r.compatible else "X", ms=5 if r.compatible else 7,
                    color=es.C_CENSORED if r.compatible else es.C_SUB_GP, mec="k", mew=0.4, zorder=3, ls="none")
        ax.set_yticks(range(len(mets)))
        ax.set_yticklabels(mets if st != "sd_log" else [])
        ax.invert_yaxis()
        ax.set_xlabel(PPC_LABEL[st])
        ax.grid(True, axis="x", color="#dedbd6", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        panel(ax, letter)
    h = [mlines.Line2D([], [], color=blend(es.C_REF, 0.55), lw=2.4, label="95% replicated interval"),
         mlines.Line2D([], [], marker="o", color=es.C_CENSORED, mec="k", mew=0.4, ls="none", label="observed, compatible"),
         mlines.Line2D([], [], marker="X", ms=7, color=es.C_SUB_GP, mec="k", mew=0.4, ls="none", label="observed, incompatible")]
    legendmm(fig, 87, 7, h, loc="center", ncol=3, handletextpad=0.5, columnspacing=1.6)
    return finish(fig, "Fig7", W2)


# ============================================================================================= Fig8: coverage
MODEL_EN = {"censored GP": "censored GP", "GP with L/2": r"GP with $L/2$", "ordinary kriging L/2": r"kriging with $L/2$"}


def fig8():
    full = pd.read_csv(FIG / "TABLE_H6_MAIN_con_kriging.csv")
    metals = ["As", "Hg", "Pb"]
    fig = figure(W1, 92)
    ax = axmm(fig, 16, 37, 64, 51)
    for model in MODEL_EN:
        for metal in metals:
            s = full[(full.model == model) & (full.metal == metal)].groupby("level")["picp95"].mean().sort_index()
            if s.empty:
                continue
            ax.plot(s.index * 100, s.values, ls=es.MODEL_LINESTYLE[model], lw=1.2, color=es.MODEL_COLOR[model],
                    marker=es.METAL_MARKER[metal], ms=4.8, mec="k", mew=0.35)
    ax.axhline(0.95, color="k", lw=0.9, ls=(0, (7, 3)))
    ax.set_xlabel("imposed censoring (%)")
    ax.set_ylabel("empirical 95% coverage")
    ax.set_xticks([20, 40, 60, 80])
    ax.grid(True, axis="y", color="#dedbd6", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    h_model = [mlines.Line2D([], [], color=es.MODEL_COLOR[m], ls=es.MODEL_LINESTYLE[m], lw=1.4, label=MODEL_EN[m]) for m in MODEL_EN]
    h_model.append(mlines.Line2D([], [], color="k", ls=(0, (7, 3)), lw=0.9, label="nominal 0.95"))
    h_metal = [mlines.Line2D([], [], color="0.35", marker=es.METAL_MARKER[m], ms=4.8, mec="k", mew=0.35, lw=0, label=m) for m in metals]
    legendmm(fig, 3, 24, h_model, handlelength=2.6, handletextpad=0.5, labelspacing=0.35)
    legendmm(fig, 60, 24, h_metal, handletextpad=0.3, labelspacing=0.35)
    return finish(fig, "Fig8", W1)


# ============================================================================================= Fig9: SBC ranks
def fig9():
    rk, n_total, tab = v16_ppc.sbc_table()
    fig = figure(W2, 58, constrained_layout=True)
    axes = fig.subplots(1, 5, sharey=True)
    lab = {"eta": r"$\sigma_f$", "ell_0": r"$\ell_1$", "ell_1": r"$\ell_2$", "sigma_n": r"$\sigma_n$", "beta0": r"$\beta_0$"}
    for k, (ax, p) in enumerate(zip(axes, lab)):
        ax.hist(rk[p].to_numpy() / n_total, bins=10, range=(0, 1), color=es.C_CENSORED, edgecolor="k", lw=0.4)
        ax.axhline(len(rk) / 10, color="k", lw=1.0, ls="--")
        r = tab[tab.param == p].iloc[0]
        ptxt = "p < 0.001" if r.p_value < 0.001 else f"p = {r.p_value:.3f}"
        ax.set_title("(" + "abcde"[k] + ") " + lab[p] + "\n" + rf"$\chi^2$ = {r.chi2:.1f}" + "\n" + ptxt, fontsize=FS, linespacing=1.3)
        ax.set_xticks([0, 0.5, 1])
    axes[0].set_ylabel("replicates")
    fig.supxlabel("normalised rank", fontsize=FS)
    return finish(fig, "Fig9", W2)


# ============================================================================================= maps (Fig10, Fig11, Fig12)
def maps_data():
    """Map arrays exactly as published: mercury from the strengthened fit, cadmium with L = LOD."""
    D = M.load()
    mp = dict(D["mp"])
    hg = np.load(OUT / "springer_r2" / "posterior_maps_Hg_refuerzo.npz")
    for k in ["mean", "median", "sd_f", "sd_y", "p_agri", "p_resid"]:
        mp[f"Hg_{k}"] = hg[f"Hg_{k}"]
    r50 = np.load(OUT / "flip_ld_cd" / "maps_50m.npz")
    mp["Cd_median"], mp["Cd_mean"] = r50["median"], r50["median"]
    mp["Cd_sd_y"], mp["Cd_sd_f"] = r50["sd_y"], r50["sd_y"]
    mp["Cd_p_agri"], mp["Cd_p_resid"] = r50["p_agri"], r50["p_resid"]
    D2 = dict(D)
    D2["mp"] = mp
    return D2


def base_map(D, ax, ylabel=True):
    """Hillshade, waste dumps, place names, km ticks, scale bar and north arrow. Rasterised layers: background and data image."""
    e0, e1, n0, n1 = D["extent"]
    ax.set_xlim(e0, e1)
    ax.set_ylim(n0, n1)
    ax.set_aspect("equal")
    ax.add_patch(mpatches.Rectangle((e0, n0), e1 - e0, n1 - n0, fc="white", ec="none", zorder=0.2))
    if D["hill"] is not None:
        ax.imshow(D["hill"], cmap="gray", extent=(e0, e1, n0, n1), origin="lower", alpha=0.18, zorder=1, interpolation="bilinear")
    ax.set_rasterization_zorder(2.5)
    w = D["work"]
    if "feature_type" in w:
        wd = w[w.feature_type == "waste_dump"]
        ax.scatter(wd.easting, wd.northing, marker="x", s=18, c="#1a1a1a", linewidth=0.9, zorder=6)
    for nm, (px, py) in D["places"].items():
        ax.annotate(nm, (px, py), fontsize=FS, ha="center", va="center", zorder=8, color="#111111",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none"))
    hv_e, hv_n = D["hv"]
    ax.scatter([hv_e], [hv_n], marker="*", s=90, facecolor="#f5d90a", edgecolor="k", linewidth=0.5, zorder=9)
    ax.annotate("Huancavelica", (hv_e, hv_n), xytext=(0, -9), textcoords="offset points", fontsize=FS, fontweight="bold", ha="center", va="top", zorder=9,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#333333", lw=0.4))
    ef.utm_km_ticks(ax, explicit_ticks=True)
    if ylabel:
        ax.set_ylabel("Northing UTM 18S (km)")
    else:
        ax.set_yticklabels([])
    scale_bar_km(ax, 0.05)
    north(ax, 0.90, 0.86, 0.055)


def _map_legend(fig, x, y, frac, contour=False, loc="upper center", ncol=4):
    h = [mpatches.Patch(facecolor="white", edgecolor="k", hatch="////", label=f"extrapolation ({100 * frac:.1f}%)"),
         mlines.Line2D([], [], marker="o", mfc="none", mec="k", mew=0.5, ms=4, ls="none", label="sampling locations"),
         mlines.Line2D([], [], marker="x", color="#1a1a1a", mew=0.9, ms=5, ls="none", label="waste dumps")]
    if contour:
        h.insert(1, mlines.Line2D([], [], color="k", lw=1.0, label=r"contour $P = 0.5$"))
    legendmm(fig, x, y, h, loc=loc, ncol=ncol, handletextpad=0.5, columnspacing=1.4)


def _mean_and_uncertainty_springer(D, analyte, stem):
    """(a) posterior median concentration, (b) predictive SD of a new observation on the natural-log scale."""
    mp, sh = D["mp"], D["shape"]
    e0, e1, n0, n1 = D["extent"]
    med = mp[f"{analyte}_median"].reshape(sh)
    sdy = mp[f"{analyte}_sd_y"].reshape(sh)
    thr = M.ECA_AGRI[analyte]
    fig = figure(W2, 168)
    axes = {"a": axmm(fig, 19, 46, 58, 116), "b": axmm(fig, 101, 46, 58, 116)}
    for letter, arr in [("a", med), ("b", sdy)]:
        ax = axes[letter]
        base_map(D, ax, ylabel=(letter == "a"))
        kw = dict(extent=(e0, e1, n0, n1), origin="lower", zorder=2, interpolation="bilinear", alpha=0.85)
        if letter == "a":
            im = ax.imshow(arr, cmap=ef.CMAP_MAG, norm=LogNorm(vmin=max(arr.min(), 1e-3), vmax=arr.max()), **kw)
        else:
            im = ax.imshow(arr, cmap="cividis", **kw)
        frac = M.extrapolation_overlay(ax, D)
        panel(ax, letter)
        left = 19 if letter == "a" else 101
        cax = axmm(fig, left, 24, 58, 3.2)
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.solids.set_alpha(1.0)
        if letter == "a":
            cb.set_label(f"posterior median of {analyte} (mg kg" + r"$^{-1}$)")
            cb.ax.axvline(thr, color="k", lw=1.8)
            cb.ax.annotate(f"ECA {thr:g}", xy=(thr, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=FS)
        else:
            cb.set_label("predictive SD of a new observation (ln)")
    axes["a"].scatter(D["loc"].easting, D["loc"].northing, s=6, facecolor="none", edgecolor="k", linewidth=0.35, zorder=7)
    textmm(fig, 89, 36, "Easting UTM 18S (km)", ha="center", va="bottom")
    _map_legend(fig, 87, 9, frac, ncol=3)
    return finish(fig, stem, W2)


def fig10():
    return _mean_and_uncertainty_springer(maps_data(), "Hg", "Fig10")


def fig11():
    return _mean_and_uncertainty_springer(maps_data(), "Cd", "Fig11")


def fig12():
    D = maps_data()
    e0, e1, n0, n1 = D["extent"]
    fig = figure(W2, 168)
    for letter, key, thr, left in [("a", "p_agri", M.ECA_AGRI["Cd"], 19), ("b", "p_resid", M.ECA_RESID["Cd"], 101)]:
        p = D["mp"][f"Cd_{key}"].reshape(D["shape"])
        ax = axmm(fig, left, 46, 58, 116)
        base_map(D, ax, ylabel=(letter == "a"))
        im = ax.imshow(p, cmap=ef.CMAP_MAG, vmin=0, vmax=1, extent=(e0, e1, n0, n1), origin="lower", zorder=2, alpha=0.88, interpolation="bilinear")
        ax.contour(np.linspace(e0, e1, D["shape"][1]), np.linspace(n0, n1, D["shape"][0]), p, levels=[0.5], colors=["k"], linewidths=0.9, zorder=4)
        frac = M.extrapolation_overlay(ax, D)
        ax.scatter(D["loc"].easting, D["loc"].northing, s=6, facecolor="none", edgecolor="k", linewidth=0.35, zorder=7)
        panel(ax, letter)
        cax = axmm(fig, left, 24, 58, 3.2)
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.solids.set_alpha(1.0)
        cb.set_label(f"P(Cd > {thr:g} mg kg" + r"$^{-1}$)")
        cb.ax.axvline(0.5, color="k", lw=1.6)
        cb.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
        cb.set_ticklabels(["0", "0.25", "0.5", "0.75", "1"])
    textmm(fig, 89, 36, "Easting UTM 18S (km)", ha="center", va="bottom")
    _map_legend(fig, 87, 9, frac, contour=True, ncol=4)
    return finish(fig, "Fig12", W2)


ALL = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7, 8: fig8, 9: fig9, 10: fig10, 11: fig11, 12: fig12}


def main(which=None):
    for k, f in ALL.items():
        if which and k not in which:
            continue
        print(f"== Fig{k}", flush=True)
        f()


if __name__ == "__main__":
    main({int(a) for a in sys.argv[1:]} or None)
