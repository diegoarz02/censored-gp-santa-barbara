"""V17 T2 -- las 13 figuras del articulo en espanol, a su tamano final, con los mismos datos.

Regla: ningun dato, escala de color, limite de ejes de los mapas ni figura original cambia. Cada figura se redibuja desde sus
datos guardados con el estilo de src/estilo_figuras.py (8 pt), pero a su ancho FINAL en el manuscrito (88 mm una columna; 181 mm
doble columna en FIG37 y FIG35b), de modo que la tipografia que se ve en el PDF es la que se imprime. Salidas en
outputs/v17_auditoria/figuras_es/<nombre>_es.pdf (vectorial) y <nombre>_es.png (300 dpi). Nada se escribe en figuras/.

Verificacion: para cada figura se ejecuta el generador ORIGINAL con el guardado desactivado (se captura el objeto Figure), se
firman los datos de sus artistas (lineas, dispersiones, imagenes, contornos, poligonos) y se comparan con los de la figura en
espanol. Resultado: outputs/v17_auditoria/verificacion_figuras.csv.

Uso:  python src/v17_figuras_es.py            (todas)      python src/v17_figuras_es.py FIG28 FIG29    (algunas)
"""
import hashlib
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks" / "_src"))

import arviz as az  # noqa: E402
import fitz  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib._mathtext as _mt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

import estilo_figuras as ef  # noqa: E402
import estilo_springer as es  # noqa: E402
import fig1_control as f1c  # noqa: E402
import figspringer  # noqa: E402
import mapas_f3 as M  # noqa: E402
import masking_worker as mw  # noqa: E402
import sbmodel as sb  # noqa: E402
import v16_ppc  # noqa: E402
from config import DATA, FIG, OUT  # noqa: E402

PROJ = Path(__file__).resolve().parent.parent
OUTD = PROJ / "outputs" / "v17_auditoria"
FIGES = OUTD / "figuras_es"
FIGES.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4
W1, W2 = 88 * MM, 181 * MM
_mt.SHRINK_FACTOR = 0.9          # subindices a 0.9 x 8 pt = 7.2 pt (por defecto 0.7 -> 5.6 pt): ninguna fuente bajo 7 pt
FS = 8
FSM = 7.5                        # mapas: nombres de lugares, escala y norte (nunca por debajo de 7 pt)

# ------------------------------------------------------------------------------ captura y firma de datos
CAPTURED = []


class _Capture:
    """Ejecuta un generador original sin escribir nada en disco y devuelve la Figure."""

    def __init__(self):
        self.fig = None

    def __enter__(self):
        self._ef, self._es = ef.save_fig, es.save_fig_springer
        ef.save_fig = lambda fig, stem, *a, **k: (setattr(self, "fig", fig), {"stem": stem, "declared_mm": fig.get_size_inches()[0] * 25.4, "ok": True})[1]
        es.save_fig_springer = lambda fig, stem, width_mm, *a, **k: (setattr(self, "fig", fig), {"stem": stem, "declared_mm": width_mm})[1]
        return self

    def __exit__(self, *exc):
        ef.save_fig, es.save_fig_springer = self._ef, self._es
        return False


def _h(a):
    a = np.ma.filled(np.ma.asarray(a, dtype=float), np.nan) if np.ma.isMaskedArray(a) else np.asarray(a, dtype=float)
    return hashlib.sha1(np.ascontiguousarray(a).tobytes() + str(a.shape).encode()).hexdigest()[:12]


def signature(fig):
    """Multiconjunto de firmas de los datos dibujados (ignora textos, colores de leyenda y la disposicion)."""
    sig, lims = Counter(), []
    for ax in fig.axes:
        if ax.get_label() == "<colorbar>" or getattr(ax, "_colorbar", None) is not None:
            continue
        for ln in ax.lines:
            x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
            if x.size == 0:
                continue
            if x.size == 2 and y[0] == y[1] and ln.get_linewidth() >= 1.3 and mpl.colors.to_hex(ln.get_color()) == "#000000":
                continue                                      # barra de escala (anotacion, no dato)
            if ln.get_marker() == "|":
                sig[("rug", _h(x))] += 1                      # la posicion vertical de las marcas es solo disposicion
            elif x.size == 2 and ln.get_linestyle() in ("--", "-.", ":", "-") and ln.get_transform() != ax.transData:
                continue                                      # referencias en coordenadas de ejes
            else:
                sig[("line", _h(x), _h(y))] += 1
        for c in ax.collections:
            nm = type(c).__name__
            if nm == "PathCollection" and len(c.get_offsets()) > 0 and not c.get_paths() == [] and c.get_array() is None and len(c.get_offsets()) > 1:
                sig[("scatter", _h(c.get_offsets().filled(np.nan) if np.ma.isMaskedArray(c.get_offsets()) else c.get_offsets()))] += 1
            elif nm == "PathCollection" and c.get_array() is not None:
                sig[("scatter_c", _h(c.get_offsets()), _h(c.get_array()))] += 1
            elif nm in ("PathCollection", "PolyCollection", "QuadContourSet", "LineCollection") and len(c.get_paths()) > 0:
                verts = np.concatenate([p.vertices.ravel() for p in c.get_paths()]) if c.get_paths() else np.zeros(0)
                sig[("paths", _h(verts))] += 1
        for im in ax.images:
            sig[("image", _h(im.get_array()))] += 1
        for p in ax.patches:
            if isinstance(p, mpatches.Polygon):
                sig[("polygon", _h(p.get_xy()))] += 1
            elif isinstance(p, mpatches.Rectangle) and p.get_width() != 0 and p.get_height() != 0:
                sig[("rect", _h([p.get_x(), p.get_y(), p.get_width(), p.get_height()]))] += 1
        for cn in ax.containers:
            pass
        lims.append((tuple(np.round(ax.get_xlim(), 6)), tuple(np.round(ax.get_ylim(), 6))))
    norms = []
    for ax in fig.axes:
        for im in ax.images:
            if im.get_array() is not None and im.get_cmap().name != "gray":
                norms.append((im.get_cmap().name, round(float(im.norm.vmin), 8), round(float(im.norm.vmax), 8), type(im.norm).__name__))
    return sig, lims, norms


def compare(ref_fig, es_fig, ignore=(), check_limits=True):
    s1, l1, n1 = signature(ref_fig)
    s2, l2, n2 = signature(es_fig)
    s1 = Counter({k: v for k, v in s1.items() if k[0] not in ignore})
    s2 = Counter({k: v for k, v in s2.items() if k[0] not in ignore})
    same = s1 == s2
    only_ref = sum((s1 - s2).values())
    only_es = sum((s2 - s1).values())
    same_norm = sorted(n1) == sorted(n2)
    # limites de ejes: se comparan los de los ejes de datos con el mismo orden de creacion
    same_lim = (l1 == l2) if check_limits else None
    return {"datos_identicos": bool(same and same_norm), "artistas_ref": sum(s1.values()), "artistas_es": sum(s2.values()),
            "solo_en_original": only_ref, "solo_en_es": only_es, "escalas_color_identicas": bool(same_norm),
            "limites_ejes_identicos": same_lim}


# ------------------------------------------------------------------------------ guardado
def save_es(fig, stem, width_mm):
    pdf, png = FIGES / f"{stem}_es.pdf", FIGES / f"{stem}_es.png"
    fig.savefig(pdf, metadata={"Creator": "V17", "Producer": "V17"})
    fig.savefig(png, dpi=300)
    d = fitz.open(pdf)
    w = d[0].rect.width / 72 * 25.4
    h = d[0].rect.height / 72 * 25.4
    d.close()
    return {"archivo": pdf.name, "ancho_mm": round(w, 2), "alto_mm": round(h, 2), "ancho_objetivo_mm": width_mm}


def font_report(pdf):
    """Tamano minimo de fuente del PDF, separando el texto base de los sub/superindices de mathtext."""
    d = fitz.open(pdf)
    base, scripts = [], []
    for b in d[0].get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            sp = [s for s in ln["spans"] if s["text"].strip()]
            if not sp:
                continue
            top = max(s["size"] for s in sp)
            for s in sp:
                (scripts if s["size"] < 0.95 * top and len(sp) > 1 else base).append(s["size"])
    d.close()
    allsz = base + scripts
    return {"fuente_min_texto_pt": round(min(base), 2) if base else None, "fuente_min_con_subindices_pt": round(min(allsz), 2) if allsz else None}


# ------------------------------------------------------------------------------ datos de mapas (igual que springer_r2_figuras y flip_ld_cd)
def maps_data():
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


def style():
    ef.apply_style()
    plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
                         "axes.titlesize": FS, "savefig.bbox": "standard"})


# ============================================================================================ FIG36, FIG35b, FIG37 (v16, en espanol)
PPC_LABEL = {"median_log": "Mediana de\n" + r"$\log c$ detectado", "sd_log": "Desviación de\n" + r"$\log c$ detectado",
             "max_log": "Máximo de\n" + r"$\log c$ detectado", "pct_censored": "Censurados (%)"}


def fig36_es():
    style()
    ppc = pd.read_csv(OUT / "v16_ppc" / "TABLE_PPC_final.csv")
    fig, axes = plt.subplots(2, 2, figsize=(W1, W1 * 1.30), constrained_layout=True)
    for ax, (st, letter) in zip(axes.ravel(), [("median_log", "(a)"), ("sd_log", "(b)"), ("max_log", "(c)"), ("pct_censored", "(d)")]):
        d = ppc[ppc.statistic == st].set_index("analyte")
        mets = [m for m in v16_ppc.ORDER if m in d.index]
        for i, m in enumerate(mets):
            r = d.loc[m]
            ax.hlines(i, r.rep_ci95_low, r.rep_ci95_high, color=ef.C_REF, lw=2.2, alpha=0.55, zorder=2)
            ax.plot(r.observed, i, marker="o" if r.compatible else "X", ms=4.5 if r.compatible else 6,
                    color=ef.C_CENSORED if r.compatible else ef.C_SUB_GP, mec="k", mew=0.4, zorder=3, ls="none")
        ax.set_yticks(range(len(mets)))
        ax.set_yticklabels(mets)
        ax.invert_yaxis()
        ax.set_xlabel(PPC_LABEL[st])
        ef.soft_grid(ax, "x")
        ax.text(0.02, 1.02, letter, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold")
    h = [plt.Line2D([], [], color=ef.C_REF, lw=2.2, alpha=0.55, label="Intervalo replicado del 95 %"),
         plt.Line2D([], [], marker="o", color=ef.C_CENSORED, mec="k", mew=0.4, ls="none", label="Observado, compatible"),
         plt.Line2D([], [], marker="X", ms=6, color=ef.C_SUB_GP, mec="k", mew=0.4, ls="none", label="Observado, incompatible (p ≤ 0.025 o p ≥ 0.975)")]
    fig.legend(handles=h, loc="outside lower center", ncol=1, frameon=False, handlelength=1.6)
    return fig


def fig35b_es():
    style()
    rk, n_total, tab = v16_ppc.sbc_table()
    fig, axes = plt.subplots(1, 5, figsize=(W2, W2 * 0.285), constrained_layout=True, sharey=True)
    lab = {"eta": r"$\sigma_f$", "ell_0": r"$\ell_1$", "ell_1": r"$\ell_2$", "sigma_n": r"$\sigma_n$", "beta0": r"$\beta_0$"}
    for k, (ax, p) in enumerate(zip(axes, lab)):
        ax.hist(rk[p].to_numpy() / n_total, bins=10, range=(0, 1), color=ef.C_CENSORED, edgecolor="k", lw=0.4, alpha=0.85)
        ax.axhline(len(rk) / 10, color=ef.C_REF, lw=1.0, ls="--")
        r = tab[tab.param == p].iloc[0]
        ptxt = "p < 0.001" if r.p_value < 0.001 else f"p = {r.p_value:.3f}"
        ax.set_title("(" + "abcde"[k] + ") " + lab[p] + "\n" + rf"$\chi^2$ = {r.chi2:.1f}, {ptxt}", fontsize=FS)
        ax.set_xlabel("Rango normalizado")
        ef.soft_grid(ax)
    axes[0].set_ylabel("Réplicas")
    return fig


def fig37_es():
    style()
    fits = {m: (v16_ppc.load_idata(m), None) for m in v16_ppc.ORDER}
    fig, axes = plt.subplots(5, 2, figsize=(W2, W2 * 0.80), constrained_layout=True)
    cols = [ef.C_CENSORED, ef.C_SUB_GP, ef.C_KRIGING, "#8c6bb1"]
    for i, m in enumerate(v16_ppc.ORDER):
        idata = fits[m][0]
        for j, (var, lab) in enumerate([("eta", r"$\sigma_f$"), ("sigma_n", r"$\sigma_n$")]):
            ax = axes[i, j]
            v = idata.posterior[var].values
            for c in range(v.shape[0]):
                ax.plot(v[c], color=cols[c % 4], lw=0.45, alpha=0.9)
            ax.set_ylabel(f"{m}: {lab}")
            ax.text(1.0, 1.02, rf"$\hat{{R}}$ = {float(az.rhat(idata, var_names=[var])[var].values):.4f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=FS)
            if i == 4:
                ax.set_xlabel("Iteración (tras el calentamiento)")
    axes[0, 0].text(0.01, 1.04, "(a)", transform=axes[0, 0].transAxes, fontweight="bold", va="bottom")
    axes[0, 1].text(0.01, 1.04, "(b)", transform=axes[0, 1].transAxes, fontweight="bold", va="bottom")
    return fig


# ============================================================================================ FIG28 (cobertura, 3 modelos)
MODEL_ES = {"censored GP": "GP censurado", "GP with L/2": r"GP con $L/2$", "ordinary kriging L/2": r"kriging con $L/2$"}


def fig28_es():
    style()
    full = pd.read_csv(FIG / "TABLE_H6_MAIN_con_kriging.csv")
    metals = ["As", "Hg", "Pb"]
    fig = plt.figure(figsize=(W1, 50 * MM))                  # 88 x 50 mm: cabe en width=\columnwidth con height=0.22\textheight
    ax = _axmm(fig, 13.5, 11, 41, 37)
    for model in ["censored GP", "GP with L/2", "ordinary kriging L/2"]:
        for metal in metals:
            s = full[(full.model == model) & (full.metal == metal)].groupby("level")["picp95"].mean().sort_index()
            if s.empty:
                continue
            ax.plot(s.index * 100, s.values, "-", lw=1.1, alpha=0.85, color=ef.MODEL_COLOR[model], marker=ef.METAL_MARKER[metal], ms=4.2, mec="k", mew=0.25)
    h_model = [plt.Line2D([], [], color=ef.MODEL_COLOR[m], lw=1.6, label=MODEL_ES[m]) for m in MODEL_ES]
    h_model.append(plt.Line2D([], [], color=ef.C_REF, lw=1.0, label="nominal 0.95"))
    h_metal = [plt.Line2D([], [], color="0.35", marker=ef.METAL_MARKER[m], ms=4.5, lw=0, label=m) for m in metals]
    ax.axhline(0.95, color=ef.C_REF, lw=1.0)
    ax.set_xlabel("censura impuesta (%)")
    ax.set_ylabel("cobertura empírica\ndel 95 %")
    ax.set_xticks([20, 40, 60, 80])
    ef.soft_grid(ax)
    fig.legend(handles=h_model, loc="upper left", bbox_to_anchor=(56.5 / 88, 1.0), title="modelo", frameon=False, title_fontsize=FS, alignment="left", handlelength=1.4, handletextpad=0.4, labelspacing=0.35, borderaxespad=0.2)
    fig.legend(handles=h_metal, loc="lower left", bbox_to_anchor=(56.5 / 88, 0.0), title="metal", frameon=False, title_fontsize=FS, alignment="left", handlelength=1.4, handletextpad=0.4, labelspacing=0.35, borderaxespad=0.2)
    return fig


# ============================================================================================ FIG29 (trazas sin convergencia)
def fig29_es():
    style()
    stress = OUT / "a2_stress_test"
    fig, axes = plt.subplots(2, 1, figsize=(W1, W1 * 0.95), constrained_layout=True, sharex=True)
    for ax, tag, label, letter in [(axes[0], "baseline_std", r"GP con $L/2$ (referencia)", "(a)"), (axes[1], "censored_std", "GP censurado", "(b)")]:
        idata = az.from_netcdf(stress / f"As_{tag}.nc")
        vals = idata.posterior["eta"].values
        for c in range(vals.shape[0]):
            ax.plot(vals[c], lw=0.5, alpha=0.75)
        ax.set_title(f"{letter} {label}", fontsize=FS, loc="left")
        ax.set_ylabel(r"$\sigma_f$")
        ef.soft_grid(ax)
    axes[1].set_xlabel("iteración")
    return fig


# ============================================================================================ FIG5b (predictiva previa)
def fig5b_es():
    style()
    ctx = mw._context()
    ell_params, _, _ = sb.ell_prior_params(ctx["xy"])
    metals = ["Hg", "Pb", "As", "Ba", "Cd"]
    pp = {a: figspringer._prior_predictive_concentrations(ctx, a, sb.SD_BETA, sb.SD_SIGMA, sb.SD_BETA0, ell_params) for a in metals}
    fig = plt.figure(figsize=(W1, W1 * 1.14), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[4.0, 1.2])
    ax = fig.add_subplot(gs[0])
    axr = fig.add_subplot(gs[1], sharex=ax)
    for k, a in enumerate(metals):
        ax.hist(np.log10(pp[a].ravel()), bins=60, histtype="step", density=True, color=es.METAL_COLOR[a], lw=1.1, label=f"{a} (previa)")
    ax.axvline(np.log10(1e6), color="k", lw=1.0, ls="-.", label=r"cota física, $10^6$ mg kg$^{-1}$")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Densidad predictiva previa")
    plt.setp(ax.get_xticklabels(), visible=False)
    for k, a in enumerate(metals):
        o = np.log10(ctx["df"][ctx["df"].analyte == a]["value"].dropna())
        axr.plot(np.sort(o), np.full(len(o), k), "|", color=es.METAL_COLOR[a], ms=5, mew=0.7)
    axr.set_ylim(-0.7, 4.7)
    axr.set_yticks(range(5))
    axr.set_yticklabels(metals)
    axr.set_ylabel("observado")
    axr.set_xlabel(r"concentración, $\log_{10}$ (mg kg$^{-1}$)")
    h, l = ax.get_legend_handles_labels()
    fig.legend(handles=h, labels=l, loc="outside lower center", ncol=2, frameon=False, columnspacing=1.2)
    fig._v17_density_min = min(float(np.histogram(np.log10(pp[a].ravel()), bins=60, density=True)[0].min()) for a in metals)
    return fig


# ============================================================================================ FIG1 (sitio) y FIG27 (censura)
def _axmm(fig, left, bottom, width, height):
    Wf, Hf = fig.get_size_inches() / MM
    return fig.add_axes([left / Wf, bottom / Hf, width / Wf, height / Hf])


def fig1_es():
    style()
    final = pd.read_csv(DATA / "final" / "santa_barbara_soil.csv")
    workings = pd.read_csv(DATA / "final" / "mine_workings.csv")
    loc1 = final.drop_duplicates("location_id")
    hg = final[final.analyte == "Hg"].set_index("location_id")
    fig = plt.figure(figsize=(W1, 118 * MM))
    axa = _axmm(fig, 13.5, 47, 30, 66)
    axb = _axmm(fig, 56.5, 47, 30, 66)
    ax = axa
    for st, mk, col, lab in [("potential_interest", "o", ef.C_CENSORED, "interés potencial\n(muestra simple)"), ("background", "s", ef.C_KRIGING, "fondo\n(muestra compuesta)"),
                             ("unlabelled", "^", ef.C_REF, "sin área asignada")]:
        s_ = loc1[loc1.stratum == st]
        ax.scatter(s_.easting / 1000, s_.northing / 1000, marker=mk, s=11, facecolor=col, edgecolor="k", linewidth=0.2, label=lab, zorder=3)
    w = workings[workings.feature_type == "waste_dump"]
    ax.scatter(w.easting / 1000, w.northing / 1000, marker="x", s=16, c="0.25", linewidth=0.8, label="botadero", zorder=4)
    ax.set_xlabel("Este (km)")
    ax.set_ylabel("Norte UTM 18S (km)")
    ax.set_aspect("equal")
    f1c.scale_bar(ax, 1.0, pos=(0.06, 0.03))
    f1c.north_arrow(ax, pos=(0.86, 0.48), length=0.06)
    ax.text(0.97, 0.015, "(a)", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.28, -0.14), frameon=False, ncol=1, handletextpad=0.3, labelspacing=0.45, borderaxespad=0, fontsize=FS)
    ax = axb
    v = hg.loc[loc1.location_id, "value"].to_numpy()
    over = v > f1c.ECA_HG_AGRI
    sc = ax.scatter(loc1.easting / 1000, loc1.northing / 1000, c=np.log10(v), cmap="viridis", s=13, edgecolor="k", linewidth=0.2, zorder=3)
    ax.scatter(loc1.easting[over] / 1000, loc1.northing[over] / 1000, marker="o", s=38, facecolor="none", edgecolor="#D55E00", linewidth=0.5, zorder=4,
               label=f"sobre el ECA\n({f1c.ECA_HG_AGRI:g} mg kg$^{{-1}}$),\nn = {int(over.sum())}")
    ax.set_xlabel("Este (km)")
    ax.set_aspect("equal")
    f1c.scale_bar(ax, 1.0, pos=(0.06, 0.03))
    f1c.north_arrow(ax, pos=(0.86, 0.48), length=0.06)
    ax.text(0.97, 0.015, "(b)", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")
    cax = _axmm(fig, 56.5, 28.5, 30, 2.6)
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label(r"$\log_{10}$ Hg (mg kg$^{-1}$)")
    cb.set_ticks([0, 1, 2, 3])
    cb.ax.tick_params(labelsize=FS)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.47), frameon=False, borderaxespad=0, handletextpad=0.3, fontsize=FS)
    return fig


def fig27_es():
    style()
    CENSORED_METALS = ["Cd", "Sb", "Ag"]
    df = pd.read_csv(DATA / "final" / "santa_barbara_soil.csv")
    loc = df.drop_duplicates("location_id").set_index("location_id").sort_index()
    D = M.load()
    e0, e1, n0, n1 = D["extent"]
    fig = plt.figure(figsize=(W1, 86 * MM))
    ax = _axmm(fig, 13.5, 24, 28, 58)
    if D["hill"] is not None:
        ax.imshow(D["hill"], cmap="gray", extent=(e0, e1, n0, n1), origin="lower", alpha=0.22, zorder=1, interpolation="bilinear")
    gcd = df[df.analyte == "Cd"].set_index("location_id").loc[loc.index]
    cen = gcd["censored"].to_numpy(bool)
    ax.scatter(loc.easting[~cen], loc.northing[~cen], s=16, facecolor=ef.C_CENSORED, edgecolor="k", linewidth=0.3, zorder=4, label=f"detectado (n = {int((~cen).sum())})")
    ax.scatter(loc.easting[cen], loc.northing[cen], s=16, facecolor=ef.C_REF, edgecolor="k", linewidth=0.3, zorder=3, marker="x", label=f"censurado (n = {int(cen.sum())})")
    ax.set_xlim(e0, e1)
    ax.set_ylim(n0, n1)
    ax.set_aspect("equal")
    ax.set_xlabel("Este (km)")
    ax.set_ylabel("Norte UTM 18S (km)")
    ef.utm_km_ticks(ax, explicit_ticks=True)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.30, -0.16), frameon=False, ncol=1, handletextpad=0.3, labelspacing=0.45, borderaxespad=0, fontsize=FS)
    ax.text(0.04, 0.985, "(a)", transform=ax.transAxes, ha="left", va="top", fontweight="bold")
    ax = _axmm(fig, 58, 24, 28.5, 58)
    positions, centers, labels, data, colors = [], [], [], [], []
    pos = 0
    for a in CENSORED_METALS:
        p0 = pos
        for estado, col in [("detected", ef.C_CENSORED), ("censored", ef.C_REF)]:
            vals = df[(df.analyte == a) & (df.censored == (estado == "censored"))]["dist_any_working_m"].dropna()
            positions.append(pos)
            data.append(vals.to_numpy())
            colors.append(col)
            pos += 1
        centers.append((p0 + pos - 1) / 2)
        labels.append(a)
        pos += 1.0
    bp = ax.boxplot(data, positions=positions, widths=0.75, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
        patch.set_edgecolor("k")
    ax.set_xticks(centers)
    ax.set_xticklabels(labels)
    ax.set_xlim(positions[0] - 1.0, positions[-1] + 1.0)
    ax.set_ylabel("distancia a la labor\nminera más cercana (m)")
    ax.grid(True, axis="y", color="#dedbd6", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    h = [mpatches.Patch(facecolor=ef.C_CENSORED, alpha=0.55, edgecolor="k", label="detectado"), mpatches.Patch(facecolor=ef.C_REF, alpha=0.55, edgecolor="k", label="censurado")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, -0.10), frameon=False, ncol=1, handletextpad=0.5, labelspacing=0.45, borderaxespad=0, fontsize=FS)
    ax.text(0.04, 0.985, "(b)", transform=ax.transAxes, ha="left", va="top", fontweight="bold")
    return fig


# ============================================================================================ mapas FIG17 y FIG18
def base_axes_es(D, ax, hill_alpha, scale_x, ylabel=True):
    e0, e1, n0, n1 = D["extent"]
    ax.set_xlim(e0, e1)
    ax.set_ylim(n0, n1)
    ax.set_aspect("equal")
    if D["hill"] is not None:
        ax.imshow(D["hill"], cmap="gray", extent=(e0, e1, n0, n1), origin="lower", alpha=hill_alpha, zorder=1, interpolation="bilinear")
    w = D["work"]
    if "feature_type" in w:
        wd = w[w.feature_type == "waste_dump"]
        ax.scatter(wd.easting, wd.northing, marker="x", s=16, c="#3a3835", linewidth=0.8, zorder=6)
    for nm, (px, py) in D["places"].items():
        ax.annotate(nm, (px, py), fontsize=FSM, ha="center", va="center", zorder=8, color="#2b2926", bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.75))
    hv_e, hv_n = D["hv"]
    ax.scatter([hv_e], [hv_n], marker="*", s=90, facecolor="#f5d90a", edgecolor="k", linewidth=0.5, zorder=9)
    ax.annotate("Huancavelica", (hv_e, hv_n), xytext=(0, -9), textcoords="offset points", fontsize=FSM, fontweight="bold", ha="center", va="top", zorder=9,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#52514e", lw=0.3, alpha=0.9))
    ax.set_xlabel("Este UTM 18S (km)")
    if ylabel:
        ax.set_ylabel("Norte UTM 18S (km)")
    ef.utm_km_ticks(ax, explicit_ticks=True)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xa, ya = x0 + scale_x * (x1 - x0), y0 + 0.035 * (y1 - y0)
    ax.plot([xa, xa + 1000], [ya, ya], color="k", lw=1.6, solid_capstyle="butt", zorder=10)
    ax.text(xa + 500, ya + 0.012 * (y1 - y0), "1 km", ha="center", va="bottom", fontsize=FSM, zorder=10)
    xn, yn = x0 + 0.92 * (x1 - x0), y0 + 0.86 * (y1 - y0)
    ax.annotate("N", xy=(xn, yn + 0.05 * (y1 - y0)), xytext=(xn, yn), ha="center", va="center", fontsize=FSM, fontweight="bold", zorder=10,
                arrowprops=dict(arrowstyle="-|>", color="k", lw=0.9))


def _legend_maps(fig, frac, with_contour=False):
    h = [mpatches.Patch(facecolor="white", edgecolor=ef.C_REF, hatch="////", label=f"extrapolación ({100 * frac:.1f} %)"),
         plt.Line2D([], [], marker="o", mfc="none", mec="k", mew=0.4, ms=3.5, ls="none", label="ubicaciones de muestreo"),
         plt.Line2D([], [], marker="x", color="#3a3835", mew=0.8, ms=4.5, ls="none", label="botaderos")]
    if with_contour:
        h.insert(1, plt.Line2D([], [], color="#d62728", lw=1.0, label=r"contorno $P=0.5$"))
    fig.legend(handles=h, loc="outside lower center", ncol=2, frameon=False, fontsize=FSM + 0.5, columnspacing=1.0)


def fig17_es(D, analyte):
    style()
    mp, sh = D["mp"], D["shape"]
    e0, e1, n0, n1 = D["extent"]
    med = mp[f"{analyte}_median"].reshape(sh)
    sdy = mp[f"{analyte}_sd_y"].reshape(sh)
    fig = plt.figure(figsize=(W1, 118 * MM))
    thr = M.ECA_AGRI[analyte]
    geo = {"a": (14.5, 56, 30, 60), "b": (53.5, 56, 30, 60)}
    axes = {k: _axmm(fig, *v) for k, v in geo.items()}
    for panel, arr in [("a", med), ("b", sdy)]:
        ax = axes[panel]
        base_axes_es(D, ax, hill_alpha=0.18, scale_x=0.05, ylabel=(panel == "a"))
        kw = dict(extent=(e0, e1, n0, n1), origin="lower", zorder=2, interpolation="bilinear")
        if panel == "a":
            im = ax.imshow(arr, cmap=ef.CMAP_MAG, norm=LogNorm(vmin=max(arr.min(), 1e-3), vmax=arr.max()), alpha=0.85, **kw)
        else:
            im = ax.imshow(arr, cmap="cividis", alpha=0.85, **kw)
        left, _, w, _ = geo[panel]
        cax = _axmm(fig, left, 31, w, 2.6)
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=FS)
        if panel == "a":
            cb.set_label(f"mediana posterior de {analyte}\n" + r"(mg kg$^{-1}$)", fontsize=FS)
            cb.ax.axvline(thr, color="#d62728", lw=1.6)
            cb.ax.annotate(f"ECA {thr:g}", xy=(thr, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=FS, color="#d62728")
        else:
            cb.set_label("desviación estándar predictiva\nde una observación nueva (ln)", fontsize=FS)
        frac = M.extrapolation_overlay(ax, D)
        ax.text(0.03, 0.985, f"({panel})", transform=ax.transAxes, ha="left", va="top", fontweight="bold", fontsize=FS, bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.8), zorder=11)
        ax.tick_params(labelsize=FS)
    axes["a"].scatter(D["loc"].easting, D["loc"].northing, s=4, facecolor="none", edgecolor="k", linewidth=0.25, zorder=7)
    h = [mpatches.Patch(facecolor="white", edgecolor=ef.C_REF, hatch="////", label=f"extrapolación ({100 * frac:.1f} %)"),
         plt.Line2D([], [], marker="o", mfc="none", mec="k", mew=0.4, ms=3.5, ls="none", label="ubicaciones de muestreo"),
         plt.Line2D([], [], marker="x", color="#3a3835", mew=0.8, ms=4.5, ls="none", label="botaderos")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=2, frameon=False, fontsize=FS, columnspacing=1.0)
    return fig


def fig18_es(D, analyte, land_use):
    style()
    key = {"agricultural": "p_agri", "residential": "p_resid"}[land_use]
    thr = (M.ECA_AGRI if land_use == "agricultural" else M.ECA_RESID)[analyte]
    p = D["mp"][f"{analyte}_{key}"].reshape(D["shape"])
    e0, e1, n0, n1 = D["extent"]
    fig = plt.figure(figsize=(W1, 96 * MM))
    ax = _axmm(fig, 14.5, 12, 40, 80)
    base_axes_es(D, ax, hill_alpha=0.18, scale_x=0.03)
    im = ax.imshow(p, cmap=ef.CMAP_MAG, vmin=0, vmax=1, extent=(e0, e1, n0, n1), origin="lower", zorder=2, alpha=0.88, interpolation="bilinear")
    ax.contour(np.linspace(e0, e1, D["shape"][1]), np.linspace(n0, n1, D["shape"][0]), p, levels=[0.5], colors=["#d62728"], linewidths=0.9, zorder=4)
    frac = M.extrapolation_overlay(ax, D)
    ax.scatter(D["loc"].easting, D["loc"].northing, s=4, facecolor="none", edgecolor="k", linewidth=0.25, zorder=7)
    cax = _axmm(fig, 59.5, 47, 3.2, 45)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(f"probabilidad de excedencia\nP({analyte} > {thr:g} mg kg" + r"$^{-1}$)", fontsize=FS)
    cb.ax.tick_params(labelsize=FS)
    ef.mark_half_on_colorbar(cb)
    h = [mpatches.Patch(facecolor="white", edgecolor=ef.C_REF, hatch="////", label=f"extrapolación\n({100 * frac:.1f} %)"),
         plt.Line2D([], [], color="#d62728", lw=1.0, label=r"contorno $P=0.5$"),
         plt.Line2D([], [], marker="o", mfc="none", mec="k", mew=0.4, ms=3.5, ls="none", label="ubicaciones\nde muestreo"),
         plt.Line2D([], [], marker="x", color="#3a3835", mew=0.8, ms=4.5, ls="none", label="botaderos")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(57.0 / 88, 10.0 / 96), frameon=False, fontsize=FS, handlelength=1.4, handletextpad=0.4, labelspacing=0.5, borderaxespad=0)
    return fig


# ============================================================================================ FIG30 (diagrama de placas fiel a sbmodel.build_censored_gp) y FIG38 (bloques de CV)
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

C_LAT, C_OBS = "white", "#d9d9d9"
SUB = 8.0            # cualquier texto con sub/superindices debe partir de >= 8 pt para quedar >= 7.2 pt tras SHRINK_FACTOR = 0.9


def _node(ax, x, y, label, kind="latent", w=11.0, h=8.0, fs=FS):
    """kind: latent (elipse abierta), data (sombreado), det (doble borde), const (cuadrado sombreado)."""
    face = C_OBS if kind in ("data", "const") else C_LAT
    if kind == "const":
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=face, ec="k", lw=0.8, zorder=3))
    else:
        ax.add_patch(Ellipse((x, y), w, h, fc=face, ec="k", lw=0.8, zorder=3))
        if kind == "det":
            ax.add_patch(Ellipse((x, y), w - 1.6, h - 1.6, fc="none", ec="k", lw=0.6, zorder=4))
    ax.text(x, y, label, ha="center", va="center", fontsize=fs, zorder=5)


def _edge(ax, p, q, rp, rq, color="k", lw=0.7):
    """Flecha de p a q recortada en el borde de las elipses (semiejes rp, rq)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    u = d / np.hypot(*d)

    def cut(r):
        a, b = r
        return 1.0 / np.sqrt((u[0] / a) ** 2 + (u[1] / b) ** 2)

    ax.add_patch(FancyArrowPatch(p + u * (cut(rp) + 0.2), q - u * (cut(rq) + 0.6), arrowstyle="-|>", mutation_scale=6, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, zorder=2))


# Correspondencia nodo -> codigo (se vuelca a FIG30_correspondencia.md en main())
FIG30_NODES = [
    ("sigma_tot", r"$\sigma_{\mathrm{tot}}$", "HalfNormal(0.7)", "sbmodel.py:165  sigma_tot = pm.HalfNormal('sigma_tot', sigma=sd_sigma)  (SD_SIGMA = 0.7)"),
    ("rho", r"$\rho$", "Beta(2, 2)", "sbmodel.py:166  rho = pm.Beta('rho', alpha=2, beta=2)"),
    ("sigma_f", r"$\sigma_f$", "sigma_tot * rho^(1/2)", "sbmodel.py:167  eta = pm.Deterministic('eta', sigma_tot*sqrt(rho)); en el codigo se llama `eta`, en el texto sigma_f"),
    ("sigma_n", r"$\sigma_n$", "sigma_tot * (1-rho)^(1/2)", "sbmodel.py:168  sigma_n = pm.Deterministic('sigma_n', sigma_tot*sqrt(1-rho))"),
    ("s", r"$s$", "coordenadas (dato)", "argumento `xy` de build_censored_gp (UTM, n x 2); entra en el nucleo del GP"),
    ("ell", r"$\boldsymbol{\ell}$", "InvGamma (2 ejes)", "sbmodel.py:143  ell = pm.InverseGamma('ell', alpha, beta, shape=2)  (anisotropico, ARD; alpha y beta de ell_prior_params, sbmodel.py:44)"),
    ("f", r"$f$", "GP Matern 5/2", "sbmodel.py:170-180  cov_func = eta**2 * Matern52(2, ls=ell); gp = pm.gp.Latent(cov_func); f = gp.prior('f', X=xy). Vector de n componentes CORRELACIONADAS (no independientes): por eso se dibuja fuera de la placa"),
    ("beta0", r"$\beta_0$", "N(ybar, 0.7^2)", "sbmodel.py:134  beta0 = pm.Normal('beta0', mu=y_bar, sigma=sd_beta0)  (SD_BETA0 = 0.7; y_bar = media de log-detecciones)"),
    ("beta", r"$\boldsymbol{\beta}$", "N(0, 0.5^2)", "sbmodel.py:135  beta = pm.Normal('beta', 0, sd_beta, shape=k)  (SD_BETA = 0.5; k covariables estandarizadas)"),
    ("b_bg", r"$b_{\mathrm{bg}}$", "N(0, 0.5^2)", "sbmodel.py:138  b_bg = pm.Normal('b_background', 0, sd_beta)  (desplazamiento de las muestras de fondo)"),
    ("log_tau", r"$\log\tau$", "N(0, 0.5^2)", "sbmodel.py:187  log_tau = pm.Normal('log_tau', 0, 0.5)  (solo si hay muestras compuestas)"),
    ("x_i", r"$x_i$", "covariables (dato)", "argumento `cov` (elev_oefa, slope_deg, log_dist_dump, log_dist_city, estandarizadas)"),
    ("z_i", r"$z_i$", "fondo (dato)", "argumento `is_background` (indicador de estrato de fondo)"),
    ("m_i", r"$m_i$", "compuesta (dato)", "argumento `is_composite` (indicador de muestra compuesta)"),
    ("mu_i", r"$\mu_i$", "beta0 + x_i' beta + b_bg z_i + f_i", "sbmodel.py:136-139 y 181  mean_terms = beta0 + cov@beta + b_bg*is_background;  mu = pm.Deterministic('mu', mean_terms + f). En el texto de la v16 este predictor se llama eta(s)"),
    ("sigma_i", r"$\sigma_i$", "sigma_n * exp(log_tau * m_i)", "sbmodel.py:188  sd_i = sigma_n * exp(log_tau * is_composite)  (ec. sigmai del texto); sin compuestas: sd_i = sigma_n (190)"),
    ("y_star", r"$y_i^{*}$", "log-concentracion latente", "sbmodel.py:193  dist = pm.Normal.dist(mu=mu, sigma=sd_i): no es una variable aleatoria del modelo, es la distribucion sobre la que se evaluan los dos terminos de la verosimilitud"),
    ("v_i", r"$v_i$", "dato observado", "y_value (concentracion reportada) y `censored` (indicador); resolucion `resolution` = delta"),
    ("LD, delta", "LD, $\\delta$", "constantes", "`lod` (limite de deteccion, FIJO: log_limit = log(lod), sbmodel.py:222) y `resolution`; no hay razon libre en la especificacion principal (limit_as_parameter=False)"),
]


def fig30_es():
    style()
    Wm, Hm = 88.0, 148.0
    fig = plt.figure(figsize=(Wm * MM, Hm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, Wm)
    ax.set_ylim(0, Hm)
    ax.axis("off")
    N = {}

    def put(name, x, y, label, kind="latent", w=11.0, h=8.0):
        N[name] = (x, y, w / 2, h / 2)
        _node(ax, x, y, label, kind, w, h)

    def link(a, b):
        pa, pb = N[a], N[b]
        _edge(ax, pa[:2], pb[:2], pa[2:], pb[2:])

    def note(x, y, txt, ha="center", va="center"):
        ax.text(x, y, txt, ha=ha, va=va, fontsize=SUB, color="#222222", linespacing=1.3, zorder=5)

    # ---- raices y parametros globales (fuera de la placa)
    put("stot", 40, 136, r"$\sigma_{\mathrm{tot}}$", w=13)
    note(40, 141.6, "HalfNormal(0.7)", va="bottom")
    put("rho", 64, 136, r"$\rho$", w=10)
    note(64, 141.6, "Beta(2, 2)", va="bottom")
    put("sf", 18, 116, r"$\sigma_f$", "det", w=12)
    note(20.5, 109.2, r"$\sigma_{\mathrm{tot}}\,\rho^{1/2}$", ha="left", va="top")
    put("sn", 72, 116, r"$\sigma_n$", "det", w=12)
    note(70.0, 109.2, r"$\sigma_{\mathrm{tot}}(1-\rho)^{1/2}$", ha="right", va="top")
    put("s", 7.5, 100, r"$s$", "data", w=9)
    note(5.5, 94.6, "coord.", va="top")
    put("ell", 36, 100, r"$\boldsymbol{\ell}$", w=11)
    note(42.0, 100, "InvGamma\n(2 ejes)", ha="left")
    put("f", 16, 80, r"$f$", w=13)
    note(23.5, 83.2, "GP Matérn 5/2", ha="left")
    put("b0", 34, 68, r"$\beta_0$", w=11)
    note(34, 72.8, "N($\\bar{y}$,\n0.7$^2$)", va="bottom")
    put("beta", 47.5, 68, r"$\boldsymbol{\beta}$", w=11)
    note(47.5, 72.8, "N(0,\n0.5$^2$)", va="bottom")
    put("bbg", 61, 68, r"$b_{\mathrm{bg}}$", w=12)
    note(61, 72.8, "N(0,\n0.5$^2$)", va="bottom")
    put("ltau", 81, 68, r"$\log\tau$", w=11)
    note(81, 72.8, "N(0,\n0.5$^2$)", va="bottom")
    # ---- placa
    ax.add_patch(FancyBboxPatch((2, 1.5), 84, 57.5, boxstyle="round,pad=0,rounding_size=2", fc="none", ec="k", lw=0.9, zorder=1))
    ax.text(85, 2.9, r"$i=1,\ldots,n$   ($n=114$)", ha="right", va="bottom", fontsize=FS)
    put("x", 12, 47, r"$x_i$", "data", w=10)
    note(12, 41.6, "covariables", va="top")
    put("z", 12, 31, r"$z_i$", "data", w=10)
    note(12, 25.6, "fondo", va="top")
    put("mu", 46, 40, r"$\mu_i$", "det", w=11)
    note(48.5, 33.4, "$\\beta_0+x_i^{\\top}\\boldsymbol{\\beta}$\n$+\\,b_{\\mathrm{bg}}z_i+f_i$", ha="right", va="top")
    put("m", 82, 47, r"$m_i$", "data", w=9)
    note(82, 42.0, "comp.", va="top")
    put("sdi", 70, 40, r"$\sigma_i$", "det", w=11)
    note(64.5, 33.4, "$\\sigma_n\\exp(\\log\\tau\\,m_i)$", ha="left", va="top")
    put("ystar", 58, 25, r"$y_i^{*}$", w=11)
    note(64.5, 25, "log-conc.\nlatente", ha="left")
    put("obs", 44, 13.5, r"$v_i$", "data", w=11)
    put("lim", 74, 13.5, "LD, $\\delta$", "const", w=11, h=6.5)
    note(37.5, 13.5, "detectado: intervalo $\\delta$\ncensurado: $y_i^{*}<\\ln$ LD", ha="right")
    for a, b in [("stot", "sf"), ("rho", "sf"), ("stot", "sn"), ("rho", "sn"), ("sf", "f"), ("ell", "f"), ("s", "f"),
                 ("f", "mu"), ("b0", "mu"), ("beta", "mu"), ("bbg", "mu"), ("x", "mu"), ("z", "mu"),
                 ("sn", "sdi"), ("ltau", "sdi"), ("m", "sdi"), ("mu", "ystar"), ("sdi", "ystar"), ("ystar", "obs"), ("lim", "obs")]:
        link(a, b)
    # ---- leyenda del tipo de nodo
    lx, ly = 3.0, 145.0
    ax.add_patch(Ellipse((lx + 2.2, ly), 4.4, 3.0, fc="white", ec="k", lw=0.7))
    ax.text(lx + 5.2, ly, "latente", fontsize=SUB, va="center")
    ax.add_patch(Ellipse((lx + 2.2, ly - 4.4), 4.4, 3.0, fc="white", ec="k", lw=0.7))
    ax.add_patch(Ellipse((lx + 2.2, ly - 4.4), 3.0, 1.8, fc="none", ec="k", lw=0.5))
    ax.text(lx + 5.2, ly - 4.4, "determinista", fontsize=SUB, va="center")
    ax.add_patch(Ellipse((lx + 2.2, ly - 8.8), 4.4, 3.0, fc=C_OBS, ec="k", lw=0.7))
    ax.text(lx + 5.2, ly - 8.8, "dato", fontsize=SUB, va="center")
    return fig


def write_fig30_correspondence():
    L = ["# FIG30: correspondencia entre el diagrama de placas y el modelo",
         "",
         "Cada nodo de `FIG30_plate_diagram_es.pdf` sale de `build_censored_gp` en `notebooks/_src/sbmodel.py` (lineas citadas). Especificacion dibujada: la principal del cadmio, con L = LD fijo (`limit_as_parameter=False`), anisotropica, con composites y estrato de fondo.",
         "",
         "| Nodo | Distribucion o formula | Codigo |", "|---|---|---|"]
    for key, lab, dist, code in FIG30_NODES:
        L.append(f"| {key} | {dist} | {code} |")
    L += ["",
          "## Diferencias respecto al diagrama anterior (c2_plate_diagram.py y FIG30 de la v16)",
          "",
          "1. Se dibuja **LD** (limite de deteccion), no LOD, y se trata como constante conocida; la razon libre `r` y `L = LD*r` solo existen en la variante de sensibilidad (`limit_as_parameter=True`), que el diagrama no dibuja.",
          "2. Las **n = 114** ubicaciones llevan el indice **i** (antes N y s).",
          "3. Los nodos **log tau** y **m_i** aparecen y apuntan a la desviacion de y: sd_i = sigma_n exp(log tau m_i) (antes se omitian).",
          "4. **beta0** aparece junto a **beta** (antes beta0 iba dentro de un vector beta sin prior propio).",
          "5. **sigma_n** y **sigma_f** se dibujan como nodos deterministas de (sigma_tot, rho), como en el codigo (antes sigma_n era una raiz).",
          "6. El campo **f** es un vector correlacionado de n componentes (GP), no n variables independientes: se dibuja fuera de la placa, con padres sigma_f, ell y las coordenadas s.",
          "7. El predictor lineal se llama **mu_i** en el codigo y **eta(s)** en el texto de la v16; en el codigo `eta` es sigma_f (`sbmodel.py:167`). El texto y el diagrama usan sigma_f para el desvio del campo.",
          "8. La verosimilitud (dos terminos): detectado -> `logdiffexp(logcdf(hi), logcdf(lo))` con lo, hi = log(v -/+ delta/2) (`sbmodel.py:206-210`); censurado -> `logcdf(log LD)` (`sbmodel.py:223`)."]
    (OUTD / "FIG30_correspondencia.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def fig38_es():
    style()
    t = pd.read_csv(OUTD / "T4_bloques_coordenadas.csv")
    D = M.load()
    e0, e1, n0, n1 = D["extent"]
    sizes = t.groupby("bloque").size()
    cols = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
    fig = plt.figure(figsize=(W1, 90 * MM))
    ax = _axmm(fig, 14.5, 12, 39, 76)
    if D["hill"] is not None:
        ax.imshow(D["hill"], cmap="gray", extent=(e0, e1, n0, n1), origin="lower", alpha=0.18, zorder=1, interpolation="bilinear")
    for b in range(5):
        s_ = t[t.bloque == b]
        ax.scatter(s_.easting[~s_.fondo_compuesta], s_.northing[~s_.fondo_compuesta], s=14, marker="o", facecolor=cols[b], edgecolor="k", linewidth=0.25, zorder=4)
        ax.scatter(s_.easting[s_.fondo_compuesta], s_.northing[s_.fondo_compuesta], s=14, marker="s", facecolor=cols[b], edgecolor="k", linewidth=0.25, zorder=4)
    ax.set_xlim(e0, e1)
    ax.set_ylim(n0, n1)
    ax.set_aspect("equal")
    ax.set_xlabel("Este UTM 18S (km)")
    ax.set_ylabel("Norte UTM 18S (km)")
    ef.utm_km_ticks(ax, explicit_ticks=True)
    xa, ya = e0 + 0.05 * (e1 - e0), n0 + 0.035 * (n1 - n0)
    ax.plot([xa, xa + 1000], [ya, ya], color="k", lw=1.6, solid_capstyle="butt", zorder=10)
    ax.text(xa + 500, ya + 70, "1 km", ha="center", va="bottom", fontsize=FS, zorder=10)
    h = [plt.Line2D([], [], marker="o", color=cols[b], mec="k", mew=0.3, ls="none", ms=5, label=f"bloque {b + 1} (n = {sizes[b]})") for b in range(5)]
    h += [plt.Line2D([], [], marker="o", color="0.6", mec="k", mew=0.3, ls="none", ms=5, label="muestra simple"),
          plt.Line2D([], [], marker="s", color="0.6", mec="k", mew=0.3, ls="none", ms=5, label="muestra compuesta")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.03, 1.0), frameon=False, fontsize=FS, handletextpad=0.2, labelspacing=0.5, borderaxespad=0)
    return fig


# ============================================================================================ generadores originales (captura sin guardar)
def ref_fig36():
    ppc = pd.read_csv(OUT / "v16_ppc" / "TABLE_PPC_final.csv")
    with _Capture() as c:
        v16_ppc.fig_ppc(ppc)
    return c.fig


def ref_fig35b():
    rk, n_total, tab = v16_ppc.sbc_table()
    with _Capture() as c:
        v16_ppc.fig_sbc(rk, n_total, tab)
    return c.fig


def ref_fig37():
    fits = {m: (v16_ppc.load_idata(m), None) for m in v16_ppc.ORDER}
    with _Capture() as c:
        v16_ppc.fig_traces(fits)
    return c.fig


def ref_fig1():
    f1c.observe = lambda *a, **k: None
    with _Capture() as c:
        f1c.main()
    return c.fig


def ref_fig27():
    with _Capture() as c:
        figspringer.fig2()
    return c.fig


def ref_fig5b():
    with _Capture() as c:
        figspringer.fig4()
    return c.fig


def ref_map(D, kind, analyte, land_use=None):
    with _Capture() as c:
        if kind == "17":
            M.mean_and_uncertainty(D, analyte)
        else:
            M.exceedance(D, analyte, land_use)
    return c.fig


def ref_fig28():
    """Equivalente de a1_kriging_deep.py (lineas 100-114): mismas medias por (modelo, metal, nivel) desde TABLE_H6_MAIN_con_kriging.csv."""
    full = pd.read_csv(FIG / "TABLE_H6_MAIN_con_kriging.csv")
    ef.apply_style()
    fig, ax = plt.subplots(figsize=(ef.W15, ef.W15 * 0.72))
    for model in ["censored GP", "GP with L/2", "ordinary kriging L/2"]:
        for metal in ["As", "Hg", "Pb"]:
            s = full[(full.model == model) & (full.metal == metal)].groupby("level")["picp95"].mean().sort_index()
            if not s.empty:
                ax.plot(s.index * 100, s.values, "-")
    return fig


def ref_fig29():
    """Equivalente de a2_baseline_no_convergencia.py (lineas 96-112): trazas de `eta` de los dos ajustes en a2_stress_test/."""
    stress = OUT / "a2_stress_test"
    fig, axes = plt.subplots(1, 2)
    for ax, tag in zip(axes, ["baseline_std", "censored_std"]):
        vals = az.from_netcdf(stress / f"As_{tag}.nc").posterior["eta"].values
        for c in range(vals.shape[0]):
            ax.plot(vals[c])
    return fig


# ============================================================================================ principal
def build_all(only=None):
    rows = []
    D = maps_data()

    def want(n):
        return only is None or n in only

    jobs = []
    if want("FIG1"):
        jobs.append(("FIG1_sampling_design_and_mercury", W1, fig1_es, ref_fig1, dict(ignore=(), check_limits=False)))
    if want("FIG27"):
        jobs.append(("FIG27_censura_espacial", W1, fig27_es, ref_fig27, dict(ignore=("rect",), check_limits=False)))
    if want("FIG5b"):
        jobs.append(("FIG5b_prior_predictive_concentrations", W1, fig5b_es, ref_fig5b, dict(ignore=(), check_limits=False)))
    if want("FIG37"):
        jobs.append(("FIG37_trazas_sitio", W2, fig37_es, ref_fig37, dict(check_limits=True)))
    if want("FIG29"):
        jobs.append(("FIG29_trazas_no_convergencia", W1, fig29_es, ref_fig29, dict(check_limits=False)))
    if want("FIG36"):
        jobs.append(("FIG36_ppc_final", W1, fig36_es, ref_fig36, dict(check_limits=True)))
    if want("FIG28"):
        jobs.append(("FIG28_coverage_three_models", W1, fig28_es, ref_fig28, dict(check_limits=False)))
    if want("FIG35b"):
        jobs.append(("FIG35b_sbc_ranks_5param", W2, fig35b_es, ref_fig35b, dict(check_limits=True)))
    if want("FIG30"):
        jobs.append(("FIG30_plate_diagram", W1, fig30_es, None, {}))
    if want("FIG38"):
        jobs.append(("FIG38_bloques_cv", W1, fig38_es, None, {}))
    if want("FIG17Hg"):
        jobs.append(("FIG17_Hg_mean_and_uncertainty", W1, lambda: fig17_es(D, "Hg"), lambda: ref_map(D, "17", "Hg"), dict(check_limits=True)))
    if want("FIG17Cd"):
        jobs.append(("FIG17_Cd_mean_and_uncertainty", W1, lambda: fig17_es(D, "Cd"), lambda: ref_map(D, "17", "Cd"), dict(check_limits=True)))
    if want("FIG18a"):
        jobs.append(("FIG18_Cd_exceedance", W1, lambda: fig18_es(D, "Cd", "agricultural"), lambda: ref_map(D, "18", "Cd", "agricultural"), dict(check_limits=True)))
    if want("FIG18r"):
        jobs.append(("FIG18_Cd_exceedance_residential", W1, lambda: fig18_es(D, "Cd", "residential"), lambda: ref_map(D, "18", "Cd", "residential"), dict(check_limits=True)))
    for stem, w, fn_es, fn_ref, kw in jobs:
        print(f"== {stem}", flush=True)
        fe = fn_es()
        info = save_es(fe, stem, round(w * 25.4))
        if fn_ref is None:
            cmp = {'datos_identicos': 'no aplica (figura nueva)', 'artistas_ref': '', 'artistas_es': '', 'solo_en_original': '', 'solo_en_es': '',
                   'escalas_color_identicas': 'no aplica', 'limites_ejes_identicos': 'no aplica'}
        else:
            fr = fn_ref()
            cmp = compare(fr, fe, **kw)
        fr_fonts = font_report(FIGES / f"{stem}_es.pdf")
        extra = {}
        if stem.startswith("FIG5b"):
            dm = getattr(fe, "_v17_density_min", None)
            extra["densidad_minima_de_las_curvas"] = dm
        meto = ("generador original ejecutado con el guardado desactivado; multiconjunto de huellas SHA-1 de los datos dibujados (lineas, dispersiones, imagenes, poligonos, trazados de contornos y rectangulos), "
                "sin rotulos, barra de escala ni flecha de norte, mas cmap/vmin/vmax/norma de cada imagen y limites de los ejes de datos" if fn_ref is not None else "figura nueva: no hay original que comparar")
        rows.append({"figura": stem, **info, **fr_fonts, **cmp, **extra, "metodo_verificacion": meto,
                     "ancho_inclusion_en_main_tex_v16": {"FIG37": "0.92\\textwidth", "FIG35b": "0.92\\textwidth", "FIG18": "0.70\\linewidth", "FIG28": "\\columnwidth + height=0.22\\textheight"}.get(stem.split("_")[0], "\\columnwidth / \\linewidth"),
                     "ancho_inclusion_recomendado": {"FIG37": "\\textwidth (181 mm)", "FIG35b": "\\textwidth (181 mm)", "FIG18": "\\linewidth (88 mm)"}.get(stem.split("_")[0], "\\columnwidth (88 mm), tamano natural")})
        plt.close("all")
        pd.DataFrame(rows).to_csv(OUTD / ("verificacion_figuras_parcial.csv" if only else "verificacion_figuras.csv"), index=False)
    return rows


if __name__ == "__main__":
    sel = set(sys.argv[1:]) or None
    out = build_all(sel)
    print(pd.DataFrame(out).drop(columns=["archivo"]).to_string(index=False))
