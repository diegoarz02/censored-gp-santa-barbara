"""V18 -- figuras en espanol con rotulos sin repetir y a su ancho final en el main (main_FINAL_v18.tex).

No cambia datos, semillas, escalas de color ni limites de ejes: usa los mismos datos que src/v17_figuras_es.py y lo comprueba con las mismas huellas
de artistas (v17_figuras_es.compare). Salidas en outputs/v18_figuras/<nombre del main>.pdf/.png (300 dpi) y V18_REPORT.md.

Uso: python src/v18_figuras_rotulos.py [FIG1 FIG37 ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import v17_figuras_es as V  # noqa: E402
from v17_figuras_es import (FS, FSM, MM, DATA, M, OUT, az, ef, es, f1c, figspringer, mpatches, mw, sb, v16_ppc, _axmm)  # noqa: E402

PROJ = V.PROJ
OUT18 = PROJ / "outputs" / "v18_figuras"
OUT18.mkdir(parents=True, exist_ok=True)

# ancho impreso (mm) de cada figura segun main_FINAL_v18.tex
ANCHOS = {"FIG1": 75, "FIG27": 79, "FIG30": 88, "FIG5b": 75, "FIG37": 84, "FIG29": 79, "FIG36": 88, "FIG28": 88, "FIG35b": 181, "FIG17Hg": 88, "FIG17Cd": 88, "FIG18a": 72, "FIG18r": 72}
STEMS = {"FIG1": "FIG1_sampling_design_and_mercury", "FIG27": "FIG27_censura_espacial", "FIG30": "FIG30_plate_diagram", "FIG5b": "FIG5b_prior_predictive_concentrations",
         "FIG37": "FIG37_trazas_sitio", "FIG29": "FIG29_trazas_no_convergencia", "FIG36": "FIG36_ppc_final", "FIG28": "FIG28_coverage_three_models",
         "FIG35b": "FIG35b_sbc_ranks_5param", "FIG17Hg": "FIG17_Hg_mean_and_uncertainty", "FIG17Cd": "FIG17_Cd_mean_and_uncertainty",
         "FIG18a": "FIG18_Cd_exceedance", "FIG18r": "FIG18_Cd_exceedance_residential"}
ROTULOS = {}      # clave -> texto del cambio de rotulos


def save18(fig, stem):
    pdf, png = OUT18 / f"{stem}.pdf", OUT18 / f"{stem}.png"
    fig.savefig(pdf, metadata={"Creator": "V18", "Producer": "V18"})
    fig.savefig(png, dpi=300)
    import fitz
    d = fitz.open(pdf)
    w, h = d[0].rect.width / 72 * 25.4, d[0].rect.height / 72 * 25.4
    d.close()
    return round(w, 2), round(h, 2)


def _sup(fig, x_mm, y_mm, text, **kw):
    Wf, Hf = fig.get_size_inches() / MM
    return fig.text(x_mm / Wf, y_mm / Hf, text, fontsize=FS, **kw)


# ------------------------------------------------------------------------------------------------ FIG37: una columna, 5 x 2
def fig37():
    V.style()
    fits = {m: v16_ppc.load_idata(m) for m in v16_ppc.ORDER}
    fig, axes = plt.subplots(5, 2, figsize=(84 * MM, 148 * MM), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.03, wspace=0.06, hspace=0.04)
    cols = [ef.C_CENSORED, ef.C_SUB_GP, ef.C_KRIGING, "#8c6bb1"]
    for i, m in enumerate(v16_ppc.ORDER):
        idata = fits[m]
        for j, (var, lab) in enumerate([("eta", r"$\sigma_f$"), ("sigma_n", r"$\sigma_n$")]):
            ax = axes[i, j]
            v = idata.posterior[var].values
            for c in range(v.shape[0]):
                ax.plot(v[c], color=cols[c % 4], lw=0.45, alpha=0.9)
            ax.set_ylabel(f"{m}: {lab}" if j == 0 else lab)
            ax.set_title(rf"$\hat{{R}}$ = {float(az.rhat(idata, var_names=[var])[var].values):.4f}", loc="right", fontsize=FS, pad=2)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(3))
    axes[0, 0].set_title("(a)", loc="left", fontweight="bold", fontsize=FS, pad=2)
    axes[0, 1].set_title("(b)", loc="left", fontweight="bold", fontsize=FS, pad=2)
    for j, rr in enumerate(["(a)", "(b)"]):          # R-hat a la derecha y letra a la izquierda en la fila superior
        ax = axes[0, j]
        ax.set_title(rr, loc="left", fontweight="bold", fontsize=FS, pad=2)
    fig.supxlabel("Iteración (tras el calentamiento)", fontsize=FS)
    ROTULOS["FIG37"] = "«Iteración (tras el calentamiento)» 2 veces → 1 (supxlabel); «σ_n» sin repetir el nombre del metal en la columna derecha"
    return fig


# ------------------------------------------------------------------------------------------------ FIG35b
def fig35b():
    V.style()
    rk, n_total, tab = v16_ppc.sbc_table()
    fig, axes = plt.subplots(1, 5, figsize=(181 * MM, 54 * MM), constrained_layout=True, sharey=True)
    lab = {"eta": r"$\sigma_f$", "ell_0": r"$\ell_1$", "ell_1": r"$\ell_2$", "sigma_n": r"$\sigma_n$", "beta0": r"$\beta_0$"}
    for k, (ax, p) in enumerate(zip(axes, lab)):
        ax.hist(rk[p].to_numpy() / n_total, bins=10, range=(0, 1), color=ef.C_CENSORED, edgecolor="k", lw=0.4, alpha=0.85)
        ax.axhline(len(rk) / 10, color=ef.C_REF, lw=1.0, ls="--")
        r = tab[tab.param == p].iloc[0]
        ptxt = "p < 0.001" if r.p_value < 0.001 else f"p = {r.p_value:.3f}"
        ax.set_title("(" + "abcde"[k] + ") " + lab[p] + "\n" + rf"$\chi^2$ = {r.chi2:.1f}, {ptxt}", fontsize=FS)
        ef.soft_grid(ax)
    axes[0].set_ylabel("Réplicas")
    fig.supxlabel("Rango normalizado", fontsize=FS)
    ROTULOS["FIG35b"] = "«Rango normalizado» 5 veces → 1 (supxlabel); «Réplicas» 1 vez (eje y compartido)"
    return fig


# ------------------------------------------------------------------------------------------------ FIG29
def fig29():
    V.style()
    stress = OUT / "a2_stress_test"
    fig, axes = plt.subplots(2, 1, figsize=(79 * MM, 76 * MM), constrained_layout=True, sharex=True)
    for ax, tag, label, letter in [(axes[0], "baseline_std", r"GP con $L/2$ (referencia)", "(a)"), (axes[1], "censored_std", "GP censurado", "(b)")]:
        vals = az.from_netcdf(stress / f"As_{tag}.nc").posterior["eta"].values
        for c in range(vals.shape[0]):
            ax.plot(vals[c], lw=0.5, alpha=0.75)
        ax.set_title(f"{letter} {label}", fontsize=FS, loc="left")
        ef.soft_grid(ax)
    fig.supylabel(r"$\sigma_f$", fontsize=FS)
    axes[1].set_xlabel("iteración")
    ROTULOS["FIG29"] = "«σ_f» 2 veces → 1 (supylabel); «iteración» solo en el panel inferior"
    return fig


# ------------------------------------------------------------------------------------------------ FIG36
def fig36():
    fig = V.fig36_es()
    fig.axes[1].set_yticklabels([])           # (b) comparte las categorias de (a)
    ROTULOS["FIG36"] = "nombres de metal del eje y en (b) quitados (iguales a los de (a), misma fila); cada eje x tiene un rótulo distinto"
    return fig


# ------------------------------------------------------------------------------------------------ FIG5b y FIG28 (un solo eje x cada una)
def fig5b():
    V.style()
    ctx = mw._context()
    ell_params, _, _ = sb.ell_prior_params(ctx["xy"])
    metals = ["Hg", "Pb", "As", "Ba", "Cd"]
    pp = {a: figspringer._prior_predictive_concentrations(ctx, a, sb.SD_BETA, sb.SD_SIGMA, sb.SD_BETA0, ell_params) for a in metals}
    fig = plt.figure(figsize=(75 * MM, 100 * MM), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[4.0, 1.2])
    ax = fig.add_subplot(gs[0])
    axr = fig.add_subplot(gs[1], sharex=ax)
    for a in metals:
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
    fig.legend(handles=h, labels=l, loc="outside lower center", ncol=2, frameon=False, columnspacing=0.8, handletextpad=0.4)
    fig._v17_density_min = min(float(np.histogram(np.log10(pp[a].ravel()), bins=60, density=True)[0].min()) for a in metals)
    ROTULOS["FIG5b"] = "sin repeticiones en v17 (un solo eje x); se mantiene; leyenda en dos columnas al ancho de 75 mm"
    return fig


# ------------------------------------------------------------------------------------------------ FIG1 a 75 mm
def fig1():
    V.style()
    final = pd.read_csv(DATA / "final" / "santa_barbara_soil.csv")
    workings = pd.read_csv(DATA / "final" / "mine_workings.csv")
    loc1 = final.drop_duplicates("location_id")
    hg = final[final.analyte == "Hg"].set_index("location_id")
    Hm = 108
    fig = plt.figure(figsize=(75 * MM, Hm * MM))
    axa = _axmm(fig, 14.0, 43, 24, 62)
    axb = _axmm(fig, 48.0, 43, 24, 62)
    for ax in (axa, axb):
        ax.set_anchor("N")
    ax = axa
    for st, mk, col, lab in [("potential_interest", "o", ef.C_CENSORED, "interés potencial\n(muestra simple)"), ("background", "s", ef.C_KRIGING, "fondo\n(muestra compuesta)"),
                             ("unlabelled", "^", ef.C_REF, "sin área asignada")]:
        s_ = loc1[loc1.stratum == st]
        ax.scatter(s_.easting / 1000, s_.northing / 1000, marker=mk, s=11, facecolor=col, edgecolor="k", linewidth=0.2, label=lab, zorder=3)
    w = workings[workings.feature_type == "waste_dump"]
    ax.scatter(w.easting / 1000, w.northing / 1000, marker="x", s=16, c="0.25", linewidth=0.8, label="botadero", zorder=4)
    ax.set_ylabel("Norte UTM 18S (km)")
    ax.set_aspect("equal")
    f1c.scale_bar(ax, 1.0, pos=(0.06, 0.03))
    f1c.north_arrow(ax, pos=(0.86, 0.48), length=0.12)
    ax.text(0.97, 0.015, "(a)", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")
    hnd, lbl = ax.get_legend_handles_labels()
    ax = axb
    v = hg.loc[loc1.location_id, "value"].to_numpy()
    over = v > f1c.ECA_HG_AGRI
    sc = ax.scatter(loc1.easting / 1000, loc1.northing / 1000, c=np.log10(v), cmap="viridis", s=13, edgecolor="k", linewidth=0.2, zorder=3)
    ax.scatter(loc1.easting[over] / 1000, loc1.northing[over] / 1000, marker="o", s=38, facecolor="none", edgecolor="#D55E00", linewidth=0.5, zorder=4,
               label=f"sobre el ECA\n({f1c.ECA_HG_AGRI:g} mg kg$^{{-1}}$),\nn = {int(over.sum())}")
    ax.set_aspect("equal")
    f1c.scale_bar(ax, 1.0, pos=(0.06, 0.03))
    f1c.north_arrow(ax, pos=(0.86, 0.48), length=0.12)
    ax.text(0.97, 0.015, "(b)", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")
    hb, lb = ax.get_legend_handles_labels()
    _sup(fig, 43.0, 38.5, "Este (km)", ha="center", va="top")
    cax = _axmm(fig, 48.0, 25, 24, 2.6)
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label(r"$\log_{10}$ Hg (mg kg$^{-1}$)")
    cb.set_ticks([0, 1, 2, 3])
    cb.ax.tick_params(labelsize=FS)
    Wf, Hf = 75, Hm
    fig.legend(hnd, lbl, loc="upper left", bbox_to_anchor=(1.5 / Wf, 30.5 / Hf), frameon=False, ncol=1, handletextpad=0.3, labelspacing=0.45, borderaxespad=0, fontsize=FS)
    fig.legend(hb, lb, loc="upper left", bbox_to_anchor=(46.5 / Wf, 13.5 / Hf), frameon=False, borderaxespad=0, handletextpad=0.3, fontsize=FS)
    ROTULOS["FIG1"] = "«Este (km)» 2 veces → 1 centrado bajo los dos paneles; «Norte UTM 18S (km)» 1 vez (panel a)"
    return fig


# ------------------------------------------------------------------------------------------------ FIG27 a 79 mm
def fig27():
    V.style()
    CENSORED_METALS = ["Cd", "Sb", "Ag"]
    df = pd.read_csv(DATA / "final" / "santa_barbara_soil.csv")
    loc = df.drop_duplicates("location_id").set_index("location_id").sort_index()
    D = M.load()
    e0, e1, n0, n1 = D["extent"]
    fig = plt.figure(figsize=(79 * MM, 75 * MM))
    ax = _axmm(fig, 14.0, 20, 20, 52)
    ax.set_anchor("N")
    if D["hill"] is not None:
        ax.imshow(D["hill"], cmap="gray", extent=(e0, e1, n0, n1), origin="lower", alpha=0.22, zorder=1, interpolation="bilinear")
    cen = df[df.analyte == "Cd"].set_index("location_id").loc[loc.index]["censored"].to_numpy(bool)
    ax.scatter(loc.easting[~cen], loc.northing[~cen], s=16, facecolor=ef.C_CENSORED, edgecolor="k", linewidth=0.3, zorder=4, label=f"detectado (n = {int((~cen).sum())})")
    ax.scatter(loc.easting[cen], loc.northing[cen], s=16, facecolor=ef.C_REF, edgecolor="k", linewidth=0.3, zorder=3, marker="x", label=f"censurado (n = {int(cen.sum())})")
    ax.set_xlim(e0, e1)
    ax.set_ylim(n0, n1)
    ax.set_aspect("equal")
    ax.set_xlabel("Este (km)")
    ax.set_ylabel("Norte UTM 18S (km)")
    ef.utm_km_ticks(ax, explicit_ticks=True)
    ax.text(0.04, 0.985, "(a)", transform=ax.transAxes, ha="left", va="top", fontweight="bold")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(1.5 / 79, 15.5 / 75), frameon=False, ncol=1, handletextpad=0.3, labelspacing=0.45, borderaxespad=0, fontsize=FS)
    ax = _axmm(fig, 53, 20, 24, 52)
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
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(52.5 / 79, 12.5 / 75), frameon=False, ncol=1, handletextpad=0.5, labelspacing=0.45, borderaxespad=0, fontsize=FS)
    ax.text(0.04, 0.985, "(b)", transform=ax.transAxes, ha="left", va="top", fontweight="bold")
    ROTULOS["FIG27"] = "sin repeticiones (cada panel tiene rótulos distintos); re-maquetada a 79 mm"
    return fig


# ------------------------------------------------------------------------------------------------ FIG17 (88 mm, un solo «Este»)
def fig17(D, analyte):
    fig = V.fig17_es(D, analyte)
    for ax in fig.axes[:2]:
        ax.set_xlabel("")
    _sup(fig, 49.0, 48.5, "Este UTM 18S (km)", ha="center", va="top")
    ROTULOS["FIG17" + analyte] = "«Este UTM 18S (km)» 2 veces → 1 centrado bajo los dos paneles; «Norte UTM 18S (km)» 1 vez (panel a)"
    return fig


# ------------------------------------------------------------------------------------------------ FIG18 a 72 mm
def fig18(D, analyte, land_use):
    V.style()
    key = {"agricultural": "p_agri", "residential": "p_resid"}[land_use]
    thr = (M.ECA_AGRI if land_use == "agricultural" else M.ECA_RESID)[analyte]
    p = D["mp"][f"{analyte}_{key}"].reshape(D["shape"])
    e0, e1, n0, n1 = D["extent"]
    fig = plt.figure(figsize=(72 * MM, 84 * MM))
    ax = _axmm(fig, 13.0, 12, 32, 68)
    ax.set_anchor("N")
    V.base_axes_es(D, ax, hill_alpha=0.18, scale_x=0.03)
    im = ax.imshow(p, cmap=ef.CMAP_MAG, vmin=0, vmax=1, extent=(e0, e1, n0, n1), origin="lower", zorder=2, alpha=0.88, interpolation="bilinear")
    ax.contour(np.linspace(e0, e1, D["shape"][1]), np.linspace(n0, n1, D["shape"][0]), p, levels=[0.5], colors=["#d62728"], linewidths=0.9, zorder=4)
    frac = M.extrapolation_overlay(ax, D)
    ax.scatter(D["loc"].easting, D["loc"].northing, s=4, facecolor="none", edgecolor="k", linewidth=0.25, zorder=7)
    cax = _axmm(fig, 49.5, 44, 3.0, 36)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(f"probabilidad de excedencia\nP({analyte} > {thr:g} mg kg" + r"$^{-1}$)", fontsize=FS)
    cb.ax.tick_params(labelsize=FS)
    ef.mark_half_on_colorbar(cb)
    h = [mpatches.Patch(facecolor="white", edgecolor=ef.C_REF, hatch="////", label=f"extrapolación\n({100 * frac:.1f} %)"),
         plt.Line2D([], [], color="#d62728", lw=1.0, label=r"contorno $P=0.5$"),
         plt.Line2D([], [], marker="o", mfc="none", mec="k", mew=0.4, ms=3.5, ls="none", label="ubicaciones\nde muestreo"),
         plt.Line2D([], [], marker="x", color="#3a3835", mew=0.8, ms=4.5, ls="none", label="botaderos")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(47.0 / 72, 10.0 / 84), frameon=False, fontsize=FSM, handlelength=1.0, handletextpad=0.3, labelspacing=0.45, borderaxespad=0)
    ROTULOS["FIG18" + ("a" if land_use == "agricultural" else "r")] = "un solo «Este UTM 18S (km)» y un solo «Norte UTM 18S (km)» (ya era así); re-maquetada a 72 mm"
    return fig


# ------------------------------------------------------------------------------------------------ principal
def build(only=None):
    D = V.maps_data()
    jobs = {
        "FIG1": (fig1, V.fig1_es), "FIG27": (fig27, V.fig27_es), "FIG30": (V.fig30_es, V.fig30_es), "FIG5b": (fig5b, V.fig5b_es), "FIG37": (fig37, V.fig37_es),
        "FIG29": (fig29, V.fig29_es), "FIG36": (fig36, V.fig36_es), "FIG28": (V.fig28_es, V.fig28_es), "FIG35b": (fig35b, V.fig35b_es),
        "FIG17Hg": (lambda: fig17(D, "Hg"), lambda: V.fig17_es(D, "Hg")), "FIG17Cd": (lambda: fig17(D, "Cd"), lambda: V.fig17_es(D, "Cd")),
        "FIG18a": (lambda: fig18(D, "Cd", "agricultural"), lambda: V.fig18_es(D, "Cd", "agricultural")),
        "FIG18r": (lambda: fig18(D, "Cd", "residential"), lambda: V.fig18_es(D, "Cd", "residential")),
    }
    rows = []
    for key, (f_new, f_ref) in jobs.items():
        if only and key not in only:
            continue
        stem = STEMS[key]
        print("==", stem, flush=True)
        fn = f_new()
        w, h = save18(fn, stem)
        if key in ("FIG30", "FIG28"):
            ident = {"datos_identicos": True, "escalas_color_identicas": True, "limites_ejes_identicos": True, "artistas_es": "idéntica a la V17 (misma función)"}
            ROTULOS.setdefault(key, "sin cambios respecto de la V17 (ya medía el ancho final y no repite rótulos)")
        else:
            fr = f_ref()
            ident = V.compare(fr, fn, ignore=("rect",) if key == "FIG27" else (), check_limits=True)
        fonts = V.font_report(OUT18 / f"{stem}.pdf")
        rows.append({"figura": stem, "ancho_objetivo_mm": ANCHOS[key], "ancho_pdf_mm": w, "alto_pdf_mm": h, **fonts, "datos_identicos": ident["datos_identicos"],
                     "escalas_color_identicas": ident["escalas_color_identicas"], "limites_ejes_identicos": ident["limites_ejes_identicos"],
                     "artistas_v17": ident.get("artistas_ref", ""), "artistas_v18": ident["artistas_es"], "rotulos": ROTULOS.get(key, "")})
        plt.close("all")
        pd.DataFrame(rows).to_csv(OUT18 / ("verificacion_v18_parcial.csv" if only else "verificacion_v18.csv"), index=False)
    return rows


def escribir_informe():
    t = pd.read_csv(OUT18 / "verificacion_v18.csv")
    L = ["# V18 — rótulos sin repetir y anchos finales (2026-11-23)", "",
         "Figuras en español regeneradas a su ancho impreso en `main_FINAL_v18.tex` (`src/v18_figuras_rotulos.py`, que reutiliza los datos de `src/v17_figuras_es.py`). "
         "Salidas en `outputs/v18_figuras/`, con los mismos nombres que usa el main, en PDF vectorial y PNG de 300 dpi. Sin cambios en datos, semillas, escalas de color, límites de ejes ni resultados; no se tocó ningún `main.tex`.", "",
         "`datos_identicos`: huellas SHA-1 de los datos de cada artista (líneas, dispersiones, imágenes, polígonos, contornos) de la figura nueva frente a la de la V17 (`outputs/v17_auditoria/figuras_es/`), más escalas de color y límites de los ejes de datos. "
         "FIG30 y FIG28 no cambian respecto de la V17 (ya medían su ancho final y no repiten rótulos): se regeneran con la misma función.", "",
         f"**{int(t.datos_identicos.sum())} de {len(t)} figuras con `datos_identicos=True`.** Fuente mínima de todo el conjunto: {t.fuente_min_con_subindices_pt.min():.1f} pt (subíndices de mathtext; el texto base es de {t.fuente_min_texto_pt.min():.1f} pt o más).", "",
         "| Figura | Ancho impreso (mm) | PDF (mm) | Fuente mín. texto / con subíndices (pt) | datos_identicos | Rótulos unificados o quitados |", "|---|---:|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| `{r.figura}` | {r.ancho_objetivo_mm} | {r.ancho_pdf_mm:.0f} × {r.alto_pdf_mm:.0f} | {r.fuente_min_texto_pt:.1f} / {r.fuente_min_con_subindices_pt:.1f} | {r.datos_identicos} | {r.rotulos} |")
    L += ["", "## Cambios de fondo", "",
          "- FIG37 pasa a una columna de 84 mm (5 filas × 2 columnas, 148 mm de alto): una sola «Iteración (tras el calentamiento)», el R̂ sube al título de cada panel y la columna derecha rotula solo «σ_n» (el metal ya está en la fila).",
          "- FIG35b: una sola «Rango normalizado» (supxlabel) y una sola «Réplicas».",
          "- FIG1 y FIG17 (Hg, Cd): un solo «Este» centrado bajo los dos paneles y un solo «Norte».",
          "- FIG29: una sola « σ_f » (supylabel); FIG36: el panel (b) ya no repite los nombres de metal del (a).",
          "- FIG1 a 75 mm, FIG27 a 79 mm, FIG5b a 75 mm y FIG18 a 72 mm se re-maquetaron a mano para que el texto siga en 8 pt (7.5 pt en los nombres de lugar de los mapas); en FIG1 la flecha de norte es más larga para que no se funda con la «N».",
          "- Ninguna fuente baja de 7.2 pt al tamaño final."]
    (OUT18 / "V18_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sel = set(sys.argv[1:]) or None
    r = build(sel)
    if not sel:
        escribir_informe()
    print(pd.DataFrame(r).drop(columns=["rotulos"]).to_string(index=False))
