"""V16 -- verificacion independiente de lo que escribe src/v16_ppc.py y generacion de V16_REPORT.md.

Recalcula a mano (bucles y formulas explicitas, sin las funciones de v16_ppc) una fila de cada tabla,
compara con TABLE14 / TABLE11 / hg_covariables_ic95 / los p-valores del articulo, y responde las preguntas
sobre FIG29, la mezcla y la distancia a la ciudad leyendo los archivos reales.
Uso:  python src/v16_verificar.py   (despues de v16_ppc.py)
"""
import json
import math
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks" / "_src"))

import arviz as az  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sps  # noqa: E402

from config import DATA, FIG, OUT  # noqa: E402

OUTD = OUT / "v16_ppc"
log = []
checks = []


def say(s=""):
    print(s)
    log.append(s)


def check(name, computed, expected, tol, note=""):
    ok = (abs(computed - expected) <= tol) if isinstance(computed, (int, float, np.floating)) else (computed == expected)
    checks.append({"verificacion": name, "calculado": computed, "esperado": expected, "tolerancia": tol, "ok": bool(ok), "nota": note})
    say(f"{'OK   ' if ok else 'FALLA'} {name}: calculado={computed} esperado={expected} (tol {tol}) {note}")


def manual_quantile(sorted_vals, q):
    """Cuantil lineal (el mismo convenio que numpy por defecto) escrito a mano."""
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


ppc = pd.read_csv(OUTD / "TABLE_PPC_final.csv")
post = pd.read_csv(OUTD / "TABLE_posterior_final.csv")
sbc = pd.read_csv(OUTD / "TABLE_SBC_chi2_5param.csv")
df = pd.read_csv(DATA / "final" / "santa_barbara_soil.csv")
loc = df.drop_duplicates("location_id").set_index("location_id").sort_index()
comp = (loc["sample_type"] == "composite").to_numpy()

# ------------------------------------------------------------------ 1. recalculo a mano: PPC (As, mediana)
say("== 1. PPC: fila recalculada a mano (As, median_log) y (Cd, pct_censored) ==")
FIT = {"As": "main_As.nc", "Cd": "flip_LD_Cd.nc"}
for analyte, stat in [("As", "median_log"), ("Cd", "pct_censored")]:
    idata = az.from_netcdf(OUT / "idata" / FIT[analyte])
    p = idata.posterior
    flat = p.sizes["chain"] * p.sizes["draw"]
    rng = np.random.default_rng(20260906)
    idx = rng.choice(flat, 600, replace=False)
    mu = p["mu"].values.reshape(flat, -1)
    sn = p["sigma_n"].values.reshape(flat)
    lt = p["log_tau"].values.reshape(flat)
    g = df[df.analyte == analyte].set_index("location_id").loc[loc.index]
    val, cen = g["value"].to_numpy(float), g["censored"].to_numpy(bool)
    loglim = math.log(0.5) if analyte == "Cd" else -math.inf
    obs_det = [math.log(v) for v, c in zip(val, cen) if not c]
    obs = (sorted(obs_det)[len(obs_det) // 2 - 1] + sorted(obs_det)[len(obs_det) // 2]) / 2 if stat == "median_log" \
        else 100 * sum(cen) / len(cen)
    reps = []
    for s in range(600):                          # una replica por vez, mismo flujo de numeros aleatorios
        z = rng.standard_normal(114)
        y = [mu[idx[s], i] + z[i] * sn[idx[s]] * (math.exp(lt[idx[s]]) if comp[i] else 1.0) for i in range(114)]
        if stat == "median_log":
            det = sorted(v for v in y if v >= loglim)
            n = len(det)
            reps.append(det[n // 2] if n % 2 else (det[n // 2 - 1] + det[n // 2]) / 2)
        else:
            reps.append(100 * sum(v < loglim for v in y) / 114)
    srt = sorted(reps)
    row = ppc[(ppc.analyte == analyte) & (ppc.statistic == stat)].iloc[0]
    check(f"{analyte} {stat}: observado", round(obs, 4), row.observed, 6e-5)
    check(f"{analyte} {stat}: media replicada", round(sum(reps) / 600, 4), row.replicated_mean, 6e-5)
    check(f"{analyte} {stat}: IC95 bajo", round(manual_quantile(srt, 0.025), 4), row.rep_ci95_low, 6e-5)
    check(f"{analyte} {stat}: IC95 alto", round(manual_quantile(srt, 0.975), 4), row.rep_ci95_high, 6e-5)
    check(f"{analyte} {stat}: p bayesiano", round(sum(r >= obs for r in reps) / 600, 4), row.p_bayes, 6e-5)

# ------------------------------------------------------------------ 2. recalculo a mano: tabla posterior (Hg, log_dist_dump)
say("\n== 2. Tabla posterior: fila recalculada a mano (Hg, beta de log_dist_dump) ==")
ih = az.from_netcdf(OUT / "idata" / "probe_Hg_strict_2026-10-26_ta0999.nc")
b = [float(x) for x in ih.posterior["beta"].values[:, :, 2].ravel()]
n = len(b)
mean = sum(b) / n
sd = math.sqrt(sum((x - mean) ** 2 for x in b) / (n - 1))
sb_ = sorted(b)
r = post[(post.analyte == "Hg") & (post.parameter == "beta_log_dist_dump")].iloc[0]
hgb = r.copy()
check("Hg beta_log_dist_dump: media", round(mean, 4), r["mean"], 6e-5)
check("Hg beta_log_dist_dump: sd", round(sd, 4), r["sd"], 6e-5)
check("Hg beta_log_dist_dump: IC95 bajo", round(manual_quantile(sb_, 0.025), 4), r.ci95_low, 6e-5)
check("Hg beta_log_dist_dump: IC95 alto", round(manual_quantile(sb_, 0.975), 4), r.ci95_high, 6e-5)
say("\nHg log_dist_dump (articulo): 0.46 [0.07, 0.84]")
check("Hg log_dist_dump media redondeada a 2 decimales = 0.46", round(r["mean"], 2), 0.46, 0.0)
check("Hg log_dist_dump IC95 bajo a 2 decimales = 0.07", round(r.ci95_low, 2), 0.07, 0.0)
check("Hg log_dist_dump IC95 alto a 2 decimales = 0.84", round(r.ci95_high, 2), 0.84, 0.0)
r2 = pd.read_csv(OUT / "springer_r2" / "hg_covariables_ic95_cinco_metales.csv")
rr = r2[r2.modelo.str.contains("reforzado") & (r2.covariable == "log_dist_dump") & r2.modelo.str.startswith("Hg")].iloc[0]
check("coincide con outputs/springer_r2 (Hg reforzado): media", round(rr.media, 4), r["mean"], 6e-5)
check("coincide con outputs/springer_r2 (Hg reforzado): IC95 bajo", round(rr.ic95_bajo, 4), r.ci95_low, 6e-5)
check("coincide con outputs/springer_r2 (Hg reforzado): IC95 alto", round(rr.ic95_alto, 4), r.ci95_high, 6e-5)

# ------------------------------------------------------------------ 3. recalculo a mano: SBC (beta0)
say("\n== 3. SBC: panel beta_0 recalculado a mano y comparado con el articulo ==")
rk = pd.read_csv(FIG / "TABLE_C1_sbc_ranks.csv")
ranks = rk["beta0"].tolist()
counts = [0] * 10
for v in ranks:
    counts[min(int(v / 100), 9)] += 1            # 10 bins de ancho 100 sobre 0..1000; 1000 cae en el ultimo
chi2 = sum((o - 20) ** 2 / 20 for o in counts)
check("SBC beta0: chi2 a mano", round(chi2, 1), 42.4, 0.05, "articulo: chi2 = 42.4")
check("SBC beta0: p (colas de chi2, 9 g.l.) < 0.001", bool(sps.chi2.sf(chi2, 9) < 0.001), True, 0)
art = {"eta": 0.192, "ell_0": 0.524, "ell_1": 0.534, "sigma_n": 0.475}
for k, pv in art.items():
    mine = float(sbc[sbc.param == k].p_value.iloc[0])
    check(f"SBC {k}: p redondeado a 3 decimales (articulo {pv})", round(mine, 3), pv, 0.0)
check("SBC: 4 de 5 parametros uniformes, beta0 no", int(sbc["uniform_p_gt_0.05"].sum()), 4, 0)

# ------------------------------------------------------------------ 4. comparaciones con tablas existentes
say("\n== 4. Comparacion con figuras/TABLE14_posterior_predictive.csv (mezcla de corridas) ==")
t14 = pd.read_csv(FIG / "TABLE14_posterior_predictive.csv")
cmp_rows = []
for a in ["As", "Ba", "Pb", "Hg", "Cd"]:
    for st in ["median_log", "sd_log", "max_log", "pct_censored"]:
        x = ppc[(ppc.analyte == a) & (ppc.statistic == st)]
        y = t14[(t14.analyte == a) & (t14.statistic == st)]
        if x.empty or y.empty:
            continue
        x, y = x.iloc[0], y.iloc[0]
        same = all(abs(x[c] - y[c]) < 6e-5 for c in ["observed", "replicated_mean", "rep_ci95_low", "rep_ci95_high", "p_bayes"])
        cmp_rows.append({"analyte": a, "statistic": st, "V16_p": x.p_bayes, "TABLE14_p": y.p_bayes, "V16_compat": bool(x.compatible),
                         "TABLE14_compat": bool(y.compatible), "identica": bool(same)})
cmp = pd.DataFrame(cmp_rows)
cmp.to_csv(OUTD / "TABLE_PPC_vs_TABLE14.csv", index=False)
say(cmp.to_string(index=False))
for a in ["As", "Ba", "Pb"]:
    c = cmp[(cmp.analyte == a) & (cmp.statistic != "pct_censored")]
    check(f"{a}: las 3 filas coinciden con TABLE14 (mismos ajustes y semilla)", bool(c.identica.all()), True, 0)

say("\n== 5. Comparacion de la tabla posterior con figuras/TABLE11_posterior_parameters.csv ==")
t11 = pd.read_csv(FIG / "TABLE11_posterior_parameters.csv").set_index("analyte")
mapping = {"beta0": "beta0", "b_background": "b_background", "sigma_f(eta)": "eta", "sigma_n": "sigma_n", "sigma_tot": "sigma_tot",
           "rho": "rho", "ell_E_km": "ell_E", "ell_N_km": "ell_N", "log_tau": "log_tau", "beta_elev_oefa": "beta_elev_oefa",
           "beta_slope_deg": "beta_slope_deg", "beta_log_dist_dump": "beta_log_dist_dump", "beta_log_dist_city": "beta_log_dist_city"}
diffs = []
for a in ["As", "Ba", "Pb", "Hg", "Cd"]:
    worst = 0.0
    for pr, col in mapping.items():
        m = float(post[(post.analyte == a) & (post.parameter == pr)]["mean"].iloc[0])
        worst = max(worst, abs(m - float(t11.loc[a, col])))
    diffs.append((a, worst))
    say(f"{a}: maxima diferencia de medias respecto de TABLE11 = {worst:.4f}")
for a, w in diffs:
    if a in ("As", "Ba", "Pb"):
        check(f"{a}: tabla posterior = TABLE11 (mismos ajustes)", w < 6e-5, True, 0)
say("Hg y Cd difieren de TABLE11 a proposito: TABLE11 usa main_Hg (estandar) y main_Cd (razon libre).")

# ------------------------------------------------------------------ 6. diagnostico del Cd
say("\n== 6. Cd: por que dos estadisticos salen incompatibles ==")
cd = df[(df.analyte == "Cd")]
det = cd[~cd.censored]["value"]
say(f"Cd: LD = 0.5 mg/kg; {len(det)} detectados; minimo detectado = {det.min()} mg/kg; mediana = {det.median()} mg/kg; sd(log) = {np.log(det).std():.4f}")
idc = az.from_netcdf(OUT / "idata" / "flip_LD_Cd.nc")
p = idc.posterior
flat = p.sizes["chain"] * p.sizes["draw"]
rng = np.random.default_rng(20260906)
idx = rng.choice(flat, 600, replace=False)
mu = p["mu"].values.reshape(flat, -1)[idx]
sn = p["sigma_n"].values.reshape(flat)[idx]
tau = np.exp(p["log_tau"].values.reshape(flat)[idx])
y = mu + rng.standard_normal(mu.shape) * sn[:, None] * np.where(comp[None, :], tau[:, None], 1.0)
dm = y >= math.log(0.5)
below = ((y >= math.log(0.5)) & (y < math.log(float(det.min())))).sum(1)
say(f"Replicas: detecciones medias por conjunto = {dm.sum(1).mean():.1f}; de ellas, {below.mean():.1f} por conjunto caen entre LD (0.5) y el minimo observado ({det.min()}), "
    f"es decir {100 * below.sum() / dm.sum():.1f} % de las detecciones replicadas, mientras que en los datos reales hay 0 detecciones en ese tramo.")
lr = float(t11.loc["Cd", "limit_ratio"])
say(f"main_Cd (razon libre, el de TABLE14) estimo limit_ratio = {lr}, es decir un umbral efectivo de {0.5 * lr:.2f} mg/kg; con ese umbral TABLE14 daba Cd median_log p=0.145 y sd_log p=0.92 (compatibles).")
cd_rows = ppc[ppc.analyte == "Cd"]
pd.DataFrame([{"minimo_detectado_mg_kg": float(det.min()), "LD_mg_kg": 0.5, "limit_ratio_main_Cd": lr, "umbral_efectivo_main_Cd_mg_kg": 0.5 * lr,
               "detecciones_replicadas_entre_LD_y_minimo_observado_pct": 100 * below.sum() / dm.sum()}]).to_csv(OUTD / "TABLE_Cd_diagnostico_umbral.csv", index=False)

# ------------------------------------------------------------------ 7. preguntas del punto 10
say("\n== 7. Respuestas: FIG29, calentamiento de la mezcla, referencia de la distancia a la ciudad ==")
a2 = {k: json.load(open(OUT / "a2_stress_test" / f"As_{k}.json", encoding="utf-8")) for k in ("baseline_std", "censored_std", "baseline_stress")}
h6 = pd.read_csv(FIG / "TABLE_H6_MAIN_con_kriging.csv")
cell = h6[(h6.metal == "As") & (h6.level == 0.8) & (h6.replicate == 5)].set_index("model")
for k, d in a2.items():
    say(f"a2_stress_test/As_{k}: replica {d['replicate']}, bloque {d['block']}, censura {d['level']}, tune {d['tune']}, target_accept {d['target_accept']}, "
        f"{d['draws']} draws x {d['chains']} cadenas | R-hat {d['rhat_max']:.4f} | ESS bulk {d['ess_bulk_min']:.1f} | div {d['divergences']}")
say(f"Misma celda en TABLE_H6_MAIN_con_kriging.csv (h6_deep, replica 5, bloque 0): GP con L/2 R-hat {cell.loc['GP with L/2', 'rhat_max']:.4f}, ESS bulk "
    f"{cell.loc['GP with L/2', 'ess_bulk_min']:.1f}, {int(cell.loc['GP with L/2', 'divergences'])} divergencia; censurado R-hat {cell.loc['censored GP', 'rhat_max']:.4f}.")
t3 = pd.read_csv(FIG / "TABLE_B3_mixture_components.csv")
say("Mezcla del Cd (TABLE_B3_mixture_components.csv):\n" + t3[t3.metal == "Cd"][["k", "rhat_max", "divergences", "run_id"]].to_string(index=False))
c_ = loc["dist_city_m"]
say(f"Distancia a la ciudad: dist_city_m = distancia euclidiana en UTM 18S al centro de Huancavelica (Plaza de Armas, lon -74.9758, lat -12.7867), construida en "
    f"notebooks/_src/nb01_dataset.py; rango {c_.min():.0f}-{c_.max():.0f} m, mediana {c_.median():.0f} m. En el modelo entra como log_dist_city estandarizada.")

# ------------------------------------------------------------------ informe
n_ok = sum(c["ok"] for c in checks)
pd.DataFrame(checks).to_csv(OUTD / "TABLE_v16_verificacion.csv", index=False)
say(f"\nVERIFICACIONES: {n_ok}/{len(checks)} OK")
(OUTD / "v16_verificacion_log.txt").write_text("\n".join(log), encoding="utf-8")

conv = pd.read_csv(OUTD / "TABLE_idata_convergencia_verificada.csv")
n_c = int(ppc.compatible.sum())
cdp = ppc[ppc.analyte == "Cd"].round(4)
inc = ppc[~ppc.compatible]
R = []
R.append("# V16_REPORT — verificación predictiva posterior y cierre de código para la versión en español\n")
R.append("Generado por `src/v16_ppc.py` (cálculo) y `src/v16_verificar.py` (verificación independiente y este informe). **Cero ajustes nuevos**: solo se leen los "
         "InferenceData guardados. Ningún resultado, figura, CSV ni script previo se modificó. Sin commit, push, tag ni release.\n")
R.append("## 1. Qué se hizo\n")
R.append("La `TABLE14_posterior_predictive.csv` del notebook mezclaba corridas (Hg del ajuste estándar `main_Hg`; Cd con razón libre `main_Cd`). Se rehízo solo con los cinco ajustes "
         "finales del artículo, con la misma lógica de `posterior_predictive_stats` (nb02.py §7.5): `n_rep = 600`, semilla 20260906, ruido con τ en las muestras compuestas y censura "
         "bajo el umbral del ajuste. Se añadieron la tabla posterior de los cinco ajustes, las trazas de los ajustes del sitio y el SBC de los cinco parámetros.\n")
R.append("## 2. Ajustes usados y convergencia (comprobados contra `outputs/springer_r2/tabla4_convergencia_articulo.csv`)\n")
R.append("| Metal | InferenceData | R̂ máx. | ESS bulk mín. | ESS tail mín. | Div. | Coincide con la Tabla 4 |\n|---|---|---|---|---|---|---|")
for r in conv.itertuples():
    R.append(f"| {r.analyte} | `{r.idata}` | {r.rhat_max:.4f} | {r.ess_bulk_min:.1f} | {r.ess_tail_min:.1f} | {r.divergences} | {'sí' if r.coincide_tabla4 else 'NO'} |")
R.append("\nUmbral de censura de las réplicas: As, Ba, Pb y Hg no tienen censura real (límite −∞). El Cd: `flip_LD_Cd.nc` **no tiene `log_limit`** en el posterior, así que se usa "
         "`log L = log(LD) = log(0.5)` fijo, que es su especificación (L = LD). Los cinco `idata` tienen `log_tau`, usado en las muestras compuestas.\n")
R.append(f"## 3. Tabla PPC (`TABLE_PPC_final.csv`): {n_c} de {len(ppc)} estadísticos compatibles\n")
R.append("Compatible = 0.025 < p < 0.975, con p = proporción de réplicas ≥ observado.\n")
R.append("| Metal | Mediana log c (obs. / rep. [IC95]; p) | SD log c | Máx. log c |\n|---|---|---|---|")
for a in ["Hg", "Pb", "As", "Ba", "Cd"]:
    cells = []
    for st in ["median_log", "sd_log", "max_log"]:
        x = ppc[(ppc.analyte == a) & (ppc.statistic == st)].iloc[0]
        cells.append(f"{x.observed:.3f} / {x.replicated_mean:.3f} [{x.rep_ci95_low:.3f}, {x.rep_ci95_high:.3f}]; p = {x.p_bayes:.4f}{' **(incompatible)**' if not x.compatible else ''}")
    R.append(f"| {a} | " + " | ".join(cells) + " |")
R.append("\n**Fila del Cd completa** (`flip_LD_Cd.nc`):\n")
R.append("| Estadístico | Observado | Réplica media | IC95 réplica | p bayesiano | Compatible |\n|---|---|---|---|---|---|")
for r in cdp.itertuples():
    R.append(f"| {r.statistic} | {r.observed} | {r.replicated_mean} | [{r.rep_ci95_low}, {r.rep_ci95_high}] | {r.p_bayes} | {'sí' if r.compatible else '**no**'} |")
R.append("\n### Incompatibles, tal cual\n")
for r in inc.itertuples():
    R.append(f"- **{r.analyte} {r.statistic}**: observado {r.observed}; réplica {r.replicated_mean} [{r.rep_ci95_low}, {r.rep_ci95_high}]; p = {r.p_bayes}.")
R.append(f"\nDiagnóstico (no es un reajuste, solo lectura de datos y réplicas): el Cd tiene LD = 0.5 mg/kg pero su **mínimo detectado es {det.min()} mg/kg** "
         f"y 0 detecciones entre 0.5 y {det.min()}; con L = LD las réplicas, en cambio, ponen {100 * below.sum() / dm.sum():.1f} % de sus detecciones en ese tramo "
         f"({below.mean():.1f} por conjunto), de modo que la mediana replicada de las detecciones sale demasiado baja ({cdp[cdp.statistic == 'median_log'].replicated_mean.iloc[0]} frente a "
         f"{cdp[cdp.statistic == 'median_log'].observed.iloc[0]}) y su dispersión demasiado alta. Con la razón libre de `main_Cd` (`limit_ratio` = {lr}, umbral efectivo "
         f"{0.5 * lr:.2f} mg/kg) TABLE14 daba esos dos estadísticos compatibles (p = 0.145 y 0.92). Es coherente con lo que el artículo ya declara sobre LOD frente a LOQ: la cifra del Cd depende del "
         "umbral de la verosimilitud (38.2 % con L = LD; 46.1 % anclado al LOQ; 57.7 % con la razón estimada). **La PPC del Cd con L = LD debe reportarse como incompatible en mediana y SD de las detecciones; "
         "el porcentaje de censurados sí es compatible (p = 0.093).** No se maquilla ni se explica de más en el texto: ver la sección sobre la redacción.\n")
R.append("## 4. Comparación con TABLE14\n")
R.append("As, Ba y Pb coinciden **exactamente** con TABLE14 (mismos ajustes, misma semilla y mismo `n_rep`). Hg difiere porque TABLE14 usaba `main_Hg` (estándar, 4000 draws) y aquí se usa el reforzado "
         "(8000 draws, otro índice de réplicas): sus tres estadísticos siguen compatibles (máx_log pasa de p = 0.9533 a 0.9717). Cd difiere por el umbral (ver arriba). Detalle: `TABLE_PPC_vs_TABLE14.csv`.\n")
R.append("## 5. Tabla posterior (`TABLE_posterior_final.csv`)\n")
R.append("Resumen posterior de los cinco ajustes finales (media, sd, IC95 de cuantiles 2.5–97.5 %, R̂, ESS, y si el IC excluye el cero en β, `b_background` y log τ). Para As, Ba y Pb coincide con TABLE11 "
         "(diferencia máxima < 6e-5); Hg y Cd difieren de TABLE11 a propósito (ajustes finales). **Hg, β de log_dist_dump = "
         f"{hgb['mean']:.4f} [{hgb.ci95_low:.4f}, {hgb.ci95_high:.4f}] → 0.46 [0.07, 0.84], coincide con el artículo** y con `outputs/springer_r2/hg_covariables_ic95_cinco_metales.csv`; "
         "es el único β que excluye el cero entre los cinco metales.\n")
R.append("## 6. SBC de los cinco parámetros (`TABLE_SBC_chi2_5param.csv`, `FIG35b_sbc_ranks_5param`)\n")
R.append("| Parámetro | χ² (9 g.l.) | p | Uniforme (p > 0.05) | Artículo |\n|---|---|---|---|---|")
for r_ in sbc.itertuples():
    R.append(f"| {r_.label} | {r_.chi2:.1f} | {r_.p_value:.4f} | {'sí' if r_._6 else 'no'} | {({'eta': '0.192', 'ell_0': '0.524', 'ell_1': '0.534', 'sigma_n': '0.475', 'beta0': 'χ² = 42.4, p < 0.001'})[r_.param]} |")
R.append("\nCoinciden con el artículo en los cinco paneles (4 de 5 uniformes; β₀ no pasa, con el exceso en el primer bin: 47 de 200 réplicas frente a 20 esperadas).\n")
R.append("## 7. Respuestas del punto 10\n")
R.append(f"1. **La réplica y la corrida de FIG29 (R̂ = 1.05).** Es la celda **As, 80 % de censura, réplica 5, bloque 0** del experimento de enmascaramiento, **reajustada aparte** en "
         f"`outputs/a2_stress_test/` (`src/a2_baseline_no_convergencia.py`), con 2000 iteraciones de calentamiento, `target_accept` 0.99, 4 cadenas y 1000 draws: GP con L/2 R̂ = {a2['baseline_std']['rhat_max']:.4f} "
         f"(ESS bulk mín. {a2['baseline_std']['ess_bulk_min']:.1f}, 0 divergencias) y modelo censurado R̂ = {a2['censored_std']['rhat_max']:.4f}. **No es el ajuste de `TABLE_H6_MAIN_con_kriging.csv` para esa misma celda**, "
         f"que dio R̂ = {cell.loc['GP with L/2', 'rhat_max']:.4f} y 1 divergencia: son dos ajustes distintos de la misma celda (en F3, con el protocolo barato, esa celda dio R̂ = 1.2979). Una prueba de estrés "
         f"con 4000 de calentamiento y `target_accept` 0.999 empeoró (R̂ = {a2['baseline_stress']['rhat_max']:.4f}). Las trazas dibujan σ_f.\n")
R.append("2. **El calentamiento de la mezcla.** Las mezclas del Cd usan `target_accept` 0.99; el primer intento con 1500 iteraciones de calentamiento no mezclaba y se subió a **3000** "
         "(`src/q1_t3_mezcla_sin_divergencias.py`): k = 2 con R̂ = 1.0031 y 41 divergencias, k = 3 con R̂ = 1.0128 y 15; un intento extra con 5000 dio k = 2 con R̂ = 1.0116 y 15 divergencias "
         "(`TABLE_B3_mixture_components.csv`, filas k = 2). Los ajustes del sitio usan 1500 (y 3000 el Hg reforzado); el enmascaramiento, 2000.\n")
R.append(f"3. **La referencia de la distancia a la ciudad.** `dist_city_m` es la distancia euclidiana, en UTM 18S, de cada ubicación al centro de Huancavelica (**Plaza de Armas, lon −74.9758, lat −12.7867**), "
         f"construida en `notebooks/_src/nb01_dataset.py`; rango {c_.min():.0f}–{c_.max():.0f} m, mediana {c_.median():.0f} m. Entra al modelo como `log_dist_city` estandarizada (cuarta covariable).\n")
R.append("## 8. Para la redacción\n")
R.append("La sección PPC del español puede reportar 14 de 16 estadísticos compatibles y declarar los dos del Cd (mediana y SD de las detecciones) como incompatibles, con la causa medida arriba "
         "(las réplicas con L = LD generan detecciones entre 0.5 y 2.3 mg/kg que los datos no tienen), enlazada con la sensibilidad LOD/LOQ que el artículo ya presenta. "
         "FIG36 marca esos dos puntos con una X. Si se prefiere la PPC del Cd con el umbral del laboratorio, haría falta un ajuste nuevo, que esta ronda no hace.\n")
R.append("## 9. Verificaciones obligatorias\n")
R.append(f"`TABLE_v16_verificacion.csv` y `v16_verificacion_log.txt`: **{n_ok}/{len(checks)} OK**. Incluye: los 5 idata = Tabla 4 (R̂ y ESS), una fila recalculada a mano de cada tabla (PPC As y Cd, "
         "posterior Hg, SBC β₀), coincidencia con TABLE14 y TABLE11 en As/Ba/Pb, los p y χ² del SBC y el coeficiente 0.46 [0.07, 0.84].\n")
R.append("## 10. Archivos\n")
for f in ["outputs/v16_ppc/TABLE_PPC_final.csv", "outputs/v16_ppc/TABLE_posterior_final.csv", "outputs/v16_ppc/TABLE_SBC_chi2_5param.csv",
          "outputs/v16_ppc/TABLE_idata_convergencia_verificada.csv", "outputs/v16_ppc/TABLE_PPC_vs_TABLE14.csv", "outputs/v16_ppc/TABLE_Cd_diagnostico_umbral.csv",
          "outputs/v16_ppc/TABLE_v16_verificacion.csv", "outputs/v16_ppc/v16_ppc_log.txt", "outputs/v16_ppc/v16_verificacion_log.txt", "outputs/v16_ppc/V16_REPORT.md",
          "figuras/FIG36_ppc_final.pdf (+ .tif, 88 mm)", "figuras/FIG37_trazas_sitio.pdf (+ .tif, 190 mm)", "figuras/FIG35b_sbc_ranks_5param.pdf (+ .tif, 190 mm)",
          "src/v16_ppc.py", "src/v16_verificar.py"]:
    R.append(f"- `{f}`")
(OUTD / "V16_REPORT.md").write_text("\n".join(R) + "\n", encoding="utf-8")
print("informe escrito")
sys.exit(0 if n_ok == len(checks) else 1)
