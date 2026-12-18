"""V17 T5 -- pruebas unitarias de la verosimilitud censurada de sbmodel.build_censored_gp (sin modificar sbmodel.py).

Cada prueba imprime PASA o FALLA. Salida: outputs/v17_auditoria/test_verosimilitud.txt (y el mismo texto por pantalla).
El modelo se evalua en un punto fijo (compile_fn sobre los potenciales `logp_detected` y `logp_censored`) y se compara con
integracion numerica independiente (scipy.integrate.quad de la densidad normal en escala log) hecha a mano. Las pruebas
numericas se reportan con la tolerancia fijada (1e-8) y, aparte, con la tolerancia operativa 1e-5, para distinguir un error
de formula de la precision finita de logcdf (ver la prueba 4).
"""
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks" / "_src"))

import arviz as az  # noqa: E402
import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymc as pm  # noqa: E402
from scipy import integrate, special, stats  # noqa: E402

import masking_worker as mw  # noqa: E402

PROJ = Path(__file__).resolve().parent.parent
OUTD = PROJ / "outputs" / "v17_auditoria"
OUTD.mkdir(parents=True, exist_ok=True)
ctx = mw._context()
sb = ctx["sb"]
mp.mp.dps = 40
log, results = [], []
TOL, TOL_OP = 1e-8, 1e-5


def say(s=""):
    print(s)
    log.append(s)


def report(name, ok, detail=""):
    results.append((name, bool(ok)))
    say(f"{'PASA ' if ok else 'FALLA'} | {name} | {detail}")


def report_num(name, diff, detail=""):
    """Una prueba numerica: se reporta con la tolerancia fijada (1e-8) y con la operativa (1e-5)."""
    report(f"{name} [tolerancia 1e-8]", diff < TOL, f"max |dif| = {diff:.2e}. {detail}")
    report(f"{name} [tolerancia operativa 1e-5]", diff < TOL_OP, f"max |dif| = {diff:.2e}")


def quad_det(mu, sd, lo, hi):
    a, b = np.log(max(lo, np.finfo(float).tiny)), np.log(hi)
    v, _ = integrate.quad(lambda y: stats.norm.pdf(y, mu, sd), a, b, epsabs=0, epsrel=1e-13, limit=400, points=[min(max(mu, a), b)])
    return np.log(v)


def quad_cen(mu, sd, L):
    v, _ = integrate.quad(lambda y: stats.norm.pdf(y, mu, sd), -np.inf, np.log(L), epsabs=0, epsrel=1e-13, limit=400)
    return np.log(v)


def build(idx, value, cens, resolution, lod, **kw):
    return sb.build_censored_gp(
        ctx["xy"][idx], ctx["cov"][idx], np.where(cens, np.nan, value), cens, resolution, lod,
        ell_params=ctx["ell_params"], is_background=ctx["is_bg"][idx], is_composite=ctx["is_comp"][idx],
        anisotropic=True, limit_as_parameter=False, **kw)


def evaluate(model, sigma_tot=1.5, rho=0.5, beta0=2.0, log_tau=-0.4):
    """Potenciales en un punto fijo, mas mu, sigma_n y log_tau tal como los ve el modelo."""
    ip = model.initial_point()
    ip["sigma_tot_log__"] = np.array(np.log(sigma_tot))
    ip["rho_logodds__"] = np.array(np.log(rho / (1 - rho)))
    ip["beta0"] = np.array(beta0)
    if "log_tau" in ip:
        ip["log_tau"] = np.array(log_tau)
    outs, names = [model["mu"], model["sigma_n"]], ["mu", "sigma_n"]
    if "log_tau" in ip:
        outs.append(model["log_tau"])
        names.append("log_tau")
    for p in ("logp_detected", "logp_censored"):
        if p in model.named_vars:
            outs.append(model[p])
            names.append(p)
    # replace_rvs_by_values sustituye cada variable aleatoria por su valor fijo (compile_fn a secas devolveria un sorteo)
    fn = pm.pytensorf.compile(model.value_vars, model.replace_rvs_by_values(outs), on_unused_input="ignore")
    return dict(zip(names, fn(*[ip[v.name] for v in model.value_vars])))


def sd_vec(ev, comp, with_tau=True):
    sn = float(ev["sigma_n"])
    return sn * np.exp(float(ev.get("log_tau", 0.0)) * comp.astype(float)) if with_tau else np.full(len(comp), sn)


def manual(ev, value, cens, resolution, lod, comp, with_tau=True):
    sd = sd_vec(ev, comp, with_tau)
    d = sum(quad_det(ev["mu"][i], sd[i], value[i] - resolution / 2, value[i] + resolution / 2) for i in np.where(~cens)[0])
    c = sum(quad_cen(ev["mu"][i], sd[i], lod) for i in np.where(cens)[0])
    return d, c


def mp_det(mu, sd, lo, hi):
    return float(mp.log(mp.ncdf((mp.log(hi) - mu) / sd) - mp.ncdf((mp.log(lo) - mu) / sd)))


# ------------------------------------------------------------------------ datos reales de Cd
g = ctx["df"][ctx["df"].analyte == "Cd"].set_index("location_id").loc[ctx["loc"].index]
VAL, CEN = g["value"].to_numpy(float), g["censored"].to_numpy(bool)
RES, LOD = float(g["resolution"].iloc[0]), float(g["reported_limit"].iloc[0])
say("== T5: pruebas de la verosimilitud censurada (sbmodel.build_censored_gp) ==")
say(f"Cd: LD (reported_limit) = {LOD}, resolucion = {RES}, {int(CEN.sum())} censurados de {len(CEN)}")

# ------------------------------------------------------------------------ 1. casos controlados
say("\n-- 1. Casos controlados: potencial del modelo vs integracion numerica independiente (quad) --")
cases = [(2.3, 0.1, 1.1, 1.5), (7.0, 0.1, 2.0, 1.5), (46.4, 0.1, 3.0, 1.0), (58000.0, 1.0, 9.5, 0.7), (91.0, 1.0, 4.4, 2.0), (0.5, 0.1, 0.0, 1.2)]
wd, wc, wdm, wcm = 0.0, 0.0, 0.0, 0.0
rows = []
for v, res, mu_t, sig in cases:
    idx = np.array([0, 1])
    value, cens = np.array([v, np.nan]), np.array([False, True])
    ev = evaluate(build(idx, value, cens, res, LOD), sigma_tot=sig, rho=0.5, beta0=mu_t)
    d, c = manual(ev, np.array([v, 1.0]), cens, res, LOD, ctx["is_comp"][idx])
    sd0 = float(ev["sigma_n"])
    dm = mp_det(float(ev["mu"][0]), sd0, max(v - res / 2, 1e-300), v + res / 2)
    cm = float(mp.log(mp.ncdf((mp.log(LOD) - float(ev["mu"][1])) / sd0)))
    rows.append((v, res, abs(float(ev["logp_detected"]) - d), abs(float(ev["logp_detected"]) - dm), abs(float(ev["logp_censored"]) - c), abs(float(ev["logp_censored"]) - cm)))
    wd, wc = max(wd, rows[-1][2]), max(wc, rows[-1][4])
    wdm, wcm = max(wdm, rows[-1][3]), max(wcm, rows[-1][5])
for r in rows:
    say(f"   v = {r[0]:g}, resolucion {r[1]:g}: |modelo - quad| deteccion {r[2]:.1e} (vs mpmath 40 digitos {r[3]:.1e}); censurada {r[4]:.1e} (vs mpmath {r[5]:.1e})")
report_num("1a. deteccion con intervalo [v-d/2, v+d/2): potencial = log de la integral (quad)", wd, f"(vs mpmath: {wdm:.1e})")
report_num("1b. no deteccion bajo L: potencial = log P(y < log L) (quad)", wc, f"(vs mpmath: {wcm:.1e})")

# ------------------------------------------------------------------------ 2. muestra real
say("\n-- 2. Muestra real: 10 observaciones de Cd (detectadas y censuradas) con sigma_tot y rho fijos --")
det_ids, cen_ids = np.where(~CEN)[0][:5].tolist(), np.where(CEN)[0][:5].tolist()
comp_all = ctx["is_comp"]
if not comp_all[cen_ids].any():
    cen_ids[-1] = int(np.where(CEN & comp_all)[0][0])
idx = np.array(sorted(det_ids + cen_ids))
value, cens, comp = VAL[idx], CEN[idx], comp_all[idx]
model = build(idx, value, cens, RES, LOD)
SIG, RHO = 1.7, 0.45
ev = evaluate(model, sigma_tot=SIG, rho=RHO, beta0=1.8, log_tau=-0.55)
d, c = manual(ev, np.where(cens, 1.0, value), cens, RES, LOD, comp)
say(f"   {int((~cens).sum())} detectadas y {int(cens.sum())} censuradas, de las cuales {int((cens & comp).sum())} compuestas; sigma_tot = {SIG}, rho = {RHO}")
report_num("2a. logp de las detecciones: modelo PyMC = calculo manual (quad)", abs(float(ev["logp_detected"]) - d),
           f"modelo {float(ev['logp_detected']):.10f}, manual {d:.10f}")
report_num("2b. logp de las censuradas: modelo PyMC = calculo manual (quad)", abs(float(ev["logp_censored"]) - c),
           f"modelo {float(ev['logp_censored']):.10f}, manual {c:.10f}")
sn_exp = SIG * np.sqrt(1 - RHO)
report("2c. sigma_n fijado = sigma_tot*sqrt(1-rho) (eta = sigma_tot*sqrt(rho))", abs(float(ev["sigma_n"]) - sn_exp) < 1e-12,
       f"sigma_n modelo {float(ev['sigma_n']):.12f}, esperado {sn_exp:.12f}; eta = {SIG * np.sqrt(RHO):.6f}")
sdv = sd_vec(ev, comp)
phi_det = sum(np.log(stats.norm.cdf(np.log(value[i] + RES / 2), ev["mu"][i], sdv[i]) - stats.norm.cdf(np.log(value[i] - RES / 2), ev["mu"][i], sdv[i]))
              for i in np.where(~cens)[0])
report_num("2d. formula cerrada con Phi (extremos en log) = potencial", abs(float(ev["logp_detected"]) - phi_det))

# ------------------------------------------------------------------------ 3. propiedades
say("\n-- 3. Propiedades --")
v_lin = sum(np.log(max(stats.norm.cdf(value[i] + RES / 2, ev["mu"][i], sdv[i]) - stats.norm.cdf(value[i] - RES / 2, ev["mu"][i], sdv[i]), 1e-300)) for i in np.where(~cens)[0])
report("3a. los extremos del intervalo pasan a log antes de evaluar Phi",
       abs(float(ev["logp_detected"]) - d) < TOL_OP and abs(float(ev["logp_detected"]) - v_lin) > 1.0,
       f"con extremos en log la diferencia es {abs(float(ev['logp_detected']) - d):.1e}; con extremos lineales seria {abs(float(ev['logp_detected']) - v_lin):.1f}")

df = ctx["df"]
t1 = pd.read_csv(PROJ / "figuras" / "TABLE1_dataset_summary.csv").set_index("analyte")
ok_ld, desc = True, []
for a, gg in df.groupby("analyte"):
    rl = gg["reported_limit"].dropna().unique()
    nc = int(gg.censored.sum())
    if nc > 0:
        mind = float(gg[~gg.censored].value.min())
        ok_ld &= len(rl) == 1 and np.isclose(rl[0], float(t1.loc[a, "reported_LOD"])) and mind >= rl[0]
        desc.append(f"{a}: LD {rl[0]}, minimo detectado {mind}")
    else:
        ok_ld &= len(rl) == 0
report("3b. cada analito con censura tiene un unico LD en reported_limit, igual al de TABLE1, y ninguna deteccion queda bajo el LD; los sin censura no tienen LD", ok_ld, "; ".join(desc))
nb02 = (PROJ / "notebooks" / "_src" / "nb02.py").read_text(encoding="utf-8")
cvs = (PROJ / "src" / "cv_cd_LD.py").read_text(encoding="utf-8")
report("3c. el LD que recibe el modelo principal (nb02.metal_arrays) y la validacion cruzada del Cd (cv_cd_LD.py) sale de reported_limit",
       'lod = float(g["reported_limit"].iloc[0])' in nb02 and '"reported_limit"' in cvs, "en el enmascaramiento el umbral es el cuantil, por diseno")
n_obs_rv, pots = len(model.observed_RVs), [p.name for p in model.potentials]
report("3d. el redondeo no se cuenta dos veces", n_obs_rv == 0 and sorted(pots) == ["logp_censored", "logp_detected"],
       f"variables observadas = {n_obs_rv}; potenciales = {pots}; una deteccion entra solo como integral sobre su intervalo de redondeo, sin densidad puntual adicional")
c_tau, c_notau = manual(ev, np.where(cens, 1.0, value), cens, RES, LOD, comp, True)[1], manual(ev, np.where(cens, 1.0, value), cens, RES, LOD, comp, False)[1]
report("3e. la sigma_i de las muestras compuestas incluye tau (sd_i = sigma_n * exp(log_tau * compuesta))",
       abs(float(ev["logp_censored"]) - c_tau) < TOL_OP and abs(float(ev["logp_censored"]) - c_notau) > 1e-3,
       f"el potencial coincide con el calculo con tau (dif {abs(float(ev['logp_censored']) - c_tau):.1e}); sin tau diferiria {abs(float(ev['logp_censored']) - c_notau):.3f} "
       f"({int((cens & comp).sum())} censuradas compuestas en la muestra). Nota: ninguna deteccion de Cd es compuesta (las 23 son simples)")
n_comp_det = {a: int(((~gg.censored) & (gg.sample_type == "composite")).sum()) for a, gg in df.groupby("analyte")}
say(f"   detecciones compuestas por analito: {n_comp_det}")

# estabilidad
src = Path(sb.__file__).read_text(encoding="utf-8")
FIT = {"As": "main_As.nc", "Ba": "main_Ba.nc", "Pb": "main_Pb.nc", "Hg": "probe_Hg_strict_2026-10-26_ta0999.nc", "Cd": "flip_LD_Cd.nc"}
worst_z, nonfinite, total = 0.0, 0, 0
for a, f in FIT.items():
    p = az.from_netcdf(PROJ / "outputs" / "idata" / f).posterior
    gg = df[df.analyte == a].set_index("location_id").loc[ctx["loc"].index]
    v, ce = gg["value"].to_numpy(float), gg["censored"].to_numpy(bool)
    res_a = float(gg["resolution"].iloc[0])
    mu = p["mu"].values.reshape(-1, len(v))
    sd = p["sigma_n"].values.reshape(-1, 1) * np.exp(p["log_tau"].values.reshape(-1, 1) * ctx["is_comp"][None, :])
    det = ~ce
    hi = (np.log(v[det] + res_a / 2) - mu[:, det]) / sd[:, det]
    lo = (np.log(np.maximum(v[det] - res_a / 2, 1e-300)) - mu[:, det]) / sd[:, det]
    a_, b_ = special.log_ndtr(hi), special.log_ndtr(lo)
    with np.errstate(divide="ignore", invalid="ignore"):
        ld_ = a_ + np.log1p(-np.exp(b_ - a_))
    nonfinite += int((~np.isfinite(ld_)).sum())
    total += ld_.size
    worst_z = max(worst_z, float(np.abs(np.concatenate([hi.ravel(), lo.ravel()])).max()))
report("3f. la diferencia de CDF (log-diff-exp) es finita en todas las evaluaciones de los 5 ajustes finales",
       "pt.log1p(-pt.exp(b - a))" in src and nonfinite == 0,
       f"formula a + log1p(-exp(b-a)); {nonfinite} valores no finitos de {total} (iteraciones posteriores x detecciones); |z| maximo = {worst_z:.2f}")
zz = np.array([4.0, 6.0, 8.0, 10.0, 12.0])
with np.errstate(divide="ignore", invalid="ignore"):
    ld_ = special.log_ndtr(zz + 0.04) + np.log1p(-np.exp(special.log_ndtr(zz) - special.log_ndtr(zz + 0.04)))
ref = np.array([float(mp.log(mp.ncdf(-z) - mp.ncdf(-z - 0.04))) for z in zz])
say("   limite numerico (informativo, no es falla de los datos): intervalo de 0.04 sd en la cola superior, z = " + ", ".join(f"{z:g}" for z in zz) +
    " -> formula del modelo: " + ", ".join(f"{x:.4g}" for x in ld_) + " | referencia mpmath: " + ", ".join(f"{x:.4g}" for x in ref))
say("   (la formula da -inf cuando ambos logcdf se acercan a 0, z > ~8 en la cola superior; los datos llegan a |z| = " + f"{worst_z:.1f})")

# L/2 solo en referencia
say("")
default_false = "substitute_half_lod=False" in src
sites = []
for pth in list((PROJ / "src").glob("*.py")) + list((PROJ / "notebooks" / "_src").glob("*.py")):
    if pth.name == "sbmodel.py" or pth.name.startswith("v17_"):
        continue
    for i, line in enumerate(pth.read_text(encoding="utf-8").splitlines(), 1):
        if "substitute_half_lod=True" in line or "substitute_half_lod=(model_name" in line:
            sites.append((pth.relative_to(PROJ).as_posix(), i))
ctx_ok = []
for f_, ln in sites:
    lines = (PROJ / f_).read_text(encoding="utf-8").splitlines()
    window = "\n".join(lines[max(0, ln - 6): ln + 2])
    ctx_ok.append(bool(re.search(r"GP with L/2|L/2 substitution|sim_substitution|model_name|substitution", window)))
m_sub = build(idx, value, cens, RES, LOD, substitute_half_lod=True)
ev_sub = evaluate(m_sub, sigma_tot=SIG, rho=RHO, beta0=1.8, log_tau=-0.55)
vv = np.where(cens, LOD / 2.0, value)
sdv2 = sd_vec(ev_sub, comp)
d_sub = sum(quad_det(ev_sub["mu"][i], sdv2[i], vv[i] - RES / 2, vv[i] + RES / 2) for i in range(len(vv)))
report("3g. la sustitucion L/2 solo entra en los modelos de referencia",
       default_false and "logp_censored" not in m_sub.named_vars and abs(float(ev_sub["logp_detected"]) - d_sub) < TOL_OP and all(ctx_ok),
       f"default substitute_half_lod=False: {default_false}; con L/2 desaparece logp_censored y todo se trata como deteccion con el valor LD/2 (dif vs quad {abs(float(ev_sub['logp_detected']) - d_sub):.1e}); "
       f"{len(sites)} llamadas con substitute_half_lod=True, todas en modelos 'GP with L/2'/sustitucion: " + ", ".join(f"{a}:{b}" for a, b in sites))
mc = (PROJ / "notebooks" / "_src" / "worker_v4.py").read_text(encoding="utf-8").replace("\r\n", "\n")
report("3h. el modelo censurado de los experimentos no sustituye (MODELS['censored GP'] = limit_as_parameter=False, sin substitute_half_lod)",
       'MODELS = {\n    "censored GP": dict(limit_as_parameter=False),\n    "GP with L/2": dict(substitute_half_lod=True),' in mc, "worker_v4.py:50-53")

# ------------------------------------------------------------------------ 4. origen de la diferencia numerica
say("\n-- 4. Precision de logcdf de PyMC (origen de las diferencias de 1e-8 en las pruebas numericas) --")
zg = np.concatenate([np.linspace(-38, -8, 31), np.linspace(-8, 8, 161)])
mdl = pm.Model()
fn = pm.Model().compile_fn if False else None
x = pm.Model()
with x:
    zt = pm.Normal.dist(0.0, 1.0)
import pytensor.tensor as pt  # noqa: E402
import pytensor  # noqa: E402
zv = pt.vector("z")
f_lcdf = pytensor.function([zv], pm.logcdf(zt, zv))
err = np.abs(f_lcdf(zg) - special.log_ndtr(zg))
errmp = np.array([abs(f_lcdf(np.array([z]))[0] - float(mp.log(mp.ncdf(z)))) for z in zg[::5]])
report("4. pm.logcdf(Normal) coincide con scipy.special.log_ndtr en z in [-38, 8] con error absoluto del orden de 1e-8 (no es un error de formula)",
       err.max() < 1e-7, f"max |pm.logcdf - log_ndtr| = {err.max():.2e} (vs mpmath en una submuestra: {errmp.max():.2e}); el error de logcdf se amplifica en intervalos estrechos (resolucion 1 sobre valores de 58000)")

n_ok = sum(ok for _, ok in results)
say(f"\nRESUMEN: {n_ok}/{len(results)} pruebas PASA ({sum(1 for n, ok in results if not ok)} FALLA)")
for nme, ok in results:
    say(f"  {'PASA ' if ok else 'FALLA'}  {nme}")
(OUTD / "test_verosimilitud.txt").write_text("\n".join(log), encoding="utf-8")
