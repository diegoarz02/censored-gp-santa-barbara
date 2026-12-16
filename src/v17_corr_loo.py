"""V17 T6 -- comprobacion puntual: correlacion de las contribuciones por punto del elpd-LOO (univariado L=LD vs LMC), varias definiciones."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks" / "_src"))
import arviz as az  # noqa: E402
import numpy as np  # noqa: E402

import masking_worker as mw  # noqa: E402
import q1_r3_coreg_dse as Q  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "outputs"
ctx = mw._context()
g = ctx["df"][ctx["df"].analyte == "Cd"].set_index("location_id").loc[ctx["loc"].index]
value, censored = g["value"].to_numpy(float), g["censored"].to_numpy(bool)
res, lod = float(g["resolution"].iloc[0]), float(g["reported_limit"].iloc[0])
iu = az.from_netcdf(OUT / "idata" / "flip_LD_Cd.nc")
il = az.from_netcdf(OUT / "idata" / "lmc_cd_sb_ag.nc")
llu = Q.pointwise_loglik_univariate_LD(iu, value, censored, res, lod)
lll, postl = Q.pointwise_loglik_lmc_cd(il, value, censored, res, lod, ctx["is_bg"], ctx["cov"])
lu = az.loo(Q.to_idata_with_ll(llu, iu.posterior), pointwise=True, var_name="y")
lm = az.loo(Q.to_idata_with_ll(lll, postl), pointwise=True, var_name="y")
print([a for a in dir(lu) if not a.startswith("_")][:30])
elu = np.asarray(lu.elpd_i).ravel() if hasattr(lu, "elpd_i") else None
elm = np.asarray(lm.elpd_i).ravel() if hasattr(lm, "elpd_i") else None
print("corr elpd_i (loo punto a punto)       :", np.corrcoef(elu, elm)[0, 1])
a, b = llu.reshape(-1, llu.shape[-1]), lll.reshape(-1, lll.shape[-1])
from scipy.special import logsumexp  # noqa: E402
lpd_u = logsumexp(a, 0) - np.log(a.shape[0])
lpd_m = logsumexp(b, 0) - np.log(b.shape[0])
print("corr lpd_i (sin LOO)                  :", np.corrcoef(lpd_u, lpd_m)[0, 1])
print("corr de las diferencias               :", np.corrcoef(elu - elm, elm)[0, 1])
print("elpd:", lu.elpd, lm.elpd, " dif:", lm.elpd - lu.elpd, " sd(diff_i)*sqrt(n):", np.std(elm - elu, ddof=1) * np.sqrt(len(elu)))
print("corr de las contribuciones centradas  :", np.corrcoef(elu - elu.mean(), elm - elm.mean())[0, 1])
print("corr excluyendo los censurados        :", np.corrcoef(elu[~censored], elm[~censored])[0, 1], " solo censurados:", np.corrcoef(elu[censored], elm[censored])[0, 1])
