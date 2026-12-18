"""T1. Semillas que dependen de hash(): inventario, recuperacion de las efectivas y parche propuesto.

    python src/sens_r3_t1_semillas.py

Salidas en outputs/sens_r3/: T1_usos_hash.txt, T1_semillas_efectivas.csv, T1_parche_semillas.diff.
No modifica ningun script publicado.
"""
import difflib
import json
import re

import numpy as np
import pandas as pd

from sens_r3_common import OUTD, PROJ, blocks, data

SEED0_DEEP, SEED0_DIST = 20260923, 20260906


def usos():
    out = []
    for p in sorted(list(PROJ.glob("src/**/*.py")) + list(PROJ.glob("notebooks/**/*.py")) + list(PROJ.glob("notebooks/*.ipynb"))):
        if p.name.startswith("sens_r3_"):
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if re.search(r"(?<![\w.])hash\(", line):
                out.append(f"{p.relative_to(PROJ).as_posix()}:{i}: {line.strip()[:170]}")
    (OUTD / "T1_usos_hash.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def recuperar_kriging():
    """width95 y picp95 del kriging dependen solo de (mu, var) y de la semilla: busqueda exacta."""
    from pykrige.ok import OrdinaryKriging
    rows = []
    for path in sorted((PROJ / "outputs" / "h6_deep").glob("*_krig.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        ctx, value, _ = data(r["metal"])
        xy = ctx["xy"]
        test = blocks() == r["block"]
        train = ~test
        limit = float(np.quantile(value, r["level"]))
        cens = value < limit
        y_sub = np.log(np.where(cens[train], limit / 2, value[train]))
        ok = OrdinaryKriging(xy[train][:, 0], xy[train][:, 1], y_sub, variogram_model="spherical",
                             enable_plotting=False, coordinates_type="euclidean", nlags=12)
        mu, var = ok.execute("points", xy[test][:, 0], xy[test][:, 1])
        mu, sd = np.asarray(mu, float), np.sqrt(np.maximum(np.asarray(var, float), 1e-9))
        hallados = []
        for h in range(1000):
            seed = int(SEED0_DEEP + 1000 * r["replicate"] + 97 * int(r["level"] * 100) + 13 * h)
            d = mu[None, :] + np.random.default_rng(seed).standard_normal((800, len(mu))) * sd[None, :]
            w = np.mean(np.quantile(d, 0.975, axis=0) - np.quantile(d, 0.025, axis=0))
            if abs(w - r["width95"]) < 1e-9:
                hallados.append((h, seed))
        rows.append({"experimento": "enmascaramiento (kriging)", "archivo": f"outputs/h6_deep/{path.name}",
                     "metal": r["metal"], "nivel": r["level"], "replica": r["replicate"], "bloque": r["block"],
                     "semilla": hallados[0][1] if len(hallados) == 1 else np.nan,
                     "hash_mod_1000": hallados[0][0] if len(hallados) == 1 else np.nan,
                     "coincidencias": len(hallados), "metodo": "reconstruccion exacta de width95"})
    return rows


def recuperar_distancia():
    """La semilla decide la mascara de censura: se busca la que reproduce limite y censurados de prueba."""
    import h_masking_distance_censoring as hd
    ctx = hd.build_context()
    rows, candidatos = [], {}
    labels = blocks()
    for path in sorted((PROJ / "outputs" / "masking_distance").glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if "error" in r:
            continue
        g = ctx["df"][ctx["df"].analyte == r["metal"]].set_index("location_id").loc[ctx["loc"].index]
        value = g["value"].to_numpy(float)
        test = labels == r["block"]
        hallados = []
        for h in range(1000):
            seed = int(SEED0_DIST + 1000 * r["replicate"] + 97 * int(r["level"] * 100) + 13 * h)
            cens, limit = hd.distance_censoring(value, ctx["dist"], r["level"], seed)
            if abs(limit - r["limit"]) < 1e-9 and int(cens[test].sum()) == r["n_test_censored"]:
                hallados.append((h, seed))
        candidatos.setdefault(r["metal"], []).append({h for h, _ in hallados})
        rows.append({"experimento": "censura por distancia", "archivo": f"outputs/masking_distance/{path.name}",
                     "metal": r["metal"], "nivel": r["level"], "replica": r["replicate"], "bloque": r["block"],
                     "semilla": hallados[0][1] if len(hallados) == 1 else np.nan,
                     "hash_mod_1000": hallados[0][0] if len(hallados) == 1 else np.nan,
                     "coincidencias": len(hallados), "metodo": "reconstruccion de la mascara (limite y censurados de prueba)"})
    comun = {m: set.intersection(*c) for m, c in candidatos.items()}
    for row in rows:
        hs = comun[row["metal"]]
        row["candidatos_comunes_del_metal"] = len(hs)
        if len(hs) == 1:
            h = next(iter(hs))
            row["hash_mod_1000"] = h
            row["semilla"] = int(SEED0_DIST + 1000 * row["replica"] + 97 * int(row["nivel"] * 100) + 13 * h)
    print("censura por distancia, candidatos comunes por metal:", {m: sorted(c)[:10] for m, c in comun.items()})
    return rows


PARCHE = {
    "notebooks/_src/masking_worker.py": [
        ("seed = int(seed0 + 1000 * rep + 97 * int(level * 100) + 13 * hash(metal) % 1000)",
         "seed = seed_for(metal, block, rep, level, base=seed0)"),
        ("seed = int(seed0 + 31 * block + 7 * (hash(metal) % 100))", "seed = seed_for(metal, block, 0, 0.0, base=seed0)")],
    "notebooks/_src/worker_v4.py": [
        ("seed = int(SEED0 + 1000 * rep + 97 * int(level * 100) + 13 * (hash(metal) % 1000))",
         "seed = seed_for(metal, block, rep, level, base=SEED0)")],
    "src/cv_cd_LD.py": [("seed = int(SEED0 + 31 * b + 7 * (hash(\"Cd\") % 100))", "seed = seed_for(\"Cd\", b, 0, 0.0, base=SEED0)")],
    "src/h_cv_cd_limit_fix.py": [("seed = int(SEED0 + 31 * b + 7 * (hash(\"Cd\") % 100))", "seed = seed_for(\"Cd\", b, 0, 0.0, base=SEED0)")],
    "src/h_masking_distance_censoring.py": [
        ("seed = int(SEED0 + 1000 * rep + 97 * int(level * 100) + 13 * (hash(metal) % 1000))",
         "seed = seed_for(metal, rep % N_BLOCKS, rep, level, base=SEED0)")],
    "src/q1_t2_cobertura_50_80.py": [
        ("seed = int(SEED0 + 1000 * replicate + 97 * int(level * 100) + 13 * hash(metal) % 1000)",
         "seed = seed_for(metal, block, replicate, level, base=SEED0)")],
}
IMPORT = ["import sys as _sys  # semillas deterministas",
          "from pathlib import Path as _Path",
          "_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / \"src\" / \"sens_r3_seeds.py\").exists()) / \"src\"))",
          "from sens_r3_seeds import seed_for  # noqa: E402"]


def parche():
    chunks = []
    for rel, cambios in PARCHE.items():
        crudo = (PROJ / rel).read_bytes().decode("utf-8")
        nl = "\r\n" if "\r\n" in crudo else "\n"          # se conserva el fin de linea de cada archivo
        old = crudo.split(nl)
        new = list(old)
        for a, b in cambios:
            hits = [i for i, x in enumerate(new) if a in x]
            assert hits, (rel, a)
            for i in hits:
                new[i] = new[i].replace(a, b).split("   # identico")[0]
        # q1_t2 calcula block despues de la semilla: se sube esa linea
        if rel.endswith("q1_t2_cobertura_50_80.py"):
            i = next(i for i, x in enumerate(new) if "block = replicate % N_BLOCKS" in x)
            linea = new.pop(i)
            j = next(i for i, x in enumerate(new) if "seed = seed_for(" in x)
            new.insert(j, linea)
        fut = [i for i, x in enumerate(new) if x.startswith("from __future__")]
        pos = fut[0] + 1 if fut else next(i for i, x in enumerate(new) if x.startswith(("import ", "from ")))
        new[pos:pos] = IMPORT
        for x in difflib.unified_diff(old, new, f"a/{rel}", f"b/{rel}", lineterm=""):
            cabecera = x.startswith(("--- ", "+++ ", "@@"))
            chunks.append(x + ("\n" if cabecera else nl))
    (OUTD / "T1_parche_semillas.diff").write_bytes("".join(chunks).encode("utf-8"))
    print(f"parche: {len(PARCHE)} archivos -> T1_parche_semillas.diff (sin aplicar)")


if __name__ == "__main__":
    usos()
    parche()
    t = pd.DataFrame(recuperar_kriging() + recuperar_distancia())
    t.to_csv(OUTD / "T1_semillas_efectivas.csv", index=False)
    print(t.groupby(["experimento", "coincidencias"]).size())
    print(t.dropna().groupby(["experimento", "metal"])["hash_mod_1000"].unique())
