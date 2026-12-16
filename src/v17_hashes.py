"""V17 -- SHA-256 de las entradas (CSV, NPZ, idata, JSON) que usa la auditoria.

  python src/v17_hashes.py write   -> outputs/v17_auditoria/hashes_entrada.txt
  python src/v17_hashes.py check   -> recalcula y compara con el archivo (debe dar 0 diferencias)
"""
import hashlib
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
OUTD = PROJ / "outputs" / "v17_auditoria"
OUTD.mkdir(parents=True, exist_ok=True)
FILE = OUTD / "hashes_entrada.txt"

PATTERNS = ["data/final/*", "figuras/*.csv", "outputs/idata/*.nc", "outputs/*.npz", "outputs/flip_ld_cd/*",
            "outputs/springer_r1/*.csv", "outputs/springer_r2/*.csv", "outputs/springer_r2/*.npz", "outputs/h6_deep/*.json",
            "outputs/a2_stress_test/*", "outputs/cv_folds/*", "outputs/cv_cd_LD/*", "outputs/c1_sbc/*.json",
            "outputs/c2_recovery/*.json", "outputs/v16_ppc/*.csv", "outputs/prior_sens/*", "outputs/inventario/*.csv",
            "notebooks/_src/sbmodel.py", "notebooks/_src/masking_worker.py", "src/estilo_figuras.py", "src/estilo_springer.py"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def collect():
    files = sorted({p for pat in PATTERNS for p in PROJ.glob(pat) if p.is_file()})
    return {p.relative_to(PROJ).as_posix(): sha(p) for p in files}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    now = collect()
    if mode == "write":
        FILE.write_text("\n".join(f"{h}  {k}" for k, h in now.items()) + "\n", encoding="utf-8")
        print(f"{len(now)} archivos hasheados -> {FILE}")
    else:
        old = {}
        for line in FILE.read_text(encoding="utf-8").splitlines():
            h, k = line.split("  ", 1)
            old[k] = h
        changed = [k for k in old if now.get(k) != old[k]]
        new = [k for k in now if k not in old]
        print(f"comparados {len(old)} | distintos: {len(changed)} | ausentes/cambiados: {changed[:10]} | nuevos no listados: {len(new)}")
        sys.exit(1 if changed else 0)
