"""Semillas deterministas. `hash(str)` cambia en cada proceso (PYTHONHASHSEED); crc32 no.

Las usan los analisis de sensibilidad `src/sens_r3_*.py` y, desde v2.2.0, seis scripts que antes
derivaban la semilla de `hash()`: `notebooks/_src/masking_worker.py`, `notebooks/_src/worker_v4.py`,
`src/cv_cd_LD.py`, `src/h_cv_cd_limit_fix.py`, `src/h_masking_distance_censoring.py` y
`src/q1_t2_cobertura_50_80.py`. El cambio vale solo para corridas futuras: los resultados publicados salen
de los archivos archivados, que no se modificaron.
"""
import zlib


def seed_for(metal: str, block: int, replicate: int, level: float, base: int = 20260923) -> int:
    """Entero de 31 bits que depende solo de los argumentos, igual en cualquier proceso y equipo."""
    key = f"{base}|{metal}|{int(block)}|{int(replicate)}|{int(round(100 * float(level)))}"
    return zlib.crc32(key.encode("ascii")) & 0x7FFFFFFF


if __name__ == "__main__":
    for m in ("As", "Hg", "Pb"):
        print(m, seed_for(m, 0, 0, 0.8), seed_for(m, 1, 1, 0.8))
