"""T6. Soporte de las muestras compuestas: las 5 submuestras de cada parcela de fondo.

Coordenadas UTM 18S transcritas a mano de la Tabla 6-24 del informe OEFA 00341-2018 (paginas impresas
35 a 38; el PDF es un escaneo sin texto). Orden por parcela: A (centro), B, C, D, E, tal como estan
impresas, sin corregir. La transcripcion se comprueba contra el punto de cada parcela en el dato del
estudio, que debe coincidir con A.

Salidas: outputs/sens_r3/T6_submuestras.csv, T6_submuestras_coordenadas.csv
"""
import numpy as np
import pandas as pd

from sens_r3_common import OUTD, PROJ

# parcela: E,N de A, B, C, D, E
TABLA = """
NFY-1   504596 8581217 504596 8581202 504581 8581217 504596 8581231 504610 8581217
NFY-2   504640 8581217 504639 8581202 504625 8581217 504640 8581231 504654 8581217
NFY-3   504684 8581217 504684 8581202 504669 8581217 504683 8581231 504698 8581217
NFY-4   504713 8581173 504713 8581158 504698 8581173 504713 8581188 504728 8581173
NFY-5   504669 8581173 504669 8581159 504654 8581173 504669 8581188 504684 8581173
NFY-6   504654 8581130 504654 8581115 504640 8581130 504654 8581144 504669 8581130
NFY-7   504771 8581057 504771 8581043 504756 8581057 504771 8581071 504786 8581057
NFY-8   504727 8581042 504727 8581028 504713 8581043 504727 8581057 504742 8581042
NFY-9   504648 8581057 504683 8581043 504669 8581057 504683 8581072 504698 8581057
NFY-10  504669 8581014 504669 8580999 504654 8581013 504669 8581028 504684 8581014
NFY-11  504654 8580970 504654 8580955 504640 8580970 504654 8580984 504669 8580970
NFY-12  504537 8581014 504537 8580999 504523 8581014 504537 8581028 504552 8581014
NFY-13  504493 8581028 504493 8581014 504479 8581028 504493 8581043 504508 8581028
NFY-14  504449 8581028 504450 8581013 504435 8581028 504450 8581042 504464 8581028
NFY-15  504405 8581013 504406 8580999 504391 8581013 504406 8581028 504420 8581013
NFSB-1  504483 8584772 504483 8584787 504498 8584773 504483 8584758 504468 8584773
NFSB-2  504439 8584773 504439 8584787 504454 8584772 504439 8584758 504425 8584773
NFSB-3  504395 8584773 504395 8584787 504410 8584772 504395 8584758 504381 8584773
NFSB-4  504351 8584773 504351 8584787 504366 8584773 504352 8584758 504337 8584773
NFSB-5  504395 8584817 504395 8584831 504410 8584816 504396 8584802 504381 8584816
NFSB-6  504440 8584816 504439 8584831 504454 8584816 504439 8584802 504425 8584816
NFSB-7  504483 8584816 504483 8584831 504498 8584816 504483 8584801 504468 8584816
NFSB-8  504527 8584816 504527 8584831 504542 8584816 504527 8584801 504512 8584816
NFSB-9  504527 8584860 504527 8584874 504542 8584860 504527 8584845 504512 8584860
NFSB-10 504483 8584860 504483 8584874 504498 8584860 504483 8584845 504469 8584860
NFSB-11 504439 8584860 504439 8584875 504454 8584860 504439 8584845 504424 8584860
NFSB-12 504527 8584903 504527 8584918 504541 8584903 504527 8584889 504512 8584903
NFSB-13 504571 8584904 504571 8584918 504586 8584904 504571 8584889 504556 8584903
NFSB-14 504615 8584903 504615 8584917 504629 8584903 504615 8584888 504600 8584903
NFSB-15 504615 8584947 504615 8584961 504629 8584947 504615 8584932 504600 8584947
"""


def main():
    df = pd.read_csv(PROJ / "data" / "final" / "santa_barbara_soil.csv")
    modelo = df[df.stratum == "background"].drop_duplicates("location_id").set_index("point_name")[["easting", "northing"]]
    filas, coords = [], []
    for linea in TABLA.split("\n"):
        if not linea.strip():
            continue
        nombre, *v = linea.split()
        xy = np.array(v, float).reshape(5, 2)
        for letra, (e, n) in zip("ABCDE", xy):
            coords.append({"parcela": nombre, "submuestra": letra, "easting": e, "northing": n})
        p = modelo.loc[nombre].to_numpy(float)
        d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        al_punto = np.sqrt(((xy - p) ** 2).sum(1))
        filas.append({"parcela": nombre, "punto_modelo_E": p[0], "punto_modelo_N": p[1],
                      "punto_modelo_coincide_con_A": bool(np.abs(xy[0] - p).max() < 0.5),
                      "max_dist_entre_submuestras_m": d.max(), "max_dist_submuestra_al_punto_m": al_punto.max(),
                      "dist_media_al_punto_m": al_punto.mean(),
                      "dist_centroide_al_punto_m": float(np.hypot(*(xy.mean(0) - p)))})
    t = pd.DataFrame(filas)
    assert len(t) == 30 and set(t.parcela) == set(modelo.index)
    pd.DataFrame(coords).to_csv(OUTD / "T6_submuestras_coordenadas.csv", index=False)
    t.to_csv(OUTD / "T6_submuestras.csv", index=False)
    print(t.round(1).to_string(index=False))
    print(f"\npunto del modelo = submuestra A en {int(t.punto_modelo_coincide_con_A.sum())} de 30 parcelas")
    cols = ["max_dist_entre_submuestras_m", "max_dist_submuestra_al_punto_m", "dist_media_al_punto_m", "dist_centroide_al_punto_m"]
    print(t[cols].agg(["min", "median", "max"]).round(1).to_string())


if __name__ == "__main__":
    main()
