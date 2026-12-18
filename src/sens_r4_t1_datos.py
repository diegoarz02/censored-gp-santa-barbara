"""Sensibilidad R4, paso 1: conjunto de datos con HPA-07/S-1 en la ubicacion del horno HPA-07 (n = 115).

    python src/sens_r4_t1_datos.py

No toca data/final. Lee el libro de datos abiertos del OEFA (data/fase1/oefa/suelo__EAC-COMPO-AMBIE-SUELO.xlsx),
reconstruye el punto L072 de data/final a partir de sus dos muestras (comprobacion de que el procedimiento
es el publicado), y escribe en outputs/sens_r4/:

  datos_variante_n115.csv         mismo formato que data/final/santa_barbara_soil.csv, con 115 ubicaciones
  T1_origen_coordenada.csv        filas del libro del OEFA de los cinco puntos HPA (coordenadas, altitud, hora)
  T1_dos_muestras.csv             valores de HPA-03/S-2 y HPA-07/S-1, su media geometrica y la diferencia con ella
  T1_covariables_nuevo_punto.csv  covariables del punto reubicado y comprobacion del procedimiento en los 114
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import rowcol

PROJ = Path(__file__).resolve().parent.parent
OUTD = PROJ / "outputs" / "sens_r4"
OUTD.mkdir(parents=True, exist_ok=True)

DIR_OEFA = PROJ / "data" / "fase1" / "oefa"
DIR_COV = PROJ / "data" / "fase1" / "covariables"
EVALUATION, REPORT_ID = "Santa Bárbara", "INFORME N° 00341-2018-OEFA/DEAM-STEC"
ANALYTES = {"Mercurio": "Hg", "Plomo": "Pb", "Arsénico": "As", "Bario": "Ba", "Cadmio": "Cd",
            "Cobalto": "Co", "Antimonio": "Sb", "Plata": "Ag", "Bismuto": "Bi", "Níquel": "Ni"}
STRATUM_MAP = {"Área de potencial interés": "potential_interest", "Nivel de fondo": "background", "-": "unlabelled"}
SUPPORT_MAP = {"Simple": "simple", "Compuesta": "composite"}
HORNO_HPA07 = (502838.0, 8585074.0)        # informe OEFA, tabla 6-30 (pagina 46 del PDF)
P_ORIGEN, P_CORRECTO = "HPA-07/S-1", "HPA-03/S-2"
NUEVO_ID = "L115"


def parse_value(txt):
    if pd.isna(txt):
        return (np.nan, np.nan, np.nan)
    s = str(txt).strip().replace(",", ".")
    cens = s.startswith("<")
    try:
        num = float(s.lstrip("<").strip())
    except ValueError:
        return (np.nan, np.nan, np.nan)
    return (np.nan, True, num) if cens else (num, False, np.nan)


def leer_libro():
    raw = pd.read_excel(DIR_OEFA / "suelo__EAC-COMPO-AMBIE-SUELO.xlsx", dtype=str)
    cols = {"número de informe": "report", "nombre de la evaluación": "evaluation", "procedencia de la muestra": "provenance",
            "procedencia especifica de la muestra": "stratum_raw", "nombre del punto": "point_name", "este": "easting",
            "norte": "northing", "altitud": "elev_oefa", "descripción de ubicación": "description",
            "tipo de muestra": "sample_type_raw", "tipo de análisis": "analysis_type", "fecha": "date", "hora": "time",
            "valor": "value_txt", "parámetro": "analyte_es"}
    raw.columns = [cols.get(str(c).strip().lower(), str(c).strip().lower()) for c in raw.columns]
    sb = raw[raw["evaluation"].astype(str).str.contains(EVALUATION, case=False, na=False)].copy()
    assert sb["report"].nunique() == 1 and sb["report"].iloc[0] == REPORT_ID
    sb = sb[(sb["analysis_type"] == "Metales totales") & (sb["provenance"] == "Suelo")].copy()
    parsed = sb["value_txt"].apply(parse_value)
    sb["value"], sb["censored"], sb["reported_limit"] = [p[0] for p in parsed], [p[1] for p in parsed], [p[2] for p in parsed]
    sb["censored"] = sb["censored"].astype(bool)
    sb["analyte"] = sb["analyte_es"].map(ANALYTES)
    sb = sb[sb["analyte"].notna()].copy()
    for c in ["easting", "northing", "elev_oefa"]:
        sb[c] = pd.to_numeric(sb[c], errors="coerce")
    return sb


def dem_tools():
    """Muestreo del DEM y pendiente de Horn, copia del procedimiento de notebooks/_src/nb01_dataset.py."""
    with rasterio.open(DIR_COV / "santa_barbara_dem_srtm30.tif") as src:
        dem = src.read(1).astype("float64")
        dem[dem == src.nodata] = np.nan
        tr = src.transform
    return dem, tr


def horn(z, dx, dy):
    zp = np.pad(z, 1, mode="edge")
    a, b, c = zp[:-2, :-2], zp[:-2, 1:-1], zp[:-2, 2:]
    d, _, f = zp[1:-1, :-2], zp[1:-1, 1:-1], zp[1:-1, 2:]
    g, h, i = zp[2:, :-2], zp[2:, 1:-1], zp[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * dx)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * dy)
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    aspect = (90.0 - np.degrees(np.arctan2(dzdy, -dzdx))) % 360.0
    return slope, aspect


def covariables(e, n, final, workings, dem, tr, lat_mid):
    """Covariables de uno o varios puntos (e, n en UTM 18S) con el procedimiento de nb01_dataset.py."""
    e, n = np.atleast_1d(e).astype(float), np.atleast_1d(n).astype(float)
    to_geo = Transformer.from_crs("EPSG:32718", "EPSG:4326", always_xy=True)
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32718", always_xy=True)
    lon, lat = to_geo.transform(e, n)
    m_lat = 111_132.92 - 559.82 * np.cos(2 * np.radians(lat_mid))
    m_lon = 111_412.84 * np.cos(np.radians(lat_mid)) - 93.5 * np.cos(3 * np.radians(lat_mid))
    dx, dy = tr.a * m_lon, -tr.e * m_lat
    slope, aspect = horn(dem, dx, dy)

    def sample(arr):
        r, c = rowcol(tr, lon, lat)
        r = np.clip(np.asarray(r), 0, arr.shape[0] - 1)
        c = np.clip(np.asarray(c), 0, arr.shape[1] - 1)
        return arr[r, c]

    def dist(sub):
        t = sub[["easting", "northing"]].to_numpy(float)
        return np.sqrt(((np.c_[e, n][:, None] - t[None]) ** 2).sum(-1)).min(1)

    hv_e, hv_n = to_utm.transform(-74.9758, -12.7867)
    return pd.DataFrame({"lon": lon, "lat": lat, "elev_dem": sample(dem), "slope_deg": sample(slope), "aspect_deg": sample(aspect),
                         "dist_waste_dump_m": dist(workings[workings.feature_type == "waste_dump"]),
                         "dist_adit_m": dist(workings[workings.feature_type == "outcrop_adit"]),
                         "dist_any_working_m": dist(workings), "dist_city_m": np.hypot(e - hv_e, n - hv_n)})


def combinar(g):
    """Misma regla que nb01: media geometrica si ambas estan cuantificadas; censurada si ambas lo estan."""
    if len(g) == 1:
        return g["value"].iloc[0], bool(g["censored"].iloc[0])
    if (~g["censored"]).all():
        return float(np.exp(np.log(g["value"]).mean())), False
    if g["censored"].all():
        return np.nan, True
    return float(np.exp(np.log(g.loc[~g["censored"], "value"]).mean())), False


def main():
    final = pd.read_csv(PROJ / "data" / "final" / "santa_barbara_soil.csv")
    workings = pd.read_csv(PROJ / "data" / "final" / "mine_workings.csv")
    sb = leer_libro()

    # ---- 1. De donde sale el error: filas del libro del OEFA
    hpa = sb[sb["point_name"].str.contains("HPA-0[37]/S-", regex=True)].drop_duplicates("point_name")
    cols = ["point_name", "easting", "northing", "elev_oefa", "date", "time", "description"]
    origen = hpa[cols].sort_values("point_name")
    origen.to_csv(OUTD / "T1_origen_coordenada.csv", index=False, encoding="utf-8-sig")
    print("Libro del OEFA (suelo__EAC-COMPO-AMBIE-SUELO.xlsx):")
    print(origen.to_string(index=False))
    a = origen.set_index("point_name")
    igual = (a.loc[P_ORIGEN, ["easting", "northing", "elev_oefa"]].to_numpy(float)
             == a.loc[P_CORRECTO, ["easting", "northing", "elev_oefa"]].to_numpy(float)).all()
    print(f"\n{P_ORIGEN} y {P_CORRECTO} comparten este, norte y altitud en el libro del OEFA: {bool(igual)}")
    otros = [p.name for p in sorted(DIR_OEFA.glob("suelo__*.xlsx")) if p.name != "suelo__EAC-COMPO-AMBIE-SUELO.xlsx"]
    print("otros libros de suelo revisados (sin puntos HPA-03/HPA-07 en la evaluacion de Santa Barbara):", len(otros))

    # ---- 2. Las dos muestras
    s2 = sb[sb["point_name"].isin([P_CORRECTO, P_ORIGEN])]
    filas, comp = [], {}
    for an, g in s2.groupby("analyte"):
        v = {p: g[g.point_name == p].iloc[0] for p in (P_CORRECTO, P_ORIGEN)}
        val, cen = combinar(g)
        comp[an] = (val, cen)
        r = {"analyte": an}
        for p in (P_CORRECTO, P_ORIGEN):
            r[f"{p}_valor"] = v[p]["value"]
            r[f"{p}_censurado"] = bool(v[p]["censored"])
        r["promedio_geometrico_publicado"] = val
        r["promedio_censurado"] = cen
        for p in (P_CORRECTO, P_ORIGEN):
            r[f"{p}_sobre_promedio"] = (v[p]["value"] / val) if np.isfinite(v[p]["value"]) and np.isfinite(val) else np.nan
        filas.append(r)
    dos = pd.DataFrame(filas)

    pub = final[final.location_id == "L072"].set_index("analyte")
    dif = max(abs(pub.loc[an, "value"] - comp[an][0]) for an in comp if np.isfinite(comp[an][0]))
    cen_ok = all(bool(pub.loc[an, "censored"]) == comp[an][1] for an in comp)
    print(f"\nReconstruccion de L072 desde las dos muestras: diferencia maxima con data/final {dif:.2e}; censura igual {cen_ok}")
    assert dif < 1e-6 and cen_ok, "el procedimiento no reproduce L072"
    dos["L072_publicado_en_data_final"] = dos["analyte"].map(pub["value"])
    dos.to_csv(OUTD / "T1_dos_muestras.csv", index=False, encoding="utf-8-sig")
    print(dos[dos.analyte.isin(["Cd", "Hg", "As", "Pb", "Ba"])].round(3).to_string(index=False))

    # ---- 3. Covariables: el procedimiento reproduce los 114
    dem, tr = dem_tools()
    lat_mid = float(final["lat"].mean())
    loc = final.drop_duplicates("location_id").set_index("location_id")
    chk = covariables(loc["easting"].to_numpy(), loc["northing"].to_numpy(), final, workings, dem, tr, lat_mid)
    chk.index = loc.index
    comprobacion = {c: float(np.abs(chk[c] - loc[c]).max()) for c in ["elev_dem", "slope_deg", "aspect_deg", "dist_waste_dump_m",
                                                                      "dist_adit_m", "dist_any_working_m", "dist_city_m"]}
    print("\nProcedimiento de covariables frente a data/final (diferencia maxima absoluta en las 114):")
    print({k: float(f"{v:.2e}") for k, v in comprobacion.items()})
    assert max(comprobacion.values()) < 1e-3, "las covariables recalculadas no reproducen las publicadas"

    # ---- 4. Punto reubicado
    e1, n1 = HORNO_HPA07
    nuevo = covariables(e1, n1, final, workings, dem, tr, lat_mid).iloc[0]
    offset = float((loc["elev_oefa"] - loc["elev_dem"]).median())
    elev_oefa_nuevo = float(nuevo["elev_dem"] + offset)
    elev_archivo = float(a.loc[P_ORIGEN, "elev_oefa"])
    cov_tab = pd.DataFrame([{
        "punto": P_ORIGEN, "easting": e1, "northing": n1, **nuevo.to_dict(),
        "elev_oefa_usada": elev_oefa_nuevo, "elev_oefa_en_libro": elev_archivo, "mediana_elev_oefa_menos_dem_114": offset,
        "elev_oefa_HPA-07/S-2_libro": float(a.loc["HPA-07/S-2", "elev_oefa"]), "elev_oefa_HPA-07/S-3_libro": float(a.loc["HPA-07/S-3", "elev_oefa"]),
        "dist_a_HPA-07/S-2_m": float(np.hypot(e1 - a.loc["HPA-07/S-2", "easting"], n1 - a.loc["HPA-07/S-2", "northing"])),
        "dist_a_HPA-07/S-3_m": float(np.hypot(e1 - a.loc["HPA-07/S-3", "easting"], n1 - a.loc["HPA-07/S-3", "northing"])),
        "dist_a_ubicacion_publicada_m": float(np.hypot(e1 - 504131, n1 - 8581424))}])
    cov_tab.to_csv(OUTD / "T1_covariables_nuevo_punto.csv", index=False, encoding="utf-8-sig")
    print("\nPunto reubicado:")
    print(cov_tab.T.to_string())

    # ---- 5. Conjunto de 115 ubicaciones
    base = final[final.location_id != "L072"].copy()
    one = final[final.location_id == "L072"].copy()
    meta = sb.drop_duplicates("point_name").set_index("point_name")
    filas = []
    for pname, lid, coord, flag, cov_row in [
            (P_CORRECTO, "L072", (504131.0, 8581424.0), False, None),
            (P_ORIGEN, NUEVO_ID, HORNO_HPA07, True, nuevo)]:
        for an in ANALYTES.values():
            r = s2[(s2.point_name == pname) & (s2.analyte == an)].iloc[0]
            ref = one[one.analyte == an].iloc[0].copy()          # plantilla: limite, resolucion, normas, rol
            ref["location_id"], ref["point_name"], ref["easting"], ref["northing"] = lid, pname, coord[0], coord[1]
            ref["value"], ref["censored"] = r["value"], bool(r["censored"])
            ref["date"] = pd.to_datetime(meta.loc[pname, "date"]).date().isoformat()
            ref["description"] = meta.loc[pname, "description"]
            ref["stratum"] = STRATUM_MAP[meta.loc[pname, "stratum_raw"]]
            ref["sample_type"] = SUPPORT_MAP[meta.loc[pname, "sample_type_raw"]]
            ref["coord_flag"] = flag
            if cov_row is not None:
                for c in ["lon", "lat", "elev_dem", "slope_deg", "aspect_deg", "dist_waste_dump_m", "dist_adit_m",
                          "dist_any_working_m", "dist_city_m"]:
                    ref[c] = cov_row[c]
                ref["elev_oefa"] = elev_oefa_nuevo
            else:
                ref["elev_oefa"] = float(meta.loc[pname, "elev_oefa"])
            filas.append(ref)
    var = pd.concat([base, pd.DataFrame(filas)], ignore_index=True)
    var = var.sort_values(["analyte", "location_id"]).reset_index(drop=True)
    assert var.location_id.nunique() == 115 and len(var) == 1150
    var.to_csv(OUTD / "datos_variante_n115.csv", index=False)
    print(f"\ndatos_variante_n115.csv: {len(var)} filas, {var.location_id.nunique()} ubicaciones")
    for an in ["Cd", "Hg", "As", "Pb", "Ba"]:
        g = var[(var.analyte == an) & var.location_id.isin(["L072", NUEVO_ID])].set_index("location_id")
        print(an, g[["value", "censored"]].to_dict("index"))


if __name__ == "__main__":
    sys.exit(main())
