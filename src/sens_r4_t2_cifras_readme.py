"""Sensibilidad R4, paso 4: cada cifra que citan los README y los textos de la release, con su archivo y su calculo.

    python src/sens_r4_t2_cifras_readme.py

Lee solo CSV ya generados en outputs/sens_r3/ y outputs/sens_r4/. Escribe outputs/sens_r4/T2_cifras_readme.csv
(clave, valor, fuente, calculo). Si falta la comparativa de R4, las claves de HPA-07/S-1 no se escriben.
"""
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
R3, R4 = PROJ / "outputs" / "sens_r3", PROJ / "outputs" / "sens_r4"
filas = []


def add(clave, valor, fuente, calculo):
    filas.append({"clave": clave, "valor": valor, "fuente": fuente, "calculo": calculo})


# ---- umbral calculado solo con entrenamiento
p = pd.read_csv(R3 / "T3_pares.csv")
for u in ("publicado", "umbral entrenamiento"):
    for ref in ("GP with L/2", "ordinary kriging L/2"):
        r = p[(p.umbral == u) & (p.nivel == 0.8) & (p.referencia == ref)].iloc[0]
        add(f"umbral_{u.replace(' ', '_')}_80_{'gp' if 'GP' in ref else 'kriging'}_pares_favor", f"{int(r.favorecen_censurado)} de {int(r.pares)}",
            "sens_r3/T3_pares.csv", "columna favorecen_censurado, nivel 0.8")
        add(f"umbral_{u.replace(' ', '_')}_80_{'gp' if 'GP' in ref else 'kriging'}_mediana", round(float(r.mediana_ventaja), 3),
            "sens_r3/T3_pares.csv", "columna mediana_ventaja, nivel 0.8")

# ---- semilla
s = pd.read_csv(R3 / "T1_sensibilidad_semilla.csv")
d = (s.picp95_semilla_nueva - s.picp95_archivado_replica).abs()
add("semilla_reajustes", int(len(s)), "sens_r3/T1_sensibilidad_semilla.csv", "filas")
add("semilla_dif_media", round(float(d.mean()), 3), "sens_r3/T1_sensibilidad_semilla.csv", "media de |picp95_semilla_nueva - picp95_archivado_replica|")
add("semilla_dif_max", round(float(d.max()), 3), "sens_r3/T1_sensibilidad_semilla.csv", "maximo de la misma diferencia")

# ---- cuatro puntos sin estrato y dominio
c4 = pd.read_csv(R3 / "T2_sin_puntos_Cd.csv").iloc[0]
add("cd_sin4_pct_agricola", round(float(c4["pct_P_gt_0.5_agricola"]), 1), "sens_r3/T2_sin_puntos_Cd.csv", "pct_P_gt_0.5_agricola, primera fila")
add("cd_sin4_area_mediana", round(float(c4["area_mediana_agri_pct"]), 1), "sens_r3/T2_sin_puntos_Cd.csv", "area_mediana_agri_pct")
add("hg_sin4_pct_agricola", round(float(pd.read_csv(R3 / "T2_sin_puntos_Hg.csv").iloc[0]["pct_P_gt_0.5_agricola"]), 1), "sens_r3/T2_sin_puntos_Hg.csv", "pct_P_gt_0.5_agricola")
add("semillas_reconstruidas", int(len(pd.read_csv(R3 / "T1_semillas_efectivas.csv"))), "sens_r3/T1_semillas_efectivas.csv", "filas")
at = pd.read_csv(R3 / "T2_atribucion_Cd.csv")
add("cd_sin_L072_pct", round(float(at.iloc[0]["pct_P_gt_0.5_agricola"]), 1), "sens_r3/T2_atribucion_Cd.csv", "primera fila")
add("cd_sin_L011_L012_pct", round(float(at.iloc[1]["pct_P_gt_0.5_agricola"]), 1), "sens_r3/T2_atribucion_Cd.csv", "segunda fila")
dom = pd.read_csv(R3 / "T2_sensibilidad_dominio.csv")
g = dom[(dom.metal == "Cd") & (dom.uso == "agricola")].set_index("dominio")["pct_P_gt_0.5"]
add("cd_grilla_completa_pct", round(float(g["grilla completa"]), 1), "sens_r3/T2_sensibilidad_dominio.csv", "Cd agricola, grilla completa")
add("cd_casco_convexo_pct", round(float(g["casco convexo de los 114"]), 1), "sens_r3/T2_sensibilidad_dominio.csv", "Cd agricola, casco convexo")

# ---- permutacion por bloques
t4 = pd.read_csv(R3 / "T4_permutacion_bloques.csv").set_index("metal")
for m in ("Cd", "Sb", "Ag"):
    add(f"perm_bloques_p_{m}", round(float(t4.loc[m, "p_permutacion_bloques_1cola"]), 3), "sens_r3/T4_permutacion_bloques.csv", "p_permutacion_bloques_1cola")
    add(f"mann_whitney_p_{m}", float(f"{t4.loc[m, 'p_mann_whitney_1cola']:.2g}"), "sens_r3/T4_permutacion_bloques.csv", "p_mann_whitney_1cola")

# ---- SD de mu(s)
sd = pd.read_csv(R3 / "T5_sd_mu.csv").set_index("metal")
for m in ("Hg", "Cd"):
    add(f"sd_mu_{m}", f"{sd.loc[m, 'sd_mu_min']:.2f}-{sd.loc[m, 'sd_mu_max']:.2f}", "sens_r3/T5_sd_mu.csv", "sd_mu_min y sd_mu_max")

# ---- parcelas de fondo
sub = pd.read_csv(R3 / "T6_submuestras.csv")
add("fondo_parcelas", int(len(sub)), "sens_r3/T6_submuestras.csv", "filas")
add("fondo_dist_max_entre_submuestras", round(float(sub["max_dist_entre_submuestras_m"].max()), 0), "sens_r3/T6_submuestras.csv", "maximo de max_dist_entre_submuestras_m")
add("fondo_dist_mediana_entre_submuestras", round(float(sub["max_dist_entre_submuestras_m"].median()), 0), "sens_r3/T6_submuestras.csv", "mediana de max_dist_entre_submuestras_m")

# ---- SBC (200 replicas archivadas)
import json
sbc = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((PROJ / "outputs" / "c1_sbc").glob("rep_*.json"))]
pd.DataFrame([{"replica": x["rep"], "rhat_max": x["rhat_max"], "divergencias": x["divergences"]} for x in sbc]).to_csv(R4 / "T2_sbc_diagnosticos.csv", index=False)
add("sbc_replicas", len(sbc), "sens_r4/T2_sbc_diagnosticos.csv (de outputs/c1_sbc/rep_*.json, local)", "archivos")
add("sbc_divergencias", int(sum(x["divergences"] for x in sbc)), "sens_r4/T2_sbc_diagnosticos.csv (de outputs/c1_sbc/rep_*.json, local)", "suma de divergences")
add("sbc_rhat_max", round(max(x["rhat_max"] for x in sbc), 2), "sens_r4/T2_sbc_diagnosticos.csv (de outputs/c1_sbc/rep_*.json, local)", "maximo de rhat_max")
add("sbc_rhat_gt_105", int(sum(x["rhat_max"] > 1.05 for x in sbc)), "sens_r4/T2_sbc_diagnosticos.csv (de outputs/c1_sbc/rep_*.json, local)", "replicas con rhat_max > 1.05")
l2 = pd.read_csv(R3 / "T7_l2_ajustes_problematicos.csv")
add("l2_ajustes_problematicos", int(len(l2)), "sens_r3/T7_l2_ajustes_problematicos.csv", "filas")

# ---- HPA-07/S-1 (R4)
cmp_ = R4 / "T1_comparativa_n115.csv"
if cmp_.exists():
    t = pd.read_csv(cmp_)
    for _, r in t.iterrows():
        k = f"hpa_{r.metal}_{r.variante}"
        add(k + "_pct_agricola", round(float(r["pct_P_gt_0.5_agricola"]), 1), "sens_r4/T1_comparativa_n115.csv", "pct_P_gt_0.5_agricola")
        if pd.notna(r["pct_P_gt_0.5_residencial"]) and r.metal == "Cd":
            add(k + "_pct_residencial", round(float(r["pct_P_gt_0.5_residencial"]), 1), "sens_r4/T1_comparativa_n115.csv", "pct_P_gt_0.5_residencial")
        add(k + "_area_mediana", round(float(r["area_mediana_agri_pct"]), 1), "sens_r4/T1_comparativa_n115.csv", "area_mediana_agri_pct")
        if r.variante == "control114":
            add(f"hpa_{r.metal}_publicado_pct_agricola", round(float(r["pct_P_gt_0.5_agricola_archivado"]), 1), "sens_r4/T1_comparativa_n115.csv",
                "pct_P_gt_0.5_agricola_archivado (mapas archivados)")
    dm = pd.read_csv(R4 / "T1_covariables_nuevo_punto.csv").iloc[0]
    add("hpa_distancia_ubicacion_publicada_km", round(float(dm["dist_a_ubicacion_publicada_m"]) / 1000, 2), "sens_r4/T1_covariables_nuevo_punto.csv", "dist_a_ubicacion_publicada_m / 1000")

out = pd.DataFrame(filas)
out.to_csv(R4 / "T2_cifras_readme.csv", index=False, encoding="utf-8-sig")
print(out.to_string(index=False))
