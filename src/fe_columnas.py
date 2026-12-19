"""
fe_columnas.py
--------------
Definición ÚNICA de los conjuntos de features, de las columnas prohibidas (fuga) y de las
features de dominio. Todo el resto del código importa desde aquí.

Conjuntos (para las ablaciones "cambia una cosa por vez"):
    A  Variables originales: medidas directas extraídas de las imágenes (geometría, color,
       defecto, textura), ya agregadas por fruto.
    B  Transformaciones/codificación (se ajustan SOLO con train): winsorización, log1p,
       banderas de atípicos y de faltantes, codificación cíclica de ángulos.
    C  Dominio: features con sentido agronómico/comercial (croma, matiz, índice de amarillez,
       distancia a los umbrales de calibre, clase de color ordinal, etc.).
    S  Selección: filtro de colinealidad (se ajusta SOLO con train).
    D  Razones e interacciones ADICIONALES sin escala (mejora del modelo, docs/mejora_modelo.md): cocientes entre
       variables que comparten la misma escala px/mm, de modo que no dependen de la distancia de captura de la sesión.
"""
import numpy as np
import pandas as pd

from src.regla_comercial import CALIBRE_EXTRA, CALIBRE_PRIMERA, CALIBRE_SEGUNDA

# ----------------------------------------------------------------------------- Conjunto A
COLS_GEOMETRIA = [
    "diam_ecu_px", "diam_ecu_mm",          # diámetro ecuatorial (= calibre), eje menor de la vista ecuatorial
    "long_polar_px", "long_polar_mm",      # longitud polar, eje mayor de la vista ecuatorial
    "aspecto",                             # long_polar / diam_ecu
    "area_px", "circularidad", "solidez", "excentricidad",
    "asimetria_cv_diam",                   # variación del diámetro entre las 4 vistas ecuatoriales
    "ped_diam_px", "ped_circularidad", "ped_area_ratio",   # vista del pedúnculo
]
COLS_COLOR = [
    "L_media", "a_media", "b_media", "L_std", "a_std", "b_std",
    "L_p10", "L_p90", "entropia_L", "disp_b_vistas",
]
COLS_DEFECTO = ["defecto_max", "defecto_media", "n_vistas_defecto", "mancha_max", "n_manchas_total"]
COLS_TEXTURA = ["lap_var", "grad_media"]
COLS_A = COLS_GEOMETRIA + COLS_COLOR + COLS_DEFECTO + COLS_TEXTURA

# ----------------------------------------------------------------------------- Conjunto C
COLS_C = [
    "croma", "hue_deg", "indice_amarillez", "razon_a_b", "color_clase_ord",
    "cat_calibre_ord", "dist_umbral_calibre_mm", "es_fronterizo",
    "defecto_alto_flag", "frac_vistas_defecto",
]

# ----------------------------------------------------------------------------- Conjunto D (mejora del modelo)
COLS_D = [
    "ped_diam_rel",          # diámetro del pedúnculo / diámetro ecuatorial (sin escala)
    "area_rel",              # área / diámetro ecuatorial² (compacidad independiente de la escala)
    "contraste_L",           # L_p90 − L_p10: rango de luminosidad sobre la superficie sana
    "cv_L",                  # L_std / L_media
    "cv_b",                  # b_std / |b_media|: heterogeneidad del amarillo
    "croma_sobre_L",         # croma / L_media
    "defecto_x_amarillez",   # interacción defecto × amarillez (Fábrica por defecto o por sobremadurez)
    "uniformidad_defecto",   # defecto_media / defecto_max (defecto concentrado o repartido en las vistas)
    "textura_rel",           # varianza del laplaciano / gradiente medio
]

# ------------------------------------------------- Variables que dependen de la escala px→mm
# `diam_ecu_mm` y `long_polar_mm` solo existen en las sesiones con `mm_por_px` (calibracion_sesiones.csv). Mientras la
# calibración no cubra TODAS las sesiones, estar vacías en unas y llenas en otras identifica la sesión (atajo).
# `cat_calibre_ord`, `dist_umbral_calibre_mm` y `es_fronterizo` se derivan de `diam_ecu_mm`.
COLS_DEPENDEN_DE_MM = ["diam_ecu_mm", "long_polar_mm", "cat_calibre_ord", "dist_umbral_calibre_mm", "es_fronterizo"]

# ------------------------------------------------- Dimensiones agronomicas (para la importancia agrupada)
# Conectan cada variable con lo que decide la regla comercial: CALIBRE -> Extra/Primera/Segunda/Tercera;
# DEFECTO y COLOR -> Fabrica. "Forma" y "Textura" son apoyo.
DIMENSIONES = {
    "Calibre": ["diam_ecu_px", "diam_ecu_mm", "long_polar_px", "long_polar_mm", "area_px", "ped_diam_px",
                "cat_calibre_ord", "dist_umbral_calibre_mm", "es_fronterizo"],
    "Forma": ["aspecto", "circularidad", "solidez", "excentricidad", "asimetria_cv_diam",
              "ped_circularidad", "ped_area_ratio", "ped_diam_rel", "area_rel"],
    "Color": ["L_media", "a_media", "b_media", "L_std", "a_std", "b_std", "L_p10", "L_p90", "entropia_L",
              "disp_b_vistas", "croma", "hue_deg", "indice_amarillez", "razon_a_b", "color_clase_ord",
              "contraste_L", "cv_L", "cv_b", "croma_sobre_L"],
    "Defecto": ["defecto_max", "defecto_media", "n_vistas_defecto", "mancha_max", "n_manchas_total",
                "defecto_alto_flag", "frac_vistas_defecto", "defecto_x_amarillez", "uniformidad_defecto"],
    "Textura": ["lap_var", "grad_media", "textura_rel"],
}
DIMENSION_DE = {c: d for d, cols in DIMENSIONES.items() for c in cols}


def dimension_de(col: str) -> str:
    """Dimension agronomica de una variable ('Control' para la columna de ruido de control)."""
    return "Control (ruido)" if col == "ruido_control" else DIMENSION_DE.get(col, "Otra")


# ------------------------------------------------- Metadatos de calidad (NO son features por defecto)
COLS_META = ["n_vistas_validas", "frac_seg_ok", "nitidez", "brillo_fondo", "t_extraccion_ms"]

# ------------------------------------------------- Columnas que JAMÁS pueden ser entrada del modelo
#   * categoria_ref, calibre_mm_ref, color_panel, severidad_defecto_panel, tipo_defecto:
#     la categoría se DERIVA de ellas -> usarlas como entrada es fuga directa del objetivo.
#   * lote, fecha, id_fruto, subset: permiten atajos (el modelo aprende el contexto, no el fruto).
PROHIBIDAS = {
    "id_fruto", "lote", "fecha", "subset", "y", "cat",
    "categoria_ref", "calibre_mm_ref", "color_panel", "severidad_defecto_panel", "tipo_defecto",
}


def verificar_sin_fuga(columnas, permitir_fuga: bool = False):
    """Lanza un error si alguna columna prohibida está entre las entradas del modelo."""
    malas = sorted(set(columnas) & PROHIBIDAS)
    if malas and not permitir_fuga:
        raise ValueError(
            f"FUGA DE INFORMACION: {malas} no pueden ser entrada del modelo "
            "(derivan del objetivo o permiten atajos de contexto).")
    return malas


def columnas_para(conjuntos, usar_calidad: bool = False, excluir_mm: bool = False):
    """Columnas de entrada para una combinación de conjuntos, p. ej. 'A+C' o 'A+C+D'.
    `excluir_mm=True` quita las variables que dependen de la escala px→mm (ver COLS_DEPENDEN_DE_MM)."""
    cols = list(COLS_A)
    if "C" in conjuntos:
        cols += COLS_C
    if "D" in conjuntos:
        cols += COLS_D
    if usar_calidad:
        cols += COLS_META
    if excluir_mm:
        cols = [c for c in cols if c not in COLS_DEPENDEN_DE_MM]
    verificar_sin_fuga(cols)
    return cols


# ----------------------------------------------------------------------------- Creación (dominio)
def crear_features_dominio(df: pd.DataFrame, dom: dict) -> pd.DataFrame:
    """Crea el conjunto C a partir del A. Es SIN ESTADO (no aprende nada de los datos), por lo
    que puede aplicarse antes de partir sin riesgo de fuga. Los umbrales vienen de configs/fe.yaml
    y deben fijarse en el piloto con el panel.
    """
    d = df.copy()
    umbrales = np.array(dom.get("umbrales_calibre_mm",
                                [CALIBRE_SEGUNDA, CALIBRE_PRIMERA, CALIBRE_EXTRA]), dtype=float)
    eps = 1e-6
    # --- color: croma, matiz (ángulo), amarillez
    d["croma"] = np.sqrt(d["a_media"] ** 2 + d["b_media"] ** 2)
    d["hue_deg"] = np.degrees(np.arctan2(d["b_media"], d["a_media"])) % 360.0
    d["indice_amarillez"] = d["b_media"] / (d["L_media"].abs() + eps)
    d["razon_a_b"] = d["a_media"] / (d["b_media"].abs() + eps)
    # clase de color ordinal (orden real: 0 verde < 1 verde-amarillo < 2 amarillo)
    h = d["hue_deg"]
    clase = np.where(h >= dom.get("hue_verde_min", 123.0), 0,
                     np.where(h >= dom.get("hue_amarillo_max", 103.0), 1, 2)).astype(float)
    d["color_clase_ord"] = np.where(h.isna(), np.nan, clase)
    # --- calibre: categoría comercial por calibre estimado y distancia a los umbrales
    mm = d["diam_ecu_mm"]
    d["cat_calibre_ord"] = np.where(mm.isna(), np.nan,
                                    (mm >= umbrales[0]).astype(float) + (mm >= umbrales[1]) + (mm >= umbrales[2]))
    dist = np.abs(mm.to_numpy(dtype=float)[:, None] - umbrales[None, :]).min(axis=1)
    d["dist_umbral_calibre_mm"] = dist
    d["es_fronterizo"] = np.where(mm.isna(), np.nan, (dist <= dom.get("fronterizo_mm", 0.5)).astype(float))
    # --- defecto
    d["defecto_alto_flag"] = (d["defecto_max"] >= dom.get("theta_def", 0.10)).astype(float)
    d["frac_vistas_defecto"] = d["n_vistas_defecto"] / 5.0
    return crear_features_extra(d)


def crear_features_extra(df: pd.DataFrame) -> pd.DataFrame:
    """Conjunto D: razones e interacciones SIN ESTADO (no aprenden nada de los datos). Requiere las columnas de C
    (`croma`, `indice_amarillez`). Los cocientes dividen magnitudes de la misma escala, así que son invariantes a la distancia."""
    d = df.copy()
    eps = 1e-6
    d["ped_diam_rel"] = d["ped_diam_px"] / (d["diam_ecu_px"].abs() + eps)
    d["area_rel"] = d["area_px"] / ((d["diam_ecu_px"] ** 2).abs() + eps)
    d["contraste_L"] = d["L_p90"] - d["L_p10"]
    d["cv_L"] = d["L_std"] / (d["L_media"].abs() + eps)
    d["cv_b"] = d["b_std"] / (d["b_media"].abs() + eps)
    d["croma_sobre_L"] = d["croma"] / (d["L_media"].abs() + eps)
    d["defecto_x_amarillez"] = d["defecto_max"] * d["indice_amarillez"]
    d["uniformidad_defecto"] = d["defecto_media"] / (d["defecto_max"].abs() + eps)
    d["textura_rel"] = d["lap_var"] / (d["grad_media"].abs() + eps)
    return crear_features_luz_relativa(d)


# ----------------------------------------------------------------------------- Luminancia relativa al fondo (Sprint final, S7)
# El fondo de la cabina es el mismo en todas las sesiones, así que su luminosidad funciona como referencia blanca de cada imagen:
# dividir L* del fruto entre L* del fondo cancela un cambio de exposición (multiplicativo). Es una corrección SIN ESTADO por imagen
# (no usa la sesión, el lote ni la etiqueta), análoga a la carta de color de E4 pero con la información que ya existe.
COLS_LUZ_REL = ["L_media_rel", "L_p10_rel", "L_p90_rel"]
DIMENSIONES["Color"] += COLS_LUZ_REL
DIMENSION_DE.update({c: "Color" for c in COLS_LUZ_REL})


def crear_features_luz_relativa(df: pd.DataFrame) -> pd.DataFrame:
    """L* del fruto / L* del fondo (× 100). Si la tabla no trae `brillo_fondo`, no crea nada."""
    if "brillo_fondo" not in df:
        return df
    d = df.copy()
    fondo = d["brillo_fondo"].where(d["brillo_fondo"] > 1e-6)
    for c, nuevo in zip(("L_media", "L_p10", "L_p90"), COLS_LUZ_REL):
        if c in d:
            d[nuevo] = 100.0 * d[c] / fondo
    return d
