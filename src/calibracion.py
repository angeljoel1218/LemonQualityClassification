"""
calibracion.py
--------------
Evaluacion del calibre ecuatorial (hipotesis H1 / objetivo OE1 del Plan de tesis v7, experimento E1).

H1 (plan v7, sección 3.3.2): Δ = MAE_conv − MAE_prop > 0 (t pareada unilateral sobre |e_conv| − |e_prop|, Wilcoxon como sensibilidad)
y MAE_prop < 0,50 mm (t de una muestra unilateral); el valor p de H1 es el mayor de ambos. Diferencia mínima relevante: 0,10 mm
(≈ un píxel). RMSE, sesgo, límites de acuerdo de Bland y Altman (1986), concordancia exacta por calibre y exactitud dentro de una
categoría adyacente se reportan con IC como indicadores SECUNDARIOS, sin umbral. El error se reporta además en los calibres
críticos 34,5; 35; 36; 37; 38; 39 y 42 mm.

El calibre en mm sale de la máscara y de la escala de la sesión (ecuación 2: d_mm = s · d_px, s = d_ref_mm / d_ref_px, objeto de
referencia en el plano ecuatorial del fruto; sección 4.6.3). Esa escala vive en `data/raw/calibracion_sesiones.csv` (una fila por
sesión real lote + fecha; `preprocesamiento.escalas_de_sesiones` la calcula desde la foto del patrón). Sin ella `d_est_mm` queda
vacío y H1 no se puede medir.

`escala_provisional` estima mm/px de cada sesión con calibre_mm_ref / diam_ecu_px de train. Es SOLO un diagnóstico: usa la etiqueta
como patrón, no detecta paralaje ni inclinación y, si cada sesión contiene una sola categoría, reproduce la etiqueta por construcción.
Nunca se usa en los contrastes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as _C  # noqa: E402

CALIBRES_CRITICOS = list(_C.CFG["calibres_criticos_mm"])               # 34,5; 35; 36; 37; 38; 39 y 42 mm
TOLERANCIA_CRITICA_MM = float(_C.CFG["tolerancia_critica_mm"])        # ventana +- alrededor de cada calibre critico


def escala_provisional(train: pd.DataFrame, col_px: str = "diam_ecu_px", col_mm: str = "calibre_mm_ref") -> dict:
    """mm/px por sesion (lote, fecha), estimado con la MEDIANA de mm/px de los frutos de train de esa sesion."""
    d = train.dropna(subset=[col_px, col_mm]).copy()
    d["mm_px"] = d[col_mm] / d[col_px]
    return {k: float(v) for k, v in d.groupby(["lote", "fecha"])["mm_px"].median().items()}


def aplicar_escala(df: pd.DataFrame, escala: dict, col_px: str = "diam_ecu_px") -> pd.Series:
    """diam_mm = s(sesion) * diam_px. Sesiones sin escala quedan en NaN."""
    s = pd.Series([escala.get((l, f), np.nan) for l, f in zip(df["lote"], df["fecha"])], index=df.index)
    return s * df[col_px]


def metricas_calibre(estimado, referencia) -> dict:
    """MAE, RMSE, sesgo y limites de acuerdo de Bland-Altman (sesgo +- 1,96 DE de las diferencias)."""
    e = np.asarray(estimado, float) - np.asarray(referencia, float)
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return dict(n=0, mae=np.nan, rmse=np.nan, sesgo=np.nan, loa_inf=np.nan, loa_sup=np.nan)
    sd = float(e.std(ddof=1)) if len(e) > 1 else 0.0
    return dict(n=int(len(e)), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                sesgo=float(e.mean()), loa_inf=float(e.mean() - 1.96 * sd), loa_sup=float(e.mean() + 1.96 * sd))


def error_por_calibre_critico(estimado, referencia, criticos=CALIBRES_CRITICOS,
                              tol: float = TOLERANCIA_CRITICA_MM) -> pd.DataFrame:
    """MAE y RMSE de los frutos cuyo calibre de referencia esta a <= `tol` mm de cada calibre critico."""
    est, ref = np.asarray(estimado, float), np.asarray(referencia, float)
    filas = []
    for c in criticos:
        m = np.isfinite(est) & np.isfinite(ref) & (np.abs(ref - c) <= tol)
        mt = metricas_calibre(est[m], ref[m])
        filas.append(dict(calibre_critico_mm=c, n=mt["n"], mae=mt["mae"], rmse=mt["rmse"], sesgo=mt["sesgo"]))
    return pd.DataFrame(filas)


def categoria_por_calibre(mm) -> np.ndarray:
    """Categoria por calibre con los intervalos semiabiertos del plan v7 (35 / 37 / 39; > 42 = Fuera_de_alcance)."""
    from src.regla_comercial import categoria_por_calibre_vec
    return categoria_por_calibre_vec(mm)


def cambios_de_categoria(estimado, referencia) -> dict:
    """Cuantos frutos cambian de categoria por calibre al usar el calibre estimado en vez del medido."""
    ce, cr = categoria_por_calibre(estimado), categoria_por_calibre(referencia)
    ok = np.array([a is not None and b is not None for a, b in zip(ce, cr)], dtype=bool)
    cambia = np.array([(a is not None and b is not None and a != b) for a, b in zip(ce, cr)], dtype=bool)
    return dict(n=int(ok.sum()), cambian=int(cambia.sum()), pct=float(100 * cambia.sum() / max(ok.sum(), 1)))


def describir_calibre(estimado, referencia, cat_ref=None, B: int | None = None) -> dict:
    """Indicadores DESCRIPTIVOS de un método de estimación del calibre frente al vernier (con IC por bootstrap por fruto) y error en
    los calibres críticos. Sirve para cada brazo de E1 y para el desarrollo (validación)."""
    from src import estadistica as est
    r = est.ic_calibre(estimado, referencia, cat_ref, B)
    if r.get("n", 0) == 0:
        return dict(n=0)
    r["criticos"] = error_por_calibre_critico(estimado, referencia).to_dict("records")
    return r


def evaluar_h1(est_convencional, est_propuesto, referencia, cat_ref=None, B: int | None = None) -> dict:
    """H1 del plan v7 (E1): segmentación convencional frente a neuronal con la MISMA calibración y el MISMO cálculo del diámetro, sobre
    los MISMOS frutos. Contraste calibrado (t pareada + t de una muestra; p = el mayor) y descriptivos de cada método."""
    from src import estadistica as est
    c, pr, r = (np.asarray(x, float) for x in (est_convencional, est_propuesto, referencia))
    ok = np.isfinite(c) & np.isfinite(pr) & np.isfinite(r)
    if ok.sum() == 0:
        return dict(n=0, estado="sin evidencia", p=np.nan)
    cat = None if cat_ref is None else np.asarray(cat_ref, object)[ok]
    out = est.contraste_calibre(c[ok] - r[ok], pr[ok] - r[ok])
    out["convencional"] = describir_calibre(c[ok], r[ok], cat, B)
    out["propuesto"] = describir_calibre(pr[ok], r[ok], cat, B)
    return out


def figura_bland_altman(estimado, referencia, ruta=None, titulo="Bland-Altman del calibre (imagen - vernier)"):
    """Grafico de Bland y Altman (1986): diferencia vs media, con sesgo y limites de acuerdo (+-1,96 DE)."""
    import matplotlib.pyplot as plt
    e, r = np.asarray(estimado, float), np.asarray(referencia, float)
    ok = np.isfinite(e) & np.isfinite(r)
    m, d = (e[ok] + r[ok]) / 2, e[ok] - r[ok]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.scatter(m, d, s=10, alpha=.6, color="#7a1f2b")
    bias, sd = d.mean(), d.std(ddof=1) if len(d) > 1 else 0.0
    for y, ls in ((bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")):
        ax.axhline(y, color="k", ls=ls, lw=1)
    ax.set_xlabel("media de ambos metodos (mm)"); ax.set_ylabel("imagen - vernier (mm)"); ax.set_title(titulo, fontsize=10); ax.grid(alpha=.25)
    fig.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=130)
        plt.close(fig)
    return fig
