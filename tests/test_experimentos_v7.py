"""Pruebas del flujo del plan v7 sin GPU: segmentación convencional (E1), inferencia híbrida sin respaldo clásico y análisis E1-E3.
python -m pytest -q tests/test_experimentos_v7.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import experimentos as ex  # noqa: E402
from src import inferir_hibrido as ih  # noqa: E402
from src import regla_comercial as rc  # noqa: E402
from src import segmentacion as sg  # noqa: E402
from src import segmentacion_convencional as sc  # noqa: E402

CATS = ["Extra", "Primera", "Segunda", "Tercera", "Fabrica"]


def _limon(diam_px=200, color=(60, 170, 90), manchas=0, rng=None, ancho=640, alto=480):
    img = np.full((alto, ancho, 3), 215, np.uint8)
    cv2.ellipse(img, (ancho // 2, alto // 2), (int(diam_px / 2 / 0.82), diam_px // 2), 10, 0, 360, color, -1)
    rng = rng or np.random.default_rng(0)
    for _ in range(manchas):
        cv2.circle(img, (ancho // 2 + int(rng.normal(0, 30)), alto // 2 + int(rng.normal(0, 20))), 14, (30, 50, 90), -1)
    ref = np.zeros((alto, ancho), np.uint8)
    cv2.ellipse(ref, (ancho // 2, alto // 2), (int(diam_px / 2 / 0.82), diam_px // 2), 10, 0, 360, 255, -1)
    return img, ref


def test_segmentacion_convencional_recupera_el_contorno_en_cada_canal():
    img, ref = _limon()
    for canal in sc.CANALES:
        m = sc.segmentar(img, canal=canal)
        assert m is not None and sg.iou_mascaras(m, ref) > 0.95, canal


def test_espacio_convencional_tiene_el_presupuesto_del_plan_y_empieza_en_el_de_trabajo():
    e = sc.espacio()
    assert len(e) == 8 and e[0] == sc.POR_DEFECTO
    assert len({(c["canal"], c["apertura"]) for c in e}) == 8


def test_el_pipeline_hibrido_no_usa_la_segmentacion_clasica_de_respaldo():
    class SinDeteccion:
        def predecir(self, img):
            return []
    img, _ = _limon()
    f = ih.PipelineHibrido(SinDeteccion(), None).procesar_vista(img, 0.2)
    assert f["seg_ok"] is False                                              # la vista queda sin segmentar
    g = ih.PipelineHibrido(sc.ModeloConvencional(), None, segmentacion="convencional").procesar_vista(img, 0.2)
    assert g["seg_ok"] and abs(g["ancho_mm"] - 40.0) < 1.0                    # 200 px × 0,2 mm/px


def _vistas_sinteticas(n_por_cat=4, mm_por_px=0.2, escala_conv=1.03, fabrica_oculta=True):
    """Tabla por vista de frutos sintéticos procesados con dos 'métodos': el propuesto (exacto) y el convencional (sesgado)."""
    rng = np.random.default_rng(1)
    calibres = {"Extra": 40.0, "Primera": 38.0, "Segunda": 36.0, "Tercera": 33.0, "Fabrica": 38.0}
    pipe = ih.PipelineHibrido(sc.ModeloConvencional(), None)
    filas_p, filas_c, ctx = [], [], []
    k = 0
    for cat in CATS:
        for _ in range(n_por_cat):
            k += 1
            fid = f"F{k:03d}"
            d = calibres[cat] + rng.uniform(-0.6, 0.6)
            ctx.append(dict(id_fruto=fid, y=cat, calibre_mm_ref=d, color_panel="verde", severidad_defecto_panel=0.0, reservado=0))
            for v in ("0", "90", "180", "270", "pedunculo"):
                manchas = 8 if (cat == "Fabrica" and (v != "0" or not fabrica_oculta)) else 0
                img, _ = _limon(int(round(d / mm_por_px)), manchas=manchas, rng=rng)
                f = pipe.procesar_vista(img, mm_por_px)
                base = dict(id_fruto=fid, lote="L1", fecha="1", vista=v)
                filas_p.append({**base, **f})
                fc = dict(f, ancho_mm=f["ancho_mm"] * escala_conv)
                filas_c.append({**base, **fc})
    return pd.DataFrame(filas_p), pd.DataFrame(filas_c), pd.DataFrame(ctx)


def test_e1_e2_e3_sobre_datos_sinteticos():
    vp, vc, ctx = _vistas_sinteticas()
    u = rc.UmbralesRegla()
    e1 = ex.e1_segmentacion(vc, vp, ctx, u, B=200)
    assert e1["mae_conv"] > e1["mae_prop"] and e1["p_superioridad"] < 0.01 and e1["tasa_fallos"]["neuronal"] == 0
    e2 = ex.e2_vistas(vp, ctx, u, B=200)
    assert e2["recall_5vistas"] > e2["recall_1vista"]                       # el defecto no se ve desde 0°
    directo = ctx.assign(pred=np.where(ctx["y"] == "Fabrica", "Extra", ctx["y"]))[["id_fruto", "pred"]]
    e3 = ex.e3_arquitecturas(vp, directo, ctx, u, B=200, n_perm=300)
    assert e3["n"] == len(ctx) and e3["diferencia"] > 0


def test_sin_escala_px_mm_e1_queda_sin_evidencia_y_e2_sigue_midiendo_fabrica():
    vp, vc, ctx = _vistas_sinteticas(n_por_cat=3)
    vp, vc = vp.assign(ancho_mm=np.nan), vc.assign(ancho_mm=np.nan)
    u = rc.UmbralesRegla()
    assert ex.e1_segmentacion(vc, vp, ctx, u, B=100)["estado"] == "sin evidencia"
    e2 = ex.e2_vistas(vp, ctx, u, B=100)
    assert e2["n_fabrica"] == 3 and np.isfinite(e2["recall_5vistas"])
    assert ex.desempeno(ex.clasificar_hibrido(vp, ctx, u), B=100)["sin_categoria"] == 12     # solo Fábrica tiene categoría
