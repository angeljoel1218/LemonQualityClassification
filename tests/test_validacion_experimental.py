"""Pruebas del Sprint 4 (ablación, robustez, slicing y TEST intacto).  python -m pytest -q tests/test_validacion_experimental.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import validacion_experimental as ve  # noqa: E402
from src.fe_columnas import COLS_DEPENDEN_DE_MM  # noqa: E402

PROC = ROOT / "data" / "processed"
hay_datos = pytest.mark.skipif(not (PROC / "features_vistas.csv").exists(), reason="sin datos procesados")


# ------------------------------------------------------------------ funciones puras
def _vistas_sinteticas(n=6):
    filas = []
    for i in range(n):
        for v in ("0", "90", "180", "270", "pedunculo"):
            filas.append(dict(id_fruto=f"F{i}", lote="L", fecha="1", vista=v, seg_ok=True, ancho_px=100.0 + i, largo_px=120.0,
                              perim_px=300.0, eje_mayor_px=120.0, eje_menor_px=100.0, diam_equiv_px=110.0, area_px=9000.0,
                              area_defecto_px=90.0, n_sana_px=8900.0, L_media=40.0, L_p10=20.0, L_p90=95.0, b_media=10.0,
                              defecto_ratio=0.01 * i, mancha_max_ratio=0.005 * i))
    return pd.DataFrame(filas)


def test_escala_multiplica_longitudes_y_areas():
    v = _vistas_sinteticas()
    p = ve.perturbar_vistas(v, "escala", 1.1)
    assert np.allclose(p["ancho_px"], v["ancho_px"] * 1.1)
    assert np.allclose(p["area_px"], v["area_px"] * 1.21)
    assert np.allclose(p["L_media"], v["L_media"])                         # el color no cambia


def test_luminancia_se_recorta_a_0_100():
    v = _vistas_sinteticas()
    p = ve.perturbar_vistas(v, "luminancia", 10)
    assert (p["L_p90"] <= 100).all() and np.allclose(p["L_media"], 50.0)


def test_perder_vistas_deja_al_menos_una_por_fruto():
    v = _vistas_sinteticas()
    p = ve.perturbar_vistas(v, "perder", 4, np.random.default_rng(0))
    assert (p.groupby("id_fruto").size() == 1).all()
    p2 = ve.perturbar_vistas(v, "perder", 2, np.random.default_rng(1))
    assert (p2.groupby("id_fruto").size() == 3).all()


def test_subdeteccion_de_defectos_reduce_el_area():
    v = _vistas_sinteticas()
    p = ve.perturbar_vistas(v, "defecto", 0.5)
    assert np.allclose(p["defecto_ratio"], v["defecto_ratio"] * 0.5)


def test_tipologia_de_errores():
    assert ve.tipo_error("Extra", "Extra") == "acierto"
    assert ve.tipo_error("Extra", "Fabrica").startswith("falso Fábrica")
    assert ve.tipo_error("Fabrica", "Segunda").startswith("Fábrica omitida")
    assert ve.tipo_error("Extra", "Primera") == "calibre adyacente"
    assert ve.tipo_error("Extra", "Tercera") == "calibre no adyacente"


def test_prediccion_selectiva_mejora_o_iguala_al_quitar_los_menos_confiables():
    rng = np.random.default_rng(0)
    y = rng.choice(ve.CLASES, 300)
    conf = rng.uniform(0.3, 1, 300)
    pred = np.where(rng.uniform(size=300) < conf, y, rng.choice(ve.CLASES, 300))   # más confianza, más acierto
    t = pd.DataFrame(dict(y=y, pred=pred, confianza=conf, error=y != pred))
    sel = ve.prediccion_selectiva(t, [1.0, 0.8, 0.6])
    assert sel["exactitud"].is_monotonic_increasing and sel["a_revision"].tolist() == [0, 60, 120]


def test_comparacion_cv_es_pareada_y_cero_contra_si_misma():
    filas = [dict(variante=v, evaluacion="reentrenada", semilla=s, pliegue=k, n_train_fold=80, n_test_fold=20,
                  f1_macro=0.9 + 0.01 * k, recall_fabrica=0.9, kappa=0.8) for v in (ve.REF, "copia") for s in (1, 2) for k in range(5)]
    c = ve.comparar_cv(pd.DataFrame(filas), 0.05)
    assert np.allclose(c["dif"], 0) and (c["veredicto"] == "sin evidencia").all()


# ------------------------------------------------------------------ datos reales
@hay_datos
def test_la_agregacion_con_5_vistas_reproduce_features_frutos():
    ctx = ve.contexto_agregacion()
    v = ve.cargar_vistas(PROC)
    f = ve.agregar(v, ctx).set_index("id_fruto").sort_index()
    o = pd.read_csv(PROC / "features_frutos.csv", dtype={"id_fruto": str}).set_index("id_fruto").sort_index()
    for c in ("diam_ecu_px", "L_media", "defecto_max", "n_vistas_defecto", "ped_diam_px", "asimetria_cv_diam"):
        assert np.allclose(f[c], o[c], equal_nan=True), c


@hay_datos
def test_con_una_vista_desaparecen_las_variables_de_pedunculo_y_de_dispersion():
    ctx = ve.contexto_agregacion()
    v = ve.cargar_vistas(PROC)
    f = ve.agregar(v[v.id_fruto.isin(v.id_fruto.unique()[:20])], ctx, ["0"])
    assert f["ped_diam_px"].isna().all() and f["asimetria_cv_diam"].isna().all()
    assert (f["n_vistas_validas"] == 1).all()


@hay_datos
def test_las_variantes_no_usan_mm_y_cambian_una_sola_cosa():
    fin = ve.cargar_finalista()
    cfg = ve.cargar_cfg_validacion()
    cols_ok = {k: set(fin["columnas"]) for k in ["5v"] + list(cfg["ablacion"]["vistas"])}
    V = ve.variantes_ablacion(fin, cfg, cols_ok)
    assert V[0]["nombre"] == ve.REF and V[0]["tau"] == fin["tau_fabrica"] and V[0]["cols"] == fin["columnas"]
    for v in V:
        assert not set(v["cols"]) & set(COLS_DEPENDEN_DE_MM)
        cambios = (v["tabla"] != "5v") + bool(v["quitar"]) + (v["sin"] is not None) + (v["tau"] != fin["tau_fabrica"])
        assert cambios <= 1, v["nombre"]


@hay_datos
def test_cada_miembro_conserva_sus_columnas_y_su_preprocesamiento():
    fin = ve.cargar_finalista()
    spec = ve.spec_finalista(fin)
    for m, mi in zip(fin["miembros"], spec["miembros"]):
        assert mi["cols"] == m.get("columnas", fin["columnas"]) and mi["escalar"] == m.get("escalar", True)
    sin_color = ve.spec_finalista(fin, quitar=["L_media", "b_media"])
    assert all("L_media" not in mi["cols"] for mi in sin_color["miembros"])


@hay_datos
def test_dividir_descarta_test():
    """`dividir` solo devuelve train y val: TEST nunca llega a un estimador del Sprint 4."""
    ids_test = set(pd.read_csv(PROC / "particion.csv", dtype={"id_fruto": str}).query("subset == 'test'")["id_fruto"])
    t = ve.tabla_modelo(ve.agregar(ve.cargar_vistas(PROC), ve.contexto_agregacion()), PROC, ve.contexto_modelo()["cfg_fe"])
    tr, va = ve.dividir(t)
    assert ids_test and not (set(tr.id_fruto) | set(va.id_fruto)) & ids_test


@hay_datos
def test_corrida_minima_de_extremo_a_extremo():
    cfg = ve.cargar_cfg_validacion()
    cfg.update(semillas=[11], n_jobs=1, bootstrap_B=100)
    cfg["ablacion"] = dict(vistas={"1 vista ecuatorial (0°)": ["0"]}, grupos=["Color"], miembros=[], sin_regla_fabrica=False)
    cfg["robustez"] = dict(cfg["robustez"], repeticiones=2, vistas_disponibles={"1 vista (0°)": ["0"]}, vistas_aleatorias_perdidas=[1],
                           escala=[0.95], luminancia=[5], dominante_b=[3], ruido_sigma=[0.1], defecto_factor=[0.5])
    cfg["estabilidad"] = dict(semillas=[11, 23])
    cfg["latencia"] = dict(repeticiones=3, limite_ms=200)
    r = ve.ejecutar(PROC, cfg, verbose=False)
    ids_test = set(pd.read_csv(PROC / "particion.csv", dtype={"id_fruto": str}).query("subset == 'test'")["id_fruto"])
    assert not set(r["errores"]["t_oof"].id_fruto) & ids_test and not set(r["errores"]["t_val"].id_fruto) & ids_test
    assert r["n"]["test"] > 0 and len(r["errores"]["t_val"]) == r["n"]["val"]
    res = r["ablacion"]["resumen"].set_index("variante")
    assert {ve.REF, "Vistas: 1 vista ecuatorial (0°)", "Sin dimensión Color"} <= set(res.index)
    assert r["ablacion"]["preds_val"][ve.REF] and r["robustez"]["tabla"].tasa_cambio.between(0, 1).all()


# ------------------------------------------------------------------ despliegue mínimo
@hay_datos
def test_despliegue_reproduce_el_finalista_y_deriva_capturas_incompletas(tmp_path):
    from src import despliegue_clasico as dc
    ruta = tmp_path / "m.joblib"
    man = dc.exportar(PROC, ruta)
    assert man["huella_finalista"] == ve.cargar_finalista()["huella"] and man["control_validacion"]["f1_macro"] > 0.8
    clf = dc.ClasificadorDesplegado(ruta, tmp_path / "finalista_clasico_manifiesto.json")
    v = ve.cargar_vistas(PROC)
    i = pd.read_csv(PROC / "particion.csv", dtype=str).query("subset == 'val'")["id_fruto"].iat[0]
    r = clf.clasificar_vistas(v[v.id_fruto == i])
    assert r["categoria"] in ve.CLASES and abs(sum(r["probabilidades"].values()) - 1) < 1e-3
    r1 = clf.clasificar_vistas(v[(v.id_fruto == i) & (v.vista == "0")])
    assert r1["revision_manual"] and any("vistas" in a for a in r1["alertas"])
