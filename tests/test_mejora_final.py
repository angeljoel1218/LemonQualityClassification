"""Pruebas del sprint final de mejora (CV anidada, curva, regla Fábrica primero, congelamiento y TEST intacto).  python -m pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import fe_experimentos as fx  # noqa: E402
from src import mejora_final as mf  # noqa: E402
from src.fe_columnas import COLS_DEPENDEN_DE_MM  # noqa: E402

CLASES = np.array(["Extra", "Fabrica", "Primera", "Segunda", "Tercera"])
PROC = ROOT / "data" / "processed"


# ------------------------------------------------------------------ regla "Fábrica primero"
def test_sin_umbral_la_regla_es_el_argmax():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(5), 200)
    assert (mf.aplicar_umbral(p, CLASES, None) == CLASES[p.argmax(1)]).all()


def test_el_umbral_solo_puede_convertir_frutos_en_fabrica():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(5), 500)
    base = mf.aplicar_umbral(p, CLASES, None)
    con = mf.aplicar_umbral(p, CLASES, 0.25)
    cambia = base != con
    assert (con[cambia] == "Fabrica").all() or (base[cambia] == "Fabrica").all()
    assert ((con == "Fabrica") == (p[:, 1] >= 0.25)).all()             # Fábrica exactamente cuando P(Fábrica) >= tau
    assert not (con[p[:, 1] < 0.25] == "Fabrica").any()


def test_el_umbral_se_adopta_solo_si_cumple_el_criterio_fijado():
    cfg = dict(rejilla=[0.2, 0.3, 0.4], ganancia_min_recall=0.03, perdida_max_f1=0.005)
    rng = np.random.default_rng(2)
    y = rng.choice(CLASES, 400)
    # probabilidades perfectas: el argmax ya acierta todo y ningún umbral puede subir el recall de Fábrica
    p = np.full((400, 5), 0.01)
    p[np.arange(400), [list(CLASES).index(c) for c in y]] = 0.96
    r = mf.elegir_tau([(y, p)], CLASES, cfg)
    assert r["tau"] is None and list(r["tabla"].columns) == ["tau", "f1_macro", "recall_fabrica", "kappa"]


def test_el_umbral_sube_el_recall_de_fabrica_cuando_el_modelo_la_subestima():
    cfg = dict(rejilla=[0.2, 0.3, 0.4], ganancia_min_recall=0.03, perdida_max_f1=0.05)
    rng = np.random.default_rng(3)
    y = rng.choice(CLASES, 600)
    p = np.full((600, 5), 0.02)
    idx = np.array([list(CLASES).index(c) for c in y])
    p[np.arange(600), idx] = 0.9
    fab = np.where(y == "Fabrica")[0][::2]            # la mitad de Fábrica queda con P(Fábrica) = 0,35, por debajo de otra clase
    p[fab] = [0.45, 0.35, 0.1, 0.05, 0.05]
    r = mf.elegir_tau([(y, p)], CLASES, cfg)
    assert r["tau"] is not None and r["tau"] <= 0.35
    t = r["tabla"].set_index(r["tabla"].tau.fillna(-1))
    assert t.loc[r["tau"], "recall_fabrica"] > t.loc[-1, "recall_fabrica"]


def test_fabrica_primero_es_un_estimador_de_sklearn():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(150, 3))
    y = np.array(["Fabrica", "Extra", "Primera"])[rng.integers(0, 3, 150)]
    m = clone(mf.FabricaPrimero(LogisticRegression(max_iter=200), tau=0.3)).fit(X, y)
    assert set(m.predict(X)) <= set(y) and m.predict_proba(X).shape == (150, 3)


# ------------------------------------------------------------------ datos reales (se omiten si no hay datos procesados)
def _cfg_rapida():
    cfg = mf.cargar_cfg_final()
    cfg.update(semillas=[11], n_jobs=1, bootstrap_B=200)
    cfg["anidada"] = dict(cfg["anidada"], modelos=["knn", "svm"], fraccion_presupuesto=0.05, presupuesto_minimo=2, k_votacion=2)
    cfg["curva"] = dict(fracciones=[0.5, 1.0])
    return cfg


def _hay_datos():
    cfg = mf.cargar_cfg_final()
    return (PROC / "features_frutos.csv").exists() and (ROOT / "logs" / "mejora_runs" / cfg["corrida_mejora"] / "hpo_mejores.csv").exists()


def test_el_finalista_no_usa_variables_en_mm():
    if not _hay_datos():
        pytest.skip("sin datos procesados o sin la corrida de mejora")
    cfg = mf.cargar_cfg_final()
    from src import mejora_modelo as mm
    _, tr, _, _ = mm.preparar(PROC, mm.cargar_cfg())
    spec = mf.spec_finalista(ROOT / "logs" / "mejora_runs" / cfg["corrida_mejora"], tr, mm.cargar_cfg_mejora())
    assert spec["tipo"] == "votacion" and len(spec["miembros"]) == 3
    assert all(not set(m["cols"]) & set(COLS_DEPENDEN_DE_MM) and set(m["cols"]) <= set(spec["cols"]) for m in spec["miembros"])
    congelado = ROOT / "configs" / "finalista_clasico.json"
    if congelado.exists():
        c = json.loads(congelado.read_text(encoding="utf-8"))
        assert not set(c["columnas"]) & set(COLS_DEPENDEN_DE_MM) and c["excluye_variables_mm"] and len(c["huella"]) == 12


def test_el_sprint_final_no_toca_test(monkeypatch):
    """Se reemplazan los frutos de test por basura: si el módulo los usara, fallaría o cambiaría el resultado."""
    if not _hay_datos():
        pytest.skip("sin datos procesados o sin la corrida de mejora")
    cfg = _cfg_rapida()
    a = mf.ejecutar(PROC, cfg, verbose=False)
    original = fx.dividir

    def dividir_con_test_corrupto(df):
        tr, va, te = original(df)
        te = te.copy()
        te["y"] = "BASURA"
        te[[c for c in te.columns if te[c].dtype.kind == "f"]] = np.nan
        return tr, va, te

    monkeypatch.setattr(fx, "dividir", dividir_con_test_corrupto)
    b = mf.ejecutar(PROC, cfg, verbose=False)
    pd.testing.assert_frame_equal(a["val"], b["val"])
    pd.testing.assert_frame_equal(a["anidada"].drop(columns=["seg_seleccion"]), b["anidada"].drop(columns=["seg_seleccion"]))
    assert a["n"]["test"] == b["n"]["test"] > 0
    # la CV anidada evalúa las tres variantes sobre los mismos pliegues externos
    assert a["anidada"].groupby("evaluacion").size().nunique() == 1
