"""Pruebas de la mejora del modelo (sin fuga, mismo presupuesto, TEST intacto).  python -m pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import busqueda_hiperparametros as bh  # noqa: E402
from src import fe_experimentos as fx  # noqa: E402
from src import mejora_modelo as mm  # noqa: E402
from src.fe_columnas import (COLS_A, COLS_C, COLS_D, COLS_DEPENDEN_DE_MM, columnas_para,  # noqa: E402
                             crear_features_dominio, crear_features_extra, dimension_de)
from src.fe_pipeline import construir_pipeline, crear_modelo  # noqa: E402
from src.modelo_jerarquico import ClasificadorJerarquico, grupos_jerarquico  # noqa: E402

CFG = mm.cargar_cfg_mejora()
CFG_FE = mm.cargar_cfg()


# ------------------------------------------------------------------ datos: atajo de escala
def test_las_variables_en_mm_se_pueden_excluir_y_no_se_cuela_ninguna_derivada():
    con = columnas_para({"A", "C", "D"})
    sin = columnas_para({"A", "C", "D"}, excluir_mm=True)
    assert set(COLS_DEPENDEN_DE_MM) <= set(con)
    assert not set(COLS_DEPENDEN_DE_MM) & set(sin)
    assert set(sin) == set(con) - set(COLS_DEPENDEN_DE_MM)          # solo se quitan esas, nada más


def test_el_conjunto_D_solo_se_incluye_si_se_pide():
    assert not set(COLS_D) & set(columnas_para({"A", "C"}))
    assert set(COLS_D) <= set(columnas_para({"A", "C", "D"}))


def test_ninguna_variable_nueva_esta_prohibida_y_todas_tienen_dimension():
    columnas_para({"A", "C", "D"}, excluir_mm=True)                  # lanza si hubiera fuga
    assert all(dimension_de(c) != "Otra" for c in COLS_D)


# ------------------------------------------------------------------ feature engineering: conjunto D
def _frutos(n=40, escala=1.0, semilla=0):
    r = np.random.default_rng(semilla)
    d = pd.DataFrame({c: r.uniform(1, 2, n) for c in COLS_A})
    for c in ("diam_ecu_px", "area_px", "ped_diam_px"):
        d[c] = d[c] * 100 * escala
    d["area_px"] = d["area_px"] * escala                               # el área escala con el cuadrado
    d["L_p10"], d["L_p90"] = 40.0, 70.0
    d["diam_ecu_mm"] = np.nan
    return d


def test_D_es_sin_estado_y_no_introduce_faltantes():
    d = crear_features_dominio(_frutos(), CFG_FE["dominio"])
    assert set(COLS_D) <= set(d.columns)
    assert not d[COLS_D].isna().any().any()
    a, b = crear_features_extra(d), crear_features_extra(d.iloc[:7])
    pd.testing.assert_frame_equal(a.iloc[:7][COLS_D].reset_index(drop=True), b[COLS_D].reset_index(drop=True))  # mismo valor por fruto


def test_las_razones_de_D_no_dependen_de_la_distancia_de_captura():
    base = _frutos(escala=1.0)
    lejos = base.copy()
    for c in ("diam_ecu_px", "ped_diam_px"):
        lejos[c] = base[c] * 0.8
    lejos["area_px"] = base["area_px"] * 0.64
    a = crear_features_dominio(base, CFG_FE["dominio"])
    b = crear_features_dominio(lejos, CFG_FE["dominio"])
    np.testing.assert_allclose(a["ped_diam_rel"], b["ped_diam_rel"], rtol=1e-4)
    np.testing.assert_allclose(a["area_rel"], b["area_rel"], rtol=1e-4)


# ------------------------------------------------------------------ manejo propio de cada algoritmo
def test_cada_algoritmo_tiene_su_propio_perfil_completo():
    assert len(CFG["modelos"]) == 8
    for m, p in CFG["modelos"].items():
        assert {"escalar", "balanceo", "defecto", "espacio", "presupuesto"} <= set(p), m
        assert set(p["defecto"]) <= set(p["espacio"]) | set(p.get("fijos", {})) | {"gamma"}, m    # el defecto vive en SU espacio


def test_los_perfiles_no_son_una_copia_unica():
    """La indicación del docente: cada modelo con su propio manejo (no los mismos hiperparámetros ni el mismo presupuesto)."""
    perfiles = CFG["modelos"]
    assert len({p["presupuesto"] for p in perfiles.values()}) >= 4
    assert len({json.dumps(p["espacio"], sort_keys=True) for p in perfiles.values()}) == len(perfiles)       # ocho espacios distintos
    assert {m for m, p in perfiles.items() if not p["escalar"]} == {"rf", "et", "hgb", "gnb"}
    assert perfiles["knn"]["presupuesto"] == 9 * 2 * 2                                     # kNN: rejilla completa


def test_los_ocho_algoritmos_se_construyen_con_su_defecto_y_su_espacio():
    cols = columnas_para({"A"}, excluir_mm=True)
    for m in CFG["modelos"]:
        crear_modelo(m, 0, {})
        for cand in [mm.cand_defecto(CFG, m)] + mm.candidatos_modelo(m, CFG, 3):
            bh.construir(m, cand, cols, "A", 0, {**CFG_FE, "modelo_params": {}}, mm.escalar_de(CFG, m))   # valida los nombres


def test_el_presupuesto_es_el_de_cada_perfil_sin_repetir_y_empieza_en_el_defecto():
    for m, p in CFG["modelos"].items():
        c = mm.candidatos_modelo(m, CFG)
        assert len(c) == len({json.dumps(x, sort_keys=True, default=str) for x in c}) == p["presupuesto"], m
        assert c[0] == mm.cand_defecto(CFG, m)


def test_los_arboles_no_se_escalan_y_las_distancias_si():
    cols = columnas_para({"A"}, excluir_mm=True)
    rf = bh.construir("rf", mm.cand_defecto(CFG, "rf"), cols, "A", 0, {**CFG_FE, "modelo_params": {}}, mm.escalar_de(CFG, "rf"))
    knn = bh.construir("knn", mm.cand_defecto(CFG, "knn"), cols, "A", 0, {**CFG_FE, "modelo_params": {}}, mm.escalar_de(CFG, "knn"))
    pasos = lambda p: [n for n, _ in p.named_steps["fe"].transformers[0][1].steps]
    assert "esc" not in pasos(rf) and "esc" in pasos(knn)


def test_el_balanceo_respeta_lo_que_admite_cada_algoritmo():
    assert {c["balanceo"] for c in mm.candidatos_modelo("knn", CFG)} == {"ninguno"}
    assert "pesos" not in {c["balanceo"] for c in mm.candidatos_modelo("mlp", CFG)}
    assert "pesos" in {c["balanceo"] for c in mm.candidatos_modelo("svm", CFG)}


# ------------------------------------------------------------------ clasificador jerárquico (otra arquitectura)
def _datos_jer(n=150, con_fabrica=True, semilla=0):
    r = np.random.default_rng(semilla)
    cat = r.choice(["Extra", "Primera", "Segunda", "Tercera"] + (["Fabrica"] if con_fabrica else []), n)
    X = pd.DataFrame({"diam_ecu_px": r.normal(0, 1, n), "aspecto": r.normal(0, 1, n),
                      "defecto_max": r.normal(0, 1, n), "b_media": r.normal(0, 1, n)})
    X["diam_ecu_px"] += pd.Series(cat).map({"Extra": 9, "Primera": 3, "Segunda": -3, "Tercera": -9, "Fabrica": 0}).to_numpy()
    X["defecto_max"] += (cat == "Fabrica") * 4
    return X, cat


def test_jerarquico_separa_las_dos_etapas_y_las_probabilidades_suman_uno():
    X, y = _datos_jer()
    gate, calib = grupos_jerarquico(list(X.columns))
    assert "defecto_max" in gate and "diam_ecu_px" in calib and not set(gate) & set(calib)
    m = ClasificadorJerarquico(gate, calib, "rf", "rf", semilla=0).fit(X, y)
    p = m.predict_proba(X)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)
    assert list(m.classes_) == sorted(set(y))
    assert (m.predict(X) == y).mean() > 0.9


def test_jerarquico_sin_ninguna_fabrica_no_falla():
    X, y = _datos_jer(con_fabrica=False)
    gate, calib = grupos_jerarquico(list(X.columns))
    m = ClasificadorJerarquico(gate, calib, "rf", "rf").fit(X, y)
    assert set(m.predict(X)) <= set(y) and np.allclose(m.predict_proba(X).sum(axis=1), 1.0)


def test_jerarquico_no_usa_variables_en_mm():
    gate, calib = grupos_jerarquico(columnas_para({"A", "C", "D"}))
    assert not set(COLS_DEPENDEN_DE_MM) & (set(gate) | set(calib))


def test_jerarquico_se_puede_clonar_y_validar_de_forma_cruzada():
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    X, y = _datos_jer()
    gate, calib = grupos_jerarquico(list(X.columns))
    m = ClasificadorJerarquico(gate, calib, "rf", "rf")
    clone(m)
    s = cross_val_score(m, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=0), scoring="accuracy")
    assert s.mean() > 0.8


# ------------------------------------------------------------------ comparación pareada
def _cv(config, medias, ruido=0.01, semilla=0):
    r = np.random.default_rng(semilla)
    filas = [dict(config=config, semilla=s, pliegue=k, n_test_fold=60, n_train_fold=250,
                  f1_macro=medias + r.normal(0, ruido), f1_pos=medias, kappa=medias)
             for s in (1, 2, 3) for k in range(5)]
    return pd.DataFrame(filas)


def test_comparar_declara_mejora_solo_con_diferencia_consistente():
    base = _cv("ref", 0.80, semilla=1)
    mejor = base.assign(config="mejor", f1_macro=base.f1_macro + 0.05 + np.random.default_rng(2).normal(0, 0.002, len(base)),
                        f1_pos=0.85, kappa=0.85)
    ruido = base.assign(config="ruido", f1_macro=base.f1_macro + np.random.default_rng(3).normal(0, 0.03, len(base)))
    c = mm.comparar(pd.concat([base, mejor, ruido]), "ref", ["mejor", "ruido"], 0.05)
    v = c[c.metrica == "f1_macro"].set_index("config")["veredicto"]
    assert v["mejor"] == "mejora" and v["ruido"] == "sin evidencia"


# ------------------------------------------------------------------ protocolo: TEST intacto
def test_la_mejora_no_toca_test(monkeypatch):
    """Se reemplazan los frutos de test por basura: si el módulo los usara, fallaría o cambiaría el resultado."""
    cfg = json.loads(json.dumps(CFG))
    cfg["modelos"] = {m: dict(CFG["modelos"][m], presupuesto=2) for m in ("knn", "logreg", "rf")}
    cfg.update(conjuntos_fe=["A", "A+C+D"], semillas=[11], n_jobs=1,
               diagnostico=dict(sesion_modelos=["knn"], intra_sesion=dict(lote="L3", clases=["Primera", "Tercera"])))
    original = fx.dividir

    def dividir_con_test_corrupto(df):
        tr, va, te = original(df)
        te = te.copy()
        te["y"] = "BASURA"
        te[[c for c in te.columns if te[c].dtype.kind == "f"]] = np.nan
        return tr, va, te

    proc = ROOT / "data" / "processed"
    if not (proc / "features_frutos.csv").exists():
        pytest.skip("sin datos procesados")
    a = mm.ejecutar(proc, cfg, verbose=False)
    monkeypatch.setattr(fx, "dividir", dividir_con_test_corrupto)
    b = mm.ejecutar(proc, cfg, verbose=False)
    pd.testing.assert_frame_equal(a["res"].drop(columns=["fit_s_train", "pred_ms_fruto"]),
                                  b["res"].drop(columns=["fit_s_train", "pred_ms_fruto"]))
    assert a["n"]["test"] == b["n"]["test"] > 0
