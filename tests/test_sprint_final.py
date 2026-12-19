"""Pruebas del sprint final S7 (validez de atributos, candidatos, conformal y TEST intacto).  python -m pytest -q tests/test_sprint_final.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import regla_comercial as rc  # noqa: E402
from src import sprint_final as sp  # noqa: E402
from src import validacion_experimental as ve  # noqa: E402
from src.fe_columnas import COLS_LUZ_REL, crear_features_luz_relativa  # noqa: E402

PROC = ROOT / "data" / "processed"
hay_datos = pytest.mark.skipif(not (PROC / "features_vistas.csv").exists(), reason="sin datos procesados")
CL = sp.CLASES


# ------------------------------------------------------------------ funciones puras
def _proba_sintetica(n, rng, nitidez=3.0):
    """Probabilidades de un clasificador imperfecto: logits = nitidez · one-hot(y) + ruido."""
    y = rng.choice(CL, size=n)
    logits = rng.normal(0, 1, (n, len(CL))) + nitidez * (y[:, None] == np.array(CL)[None, :])
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return y, pd.DataFrame(p, columns=[f"p_{c}" for c in CL])


def test_conformal_mondrian_cubre_cada_clase():
    rng = np.random.default_rng(0)
    y_cal, p_cal = _proba_sintetica(3000, rng)
    y_new, p_new = _proba_sintetica(3000, rng)
    q = sp.umbrales_conformal(y_cal, p_cal, alfa=0.10)
    sets = sp.conjuntos(p_new, q)
    cubre = np.array([yy in s for yy, s in zip(y_new, sets)])
    for c in CL:
        assert cubre[y_new == c].mean() >= 0.87                 # 1 - α menos el error de muestreo
    assert cubre.mean() <= 0.95                                 # y no es trivial (no devuelve siempre todas las clases)


def test_conformal_con_pocos_casos_es_conservador():
    y = np.array(["Extra"] * 5 + ["Fabrica"] * 5)
    p = pd.DataFrame({f"p_{c}": 0.2 for c in CL}, index=range(10))
    q = sp.umbrales_conformal(y, p, alfa=0.05)                  # ⌈(5+1)·0,95⌉ = 6 > 5 -> el conjunto incluye la clase siempre
    assert q["Extra"] == 1.0 and q["Primera"] == 1.0            # clase sin casos -> no se puede excluir


def test_decision_conformal_deriva_ambiguos_vacios_y_fabrica_posible():
    pred = ["Extra", "Extra", "Extra", "Segunda", "Fabrica"]
    sets = [["Extra"], ["Extra", "Primera"], [], ["Segunda", "Fabrica"], ["Fabrica"]]
    assert sp.decision_conformal(pred, sets).tolist() == [False, True, True, True, False]


def test_evaluar_revision_cuenta_errores_capturados():
    r = sp.evaluar_revision(["Extra", "Fabrica", "Segunda"], ["Extra", "Segunda", "Tercera"], [False, True, False])
    assert r["errores_totales"] == 2 and r["errores_capturados"] == 1 and r["fabrica_omitida_automatica"] == 0
    assert r["exactitud_automatica"] == 0.5


def test_luminancia_relativa_es_invariante_a_la_exposicion():
    d = pd.DataFrame(dict(L_media=[40.0, 35.0], L_p10=[20.0, 18.0], L_p90=[60.0, 50.0], brillo_fondo=[75.0, 70.0]))
    e = d * 1.15
    a, b = crear_features_luz_relativa(d), crear_features_luz_relativa(e)
    assert np.allclose(a[COLS_LUZ_REL], b[COLS_LUZ_REL])
    assert crear_features_luz_relativa(d.drop(columns="brillo_fondo")).shape[1] == 3       # sin fondo no crea nada


def test_perturbacion_de_exposicion_escala_fruto_y_fondo():
    v = pd.DataFrame(dict(id_fruto=["F"] * 2, vista=["0", "90"], L_media=[40.0, 50.0], L_p10=[20.0, 25.0], L_p90=[90.0, 95.0],
                          L_std=[5.0, 6.0], brillo_fondo=[70.0, 72.0], b_media=[10.0, 12.0]))
    p = sp.perturbar(v, "exposicion", 1.15)
    assert np.allclose(p["L_media"], v["L_media"] * 1.15) and np.allclose(p["brillo_fondo"], v["brillo_fondo"] * 1.15)
    assert p["L_p90"].max() <= 100 and np.allclose(p["b_media"], v["b_media"])


def test_spec_candidato_cambia_las_columnas_de_cada_miembro():
    fin = ve.cargar_finalista()
    base = sp.spec_candidato(fin, None)
    s = sp.spec_candidato(fin, dict(agregar=["p_amarillo"], quitar=["diam_ecu_px"], reemplazar={"L_media": "L_media_rel"}))
    for mb, ms in zip(base["miembros"], s["miembros"]):
        assert "p_amarillo" in ms["cols"] and "diam_ecu_px" not in ms["cols"]
        assert ("L_media" in mb["cols"]) == ("L_media_rel" in ms["cols"]) and "L_media" not in ms["cols"]
        assert ms["cand"] == mb["cand"] and ms["escalar"] == mb["escalar"]          # el preprocesamiento no cambia
    assert {"severidad_max", "p_amarillo"} <= set(sp.columnas_entrada(s, dict(compuerta=True)))
    assert "severidad_max" not in sp.columnas_entrada(s, None)


def test_compuerta_envia_a_fabrica_lo_que_la_regla_marca():
    class Fijo:
        classes_ = np.array(CL)

        def predict(self, X):
            return np.array(["Extra"] * len(X))

        def predict_proba(self, X):
            return np.tile([1.0, 0, 0, 0, 0], (len(X), 1))

    g = sp.CompuertaRegla(None, theta_def=2, p_am=0.3)
    g.base_, g.classes_ = Fijo(), np.array(CL)
    X = pd.DataFrame(dict(severidad_max=[0, 2, 0, np.nan], p_amarillo=[0.1, 0.0, 0.5, np.nan]))
    assert g.predict(X).tolist() == ["Extra", "Fabrica", "Fabrica", "Extra"]
    assert np.allclose(g.predict_proba(X)[1], [0, 0, 0, 0, 1])


def test_regla_de_adopcion_exige_no_inferioridad_y_seguridad():
    res = pd.DataFrame(dict(variante=[sp.REF, "A", "B", "C"], cv_f1_macro=[0.90, 0.91, 0.92, 0.89]))
    cmp = pd.DataFrame([dict(variante=v, metrica=m, dif=d, ic_inf=lo, ic_sup=hi, p_holm=1.0)
                        for v, m, d, lo, hi in (("A", "f1_macro", 0.01, -0.01, 0.03), ("A", "recall_fabrica", 0.05, 0, 0.1),
                                                ("B", "f1_macro", 0.02, -0.05, 0.08), ("B", "recall_fabrica", 0.05, 0, 0.1),
                                                ("C", "f1_macro", -0.01, -0.015, 0.0), ("C", "recall_fabrica", 0.0, 0, 0))])
    rob = pd.DataFrame([dict(variante=v, familia="Escala de cámara", tasa_cambio=t) for v, t in ((sp.REF, 0.08), ("A", 0.08), ("B", 0.08),
                                                                                                 ("C", 0.02))])
    cfg = dict(margen_no_inferioridad_f1=0.02, ganancia_min_recall=0.02, reduccion_min_cambio=0.25, familias_captura=["Escala de cámara"])
    d = sp.decidir(res, cmp, rob, cfg)
    t = d["tabla"].set_index("variante")
    assert t.loc["A", "admisible"] and not t.loc["B", "admisible"] and t.loc["C", "admisible"]     # B: IC demasiado amplio
    assert d["adoptado"] == "A"                                                                        # mayor F1 entre admisibles


def test_auditoria_detecta_referencia_constante_y_calibracion_faltante():
    rng = np.random.default_rng(1)
    filas = []
    for c, mm, ses in (("Extra", 39.1, "S1"), ("Primera", 37.1, "S2"), ("Segunda", 35.2, "S3"), ("Tercera", None, "S4"), ("Fabrica", None, "S1")):
        for i in range(30):
            filas.append(dict(id_fruto=f"{c}{i}", y=c, lote=ses, fecha="1", calibre_mm_ref=mm if mm else rng.uniform(25, 40),
                              diam_ecu_px=rng.uniform(450, 650)))
    t = pd.DataFrame(filas)
    cal = sp.auditar_calibre(t, pd.DataFrame(dict(lote=["S1", "S9"], fecha=["1", "1"], mm_por_px=[0.08, 0.07])))
    assert set(cal["por_sesion"].query("calibracion != 'coincide'").lote) == {"S2", "S3", "S4"}
    assert cal["calibracion_huerfana"].lote.tolist() == ["S9"]
    dc = dict(indicadores=dict(rho_defecto_vs_panel_fabrica=0.5, auc_defecto_fabrica=0.9, auc_pam_color_panel=0.95,
                               auc_bmedia_color_panel=0.8, theta_def=2),
              por_categoria=pd.DataFrame(dict(categoria=CL, pct_compuerta_defecto=[1, 1, 1, 1, 90])))
    niveles = [n for n, _ in sp.hallazgos_auditoria(cal, dc)]
    assert niveles.count("BLOQUEA H1") >= 2 and "VÁLIDO" in niveles


# ------------------------------------------------------------------ con datos
@hay_datos
def test_corrida_minima_no_toca_test_y_no_congela_nada(tmp_path, monkeypatch):
    cfg = sp.cargar_cfg_sprint()
    cfg.update(semillas=[11], bootstrap_B=100, n_jobs=1, candidatos=cfg["candidatos"][:1])
    cfg["robustez"] = dict(cfg["robustez"], repeticiones=1, escala=[0.9], exposicion=[1.15], dominante_b=[6], defecto_factor=[0.5],
                           vistas_perdidas=[])
    r = sp.ejecutar(PROC, cfg, verbose=False)
    ids_test = set(pd.read_csv(PROC / "particion.csv", dtype={"id_fruto": str}).query("subset == 'test'")["id_fruto"])
    assert not set(r["auditoria"]["puntos"].id_fruto) & ids_test                     # la auditoría tampoco lee TEST
    assert not set(r["seleccion"]["oof"].id_fruto) & ids_test
    assert len(r["conformal"]["tabla_val"]) == r["n"]["val"] and r["n"]["test"] > 0
    assert r["decision"]["tabla"].shape[0] == 1
    monkeypatch.setattr(sp, "LOGS", tmp_path)
    monkeypatch.setattr(sp, "RUTA_SALVAGUARDA", tmp_path / "no_debe_existir.json")
    d = sp.registrar(r, figuras=False, congelar_artefactos=False)
    assert (d / "resumen.txt").exists() and not (tmp_path / "no_debe_existir.json").exists()


@hay_datos
def test_la_salvaguarda_congelada_corresponde_al_finalista_vigente():
    import json
    ruta = ROOT / "configs" / "salvaguarda_revision.json"
    if not ruta.exists():
        pytest.skip("sin corrida completa del sprint final")
    s = json.loads(ruta.read_text(encoding="utf-8"))
    vig = ve.cargar_finalista(sp.RUTA_FINALISTA_S7 if sp.RUTA_FINALISTA_S7.exists() else ROOT / "configs" / "finalista_clasico.json")
    assert s["huella_finalista"] == vig["huella"] and set(s["q_por_clase"]) == set(CL)
    assert s["salvaguarda"] in ("umbral", "conformal", "combinado")
    assert rc.cargar_umbrales().theta_def == 2                                       # la compuerta usa los umbrales del piloto
