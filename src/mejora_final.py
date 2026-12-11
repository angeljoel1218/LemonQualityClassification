"""
mejora_final.py
---------------
SPRINT FINAL DE MEJORA DEL MODELO (S6). Cierra la escalera de `src/mejora_modelo.py` (S0-S5) sin abrir nuevas búsquedas
y responde las cuatro preguntas que quedaron abiertas en docs/mejora_modelo.md:

    F1  ¿Cuánto del F1 de la mejor configuración es real y cuánto es suerte de haberla elegido entre 50?
        -> CV ANIDADA: el procedimiento completo de selección (búsqueda por algoritmo + votación) se repite dentro de cada
           pliegue externo; el pliegue externo nunca participa en la selección.
    F2  ¿El límite es el algoritmo o los datos?
        -> CURVA DE APRENDIZAJE del finalista y de S1 con 20 %-100 % del train de cada pliegue.
    F3  ¿Se puede priorizar Fábrica (la clase que más importa comercialmente y la de H2) sin perder F1 macro?
        -> Regla "Fábrica primero": Fábrica si P(Fábrica) >= τ; si no, la categoría más probable entre las demás. τ se elige con
           predicciones FUERA DE PLIEGUE de train y solo se adopta si cumple un criterio fijado antes de mirar validación.
    F4  ¿Qué modelo queda congelado y cuánto rinde?
        -> UN finalista (configs/finalista_clasico.json, con huella) evaluado UNA vez en validación: IC por bootstrap
           estratificado (B = 5 000) y comparación pareada con S1 (bootstrap pareado + McNemar). TEST no se toca.

Salidas: logs/mejora_final_runs/<corrida>/  + logs/metrics_mejora_final.txt + configs/finalista_clasico.json

Uso:
    python src/mejora_final.py
    python src/mejora_final.py --rapido        (1 semilla, presupuesto interno 3, B = 500: solo para probar que corre)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import busqueda_hiperparametros as bh  # noqa: E402
from src import estadistica as est  # noqa: E402
from src import mejora_modelo as mm  # noqa: E402
from src.extraer_features import cargar_cfg  # noqa: E402
from src.particion import huella_particion  # noqa: E402
from src import fe_experimentos as fx  # noqa: E402

LOGS = ROOT / "logs"
CLASES = ["Extra", "Primera", "Segunda", "Tercera", "Fabrica"]


def cargar_cfg_final(ruta: Path = ROOT / "configs" / "mejora_final.yaml") -> dict:
    with open(ruta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------------------------ métricas
def metricas(y, p, pos="Fabrica") -> dict:
    y, p = np.asarray(y), np.asarray(p)
    m = y == pos
    return dict(f1_macro=float(f1_score(y, p, average="macro", zero_division=0)), kappa=est.kappa_cohen(y, p),
                recall_fabrica=float((p[m] == pos).mean()) if m.any() else float("nan"), exactitud=float((y == p).mean()))


def _f1m(estimador, X, y):
    return f1_score(y, estimador.predict(X), average="macro", zero_division=0)


# ------------------------------------------------------------------------------------ regla "Fábrica primero"
class FabricaPrimero(ClassifierMixin, BaseEstimator):
    """Envuelve un clasificador probabilístico: Fábrica si P(Fábrica) >= tau; si no, argmax entre las demás clases.
    Con tau = None se comporta igual que el clasificador base (argmax)."""

    def __init__(self, base, tau=None, positivo="Fabrica"):
        self.base, self.tau, self.positivo = base, tau, positivo

    def fit(self, X, y):
        self.base_ = clone(self.base).fit(X, y)
        self.classes_ = self.base_.classes_
        return self

    def predict_proba(self, X):
        return self.base_.predict_proba(X)

    def predict(self, X):
        return aplicar_umbral(self.base_.predict_proba(X), self.classes_, self.tau, self.positivo)


def aplicar_umbral(proba: np.ndarray, clases, tau, positivo="Fabrica") -> np.ndarray:
    clases = np.asarray(clases)
    if tau is None or positivo not in clases:
        return clases[np.argmax(proba, axis=1)]
    j = list(clases).index(positivo)
    resto = proba.copy()
    resto[:, j] = -np.inf
    pred = clases[np.argmax(resto, axis=1)]
    pred[proba[:, j] >= tau] = positivo
    return pred


def elegir_tau(oof: list, clases, cfg_u: dict, positivo="Fabrica") -> dict:
    """oof: lista (una por semilla) de (y, proba). Promedia F1 macro y recall de Fábrica entre semillas para cada tau de la rejilla
    y aplica el criterio fijado de antemano. Devuelve la tabla y la decisión."""
    filas = []
    for tau in [None] + list(cfg_u["rejilla"]):
        ms = [metricas(y, aplicar_umbral(p, clases, tau, positivo), positivo) for y, p in oof]
        filas.append(dict(tau=tau, f1_macro=np.mean([m["f1_macro"] for m in ms]), recall_fabrica=np.mean([m["recall_fabrica"] for m in ms]),
                          kappa=np.mean([m["kappa"] for m in ms])))
    t = pd.DataFrame(filas)
    base = t[t.tau.isna()].iloc[0]
    ok = t[t.tau.notna() & (t.f1_macro >= base.f1_macro - cfg_u["perdida_max_f1"])
           & (t.recall_fabrica >= base.recall_fabrica + cfg_u["ganancia_min_recall"])]
    if ok.empty:
        return dict(tabla=t, tau=None, motivo="ningún umbral sube el recall de Fábrica lo suficiente sin bajar el F1 macro")
    elegido = ok.sort_values(["f1_macro", "recall_fabrica"], ascending=False).iloc[0]      # el admisible con mejor F1 macro
    return dict(tabla=t, tau=float(elegido.tau),
                motivo=f"recall de Fábrica {base.recall_fabrica:.3f} -> {elegido.recall_fabrica:.3f}; F1 macro {base.f1_macro:.3f} -> {elegido.f1_macro:.3f}")


# ------------------------------------------------------------------------------------ especificaciones
def spec_finalista(run_dir: Path, tr: pd.DataFrame, cfg_mm: dict, k: int = 3) -> dict:
    """Votación suave de los k mejores algoritmos de la corrida S3 (elegidos solo con train). Cada miembro conserva SU conjunto de
    variables, SU preprocesamiento y SUS hiperparámetros; `cols` es la unión de las columnas de los miembros."""
    mej = pd.read_csv(run_dir / "hpo_mejores.csv").sort_values("cv_f1_macro_media", ascending=False).head(k)
    miembros = []
    for r in mej.itertuples():
        cand = json.loads(r.params)
        if "hidden_layer_sizes" in cand:
            cand["hidden_layer_sizes"] = tuple(cand["hidden_layer_sizes"])
        cand["balanceo"] = r.balanceo
        conj = getattr(r, "conjunto", "A")
        miembros.append(dict(modelo=r.modelo, cand=cand, cols=mm.columnas(conj, tr, True), conj=conj, candidato=r.candidato,
                             escalar=mm.escalar_de(cfg_mm, r.modelo)))
    return dict(tipo="votacion", miembros=miembros, cols=list(dict.fromkeys(c for m in miembros for c in m["cols"])))


def conjuntos_por_modelo(run_dir: Path) -> dict:
    """Conjunto de variables que eligió cada algoritmo en S2 (solo train)."""
    mej = pd.read_csv(run_dir / "hpo_mejores.csv")
    return dict(zip(mej.modelo, mej.get("conjunto", pd.Series(["A"] * len(mej)))))


def spec_s1(cols) -> dict:
    return dict(tipo="plano", modelo="knn", conj="A", cols=list(cols), cand=None)


def _construir(spec, semilla, cfg_mm, cfg_pipe):
    return mm.construir_spec(spec, semilla, cfg_mm, cfg_pipe)


# ------------------------------------------------------------------------------------ F1: CV anidada
def procedimiento_seleccion(X, y, cols_de: dict, semilla, cfg_mm, cfg_pipe, cfg_a) -> dict:
    """Repite, SOLO con (X, y), lo que hizo el sprint anterior: búsqueda aleatoria por algoritmo (cada uno con SU espacio, SUS
    variables y un presupuesto proporcional al suyo), mejor por algoritmo, votación de los k mejores y elección final entre el
    mejor individual y la votación (todo por CV interna). `cols_de[m]` = (conjunto, columnas) del algoritmo m."""
    inner = StratifiedKFold(cfg_a["pliegues_internos"], shuffle=True, random_state=semilla)
    por_modelo = []
    for m in cfg_a["modelos"]:
        conj, cols = cols_de[m]
        n = max(cfg_a.get("presupuesto_minimo", 4), int(round(cfg_a["fraccion_presupuesto"] * mm.perfil(cfg_mm, m)["presupuesto"])))
        mejor = None
        for cand in mm.candidatos_modelo(m, cfg_mm, n):
            est_m = bh.construir(m, cand, cols, conj, semilla, cfg_pipe, mm.escalar_de(cfg_mm, m))
            s = float(np.mean(cross_val_score(est_m, X, y, cv=inner, scoring=_f1m)))
            if mejor is None or s > mejor[0]:
                mejor = (s, m, cand)
        por_modelo.append(mejor)
    por_modelo.sort(key=lambda t: t[0], reverse=True)
    top = por_modelo[: cfg_a["k_votacion"]]
    miembros = [dict(modelo=m, cand=c, cols=cols_de[m][1], conj=cols_de[m][0], escalar=mm.escalar_de(cfg_mm, m)) for _, m, c in top]
    vot = dict(tipo="votacion", cols=list(dict.fromkeys(c for mi in miembros for c in mi["cols"])), miembros=miembros)
    s_vot = float(np.mean(cross_val_score(_construir(vot, semilla, cfg_mm, cfg_pipe), X, y, cv=inner, scoring=_f1m)))
    s1, m1, c1 = por_modelo[0]
    if s_vot >= s1:
        return dict(spec=vot, elegido="votacion(" + "+".join(m for _, m, _ in top) + ")", cv_interna=s_vot)
    return dict(spec=dict(tipo="plano", modelo=m1, conj=cols_de[m1][0], cols=cols_de[m1][1], cand=c1, escalar=mm.escalar_de(cfg_mm, m1)),
                elegido=m1, cv_interna=s1)


def _pliegue_anidado(semilla, k, itr, ite, tr, cols, cols_de, cfg_mm, cfg_pipe, cfg_a, fin_spec, s1_spec):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, y = tr[cols], tr["y"].to_numpy()
        Xa, ya, Xb, yb = X.iloc[itr], y[itr], X.iloc[ite], y[ite]
        t0 = time.perf_counter()
        sel = procedimiento_seleccion(Xa, ya, cols_de, semilla, cfg_mm, cfg_pipe, cfg_a)
        seg = time.perf_counter() - t0
        filas = []
        for nombre, spec in (("anidada: procedimiento completo", sel["spec"]), ("finalista fijo (no anidada)", fin_spec),
                             ("S1 · kNN k=5 sin mm", s1_spec)):
            mod = _construir(spec, semilla, cfg_mm, cfg_pipe).fit(Xa, ya)
            filas.append(dict(evaluacion=nombre, semilla=semilla, pliegue=k, elegido=sel["elegido"] if nombre.startswith("anidada") else "",
                              cv_interna=sel["cv_interna"] if nombre.startswith("anidada") else np.nan,
                              seg_seleccion=seg if nombre.startswith("anidada") else np.nan, **metricas(yb, mod.predict(Xb))))
    return filas


def cv_anidada(tr, cols, cols_de, cfg, cfg_mm, cfg_pipe, fin_spec, s1_spec):
    y = tr["y"].to_numpy()
    trabajos = [(s, k, itr, ite) for s in cfg["semillas"]
                for k, (itr, ite) in enumerate(StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=s).split(tr[cols], y))]
    out = Parallel(n_jobs=cfg["n_jobs"])(delayed(_pliegue_anidado)(s, k, itr, ite, tr, cols, cols_de, cfg_mm, cfg_pipe, cfg["anidada"],
                                                                    fin_spec, s1_spec) for s, k, itr, ite in trabajos)
    return pd.DataFrame([f for fs in out for f in fs])


# ------------------------------------------------------------------------------------ F2: curva de aprendizaje
def _punto_curva(semilla, k, itr, ite, frac, tr, cols, cfg_mm, cfg_pipe, specs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, y = tr[cols], tr["y"].to_numpy()
        sub = itr if frac >= 1.0 else train_test_split(itr, train_size=frac, stratify=y[itr], random_state=semilla + k)[0]
        filas = []
        for nombre, spec in specs.items():
            mod = _construir(spec, semilla, cfg_mm, cfg_pipe).fit(X.iloc[sub], y[sub])
            pa = mod.predict(X.iloc[sub])
            pb = mod.predict(X.iloc[ite])
            filas.append(dict(modelo=nombre, fraccion=frac, n_train=len(sub), semilla=semilla, pliegue=k,
                              f1_train=metricas(y[sub], pa)["f1_macro"], **metricas(y[ite], pb)))
    return filas


def curva_aprendizaje(tr, cols, cfg, cfg_mm, cfg_pipe, specs):
    y = tr["y"].to_numpy()
    trabajos = [(s, k, itr, ite, f) for s in cfg["semillas"]
                for k, (itr, ite) in enumerate(StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=s).split(tr[cols], y))
                for f in cfg["curva"]["fracciones"]]
    out = Parallel(n_jobs=cfg["n_jobs"])(delayed(_punto_curva)(s, k, itr, ite, f, tr, cols, cfg_mm, cfg_pipe, specs)
                                         for s, k, itr, ite, f in trabajos)
    d = pd.DataFrame([f for fs in out for f in fs])
    res = (d.groupby(["modelo", "fraccion"]).agg(n_train=("n_train", "mean"), f1_train=("f1_train", "mean"), f1_cv=("f1_macro", "mean"),
                                                   f1_cv_std=("f1_macro", "std"), recall_fabrica=("recall_fabrica", "mean"))
           .reset_index())
    res["brecha"] = res["f1_train"] - res["f1_cv"]
    return d, res


def pendiente_final(res: pd.DataFrame, modelo: str) -> float:
    """Ganancia de F1 macro por cada 100 frutos adicionales en el último tramo de la curva (indicador de si más datos ayudan)."""
    r = res[res.modelo == modelo].sort_values("n_train").tail(3)
    if len(r) < 2:
        return float("nan")
    return float(np.polyfit(r["n_train"], r["f1_cv"], 1)[0] * 100)


# ------------------------------------------------------------------------------------ F3: OOF para el umbral
def _oof_semilla(semilla, tr, cols, cfg, cfg_mm, cfg_pipe, spec):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, y = tr[cols], tr["y"].to_numpy()
        proba = np.zeros((len(y), 5))
        clases = None
        for itr, ite in StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=semilla).split(X, y):
            mod = _construir(spec, semilla, cfg_mm, cfg_pipe).fit(X.iloc[itr], y[itr])
            clases = list(mod.classes_)
            proba[ite, : len(clases)] = mod.predict_proba(X.iloc[ite])
    return y, proba[:, : len(clases)], clases


# ------------------------------------------------------------------------------------ orquestación
def ejecutar(procesados: Path, cfg: dict | None = None, verbose: bool = True) -> dict:
    cfg = dict(cfg or cargar_cfg_final())
    cfg_mm = mm.cargar_cfg_mejora()
    cfg_fe = cargar_cfg()
    cfg_pipe = {**cfg_fe, "modelo_params": {"knn_k": cfg_mm["knn_k"], "rf_arboles": cfg_mm["rf_arboles"]}}
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    df, tr, va, n_te = mm.preparar(procesados, cfg_fe)
    run_dir = LOGS / "mejora_runs" / cfg["corrida_mejora"]
    fin_spec, s1_spec = spec_finalista(run_dir, tr, cfg_mm), spec_s1(mm.columnas("A", tr, True))
    conj_de = conjuntos_por_modelo(run_dir)
    if cfg["anidada"]["modelos"] == "auto":            # los cuatro mejores algoritmos de la corrida S3 (elegidos solo con train)
        mej = pd.read_csv(run_dir / "hpo_mejores.csv").sort_values("cv_f1_macro_media", ascending=False)
        cfg["anidada"] = dict(cfg["anidada"], modelos=list(mej.modelo.head(cfg["anidada"].get("n_modelos", 4))))
    cols_de = {m: (conj_de.get(m, "A"), mm.columnas(conj_de.get(m, "A"), tr, True)) for m in cfg["anidada"]["modelos"]}
    cols = list(dict.fromkeys(fin_spec["cols"] + s1_spec["cols"] + [c for _, cs in cols_de.values() for c in cs]))
    conj = "por algoritmo"
    t00 = time.perf_counter()
    log(f"Frutos train/val/test: {len(tr)}/{len(va)}/{n_te} | variables por algoritmo {conj_de} (sin mm) | TEST no se usa")
    log(f"Finalista del sprint anterior: votación de {[(m['modelo'], m['conj']) for m in fin_spec['miembros']]}")

    log("[F1] CV anidada ...")
    anid = cv_anidada(tr, cols, cols_de, cfg, cfg_mm, cfg_pipe, fin_spec, s1_spec)
    log(f"     listo ({time.perf_counter() - t00:.0f}s)")

    log("[F2] curva de aprendizaje ...")
    curva_d, curva = curva_aprendizaje(tr, cols, cfg, cfg_mm, cfg_pipe, {"finalista (votación)": fin_spec, "S1 · kNN k=5 sin mm": s1_spec})
    log(f"     listo ({time.perf_counter() - t00:.0f}s)")

    log("[F3] umbral de Fábrica con predicciones fuera de pliegue ...")
    oofs = Parallel(n_jobs=cfg["n_jobs"])(delayed(_oof_semilla)(s, tr, cols, cfg, cfg_mm, cfg_pipe, fin_spec) for s in cfg["semillas"])
    clases = oofs[0][2]
    umbral = elegir_tau([(y, p) for y, p, _ in oofs], clases, cfg["umbral_fabrica"], cfg["positivo"])
    log(f"     tau = {umbral['tau']} ({umbral['motivo']})")

    log("[F4] congelamiento y evaluación única en validación ...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = _construir(fin_spec, cfg["semillas"][0], cfg_mm, cfg_pipe)
        final = FabricaPrimero(base, umbral["tau"], cfg["positivo"]).fit(tr[cols], tr["y"])
        s1 = _construir(s1_spec, cfg["semillas"][0], cfg_mm, cfg_pipe).fit(tr[cols], tr["y"])
        p_fin, p_s1 = final.predict(va[cols]), s1.predict(va[cols])
        p_sin_regla = final.base_.predict(va[cols])
    yv = va["y"].to_numpy()
    B, sem = cfg["bootstrap_B"], cfg["semilla_bootstrap"]
    val = {}
    for nombre, p in (("finalista congelado", p_fin), ("finalista sin regla de Fábrica", p_sin_regla), ("S1 · kNN k=5 sin mm", p_s1)):
        fila = dict(modelo=nombre, n=len(yv))
        for m in ("f1_macro", "kappa", "recall_fabrica"):
            ic = est.ic_estratificado(yv, p, m, B=B, semilla=sem, clases=CLASES)
            fila.update({m: ic["estimado"], f"{m}_ic_inf": ic["ic_inf"], f"{m}_ic_sup": ic["ic_sup"]})
        val[nombre] = fila
    val = pd.DataFrame(val.values())
    difs = []
    for m in ("f1_macro", "kappa", "recall_fabrica"):
        d = est.dif_estratificada(yv, p_fin, p_s1, m, B=B, semilla=sem, clases=CLASES)
        difs.append(dict(metrica=m, diferencia=d["estimado"], ic_inf=d["ic_inf"], ic_sup=d["ic_sup"], p_unilateral=d["p_unilateral"],
                         excluye_cero=d["excluye_cero"]))
    difs = pd.DataFrame(difs)
    mcn = est.mcnemar(p_fin == yv, p_s1 == yv)
    cm = confusion_matrix(yv, p_fin, labels=CLASES).tolist()

    congelado = dict(nombre="finalista_clasico_S6", tipo="votacion suave + regla Fabrica primero" if umbral["tau"] else "votacion suave",
                     conjunto="por miembro", excluye_variables_mm=True, columnas=list(fin_spec["cols"]), tau_fabrica=umbral["tau"],
                     miembros=[dict(modelo=m["modelo"], candidato=m["candidato"], conjunto=m["conj"], escalar=m["escalar"],
                                    columnas=list(m["cols"]),
                                    params={k: (list(v) if isinstance(v, tuple) else v) for k, v in m["cand"].items()})
                               for m in fin_spec["miembros"]],
                     origen=f"logs/mejora_runs/{cfg['corrida_mejora']}/hpo_mejores.csv (seleccion solo con train)",
                     huella_particion=huella_particion(fx.cargar_particion(procesados)))
    congelado["huella"] = hashlib.sha256(json.dumps(congelado, sort_keys=True, default=str).encode()).hexdigest()[:12]
    log(f"Terminado en {time.perf_counter() - t00:.0f}s")
    return dict(cfg=cfg, n=dict(train=len(tr), val=len(va), test=n_te), anidada=anid, curva=curva, curva_detalle=curva_d,
                umbral=umbral, val=val, difs=difs, mcnemar=mcn, cm_val=cm, congelado=congelado, columnas=list(cols),
                segundos=time.perf_counter() - t00)


# ------------------------------------------------------------------------------------ resumen y registro
def resumen_anidada(a: pd.DataFrame) -> pd.DataFrame:
    r = (a.groupby("evaluacion").agg(f1_macro=("f1_macro", "mean"), f1_std=("f1_macro", "std"), kappa=("kappa", "mean"),
                                     recall_fabrica=("recall_fabrica", "mean"), cv_interna=("cv_interna", "mean")).reset_index())
    return r.sort_values("f1_macro", ascending=False)


def texto(r: dict, run_id: str) -> str:
    ra = resumen_anidada(r["anidada"])
    eleg = r["anidada"].loc[r["anidada"].evaluacion.str.startswith("anidada"), "elegido"].value_counts()
    an = ra.set_index("evaluacion")
    optimismo = an.loc["finalista fijo (no anidada)", "f1_macro"] - an.loc["anidada: procedimiento completo", "f1_macro"]
    cv = r["curva"]
    pend = {m: pendiente_final(cv, m) for m in cv.modelo.unique()}
    fm = lambda x: f"{x:.3f}"
    L = [f"SPRINT FINAL DE MEJORA (S6) - corrida {run_id}",
         f"train/val/test: {r['n']['train']}/{r['n']['val']}/{r['n']['test']} (TEST no se usa) | variables propias de cada algoritmo, sin mm",
         "", "== F1 · CV ANIDADA (externa 5 x 3 sobre train) ==", ra.round(3).to_string(index=False),
         f"Optimismo del finalista elegido sin anidar: {optimismo:+.3f} de F1 macro",
         "Modelo que elige el procedimiento en cada pliegue externo: " + ", ".join(f"{k} ({v})" for k, v in eleg.items()),
         "", "== F2 · CURVA DE APRENDIZAJE ==", cv.round(3).to_string(index=False),
         "Ganancia de F1 macro por cada 100 frutos de train en el último tramo: " + "; ".join(f"{k}: {v:+.3f}" for k, v in pend.items()),
         "", "== F3 · REGLA 'FABRICA PRIMERO' (fuera de pliegue, solo train) ==",
         r["umbral"]["tabla"].round(3).to_string(index=False), f"Decisión: tau = {r['umbral']['tau']} -> {r['umbral']['motivo']}",
         "", "== F4 · EVALUACIÓN ÚNICA EN VALIDACIÓN (IC 95 % bootstrap estratificado) ==",
         r["val"].round(3).to_string(index=False), "", "Diferencia finalista congelado - S1 (bootstrap pareado):",
         r["difs"].round(3).to_string(index=False),
         f"McNemar (exactitud): b = {r['mcnemar']['b']}, c = {r['mcnemar']['c']}, p = {r['mcnemar']['p']:.3f} ({r['mcnemar']['prueba']})",
         f"Finalista congelado: {r['congelado']['tipo']} | huella {r['congelado']['huella']} -> configs/finalista_clasico.json",
         "", "LÍMITE: la categoría coincide con la sesión de captura (V de Cramér = 1,00); estas cifras son una cota optimista y no",
         "sustituyen la evaluación confirmatoria del sistema híbrido sobre la muestra diversificada (sección 4.4) ni la prueba congelada."]
    return "\n".join(L)


def registrar(r: dict) -> Path:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    d = LOGS / "mejora_final_runs" / run_id
    d.mkdir(parents=True, exist_ok=True)
    meta = dict(run_id=run_id, python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
                segundos=round(r["segundos"], 1), **r["n"], huella_finalista=r["congelado"]["huella"])
    (d / "config.json").write_text(json.dumps(dict(meta=meta, cfg=r["cfg"], columnas=r["columnas"]), indent=2, ensure_ascii=False,
                                              default=str), encoding="utf-8")
    r["anidada"].to_csv(d / "cv_anidada.csv", index=False)
    resumen_anidada(r["anidada"]).to_csv(d / "cv_anidada_resumen.csv", index=False)
    r["curva"].to_csv(d / "curva_aprendizaje.csv", index=False)
    r["curva_detalle"].to_csv(d / "curva_aprendizaje_pliegues.csv", index=False)
    r["umbral"]["tabla"].to_csv(d / "umbral_fabrica_oof.csv", index=False)
    r["val"].to_csv(d / "validacion_ic.csv", index=False)
    r["difs"].to_csv(d / "validacion_diferencias.csv", index=False)
    (d / "validacion_extra.json").write_text(json.dumps(dict(mcnemar=r["mcnemar"], matriz_confusion=r["cm_val"], clases=CLASES,
                                                             tau=r["umbral"]["tau"], motivo=r["umbral"]["motivo"]), indent=2,
                                                        ensure_ascii=False), encoding="utf-8")
    (ROOT / "configs" / "finalista_clasico.json").write_text(json.dumps(r["congelado"], indent=2, ensure_ascii=False), encoding="utf-8")
    t = texto(r, run_id)
    (d / "resumen.txt").write_text(t, encoding="utf-8")
    (LOGS / "metrics_mejora_final.txt").write_text(t, encoding="utf-8")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--procesados", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--rapido", action="store_true")
    a = ap.parse_args()
    cfg = cargar_cfg_final()
    if a.rapido:
        cfg.update(semillas=cfg["semillas"][:1], bootstrap_B=500)
        cfg["anidada"] = dict(cfg["anidada"], fraccion_presupuesto=0.08, presupuesto_minimo=2)
        cfg["curva"] = dict(fracciones=[0.5, 1.0])
    from src import mejora_final as mf        # los procesos hijos importan desde el módulo
    res = mf.ejecutar(a.procesados, cfg)
    carpeta = mf.registrar(res)
    print(f"Registro guardado en {carpeta}")
    print((LOGS / "metrics_mejora_final.txt").read_text(encoding="utf-8"))
