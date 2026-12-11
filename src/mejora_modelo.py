"""
mejora_modelo.py
----------------
MEJORA DEL MODELO según la indicación del docente: "mejorar el modelo (usando mejores datos, más feature engineering o más
optimización de hiperparámetros) y, si no mejora, probar otro algoritmo u otra arquitectura".

Se ejecuta sobre el track clásico (variables por fruto de `data/processed/features_frutos.csv`), con el MISMO protocolo que el baseline:
partición congelada, CV estratificada 5 × 3 semillas SOLO sobre train, VAL como control y TEST sin tocar. Cada peldaño de la
"escalera de mejora" cambia UNA cosa y se compara de forma pareada (prueba t corregida de Nadeau & Bengio + Holm).

    S0  baseline original                 kNN (k = 5) sobre las variables originales (con las variables en mm)
    S1  datos: sin atajo de escala        las variables en mm solo existen en una sesión y la delatan (COLS_DEPENDEN_DE_MM)
    S2  feature engineering               conjuntos A, A+C, A+C+D, A+B+C+D, A+B+C+D+S para ocho algoritmos, cada uno con SUS valores
                                          por defecto y SU preprocesamiento; cada algoritmo elige SU conjunto de variables
    S3  optimización de hiperparámetros   cada algoritmo con SU espacio, SU balanceo y un presupuesto proporcional a SU espacio
                                          (configs/mejora.yaml: modelos.<algoritmo>), sobre SU conjunto de variables; solo train
    S4  otro algoritmo                    SVM-RBF, Extra-Trees, Gradient Boosting y MLP frente a kNN/logreg/RF/GNB (en S2 y S3)
    S5  otra arquitectura / ensamble      votación suave de los mejores y clasificador jerárquico en dos etapas

Diagnóstico de atajos (no se usa para elegir): V de Cramér categoría–sesión, qué tan bien se predice la SESIÓN con las mismas variables,
y la evaluación INTRA-SESIÓN (lote con dos categorías), que no puede resolverse identificando la sesión.

LÍMITE: con las sesiones actuales (cada categoría sale casi de una sola sesión) ningún F1 de validación cruzada demuestra generalización;
la mejora definitiva requiere la muestra diversificada de la sección 4.4 del plan. El script lo declara en su informe.

Salidas: logs/mejora_runs/<corrida>/  (+ logs/metrics_mejora.txt y logs/mejora_historial.csv)

Uso:
    python src/mejora_modelo.py
    python src/mejora_modelo.py --rapido           (presupuesto 6, 1 semilla: solo para probar que todo corre)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
from sklearn.ensemble import VotingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]).strip(os.pathsep)

from src import busqueda_hiperparametros as bh  # noqa: E402
from src import estadistica as est  # noqa: E402
from src import fe_experimentos as fx  # noqa: E402
from src import modelo_baseline as mb  # noqa: E402
from src.eda import asociacion_categoria_metadato  # noqa: E402
from src.extraer_features import cargar_cfg  # noqa: E402
from src.fe_columnas import columnas_para  # noqa: E402
from src.fe_pipeline import construir_pipeline  # noqa: E402
from src.modelo_jerarquico import ClasificadorJerarquico, grupos_jerarquico  # noqa: E402
from src.particion import huella_particion  # noqa: E402

LOGS = ROOT / "logs"
REFERENCIA = "S0|knn|A(con mm)"


def cargar_cfg_mejora(ruta: Path = ROOT / "configs" / "mejora.yaml") -> dict:
    with open(ruta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------------------------ perfil propio de cada algoritmo
def perfil(cfg: dict, modelo: str) -> dict:
    """Manejo propio de un algoritmo (configs/mejora.yaml: modelos.<algoritmo>)."""
    return cfg["modelos"][modelo]


def nombres_modelos(cfg: dict) -> list:
    return list(cfg["modelos"])


def escalar_de(cfg: dict, modelo: str) -> bool:
    return bool(cfg.get("modelos", {}).get(modelo, {}).get("escalar", True))


def cand_defecto(cfg: dict, modelo: str) -> dict:
    """Valores por defecto PROPIOS del algoritmo (sin balanceo), más sus parámetros fijos."""
    p = perfil(cfg, modelo)
    return {**p.get("fijos", {}), **p["defecto"], "balanceo": "ninguno"}


def candidatos_modelo(modelo: str, cfg: dict, n: int | None = None, semilla: int | None = None) -> list:
    """Candidatos del espacio PROPIO del algoritmo, con SUS opciones de balanceo y SU presupuesto (o `n` si se indica).
    El candidato 0 es SIEMPRE el punto por defecto del algoritmo: la búsqueda no puede terminar peor (en CV) que no optimizar."""
    p = perfil(cfg, modelo)
    sub = {"balanceo": p["balanceo"], "espacio": {modelo: p["espacio"]}}
    n = int(n if n is not None else p["presupuesto"])
    semilla = cfg.get("semilla_muestreo", 0) if semilla is None else semilla
    clave = lambda c: json.dumps(c, sort_keys=True, default=str)
    defecto = cand_defecto(cfg, modelo)
    out, vistos = [defecto], {clave(defecto)}
    for c in bh.candidatos(modelo, sub, n, semilla):
        c = {**p.get("fijos", {}), **c}
        if clave(c) not in vistos and len(out) < n:
            vistos.add(clave(c))
            out.append(c)
    return out


def tabla_perfiles(cfg: dict) -> pd.DataFrame:
    """Resumen legible del manejo de cada algoritmo (para el notebook y el informe)."""
    filas = []
    for m, p in cfg["modelos"].items():
        filas.append(dict(algoritmo=m, familia=p.get("familia", ""), escalado="sí" if p.get("escalar", True) else "no",
                          balanceo=" / ".join(p["balanceo"]), presupuesto=p["presupuesto"],
                          hiperparametros_buscados=", ".join(p["espacio"]),
                          defecto=", ".join(f"{k}={v}" for k, v in p["defecto"].items()),
                          fijos=", ".join(f"{k}={v}" for k, v in p.get("fijos", {}).items()) or "-"))
    return pd.DataFrame(filas)


# ------------------------------------------------------------------------------------ datos
def preparar(procesados: Path, cfg_fe: dict):
    """Devuelve (df, tr, va, n_test). TEST solo se cuenta: ninguna función de este módulo recibe sus frutos."""
    df = fx.cargar_datos(procesados, cfg_fe)
    df["sesion"] = df["lote"].astype(str) + "|" + df["fecha"].astype(str)
    tr, va, te = fx.dividir(df)
    return df, tr, va, len(te)


def columnas(conj: str, tr: pd.DataFrame, excluir_mm: bool) -> list:
    cols = columnas_para(set(conj.split("+")), False, excluir_mm)
    return [c for c in cols if tr[c].notna().any()]


# ------------------------------------------------------------------------------------ construcción de estimadores
def construir_spec(spec: dict, semilla: int, cfg: dict, cfg_pipe: dict):
    """Estimador (sin ajustar) para una especificación. Función de nivel superior: se puede enviar a procesos hijos."""
    tipo = spec["tipo"]
    if tipo == "plano":
        if spec.get("cand") is not None:
            return bh.construir(spec["modelo"], spec["cand"], spec["cols"], spec["conj"], semilla, cfg_pipe,
                                spec.get("escalar", escalar_de(cfg, spec["modelo"])))
        return construir_pipeline(spec["cols"], spec["conj"], spec["modelo"], semilla, cfg_pipe, True, None, None)
    if tipo == "votacion":
        miembros = [(f"{m['modelo']}", bh.construir(m["modelo"], m["cand"], m["cols"], m["conj"], semilla, cfg_pipe,
                                                    m.get("escalar", escalar_de(cfg, m["modelo"]))))
                    for m in spec["miembros"]]        # cada miembro toma SUS columnas (spec["cols"] = unión)
        return VotingClassifier(miembros, voting="soft")
    if tipo == "jerarquico":
        gate, calib = grupos_jerarquico(spec["cols"])
        j = cfg["jerarquico"]
        return ClasificadorJerarquico(gate, calib, j["base_gate"], j["base_calibre"], cfg["positivo"], semilla)
    raise ValueError(tipo)


def _cv_y_val(nombre, spec, tr, va, cfg, cfg_pipe, sc, n_splits):
    """CV pareada (mismos pliegues para todos) + ajuste sobre todo train y evaluación en VAL."""
    cols = spec["cols"]
    X, y = tr[cols], tr["y"].to_numpy()
    filas = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in cfg["semillas"]:
            skf = StratifiedKFold(n_splits, shuffle=True, random_state=s)
            r = cross_validate(construir_spec(spec, s, cfg, cfg_pipe), X, y, cv=skf, scoring=sc, error_score="raise")
            tam = [len(te) for _, te in skf.split(X, y)]
            for k in range(n_splits):
                filas.append(dict(config=nombre, semilla=s, pliegue=k, n_test_fold=tam[k], n_train_fold=len(X) - tam[k],
                                  fit_s=r["fit_time"][k], **{m: r[f"test_{m}"][k] for m in sc}))
        modelo = construir_spec(spec, cfg["semillas"][0], cfg, cfg_pipe)
        t0 = time.perf_counter()
        modelo.fit(X, y)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = modelo.predict(va[cols])
        pred_ms = (time.perf_counter() - t0) / len(va) * 1000
        val = {f"val_{m}": f(modelo, va[cols], va["y"].to_numpy()) for m, f in sc.items()}
        labels = sorted(set(y) | set(va["y"]))
        cm = confusion_matrix(va["y"], pred, labels=labels)
    return pd.DataFrame(filas), dict(config=nombre, fit_s_train=fit_s, pred_ms_fruto=pred_ms, **val), dict(labels=labels, matriz=cm.tolist())


def _resumir(cv: pd.DataFrame, val: dict, sc) -> dict:
    fila = dict(config=val["config"])
    for m in sc:
        fila[f"cv_{m}_media"], fila[f"cv_{m}_std"] = cv[m].mean(), cv[m].std()
    fila.update({k: v for k, v in val.items() if k != "config"})
    return fila


def evaluar_specs(specs: dict, tr, va, cfg, cfg_pipe, sc, n_splits, n_jobs):
    """specs: {nombre: spec}. Devuelve (resumen, cv_pliegues, matrices_val)."""
    out = Parallel(n_jobs=n_jobs)(delayed(_cv_y_val)(n, s, tr, va, cfg, cfg_pipe, sc, n_splits) for n, s in specs.items())
    cvs = pd.concat([o[0] for o in out], ignore_index=True)
    res = pd.DataFrame([_resumir(o[0], o[1], sc) for o in out])
    cms = {o[1]["config"]: o[2] for o in out}
    return res, cvs, cms


# ------------------------------------------------------------------------------------ comparaciones pareadas
def comparar(cv: pd.DataFrame, ref: str, otros, alfa: float, metricas=("f1_macro", "f1_pos", "kappa")) -> pd.DataFrame:
    """Cada configuración de `otros` frente a `ref`, por pliegue (prueba t corregida) con Holm dentro de cada métrica."""
    a = cv[cv.config == ref].sort_values(["semilla", "pliegue"])
    filas = []
    for o in otros:
        b = cv[cv.config == o].sort_values(["semilla", "pliegue"])
        if b.empty or len(a) != len(b):
            continue
        for m in metricas:
            d = b[m].to_numpy() - a[m].to_numpy()
            ok = np.isfinite(d)
            t, p = est.t_corregida(d[ok], a["n_train_fold"].mean(), a["n_test_fold"].mean())
            filas.append(dict(referencia=ref, config=o, metrica=m, ref_media=float(a[m].mean()), media=float(b[m].mean()),
                              dif_media=float(np.mean(d[ok])), pliegues_mejoran_pct=float(100 * np.mean(d[ok] > 0)), t=t, p=p))
    c = pd.DataFrame(filas)
    if c.empty:
        return c
    c["p_holm"] = np.nan
    for _, idx in c.groupby("metrica").groups.items():
        c.loc[idx, "p_holm"] = est.holm(c.loc[idx, "p"])
    c["veredicto"] = np.where(c.p_holm < alfa, np.where(c.dif_media > 0, "mejora", "empeora"), "sin evidencia")
    return c


# ------------------------------------------------------------------------------------ diagnóstico de atajos
def diagnostico(df, tr, va, cfg, cfg_pipe, n_splits, cols_diag: list, finalistas: dict | None = None) -> dict:
    """V de Cramér, predictibilidad de la sesión frente a la de la categoría, e INTRA-SESIÓN. Todo con TRAIN (VAL como control)."""
    dg = cfg["diagnostico"]
    sc = {"f1_macro": fx.hacer_scorers(cfg["positivo"])["f1_macro"]}
    out = dict(cramer_categoria_lote=float(asociacion_categoria_metadato(df, "lote")),
               cramer_categoria_fecha=float(asociacion_categoria_metadato(df, "fecha")))
    filas = []
    for m in dg["sesion_modelos"]:
        spec = dict(tipo="plano", modelo=m, conj="A+C+D", cols=cols_diag, cand=None)
        for objetivo in ("y", "sesion"):
            t2 = tr.assign(y=tr[objetivo])
            v2 = va.assign(y=va[objetivo])
            cv, val, _ = _cv_y_val(f"{m}|objetivo={objetivo}", spec, t2, v2, cfg, cfg_pipe, sc, n_splits)
            filas.append(dict(modelo=m, objetivo="categoría" if objetivo == "y" else "sesión (lote × fecha)",
                              n_clases=int(tr[objetivo].nunique()), cv_f1_macro=cv["f1_macro"].mean(),
                              cv_std=cv["f1_macro"].std(), val_f1_macro=val["val_f1_macro"]))
    out["sesion_vs_categoria"] = filas
    # intra-sesión: lote con dos categorías (p. ej. L3: Primera y Tercera)
    lote, clases = dg["intra_sesion"]["lote"], dg["intra_sesion"]["clases"]
    t3, v3 = (d[(d.lote == lote) & d.y.isin(clases)].reset_index(drop=True) for d in (tr, va))
    intra = []
    if t3["y"].nunique() == 2 and len(v3):
        ns = int(min(cfg["cv_folds"], t3["y"].value_counts().min()))
        for nombre, spec in (finalistas or {}).items():
            if spec["tipo"] == "jerarquico":
                continue                                          # sin Fábrica la etapa 1 queda vacía: no aplica
            cv, val, _ = _cv_y_val(nombre, spec, t3, v3, cfg, cfg_pipe, sc, ns)
            intra.append(dict(config=nombre, lote=lote, clases="/".join(clases), n_train=len(t3), n_val=len(v3),
                              cv_f1_macro=cv["f1_macro"].mean(), cv_std=cv["f1_macro"].std(), val_f1_macro=val["val_f1_macro"]))
    out["intra_sesion"] = intra
    return out


# ------------------------------------------------------------------------------------ orquestación
def ejecutar(procesados: Path, cfg: dict | None = None, verbose: bool = True) -> dict:
    cfg = dict(cfg or cargar_cfg_mejora())
    cfg_fe = cargar_cfg()
    cfg_pipe = {**cfg_fe, "modelo_params": {"knn_k": cfg["knn_k"], "rf_arboles": cfg["rf_arboles"]}}
    df, tr, va, n_te = preparar(procesados, cfg_fe)
    cuenta = tr["y"].value_counts()
    if len(cuenta) < 2 or cuenta.min() < 2:
        raise SystemExit(f"Se necesitan >=2 clases con >=2 frutos en train. Ahora: {cuenta.to_dict()}")
    n_splits = int(min(cfg["cv_folds"], cuenta.min()))
    sc = mb.scorers(cfg["positivo"], sorted(set(df["y"])))
    nj, excl = cfg["n_jobs"], cfg["excluir_variables_mm"]
    t00 = time.perf_counter()
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    log(f"Frutos train/val/test: {len(tr)}/{len(va)}/{n_te} | CV {n_splits}x{len(cfg['semillas'])} | TEST no se usa")

    # ---- S0 y S1: referencia y datos
    cols_A_mm, cols_A = columnas("A", tr, False), columnas("A", tr, excl)
    specs = {REFERENCIA: dict(tipo="plano", modelo="knn", conj="A", cols=cols_A_mm, cand=None),
             "S1|knn|A(sin mm)": dict(tipo="plano", modelo="knn", conj="A", cols=cols_A, cand=None)}
    # ---- S2: feature engineering x algoritmos, cada algoritmo con SUS valores por defecto y SU preprocesamiento
    modelos = nombres_modelos(cfg)
    cols_de = {conj: columnas(conj, tr, excl) for conj in cfg["conjuntos_fe"]}
    for conj in cfg["conjuntos_fe"]:
        for m in modelos:
            specs[f"S2|{m}|{conj}"] = dict(tipo="plano", modelo=m, conj=conj, cols=cols_de[conj], cand=cand_defecto(cfg, m),
                                           escalar=escalar_de(cfg, m))
    log(f"[S0-S2] {len(specs)} configuraciones (cada algoritmo con sus valores por defecto) ...")
    res2, cv2, cms2 = evaluar_specs(specs, tr, va, cfg, cfg_pipe, sc, n_splits, nj)
    log(f"        listo ({time.perf_counter() - t00:.0f}s)")

    # cada algoritmo elige SU conjunto de variables: el de mayor F1 macro de CV con sus valores por defecto (solo train)
    s2 = res2[res2.config.str.startswith("S2|")].copy()
    s2["modelo"], s2["conj"] = s2.config.str.split("|").str[1], s2.config.str.split("|").str[2]
    por_conj = s2.groupby("conj")["cv_f1_macro_media"].mean().reindex(cfg["conjuntos_fe"])        # solo descriptivo
    conj_de = {m: g.sort_values("cv_f1_macro_media", ascending=False).iloc[0]["conj"] for m, g in s2.groupby("modelo")}
    conj_de = {m: conj_de[m] for m in modelos}
    log(f"[S2] conjunto de variables elegido por cada algoritmo: {conj_de}")

    # ---- S3: optimización con el espacio, el balanceo y el presupuesto PROPIOS de cada algoritmo, sobre SUS variables
    trabajos = []
    for m in modelos:
        for i, cand in enumerate(candidatos_modelo(m, cfg)):
            trabajos.append((m, i, cand))
    log(f"[S3] {len(trabajos)} candidatos ({ {m: perfil(cfg, m)['presupuesto'] for m in modelos} }) ...")
    salida = Parallel(n_jobs=nj)(delayed(bh.evaluar_candidato)(m, c, tr, va, cols_de[conj_de[m]], dict(cfg, conjunto_features=conj_de[m]),
                                                               cfg_pipe, n_splits, sc, escalar_de(cfg, m))
                                 for m, _, c in trabajos)
    trials, cvs_hp, cms_hp = [], [], {}
    for (m, i, cand), (cv, fila, cm) in zip(trabajos, salida):
        ident = f"{m}#{i:02d}"
        fila.update(candidato=ident, modelo=m, iteracion=i, balanceo=cand["balanceo"], conjunto=conj_de[m], escalar=escalar_de(cfg, m),
                    params=json.dumps({k: v for k, v in cand.items() if k != "balanceo"}, default=str), cand=cand)
        trials.append(fila)
        cvs_hp.append(cv.assign(candidato=ident, modelo=m))
        cms_hp[ident] = cm
    trials = pd.DataFrame(trials)
    col = "cv_f1_macro_media"
    mejores = (trials.sort_values(col, ascending=False).groupby("modelo", as_index=False).head(1)
               .sort_values(col, ascending=False).reset_index(drop=True))
    log("[S3] mejor por algoritmo:\n" + mejores[["modelo", "conjunto", "balanceo", col, "cv_f1_macro_std", "val_f1_macro"]].round(3).to_string(index=False))
    cv_hp = pd.concat(cvs_hp, ignore_index=True)
    # efecto aislado de la optimización: el mejor candidato frente a los valores por defecto PROPIOS del mismo algoritmo y variables
    cv_def = pd.concat([cv2[cv2.config == f"S2|{m}|{conj_de[m]}"].assign(config=f"BASE|{m}") for m in modelos], ignore_index=True)
    comp_hp = bh.comparar_con_baseline(cv_hp[cv_hp.candidato.isin(mejores.candidato)], cv_def, cfg)
    log(f"        listo ({time.perf_counter() - t00:.0f}s)")

    # ---- S5: ensamble (cada miembro con SUS variables y SU preprocesamiento) y arquitectura jerárquica
    top = mejores.head(cfg["ensamble"]["k_mejores"])
    miembros = [dict(modelo=r.modelo, cand=r.cand, cols=cols_de[r.conjunto], conj=r.conjunto, escalar=escalar_de(cfg, r.modelo))
                for r in top.itertuples()]
    union = list(dict.fromkeys(c for mi in miembros for c in mi["cols"]))
    specs5 = {"S5|votacion_top" + str(len(miembros)) + "|" + "+".join(m["modelo"] for m in miembros):
              dict(tipo="votacion", miembros=miembros, cols=union),
              f"S5|jerarquico|{conj_de['rf']}": dict(tipo="jerarquico", cols=cols_de[conj_de["rf"]])}
    log(f"[S5] ensamble de {[m['modelo'] for m in miembros]} y clasificador jerárquico ...")
    res5, cv5, cms5 = evaluar_specs(specs5, tr, va, cfg, cfg_pipe, sc, n_splits, nj)
    nombre3 = {r.candidato: f"S3|{r.modelo}|{r.conjunto}" for r in mejores.itertuples()}
    res3 = pd.DataFrame([_resumir(cv_hp[cv_hp.candidato == r.candidato].assign(config=nombre3[r.candidato]),
                                  dict(config=nombre3[r.candidato],
                                       **{k: getattr(r, k) for k in mejores.columns if k.startswith("val_")},
                                       fit_s_train=r.fit_s_train, pred_ms_fruto=r.pred_ms_fruto), sc) for r in mejores.itertuples()])
    cv3 = pd.concat([cv_hp[cv_hp.candidato == r.candidato].assign(config=nombre3[r.candidato]) for r in mejores.itertuples()],
                    ignore_index=True)
    tam = cv2[cv2.config == REFERENCIA][["semilla", "pliegue", "n_test_fold", "n_train_fold"]]    # mismos pliegues para todos
    cv3 = cv3.merge(tam, on=["semilla", "pliegue"], how="left")
    cv_all = pd.concat([cv2, cv3, cv5], ignore_index=True)
    res_all = pd.concat([res2, res3, res5], ignore_index=True)
    res_all["etapa"] = res_all.config.str.split("|").str[0]

    # ---- comparaciones pareadas (Holm) frente a S0 y frente a S1 (misma familia de modelos sin atajo)
    otros = [c for c in res_all.config if c not in (REFERENCIA,)]
    comp_s0 = comparar(cv_all, REFERENCIA, otros, cfg["alfa"])
    comp_s1 = comparar(cv_all, "S1|knn|A(sin mm)", [c for c in otros if c != "S1|knn|A(sin mm)"], cfg["alfa"])
    comp = pd.concat([comp_s0, comp_s1], ignore_index=True)

    # ---- finalista: el de mayor F1 macro de CV entre S3 y S5 (selección solo con train); VAL queda como control
    cand_fin = res_all[res_all.etapa.isin(["S3", "S5"])].sort_values("cv_f1_macro_media", ascending=False)
    fin = cand_fin.iloc[0]["config"]
    # ---- diagnóstico de atajos
    finalistas = {"S1 · kNN k=5 · A sin mm": specs["S1|knn|A(sin mm)"],
                  f"S2 · mejor por defecto": specs[s2.sort_values("cv_f1_macro_media").iloc[-1].config],
                  f"S3 · {mejores.iloc[0].modelo} optimizado": dict(tipo="plano", modelo=mejores.iloc[0].modelo,
                                                                    conj=mejores.iloc[0].conjunto, cols=cols_de[mejores.iloc[0].conjunto],
                                                                    cand=mejores.iloc[0].cand),
                  **{k: v for k, v in specs5.items()}}
    cols_diag = columnas("A+C+D", tr, excl)
    log("[diagnóstico] atajos de sesión e intra-sesión ...")
    diag = diagnostico(df, tr, va, cfg, cfg_pipe, n_splits, cols_diag, finalistas)
    log(f"Terminado en {time.perf_counter() - t00:.0f}s. Finalista por CV: {fin}")

    return dict(cfg=cfg, n=dict(train=len(tr), val=len(va), test=n_te, splits=n_splits), conj_sel=conj_de, por_conj=por_conj,
                res=res_all, cv=cv_all, comp=comp, comp_hp=comp_hp, trials=trials.drop(columns=["cand"]), mejores=mejores.drop(columns=["cand"]),
                diag=diag, finalista=fin, cms={**cms2, **cms5, **{nombre3[r.candidato]: cms_hp[r.candidato] for r in mejores.itertuples()}},
                columnas=dict(por_modelo={m: cols_de[conj_de[m]] for m in modelos}, A_mm=cols_A_mm, A=cols_A),
                perfiles=tabla_perfiles(cfg), huella=huella_particion(fx.cargar_particion(procesados)),
                segundos=time.perf_counter() - t00)


# ------------------------------------------------------------------------------------ tabla y registro
def tabla_markdown(res: pd.DataFrame, comp: pd.DataFrame, n: int = 14) -> str:
    """Escalera de mejora: las n mejores configuraciones por F1 macro de CV + la referencia y S1, con su veredicto frente a S1."""
    v = comp[(comp.referencia == "S1|knn|A(sin mm)") & (comp.metrica == "f1_macro")].set_index("config")
    v0 = comp[(comp.referencia == REFERENCIA) & (comp.metrica == "f1_macro")].set_index("config")
    sel = res.sort_values("cv_f1_macro_media", ascending=False).head(n)
    sel = pd.concat([sel, res[res.config.isin([REFERENCIA, "S1|knn|A(sin mm)"])]]).drop_duplicates("config")
    sel = sel.sort_values("cv_f1_macro_media", ascending=False)
    cab = ("| Configuración | CV F1 macro | CV kappa | CV recall Fábrica | VAL F1 macro | Δ vs S1 (p Holm) | Δ vs S0 (p Holm) |\n"
           "|---|---|---|---|---|---|---|\n")
    fm = lambda r, k: f"{getattr(r, f'cv_{k}_media'):.3f} ± {getattr(r, f'cv_{k}_std'):.3f}"

    def delta(tab, c):
        return f"{tab.loc[c, 'dif_media']:+.3f} ({tab.loc[c, 'p_holm']:.2f}; {tab.loc[c, 'veredicto']})" if c in tab.index else "-"
    filas = [f"| {r.config} | {fm(r, 'f1_macro')} | {fm(r, 'kappa')} | {fm(r, 'recall_pos')} | {r.val_f1_macro:.3f} | "
             f"{delta(v, r.config)} | {delta(v0, r.config)} |" for r in sel.itertuples()]
    return cab + "\n".join(filas) + "\n"


def registrar(r: dict) -> Path:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    d = LOGS / "mejora_runs" / run_id
    d.mkdir(parents=True, exist_ok=True)
    cfg = r["cfg"]
    meta = dict(run_id=run_id, python=platform.python_version(), sklearn=sklearn.__version__, pandas=pd.__version__, numpy=np.__version__,
                huella_particion=r["huella"], config_hash=hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12],
                conjunto_elegido=r["conj_sel"], finalista=r["finalista"], segundos=round(r["segundos"], 1), **r["n"])
    (d / "config.json").write_text(json.dumps({"meta": meta, "cfg": cfg, "columnas": r["columnas"]}, indent=2, ensure_ascii=False, default=str),
                                   encoding="utf-8")
    r["res"].to_csv(d / "escalera.csv", index=False)
    r["cv"].to_csv(d / "cv_pliegues.csv", index=False)
    r["comp"].to_csv(d / "comparaciones.csv", index=False)
    r["comp_hp"].to_csv(d / "efecto_hiperparametros.csv", index=False)
    r["trials"].to_csv(d / "hpo_trials.csv", index=False)
    r["mejores"].to_csv(d / "hpo_mejores.csv", index=False)
    r["perfiles"].to_csv(d / "perfiles_algoritmos.csv", index=False)
    (d / "diagnostico.json").write_text(json.dumps(r["diag"], indent=2, ensure_ascii=False), encoding="utf-8")
    (d / "matrices_confusion_val.json").write_text(json.dumps(r["cms"], indent=2), encoding="utf-8")
    tabla = tabla_markdown(r["res"], r["comp"])
    (d / "tabla_mejora.md").write_text(tabla, encoding="utf-8")
    hist = LOGS / "mejora_historial.csv"
    nuevo = r["res"].assign(run_id=run_id, huella_particion=r["huella"], config_hash=meta["config_hash"])
    if hist.exists():
        nuevo = pd.concat([pd.read_csv(hist), nuevo], ignore_index=True)
    nuevo.to_csv(hist, index=False)
    dg = r["diag"]
    lineas = [f"MEJORA DEL MODELO - corrida {run_id}",
              f"Huella de particion: {r['huella']} | config: {meta['config_hash']} | train/val/test: {r['n']['train']}/{r['n']['val']}/{r['n']['test']} (TEST no se usa)",
              f"Conjunto de variables elegido POR ALGORITMO (solo train): {r['conj_sel']} | finalista por CV: {r['finalista']}",
              "", "== MANEJO PROPIO DE CADA ALGORITMO ==", r["perfiles"].to_string(index=False),
              "", "== ESCALERA DE MEJORA ==", tabla,
              "== EFECTO AISLADO DE LA OPTIMIZACION (mejor candidato vs. valores por defecto PROPIOS del mismo algoritmo) ==",
              r["comp_hp"].round(3).to_string(index=False) if len(r["comp_hp"]) else "-",
              "", "== DIAGNOSTICO DE ATAJOS ==",
              f"V de Cramer categoria-lote = {dg['cramer_categoria_lote']:.2f}; categoria-fecha = {dg['cramer_categoria_fecha']:.2f}",
              pd.DataFrame(dg["sesion_vs_categoria"]).round(3).to_string(index=False),
              "", "Intra-sesion (un solo lote con dos categorias):",
              pd.DataFrame(dg["intra_sesion"]).round(3).to_string(index=False) if dg["intra_sesion"] else "(no hay un lote con dos categorias)"]
    (LOGS / "metrics_mejora.txt").write_text("\n".join(lineas), encoding="utf-8")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--procesados", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--presupuesto", type=int, default=None)
    ap.add_argument("--rapido", action="store_true", help="presupuesto 6 y una semilla: solo para comprobar que corre")
    ap.add_argument("--n-jobs", type=int, default=None)
    a = ap.parse_args()
    cfg = cargar_cfg_mejora()
    if a.rapido:
        a.presupuesto = a.presupuesto or 4
        cfg.update(semillas=cfg["semillas"][:1])
    if a.presupuesto:                                    # tope común SOLO para pruebas rápidas; la corrida real usa el de cada perfil
        for p in cfg["modelos"].values():
            p["presupuesto"] = min(p["presupuesto"], a.presupuesto)
    if a.n_jobs:
        cfg["n_jobs"] = a.n_jobs
    from src import mejora_modelo as mm          # los procesos hijos importan las funciones desde el módulo (no desde __main__)
    res = mm.ejecutar(a.procesados, cfg)
    carpeta = mm.registrar(res)
    print(f"Registro guardado en {carpeta}")
    print((LOGS / "metrics_mejora.txt").read_text(encoding="utf-8"))
