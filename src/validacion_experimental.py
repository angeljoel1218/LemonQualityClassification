"""
validacion_experimental.py
--------------------------
ÚLTIMO SPRINT (PI2, semanas 13-14): consolidación y validación experimental de la solución, según el *Catálogo de experimentos
del último Sprint* y la indicación del docente ("ideas de posibles mejoras, además del análisis de errores y slicing").

Punto de comparación: la MEJOR CONFIGURACIÓN ESTABLE del sprint anterior, `configs/finalista_clasico.json` (votación suave de los
tres mejores algoritmos, cada uno con sus variables, su preprocesamiento y sus hiperparámetros, + regla "Fábrica primero").

    X1  ABLACIÓN DE COMPONENTES (obligatorio)    se REENTRENA el finalista sin un componente, con los mismos pliegues:
          · vistas (E2b del plan): 4 ecuatoriales, 2 ortogonales, 0° + pedúnculo, solo 0°
          · dimensiones de variables: sin Calibre, Forma, Color, Defecto o Textura
          · ensamble: sin SVM, sin MLP, sin kNN;  regla: sin "Fábrica primero"
          + E2 tal como lo define el plan (mismo modelo de 5 vistas, INFERENCIA con 1, 2 o 4 vistas) en los pliegues externos
    X2  ROBUSTEZ (deterioro controlado)          modelo CONGELADO; se deterioran las entradas de VALIDACIÓN a nivel de vista y se
          vuelven a agregar: vistas perdidas, escala de cámara, luminancia L* (E6), dominante b*, ruido, subdetección de defectos
    X3  ESTABILIDAD Y EFICIENCIA                 10 semillas del finalista; latencia por fruto (extracción + agregación + clasificación)
    X4  ANÁLISIS DE ERRORES Y SLICING            predicciones fuera de pliegue (train, 3 semillas) y validación: tipología de errores,
          error por segmento con IC de Wilson, perfil de los errores, confianza y predicción selectiva, casos para revisión visual

Reglas (sección 15 del catálogo): las variantes comparten frutos, pliegues, métricas y protocolo; nada se elige con validación;
VAL se evalúa una vez por variante y TEST NO se toca (lo verifica tests/test_validacion_experimental.py).

Salidas: logs/validacion_runs/<corrida>/ + logs/metrics_validacion.txt + informe/figuras/fig_{ablacion,robustez,confusion,slicing,confianza}_*.png

Uso:
    python src/validacion_experimental.py
    python src/validacion_experimental.py --rapido      (1 semilla, 4 repeticiones, B = 300: solo para comprobar que corre)
    python src/validacion_experimental.py --sin-figuras
"""
from __future__ import annotations

import argparse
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
from sklearn.metrics import confusion_matrix, f1_score, precision_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import estadistica as est  # noqa: E402
from src import fe_experimentos as fx  # noqa: E402
from src import mejora_final as mf  # noqa: E402
from src import mejora_modelo as mm  # noqa: E402
from src import regla_comercial as rc  # noqa: E402
from src.config import CALIBRE  # noqa: E402
from src.eda import normalizar_categorias  # noqa: E402
from src.extraer_features import agregar_por_fruto, cargar_cfg  # noqa: E402
from src.fe_columnas import DIMENSIONES, crear_features_dominio  # noqa: E402
from src.particion import huella_particion  # noqa: E402

LOGS = ROOT / "logs"
FIGS = ROOT / "informe" / "figuras"
CLASES = ["Extra", "Primera", "Segunda", "Tercera", "Fabrica"]
ORDEN_CALIBRE = ["Tercera", "Segunda", "Primera", "Extra"]
REF = "Finalista S6 (referencia)"
CORTES_MM = [float(CALIBRE[k]) for k in ("tercera_max", "segunda_max", "primera_max", "extra_max")]
# columnas por vista expresadas en píxeles: una variación de distancia cámara-fruto las multiplica por s (longitudes) o s² (áreas)
PX_LONG = ["ancho_px", "largo_px", "perim_px", "eje_mayor_px", "eje_menor_px", "diam_equiv_px"]
PX_AREA = ["area_px", "area_defecto_px", "n_sana_px"]
CONTEOS = ["n_vistas_defecto", "n_manchas_total"]


def cargar_cfg_validacion(ruta: Path = ROOT / "configs" / "validacion_experimental.yaml") -> dict:
    with open(ruta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def cargar_finalista(ruta: Path = ROOT / "configs" / "finalista_clasico.json") -> dict:
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


# ===================================================================================================== datos
def cargar_vistas(procesados: Path) -> pd.DataFrame:
    v = pd.read_csv(procesados / "features_vistas.csv", dtype={"id_fruto": str, "lote": str, "fecha": str, "vista": str})
    v["seg_ok"] = v["seg_ok"].astype(str).str.lower().isin(["true", "1"])
    return v


def contexto_agregacion() -> dict:
    return dict(u=rc.cargar_umbrales(), umbral=cargar_cfg()["dominio"].get("umbral_vista_defecto", 0.02))


def agregar(vistas: pd.DataFrame, ctx: dict, vistas_usadas=None) -> pd.DataFrame:
    """Atributos por fruto con las mismas reglas de `extraer_features.agregar_fruto`, usando solo `vistas_usadas`."""
    v = vistas if vistas_usadas is None else vistas[vistas["vista"].isin([str(x) for x in vistas_usadas])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return agregar_por_fruto(v, ctx["umbral"], ctx["u"])


def tabla_modelo(frutos: pd.DataFrame, procesados: Path, cfg_fe: dict, orden=None) -> pd.DataFrame:
    """Lo mismo que `fe_experimentos.cargar_datos`, pero a partir de una tabla por fruto ya agregada (p. ej. con menos vistas).
    `orden` fija el orden de las filas (mismos pliegues estratificados para todas las variantes)."""
    kw = {"dtype": {"id_fruto": str, "lote": str, "fecha": str}}
    fr = pd.read_csv(procesados / "indice_frutos.csv", **kw)
    extra = [c for c in ("categoria_ref", "calibre_mm_ref", "color_panel", "severidad_defecto_panel") if c in fr.columns]
    df = frutos.merge(fr[["id_fruto"] + extra], on="id_fruto").merge(fx.cargar_particion(procesados), on="id_fruto")
    df = crear_features_dominio(df, cfg_fe["dominio"])
    df["y"] = normalizar_categorias(df["categoria_ref"])
    df["sesion"] = df["lote"].astype(str) + "·" + df["fecha"].astype(str)
    if orden is not None:
        df = df.set_index("id_fruto").loc[list(orden)].reset_index()
    return df.reset_index(drop=True)


def dividir(df: pd.DataFrame):
    """(train, val). TEST se descarta aquí: ninguna función de este módulo recibe sus frutos."""
    return (df[df["subset"] == s].reset_index(drop=True) for s in ("train", "val"))


# ===================================================================================================== modelo
def spec_finalista(fin: dict, sin_miembro: str | None = None, quitar=(), disponibles=None) -> dict:
    """Votación del finalista. Cada miembro usa SUS columnas, SU conjunto de variables y SU preprocesamiento (ver mejora_modelo).
    `quitar`: columnas retiradas a todos los miembros (ablación de una dimensión); `disponibles`: columnas que existen en la
    tabla (ablación de vistas: sin pedúnculo no hay variables de pedúnculo). `cols` = unión de las columnas de los miembros."""
    quitar = set(quitar)
    miembros = []
    for m in fin["miembros"]:
        if m["modelo"] == sin_miembro:
            continue
        cols = [c for c in m.get("columnas", fin["columnas"]) if c not in quitar and (disponibles is None or c in disponibles)]
        cand = {k: (tuple(v) if k == "hidden_layer_sizes" else v) for k, v in m["params"].items()}
        miembros.append(dict(modelo=m["modelo"], cand=cand, cols=cols, conj=m.get("conjunto", fin.get("conjunto", "A")),
                             escalar=m.get("escalar", True)))
    return dict(tipo="votacion", miembros=miembros, cols=list(dict.fromkeys(c for mi in miembros for c in mi["cols"])))


def construir(spec: dict, tau, semilla: int, ctx_m: dict):
    return mf.FabricaPrimero(mm.construir_spec(spec, semilla, ctx_m["cfg_mm"], ctx_m["cfg_pipe"]), tau, "Fabrica")


def contexto_modelo() -> dict:
    cfg_mm, cfg_fe = mm.cargar_cfg_mejora(), cargar_cfg()
    return dict(cfg_mm=cfg_mm, cfg_fe=cfg_fe,
                cfg_pipe={**cfg_fe, "modelo_params": {"knn_k": cfg_mm["knn_k"], "rf_arboles": cfg_mm["rf_arboles"]}})


def metricas(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    fab = y == "Fabrica"
    out = dict(f1_macro=float(f1_score(y, p, labels=CLASES, average="macro", zero_division=0)), kappa=est.kappa_cohen(y, p),
               recall_fabrica=float((p[fab] == "Fabrica").mean()) if fab.any() else float("nan"),
               precision_fabrica=float(precision_score(y, p, labels=["Fabrica"], average="macro", zero_division=0)),
               exactitud=float((y == p).mean()))
    for c in CLASES:
        out[f"f1_{c}"] = float(f1_score(y, p, labels=[c], average="macro", zero_division=0))
    return out


# ===================================================================================================== X1 · ablación
def variantes_ablacion(fin: dict, cfg: dict, tr_cols_ok: dict) -> list:
    """Lista de variantes: cada una cambia UNA cosa respecto del finalista. `tr_cols_ok[tabla]` = columnas con datos en esa tabla.
    `cols` de cada variante = unión de las columnas que usan sus miembros (solo informativo; cada miembro filtra las suyas)."""
    a = cfg["ablacion"]
    tau = fin["tau_fabrica"]

    def var(**k):
        spec = spec_finalista(fin, k.get("sin"), k.get("quitar", ()), k.get("disponibles"))
        return {**dict(tabla="5v", sin=None, tau=tau, quitar=(), disponibles=None), **k, "cols": spec["cols"]}

    V = [var(nombre=REF, bloque="Referencia")]
    for nombre in a["vistas"]:
        V.append(var(nombre=f"Vistas: {nombre}", bloque="Vistas (E2b)", tabla=nombre, disponibles=sorted(tr_cols_ok[nombre])))
    for g in a["grupos"]:
        quitar = sorted(set(DIMENSIONES[g]) & set(fin["columnas"]))
        V.append(var(nombre=f"Sin dimensión {g}", bloque="Variables", quitar=quitar, retiradas=quitar))
    quitar_miembros = [mi["modelo"] for mi in fin["miembros"]] if a["miembros"] == "todos" else a["miembros"]
    for m in quitar_miembros:
        if any(mi["modelo"] == m for mi in fin["miembros"]):
            V.append(var(nombre=f"Ensamble sin {m.upper()}", bloque="Modelo", sin=m))
    if a.get("sin_regla_fabrica", True):
        V.append(var(nombre="Sin regla 'Fábrica primero'", bloque="Modelo", tau=None))
    return V


def _cv_variante(v: dict, tablas_tr: dict, tabla_va: pd.DataFrame, fin: dict, cfg: dict, ctx_m: dict, inferencia: dict | None):
    """CV estratificada (semillas × pliegues) sobre train + ajuste en todo train y predicción de VAL (una vez).
    Para la referencia, `inferencia` = {nombre: tabla train con menos vistas}: en cada pliegue el MISMO modelo (5 vistas) predice
    el pliegue externo con las vistas reducidas (E2 tal como lo define el plan)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr = tablas_tr[v["tabla"]]
        spec = spec_finalista(fin, v["sin"], v["quitar"], v["disponibles"])
        cols, y = spec["cols"], tr["y"].to_numpy()
        pliegues, oof = [], []
        for s in cfg["semillas"]:
            skf = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=s)
            for k, (itr, ite) in enumerate(skf.split(tr[cols], y)):
                mod = construir(spec, v["tau"], s, ctx_m).fit(tr[cols].iloc[itr], y[itr])
                p = mod.predict(tr[cols].iloc[ite])
                pliegues.append(dict(variante=v["nombre"], evaluacion="reentrenada", semilla=s, pliegue=k, n_train_fold=len(itr),
                                     n_test_fold=len(ite), **metricas(y[ite], p)))
                if v["nombre"] == REF:
                    proba = mod.predict_proba(tr[cols].iloc[ite])
                    for i, idx in enumerate(ite):
                        oof.append(dict(id_fruto=tr["id_fruto"].iat[idx], semilla=s, pliegue=k, y=y[idx], pred=p[i],
                                        **{f"p_{c}": float(proba[i, list(mod.classes_).index(c)]) for c in CLASES}))
                    for nom, t_alt in (inferencia or {}).items():
                        pa = mod.predict(t_alt[cols].iloc[ite])
                        pliegues.append(dict(variante=f"Inferencia con {nom} (modelo de 5 vistas)", evaluacion="inferencia",
                                             semilla=s, pliegue=k, n_train_fold=len(itr), n_test_fold=len(ite), **metricas(y[ite], pa)))
        mod = construir(spec, v["tau"], cfg["semillas"][0], ctx_m).fit(tr[cols], y)
        pv = mod.predict(tabla_va[v["tabla"]][cols])
    return pd.DataFrame(pliegues), pd.DataFrame(oof), dict(variante=v["nombre"], pred_val=pv.tolist())


def comparar_cv(pl: pd.DataFrame, alfa: float, metricas_cmp=("f1_macro", "recall_fabrica", "kappa")) -> pd.DataFrame:
    """Cada variante frente a la referencia, pareada por (semilla, pliegue): prueba t corregida (Nadeau-Bengio) + Holm por métrica."""
    ref = pl[pl.variante == REF].sort_values(["semilla", "pliegue"])
    filas = []
    for nom, g in pl[pl.variante != REF].groupby("variante", sort=False):
        g = g.sort_values(["semilla", "pliegue"])
        for m in metricas_cmp:
            d = g[m].to_numpy() - ref[m].to_numpy()
            okd = np.isfinite(d)
            n_tr, n_te = ref["n_train_fold"].mean(), ref["n_test_fold"].mean()
            t, p = est.t_corregida(d[okd], n_tr, n_te)
            se = float(np.sqrt((1 / okd.sum() + n_te / n_tr) * np.var(d[okd], ddof=1))) if okd.sum() > 1 else np.nan
            from scipy import stats as _st
            tq = float(_st.t.ppf(0.975, max(okd.sum() - 1, 1)))
            filas.append(dict(variante=nom, evaluacion=g["evaluacion"].iat[0], metrica=m, ref=float(ref[m].mean()), media=float(g[m].mean()),
                              std=float(g[m].std()), dif=float(np.mean(d[okd])), ic_inf=float(np.mean(d[okd]) - tq * se),
                              ic_sup=float(np.mean(d[okd]) + tq * se), pliegues_peor_pct=float(100 * np.mean(d[okd] < 0)), t=t, p=p))
    c = pd.DataFrame(filas)
    c["p_holm"] = np.nan
    for _, idx in c.groupby("metrica").groups.items():
        c.loc[idx, "p_holm"] = est.holm(c.loc[idx, "p"])
    c["veredicto"] = np.where(c.p_holm < alfa, np.where(c.dif > 0, "mejora", "empeora"), "sin evidencia")
    return c


def comparar_val(yv, preds: dict, B: int, semilla: int) -> pd.DataFrame:
    """VAL (una evaluación por variante): diferencia frente a la referencia con bootstrap pareado estratificado y McNemar exacto
    sobre (i) todos los frutos (exactitud) y (ii) solo los frutos de Fábrica (sensibilidad, como H2)."""
    yv = np.asarray(yv)
    pr = np.asarray(preds[REF])
    fab = yv == "Fabrica"
    filas = []
    for nom, p in preds.items():
        p = np.asarray(p)
        fila = dict(variante=nom, n=len(yv), **{k: v for k, v in metricas(yv, p).items() if not k.startswith("f1_") or k == "f1_macro"})
        if nom != REF:
            for m in ("f1_macro", "recall_fabrica"):
                d = est.dif_estratificada(yv, p, pr, m, B=B, semilla=semilla, clases=CLASES)
                fila.update({f"dif_{m}": d["estimado"], f"dif_{m}_ic_inf": d["ic_inf"], f"dif_{m}_ic_sup": d["ic_sup"]})
            mc = est.mcnemar(p == yv, pr == yv)
            mcf = est.mcnemar(p[fab] == "Fabrica", pr[fab] == "Fabrica")
            fila.update(mcnemar_p=mc["p"], mcnemar_fab_b=mcf["b"], mcnemar_fab_c=mcf["c"], mcnemar_fab_p=mcf["p"])
        filas.append(fila)
    return pd.DataFrame(filas)


def ablacion(tablas_tr, tablas_va, fin, cfg, ctx_m, inferencia_tr, inferencia_va, log):
    cols_ok = {k: {c for c in t.columns if t[c].notna().any()} for k, t in tablas_tr.items()}
    V = variantes_ablacion(fin, cfg, cols_ok)
    out = Parallel(n_jobs=cfg["n_jobs"])(delayed(_cv_variante)(v, tablas_tr, tablas_va, fin, cfg, ctx_m,
                                                                inferencia_tr if v["nombre"] == REF else None) for v in V)
    pl = pd.concat([o[0] for o in out], ignore_index=True)
    oof = pd.concat([o[1] for o in out], ignore_index=True)
    preds = {o[2]["variante"]: o[2]["pred_val"] for o in out}
    # E2 en VAL con el modelo congelado de 5 vistas (inferencia con menos vistas)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        congelado = construir(spec_finalista(fin), fin["tau_fabrica"], cfg["semillas"][0], ctx_m).fit(tablas_tr["5v"][fin["columnas"]],
                                                                                                       tablas_tr["5v"]["y"])
        for nom, t in inferencia_va.items():
            preds[f"Inferencia con {nom} (modelo de 5 vistas)"] = congelado.predict(t[fin["columnas"]]).tolist()
    yv = tablas_va["5v"]["y"].to_numpy()
    val = comparar_val(yv, preds, cfg["bootstrap_B"], cfg["semilla_bootstrap"])
    ic_ref = {m: est.ic_estratificado(yv, preds[REF], m, B=cfg["bootstrap_B"], semilla=cfg["semilla_bootstrap"], clases=CLASES)
              for m in ("f1_macro", "kappa", "recall_fabrica")}
    resumen = (pl.groupby(["variante", "evaluacion"], sort=False)
               .agg(**{f"cv_{m}": (m, "mean") for m in ("f1_macro", "recall_fabrica", "kappa", "precision_fabrica")},
                    cv_f1_std=("f1_macro", "std")).reset_index())
    meta_v = pd.DataFrame([dict(variante=v["nombre"], bloque=v["bloque"], n_cols=len(v["cols"]), tau=v["tau"],
                                retiradas=";".join(v.get("retiradas", []))) for v in V])
    resumen = resumen.merge(meta_v, on="variante", how="left")
    resumen["bloque"] = resumen["bloque"].fillna("Vistas (E2, inferencia)")
    log(f"     {len(V)} variantes reentrenadas + {len(inferencia_tr)} condiciones de inferencia")
    return dict(pliegues=pl, oof=oof, preds_val=preds, resumen=resumen, cmp_cv=comparar_cv(pl, cfg["alfa"]), cmp_val=val,
                ic_ref=ic_ref, modelo=congelado, variantes=V)


# ===================================================================================================== X2 · robustez
def perturbar_vistas(v: pd.DataFrame, tipo: str, valor, rng=None) -> pd.DataFrame:
    """Deterioro controlado de la tabla POR VISTA (antes de agregar). tipo: escala | luminancia | dominante_b | defecto | perder."""
    v = v.copy()
    if tipo == "escala":
        for c in PX_LONG:
            if c in v:
                v[c] = v[c] * valor
        for c in PX_AREA:
            if c in v:
                v[c] = v[c] * valor ** 2
    elif tipo == "luminancia":
        for c in ("L_media", "L_p10", "L_p90"):
            v[c] = (v[c] + valor).clip(0, 100)
    elif tipo == "dominante_b":
        v["b_media"] = v["b_media"] + valor
    elif tipo == "defecto":
        v["defecto_ratio"] = (v["defecto_ratio"] * valor).clip(0, 1)
        v["mancha_max_ratio"] = (v["mancha_max_ratio"] * valor).clip(0, 1)
        if "area_defecto_px" in v:
            v["area_defecto_px"] = v["area_defecto_px"] * valor
    elif tipo == "perder":                    # se pierden `valor` vistas al azar en cada fruto
        rng = rng or np.random.default_rng(0)
        quitar = []
        for _, g in v.groupby("id_fruto"):
            quitar.extend(rng.choice(g.index.to_numpy(), size=min(int(valor), len(g) - 1), replace=False))
        v = v.drop(index=quitar)
    else:
        raise ValueError(tipo)
    return v


def ruido_frutos(t: pd.DataFrame, cols, sd: pd.Series, sigma: float, rng) -> pd.DataFrame:
    """Ruido gaussiano de medición = sigma × desviación estándar de TRAIN de cada variable (conteos redondeados y >= 0)."""
    t = t.copy()
    for c in cols:
        t[c] = t[c] + rng.normal(0, sigma * sd[c], len(t))
        if c in CONTEOS:
            t[c] = t[c].round().clip(lower=0)
    return t


def robustez(vistas_va: pd.DataFrame, base_va: pd.DataFrame, modelo, fin: dict, sd_train: pd.Series, cfg: dict, ctx: dict,
             procesados: Path, cfg_fe: dict, log) -> dict:
    r = cfg["robustez"]
    cols, orden = fin["columnas"], base_va["id_fruto"]
    yv = base_va["y"].to_numpy()
    limpio = modelo.predict(base_va[cols])
    B, sem = cfg["bootstrap_B"], cfg["semilla_bootstrap"]

    def evaluar(tabla):
        return modelo.predict(tabla[cols])

    def tabla_de(vistas, usadas=None):
        return tabla_modelo(agregar(vistas, ctx, usadas), procesados, cfg_fe, orden)

    filas, preds_det = [], {}

    def registrar(familia, condicion, magnitud, ps):
        ms = [metricas(yv, p) for p in ps]
        flip = [float(np.mean(p != limpio)) for p in ps]
        fila = dict(familia=familia, condicion=condicion, magnitud=magnitud, repeticiones=len(ps),
                    f1_macro=np.mean([m["f1_macro"] for m in ms]), f1_macro_p05=np.quantile([m["f1_macro"] for m in ms], 0.05),
                    f1_macro_p95=np.quantile([m["f1_macro"] for m in ms], 0.95),
                    recall_fabrica=np.mean([m["recall_fabrica"] for m in ms]), kappa=np.mean([m["kappa"] for m in ms]),
                    precision_fabrica=np.mean([m["precision_fabrica"] for m in ms]), tasa_cambio=np.mean(flip))
        if len(ps) == 1:
            d = est.dif_estratificada(yv, ps[0], limpio, "f1_macro", B=B, semilla=sem, clases=CLASES)
            fila.update(dif_f1_ic_inf=d["ic_inf"], dif_f1_ic_sup=d["ic_sup"])
            preds_det[f"{familia}|{condicion}"] = list(ps[0])
        filas.append(fila)

    registrar("Referencia", "entrada limpia (5 vistas)", 0.0, [limpio])
    for nom, usadas in r["vistas_disponibles"].items():
        registrar("Vistas disponibles", nom, len(usadas), [evaluar(tabla_de(vistas_va, usadas))])
    R = r["repeticiones"]
    for k in r["vistas_aleatorias_perdidas"]:
        ps = [evaluar(tabla_de(perturbar_vistas(vistas_va, "perder", k, np.random.default_rng(sem + i)))) for i in range(R)]
        registrar("Vistas perdidas al azar", f"{k} vista(s) perdida(s) por fruto", k, ps)
    for s in r["escala"]:
        registrar("Escala de cámara", f"×{s:.2f}", s, [evaluar(tabla_de(perturbar_vistas(vistas_va, "escala", s)))])
    for d in r["luminancia"]:
        registrar("Luminancia L* (E6)", f"{d:+d}", d, [evaluar(tabla_de(perturbar_vistas(vistas_va, "luminancia", d)))])
    for d in r["dominante_b"]:
        registrar("Dominante b*", f"{d:+d}", d, [evaluar(tabla_de(perturbar_vistas(vistas_va, "dominante_b", d)))])
    for f in r["defecto_factor"]:
        registrar("Detección de defectos", f"área ×{f:.2f}", f, [evaluar(tabla_de(perturbar_vistas(vistas_va, "defecto", f)))])
    for sg in r["ruido_sigma"]:
        ps = [evaluar(ruido_frutos(base_va, cols, sd_train, sg, np.random.default_rng(sem + i))) for i in range(R)]
        registrar("Ruido de medición", f"σ = {sg:.2f}·DE", sg, ps)
    log(f"     {len(filas)} condiciones de deterioro")
    return dict(tabla=pd.DataFrame(filas), preds=preds_det)


# ===================================================================================================== X3 · estabilidad y eficiencia
def estabilidad(tr, va, fin, cfg, ctx_m) -> dict:
    cols, filas, P = fin["columnas"], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in cfg["estabilidad"]["semillas"]:
            p = construir(spec_finalista(fin), fin["tau_fabrica"], s, ctx_m).fit(tr[cols], tr["y"]).predict(va[cols])
            P.append(p)
            filas.append(dict(semilla=s, **{k: v for k, v in metricas(va["y"], p).items() if k in ("f1_macro", "kappa", "recall_fabrica",
                                                                                                  "exactitud")}))
    P = np.array(P)
    inestables = (P != P[0]).any(axis=0)
    return dict(tabla=pd.DataFrame(filas), frutos_inestables=va.loc[inestables, "id_fruto"].tolist(),
                pct_inestables=float(inestables.mean()))


def latencia(modelo, va, vistas_va, fin, ctx, cfg, extraccion_ms: pd.Series) -> dict:
    cols, rep = fin["columnas"], cfg["latencia"]["repeticiones"]
    rng = np.random.default_rng(cfg["semilla_bootstrap"])
    ids = rng.choice(va["id_fruto"].to_numpy(), size=min(rep, len(va)), replace=False)
    t_clf, t_agr = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in ids:
            g = vistas_va[vistas_va.id_fruto == i]
            t0 = time.perf_counter()
            agregar_por_fruto(g, ctx["umbral"], ctx["u"])
            t_agr.append((time.perf_counter() - t0) * 1000)
            x = va.loc[va.id_fruto == i, cols]
            t0 = time.perf_counter()
            modelo.predict(x)
            t_clf.append((time.perf_counter() - t0) * 1000)
    q = lambda a, p: float(np.percentile(a, p))
    ext = extraccion_ms.dropna().to_numpy()
    return dict(clasificacion_p50=q(t_clf, 50), clasificacion_p95=q(t_clf, 95), agregacion_p50=q(t_agr, 50), agregacion_p95=q(t_agr, 95),
                extraccion_p50=q(ext, 50), extraccion_p95=q(ext, 95), total_p50=q(ext, 50) + q(t_agr, 50) + q(t_clf, 50),
                total_p95=q(ext, 95) + q(t_agr, 95) + q(t_clf, 95), limite_ms=cfg["latencia"]["limite_ms"], n=len(ids),
                cpu=platform.processor() or platform.machine())


# ===================================================================================================== X4 · errores y slicing
def tipo_error(y: str, p: str) -> str:
    if y == p:
        return "acierto"
    if p == "Fabrica":
        return "falso Fábrica (fruta comercial a industria)"
    if y == "Fabrica":
        return "Fábrica omitida (fruta de descarte como comercial)"
    d = abs(ORDEN_CALIBRE.index(y) - ORDEN_CALIBRE.index(p))
    return "calibre adyacente" if d == 1 else "calibre no adyacente"


def consenso_oof(oof: pd.DataFrame) -> pd.DataFrame:
    """Una fila por fruto de train: predicción mayoritaria entre semillas, tasa de error entre semillas y probabilidades medias."""
    pc = [f"p_{c}" for c in CLASES]
    g = oof.groupby("id_fruto")
    t = g[pc].mean()
    t["y"] = g["y"].first()
    t["pred"] = g["pred"].agg(lambda s: s.value_counts().index[0])
    t["tasa_error_semillas"] = g.apply(lambda d: float((d["pred"] != d["y"]).mean()), include_groups=False)
    t["confianza"] = t[pc].max(axis=1)
    t["p_real"] = [t.loc[i, f"p_{y}"] for i, y in zip(t.index, t["y"])]
    return t.reset_index()


def anotar(t: pd.DataFrame, base: pd.DataFrame, vistas: pd.DataFrame, umbral: float, tol_mm: float) -> pd.DataFrame:
    """Agrega metadatos para segmentar: sesión, panel, calibre fronterizo, defecto visible en 0°, calidad de imagen."""
    meta = base[["id_fruto", "sesion", "lote", "color_panel", "severidad_defecto_panel", "calibre_mm_ref", "n_vistas_defecto",
                 "defecto_max", "nitidez", "brillo_fondo", "diam_ecu_px", "L_media", "b_media", "mancha_max"]]
    t = t.merge(meta, on="id_fruto", how="left")
    v0 = vistas[vistas.vista == "0"].set_index("id_fruto")["defecto_ratio"]
    vp = vistas[vistas.vista == "pedunculo"].set_index("id_fruto")["defecto_ratio"]
    t["defecto_en_0"] = t["id_fruto"].map(v0).fillna(0) >= umbral
    t["defecto_en_pedunculo"] = t["id_fruto"].map(vp).fillna(0) >= umbral
    t["dist_corte_mm"] = t["calibre_mm_ref"].apply(lambda d: min(abs(d - c) for c in CORTES_MM))
    t["fronterizo"] = t["dist_corte_mm"] < tol_mm
    t["tipo_error"] = [tipo_error(a, b) for a, b in zip(t["y"], t["pred"])]
    t["error"] = t["y"] != t["pred"]
    return t


def _terciles(s: pd.Series, nombre: str, q=None):
    q = s.quantile([1 / 3, 2 / 3]).to_numpy() if q is None else q
    return {f"{nombre}: bajo (≤ {q[0]:.0f})": s <= q[0], f"{nombre}: medio": (s > q[0]) & (s <= q[1]),
            f"{nombre}: alto (> {q[1]:.0f})": s > q[1]}


def cortes_terciles(t: pd.DataFrame) -> dict:
    return {c: t[c].quantile([1 / 3, 2 / 3]).to_numpy() for c in ("nitidez", "brillo_fondo")}


def segmentos(t: pd.DataFrame, bins_conf, q: dict | None = None) -> list:
    """(grupo, nombre, máscara) de cada segmento sobre la tabla anotada `t`. `q`: cortes de terciles (los de train se aplican a val)."""
    q = q or cortes_terciles(t)
    S = []
    for c in CLASES:
        S.append(("Categoría real", c, t["y"] == c))
    for s in sorted(t["sesion"].dropna().unique()):
        S.append(("Sesión de captura", s, t["sesion"] == s))
    for c in ("verde", "verde_amarillo", "amarillo"):
        S.append(("Color (panel)", c, t["color_panel"] == c))
    for lo, hi, nom in ((-0.01, 0.0, "0"), (0.0, 0.25, "0,25"), (0.25, 0.5, "0,50"), (0.5, 1.0, "≥ 0,75")):
        S.append(("Severidad (panel)", nom, (t["severidad_defecto_panel"] > lo) & (t["severidad_defecto_panel"] <= hi)))
    nv = t["n_vistas_defecto"]
    for nom, m in (("0", nv == 0), ("1", nv == 1), ("2-3", nv.between(2, 3)), ("4-5", nv >= 4)):
        S.append(("Vistas con defecto (detector)", nom, m))
    hay = t["n_vistas_defecto"] > 0
    S.append(("Defecto detectado", "visible en 0°", hay & t["defecto_en_0"]))
    S.append(("Defecto detectado", "no visible en 0° (otra vista)", hay & ~t["defecto_en_0"]))
    S.append(("Calibre de referencia", "fronterizo (< 0,5 mm de un corte)", t["fronterizo"]))
    S.append(("Calibre de referencia", "no fronterizo", ~t["fronterizo"]))
    for nom, m in _terciles(t["nitidez"], "Nitidez", q["nitidez"]).items():
        S.append(("Calidad de imagen", nom, m))
    for nom, m in _terciles(t["brillo_fondo"], "Brillo de fondo", q["brillo_fondo"]).items():
        S.append(("Calidad de imagen", nom, m))
    for lo, hi in zip(bins_conf[:-1], bins_conf[1:]):
        S.append(("Confianza del modelo", f"[{lo:.1f}; {min(hi, 1):.1f}{']' if hi > 1 else ')'}", (t["confianza"] >= lo) & (t["confianza"] < hi)))
    # dentro de Fábrica: por qué es Fábrica y qué ve el detector
    f = t["y"] == "Fabrica"
    S.append(("Fábrica: motivo (panel)", "color amarillo / verde-amarillo", f & (t["color_panel"] != "verde")))
    S.append(("Fábrica: motivo (panel)", "verde (decide el defecto)", f & (t["color_panel"] == "verde")))
    S.append(("Fábrica: detector", "sin defecto detectado (0 vistas)", f & (nv == 0)))
    S.append(("Fábrica: detector", "verde y sin defecto detectado", f & (nv == 0) & (t["color_panel"] == "verde")))
    S.append(("Fábrica: detector", "defecto en 1-3 vistas", f & nv.between(1, 3)))
    S.append(("Fábrica: detector", "defecto en 4-5 vistas", f & (nv >= 4)))
    S.append(("Fábrica: detector", "defecto no visible en 0°", f & hay & ~t["defecto_en_0"]))
    S.append(("Fábrica: severidad (panel)", "0,25-0,50", f & (t["severidad_defecto_panel"] <= 0.5)))
    S.append(("Fábrica: severidad (panel)", "≥ 0,75", f & (t["severidad_defecto_panel"] > 0.5)))
    return S


def tabla_slicing(t_oof: pd.DataFrame, t_val: pd.DataFrame, cfg_e: dict) -> pd.DataFrame:
    """Exactitud por segmento (train fuera de pliegue y validación) con IC de Wilson, cuota del error total y 'lift' del error."""
    filas = []
    tot_err_o, acc_o = int(t_oof["error"].sum()), float(1 - t_oof["error"].mean())
    q = cortes_terciles(t_oof)
    seg_o, seg_v = segmentos(t_oof, cfg_e["confianza_bins"], q), segmentos(t_val, cfg_e["confianza_bins"], q)
    for (g, nom, m), (_, _, mv) in zip(seg_o, seg_v):
        n, e = int(m.sum()), int(t_oof.loc[m, "error"].sum())
        lo, hi = est.wilson(n - e, n) if n else (np.nan, np.nan)
        nv, ev = int(mv.sum()), int(t_val.loc[mv, "error"].sum())
        filas.append(dict(grupo=g, segmento=nom, n=n, errores=e, exactitud=(n - e) / n if n else np.nan, ic_inf=lo, ic_sup=hi,
                          cuota_error=e / tot_err_o if tot_err_o else np.nan,
                          lift_error=((e / n) / (1 - acc_o)) if n and acc_o < 1 else np.nan,
                          tasa_error_semillas=float(t_oof.loc[m, "tasa_error_semillas"].mean()) if n else np.nan,
                          val_n=nv, val_errores=ev, val_exactitud=(nv - ev) / nv if nv else np.nan))
    d = pd.DataFrame(filas)
    d["concentra_error"] = (d["n"] >= cfg_e["min_n_segmento"]) & (d["ic_sup"] < acc_o)
    return d


def perfil_errores(t: pd.DataFrame, base: pd.DataFrame, cols, top: int = 5) -> pd.DataFrame:
    """Dentro de cada categoría real con >= 3 errores: diferencia estandarizada (errores - aciertos) / DE de la clase en cada variable."""
    x = t[["id_fruto", "y", "error"]].merge(base[["id_fruto"] + list(cols)], on="id_fruto")
    filas = []
    for c, g in x.groupby("y"):
        if g["error"].sum() < 3:
            continue
        sd = g[cols].std().replace(0, np.nan)
        dz = (g.loc[g.error, cols].mean() - g.loc[~g.error, cols].mean()) / sd
        for var, val in dz.abs().sort_values(ascending=False).head(top).items():
            filas.append(dict(categoria=c, errores=int(g["error"].sum()), n=len(g), variable=var, d_estandarizada=float(dz[var]),
                              media_errores=float(g.loc[g.error, var].mean()), media_aciertos=float(g.loc[~g.error, var].mean())))
    return pd.DataFrame(filas)


def prediccion_selectiva(t: pd.DataFrame, coberturas) -> pd.DataFrame:
    """Se derivan a revisión manual los frutos de menor confianza: exactitud y F1 macro de los que el sistema sí clasifica."""
    t = t.sort_values("confianza", ascending=False)
    filas = []
    for c in coberturas:
        k = int(round(c * len(t)))
        s = t.head(k)
        m = metricas(s["y"], s["pred"])
        filas.append(dict(cobertura=c, clasificados=k, a_revision=len(t) - k, umbral_confianza=float(s["confianza"].min()),
                          exactitud=m["exactitud"], f1_macro=m["f1_macro"], recall_fabrica=m["recall_fabrica"],
                          errores_evitados=int(t["error"].sum() - s["error"].sum())))
    return pd.DataFrame(filas)


def errores_y_slicing(abl: dict, tr: pd.DataFrame, va: pd.DataFrame, vistas: pd.DataFrame, fin: dict, cfg: dict, ctx: dict, log) -> dict:
    ce = cfg["errores"]
    t_oof = anotar(consenso_oof(abl["oof"]), tr, vistas, ctx["umbral"], ce["tolerancia_frontera_mm"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proba = abl["modelo"].predict_proba(va[fin["columnas"]])
    clases_m = list(abl["modelo"].classes_)
    tv = pd.DataFrame({f"p_{c}": proba[:, clases_m.index(c)] for c in CLASES})
    tv.insert(0, "id_fruto", va["id_fruto"].to_numpy())
    tv["y"], tv["pred"] = va["y"].to_numpy(), np.asarray(abl["preds_val"][REF])
    tv["tasa_error_semillas"] = (tv["y"] != tv["pred"]).astype(float)
    tv["confianza"] = tv[[f"p_{c}" for c in CLASES]].max(axis=1)
    tv["p_real"] = [tv.loc[i, f"p_{y}"] for i, y in zip(tv.index, tv["y"])]
    t_val = anotar(tv, va, vistas, ctx["umbral"], ce["tolerancia_frontera_mm"])
    sl = tabla_slicing(t_oof, t_val, ce)
    tipos = pd.concat([t_oof.assign(conjunto="train (fuera de pliegue)"), t_val.assign(conjunto="validación")])
    tipos = tipos[tipos.error].groupby(["conjunto", "tipo_error"]).size().rename("n").reset_index()
    casos = pd.concat([t_oof.assign(conjunto="train-oof"), t_val.assign(conjunto="val")])
    casos = casos[casos.error].sort_values(["confianza"], ascending=False).head(ce["top_casos"])
    casos["imagenes"] = casos["id_fruto"].map(lambda i: f"data/raw/imagenes/*_{i}_{{0,90,180,270,pedunculo}}.jpg")
    perfil = perfil_errores(t_oof, tr, fin["columnas"])
    sel = pd.concat([prediccion_selectiva(t_oof, ce["cobertura"]).assign(conjunto="train (fuera de pliegue)"),
                     prediccion_selectiva(t_val, ce["cobertura"]).assign(conjunto="validación")])
    cm_oof = confusion_matrix(t_oof["y"], t_oof["pred"], labels=CLASES).tolist()
    cm_val = confusion_matrix(t_val["y"], t_val["pred"], labels=CLASES).tolist()
    log(f"     errores fuera de pliegue: {int(t_oof.error.sum())}/{len(t_oof)} | validación: {int(t_val.error.sum())}/{len(t_val)}")
    return dict(t_oof=t_oof, t_val=t_val, slicing=sl, tipos=tipos, casos=casos, perfil=perfil, selectiva=sel, cm_oof=cm_oof, cm_val=cm_val)


# ===================================================================================================== orquestación
def ejecutar(procesados: Path = ROOT / "data" / "processed", cfg: dict | None = None, verbose: bool = True) -> dict:
    cfg = dict(cfg or cargar_cfg_validacion())
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    t00 = time.perf_counter()
    fin, ctx, ctx_m = cargar_finalista(), contexto_agregacion(), contexto_modelo()
    cfg_fe = ctx_m["cfg_fe"]
    orden = fx.cargar_datos(procesados, cfg_fe)["id_fruto"]           # mismo orden de filas que el sprint anterior (mismos pliegues)
    vistas = cargar_vistas(procesados)
    vistas = vistas[vistas.id_fruto.isin(set(orden))]
    log(f"Finalista {fin['nombre']} (huella {fin['huella']}): {fin['tipo']} | τ = {fin['tau_fabrica']}")

    log("[datos] agregación por fruto con cada subconjunto de vistas ...")
    tablas = {"5v": tabla_modelo(agregar(vistas, ctx), procesados, cfg_fe, orden)}
    conjuntos_vistas = {**cfg["ablacion"]["vistas"], **cfg["robustez"]["vistas_disponibles"]}
    for nom, usadas in conjuntos_vistas.items():
        tablas[nom] = tabla_modelo(agregar(vistas, ctx, usadas), procesados, cfg_fe, orden)
    tr_t, va_t = {}, {}
    for k, t in tablas.items():
        tr_t[k], va_t[k] = dividir(t)
    n_test = int((tablas["5v"]["subset"] == "test").sum())
    tr, va = tr_t["5v"], va_t["5v"]
    log(f"     train/val/test = {len(tr)}/{len(va)}/{n_test} (TEST no se usa)")

    log("[X1] ablación de componentes (reentrenamiento, CV 5 × semillas) ...")
    inf = cfg["robustez"]["vistas_disponibles"]
    abl = ablacion(tr_t, va_t, fin, cfg, ctx_m, {k: tr_t[k] for k in inf}, {k: va_t[k] for k in inf}, log)
    log(f"     listo ({time.perf_counter() - t00:.0f}s)")

    log("[X2] robustez: deterioro controlado de VALIDACIÓN con el modelo congelado ...")
    sd_train = tr[fin["columnas"]].std()
    rob = robustez(vistas[vistas.id_fruto.isin(set(va.id_fruto))], va, abl["modelo"], fin, sd_train, cfg, ctx, procesados, cfg_fe, log)
    log(f"     listo ({time.perf_counter() - t00:.0f}s)")

    log("[X3] estabilidad entre semillas y latencia ...")
    estab = estabilidad(tr, va, fin, cfg, ctx_m)
    lat = latencia(abl["modelo"], va, vistas[vistas.id_fruto.isin(set(va.id_fruto))], fin, ctx, cfg,
                   tablas["5v"].loc[tablas["5v"].subset != "test", "t_extraccion_ms"])
    log(f"     F1 macro val entre semillas: {estab['tabla'].f1_macro.mean():.3f} ± {estab['tabla'].f1_macro.std():.3f}")

    log("[X4] análisis de errores y slicing ...")
    err = errores_y_slicing(abl, tr, va, vistas, fin, cfg, ctx, log)
    log(f"Terminado en {time.perf_counter() - t00:.0f}s")
    return dict(cfg=cfg, finalista=fin, n=dict(train=len(tr), val=len(va), test=n_test), ablacion=abl, robustez=rob,
                estabilidad=estab, latencia=lat, errores=err, huella_particion=huella_particion(fx.cargar_particion(procesados)),
                segundos=time.perf_counter() - t00)


# ===================================================================================================== informe de texto
def _fmt_ic(e, lo, hi):
    return f"{e:.3f} [{lo:.3f}; {hi:.3f}]"


def texto(r: dict, run_id: str) -> str:
    a, rb, es, la, er = r["ablacion"], r["robustez"]["tabla"], r["estabilidad"], r["latencia"], r["errores"]
    cv = a["cmp_cv"].pivot_table(index="variante", columns="metrica", values=["dif", "p_holm"], sort=False)
    res = a["resumen"].set_index("variante")
    vl = a["cmp_val"].set_index("variante")
    L = [f"VALIDACIÓN EXPERIMENTAL DEL MODELO CONGELADO - corrida {run_id}",
         f"Referencia: {r['finalista']['nombre']} (huella {r['finalista']['huella']}) | partición {r['huella_particion']} | "
         f"train/val/test = {r['n']['train']}/{r['n']['val']}/{r['n']['test']} (TEST no se usa)", "",
         "== X1 · ABLACIÓN DE COMPONENTES (CV 5 pliegues × %d semillas sobre train; Δ = variante - referencia; Holm por métrica) ==" % len(r["cfg"]["semillas"])]
    filas = []
    for v in res.index:
        f = dict(variante=v, bloque=res.loc[v, "bloque"], cv_f1=res.loc[v, "cv_f1_macro"], cv_rec_fab=res.loc[v, "cv_recall_fabrica"])
        if v != REF:
            f.update(dF1=cv.loc[v, ("dif", "f1_macro")], pF1_holm=cv.loc[v, ("p_holm", "f1_macro")],
                     dRecFab=cv.loc[v, ("dif", "recall_fabrica")], pRec_holm=cv.loc[v, ("p_holm", "recall_fabrica")])
        if v in vl.index:
            f.update(val_f1=vl.loc[v, "f1_macro"], val_rec_fab=vl.loc[v, "recall_fabrica"])
        filas.append(f)
    L.append(pd.DataFrame(filas).round(3).to_string(index=False))
    ic = a["ic_ref"]
    L += [f"Referencia en VAL: F1 macro {_fmt_ic(ic['f1_macro']['estimado'], ic['f1_macro']['ic_inf'], ic['f1_macro']['ic_sup'])}; "
          f"recall Fábrica {_fmt_ic(ic['recall_fabrica']['estimado'], ic['recall_fabrica']['ic_inf'], ic['recall_fabrica']['ic_sup'])}", "",
          "VAL: diferencias frente a la referencia (bootstrap pareado estratificado B = %d; McNemar exacto en frutos de Fábrica)" % r["cfg"]["bootstrap_B"],
          a["cmp_val"].drop(columns=["n"]).round(3).to_string(index=False), "",
          "== X2 · ROBUSTEZ (modelo congelado; entradas de VALIDACIÓN deterioradas) ==",
          rb.drop(columns=["repeticiones"]).round(3).to_string(index=False), "",
          "== X3 · ESTABILIDAD Y EFICIENCIA ==",
          f"F1 macro en VAL con {len(es['tabla'])} semillas: {es['tabla'].f1_macro.mean():.3f} ± {es['tabla'].f1_macro.std():.3f} "
          f"(mín {es['tabla'].f1_macro.min():.3f}, máx {es['tabla'].f1_macro.max():.3f}); recall Fábrica {es['tabla'].recall_fabrica.mean():.3f} ± "
          f"{es['tabla'].recall_fabrica.std():.3f}; frutos de VAL cuya categoría cambia con la semilla: {100 * es['pct_inestables']:.1f} %",
          f"Latencia por fruto (ms): extracción p50 {la['extraccion_p50']:.0f} / p95 {la['extraccion_p95']:.0f} (registrada al extraer); "
          f"agregación p50 {la['agregacion_p50']:.1f}; clasificación p50 {la['clasificacion_p50']:.1f} / p95 {la['clasificacion_p95']:.1f} "
          f"-> total p50 {la['total_p50']:.0f} / p95 {la['total_p95']:.0f} (límite del plan: {la['limite_ms']} ms)", "",
          "== X4 · ANÁLISIS DE ERRORES Y SLICING ==",
          f"Errores: train fuera de pliegue {int(er['t_oof'].error.sum())}/{len(er['t_oof'])}; validación {int(er['t_val'].error.sum())}/{len(er['t_val'])}",
          er["tipos"].to_string(index=False), "", "Segmentos (exactitud con IC de Wilson; * = concentra el error):",
          er["slicing"].assign(m=np.where(er["slicing"].concentra_error, "*", ""))[
              ["grupo", "segmento", "n", "errores", "exactitud", "ic_inf", "ic_sup", "cuota_error", "lift_error", "val_n", "val_exactitud", "m"]]
          .round(3).to_string(index=False), "", "Perfil de los errores (diferencia estandarizada errores - aciertos dentro de la categoría):",
          er["perfil"].round(3).to_string(index=False) if len(er["perfil"]) else "(ninguna categoría con >= 3 errores)", "",
          "Predicción selectiva (revisión manual de los de menor confianza):", er["selectiva"].round(3).to_string(index=False), "",
          "LÍMITE: la categoría coincide con la sesión de captura (V de Cramér = 1,00) y las perturbaciones son sintéticas (actúan sobre los",
          "atributos, no sobre los píxeles). Estas cifras describen el modelo clásico congelado; no sustituyen la validación externa con la",
          "muestra diversificada (sección 4.4) ni la prueba confirmatoria del sistema híbrido."]
    return "\n".join(L)


def registrar(r: dict, figuras: bool = True) -> Path:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    d = LOGS / "validacion_runs" / run_id
    d.mkdir(parents=True, exist_ok=True)
    a, er = r["ablacion"], r["errores"]
    meta = dict(run_id=run_id, python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
                segundos=round(r["segundos"], 1), huella_finalista=r["finalista"]["huella"], huella_particion=r["huella_particion"], **r["n"])
    (d / "config.json").write_text(json.dumps(dict(meta=meta, cfg=r["cfg"]), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    a["pliegues"].to_csv(d / "x1_ablacion_pliegues.csv", index=False)
    a["resumen"].to_csv(d / "x1_ablacion_resumen.csv", index=False)
    a["cmp_cv"].to_csv(d / "x1_comparacion_cv.csv", index=False)
    a["cmp_val"].to_csv(d / "x1_comparacion_val.csv", index=False)
    a["oof"].to_csv(d / "x1_oof_referencia.csv", index=False)
    (d / "x1_ic_referencia_val.json").write_text(json.dumps({m: {k: v for k, v in i.items() if k != "reps"} for m, i in a["ic_ref"].items()},
                                                            indent=2), encoding="utf-8")
    r["robustez"]["tabla"].to_csv(d / "x2_robustez.csv", index=False)
    r["estabilidad"]["tabla"].to_csv(d / "x3_estabilidad_semillas.csv", index=False)
    (d / "x3_latencia.json").write_text(json.dumps(r["latencia"], indent=2), encoding="utf-8")
    er["slicing"].to_csv(d / "x4_slicing.csv", index=False)
    er["tipos"].to_csv(d / "x4_tipos_error.csv", index=False)
    er["casos"].to_csv(d / "x4_casos_fallidos.csv", index=False)
    er["perfil"].to_csv(d / "x4_perfil_errores.csv", index=False)
    er["selectiva"].to_csv(d / "x4_prediccion_selectiva.csv", index=False)
    er["t_oof"].to_csv(d / "x4_predicciones_train_oof.csv", index=False)
    er["t_val"].to_csv(d / "x4_predicciones_val.csv", index=False)
    (d / "x4_matrices_confusion.json").write_text(json.dumps(dict(clases=CLASES, train_oof=er["cm_oof"], val=er["cm_val"]), indent=2),
                                                  encoding="utf-8")
    t = texto(r, run_id)
    (d / "resumen.txt").write_text(t, encoding="utf-8")
    (LOGS / "metrics_validacion.txt").write_text(t, encoding="utf-8")
    if figuras:
        from src import validacion_experimental_figuras as sf
        sf.generar(d, FIGS)
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--procesados", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--sin-figuras", action="store_true")
    a = ap.parse_args()
    cfg = cargar_cfg_validacion()
    if a.rapido:
        cfg.update(semillas=cfg["semillas"][:1], bootstrap_B=300)
        cfg["robustez"] = dict(cfg["robustez"], repeticiones=4)
        cfg["estabilidad"] = dict(semillas=cfg["estabilidad"]["semillas"][:3])
    from src import validacion_experimental as ve       # los procesos hijos importan desde el módulo
    res = ve.ejecutar(a.procesados, cfg)
    carpeta = ve.registrar(res, figuras=not a.sin_figuras)
    print(f"Registro guardado en {carpeta}")
    print((LOGS / "metrics_validacion.txt").read_text(encoding="utf-8"))
