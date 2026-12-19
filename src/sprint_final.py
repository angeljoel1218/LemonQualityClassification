"""
sprint_final.py
---------------
SPRINT FINAL · S7 — últimas mejoras del modelo de IA (cierre del último sprint de PI2).

Parte de las "ideas de mejora" de `docs/validacion_experimental.md` (sección 6) que se pueden ejecutar con los datos actuales, sin GPU
ni imágenes nuevas, y las somete al mismo protocolo del Sprint 4 (mismos frutos, pliegues, métricas; VAL como control; TEST intacto):

    M1  VALIDEZ DE LOS ATRIBUTOS MEDIDOS     calibre (px frente a vernier), escala por sesión frente a `calibracion_sesiones.csv`,
                                             consistencia etiqueta-calibre, defecto medido frente al panel, color medido frente al
                                             panel y desempeño de la regla jerárquica con los umbrales congelados del piloto
    M2  CANDIDATOS DE MEJORA + ROBUSTEZ      cada candidato cambia UNA cosa del finalista S6 y se reentrena con los mismos pliegues
                                             (CV 5 × 3, prueba t corregida + Holm); VAL una vez; robustez del modelo congelado
    M3  REGLA DE ADOPCIÓN PREREGISTRADA      no inferioridad en F1 macro + mejora en seguridad (recall de Fábrica o robustez)
    M4  REVISIÓN MANUAL CONFORMAL            conjuntos de predicción por clase (Mondrian) calibrados con predicciones fuera de pliegue
                                             de train; se comparan en VAL con el umbral de confianza del Sprint 4

Salidas: logs/sprint_final_runs/<corrida>/ + logs/metrics_sprint_final.txt + configs/salvaguarda_revision.json
         (+ configs/finalista_clasico_s7.json si se adopta un candidato) + informe/figuras/fig_s7_*.png

Uso:
    python src/sprint_final.py
    python src/sprint_final.py --rapido          (1 semilla, 3 repeticiones, B = 300: solo para comprobar que corre)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import estadistica as est  # noqa: E402
from src import regla_comercial as rc  # noqa: E402
from src import validacion_experimental as ve  # noqa: E402
from src.particion import huella_particion  # noqa: E402

LOGS = ROOT / "logs"
FIGS = ROOT / "informe" / "figuras"
CLASES = ve.CLASES
REF = ve.REF                       # "Finalista S6 (referencia)"
RUTA_SALVAGUARDA = ROOT / "configs" / "salvaguarda_revision.json"
RUTA_FINALISTA_S7 = ROOT / "configs" / "finalista_clasico_s7.json"


def cargar_cfg_sprint(ruta: Path = ROOT / "configs" / "sprint_final.yaml") -> dict:
    with open(ruta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ===================================================================================================== M1 · validez de atributos
def _auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    ok = np.isfinite(s)
    return float(roc_auc_score(y[ok], s[ok])) if ok.any() and 0 < y[ok].sum() < ok.sum() else float("nan")


def _rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or np.ptp(a[ok]) < 1e-9 or np.ptp(b[ok]) < 1e-9:
        return float("nan")
    return float(spearmanr(a[ok], b[ok])[0])


def auditar_calibre(t: pd.DataFrame, calib: pd.DataFrame | None) -> dict:
    """Referencia de calibre (vernier) frente a la medición en píxeles. Si `calibre_mm_ref` se midió fruto a fruto, dentro de cada
    categoría debe variar y correlacionar con el diámetro en px (la escala es fija dentro de una sesión)."""
    filas = []
    for c in CLASES:
        g = t[t["y"] == c]
        if g.empty:
            continue
        ref = g["calibre_mm_ref"]
        esperado = rc.categoria_por_calibre_vec(ref.to_numpy(float))
        filas.append(dict(categoria=c, n=len(g), media_mm=float(ref.mean()), de_mm=float(ref.std()), min_mm=float(ref.min()),
                          max_mm=float(ref.max()), valores_distintos=int(ref.nunique()),
                          pct_valor_modal=float(100 * ref.value_counts(normalize=True).iloc[0]),
                          inconsistentes=(int(np.sum(esperado != c)) if c != "Fabrica" else np.nan),
                          rho_ref_vs_px=_rho(ref, g["diam_ecu_px"])))
    cat = pd.DataFrame(filas)
    # escala implícita por sesión: mm del vernier / px de la máscara (mediana) frente al archivo de calibración
    t = t.assign(escala_implicita=t["calibre_mm_ref"] / t["diam_ecu_px"])
    ses = (t.groupby(["lote", "fecha"]).agg(n=("id_fruto", "size"), categorias=("y", lambda s: ", ".join(sorted(s.unique()))),
                                             escala_implicita_mediana=("escala_implicita", "median"),
                                             escala_implicita_iqr=("escala_implicita", lambda s: float(s.quantile(.75) - s.quantile(.25))))
           .reset_index())
    ses["fecha"] = ses["fecha"].astype(str)
    if calib is not None and len(calib):
        cal = calib.assign(fecha=calib["fecha"].astype(str))[["lote", "fecha", "mm_por_px"]]
        ses = ses.merge(cal, on=["lote", "fecha"], how="left")
        sobran = cal.merge(ses[["lote", "fecha"]], on=["lote", "fecha"], how="left", indicator=True)
        sobran = sobran[sobran["_merge"] == "left_only"].drop(columns="_merge")
    else:
        ses["mm_por_px"], sobran = np.nan, pd.DataFrame(columns=["lote", "fecha", "mm_por_px"])
    ses["calibracion"] = np.where(ses["mm_por_px"].notna(), "coincide", "sin calibración para esta sesión")
    rho_global = _rho(t["calibre_mm_ref"], t["diam_ecu_px"])
    return dict(por_categoria=cat, por_sesion=ses, calibracion_huerfana=sobran, rho_global=rho_global)


def auditar_defecto_color(t: pd.DataFrame, u: rc.UmbralesRegla) -> dict:
    """Defecto medido (área y severidad S) frente a la severidad del panel; color medido (P_am) frente al color del panel;
    y desempeño de los pasos 1-2 de la regla jerárquica (Fábrica por defecto o por sobremadurez) con los umbrales del piloto."""
    fab = t["y"] == "Fabrica"
    no_verde = t["color_panel"].astype(str) != "verde"
    indic = dict(
        rho_defecto_vs_panel=_rho(t["defecto_max"], t["severidad_defecto_panel"]),
        rho_defecto_vs_panel_fabrica=_rho(t.loc[fab, "defecto_max"], t.loc[fab, "severidad_defecto_panel"]),
        auc_defecto_fabrica=_auc(fab, t["defecto_max"]),
        auc_pam_color_panel=_auc(no_verde, t["p_amarillo"]),
        auc_pam_fabrica=_auc(fab, t["p_amarillo"]),
        auc_bmedia_color_panel=_auc(no_verde, t["b_media"]),
    )
    gate_def = np.nan_to_num(t["severidad_max"].to_numpy(float), nan=-1) >= u.theta_def
    gate_col = np.nan_to_num(t["p_amarillo"].to_numpy(float), nan=-1) >= u.p_am
    filas = []
    for c in CLASES:
        m = (t["y"] == c).to_numpy()
        filas.append(dict(categoria=c, n=int(m.sum()), defecto_medio=float(t.loc[m, "defecto_max"].mean()),
                          severidad_panel_media=float(t.loc[m, "severidad_defecto_panel"].mean()),
                          pct_compuerta_defecto=float(100 * gate_def[m].mean()), pct_compuerta_color=float(100 * gate_col[m].mean()),
                          pct_regla_fabrica=float(100 * (gate_def | gate_col)[m].mean())))
    regla = pd.DataFrame(filas)
    g = gate_def | gate_col
    indic.update(regla_recall_fabrica=float(g[fab.to_numpy()].mean()), regla_falso_fabrica=float(g[~fab.to_numpy()].mean()),
                 theta_def=u.theta_def, p_am=u.p_am)
    return dict(indicadores=indic, por_categoria=regla)


def hallazgos_auditoria(cal: dict, dc: dict) -> list:
    """Veredictos legibles (bloqueantes o no) para el informe."""
    H = []
    c = cal["por_categoria"].set_index("categoria")
    comerciales = [k for k in ("Extra", "Primera", "Segunda") if k in c.index]
    if comerciales:
        de = c.loc[comerciales, "de_mm"]
        modal = c.loc[comerciales, "pct_valor_modal"]
        if (de < 0.35).all():
            H.append(("BLOQUEA H1", f"calibre_mm_ref casi constante dentro de {', '.join(comerciales)} (DE {de.min():.2f}–{de.max():.2f} mm; "
                                   f"{modal.min():.0f}–{modal.max():.0f} % de los frutos en el valor modal): no parece medido fruto a fruto"))
    rho = c["rho_ref_vs_px"].drop(index="Fabrica", errors="ignore")
    if rho.abs().max() < 0.3:
        H.append(("BLOQUEA H1", f"dentro de cada categoría comercial el calibre de referencia no correlaciona con el diámetro en px "
                                f"(ρ de Spearman entre {rho.min():+.2f} y {rho.max():+.2f}; global {cal['rho_global']:+.2f})"))
    inc = c["inconsistentes"].dropna()
    if inc.sum() > 0:
        H.append(("REVISAR", f"{int(inc.sum())} frutos con calibre de referencia fuera del intervalo de su propia categoría ("
                             + ", ".join(f"{k}: {int(v)}" for k, v in inc.items() if v > 0) + ")"))
    s = cal["por_sesion"]
    sin = s[s["calibracion"] != "coincide"]
    if len(sin):
        H.append(("BLOQUEA H1", f"{len(sin)} de {len(s)} sesiones sin escala px→mm en calibracion_sesiones.csv ("
                                + ", ".join(f"{a}·{b}" for a, b in zip(sin.lote, sin.fecha)) + ")"))
    if len(cal["calibracion_huerfana"]):
        h = cal["calibracion_huerfana"]
        H.append(("REVISAR", "calibracion_sesiones.csv tiene filas que no corresponden a ninguna sesión de las etiquetas ("
                             + ", ".join(f"{a}·{b}" for a, b in zip(h.lote, h.fecha)) + "): fechas probablemente desplazadas"))
    esc = s["escala_implicita_mediana"]
    if esc.max() / esc.min() > 1.15:
        H.append(("REVISAR", f"la escala implícita (vernier / px) varía {esc.min():.4f}–{esc.max():.4f} mm/px entre sesiones: la distancia "
                             "de cámara no fue constante; las variables en px codifican la sesión"))
    i = dc["indicadores"]
    if not (i["rho_defecto_vs_panel_fabrica"] > 0.3):
        H.append(("LIMITA H3", f"el defecto medido por la segmentación clásica no sigue a la severidad del panel dentro de Fábrica "
                               f"(ρ = {i['rho_defecto_vs_panel_fabrica']:+.2f}; AUC para Fábrica = {i['auc_defecto_fabrica']:.2f})"))
    r = dc["por_categoria"].set_index("categoria")
    peor = r.drop(index="Fabrica")["pct_compuerta_defecto"].idxmax()
    if r.loc[peor, "pct_compuerta_defecto"] > 15:
        H.append(("LIMITA H3", f"la compuerta de defecto de la regla (S ≥ {i['theta_def']}) marca como Fábrica al "
                               f"{r.loc[peor, 'pct_compuerta_defecto']:.0f} % de {peor}: el detector clásico confunde la superficie de esa "
                               "sesión con daño"))
    H.append(("VÁLIDO" if i["auc_pam_color_panel"] >= 0.85 else "REVISAR",
              f"P_am discrimina el color del panel (AUC = {i['auc_pam_color_panel']:.2f}; con b* medio: {i['auc_bmedia_color_panel']:.2f})"))
    return H


# ===================================================================================================== M2 · candidatos
class CompuertaRegla(ClassifierMixin, BaseEstimator):
    """Pasos 1-2 de la regla jerárquica (Fábrica si S >= θ_def o P_am >= p_am, umbrales CONGELADOS del piloto) delante de un
    clasificador: el clasificador solo decide los frutos que la regla no envía a Fábrica."""

    def __init__(self, base, theta_def=2, p_am=0.30, positivo="Fabrica"):
        self.base, self.theta_def, self.p_am, self.positivo = base, theta_def, p_am, positivo

    def fit(self, X, y):
        self.base_ = clone(self.base).fit(X, y)
        self.classes_ = self.base_.classes_
        return self

    def _gate(self, X):
        s = np.nan_to_num(X["severidad_max"].to_numpy(float), nan=-1)
        p = np.nan_to_num(X["p_amarillo"].to_numpy(float), nan=-1)
        return (s >= self.theta_def) | (p >= self.p_am)

    def predict_proba(self, X):
        pr = self.base_.predict_proba(X).copy()
        g = self._gate(X)
        j = list(self.classes_).index(self.positivo)
        pr[g] = 0.0
        pr[g, j] = 1.0
        return pr

    def predict(self, X):
        p = np.asarray(self.base_.predict(X), dtype=object)
        p[self._gate(X)] = self.positivo
        return p


def spec_candidato(fin: dict, cand: dict | None) -> dict:
    """Especificación del finalista con las columnas de CADA miembro modificadas por el candidato."""
    spec = ve.spec_finalista(fin)
    if not cand:
        return spec
    agregar, quitar, reemp = cand.get("agregar", []), set(cand.get("quitar", [])), cand.get("reemplazar", {}) or {}
    for m in spec["miembros"]:
        cols = [reemp.get(c, c) for c in m["cols"] if c not in quitar]
        m["cols"] = list(dict.fromkeys(cols + [c for c in agregar if c not in cols]))
    spec["cols"] = list(dict.fromkeys(c for mi in spec["miembros"] for c in mi["cols"]))
    return spec


def columnas_entrada(spec: dict, cand: dict | None) -> list:
    extra = ["severidad_max", "p_amarillo"] if (cand or {}).get("compuerta") else []
    return list(dict.fromkeys(spec["cols"] + extra))


def construir_candidato(fin: dict, cand: dict | None, semilla: int, ctx_m: dict, u: rc.UmbralesRegla):
    spec = spec_candidato(fin, cand)
    mod = ve.construir(spec, fin["tau_fabrica"], semilla, ctx_m)
    return CompuertaRegla(mod, u.theta_def, u.p_am) if (cand or {}).get("compuerta") else mod


def perturbar(v: pd.DataFrame, tipo: str, valor, rng=None) -> pd.DataFrame:
    """Deterioro por vista. Añade 'exposicion' (L* del fruto y del fondo ×f) a los del Sprint 4."""
    if tipo == "exposicion":
        v = v.copy()
        for c in ("L_media", "L_p10", "L_p90", "brillo_fondo"):
            if c in v:
                v[c] = (v[c] * valor).clip(0, 100)
        if "L_std" in v:
            v["L_std"] = v["L_std"] * valor
        return v
    return ve.perturbar_vistas(v, tipo, valor, rng)


def condiciones_robustez(cfg_r: dict) -> list:
    C = [("Escala de cámara", f"×{s:.2f}", "escala", s, 1) for s in cfg_r["escala"]]
    C += [("Exposición", f"×{f:.2f}", "exposicion", f, 1) for f in cfg_r["exposicion"]]
    C += [("Dominante b*", f"{d:+d}", "dominante_b", d, 1) for d in cfg_r["dominante_b"]]
    C += [("Detección de defectos", f"área ×{f:.2f}", "defecto", f, 1) for f in cfg_r["defecto_factor"]]
    C += [("Vistas perdidas al azar", f"{k} por fruto", "perder", k, cfg_r["repeticiones"]) for k in cfg_r["vistas_perdidas"]]
    return C


def robustez_modelo(modelo, cols, vistas_va, va, ctx, procesados, cfg_fe, cfg_r, semilla) -> pd.DataFrame:
    orden, yv = va["id_fruto"], va["y"].to_numpy()
    limpio = modelo.predict(va[cols])
    filas = [dict(familia="Referencia", condicion="entrada limpia", tasa_cambio=0.0, **_m(yv, limpio))]
    for fam, cond, tipo, val, R in condiciones_robustez(cfg_r):
        ps = []
        for i in range(R):
            vp = perturbar(vistas_va, tipo, val, np.random.default_rng(semilla + i))
            t = ve.tabla_modelo(ve.agregar(vp, ctx), procesados, cfg_fe, orden)
            ps.append(modelo.predict(t[cols]))
        ms = [_m(yv, p) for p in ps]
        filas.append(dict(familia=fam, condicion=cond, tasa_cambio=float(np.mean([np.mean(p != limpio) for p in ps])),
                          **{k: float(np.mean([m[k] for m in ms])) for k in ms[0]}))
    return pd.DataFrame(filas)


def _m(y, p) -> dict:
    m = ve.metricas(y, p)
    return {k: m[k] for k in ("f1_macro", "recall_fabrica", "precision_fabrica", "kappa", "exactitud")}


def _evaluar_candidato(nombre, cand, tr, va, vistas_va, fin, cfg, ctx_m, ctx, procesados, u):
    """CV (mismas semillas y pliegues que el Sprint 4) + ajuste en todo train + VAL una vez + robustez del modelo congelado."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = spec_candidato(fin, cand)
        cols = columnas_entrada(spec, cand)
        y = tr["y"].to_numpy()
        pl, oof = [], []
        for s in cfg["semillas"]:
            skf = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=s)
            for k, (itr, ite) in enumerate(skf.split(tr[cols], y)):
                mod = construir_candidato(fin, cand, s, ctx_m, u).fit(tr[cols].iloc[itr], y[itr])
                p = mod.predict(tr[cols].iloc[ite])
                pr = mod.predict_proba(tr[cols].iloc[ite])
                cl = list(mod.classes_)
                pl.append(dict(variante=nombre, evaluacion="reentrenada", semilla=s, pliegue=k, n_train_fold=len(itr),
                               n_test_fold=len(ite), **ve.metricas(y[ite], p)))
                for i, idx in enumerate(ite):
                    oof.append(dict(variante=nombre, id_fruto=tr["id_fruto"].iat[idx], semilla=s, pliegue=k, y=y[idx], pred=p[i],
                                    **{f"p_{c}": float(pr[i, cl.index(c)]) for c in CLASES}))
        modelo = construir_candidato(fin, cand, cfg["semillas"][0], ctx_m, u).fit(tr[cols], y)
        pv = modelo.predict(va[cols])
        prv = modelo.predict_proba(va[cols])
        rob = robustez_modelo(modelo, cols, vistas_va, va, ctx, procesados, ctx_m["cfg_fe"], cfg["robustez"], cfg["semilla_bootstrap"])
    rob.insert(0, "variante", nombre)
    cl = list(modelo.classes_)
    return dict(nombre=nombre, pliegues=pd.DataFrame(pl), oof=pd.DataFrame(oof), pred_val=list(pv), cols=cols,
                proba_val=pd.DataFrame({f"p_{c}": prv[:, cl.index(c)] for c in CLASES}), robustez=rob, modelo=modelo)


def cambio_captura(rob: pd.DataFrame, familias) -> pd.Series:
    return rob[rob.familia.isin(familias)].groupby("variante")["tasa_cambio"].mean()


def decidir(resumen: pd.DataFrame, cmp_cv: pd.DataFrame, rob: pd.DataFrame, cfg_a: dict) -> dict:
    """Aplica la regla de adopción preregistrada en configs/sprint_final.yaml (sección `adopcion`)."""
    cc = cambio_captura(rob, cfg_a["familias_captura"])
    ref_cc = float(cc.get(REF, np.nan))
    filas = []
    for v in resumen["variante"]:
        if v == REF:
            continue
        f1 = cmp_cv[(cmp_cv.variante == v) & (cmp_cv.metrica == "f1_macro")].iloc[0]
        rec = cmp_cv[(cmp_cv.variante == v) & (cmp_cv.metrica == "recall_fabrica")].iloc[0]
        red = 1 - float(cc.get(v, np.nan)) / ref_cc if ref_cc > 0 else np.nan
        no_inf = f1["ic_inf"] >= -cfg_a["margen_no_inferioridad_f1"]
        seg_rec = rec["dif"] >= cfg_a["ganancia_min_recall"]
        seg_rob = np.isfinite(red) and red >= cfg_a["reduccion_min_cambio"]
        filas.append(dict(variante=v, cv_f1=float(resumen.set_index("variante").loc[v, "cv_f1_macro"]), dif_f1=f1["dif"],
                          dif_f1_ic_inf=f1["ic_inf"], dif_f1_ic_sup=f1["ic_sup"], p_holm_f1=f1["p_holm"], dif_recall_fabrica=rec["dif"],
                          cambio_captura=float(cc.get(v, np.nan)), reduccion_cambio=red, no_inferior=bool(no_inf),
                          mejora_recall=bool(seg_rec), mejora_robustez=bool(seg_rob), admisible=bool(no_inf and (seg_rec or seg_rob))))
    t = pd.DataFrame(filas)
    adm = t[t.admisible]
    if adm.empty:
        return dict(tabla=t, adoptado=None, cambio_captura_ref=ref_cc,
                    motivo="ningún candidato cumple a la vez la no inferioridad en F1 y una mejora de seguridad: se mantiene S6")
    g = adm.sort_values("cv_f1", ascending=False).iloc[0]
    razones = [r for r, ok in (("recall de Fábrica", g.mejora_recall), ("robustez a la captura", g.mejora_robustez)) if ok]
    return dict(tabla=t, adoptado=g.variante, cambio_captura_ref=ref_cc,
                motivo=f"{g.variante}: ΔF1 {g.dif_f1:+.3f} [IC inf {g.dif_f1_ic_inf:+.3f}] y mejora en {' y '.join(razones)}")


# ===================================================================================================== M4 · conformal
def umbrales_conformal(y, proba: pd.DataFrame, alfa: float, clases=CLASES) -> dict:
    """Mondrian (por clase): q_c = cuantil ⌈(n_c+1)(1-α)⌉/n_c de la no conformidad 1 - p_c sobre los frutos de la clase c.
    Garantiza cobertura >= 1-α en cada clase si los frutos nuevos son intercambiables con los de calibración."""
    y = np.asarray(y)
    q = {}
    for c in clases:
        s = np.sort(1.0 - proba.loc[y == c, f"p_{c}"].to_numpy(float))
        n = len(s)
        if n == 0:
            q[c] = 1.0
            continue
        k = math.ceil((n + 1) * (1 - alfa))
        q[c] = float(s[min(k, n) - 1]) if k <= n else 1.0
    return q


def conjuntos(proba: pd.DataFrame, q: dict, clases=CLASES) -> list:
    P = proba[[f"p_{c}" for c in clases]].to_numpy(float)
    lim = np.array([q[c] for c in clases])
    return [[c for c, ok in zip(clases, fila) if ok] for fila in (1.0 - P) <= lim]


def decision_conformal(pred, sets) -> np.ndarray:
    """Clasificación automática solo si el conjunto es exactamente {predicción}; si está vacío, tiene varias clases o contiene a
    Fábrica sin que la predicción sea Fábrica, el fruto va a revisión manual."""
    rev = []
    for p, s in zip(pred, sets):
        rev.append(not (len(s) == 1 and s[0] == p) or ("Fabrica" in s and p != "Fabrica"))
    return np.array(rev, bool)


def evaluar_revision(y, pred, revision) -> dict:
    y, pred, revision = np.asarray(y), np.asarray(pred), np.asarray(revision, bool)
    err = y != pred
    auto = ~revision
    fab_omit = (y == "Fabrica") & (pred != "Fabrica")
    return dict(n=len(y), a_revision=int(revision.sum()), tasa_revision=float(revision.mean()),
                exactitud_automatica=float((~err[auto]).mean()) if auto.any() else float("nan"),
                errores_totales=int(err.sum()), errores_capturados=int((err & revision).sum()),
                errores_automaticos=int((err & auto).sum()), fabrica_omitida_automatica=int((fab_omit & auto).sum()))


def calibracion_oof(oof: pd.DataFrame) -> pd.DataFrame:
    """Una fila por fruto de train: probabilidades medias entre semillas (fuera de pliegue) y predicción mayoritaria."""
    pc = [f"p_{c}" for c in CLASES]
    o = oof.groupby("id_fruto")
    cal = o[pc].mean()
    cal["y"] = o["y"].first()
    cal["pred"] = o["pred"].agg(lambda s: s.value_counts().index[0])
    return cal.reset_index()


def _revisiones(pred, proba: pd.DataFrame, q: dict, umbral: float) -> dict:
    pc = [f"p_{c}" for c in CLASES]
    sets = conjuntos(proba, q)
    rc_ = decision_conformal(pred, sets)
    ru = proba[pc].max(axis=1).to_numpy() < umbral
    return dict(sets=sets, conformal=rc_, umbral=ru, combinado=rc_ | ru)


def curva_revision(y, pred, proba: pd.DataFrame, cal: pd.DataFrame, cfg_c: dict) -> pd.DataFrame:
    """Errores capturados frente a tasa de revisión para varios α (conformal) y coberturas (umbral). Los parámetros salen SIEMPRE
    de train (fuera de pliegue); `y, pred, proba` pueden ser train (en la muestra) o VAL (control)."""
    pc = [f"p_{c}" for c in CLASES]
    filas = []
    for a in cfg_c["alfas_curva"]:
        q = umbrales_conformal(cal["y"], cal[pc], a)
        filas.append(dict(metodo="conformal", parametro=a, **evaluar_revision(y, pred, decision_conformal(pred, conjuntos(proba, q)))))
    for c in cfg_c["coberturas_curva"]:
        u = float(cal[pc].max(axis=1).quantile(1 - c))
        filas.append(dict(metodo="umbral", parametro=c, **evaluar_revision(y, pred, proba[pc].max(axis=1).to_numpy() < u)))
    return pd.DataFrame(filas)


def revision_conformal(sel: dict, yv, cfg_c: dict) -> dict:
    """Calibra con la media fuera de pliegue (semillas) del modelo vigente; ELIGE la salvaguarda con train y la evalúa en VAL una vez."""
    pc = [f"p_{c}" for c in CLASES]
    cal = calibracion_oof(sel["oof"])
    q = umbrales_conformal(cal["y"], cal[pc], cfg_c["alfa"])
    umbral = float(cal[pc].max(axis=1).quantile(1 - cfg_c["cobertura_umbral_confianza"]))
    nombres = dict(umbral=f"Umbral de confianza (P máx < {umbral:.2f}; Sprint 4)", conformal=f"Conformal Mondrian (α = {cfg_c['alfa']:.2f})",
                   combinado="Combinado (umbral o conformal)")
    # elección en train (fuera de pliegue)
    rtr = _revisiones(cal["pred"].to_numpy(), cal[pc], q, umbral)
    ev_tr = {k: evaluar_revision(cal["y"], cal["pred"], rtr[k]) for k in nombres}
    ok = {k: v for k, v in ev_tr.items() if v["tasa_revision"] <= cfg_c["max_revision"]}
    elegida = (max(ok, key=lambda k: (ok[k]["errores_capturados"], -ok[k]["tasa_revision"])) if ok
               else min(ev_tr, key=lambda k: ev_tr[k]["tasa_revision"]))
    # control en VAL
    pv, prv = np.asarray(sel["pred_val"]), sel["proba_val"]
    yv = np.asarray(yv)
    rva = _revisiones(pv, prv, q, umbral)
    sets = rva["sets"]
    cobertura = np.array([yy in s for yy, s in zip(yv, sets)])
    por_clase = {c: dict(n=int((yv == c).sum()), cobertura=float(cobertura[yv == c].mean()) if (yv == c).any() else np.nan)
                 for c in CLASES}
    comp = pd.DataFrame([dict(metodo=nombres[k], clave=k, conjunto=cj, elegida=(k == elegida),
                              **evaluar_revision(yy, pp, rr[k]))
                         for cj, yy, pp, rr in (("train (fuera de pliegue)", cal["y"], cal["pred"], rtr), ("validación", yv, pv, rva))
                         for k in nombres]
                        + [dict(metodo="Sin revisión", clave="ninguna", conjunto="validación", elegida=False,
                                **evaluar_revision(yv, pv, np.zeros(len(yv), bool)))])
    curva = pd.concat([curva_revision(cal["y"], cal["pred"].to_numpy(), cal[pc], cal, cfg_c).assign(conjunto="train (fuera de pliegue)"),
                       curva_revision(yv, pv, prv, cal, cfg_c).assign(conjunto="validación")], ignore_index=True)
    tam = pd.Series([len(s) for s in sets]).value_counts().sort_index()
    tabla_val = pd.DataFrame(dict(id_fruto=sel.get("ids_val"), y=yv, pred=pv, conjunto=["|".join(s) for s in sets],
                                  revision_conformal=rva["conformal"], revision_umbral=rva["umbral"], revision_combinada=rva["combinado"]))
    return dict(q=q, cobertura_global=float(cobertura.mean()), por_clase=por_clase, tamanos=tam.to_dict(), comparacion=comp,
                umbral_confianza=umbral, elegida=elegida, nombre_elegida=nombres[elegida], curva=curva, tabla_val=tabla_val,
                n_calibracion=int(len(cal)))


# ===================================================================================================== orquestación
def ejecutar(procesados: Path = ROOT / "data" / "processed", cfg: dict | None = None, verbose: bool = True) -> dict:
    cfg = dict(cfg or cargar_cfg_sprint())
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    t00 = time.perf_counter()
    fin, ctx, ctx_m = ve.cargar_finalista(), ve.contexto_agregacion(), ve.contexto_modelo()
    u = rc.cargar_umbrales()
    orden = ve.fx.cargar_datos(procesados, ctx_m["cfg_fe"])["id_fruto"]       # mismo orden de filas -> mismos pliegues que S4/S6
    vistas = ve.cargar_vistas(procesados)
    vistas = vistas[vistas.id_fruto.isin(set(orden))]
    base = ve.tabla_modelo(ve.agregar(vistas, ctx), procesados, ctx_m["cfg_fe"], orden)
    tr, va = ve.dividir(base)
    n_test = int((base["subset"] == "test").sum())
    log(f"Finalista {fin['nombre']} (huella {fin['huella']}) | train/val/test = {len(tr)}/{len(va)}/{n_test} (TEST no se usa)")

    log("[M1] validez de los atributos medidos (train + val) ...")
    tv = pd.concat([tr, va], ignore_index=True)
    ruta_cal = ROOT / "data" / "raw" / "calibracion_sesiones.csv"
    calib = pd.read_csv(ruta_cal, dtype={"lote": str, "fecha": str}) if ruta_cal.exists() else None
    cal = auditar_calibre(tv, calib)
    dc = auditar_defecto_color(tv, u)
    hall = hallazgos_auditoria(cal, dc)
    puntos = tv[["id_fruto", "y", "sesion", "subset", "calibre_mm_ref", "diam_ecu_px", "defecto_max", "severidad_max",
                 "severidad_defecto_panel", "p_amarillo", "color_panel"]].copy()
    for nivel, txt in hall:
        log(f"     [{nivel}] {txt}")

    log("[M2] candidatos de mejora (CV 5 × semillas, VAL una vez, robustez) ...")
    vistas_va = vistas[vistas.id_fruto.isin(set(va.id_fruto))]
    lista = [(REF, None)] + [(c["nombre"], c) for c in cfg["candidatos"]]
    out = Parallel(n_jobs=cfg["n_jobs"])(delayed(_evaluar_candidato)(n, c, tr, va, vistas_va, fin, cfg, ctx_m, ctx, procesados, u)
                                         for n, c in lista)
    R = {o["nombre"]: o for o in out}
    pl = pd.concat([o["pliegues"] for o in out], ignore_index=True)
    resumen = (pl.groupby("variante", sort=False)
               .agg(**{f"cv_{m}": (m, "mean") for m in ("f1_macro", "recall_fabrica", "precision_fabrica", "kappa", "exactitud")},
                    cv_f1_std=("f1_macro", "std")).reset_index())
    resumen["motivo"] = resumen["variante"].map({c["nombre"]: c.get("motivo", "") for c in cfg["candidatos"]}).fillna("punto de comparación")
    cmp_cv = ve.comparar_cv(pl, cfg["alfa"])
    yv = va["y"].to_numpy()
    cmp_val = ve.comparar_val(yv, {n: R[n]["pred_val"] for n, _ in lista}, cfg["bootstrap_B"], cfg["semilla_bootstrap"])
    rob = pd.concat([o["robustez"] for o in out], ignore_index=True)
    log(f"     {len(lista) - 1} candidatos evaluados ({time.perf_counter() - t00:.0f}s)")

    log("[M3] regla de adopción preregistrada ...")
    dec = decidir(resumen, cmp_cv, rob, cfg["adopcion"])
    log(f"     {dec['motivo']}")
    elegido = dec["adoptado"] or REF
    sel = dict(R[elegido], ids_val=va["id_fruto"].tolist())

    log("[M4] revisión manual conformal (calibración fuera de pliegue en train; evaluación en VAL) ...")
    conf = revision_conformal(sel, yv, cfg["conformal"])
    log(f"     salvaguarda elegida con train: {conf['nombre_elegida']} | cobertura conformal en VAL {conf['cobertura_global']:.3f}")
    for r_ in conf["comparacion"][conf["comparacion"].conjunto == "validación"].itertuples():
        log(f"     VAL · {r_.metodo}: revisión {100 * r_.tasa_revision:.0f} %, errores capturados {r_.errores_capturados}/{r_.errores_totales}")
    ic_sel = {m: est.ic_estratificado(yv, sel["pred_val"], m, B=cfg["bootstrap_B"], semilla=cfg["semilla_bootstrap"], clases=CLASES)
              for m in ("f1_macro", "kappa", "recall_fabrica")}
    log(f"Terminado en {time.perf_counter() - t00:.0f}s")
    return dict(cfg=cfg, finalista=fin, n=dict(train=len(tr), val=len(va), test=n_test), auditoria=dict(calibre=cal, defecto_color=dc,
                hallazgos=hall, puntos=puntos), resumen=resumen, pliegues=pl, cmp_cv=cmp_cv, cmp_val=cmp_val, robustez=rob, decision=dec,
                elegido=elegido, seleccion=sel, conformal=conf, ic_elegido=ic_sel, candidatos={c["nombre"]: c for c in cfg["candidatos"]},
                huella_particion=huella_particion(ve.fx.cargar_particion(procesados)), segundos=time.perf_counter() - t00)


# ===================================================================================================== congelamiento
def congelar(r: dict) -> dict:
    """Escribe configs/salvaguarda_revision.json (umbrales por clase ligados a la huella del finalista vigente) y, si se adoptó un
    candidato, configs/finalista_clasico_s7.json con una huella nueva. El finalista S6 no se sobrescribe."""
    fin = r["finalista"]
    if r["decision"]["adoptado"]:
        cand = r["candidatos"][r["elegido"]]
        spec = spec_candidato(fin, cand)
        nuevo = json.loads(json.dumps(fin))
        nuevo.update(nombre="finalista_clasico_S7", origen=f"sprint_final: {r['elegido']}", huella_s6=fin["huella"],
                     compuerta_regla=bool(cand.get("compuerta")), columnas=columnas_entrada(spec, cand))
        for m_json, m_spec in zip(nuevo["miembros"], spec["miembros"]):
            m_json["columnas"] = m_spec["cols"]
        nuevo.pop("huella", None)
        nuevo["huella"] = hashlib.sha256(json.dumps(nuevo, sort_keys=True, default=str).encode()).hexdigest()[:12]
        RUTA_FINALISTA_S7.write_text(json.dumps(nuevo, indent=2, ensure_ascii=False), encoding="utf-8")
        huella = nuevo["huella"]
    else:
        huella = fin["huella"]
    c = r["conformal"]
    doc = dict(salvaguarda=c["elegida"], descripcion=c["nombre_elegida"], metodo_conformal="conformal Mondrian (por clase)",
               alfa=r["cfg"]["conformal"]["alfa"], q_por_clase=c["q"], umbral_confianza=round(c["umbral_confianza"], 4),
               huella_finalista=huella,
               calibracion=f"media fuera de pliegue (CV 5 × {len(r['cfg']['semillas'])} semillas) de los {c['n_calibracion']} frutos de train",
               regla_conformal="automático solo si el conjunto es {predicción}; vacío, varias clases o Fábrica sin predecir Fábrica -> revisión",
               regla_umbral="P máx < umbral_confianza -> revisión", regla_combinada="revisión si cualquiera de las dos lo pide",
               cobertura_conformal_val=round(c["cobertura_global"], 4), fecha=datetime.now().isoformat(timespec="seconds"))
    RUTA_SALVAGUARDA.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return dict(huella=huella, conformal=doc)


# ===================================================================================================== informe de texto
def texto(r: dict, run_id: str) -> str:
    a, cal, dc = r["auditoria"], r["auditoria"]["calibre"], r["auditoria"]["defecto_color"]
    res = r["resumen"].set_index("variante")
    cv = r["cmp_cv"].pivot_table(index="variante", columns="metrica", values=["dif", "ic_inf", "ic_sup", "p_holm"], sort=False)
    vl = r["cmp_val"].set_index("variante")
    filas = []
    for v in res.index:
        f = dict(variante=v, cv_f1=res.loc[v, "cv_f1_macro"], cv_rec_fab=res.loc[v, "cv_recall_fabrica"],
                 val_f1=vl.loc[v, "f1_macro"], val_rec_fab=vl.loc[v, "recall_fabrica"])
        if v != REF:
            f.update(dF1=cv.loc[v, ("dif", "f1_macro")], dF1_inf=cv.loc[v, ("ic_inf", "f1_macro")], dF1_sup=cv.loc[v, ("ic_sup", "f1_macro")],
                     pF1_holm=cv.loc[v, ("p_holm", "f1_macro")], dRec=cv.loc[v, ("dif", "recall_fabrica")],
                     pRec_holm=cv.loc[v, ("p_holm", "recall_fabrica")])
        filas.append(f)
    ic = r["ic_elegido"]
    c = r["conformal"]
    L = [f"SPRINT FINAL S7 · ÚLTIMAS MEJORAS DEL MODELO - corrida {run_id}",
         f"Referencia: {r['finalista']['nombre']} (huella {r['finalista']['huella']}) | partición {r['huella_particion']} | "
         f"train/val/test = {r['n']['train']}/{r['n']['val']}/{r['n']['test']} (TEST no se usa)", "",
         "== M1 · VALIDEZ DE LOS ATRIBUTOS MEDIDOS (train + val) ==",
         *[f"[{n}] {t}" for n, t in a["hallazgos"]], "",
         "Calibre de referencia por categoría:", cal["por_categoria"].round(3).to_string(index=False), "",
         "Escala por sesión (vernier / px) frente a calibracion_sesiones.csv:", cal["por_sesion"].round(4).to_string(index=False), "",
         "Defecto y color medidos frente al panel:", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in dc["indicadores"].items()},
                                                               ensure_ascii=False),
         dc["por_categoria"].round(2).to_string(index=False), "",
         "== M2 · CANDIDATOS (CV 5 × %d semillas; Δ = candidato - S6; IC 95 %% Nadeau-Bengio; Holm por métrica) ==" % len(r["cfg"]["semillas"]),
         pd.DataFrame(filas).round(3).to_string(index=False), "",
         "Robustez del modelo congelado (VAL deteriorada; tasa_cambio = frutos que cambian de categoría):",
         r["robustez"].pivot_table(index="variante", columns=["familia", "condicion"], values="tasa_cambio", sort=False).round(3).to_string(), "",
         "== M3 · REGLA DE ADOPCIÓN ==", r["decision"]["tabla"].round(3).to_string(index=False), f"Decisión: {r['decision']['motivo']}",
         f"Modelo vigente: {r['elegido']} | VAL F1 macro {ve._fmt_ic(ic['f1_macro']['estimado'], ic['f1_macro']['ic_inf'], ic['f1_macro']['ic_sup'])}"
         f" | recall Fábrica {ve._fmt_ic(ic['recall_fabrica']['estimado'], ic['recall_fabrica']['ic_inf'], ic['recall_fabrica']['ic_sup'])}", "",
         f"== M4 · REVISIÓN MANUAL CONFORMAL (α = {r['cfg']['conformal']['alfa']}) ==",
         "q por clase: " + ", ".join(f"{k} {v:.3f}" for k, v in c["q"].items()),
         f"Cobertura en VAL: {c['cobertura_global']:.3f} | por clase: " + ", ".join(f"{k} {v['cobertura']:.2f} (n={v['n']})" for k, v in c["por_clase"].items()),
         "Tamaño de los conjuntos en VAL: " + ", ".join(f"{k}: {v}" for k, v in c["tamanos"].items()),
         f"Salvaguarda elegida con train (máx. errores capturados con revisión <= {r['cfg']['conformal']['max_revision']:.0%}): {c['nombre_elegida']}",
         c["comparacion"].drop(columns=["clave"]).round(3).to_string(index=False), "",
         "Curva errores capturados / tasa de revisión (parámetros de train):", c["curva"].round(3).to_string(index=False), "",
         "LÍMITE: la categoría coincide con la sesión de captura; las cifras describen el modelo clásico y son una cota optimista. La"
         " garantía conformal supone que los frutos nuevos son intercambiables con los de train: con sesiones nuevas debe recalibrarse."]
    return "\n".join(L)


def registrar(r: dict, figuras: bool = True, congelar_artefactos: bool = True) -> Path:
    """Guarda la corrida. `congelar_artefactos=False` (modo --rapido) no toca configs/: una prueba de humo no congela nada."""
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + ("_rapido" if not congelar_artefactos else "")
    d = LOGS / "sprint_final_runs" / run_id
    d.mkdir(parents=True, exist_ok=True)
    cg = congelar(r) if congelar_artefactos else dict(huella=r["finalista"]["huella"])
    meta = dict(run_id=run_id, python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
                segundos=round(r["segundos"], 1), huella_finalista_s6=r["finalista"]["huella"], huella_vigente=cg["huella"],
                elegido=r["elegido"], huella_particion=r["huella_particion"], **r["n"])
    (d / "config.json").write_text(json.dumps(dict(meta=meta, cfg=r["cfg"]), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    a = r["auditoria"]
    a["calibre"]["por_categoria"].to_csv(d / "m1_calibre_por_categoria.csv", index=False)
    a["calibre"]["por_sesion"].to_csv(d / "m1_escala_por_sesion.csv", index=False)
    a["calibre"]["calibracion_huerfana"].to_csv(d / "m1_calibracion_huerfana.csv", index=False)
    a["defecto_color"]["por_categoria"].to_csv(d / "m1_regla_por_categoria.csv", index=False)
    a["puntos"].to_csv(d / "m1_puntos.csv", index=False)
    (d / "m1_indicadores.json").write_text(json.dumps(dict(a["defecto_color"]["indicadores"], rho_calibre_global=a["calibre"]["rho_global"],
                                                           hallazgos=[dict(nivel=n, texto=t) for n, t in a["hallazgos"]]),
                                                      indent=2, ensure_ascii=False), encoding="utf-8")
    r["resumen"].to_csv(d / "m2_resumen.csv", index=False)
    r["pliegues"].to_csv(d / "m2_pliegues.csv", index=False)
    r["cmp_cv"].to_csv(d / "m2_comparacion_cv.csv", index=False)
    r["cmp_val"].to_csv(d / "m2_comparacion_val.csv", index=False)
    r["robustez"].to_csv(d / "m2_robustez.csv", index=False)
    r["decision"]["tabla"].to_csv(d / "m3_decision.csv", index=False)
    r["seleccion"]["oof"].to_csv(d / "m4_oof_elegido.csv", index=False)
    r["conformal"]["comparacion"].to_csv(d / "m4_revision_comparacion.csv", index=False)
    r["conformal"]["tabla_val"].to_csv(d / "m4_conjuntos_val.csv", index=False)
    r["conformal"]["curva"].to_csv(d / "m4_curva_revision.csv", index=False)
    (d / "m4_conformal.json").write_text(json.dumps(dict(q=r["conformal"]["q"], cobertura_global=r["conformal"]["cobertura_global"],
                                                         por_clase=r["conformal"]["por_clase"], tamanos={str(k): int(v) for k, v in r["conformal"]["tamanos"].items()},
                                                         umbral_confianza=r["conformal"]["umbral_confianza"], elegida=r["conformal"]["elegida"],
                                                         ic_elegido={m: {k: v for k, v in i.items() if k != "reps"} for m, i in r["ic_elegido"].items()}),
                                                    indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    t = texto(r, run_id)
    (d / "resumen.txt").write_text(t, encoding="utf-8")
    if congelar_artefactos:
        (LOGS / "metrics_sprint_final.txt").write_text(t, encoding="utf-8")
    if figuras:
        from src import sprint_final_figuras as sf
        sf.generar(d, FIGS)
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--procesados", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--sin-figuras", action="store_true")
    a = ap.parse_args()
    cfg = cargar_cfg_sprint()
    if a.rapido:
        cfg.update(semillas=cfg["semillas"][:1], bootstrap_B=300)
        cfg["robustez"] = dict(cfg["robustez"], repeticiones=3)
    from src import sprint_final as sp            # los procesos hijos importan desde el módulo
    res = sp.ejecutar(a.procesados, cfg)
    carpeta = sp.registrar(res, figuras=not a.sin_figuras, congelar_artefactos=not a.rapido)
    print(f"Registro guardado en {carpeta}")
    print((carpeta / "resumen.txt").read_text(encoding="utf-8"))
