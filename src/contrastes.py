"""
contrastes.py
-------------
Contrastes CONFIRMATORIOS del Plan de tesis v7 (secciones 3.3 y 4.7.4) sobre el conjunto de prueba congelado.

    HG   (sola, α = 0,05)   se acepta si el límite inferior del IC 95 % del F1 macro (bootstrap por fruto estratificado por
                            categoría, B = 5 000) es >= 0,85. Es una decisión por IC: no se calcula un "valor p" a partir de las réplicas.
    familia {H1, H2, H3, H4} con corrección de Holm escalonada (m = 4; α global = 0,05). Cada valor p sale de una prueba calibrada:
    H1 (E1)  t pareada unilateral de |e_conv| − |e_prop| (Wilcoxon como sensibilidad) y t de una muestra de MAE_prop < 0,50 mm;
             p(H1) = el mayor de ambos (intersección-unión). Relevancia: Δ MAE >= 0,10 mm.
    H2 (E2)  McNemar EXACTA unilateral sobre los frutos de Fábrica (5 vistas frente a la vista 0°); IC de la diferencia por bootstrap
             pareado. Relevancia práctica: Δ estimado >= 15 pp; solo si el límite inferior del IC supera 0,15 se afirma una mejora
             poblacional de al menos 15 pp.
    H3 (E3)  prueba de permutación pareada por fruto (10 000) de la diferencia de F1 macro (híbrido − directo); IC por bootstrap pareado
             estratificado (B = 5 000). Relevancia: Δ >= 0,05; se afirma una mejora >= 0,05 solo si el límite inferior del IC la supera.
    H4       Wald unilateral con error estándar bootstrap pareado por fruto: H0 κ_sis − κ_op <= −0,05. La no inferioridad NO se
             interpreta como superioridad. Comparaciones por operario: McNemar con Holm (secundarias).

Una hipótesis específica se ACEPTA si Holm rechaza su H0. La relevancia práctica se reporta aparte y no cambia la decisión.
Si falta evidencia (p. ej. no hay operarios o no hay escala px→mm) la hipótesis queda 'sin evidencia' y NUNCA se completa con
valores supuestos.

Entradas (todas alineadas por id_fruto, solo frutos de la PRUEBA):
    y                 categoría de referencia (estándar)          pred_h5 / pred_h1    híbrido con 5 vistas / con la vista 0°
    pred_directo      clasificador directo (semilla mediana)      d_conv_mm / d_prop_mm / calibre_ref_mm   calibre convencional, neuronal y vernier
    preds_operarios   {operario: categorías}                       (opcional) lote_reservado: ids del lote/fecha reservado
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import calibracion as cb
from src import config as C
from src import estadistica as est

EST = C.EST


def _limpio(d):
    """Quita arrays (réplicas) para poder serializar a JSON."""
    if isinstance(d, dict):
        return {k: _limpio(v) for k, v in d.items() if k != "reps"}
    return d


def contraste_general(y, pred, B=None, semilla=None) -> dict:
    ic = est.ic_estratificado(y, pred, "f1_macro", B, semilla)
    kap = est.ic_estratificado(y, pred, "kappa", B, semilla)
    rec = est.ic_estratificado(y, pred, "recall_fabrica", B, semilla)
    ba = est.ic_estratificado(y, pred, "bal_acc", B, semilla)
    minimo = EST["hg_f1_macro_min"]
    return dict(f1_macro=ic["estimado"], ic_inf=ic["ic_inf"], ic_sup=ic["ic_sup"], umbral=minimo, acepta=bool(ic["ic_inf"] >= minimo),
                decision="por IC: límite inferior del IC 95 % >= umbral", kappa=kap["estimado"], kappa_ic=(kap["ic_inf"], kap["ic_sup"]),
                recall_fabrica=rec["estimado"], recall_fabrica_ic=(rec["ic_inf"], rec["ic_sup"]), exactitud_balanceada=ba["estimado"],
                exactitud_balanceada_ic=(ba["ic_inf"], ba["ic_sup"]), n=ic["n"], B=ic["B"])


def contraste_h1(d_conv_mm, d_prop_mm, calibre_ref_mm, y=None, B=None) -> dict:
    r = cb.evaluar_h1(d_conv_mm, d_prop_mm, calibre_ref_mm, y, B)
    if r.get("n", 0) < 3:
        return dict(n=r.get("n", 0), estado="sin evidencia", p=np.nan)
    return _limpio(r)


def contraste_h2(y, pred_h5, pred_h1, B=None, semilla=None) -> dict:
    """Sensibilidad de Fábrica con 5 vistas menos con la vista 0°, sobre los MISMOS frutos de Fábrica de la prueba."""
    y, a, b = np.asarray(y, object), np.asarray(pred_h5, object), np.asarray(pred_h1, object)
    m = y == C.POSITIVO
    n = int(m.sum())
    if n == 0:
        return dict(n_fabrica=0, estado="sin evidencia", p=np.nan)
    d5, d1 = (a[m] == C.POSITIVO), (b[m] == C.POSITIVO)
    mc = est.mcnemar(d5, d1, exacta_hasta=10 ** 9)                       # siempre la binomial exacta
    rng = np.random.default_rng(EST["semilla"] if semilla is None else semilla)
    B = int(B or EST["bootstrap_B"])
    idx = rng.integers(0, n, (B, n))
    reps = d5[idx].mean(1) - d1[idx].mean(1)
    lo, hi = float(np.quantile(reps, .025)), float(np.quantile(reps, .975))
    dif = float(d5.mean() - d1.mean())
    meta = EST["h2"]["incremento_pp_min"] / 100.0
    return dict(n_fabrica=n, recall_5vistas=float(d5.mean()), recall_1vista=float(d1.mean()), diferencia=dif, diferencia_pp=100 * dif,
                ic_inf=lo, ic_sup=hi, discordantes=dict(solo_5=mc["b"], solo_1=mc["c"]), p=float(mc["p_unilateral"]),
                prueba="McNemar exacta unilateral", umbral_pp=EST["h2"]["incremento_pp_min"], relevancia_practica=bool(dif >= meta),
                mejora_poblacional_15pp=bool(lo > meta))


def contraste_h3(y, pred_h, pred_d, B=None, semilla=None, n_perm=None) -> dict:
    d = est.dif_estratificada(y, pred_h, pred_d, "f1_macro", B, semilla)
    perm = est.permutacion_pareada(y, pred_h, pred_d, "f1_macro", n_perm, semilla)
    f1h = est.ic_estratificado(y, pred_h, "f1_macro", B, semilla)
    f1d = est.ic_estratificado(y, pred_d, "f1_macro", B, semilla)
    rel = EST["h3"]["diferencia_relevante"]
    return dict(f1_hibrido=f1h["estimado"], f1_hibrido_ic=(f1h["ic_inf"], f1h["ic_sup"]), f1_directo=f1d["estimado"],
                f1_directo_ic=(f1d["ic_inf"], f1d["ic_sup"]), diferencia=d["estimado"], ic_inf=d["ic_inf"], ic_sup=d["ic_sup"],
                p=perm["p_unilateral"], prueba=f"permutación pareada por fruto ({perm['n_perm']})", relevancia_practica=bool(d["estimado"] >= rel),
                mejora_poblacional_relevante=bool(d["ic_inf"] > rel), diferencia_relevante=rel, B=d["B"])


def contraste_h4(y, pred_sis, preds_operarios: dict, B=None, semilla=None) -> dict:
    if not preds_operarios:
        return dict(estado="sin evidencia", n_operarios=0, p=np.nan)
    r = est.dif_kappa_vs_operarios(y, pred_sis, preds_operarios, EST["delta_kappa"], B, semilla)
    w = est.wald_no_inferioridad(r["estimado"], r["reps"], EST["delta_kappa"])
    y_ = np.asarray(y, object)
    ps = np.asarray(pred_sis, object)
    sec = {o: est.mcnemar(ps == y_, np.asarray(p, object) == y_) for o, p in preds_operarios.items()}
    hs = est.holm_escalonado({o: v["p"] for o, v in sec.items()}) if sec else {}
    out = _limpio(r)
    out.update(n_operarios=len(preds_operarios), p=w["p"], z=w["z"], ee_bootstrap=w["ee_bootstrap"], prueba="Wald unilateral (EE bootstrap)",
               secundario_por_operario={o: dict(b=sec[o]["b"], c=sec[o]["c"], p=sec[o]["p"], holm=hs.get(o)) for o in sec})
    return out


def familia_holm(res: dict) -> dict:
    """Holm escalonado sobre {H1..H4} con los p disponibles. Las que no tienen evidencia quedan fuera de la familia (m = nº evaluables)
    y se declaran 'sin evidencia'. Nota: con m < 4 el nivel de Holm es menos exigente que el planificado; se reporta m."""
    p = {k: v["p"] for k, v in res.items() if k in ("H1", "H2", "H3", "H4") and np.isfinite(v.get("p", np.nan))}
    h = est.holm_escalonado(p) if p else {}
    out = {}
    for k in ("H1", "H2", "H3", "H4"):
        if k not in h:
            out[k] = dict(estado="sin evidencia", acepta=None)
            continue
        out[k] = dict(holm=h[k], m=len(p), acepta=bool(h[k]["rechaza"]), estado="se acepta" if h[k]["rechaza"] else "no se acepta")
    return out


def evaluar(y, pred_h5, pred_h1=None, pred_directo=None, d_conv_mm=None, d_prop_mm=None, calibre_ref_mm=None, preds_operarios=None,
            B=None) -> dict:
    """Todos los contrastes sobre la prueba. Lo que no se puede calcular por falta de entradas se reporta como 'sin evidencia'."""
    res = dict(n=int(len(y)), B=int(B or EST["bootstrap_B"]))
    res["HG"] = contraste_general(y, pred_h5, B)
    res["H1"] = (contraste_h1(d_conv_mm, d_prop_mm, calibre_ref_mm, y, B) if d_conv_mm is not None and d_prop_mm is not None
                 else dict(estado="sin evidencia", p=np.nan))
    res["H2"] = contraste_h2(y, pred_h5, pred_h1, B=B) if pred_h1 is not None else dict(estado="sin evidencia", p=np.nan)
    res["H3"] = contraste_h3(y, pred_h5, pred_directo, B) if pred_directo is not None else dict(estado="sin evidencia", p=np.nan)
    res["H4"] = contraste_h4(y, pred_h5, preds_operarios or {}, B)
    res["decision"] = familia_holm(res)
    return res


def por_lote_reservado(y, pred, ids, ids_reservado, minimo: int | None = None) -> dict:
    """Análisis SECUNDARIO por lote/fecha reservado (sección 4.4): restringido a las categorías con >= `minimo` frutos (20), con IC de
    Wilson; sin contraste de hipótesis. No forma parte de la garantía del diseño principal."""
    minimo = int(minimo or EST["umbral_categorias_lote_reservado"])
    y, pred, ids = np.asarray(y, object), np.asarray(pred, object), np.asarray(ids)
    m = np.isin(ids, list(ids_reservado))
    if not m.any():
        return dict(disponible=False, motivo="no hay lote ni fecha reservados")
    filas = {}
    for c in C.CATEGORIAS:
        mc = m & (y == c)
        if mc.sum() >= minimo:
            k = int((pred[mc] == c).sum())
            lo, hi = est.wilson(k, int(mc.sum()))
            filas[c] = dict(n=int(mc.sum()), recall=k / mc.sum(), wilson=(lo, hi))
    return dict(disponible=True, n_frutos=int(m.sum()), categorias=filas, categorias_omitidas=[c for c in C.CATEGORIAS if c not in filas])


def por_categoria(y, pred) -> pd.DataFrame:
    """Precisión, recall y F1 por categoría (para los fallos y la interpretación)."""
    y, pred = np.asarray(y, object), np.asarray(pred, object)
    filas = []
    for c in C.CATEGORIAS:
        tp = int(((y == c) & (pred == c)).sum())
        fp = int(((y != c) & (pred == c)).sum())
        fn = int(((y == c) & (pred != c)).sum())
        pr, rc_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        filas.append(dict(categoria=c, n=int((y == c).sum()), precision=pr, recall=rc_, f1=2 * pr * rc_ / max(pr + rc_, 1e-12)))
    return pd.DataFrame(filas)
