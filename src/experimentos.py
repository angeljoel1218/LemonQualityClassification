"""
experimentos.py
----------------
Orquesta el ANÁLISIS de los experimentos y de los contrastes del Plan de tesis v7 (Tabla 4.4) a partir de los artefactos que dejan las
etapas de cómputo pesado (inferir_hibrido.py, segmentacion_convencional.py y entrenar_directo.py). Aquí no se entrena nada: se agrega,
se compara y se contrasta.

    E1  confirmatorio (H1)   segmentación convencional frente a neuronal: MISMAS imágenes, MISMA escala px→mm y MISMO cálculo de d_est;
                             MAE frente al vernier (t pareada + t de una muestra)
    E2  confirmatorio (H2)   MISMO modelo con 1 vista (0°) frente a 5 vistas: sensibilidad de Fábrica (McNemar exacta); se informa por
                             separado el F1 macro de la clasificación final
    E3  confirmatorio (H3)   arquitectura híbrida frente al clasificador directo (ResNet-50, 5 vistas): F1 macro (permutación pareada)
    E4  exploratorio         sin corrección / brillo / brillo + color (solo VALIDACIÓN)
    E5  exploratorio         balanceo del clasificador directo: ninguno | pesos | focal | aumento | combinación (solo VALIDACIÓN)
    E6  exploratorio         perturbaciones leves de luminancia (solo VALIDACIÓN): ΔF1 y % de frutos que conservan la categoría
    H4                       sistema frente a operarios (no inferioridad del kappa), sobre los frutos de prueba
    (E2b, entrenar con menos vistas, es exploratorio adicional y se estudia con el modelo clásico: src/validacion_experimental.py)

DESARROLLO (validación): los mismos cálculos que la prueba, como estimación preliminar y para elegir configuraciones; ninguna decisión
de hipótesis sale de aquí. PRUEBA: una sola vez, con modelos y umbrales congelados y con la huella SHA-256 verificada.

Carpetas que crean los scripts de cómputo:
    logs/inferencia/<nombre>/vistas_{val,test}.csv       nombres: neuronal_base, convencional_base, neuronal_e4_brillo,
                                                          neuronal_e4_brillo_color, neuronal_e6_<perturbación>, neuronal_final, convencional_final
    logs/directo/<nombre>/{pred_val.csv, pred_test.csv, resumen.json}      nombres: directo_ninguno, directo_pesos, ...

Subcomandos:
    python src/experimentos.py congelar --directo directo_ninguno     # congela modelos (ANTES de la prueba)
    python src/experimentos.py analizar                               # escribe logs/resultados/<corrida>/{resultados.json, resumen.txt}
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import atributos as at  # noqa: E402
from src import config as C  # noqa: E402
from src import contrastes as ct  # noqa: E402
from src import estadistica as est  # noqa: E402
from src import protocolo  # noqa: E402
from src import regla_comercial as rc  # noqa: E402
from src.eda import normalizar_categorias  # noqa: E402
from src.ingesta import leer_csv  # noqa: E402
from src.particion import cargar_meta, cargar_particion, huella_particion  # noqa: E402
from src.preprocesamiento import PERTURBACIONES_E6  # noqa: E402

DIR_INF = ROOT / "logs" / "inferencia"
DIR_DIR = ROOT / "logs" / "directo"
DIR_RES = ROOT / "logs" / "resultados"
VARIANTES_E4 = {"ninguno": "neuronal_base", "brillo": "neuronal_e4_brillo", "brillo_color": "neuronal_e4_brillo_color"}
PERTURBACIONES = list(PERTURBACIONES_E6)
BALANCEOS = ["ninguno", "pesos", "focal", "aumento", "combinacion"]


# ------------------------------------------------------------------------------------ contexto y lectura
def cargar_contexto(procesados: Path = ROOT / "data" / "processed", raw: Path = ROOT / "data" / "raw") -> pd.DataFrame:
    """Una fila por fruto: id_fruto, y (categoría de referencia), calibre_mm_ref, color_panel, severidad del panel, lote, fecha, subset."""
    et = leer_csv(raw / "etiquetas.csv", numericas=["calibre_mm_ref", "severidad_defecto_panel"])
    et["y"] = normalizar_categorias(et["categoria_ref"])
    part = cargar_particion(procesados)
    if "reservado" not in part:
        part["reservado"] = 0
    cols = [c for c in ("id_fruto", "y", "calibre_mm_ref", "color_panel", "severidad_defecto_panel", "lote", "fecha") if c in et]
    return et[cols].merge(part, on="id_fruto")


def leer_vistas(nombre: str, subset: str):
    ruta = DIR_INF / nombre / f"vistas_{subset}.csv"
    return pd.read_csv(ruta, dtype={"id_fruto": str, "vista": str, "lote": str, "fecha": str}) if ruta.exists() else None


def leer_directo(nombre: str, archivo: str):
    ruta = DIR_DIR / nombre / archivo
    return pd.read_csv(ruta, dtype={"id_fruto": str}) if ruta.exists() else None


def clasificar_hibrido(vistas: pd.DataFrame, ctx: pd.DataFrame, u: rc.UmbralesRegla, vistas_usadas=None) -> pd.DataFrame:
    """Frutos con atributos agregados, categoría de la regla (`pred`), categoría de referencia y calibre medido."""
    t = at.clasificar_tabla(vistas, u, vistas_usadas)
    cols = [c for c in ("id_fruto", "y", "calibre_mm_ref", "color_panel", "severidad_defecto_panel", "reservado") if c in ctx]
    return t.merge(ctx[cols], on="id_fruto")


# ------------------------------------------------------------------------------------ bloques de análisis (puros)
def desempeno(t: pd.DataFrame, B=None) -> dict:
    """F1 macro, kappa, exactitud balanceada y sensibilidad de Fábrica con IC; frutos sin categoría (sin escala px→mm)."""
    sin_cat = int(t["pred"].isna().sum())
    r = {m: est.ic_estratificado(t["y"], t["pred"].fillna("sin_categoria"), m, B) for m in ("f1_macro", "kappa", "bal_acc", "recall_fabrica")}
    return dict(n=int(len(t)), sin_categoria=sin_cat, **{m: dict(estimado=v["estimado"], ic=(v["ic_inf"], v["ic_sup"])) for m, v in r.items()},
                por_categoria=ct.por_categoria(t["y"], t["pred"].fillna("sin_categoria")).to_dict("records"))


def e1_segmentacion(v_conv: pd.DataFrame, v_neur: pd.DataFrame, ctx: pd.DataFrame, u, B=None) -> dict:
    """E1: calibre con segmentación convencional frente a neuronal, sobre los frutos con ambos estimados y escala px→mm."""
    tc, tn = at.agregar_tabla(v_conv, u), at.agregar_tabla(v_neur, u)
    m = tc[["id_fruto", "d_est_mm"]].merge(tn[["id_fruto", "d_est_mm"]], on="id_fruto", suffixes=("_conv", "_neur")).merge(
        ctx[["id_fruto", "y", "calibre_mm_ref"]], on="id_fruto")
    fallos = {k: float(1 - v["seg_ok"].fillna(False).astype(bool).mean()) for k, v in (("convencional", v_conv), ("neuronal", v_neur))}
    ok = m[["d_est_mm_conv", "d_est_mm_neur", "calibre_mm_ref"]].notna().all(axis=1)
    if ok.sum() < 3:
        return dict(estado="sin evidencia", motivo="menos de 3 frutos con escala px→mm y ambos calibres", n=int(ok.sum()), tasa_fallos=fallos)
    r = ct.contraste_h1(m.loc[ok, "d_est_mm_conv"], m.loc[ok, "d_est_mm_neur"], m.loc[ok, "calibre_mm_ref"], m.loc[ok, "y"], B)
    r["tasa_fallos"] = fallos
    r["n_sin_escala"] = int((~ok).sum())
    return r


def e2_vistas(vistas: pd.DataFrame, ctx: pd.DataFrame, u, B=None) -> dict:
    """E2: el MISMO modelo con la vista 0° frente a las 5 vistas. (i) sensibilidad de Fábrica (H2) y (ii) F1 macro final, por separado.
    La sensibilidad de Fábrica no necesita la escala px→mm (Fábrica se decide antes que el calibre)."""
    h5, h1 = clasificar_hibrido(vistas, ctx, u), clasificar_hibrido(vistas, ctx, u, ["0"])
    m = h5.merge(h1[["id_fruto", "pred"]], on="id_fruto", suffixes=("_5", "_1"))
    r = ct.contraste_h2(m["y"], m["pred_5"], m["pred_1"], B=B)
    r["f1_macro_5vistas"] = desempeno(m.rename(columns={"pred_5": "pred"}), B)["f1_macro"]
    r["f1_macro_1vista"] = desempeno(m.drop(columns="pred_5").rename(columns={"pred_1": "pred"}), B)["f1_macro"]
    return r


def e3_arquitecturas(vistas: pd.DataFrame, pred_directo: pd.DataFrame, ctx: pd.DataFrame, u, B=None, n_perm=None) -> dict:
    """E3: híbrido frente a directo sobre los MISMOS frutos (F1 macro, permutación pareada e IC)."""
    h = clasificar_hibrido(vistas, ctx, u)
    m = h.merge(pred_directo[["id_fruto", "pred"]].rename(columns={"pred": "pred_directo"}), on="id_fruto")
    return ct.contraste_h3(m["y"], m["pred"].fillna("sin_categoria"), m["pred_directo"], B, n_perm=n_perm) | dict(n=int(len(m)))


def e4_preprocesamiento(vistas_por_variante: dict, ctx: pd.DataFrame, u, B=None) -> list:
    """Exploratorio (validación): F1 macro, F1 de sobremadurez ('amarillo' del panel) y F1 del par Primera–Segunda por variante."""
    filas = []
    for var, v in vistas_por_variante.items():
        t = clasificar_hibrido(v, ctx, u)
        f1 = est.ic_estratificado(t["y"], t["pred"].fillna("sin_categoria"), "f1_macro", B)
        am = (t["color_panel"].astype(str).str.lower() == "amarillo") if t["color_panel"].notna().any() else None
        f1_color = float(est.f1_clase(np.where(am, "amarillo", "otro"), np.where(t["p_amarillo"] >= u.p_am, "amarillo", "otro"), "amarillo")) \
            if am is not None else np.nan
        filas.append(dict(variante=var, n=int(len(t)), f1_macro=f1["estimado"], ic_inf=f1["ic_inf"], ic_sup=f1["ic_sup"], f1_madurez=f1_color,
                          f1_primera_segunda=est.f1_par(t["y"], t["pred"].fillna("sin_categoria"), ("Primera", "Segunda"))))
    d = pd.DataFrame(filas)
    if len(d) and "ninguno" in set(d["variante"]):
        b = d[d["variante"] == "ninguno"].iloc[0]
        d["delta_f1_macro"] = d["f1_macro"] - b["f1_macro"]
        d["delta_f1_madurez_pp"] = 100 * (d["f1_madurez"] - b["f1_madurez"])
        d["delta_f1_par_pp"] = 100 * (d["f1_primera_segunda"] - b["f1_primera_segunda"])
    return d.to_dict("records")


def e5_balanceo(preds: dict, B=None) -> list:
    """Exploratorio (validación): clasificador directo por estrategia de balanceo (F1 macro, F1 de Tercera y de Fábrica; Δ vs 'ninguno')."""
    filas = []
    for b, p in preds.items():
        f1 = est.ic_estratificado(p["y"], p["pred"], "f1_macro", B)
        filas.append(dict(balanceo=b, n=int(len(p)), f1_macro=f1["estimado"], ic_inf=f1["ic_inf"], ic_sup=f1["ic_sup"],
                          f1_tercera=est.f1_clase(p["y"], p["pred"], "Tercera"), f1_fabrica=est.f1_clase(p["y"], p["pred"], "Fabrica")))
    d = pd.DataFrame(filas)
    if len(d) and "ninguno" in set(d["balanceo"]):
        b0 = d[d["balanceo"] == "ninguno"].iloc[0]
        for c in ("f1_macro", "f1_tercera", "f1_fabrica"):
            d[f"delta_{c}_pp"] = 100 * (d[c] - b0[c])
    return d.to_dict("records")


def e6_perturbaciones(control: pd.DataFrame, perturbadas: dict, ctx: pd.DataFrame, u, B=None) -> list:
    """Exploratorio (validación): ΔF1 macro y proporción de frutos que conservan la categoría bajo perturbaciones leves de luminancia."""
    c0 = clasificar_hibrido(control, ctx, u)
    f0 = est.ic_estratificado(c0["y"], c0["pred"].fillna("sin_categoria"), "f1_macro", B)["estimado"]
    filas = []
    for nombre, v in perturbadas.items():
        t = clasificar_hibrido(v, ctx, u).merge(c0[["id_fruto", "pred"]], on="id_fruto", suffixes=("", "_ctrl"))
        f1 = est.ic_estratificado(t["y"], t["pred"].fillna("sin_categoria"), "f1_macro", B)
        filas.append(dict(perturbacion=nombre, n=int(len(t)), f1_macro=f1["estimado"], delta_f1=f1["estimado"] - f0,
                          conserva_categoria=float((t["pred"].fillna("-") == t["pred_ctrl"].fillna("-")).mean())))
    return filas


def validez_atributos(t: pd.DataFrame, u) -> dict:
    """¿Los atributos que alimentan la regla concuerdan con el panel? (misma auditoría que el sprint final, ahora con la segmentación
    neuronal). ρ de Spearman del área de defecto con la severidad del panel (global y dentro de Fábrica), AUC de P_am frente al
    color del panel y % de cada categoría que la regla envía a Fábrica."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    out = {}
    s = t[["A_def_max", "severidad_defecto_panel"]].dropna()
    if len(s) > 5 and s.nunique().min() > 1:
        out["rho_defecto_panel"] = float(spearmanr(s["A_def_max"], s["severidad_defecto_panel"])[0])
    f = t[t["y"] == "Fabrica"][["A_def_max", "severidad_defecto_panel"]].dropna()
    if len(f) > 5 and f.nunique().min() > 1:
        out["rho_defecto_panel_fabrica"] = float(spearmanr(f["A_def_max"], f["severidad_defecto_panel"])[0])
    c = t[["p_amarillo", "color_panel"]].dropna()
    no_verde = c["color_panel"].astype(str) != "verde"
    if 0 < no_verde.sum() < len(c):
        out["auc_pam_color_panel"] = float(roc_auc_score(no_verde, c["p_amarillo"]))
    gate = rc.es_fabrica_regla(t, u)
    out["pct_regla_fabrica_por_categoria"] = {k: float(100 * gate[(t["y"] == k).to_numpy()].mean()) for k in C.CATEGORIAS if (t["y"] == k).any()}
    return out


def sobreajuste_directo(resumen: dict) -> dict:
    """Brecha entrenamiento-validación de la semilla mediana (pérdida y F1) y variabilidad entre semillas."""
    cur = pd.DataFrame(resumen.get("curvas_semilla_mediana", []))
    if cur.empty:
        return dict(disponible=False)
    k = int(cur["loss_val"].idxmin())
    return dict(disponible=True, epocas=int(len(cur)), mejor_epoca=int(cur.loc[k, "epoca"]), loss_train=float(cur.loc[k, "loss_train"]),
                loss_val=float(cur.loc[k, "loss_val"]), brecha_loss=float(cur.loc[k, "loss_val"] - cur.loc[k, "loss_train"]),
                f1_val_mejor_epoca=float(cur.loc[k, "f1_val"]), f1_val_semillas=[s["val_f1_macro"] for s in resumen.get("semillas", [])],
                f1_val_std=resumen.get("val_f1_macro_std"))


def segmentacion_validacion() -> dict:
    """IoU/Dice de validación de los candidatos de segmentación (neuronales y convencional) y el modelo elegido de cada tarea."""
    from src import segmentacion as sg
    out = {}
    for tarea in ("fruto", "defectos"):
        d = sg.DIR_SEG / tarea
        trials = [pd.read_csv(p) for p in sorted(d.glob("trials_*.csv"))] + ([pd.read_csv(d / "convencional" / "trials.csv")]
                                                                           if (d / "convencional" / "trials.csv").exists() else [])
        if trials:
            cols = [c for c in ("nombre", "familia", "iou_medio", "dice_medio", "iou_p10", "latencia_ms_mediana", "map50_mascara") if c in pd.concat(trials)]
            out[tarea] = dict(candidatos=pd.concat(trials, ignore_index=True)[cols].to_dict("records"))
        for f, k in ((d / "modelo_elegido.json", "elegido"), (d / "convencional" / "modelo_elegido.json", "elegido_convencional")):
            if f.exists():
                out.setdefault(tarea, {})[k] = json.loads(f.read_text(encoding="utf-8"))["elegido"]
    return out


# ------------------------------------------------------------------------------------ principal
def analizar(procesados: Path = ROOT / "data" / "processed", raw: Path = ROOT / "data" / "raw", hibrido_test: str = "neuronal_final",
             convencional_test: str = "convencional_final", directo: str = "directo_ninguno", B: int | None = None, n_perm: int | None = None,
             verbose: bool = True) -> dict:
    B = int(B or C.EST["bootstrap_B"])
    ctx = cargar_contexto(procesados, raw)
    part = cargar_particion(procesados)
    meta = cargar_meta(procesados)
    u = rc.cargar_umbrales()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = dict(run_id=run_id, fecha=datetime.now().isoformat(timespec="seconds"), plan="v7", huella_particion=huella_particion(part),
               particion_provisional=bool(meta.get("provisional", True)), config_hash=C.hash_config(),
               umbrales=dict(theta_def=u.theta_def, h_am=u.h_am, p_am=u.p_am, congelados=rc.RUTA_UMBRALES.exists()),
               n_por_subconjunto=ctx["subset"].value_counts().to_dict(), B=B)
    val = ctx[ctx["subset"] == "val"]

    # ---- DESARROLLO (validación): estimaciones preliminares, sin decisión de hipótesis
    des = dict(segmentacion=segmentacion_validacion())
    vn, vc = leer_vistas("neuronal_base", "val"), leer_vistas("convencional_base", "val")
    pdv = leer_directo(directo, "pred_val.csv")
    if vn is not None:
        t = clasificar_hibrido(vn, val, u)
        des["hibrido_val"] = desempeno(t, B)
        des["validez_atributos_neuronales"] = validez_atributos(t, u)
        des["E2"] = e2_vistas(vn, val, u, B)
        des["latencia_hibrido"] = _latencia(vn)
        if vc is not None:
            des["E1"] = e1_segmentacion(vc, vn, val, u, B)
        if pdv is not None:
            des["E3"] = e3_arquitecturas(vn, pdv, val, u, B, n_perm)
    e4 = {k: leer_vistas(n, "val") for k, n in VARIANTES_E4.items()}
    e4 = {k: v for k, v in e4.items() if v is not None}
    des["E4"] = e4_preprocesamiento(e4, val, u, B) if len(e4) >= 2 else []
    e5 = {b: leer_directo(f"directo_{b}", "pred_val.csv") for b in BALANCEOS}
    e5 = {b: p for b, p in e5.items() if p is not None}
    des["E5"] = e5_balanceo(e5, B) if e5 else []
    e6 = {p: leer_vistas(f"neuronal_e6_{p}", "val") for p in PERTURBACIONES}
    e6 = {p: v for p, v in e6.items() if v is not None}
    des["E6"] = e6_perturbaciones(vn, e6, val, u, B) if (vn is not None and e6) else []
    res_dir = DIR_DIR / directo / "resumen.json"
    if res_dir.exists():
        rd = json.loads(res_dir.read_text(encoding="utf-8"))
        des["directo"] = {k: v for k, v in rd.items() if k != "curvas_semilla_mediana"}
        des["sobreajuste_directo"] = sobreajuste_directo(rd)
        if pdv is not None:
            des["directo_val"] = desempeno(pdv.merge(val[["id_fruto"]], on="id_fruto"), B)
    out["desarrollo"] = des

    # ---- PRUEBA (UNA vez; con huella verificada)
    prueba = dict(disponible=False)
    vt = leer_vistas(hibrido_test, "test")
    if vt is not None:
        chk = protocolo.verificar_artefacto(f"hibrido_{hibrido_test}_test", DIR_INF / hibrido_test / "vistas_test.csv")
        test = ctx[ctx["subset"] == "test"]
        h5 = clasificar_hibrido(vt, test, u)
        h1 = clasificar_hibrido(vt, test, u, ["0"])
        m = h5.merge(h1[["id_fruto", "pred"]], on="id_fruto", suffixes=("", "_1"))
        vct = leer_vistas(convencional_test, "test")
        d_conv = None
        if vct is not None:
            protocolo.verificar_artefacto(f"hibrido_{convencional_test}_test", DIR_INF / convencional_test / "vistas_test.csv")
            tc = at.agregar_tabla(vct, u)[["id_fruto", "d_est_mm"]].rename(columns={"d_est_mm": "d_conv_mm"})
            m = m.merge(tc, on="id_fruto", how="left")
            d_conv = m["d_conv_mm"].to_numpy()
        dt = leer_directo(directo, "pred_test.csv")
        pred_d = None
        if dt is not None:
            m = m.merge(dt[["id_fruto", "pred"]].rename(columns={"pred": "pred_directo"}), on="id_fruto", how="left").dropna(subset=["pred_directo"])
            pred_d = m["pred_directo"].to_numpy()
            d_conv = m["d_conv_mm"].to_numpy() if "d_conv_mm" in m else None
        ops = None
        try:
            from src import operarios as op
            ops = op.resumen(op.cargar_operarios(), m["id_fruto"], m["y"].to_numpy())
        except (SystemExit, FileNotFoundError, KeyError):
            ops = None
        preds_ops = ops["preds"] if ops and ops["suficientes"] else {}
        pred5 = m["pred"].fillna("sin_categoria").to_numpy()
        c = ct.evaluar(m["y"].to_numpy(), pred5, m["pred_1"].fillna("sin_categoria").to_numpy(), pred_d, d_conv, m["d_est_mm"].to_numpy(),
                       m["calibre_mm_ref"].to_numpy(), preds_ops, B)
        prev = None
        meta_prev = procesados / "prevalencia_natural.json"
        if meta_prev.exists():
            prev = est.metricas_ponderadas(m["y"], pred5, json.loads(meta_prev.read_text(encoding="utf-8")))
        labs = C.CATEGORIAS
        cm = est.matriz_confusion_idx(est._a_indices(m["y"], labs), est._a_indices(pred5, labs), len(labs))
        prueba = dict(disponible=True, n=int(len(m)), huella=chk, contrastes=c, por_categoria=ct.por_categoria(m["y"], pred5).to_dict("records"),
                      matriz_confusion=dict(labels=labs + ["otro"], matriz=cm.tolist()), prevalencia_natural=prev,
                      kappa_ponderado_calibre=est.kappa_ponderado_calibre(m["y"], pred5),
                      lote_reservado=ct.por_lote_reservado(m["y"], pred5, m["id_fruto"], m.loc[m["reservado"] == 1, "id_fruto"]),
                      operarios=None if ops is None else {k: v for k, v in ops.items() if k != "preds"},
                      latencia_hibrido=_latencia(vt), latencia_directo_ms=float(dt["t_ms"].median()) if dt is not None and "t_ms" in dt else None,
                      errores=m.loc[m["y"] != m["pred"], ["id_fruto", "y", "pred", "d_est_mm", "calibre_mm_ref", "severidad_max", "p_amarillo",
                                                         "motivo_fabrica"]].head(40).to_dict("records"))
    out["prueba"] = prueba

    d = DIR_RES / run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "resultados.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=_json), encoding="utf-8")
    (d / "resumen.txt").write_text(texto(out), encoding="utf-8")
    (DIR_RES / "ultimo.json").write_text(json.dumps(dict(run_id=run_id), indent=2), encoding="utf-8")
    if verbose:
        print(texto(out))
        print(f"\nResultados -> {d / 'resultados.json'}")
    return out


def _f(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f"{x:.{nd}f}" if isinstance(x, (float, np.floating)) else str(x))


def texto(r: dict) -> str:
    """Resumen legible de una corrida (lo que va al Capítulo III)."""
    D, P = r["desarrollo"], r["prueba"]
    L = [f"ANÁLISIS DE EXPERIMENTOS (plan v7) - corrida {r['run_id']} | partición {r['huella_particion']} | B = {r['B']}", "",
         "== DESARROLLO (validación; preliminar, sin decisión de hipótesis) =="]
    for tarea, s in D.get("segmentacion", {}).items():
        for c in s.get("candidatos", []):
            L.append(f"  segmentación {tarea} · {c.get('nombre')}: IoU {_f(c.get('iou_medio'))}, Dice {_f(c.get('dice_medio'))}")
    if "hibrido_val" in D:
        h = D["hibrido_val"]
        L.append(f"  Híbrido (5 vistas): F1 macro {_f(h['f1_macro']['estimado'])} {tuple(round(x, 3) for x in h['f1_macro']['ic'])}; "
                 f"recall Fábrica {_f(h['recall_fabrica']['estimado'])}; frutos sin categoría (sin escala px→mm): {h['sin_categoria']}/{h['n']}")
        L.append(f"  Validez de atributos (segmentación neuronal): {json.dumps(D.get('validez_atributos_neuronales', {}), ensure_ascii=False, default=_json)}")
    if "E1" in D:
        e = D["E1"]
        L.append(f"  E1: " + (f"MAE convencional {_f(e.get('mae_conv'))} mm, neuronal {_f(e.get('mae_prop'))} mm, Δ {_f(e.get('diferencia_mm'))} mm "
                              f"(p sup {_f(e.get('p_superioridad'), 4)}, p umbral {_f(e.get('p_umbral'), 4)}; n = {e.get('n')})"
                              if e.get("estado") != "sin evidencia" else f"sin evidencia ({e.get('motivo')})"))
    if "E2" in D:
        e = D["E2"]
        L.append(f"  E2: recall Fábrica 5 vistas {_f(e.get('recall_5vistas'))} vs 1 vista {_f(e.get('recall_1vista'))}; Δ {_f(e.get('diferencia_pp'), 1)} pp "
                 f"[{_f(100 * e.get('ic_inf', np.nan), 1)}; {_f(100 * e.get('ic_sup', np.nan), 1)}]; McNemar p {_f(e.get('p'), 4)}")
    if "E3" in D:
        e = D["E3"]
        L.append(f"  E3: F1 híbrido {_f(e['f1_hibrido'])} vs directo {_f(e['f1_directo'])}; Δ {_f(e['diferencia'])} [{_f(e['ic_inf'])}; {_f(e['ic_sup'])}]; "
                 f"permutación p {_f(e['p'], 4)}")
    if "directo_val" in D:
        L.append(f"  Clasificador directo: F1 macro val {_f(D['directo_val']['f1_macro']['estimado'])}")
    for k in ("E4", "E5", "E6"):
        for f in D.get(k, []):
            L.append(f"  {k}: " + ", ".join(f"{a}={_f(b) if isinstance(b, float) else b}" for a, b in f.items()))
    L += ["", "== PRUEBA (confirmatoria, una sola vez) =="]
    if not P.get("disponible"):
        L.append("  no disponible (aún no se congeló ni se evaluó la prueba)")
    else:
        c = P["contrastes"]
        L.append(f"  HG: F1 macro {_f(c['HG']['f1_macro'])} [{_f(c['HG']['ic_inf'])}; {_f(c['HG']['ic_sup'])}] -> {'se acepta' if c['HG']['acepta'] else 'no se acepta'}")
        for k in ("H1", "H2", "H3", "H4"):
            dec = c["decision"][k]
            L.append(f"  {k}: p = {_f(c[k].get('p'), 4)} -> {dec['estado']}")
    return "\n".join(L)


def _latencia(v: pd.DataFrame) -> dict:
    if "t_total_ms" not in v:
        return dict(mediana_ms=None, p95_ms=None)
    t = v.groupby("id_fruto")["t_total_ms"].sum()
    return dict(mediana_ms=float(t.median()), p95_ms=float(t.quantile(.95)), cumple=bool(t.median() <= C.EST["latencia_ms_max"]))


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, datetime)):
        return str(o)
    return str(o)


def cargar_ultimo() -> dict | None:
    p = DIR_RES / "ultimo.json"
    if not p.exists():
        return None
    r = DIR_RES / json.loads(p.read_text(encoding="utf-8"))["run_id"] / "resultados.json"
    return json.loads(r.read_text(encoding="utf-8")) if r.exists() else None


def congelar(directo: str, preproc: str = "ninguno", forzar: bool = False) -> dict:
    """Congela lo que se usará en la prueba: segmentación neuronal elegida (fruto y defectos), segmentación convencional elegida (E1),
    clasificador directo (semilla mediana) y huella de los umbrales de la regla."""
    from src import segmentacion as sg
    info = dict(preproc=preproc, plan="v7")
    for tarea in ("fruto", "defectos"):
        p = sg.DIR_SEG / tarea / "modelo_elegido.json"
        if p.exists():
            e = json.loads(p.read_text(encoding="utf-8"))["elegido"]
            info[f"segmentacion_{tarea}"] = dict(familia=e["familia"], pesos=e["pesos"], nombre=e["nombre"])
    if "segmentacion_fruto" not in info:
        raise SystemExit("Falta el modelo de segmentación del fruto elegido (python src/segmentacion.py elegir --tarea fruto).")
    pc = sg.DIR_SEG / "fruto" / "convencional" / "modelo_elegido.json"
    if not pc.exists():
        raise SystemExit("Falta la segmentación convencional elegida para E1 (python src/segmentacion_convencional.py buscar).")
    info["segmentacion_convencional"] = json.loads(pc.read_text(encoding="utf-8"))["elegido"]
    r = DIR_DIR / directo / "resumen.json"
    if not r.exists():
        raise SystemExit(f"Falta {r}: entrene el clasificador directo (python src/entrenar_directo.py buscar).")
    rd = json.loads(r.read_text(encoding="utf-8"))
    info["directo"] = dict(nombre=directo, pesos=rd["pesos_elegidos"], semilla_mediana=rd["semilla_mediana"], hp=rd["hp"])
    rc.cargar_umbrales(exigir_congelados=True)
    info["umbrales_huella"] = json.loads(rc.RUTA_UMBRALES.read_text(encoding="utf-8")).get("huella")
    return protocolo.congelar_modelos(info, forzar)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("accion", choices=["analizar", "congelar"])
    ap.add_argument("--hibrido", default="neuronal_final")
    ap.add_argument("--convencional", default="convencional_final")
    ap.add_argument("--directo", default="directo_ninguno")
    ap.add_argument("--preproc", default="ninguno")
    ap.add_argument("--procesados", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--B", type=int, default=None)
    ap.add_argument("--forzar", action="store_true")
    a = ap.parse_args()
    if a.accion == "congelar":
        print(json.dumps(congelar(a.directo, a.preproc, a.forzar), indent=2, default=str))
    else:
        analizar(a.procesados, a.raw, a.hibrido, a.convencional, a.directo, a.B)
