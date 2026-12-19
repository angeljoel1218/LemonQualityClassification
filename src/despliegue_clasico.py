"""
despliegue_clasico.py
---------------------
DESPLIEGUE MÍNIMO (último sprint, semana 14) del finalista clásico congelado. No es el sistema híbrido de la tesis (que necesita los pesos
de YOLOv8-seg y GPU): es la versión que hoy puede ejecutarse en una CPU de laboratorio, con las salvaguardas que pidieron los
experimentos de validación (docs/validacion_experimental.md):

    · vistas incompletas      con una o dos vistas el F1 macro cae ≈ 0,04-0,08 (X1)                     -> se deriva a revisión
    · escala fuera de rango   el modelo usa variables en píxeles; un cambio de distancia de cámara cambia categorías (X2)
                              -> alerta si el diámetro en px sale del rango de train (indica cámara movida o sesión no calibrada)
    · luminancia fuera de rango (E6)                                                        -> alerta
    · baja confianza          los frutos con P(máx) < umbral concentran el error (X4); el umbral se fija con train fuera de
                              pliegue para derivar a revisión ≈ 10 % de los frutos                                -> revisión manual

    python src/despliegue_clasico.py exportar                         (ajusta en train y guarda models/finalista_clasico.joblib + manifiesto)
    python src/despliegue_clasico.py clasificar --fruto LIM105        (desde data/processed/features_vistas.csv)
    python src/despliegue_clasico.py clasificar --imagenes v0.jpg v90.jpg v180.jpg v270.jpg ped.jpg

La salida es un JSON con la categoría, las probabilidades, la confianza, si va a revisión manual y las alertas de entrada.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import validacion_experimental as ve  # noqa: E402
from src.config import VISTAS, VISTAS_EQ  # noqa: E402
from src.extraer_features import cargar_cfg  # noqa: E402
from src.fe_columnas import crear_features_dominio  # noqa: E402

MODELOS = ROOT / "models"
RUTA_MODELO = MODELOS / "finalista_clasico.joblib"
RUTA_MANIFIESTO = MODELOS / "finalista_clasico_manifiesto.json"
RUTA_SALVAGUARDA = ROOT / "configs" / "salvaguarda_revision.json"     # sprint final (S7): salvaguarda elegida con train
COBERTURA_OBJETIVO = 0.90           # fracción de frutos que el sistema clasifica solo; el resto va a revisión manual


def _umbral_revision(cobertura: float = COBERTURA_OBJETIVO) -> tuple:
    """Umbral de confianza de la última corrida de validación experimental (train fuera de pliegue): nunca se elige con validación."""
    corridas = sorted((ROOT / "logs" / "validacion_runs").glob("*"))
    if not corridas:
        return 0.6, "por defecto (no hay corrida de validación experimental)"
    sel = pd.read_csv(corridas[-1] / "x4_prediccion_selectiva.csv")
    fila = sel[(sel.conjunto.str.startswith("train")) & np.isclose(sel.cobertura, cobertura)]
    return (float(fila.umbral_confianza.iat[0]), f"logs/validacion_runs/{corridas[-1].name} (train fuera de pliegue, cobertura {cobertura})") \
        if len(fila) else (0.6, "por defecto")


def exportar(procesados: Path = ROOT / "data" / "processed", destino: Path = RUTA_MODELO) -> dict:
    """Ajusta el finalista congelado SOLO con train (semilla 11, la del Sprint anterior) y guarda modelo + manifiesto con huellas."""
    fin, ctx, ctx_m = ve.cargar_finalista(), ve.contexto_agregacion(), ve.contexto_modelo()
    t = ve.tabla_modelo(ve.agregar(ve.cargar_vistas(procesados), ctx), procesados, ctx_m["cfg_fe"])
    tr, va = ve.dividir(t)
    cols = fin["columnas"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modelo = ve.construir(ve.spec_finalista(fin), fin["tau_fabrica"], 11, ctx_m).fit(tr[cols], tr["y"])
        val = ve.metricas(va["y"], modelo.predict(va[cols]))
    rangos = {c: [float(tr[c].quantile(0.005)), float(tr[c].quantile(0.995))] for c in ("diam_ecu_px", "area_px", "L_media", "b_media")}
    umbral, origen = _umbral_revision()
    salv = json.loads(RUTA_SALVAGUARDA.read_text(encoding="utf-8")) if RUTA_SALVAGUARDA.exists() else None
    if salv and salv.get("huella_finalista") == fin["huella"]:
        umbral, origen = float(salv["umbral_confianza"]), f"configs/{RUTA_SALVAGUARDA.name} (sprint final S7, elegida con train)"
    else:
        salv = None
    destino.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(modelo=modelo, columnas=cols), destino, compress=3)
    man = dict(nombre=fin["nombre"], huella_finalista=fin["huella"], tau_fabrica=fin["tau_fabrica"], columnas=cols,
               entrenado_con="train de la partición congelada", n_train=len(tr), huella_particion=ve.huella_particion(ve.fx.cargar_particion(procesados)),
               control_validacion=dict(f1_macro=round(val["f1_macro"], 4), recall_fabrica=round(val["recall_fabrica"], 4)),
               umbral_revision=umbral, umbral_revision_origen=origen,
               salvaguarda=(dict(tipo=salv["salvaguarda"], alfa=salv["alfa"], q_por_clase=salv["q_por_clase"]) if salv else None),
               rangos_train=rangos, vistas_requeridas=VISTAS,
               min_vistas_ecuatoriales=4, sha256_modelo=hashlib.sha256(destino.read_bytes()).hexdigest(),
               python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__)
    (destino.parent / RUTA_MANIFIESTO.name).write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    return man


class ClasificadorDesplegado:
    """Carga el modelo exportado, verifica su huella y clasifica un fruto a partir de sus filas por vista."""

    def __init__(self, ruta: Path = RUTA_MODELO, manifiesto: Path = RUTA_MANIFIESTO):
        self.man = json.loads(Path(manifiesto).read_text(encoding="utf-8"))
        if hashlib.sha256(Path(ruta).read_bytes()).hexdigest() != self.man["sha256_modelo"]:
            raise RuntimeError("La huella del modelo no coincide con el manifiesto: vuelva a exportar.")
        d = joblib.load(ruta)
        self.modelo, self.columnas = d["modelo"], d["columnas"]
        self.ctx = ve.contexto_agregacion()
        self.dominio = cargar_cfg()["dominio"]

    def validar(self, vistas: pd.DataFrame, fila: pd.Series) -> tuple:
        alertas, revision = [], False
        ok = vistas[vistas["seg_ok"].astype(bool)] if "seg_ok" in vistas else vistas
        presentes = set(ok["vista"].astype(str))
        faltan = [v for v in VISTAS if v not in presentes]
        n_eq = len(presentes & set(VISTAS_EQ))
        if faltan:
            alertas.append(f"vistas faltantes o sin segmentar: {', '.join(faltan)}")
        if n_eq < self.man["min_vistas_ecuatoriales"]:
            alertas.append(f"solo {n_eq} vistas ecuatoriales (mínimo {self.man['min_vistas_ecuatoriales']}): repetir la captura")
            revision = True
        for c, (lo, hi) in self.man["rangos_train"].items():
            v = fila.get(c, np.nan)
            if np.isfinite(v) and not (lo * 0.97 <= v <= hi * 1.03):
                causa = "distancia de cámara o calibración" if c in ("diam_ecu_px", "area_px") else "iluminación o balance de blancos"
                alertas.append(f"{c} = {v:.1f} fuera del rango de entrenamiento [{lo:.1f}; {hi:.1f}]: revisar {causa}")
                revision = True
        return alertas, revision

    def clasificar_vistas(self, vistas: pd.DataFrame) -> dict:
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            agregado = ve.agregar(vistas.assign(id_fruto=vistas["id_fruto"].iat[0] if "id_fruto" in vistas else "fruto",
                                                lote=vistas.get("lote", "-"), fecha=vistas.get("fecha", "-")), self.ctx)
            fila = crear_features_dominio(agregado, self.dominio).iloc[0]       # variables derivadas (conjuntos C y D), sin estado
            X = pd.DataFrame([fila])[self.columnas].astype(float)
            proba = self.modelo.predict_proba(X)[0]
            pred = str(self.modelo.predict(X)[0])
        clases = list(self.modelo.classes_)
        conf = float(proba.max())
        alertas, rev_entrada = self.validar(vistas, fila)
        rev_umbral = conf < self.man["umbral_revision"]
        salv = self.man.get("salvaguarda")
        plausibles, rev_conformal = None, False
        if salv:      # conjunto conformal por clase (Mondrian): categorías compatibles con el fruto con cobertura 1 - α en cada clase
            plausibles = [c for c, p in zip(clases, proba) if 1.0 - float(p) <= salv["q_por_clase"][c]]
            rev_conformal = not (plausibles == [pred]) or ("Fabrica" in plausibles and pred != "Fabrica")
        usa_umbral = (salv or {}).get("tipo", "umbral") in ("umbral", "combinado")
        usa_conformal = (salv or {}).get("tipo") in ("conformal", "combinado")
        rev_conf = (usa_umbral and rev_umbral) or (usa_conformal and rev_conformal)
        if usa_umbral and rev_umbral:
            alertas.append(f"confianza {conf:.2f} < {self.man['umbral_revision']:.2f}")
        if usa_conformal and rev_conformal:
            alertas.append(f"categorías plausibles {plausibles}: no hay una sola categoría compatible")
        out = dict(categoria=pred, probabilidades={c: round(float(p), 4) for c, p in zip(clases, proba)}, confianza=round(conf, 4),
                   revision_manual=bool(rev_entrada or rev_conf), alertas=alertas, modelo=self.man["huella_finalista"],
                   ms_agregacion_y_clasificacion=round((time.perf_counter() - t0) * 1000, 1))
        if plausibles is not None:
            out["categorias_plausibles"] = plausibles
        return out

    def clasificar_imagenes(self, rutas: dict) -> dict:
        """rutas = {'0': ..., '90': ..., '180': ..., '270': ..., 'pedunculo': ...} (segmentación clásica de respaldo, sin GPU)."""
        import cv2
        from src.features_imagen import PARAMS, features_vista
        t0 = time.perf_counter()
        filas = []
        for v, r in rutas.items():
            img = cv2.imread(str(r))
            filas.append(dict(vista=str(v), legible=img is not None, **(features_vista(img, p=PARAMS, h_am=self.ctx["u"].h_am)
                                                                         if img is not None else dict(seg_ok=False))))
        out = self.clasificar_vistas(pd.DataFrame(filas).assign(id_fruto="fruto", lote="-", fecha="-"))
        out["ms_total"] = round((time.perf_counter() - t0) * 1000, 1)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("exportar")
    c = sub.add_parser("clasificar")
    c.add_argument("--fruto")
    c.add_argument("--imagenes", nargs=5, metavar=("V0", "V90", "V180", "V270", "PED"))
    a = ap.parse_args()
    if a.cmd == "exportar":
        print(json.dumps(exportar(), indent=2, ensure_ascii=False))
    else:
        clf = ClasificadorDesplegado()
        if a.imagenes:
            print(json.dumps(clf.clasificar_imagenes(dict(zip(VISTAS, a.imagenes))), indent=2, ensure_ascii=False))
        else:
            v = ve.cargar_vistas(ROOT / "data" / "processed")
            print(json.dumps(clf.clasificar_vistas(v[v.id_fruto == a.fruto]), indent=2, ensure_ascii=False))
