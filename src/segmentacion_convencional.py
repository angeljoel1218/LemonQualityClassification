"""
segmentacion_convencional.py
----------------------------
Segmentación CONVENCIONAL del fruto: el comparador de H1 en el experimento E1 (Plan de tesis v7, sección 4.5 y Tabla 4.4).

    Conversión a CIELAB -> umbral de Otsu sobre el canal con mayor contraste frente al fondo -> apertura y cierre morfológicos ->
    relleno de huecos -> selección del mayor componente conexo (ponderado por su cercanía al centro, para descartar la carta de color
    o el patrón de escala si aparecen en el encuadre).

Ajuste equitativo (plan v7): los parámetros (canal de color y tamaño del elemento estructurante) se eligen SOLO con validación, con un
presupuesto de hasta 8 configuraciones, igual que el modelo neuronal, y con el mismo criterio de selección (IoU medio de la máscara
del fruto frente al contorno anotado). La tasa de fallos de segmentación se reporta por separado.

`ModeloConvencional` expone la misma interfaz que los modelos neuronales (`predecir(img) -> [dict(clase, mascara, score)]`), de modo
que `inferir_hibrido.py` produce los dos brazos de E1 con el MISMO código de calibración y de cálculo del diámetro.

Uso:
    python src/segmentacion_convencional.py buscar            # requiere contornos anotados (data/anotaciones/fruto) y la partición
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src import segmentacion as sg  # noqa: E402
from src.features_imagen import a_lab  # noqa: E402

CANALES = ("deltaE", "L", "a", "b", "saturacion")
APERTURAS = (3, 5, 7, 9)
DIR_CONV = sg.DIR_SEG / "fruto" / "convencional"
POR_DEFECTO = dict(canal="deltaE", apertura=5, cierre=15, borde=12, min_frac_area=0.01)


def _canal(img_bgr: np.ndarray, lab: np.ndarray, canal: str, borde: int) -> np.ndarray:
    """Imagen 8 bits del contraste fruto-fondo en el canal pedido (diferencia absoluta respecto de la mediana del borde)."""
    def mediana_borde(x):
        b = np.concatenate([x[:borde].ravel(), x[-borde:].ravel(), x[:, :borde].ravel(), x[:, -borde:].ravel()])
        return np.median(b)
    if canal == "deltaE":
        fondo = np.array([mediana_borde(lab[..., k]) for k in range(3)])
        d = np.linalg.norm(lab - fondo, axis=2)
    elif canal in ("L", "a", "b"):
        x = lab[..., "Lab".index(canal)]
        d = np.abs(x - mediana_borde(x))
    elif canal == "saturacion":
        s = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32) / 4.0       # 0..64, escala comparable con ΔE
        d = np.abs(s - mediana_borde(s))
    else:
        raise ValueError(f"canal desconocido: {canal}. Opciones: {CANALES}")
    return cv2.GaussianBlur(np.clip(d * 4, 0, 255).astype(np.uint8), (5, 5), 0)


def _rellenar(m: np.ndarray) -> np.ndarray:
    """Relleno de huecos: todo lo que no es fondo alcanzable desde el borde pasa a ser objeto."""
    h, w = m.shape
    flood = np.pad(m, 1).copy()
    mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, mask, (0, 0), 255)
    return m | cv2.bitwise_not(flood[1:-1, 1:-1])


def segmentar(img_bgr: np.ndarray, canal: str = "deltaE", apertura: int = 5, cierre: int = 15, borde: int = 12,
              min_frac_area: float = 0.01) -> np.ndarray | None:
    """Máscara 0/255 del fruto con el procedimiento convencional, o None si no se encuentra un objeto suficientemente grande."""
    lab = a_lab(img_bgr)
    x8 = _canal(img_bgr, lab, canal, borde)
    _, m = cv2.threshold(x8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ee = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k), int(k)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ee(apertura))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ee(cierre))
    m = _rellenar(m)
    n, lab_cc, st, cen = cv2.connectedComponentsWithStats(m, 8)
    h, w = m.shape
    diag = float(np.hypot(h, w))
    mejor, mejor_score = 0, 0.0
    for k in range(1, n):
        area = st[k, cv2.CC_STAT_AREA]
        if area < min_frac_area * h * w:
            continue
        d = np.hypot(cen[k][0] - w / 2, cen[k][1] - h / 2)
        score = area * np.exp(-(d / (0.35 * diag)) ** 2)
        if score > mejor_score:
            mejor, mejor_score = k, score
    return ((lab_cc == mejor).astype(np.uint8) * 255) if mejor else None


class ModeloConvencional:
    """Misma interfaz que los modelos neuronales de `segmentacion.py`."""
    familia = "convencional"

    def __init__(self, **params):
        self.params = {**POR_DEFECTO, **params}

    def predecir(self, img_bgr: np.ndarray) -> list:
        m = segmentar(img_bgr, **self.params)
        return [] if m is None else [dict(clase=0, mascara=m, score=1.0)]


def espacio(n: int | None = None, semilla: int | None = None) -> list:
    """Hasta `n` (8) configuraciones distintas de (canal, apertura), muestreadas sin reposición de la rejilla 5 × 4; la primera es la de
    trabajo (ΔE, 5) para que la búsqueda nunca termine por debajo de no ajustar."""
    n = int(n or C.CFG["busqueda"]["configs_segmentacion_convencional"])
    semilla = C.CFG["busqueda"]["semilla_busqueda"] if semilla is None else semilla
    rejilla = [(c, a) for c in CANALES for a in APERTURAS if (c, a) != ("deltaE", 5)]
    rng = np.random.default_rng(semilla)
    elegidas = [rejilla[i] for i in rng.permutation(len(rejilla))[: n - 1]]
    return [dict(POR_DEFECTO)] + [dict(POR_DEFECTO, canal=c, apertura=a) for c, a in elegidas]


def buscar(n_configs: int | None = None, procesados: Path = ROOT / "data" / "processed", max_imgs: int | None = None) -> dict:
    """Evalúa cada configuración en las imágenes de VALIDACIÓN con contorno anotado (IoU, Dice, tasa de fallos) y congela la elegida."""
    if not (sg.DIR_YOLO / "fruto" / "images" / "val").exists():
        sg.preparar_dataset("fruto", procesados)
    DIR_CONV.mkdir(parents=True, exist_ok=True)
    filas = []
    for i, hp in enumerate(espacio(n_configs)):
        m = sg.evaluar_en_validacion(ModeloConvencional(**hp), "fruto", max_imgs)
        filas.append(dict(nombre=f"convencional_cfg{i}", familia="convencional", **hp, **m))
        pd.DataFrame(filas).to_csv(DIR_CONV / "trials.csv", index=False)
    t = pd.DataFrame(filas).sort_values(["iou_medio", "latencia_ms_mediana"], ascending=[False, True])
    elegido = t.iloc[0].to_dict()
    params = {k: elegido[k] for k in POR_DEFECTO}
    params["apertura"], params["cierre"], params["borde"] = int(params["apertura"]), int(params["cierre"]), int(params["borde"])
    doc = dict(elegido=dict(nombre=elegido["nombre"], familia="convencional", params=params, iou_medio=elegido["iou_medio"],
                            dice_medio=elegido["dice_medio"]), criterio="mayor IoU medio de la máscara del fruto en validación",
               fecha=datetime.now().isoformat(timespec="seconds"))
    (DIR_CONV / "modelo_elegido.json").write_text(json.dumps(doc, indent=2, default=float), encoding="utf-8")
    return doc


def cargar_elegido() -> ModeloConvencional:
    """La configuración congelada con validación; si aún no se buscó, la de trabajo (y se avisa)."""
    ruta = DIR_CONV / "modelo_elegido.json"
    if not ruta.exists():
        print("AVISO: no hay configuración convencional elegida; se usa la de trabajo (ΔE, apertura 5). Ejecute `buscar`.")
        return ModeloConvencional()
    return ModeloConvencional(**json.loads(ruta.read_text(encoding="utf-8"))["elegido"]["params"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("accion", choices=["buscar"])
    ap.add_argument("--configs", type=int, default=None)
    ap.add_argument("--max-imgs", type=int, default=None)
    a = ap.parse_args()
    r = buscar(a.configs, max_imgs=a.max_imgs)
    print(json.dumps(r, indent=2, ensure_ascii=False, default=float))
