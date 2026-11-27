"""
modelo_jerarquico.py
--------------------
Arquitectura alternativa para el track clásico (mejora del modelo, docs/mejora_modelo.md): clasificador en DOS ETAPAS que imita,
con modelos aprendidos, la regla jerárquica del plan (secciones 4.5 y 4.6.2):

    etapa 1  ¿Fábrica o no?   usa solo variables de DEFECTO, COLOR y TEXTURA (lo que decide Fábrica en la regla)
    etapa 2  categoría por calibre entre Extra / Primera / Segunda / Tercera, usando solo variables de GEOMETRÍA y
             solo los frutos que no son Fábrica (lo que decide la categoría cuando no hay defecto ni sobremadurez)

A diferencia de un clasificador plano (una sola función sobre todas las variables), cada etapa solo ve las variables que la
regla comercial considera relevantes para su decisión. Es el análogo clásico de la comparación "arquitectura desacoplada por
atributos frente a clasificador directo" de H3 (E2) y sirve para comprobar si esa estructura aporta antes de disponer de GPU
e imágenes. No sustituye al sistema híbrido del plan (segmentación neuronal + atributos analíticos + regla determinista).

Todo el ajuste (imputación, escalado y modelos) ocurre dentro de `fit` con los datos recibidos: en validación cruzada solo ve el
pliegue de entrenamiento, así que no hay fuga.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.fe_columnas import DIMENSIONES, COLS_DEPENDEN_DE_MM


def grupos_jerarquico(columnas, incluir_mm: bool = False):
    """Reparte las columnas disponibles entre la etapa 1 (defecto/color/textura) y la etapa 2 (calibre/forma)."""
    gate_dims = DIMENSIONES["Defecto"] + DIMENSIONES["Color"] + DIMENSIONES["Textura"]
    calib_dims = DIMENSIONES["Calibre"] + DIMENSIONES["Forma"]
    cols = [c for c in columnas if incluir_mm or c not in COLS_DEPENDEN_DE_MM]
    return [c for c in cols if c in gate_dims], [c for c in cols if c in calib_dims]


def _modelo(nombre: str, semilla: int):
    from src.fe_pipeline import crear_modelo           # import local: evita ciclos de importación
    return crear_modelo(nombre, semilla, {})


def _pipe(nombre: str, semilla: int) -> Pipeline:
    return Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("esc", StandardScaler()), ("clf", _modelo(nombre, semilla))])


class ClasificadorJerarquico(ClassifierMixin, BaseEstimator):
    """Fábrica vs resto (etapa 1) y calibre entre las otras cuatro categorías (etapa 2). `fit` y `predict` reciben un DataFrame
    con las columnas indicadas en `cols_gate` y `cols_calibre`."""

    def __init__(self, cols_gate, cols_calibre, base_gate="rf", base_calibre="rf", positivo="Fabrica", semilla=0):
        self.cols_gate, self.cols_calibre = cols_gate, cols_calibre
        self.base_gate, self.base_calibre = base_gate, base_calibre
        self.positivo, self.semilla = positivo, semilla

    def fit(self, X, y):
        X, y = pd.DataFrame(X), np.asarray(y)
        self.classes_ = np.unique(y)
        es_pos = y == self.positivo
        self.gate_ = _pipe(self.base_gate, self.semilla).fit(X[list(self.cols_gate)], es_pos) if 0 < es_pos.sum() < len(y) else None
        self.gate_const_ = float(es_pos.mean())                      # etapa 1 degenerada (una sola clase): probabilidad constante
        resto = ~es_pos
        yc = y[resto]
        self.cal_clases_ = np.unique(yc)
        self.cal_ = (_pipe(self.base_calibre, self.semilla).fit(X.loc[resto, list(self.cols_calibre)], yc)
                     if len(self.cal_clases_) > 1 else None)
        return self

    def _p_fabrica(self, X):
        if self.gate_ is None:
            return np.full(len(X), self.gate_const_)
        p = self.gate_.predict_proba(X[list(self.cols_gate)])
        return p[:, list(self.gate_.classes_).index(True)]

    def predict_proba(self, X):
        X = pd.DataFrame(X)
        pf = self._p_fabrica(X)
        if self.cal_ is None:
            pc = np.ones((len(X), len(self.cal_clases_)))
        else:
            pc = self.cal_.predict_proba(X[list(self.cols_calibre)])
        out = np.zeros((len(X), len(self.classes_)))
        for j, c in enumerate(self.classes_):
            if c == self.positivo:
                out[:, j] = pf
            else:
                k = list(self.cal_clases_).index(c) if c in self.cal_clases_ else None
                out[:, j] = (1.0 - pf) * (pc[:, k] if k is not None else 0.0)
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
