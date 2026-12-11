"""
validacion_experimental_figuras.py
------------------
Figuras del Sprint 4 a partir de una corrida de `src/validacion_experimental.py` (lee solo los CSV/JSON de logs/validacion_runs/<corrida>/).

    fig_ablacion_componentes.png     Δ F1 macro y Δ recall de Fábrica de cada variante frente al finalista (CV, IC 95 % corregido)
    fig_ablacion_vistas.png       E2/E2b: F1 macro y recall de Fábrica según el número de vistas (reentrenado vs. solo inferencia)
    fig_robustez_entradas.png     deterioro controlado de validación (modelo congelado)
    fig_confusion_finalista.png    matrices de confusión (train fuera de pliegue y validación)
    fig_slicing_errores.png      exactitud por segmento con IC de Wilson
    fig_confianza_revision.png    exactitud por nivel de confianza y predicción selectiva

Uso: python src/validacion_experimental_figuras.py [carpeta_corrida]      (por defecto, la última)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# paleta de referencia (validada para daltonismo en pares adyacentes): azul, naranja, aqua; tintas de texto neutras
AZUL, NARANJA, AQUA = "#257de0", "#f47230", "#00b894"
TXT, TXT2, REJ, NEUTRO = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
REF = "Finalista S6 (referencia)"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": NEUTRO, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": TXT, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": REJ, "grid.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 160, "figure.facecolor": "white"})


def _guardar(fig, ruta: Path):
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)


def fig_ablacion_componentes(d: Path, out: Path):
    c = pd.read_csv(d / "x1_comparacion_cv.csv")
    res = pd.read_csv(d / "x1_ablacion_resumen.csv").set_index("variante")
    c = c[c.evaluacion == "reentrenada"]
    orden = [v for v in res.index if v != REF and v in set(c.variante)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 0.36 * len(orden) + 1.4), sharey=True)
    for ax, (m, tit) in zip(axs, (("f1_macro", "Δ F1 macro"), ("recall_fabrica", "Δ recall de Fábrica"))):
        s = c[c.metrica == m].set_index("variante").loc[orden]
        y = np.arange(len(orden))[::-1]
        col = np.where(s["ic_sup"] < 0, NARANJA, AZUL)
        ax.hlines(y, s["ic_inf"], s["ic_sup"], color=col, lw=2)
        ax.scatter(s["dif"], y, color=col, s=36, zorder=3, edgecolor="white", linewidth=1.5)
        ax.axvline(0, color=TXT2, lw=1)
        ax.set_yticks(y, orden)
        ax.set_title(tit, loc="left")
        ax.set_xlabel("variante − finalista (CV 5 × 3, IC 95 % corregido)")
        ax.grid(axis="y", visible=False)
        bloques = res.loc[orden, "bloque"].to_numpy()
        for i in range(1, len(orden)):
            if bloques[i] != bloques[i - 1]:
                ax.axhline(y[i] + 0.5, color=REJ, lw=1)
    axs[0].text(0.0, -0.13 - 0.02 * (14 / max(len(orden), 1)), "Naranja: el IC 95 % queda entero por debajo de cero (el componente aporta).",
                transform=axs[0].transAxes, color=TXT2, fontsize=8)
    fig.suptitle("X1 · Ablación de componentes del finalista", x=0.01, ha="left", fontweight="bold", color=TXT)
    _guardar(fig, out / "fig_ablacion_componentes.png")


def fig_ablacion_vistas(d: Path, out: Path):
    r = pd.read_csv(d / "x1_ablacion_resumen.csv")
    nviews = {"Vistas: 1 vista ecuatorial (0°)": 1, "Vistas: 2 ortogonales (0°, 90°)": 2, "Vistas: 4 ecuatoriales (sin pedúnculo)": 4, REF: 5,
              "Inferencia con 1 vista (0°) (modelo de 5 vistas)": 1, "Inferencia con 2 ortogonales (modelo de 5 vistas)": 2,
              "Inferencia con 4 ecuatoriales (modelo de 5 vistas)": 4}
    r = r[r.variante.isin(nviews)].assign(n=lambda x: x.variante.map(nviews))
    ped = pd.read_csv(d / "x1_ablacion_resumen.csv").set_index("variante")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (m, tit) in zip(axs, (("cv_f1_macro", "F1 macro"), ("cv_recall_fabrica", "Recall de Fábrica (H2)"))):
        ref = r[r.variante == REF][m].iat[0]
        for lab, col, filtro in (("reentrenado con esas vistas (E2b)", AZUL, r.variante.str.startswith("Vistas") | (r.variante == REF)),
                                 ("modelo de 5 vistas, inferencia con menos (E2)", NARANJA, r.variante.str.startswith("Inferencia") | (r.variante == REF))):
            s = r[filtro].sort_values("n")
            ax.plot(s["n"], s[m], color=col, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=lab)
        if "Vistas: 0° + pedúnculo" in ped.index:
            ax.scatter([2], [ped.loc["Vistas: 0° + pedúnculo", m]], marker="D", color=AQUA, s=40, zorder=4, edgecolor="white",
                       label="reentrenado 0° + pedúnculo")
        ax.axhline(ref, color=NEUTRO, lw=1, ls="--")
        ax.set_xticks([1, 2, 4, 5], ["1 (0°)", "2", "4 ecuat.", "5 (+ped.)"])
        ax.set_xlabel("vistas por fruto")
        ax.set_title(tit, loc="left")
    axs[0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle("X1 · ¿Cuánto aportan las vistas? (CV sobre train, 5 pliegues × 3 semillas)", x=0.01, ha="left", fontweight="bold", color=TXT)
    fig.tight_layout()
    _guardar(fig, out / "fig_ablacion_vistas.png")


def fig_robustez_entradas(d: Path, out: Path):
    t = pd.read_csv(d / "x2_robustez.csv")
    ref = t[t.familia == "Referencia"].iloc[0]
    fams = [("Escala de cámara", "factor de escala (1 = sin cambio)", 1.0), ("Luminancia L* (E6)", "Δ L*", 0.0),
            ("Dominante b*", "Δ b*", 0.0), ("Detección de defectos", "factor sobre el área de defecto detectada", 1.0),
            ("Ruido de medición", "σ (× DE de train)", 0.0), ("Vistas perdidas al azar", "vistas perdidas por fruto", 0.0)]
    fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for ax, (fam, xl, x0) in zip(axs.ravel(), fams):
        s = pd.concat([t[t.familia == fam], pd.DataFrame([dict(magnitud=x0, f1_macro=ref.f1_macro, recall_fabrica=ref.recall_fabrica,
                                                               f1_macro_p05=ref.f1_macro, f1_macro_p95=ref.f1_macro)])]).sort_values("magnitud")
        if (s.f1_macro_p95 - s.f1_macro_p05).max() > 1e-9:
            ax.fill_between(s.magnitud, s.f1_macro_p05, s.f1_macro_p95, color=AZUL, alpha=0.15, lw=0)
        ax.plot(s.magnitud, s.f1_macro, color=AZUL, lw=2, marker="o", ms=6, mec="white", mew=1.2, label="F1 macro")
        ax.plot(s.magnitud, s.recall_fabrica, color=NARANJA, lw=2, marker="s", ms=5, mec="white", mew=1.2, label="recall de Fábrica")
        ax.axvline(x0, color=NEUTRO, lw=1, ls=":")
        ax.set_title(fam, loc="left")
        ax.set_xlabel(xl)
    axs[0, 0].legend(loc="lower left", fontsize=8)
    for ax in axs[:, 0]:
        ax.set_ylabel("métrica en validación")
    axs[0, 0].set_ylim(min(0.6, t[["f1_macro", "recall_fabrica"]].min().min() - 0.03), 1.01)
    fig.suptitle("X2 · Robustez del finalista congelado ante entradas deterioradas (validación, 74 frutos)", x=0.01, ha="left",
                 fontweight="bold", color=TXT)
    fig.text(0.01, -0.01, "Banda: percentiles 5-95 de 20 repeticiones (perturbaciones aleatorias). Línea punteada: entrada limpia.",
             color=TXT2, fontsize=8)
    fig.tight_layout()
    _guardar(fig, out / "fig_robustez_entradas.png")


def fig_confusion_finalista(d: Path, out: Path):
    j = json.loads((d / "x4_matrices_confusion.json").read_text(encoding="utf-8"))
    cl = j["clases"]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.9))
    for ax, (k, tit) in zip(axs, (("train_oof", "Train, fuera de pliegue (consenso de 3 semillas)"), ("val", "Validación (modelo congelado)"))):
        m = np.array(j[k], float)
        fr = m / m.sum(1, keepdims=True)
        ax.imshow(fr, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(cl)):
            for jj in range(len(cl)):
                if m[i, jj]:
                    ax.text(jj, i, int(m[i, jj]), ha="center", va="center", fontsize=8.5, color="white" if fr[i, jj] > 0.55 else TXT)
        ax.set_xticks(range(len(cl)), cl, rotation=30)
        ax.set_yticks(range(len(cl)), cl)
        ax.set_xlabel("predicha")
        ax.set_ylabel("real")
        ax.set_title(tit, loc="left", fontsize=9)
        ax.grid(False)
    fig.suptitle("X4 · Matrices de confusión del finalista", x=0.01, ha="left", fontweight="bold", color=TXT)
    fig.tight_layout()
    _guardar(fig, out / "fig_confusion_finalista.png")


def fig_slicing_errores(d: Path, out: Path):
    s = pd.read_csv(d / "x4_slicing.csv")
    grupos = ["Categoría real", "Sesión de captura", "Severidad (panel)", "Vistas con defecto (detector)", "Calidad de imagen",
              "Fábrica: detector"]
    s = s[s.grupo.isin(grupos) & (s.n > 0)]
    s = s.set_index("grupo").loc[grupos].reset_index()
    oof = pd.read_csv(d / "x4_predicciones_train_oof.csv")
    glob = 1 - oof["error"].mean()
    fig, ax = plt.subplots(figsize=(8.5, 0.27 * len(s) + 1.2))
    y = np.arange(len(s))[::-1]
    col = np.where(s.concentra_error, NARANJA, AZUL)
    ax.hlines(y, s.ic_inf, s.ic_sup, color=col, lw=2)
    ax.scatter(s.exactitud, y, color=col, s=30, zorder=3, edgecolor="white", linewidth=1.2)
    ax.axvline(glob, color=TXT2, lw=1, ls="--")
    ax.text(glob, y.max() + 0.9, f" global {glob:.3f}", color=TXT2, fontsize=8, va="bottom")
    corto = {"Categoría real": "Categoría", "Sesión de captura": "Sesión", "Severidad (panel)": "Severidad panel",
             "Vistas con defecto (detector)": "Vistas con defecto", "Calidad de imagen": "Imagen", "Fábrica: detector": "Fábrica"}
    ax.set_yticks(y, [f"{corto.get(g, g)} · {n}  (n={k})" for g, n, k in zip(s.grupo, s.segmento, s.n)], fontsize=7.5)
    ax.set_xlabel("exactitud (train, fuera de pliegue) con IC 95 % de Wilson")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(max(0.3, s.ic_inf.min() - 0.03), 1.005)
    ax.set_title("X4 · Slicing: ¿dónde se concentra el error?  (naranja: IC entero por debajo de la exactitud global)", loc="left")
    _guardar(fig, out / "fig_slicing_errores.png")


def fig_confianza_revision(d: Path, out: Path):
    s = pd.read_csv(d / "x4_slicing.csv")
    s = s[s.grupo == "Confianza del modelo"]
    sel = pd.read_csv(d / "x4_prediccion_selectiva.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3))
    x = np.arange(len(s))
    axs[0].bar(x, s.exactitud, color=AZUL, width=0.6)
    axs[0].errorbar(x, s.exactitud, yerr=[s.exactitud - s.ic_inf, s.ic_sup - s.exactitud], fmt="none", ecolor=TXT2, capsize=3, lw=1)
    for i, (n, e) in enumerate(zip(s.n, s.exactitud)):
        axs[0].text(i, 0.02, f"n={n}", ha="center", color="white", fontsize=8)
    axs[0].set_xticks(x, s.segmento)
    axs[0].set_xlabel("probabilidad máxima del ensamble")
    axs[0].set_ylabel("exactitud (train, fuera de pliegue)")
    axs[0].set_ylim(0, 1.05)
    axs[0].set_title("Confianza y acierto", loc="left")
    axs[0].grid(axis="x", visible=False)
    axs[0].set_axisbelow(True)
    for (conj, g), col, mk in zip(sel.groupby("conjunto"), (AZUL, NARANJA), ("o", "s")):
        axs[1].plot(100 * (1 - g.cobertura), g.exactitud, color=col, lw=2, marker=mk, ms=6, mec="white", mew=1.2, label=conj)
    axs[1].set_xlabel("% de frutos derivados a revisión manual (los de menor confianza)")
    axs[1].set_ylabel("exactitud de los que clasifica el sistema")
    axs[1].set_title("Predicción selectiva", loc="left")
    axs[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("X4 · ¿Sirve la confianza para decidir cuándo pedir revisión humana?", x=0.01, ha="left", fontweight="bold", color=TXT)
    fig.tight_layout()
    _guardar(fig, out / "fig_confianza_revision.png")


def generar(d: Path, out: Path = ROOT / "informe" / "figuras") -> list:
    out.mkdir(parents=True, exist_ok=True)
    fs = (fig_ablacion_componentes, fig_ablacion_vistas, fig_robustez_entradas, fig_confusion_finalista, fig_slicing_errores,
          fig_confianza_revision)
    for f in fs:
        f(Path(d), out)
    return [out / f"{f.__name__}.png" for f in fs]


if __name__ == "__main__":
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((ROOT / "logs" / "validacion_runs").glob("*"))[-1]
    for p in generar(d):
        print(p)
