"""
sprint_final_figuras.py
-----------------------
Figuras del sprint final (S7) a partir de una corrida de `src/sprint_final.py` (lee solo los CSV/JSON de logs/sprint_final_runs/<corrida>/).

    fig_s7_validez_atributos.png   M1: calibre de referencia frente a px por categoría; Fábrica según la regla por categoría real
    fig_s7_candidatos.png          M2/M3: Δ F1 macro (IC 95 %) con el margen de no inferioridad y robustez a la captura por candidato
    fig_s7_revision.png            M4: errores capturados frente a tasa de revisión (conformal vs umbral), train y validación

Uso: python src/sprint_final_figuras.py [carpeta_corrida]      (por defecto, la última corrida completa)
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.validacion_experimental_figuras import AQUA, AZUL, NARANJA, NEUTRO, REF, TXT, TXT2, _guardar  # noqa: E402,F401

CLASES = ["Extra", "Primera", "Segunda", "Tercera", "Fabrica"]
COLOR_CLASE = {"Extra": AZUL, "Primera": AQUA, "Segunda": "#8e6bd6", "Tercera": NARANJA, "Fabrica": "#5a5a5a"}


def _corto(v: str) -> str:
    return (v.replace(" (θ_def y P_am del piloto)", "").replace(" (sin longitudes ni áreas en px)", "")
             .replace(" (P_am, S, A_def)", "").replace(" (color de la regla)", "").replace("Finalista S6 (referencia)", "Finalista S6"))


def fig_validez(d: Path, out: Path):
    pts = pd.read_csv(d / "m1_puntos.csv")
    reg = pd.read_csv(d / "m1_regla_por_categoria.csv").set_index("categoria").loc[CLASES]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    for c in CLASES:
        g = pts[pts.y == c]
        ax.scatter(g["diam_ecu_px"], g["calibre_mm_ref"], s=12, alpha=0.75, color=COLOR_CLASE[c], label=c, edgecolor="none")
    for corte in (35, 37, 39):
        ax.axhline(corte, color=NEUTRO, lw=0.8, ls="--")
    ax.set_xlabel("diámetro ecuatorial medido (px)")
    ax.set_ylabel("calibre de referencia (mm, vernier)")
    ax.set_title("Calibre: la referencia no sigue a la medición", loc="left")
    ax.legend(ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.18), handletextpad=0.2, columnspacing=0.8)
    ax = axs[1]
    y = np.arange(len(CLASES))[::-1]
    h = 0.38
    ax.barh(y + h / 2, reg["pct_compuerta_defecto"], h, color=NARANJA, label="defecto medido (S ≥ θ_def)")
    ax.barh(y - h / 2, reg["pct_compuerta_color"], h, color=AZUL, label="color medido (P_am ≥ p_am)")
    for yi, a, b in zip(y, reg["pct_compuerta_defecto"], reg["pct_compuerta_color"]):
        ax.text(a + 1, yi + h / 2, f"{a:.0f} %", va="center", fontsize=7.5, color=TXT2)
        ax.text(b + 1, yi - h / 2, f"{b:.0f} %", va="center", fontsize=7.5, color=TXT2)
    ax.set_yticks(y, CLASES)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% de frutos que la regla envía a Fábrica")
    ax.set_title("Compuertas de la regla por categoría real", loc="left")
    ax.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.18))
    fig.tight_layout()
    _guardar(fig, out / "fig_s7_validez_atributos.png")


def fig_candidatos(d: Path, out: Path):
    c = pd.read_csv(d / "m2_comparacion_cv.csv")
    dec = pd.read_csv(d / "m3_decision.csv")
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))["cfg"]
    margen = cfg["adopcion"]["margen_no_inferioridad_f1"]
    s = c[c.metrica == "f1_macro"].set_index("variante").loc[dec.variante]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 0.5 * len(dec) + 1.6), sharey=True)
    y = np.arange(len(dec))[::-1]
    ax = axs[0]
    col = np.where(s["ic_inf"] >= -margen, AZUL, NARANJA)
    ax.hlines(y, s["ic_inf"], s["ic_sup"], color=col, lw=2)
    ax.scatter(s["dif"], y, color=col, s=38, zorder=3, edgecolor="white", linewidth=1.5)
    ax.axvline(0, color=TXT2, lw=1)
    ax.axvline(-margen, color=NARANJA, lw=1, ls="--")
    ax.text(-margen, y.max() + 0.55, f" margen −{margen:.2f}", color=NARANJA, fontsize=7.5, va="bottom")
    ax.set_yticks(y, [_corto(v) for v in dec.variante])
    ax.set_xlabel("Δ F1 macro frente a S6 (CV 5 × 3, IC 95 % corregido)")
    ax.set_title("No inferioridad en F1 macro", loc="left")
    ax = axs[1]
    ref = float(pd.read_csv(d / "m2_robustez.csv").pipe(lambda r: r[(r.variante == REF) & r.familia.isin(cfg["adopcion"]["familias_captura"])])
                ["tasa_cambio"].mean())
    v = 100 * dec["cambio_captura"].to_numpy()
    ax.barh(y, v, color=np.where(dec["mejora_robustez"], AZUL, NEUTRO), height=0.55)
    ax.axvline(100 * ref, color=TXT, lw=1)
    ax.axvline(100 * ref * (1 - cfg["adopcion"]["reduccion_min_cambio"]), color=AZUL, lw=1, ls="--")
    ax.text(100 * ref, y.max() + 0.55, " S6", fontsize=7.5, color=TXT, va="bottom")
    ax.text(100 * ref * (1 - cfg["adopcion"]["reduccion_min_cambio"]), y.max() + 0.55,
            f"−{100 * cfg['adopcion']['reduccion_min_cambio']:.0f} % ", fontsize=7.5, color=AZUL, va="bottom", ha="right")
    for yi, vi in zip(y, v):
        ax.text(vi + 0.15, yi, f"{vi:.1f} %", va="center", fontsize=7.5, color=TXT2)
    ax.set_xlabel("frutos que cambian de categoría (media escala ±10 % y exposición ±15 %)")
    ax.set_title("Robustez a la captura", loc="left")
    fig.tight_layout()
    _guardar(fig, out / "fig_s7_candidatos.png")


def fig_revision(d: Path, out: Path):
    cu = pd.read_csv(d / "m4_curva_revision.csv")
    comp = pd.read_csv(d / "m4_revision_comparacion.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=False)
    for ax, conj in zip(axs, ("train (fuera de pliegue)", "validación")):
        g = cu[cu.conjunto == conj]
        for met, col, mk in (("conformal", AZUL, "o"), ("umbral", NARANJA, "s")):
            h = g[g.metodo == met].sort_values("tasa_revision")
            ax.plot(100 * h["tasa_revision"], h["errores_capturados"] / h["errores_totales"].clip(lower=1) * 100, marker=mk, ms=4,
                    color=col, lw=1.5, label="conformal Mondrian (α)" if met == "conformal" else "umbral de confianza")
        p = comp[(comp.conjunto == conj) & comp.clave.isin(["umbral", "conformal", "combinado"])].copy()
        p["x"] = (100 * p["tasa_revision"]).round(2)
        p["yy"] = (100 * p["errores_capturados"] / p["errores_totales"].clip(lower=1)).round(2)
        etiq = {"umbral": "umbral S4", "conformal": "conformal α=0,10", "combinado": "combinado"}
        for (x, yy), g in p.groupby(["x", "yy"]):
            ax.scatter(x, yy, s=70, facecolor=TXT if g["elegida"].any() else "white", edgecolor=TXT, zorder=4)
            ax.annotate(" = ".join(etiq[k] for k in g["clave"]) + (" (elegida)" if g["elegida"].any() else ""), (x, yy), fontsize=7,
                        color=TXT2, xytext=(6, -11), textcoords="offset points")
        n_err = int(g["errores_totales"].iat[0])
        ax.set_title(f"{conj.capitalize()} ({n_err} errores)", loc="left")
        ax.set_xlabel("frutos derivados a revisión manual (%)")
        ax.set_ylabel("errores capturados (%)")
        ax.set_ylim(0, 105)
        ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    _guardar(fig, out / "fig_s7_revision.png")


def generar(d: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    fig_validez(d, out)
    fig_candidatos(d, out)
    fig_revision(d, out)


if __name__ == "__main__":
    corridas = sorted(p for p in (ROOT / "logs" / "sprint_final_runs").glob("*") if not p.name.endswith("_rapido"))
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else corridas[-1]
    generar(d, ROOT / "informe" / "figuras")
    print(f"Figuras generadas desde {d}")
