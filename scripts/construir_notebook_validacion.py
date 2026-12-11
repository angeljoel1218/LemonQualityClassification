"""
construir_notebook_validacion.py
-----------------------------
Construye (y ejecuta) notebooks/Validacion_Experimental.ipynb: lee la ÚLTIMA corrida de `python src/validacion_experimental.py`
(logs/validacion_runs/) y muestra la ablación, la robustez, la estabilidad/latencia y el análisis de errores con slicing.
Los números no se copian al texto: salen de la corrida.

Uso:   python scripts/construir_notebook_validacion.py            (construye y ejecuta)
       python scripts/construir_notebook_validacion.py --sin-ejecutar
"""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def construir(salida: Path = ROOT / "notebooks" / "Validacion_Experimental.ipynb") -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        M("""# Validación experimental del modelo congelado (último sprint)

**Catálogo de experimentos del último Sprint** + indicación del docente: *ideas de posibles mejoras, análisis de errores y slicing*.

Punto de comparación: la **mejor configuración estable** del sprint anterior, `configs/finalista_clasico.json`
(votación suave de los tres mejores algoritmos, **cada uno con sus propias variables, preprocesamiento e hiperparámetros**, + regla *Fábrica primero*).

| Id | Familia del catálogo | Pregunta | Vínculo con el plan v7 |
|---|---|---|---|
| **X1** | Ablación (obligatorio) | ¿Qué aporta cada componente: vistas, dimensiones de variables, miembros del ensamble, regla de Fábrica? | E2 / E2b (H2) |
| **X2** | Robustez (opcional) | ¿Qué pasa si se deterioran las entradas: vistas perdidas, escala, luminancia, b*, ruido, defectos? | E2, E6 |
| **X3** | Estabilidad y eficiencia | ¿Cuánto varía con la semilla? ¿Cumple ≤ 200 ms por fruto? | nota de la Tabla 3.6 |
| **X4** | Análisis de casos y segmentos | ¿Dónde se concentra el error y por qué? | — |

> El notebook **no re-ejecuta** los experimentos: lee la última corrida. Para generarla de nuevo: `python src/validacion_experimental.py` (≈ 1,5 min con 2 núcleos)."""),
        C("""import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
corridas = sorted((ROOT / "logs" / "validacion_runs").glob("*"))
assert corridas, "Primero ejecute: python src/validacion_experimental.py"
D = corridas[-1]
meta = json.loads((D / "config.json").read_text(encoding="utf-8"))["meta"]
FIG = ROOT / "informe" / "figuras"
print(f"Corrida {meta['run_id']} | finalista {meta['huella_finalista']} | partición {meta['huella_particion']} | "
      f"train/val/test = {meta['train']}/{meta['val']}/{meta['test']} (TEST no se usa)")"""),
        M("## X1 · Ablación de componentes\nCada variante cambia **una** cosa y se **reentrena** con los mismos pliegues (5 × 3 semillas, solo *train*). Δ = variante − finalista; *p Holm* corrige por las 16 comparaciones de cada métrica."),
        C("""res = pd.read_csv(D / "x1_ablacion_resumen.csv")
cmp = pd.read_csv(D / "x1_comparacion_cv.csv")
val = pd.read_csv(D / "x1_comparacion_val.csv")
piv = cmp.pivot_table(index="variante", columns="metrica", values=["dif", "ic_inf", "ic_sup", "p_holm"], sort=False)
t = res[["bloque", "variante", "cv_f1_macro", "cv_recall_fabrica"]].set_index("variante")
t["Δ F1 [IC 95 %]"] = [f"{piv.loc[v, ('dif','f1_macro')]:+.3f} [{piv.loc[v, ('ic_inf','f1_macro')]:+.3f}; {piv.loc[v, ('ic_sup','f1_macro')]:+.3f}]" if v in piv.index else "—" for v in t.index]
t["p Holm F1"] = [piv.loc[v, ("p_holm", "f1_macro")] if v in piv.index else np.nan for v in t.index]
t["Δ recall Fábrica"] = [piv.loc[v, ("dif", "recall_fabrica")] if v in piv.index else np.nan for v in t.index]
t = t.join(val.set_index("variante")[["f1_macro", "recall_fabrica"]].rename(columns={"f1_macro": "VAL F1", "recall_fabrica": "VAL recall Fáb."}))
display(t.round(3))
display(Image(FIG / "fig_ablacion_componentes.png"))"""),
        M("### E2 / E2b: número de vistas\nAzul: el modelo se **reentrena** con menos vistas (E2b). Naranja: el **mismo** modelo de 5 vistas se usa con menos vistas en inferencia (E2, tal como lo define el plan)."),
        C("""display(Image(FIG / "fig_ablacion_vistas.png"))
display(val[val.variante.str.contains("vista|Vistas|Finalista")][["variante", "f1_macro", "recall_fabrica", "dif_recall_fabrica",
        "dif_recall_fabrica_ic_inf", "dif_recall_fabrica_ic_sup", "mcnemar_fab_b", "mcnemar_fab_c", "mcnemar_fab_p"]].round(3))"""),
        M("## X2 · Robustez con el modelo congelado\nSe deterioran las entradas de **validación** a nivel de vista y se vuelven a agregar. *tasa_cambio* = proporción de frutos cuya categoría cambia frente a la entrada limpia."),
        C("""rob = pd.read_csv(D / "x2_robustez.csv")
display(rob[["familia", "condicion", "f1_macro", "f1_macro_p05", "f1_macro_p95", "recall_fabrica", "tasa_cambio", "dif_f1_ic_inf", "dif_f1_ic_sup"]].round(3))
display(Image(FIG / "fig_robustez_entradas.png"))"""),
        M("## X3 · Estabilidad y eficiencia"),
        C("""est = pd.read_csv(D / "x3_estabilidad_semillas.csv"); lat = json.loads((D / "x3_latencia.json").read_text())
display(est.describe().loc[["mean", "std", "min", "max"]].round(3))
display(pd.DataFrame({k: [v] for k, v in lat.items()}).T.rename(columns={0: "valor"}))"""),
        M("## X4 · Análisis de errores y slicing\nPredicciones **fuera de pliegue** sobre *train* (consenso de 3 semillas, 312 frutos) y del modelo congelado sobre *validación* (74 frutos). Un segmento *concentra el error* si su IC de Wilson queda entero por debajo de la exactitud global."),
        C("""display(Image(FIG / "fig_confusion_finalista.png"))
display(pd.read_csv(D / "x4_tipos_error.csv"))
sl = pd.read_csv(D / "x4_slicing.csv")
display(sl.sort_values("lift_error", ascending=False).head(12)[["grupo", "segmento", "n", "errores", "exactitud", "ic_inf", "ic_sup", "cuota_error", "lift_error", "val_exactitud", "concentra_error"]].round(3))
display(Image(FIG / "fig_slicing_errores.png"))"""),
        M("### Perfil de los errores, confianza y casos para revisión visual"),
        C("""display(pd.read_csv(D / "x4_perfil_errores.csv").round(3))
display(Image(FIG / "fig_confianza_revision.png"))
display(pd.read_csv(D / "x4_prediccion_selectiva.csv").round(3))
cas = pd.read_csv(D / "x4_casos_fallidos.csv")
display(cas[["conjunto", "id_fruto", "sesion", "y", "pred", "confianza", "p_real", "calibre_mm_ref", "color_panel", "severidad_defecto_panel", "n_vistas_defecto", "diam_ecu_px"]].round(3))"""),
        M("""## Lectura
La interpretación, las ideas de mejora y las conclusiones actualizadas están en [`docs/validacion_experimental.md`](../docs/validacion_experimental.md); el plan de despliegue mínimo, en [`docs/plan_despliegue.md`](../docs/plan_despliegue.md)."""),
    ]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    salida.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, salida)
    return salida


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-ejecutar", action="store_true")
    a = ap.parse_args()
    ruta = construir()
    if not a.sin_ejecutar:
        from nbconvert.preprocessors import ExecutePreprocessor
        nb = nbf.read(ruta, as_version=4)
        ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ruta.parent)}})
        nbf.write(nb, ruta)
    print(f"Notebook: {ruta}")
