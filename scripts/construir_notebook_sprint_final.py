"""
construir_notebook_sprint_final.py
----------------------------------
Construye (y ejecuta) notebooks/Sprint_Final_S7.ipynb: lee la ÚLTIMA corrida completa de `python src/sprint_final.py`
(logs/sprint_final_runs/) y muestra la validez de los atributos (M1), los candidatos de mejora con su robustez (M2), la regla de
adopción (M3) y la salvaguarda de revisión manual (M4). Los números no se copian al texto: salen de la corrida.

Uso:   python scripts/construir_notebook_sprint_final.py            (construye y ejecuta)
       python scripts/construir_notebook_sprint_final.py --sin-ejecutar
"""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def construir(salida: Path = ROOT / "notebooks" / "Sprint_Final_S7.ipynb") -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        M("""# Sprint final S7 · Últimas mejoras del modelo

Ejecuta las ideas de mejora de `docs/validacion_experimental.md` (sección 6) que no requieren GPU ni imágenes nuevas, con el mismo protocolo
del Sprint 4: mismos frutos y pliegues (CV 5 × 3 sobre *train*), VAL una vez por candidato, **TEST sin tocar**.

| Id | Pregunta | Idea de mejora |
|---|---|---|
| **M1** | ¿Los atributos medidos (calibre, defecto, color) concuerdan con la referencia? | 2, 3, 10 |
| **M2** | ¿Algún cambio del finalista mejora sin perder F1? (con robustez de cada candidato) | 3, 4, 7 |
| **M3** | Regla de adopción **preregistrada** en `configs/sprint_final.yaml` | — |
| **M4** | ¿Qué salvaguarda de revisión manual conviene: umbral de confianza, conformal por clase o ambas? | 8 |

> El notebook **no re-ejecuta** los experimentos. Para generarlos: `python src/sprint_final.py` (≈ 1,5 min con 2 núcleos)."""),
        C("""import sys, json, warnings
from pathlib import Path
import pandas as pd
from IPython.display import Image, Markdown, display
warnings.filterwarnings("ignore")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
corridas = sorted(p for p in (ROOT / "logs" / "sprint_final_runs").glob("*") if not p.name.endswith("_rapido"))
assert corridas, "Primero ejecute: python src/sprint_final.py"
D = corridas[-1]
meta = json.loads((D / "config.json").read_text(encoding="utf-8"))["meta"]
FIG = ROOT / "informe" / "figuras"
print(f"Corrida {meta['run_id']} | finalista S6 {meta['huella_finalista_s6']} | vigente {meta['huella_vigente']} ({meta['elegido']}) | "
      f"train/val/test = {meta['train']}/{meta['val']}/{meta['test']} (TEST no se usa)")"""),
        M("## M1 · Validez de los atributos medidos\nSi `calibre_mm_ref` se midió fruto a fruto con vernier, dentro de cada categoría debe variar y correlacionar con el diámetro en píxeles (la escala es fija dentro de una sesión). El defecto y el color medidos se comparan con el panel."),
        C("""ind = json.loads((D / "m1_indicadores.json").read_text(encoding="utf-8"))
display(Markdown("\\n".join(f"- **[{h['nivel']}]** {h['texto']}" for h in ind["hallazgos"])))
display(pd.read_csv(D / "m1_calibre_por_categoria.csv").round(3))
display(pd.read_csv(D / "m1_escala_por_sesion.csv").round(4))
display(pd.read_csv(D / "m1_regla_por_categoria.csv").round(2))
display(Image(FIG / "fig_s7_validez_atributos.png"))"""),
        M("## M2 · Candidatos de mejora\nCada candidato cambia **una** cosa del finalista S6 (a todos sus miembros) y se reentrena con los mismos pliegues. Δ = candidato − S6 con IC 95 % de Nadeau-Bengio y Holm por métrica. VAL es control (una evaluación)."),
        C("""res = pd.read_csv(D / "m2_resumen.csv")
cmp = pd.read_csv(D / "m2_comparacion_cv.csv")
val = pd.read_csv(D / "m2_comparacion_val.csv").set_index("variante")
piv = cmp.pivot_table(index="variante", columns="metrica", values=["dif", "ic_inf", "ic_sup", "p_holm"], sort=False)
t = res[["variante", "cv_f1_macro", "cv_recall_fabrica", "motivo"]].set_index("variante")
t["Δ F1 [IC 95 %]"] = [f"{piv.loc[v, ('dif','f1_macro')]:+.3f} [{piv.loc[v, ('ic_inf','f1_macro')]:+.3f}; {piv.loc[v, ('ic_sup','f1_macro')]:+.3f}]" if v in piv.index else "—" for v in t.index]
t["Δ recall Fábrica"] = [f"{piv.loc[v, ('dif','recall_fabrica')]:+.3f}" if v in piv.index else "—" for v in t.index]
t["VAL F1"] = val["f1_macro"].reindex(t.index).round(3)
t["VAL precisión Fábrica"] = val["precision_fabrica"].reindex(t.index).round(3)
display(t.round(3))
rob = pd.read_csv(D / "m2_robustez.csv")
display(rob.pivot_table(index="variante", columns=["familia", "condicion"], values="tasa_cambio", sort=False).round(3))"""),
        M("## M3 · Regla de adopción preregistrada\nAdmisible = no inferior en F1 (límite inferior del IC ≥ −margen) **y** mejora de seguridad (recall de Fábrica o robustez a escala/exposición)."),
        C("""display(pd.read_csv(D / "m3_decision.csv").round(3))
display(Image(FIG / "fig_s7_candidatos.png"))"""),
        M("## M4 · Salvaguarda de revisión manual\nParámetros (umbral de confianza y cuantiles conformales por clase) calibrados con las predicciones **fuera de pliegue** de *train*; la salvaguarda se elige con *train* y VAL solo se reporta."),
        C("""conf = json.loads((D / "m4_conformal.json").read_text(encoding="utf-8"))
print("q por clase:", {k: round(v, 3) for k, v in conf["q"].items()}, "| cobertura conformal en VAL:", round(conf["cobertura_global"], 3))
print("elegida con train:", conf["elegida"])
display(pd.read_csv(D / "m4_revision_comparacion.csv").drop(columns=["clave"]).round(3))
display(Image(FIG / "fig_s7_revision.png"))"""),
        M("""## Lectura
La interpretación completa está en [`docs/sprint_final.md`](../docs/sprint_final.md). En síntesis: la auditoría M1 explica por qué
ningún ajuste del clasificador puede resolver el atajo de sesión, y la prioridad pasa a los datos (medición fruto a fruto,
calibración por sesión, muestra diversificada) y a la segmentación neuronal de defectos (H1, H3)."""),
    ]
    nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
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
