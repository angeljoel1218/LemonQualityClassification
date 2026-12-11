"""
construir_notebook_mejora.py
----------------------------
Construye (y ejecuta) notebooks/Mejora_Modelo.ipynb: lee la ÚLTIMA corrida de `python src/mejora_modelo.py` (logs/mejora_runs/)
y muestra la escalera de mejora, el efecto de cada decisión y el diagnóstico de atajos. Los números no se copian al texto: salen de la corrida.

Uso:   python scripts/construir_notebook_mejora.py            (construye y ejecuta)
       python scripts/construir_notebook_mejora.py --sin-ejecutar
"""
import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def construir(salida: Path = ROOT / "notebooks" / "Mejora_Modelo.ipynb") -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        M("""# Mejora del modelo (indicaciones del docente)

**Indicación:** *mejorar el modelo (usando mejores datos, más feature engineering o más optimización de hiperparámetros) y, si los modelos no mejoran, probar otro algoritmo u otra arquitectura.*

Cada peldaño cambia **una** cosa y se compara de forma **pareada** con la referencia (prueba t corregida de Nadeau & Bengio + Holm). Selección solo con *train*; *validación* es control; **TEST no se toca**.

| Peldaño | Qué cambia | Dónde |
|---|---|---|
| **S0** | Baseline original: kNN (k = 5) sobre las variables originales | `configs/baseline.yaml` |
| **S1** | **Datos:** se quita el atajo de escala (variables en mm, que solo existen en una sesión) | `fe_columnas.COLS_DEPENDEN_DE_MM` |
| **S2** | **Feature engineering:** conjuntos A, A+C, A+C+D, A+B+C+D, A+B+C+D+S (D = razones sin escala) × 8 algoritmos, **cada uno con sus valores por defecto y su preprocesamiento**; **cada algoritmo elige su conjunto** | `fe_columnas.COLS_D` |
| **S3** | **Hiperparámetros:** **cada algoritmo con su espacio, su balanceo y su presupuesto** (10 a 48 candidatos según el tamaño de su espacio; el candidato 0 es su valor por defecto) | `configs/mejora.yaml → modelos` |
| **S4** | **Otro algoritmo:** SVM-RBF, Extra-Trees, Gradient Boosting, MLP (frente a kNN, regresión logística, RF, Naive Bayes) | dentro de S2 y S3 |
| **S5** | **Otra arquitectura / ensamble:** votación suave de los 3 mejores y clasificador jerárquico en dos etapas (Fábrica → calibre) | `modelo_jerarquico.py` |

> El notebook **no re-ejecuta** la búsqueda: lee la última corrida. Para generarla de nuevo: `python src/mejora_modelo.py` (≈ 15 min con 2 núcleos)."""),
        C("""import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
warnings.filterwarnings("ignore")

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from src import mejora_modelo as mm

corridas = sorted((ROOT / "logs" / "mejora_runs").glob("*"))
assert corridas, "Primero ejecute: python src/mejora_modelo.py"
D = corridas[-1]
meta = json.loads((D / "config.json").read_text(encoding="utf-8"))["meta"]
res = pd.read_csv(D / "escalera.csv"); comp = pd.read_csv(D / "comparaciones.csv")
hp = pd.read_csv(D / "efecto_hiperparametros.csv"); mejores = pd.read_csv(D / "hpo_mejores.csv")
diag = json.loads((D / "diagnostico.json").read_text(encoding="utf-8"))
print(f"Corrida {meta['run_id']} | partición {meta['huella_particion']} | train/val/test = {meta['train']}/{meta['val']}/{meta['test']} (TEST no se usa)")
print(f"Finalista por CV de esta escalera: {meta['finalista']}")"""),
        M("""## ✅ Modelo que se debe utilizar
La escalera (S0–S5) propone candidatos; el **cierre (S6, `src/mejora_final.py`)** elige y congela **uno solo**. Ese es el modelo que usan
la validación experimental (`docs/validacion_experimental.md`) y el despliegue (`models/finalista_clasico.joblib`)."""),
        C("""fin = json.loads((ROOT / "configs" / "finalista_clasico.json").read_text(encoding="utf-8"))
cf = sorted((ROOT / "logs" / "mejora_final_runs").glob("*"))
vic = pd.read_csv(cf[-1] / "validacion_ic.csv").set_index("modelo") if cf else None
an = pd.read_csv(cf[-1] / "cv_anidada_resumen.csv").set_index("evaluacion") if cf else None
lin = [f"### Usar: **{fin['nombre']}** (huella `{fin['huella']}`)",
       f"**Tipo:** {fin['tipo']} · regla *Fábrica primero* con τ = {fin['tau_fabrica']} (Fábrica si P(Fábrica) ≥ τ)", "",
       "| Miembro | Variables | Escalado | Balanceo | Hiperparámetros |", "|---|---|---|---|---|"]
for m in fin["miembros"]:
    pr = {k: v for k, v in m["params"].items() if k not in ("balanceo", "max_iter")}
    lin.append(f"| {m['modelo'].upper()} | {m.get('conjunto', 'A')} ({len(m.get('columnas', fin['columnas']))}) | {'sí' if m.get('escalar', True) else 'no'} | "
               f"{m['params'].get('balanceo', '-')} | " + ", ".join(f"{k} = {round(v, 4) if isinstance(v, float) else v}" for k, v in pr.items()) + " |")
if vic is not None:
    v = vic.loc["finalista congelado"]
    lin += ["", f"**Rendimiento esperado:** F1 macro ≈ {an.loc['anidada: procedimiento completo', 'f1_macro']:.3f} (CV anidada, estimación honesta) · "
            f"validación {v.f1_macro:.3f} [{v.f1_macro_ic_inf:.3f}; {v.f1_macro_ic_sup:.3f}] · recall de Fábrica {v.recall_fabrica:.3f}"]
lin += ["", "**Cómo usarlo:** `python src/despliegue_clasico.py exportar` y luego `python src/despliegue_clasico.py clasificar --imagenes v0.jpg v90.jpg v180.jpg v270.jpg ped.jpg`",
        "", "**No usar:** S0 (aprovecha el atajo de escala de las variables en mm), el clasificador jerárquico (menor F1) ni un algoritmo suelto elegido por su F1 de CV (sesgo del ganador: ver la CV anidada en la sección 6)."]
display(Markdown("\\n".join(lin)))"""),
        M("""## 0. Manejo propio de cada algoritmo
Cada algoritmo tiene **su propio perfil** (`configs/mejora.yaml → modelos`): si se escala o no, qué balanceo admite, sus valores por defecto,
su espacio de hiperparámetros y un **presupuesto proporcional al tamaño de su espacio**. No se comparten hiperparámetros ni presupuesto."""),
        C("""from IPython.display import Markdown, display
perf = pd.read_csv(D / "perfiles_algoritmos.csv")
display(perf)
print("Conjunto de variables que eligió CADA algoritmo en S2 (con sus propios valores por defecto, solo train):")
display(mejores[["modelo", "conjunto"]].set_index("modelo").T)"""),
        C("""print("Mejor configuración de CADA algoritmo tras su propia búsqueda (S3)")
t = mejores[["modelo", "conjunto", "balanceo", "params", "cv_f1_macro_media", "cv_f1_macro_std", "cv_recall_pos_media", "val_f1_macro"]].copy()
t["params"] = t.params.map(lambda s: ", ".join(f"{k}={round(v, 4) if isinstance(v, float) else v}" for k, v in json.loads(s).items() if k != "max_iter"))
display(t.round(3).reset_index(drop=True))"""),
        M("## 2. Escalera de mejora\nLas configuraciones con mayor F1 macro en validación cruzada (solo *train*), con su diferencia frente a **S1** (mismo kNN sin el atajo de escala) y frente a **S0** (baseline original). *p Holm* es el valor p corregido por la cantidad de comparaciones."),
        C("""from IPython.display import Markdown, display
display(Markdown(mm.tabla_markdown(res, comp, n=12)))"""),
        C("""res["etapa"] = res.config.str.split("|").str[0]
mejor_por_etapa = res.sort_values("cv_f1_macro_media", ascending=False).groupby("etapa").head(1).sort_values("etapa")
fig, ax = plt.subplots(figsize=(10, 3.8))
x = np.arange(len(mejor_por_etapa))
ax.bar(x - 0.18, mejor_por_etapa.cv_f1_macro_media, 0.36, yerr=mejor_por_etapa.cv_f1_macro_std, capsize=3, color="#7a1f2b", label="CV (train, media ± DE)")
ax.bar(x + 0.18, mejor_por_etapa.val_f1_macro, 0.36, color="#c9a0a6", label="VALIDACIÓN (control)")
ax.axhline(0.85, ls="--", c="gray", lw=1, label="meta HG 0,85 (referencial)")
ax.set_xticks(x); ax.set_xticklabels([c.replace("|", "\\n", 1) for c in mejor_por_etapa.config], fontsize=7.5)
ax.set_ylim(0.7, 1.0); ax.set_ylabel("F1 macro"); ax.set_title("Mejor configuración de cada peldaño (elegida por CV)"); ax.legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.show()"""),
        M("## 3. ¿Qué aportó cada decisión?"),
        C("""s2 = res[res.etapa == "S2"].copy()
s2["algoritmo"], s2["conjunto"] = s2.config.str.split("|").str[1], s2.config.str.split("|").str[2]
print("S2 · F1 macro de CV por conjunto de variables y algoritmo (cada algoritmo con SUS valores por defecto); se marca el elegido")
piv = s2.pivot(index="algoritmo", columns="conjunto", values="cv_f1_macro_media")[mm.cargar_cfg_mejora()["conjuntos_fe"]]
display(piv.style.format("{:.3f}").highlight_max(axis=1, props="font-weight: bold; background-color: #dbe9fb"))
print("\\nMedia entre algoritmos por conjunto:"); print(s2.groupby("conjunto").cv_f1_macro_media.mean().round(3).to_string())"""),
        C("""print("S3 · efecto AISLADO de optimizar (mejor candidato vs. valores por defecto PROPIOS del mismo algoritmo, mismas variables)")
t = hp[hp.metrica == "f1_macro"][["modelo", "base_media", "ajustado_media", "dif_media", "pliegues_mejoran_pct", "p", "p_holm", "veredicto"]]
display(t.round(3).sort_values("dif_media", ascending=False).reset_index(drop=True))"""),
        C("""tr = pd.read_csv(D / "hpo_trials.csv")
fig, ax = plt.subplots(figsize=(10, 3.6))
orden = tr.groupby("modelo").cv_f1_macro_media.max().sort_values(ascending=False).index
for i, m in enumerate(orden):
    v = tr[tr.modelo == m].cv_f1_macro_media
    ax.scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-.18, .18, len(v)), v, s=14, alpha=.6, color="#7a1f2b")
    ax.hlines(v.max(), i - .3, i + .3, color="black", lw=2)
n_c = tr.groupby("modelo").size()
ax.set_xticks(range(len(orden))); ax.set_xticklabels([f"{m}\\n({n_c[m]} cand.)" for m in orden]); ax.set_ylabel("CV F1 macro")
ax.set_title("Candidatos de hiperparámetros por algoritmo: cada uno con su espacio y su presupuesto (línea = mejor)")
plt.tight_layout(); plt.show()"""),
        M("""## 4. Diagnóstico de atajos: ¿mejora real o contexto de captura?
Con las sesiones actuales **cada categoría sale casi de una sola sesión** (lote × fecha). Si un modelo predice la *sesión* tan bien como la *categoría*, parte del F1 puede venir del contexto (iluminación, escala, fondo) y no del fruto."""),
        C("""print(f"V de Cramér categoría–lote = {diag['cramer_categoria_lote']:.2f} | categoría–fecha = {diag['cramer_categoria_fecha']:.2f}   (1 = la sesión determina la categoría)")
display(pd.DataFrame(diag["sesion_vs_categoria"]).round(3))
print("\\nINTRA-SESIÓN: lote con dos categorías (Primera y Tercera en L3). No se puede resolver identificando la sesión.")
display(pd.DataFrame(diag["intra_sesion"]).round(3))"""),
        M("## 5. Lectura"),
        C("""b = comp[(comp.referencia == "S1|knn|A(sin mm)") & (comp.metrica == "f1_macro")].sort_values("media", ascending=False)
n_mej = int((b.veredicto == "mejora").sum())
top = res[res.etapa.isin(["S3", "S5"])].sort_values("cv_f1_macro_media", ascending=False).iloc[0]
s1 = res[res.config == "S1|knn|A(sin mm)"].iloc[0]; s0 = res[res.config == mm.REFERENCIA].iloc[0]
print(f"• S0 (baseline original, con atajo de escala): F1 macro CV = {s0.cv_f1_macro_media:.3f}")
print(f"• S1 (mismo kNN sin el atajo de escala):       F1 macro CV = {s1.cv_f1_macro_media:.3f}  -> la referencia honesta")
print(f"• Mejor configuración por CV ({top.config}):  {top.cv_f1_macro_media:.3f} ± {top.cv_f1_macro_std:.3f}  (VAL {top.val_f1_macro:.3f}); diferencia frente a S1 = {top.cv_f1_macro_media - s1.cv_f1_macro_media:+.3f}")
print(f"• Configuraciones con mejora ESTADÍSTICAMENTE DEMOSTRADA frente a S1 (Holm, α = 0,05): {n_mej} de {len(b)}")
print("• Una diferencia menor que la desviación entre pliegues, o sin p Holm < 0,05, NO es una mejora demostrada.")
print("• La mejora que sí cuenta para la tesis necesita la muestra diversificada de la sección 4.4 (cada categoría en varios lotes y fechas).")"""),
        M("""## 6. Sprint final (S6): cierre de la mejora y modelo congelado
`python src/mejora_final.py` (≈ 3 min) responde lo que quedó abierto, sin nuevas búsquedas:

| Pregunta | Prueba |
|---|---|
| ¿Cuánto del F1 del ganador es suerte de haberlo elegido entre 50 configuraciones? | **CV anidada**: el procedimiento de selección completo se repite dentro de cada pliegue externo |
| ¿El límite es el algoritmo o los datos? | **Curva de aprendizaje** con 20 %–100 % del train de cada pliegue |
| ¿Se puede priorizar Fábrica sin perder F1 macro? | Regla **Fábrica primero** (τ sobre P(Fábrica), elegido fuera de pliegue y con un criterio fijado antes de ver validación) |
| ¿Qué queda congelado y cuánto rinde? | **Un** finalista (`configs/finalista_clasico.json`) evaluado una vez en validación, con IC por bootstrap estratificado (B = 5 000) |"""),
        C("""cf = sorted((ROOT / "logs" / "mejora_final_runs").glob("*"))
assert cf, "Primero ejecute: python src/mejora_final.py"
F = cf[-1]
an = pd.read_csv(F / "cv_anidada_resumen.csv"); curva = pd.read_csv(F / "curva_aprendizaje.csv")
umb = pd.read_csv(F / "umbral_fabrica_oof.csv"); vic = pd.read_csv(F / "validacion_ic.csv"); vdif = pd.read_csv(F / "validacion_diferencias.csv")
extra = json.loads((F / "validacion_extra.json").read_text(encoding="utf-8"))
print(f"Corrida {F.name}")
print("F1 · CV anidada (externa 5 × 3 sobre train)"); display(an.round(3))
a = an.set_index("evaluacion")
print(f"Optimismo del ganador elegido sin anidar: {a.loc['finalista fijo (no anidada)', 'f1_macro'] - a.loc['anidada: procedimiento completo', 'f1_macro']:+.3f}")"""),
        C("""fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for (m, g), c in zip(curva.groupby("modelo"), ["#7a1f2b", "#888888"]):
    ax[0].errorbar(g.n_train, g.f1_cv, yerr=g.f1_cv_std, marker="o", color=c, capsize=3, label=f"{m} · CV")
    ax[0].plot(g.n_train, g.f1_train, ls=":", color=c, label=f"{m} · train")
ax[0].axhline(0.85, ls="--", c="gray", lw=1); ax[0].set_xlabel("frutos de entrenamiento"); ax[0].set_ylabel("F1 macro")
ax[0].set_title("Curva de aprendizaje"); ax[0].legend(fontsize=7)
u = umb.dropna(subset=["tau"])
ax[1].plot(u.tau, u.recall_fabrica, marker="o", color="#7a1f2b", label="recall de Fábrica")
ax[1].plot(u.tau, u.f1_macro, marker="s", color="#888888", label="F1 macro")
b0 = umb[umb.tau.isna()].iloc[0]
ax[1].axhline(b0.recall_fabrica, ls=":", color="#7a1f2b", lw=1); ax[1].axhline(b0.f1_macro, ls=":", color="#888888", lw=1)
if extra["tau"] is not None:
    ax[1].axvline(extra["tau"], ls="--", c="black", lw=1)
ax[1].set_xlabel("τ sobre P(Fábrica)"); ax[1].set_title("Regla Fábrica primero (fuera de pliegue; punteado = sin regla)"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
print(f"Decisión: τ = {extra['tau']} -> {extra['motivo']}")"""),
        C("""print("F4 · Evaluación única del finalista congelado en VALIDACIÓN (IC 95 %, bootstrap estratificado)")
display(vic.round(3))
print("Diferencia finalista − S1 (bootstrap pareado):"); display(vdif.round(3))
m = extra["mcnemar"]; print(f"McNemar sobre la exactitud: b = {m['b']}, c = {m['c']}, p = {m['p']:.3f}")
print("\\nValidación ya se había usado como control en sprints anteriores y la categoría coincide con la sesión (V de Cramér = 1,00):")
print("estas cifras son una cota optimista y NO sustituyen la prueba congelada del sistema híbrido con la muestra diversificada.")"""),
    ]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    salida.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(salida))
    return salida


def ejecutar(ruta: Path):
    from nbconvert.preprocessors import ExecutePreprocessor
    nb = nbf.read(str(ruta), as_version=4)
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ruta.parent)}})
    nbf.write(nb, str(ruta))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-ejecutar", action="store_true")
    a = ap.parse_args()
    r = construir()
    if not a.sin_ejecutar:
        ejecutar(r)
    print("Notebook generado:", r)
