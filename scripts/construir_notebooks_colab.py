"""
construir_notebooks_colab.py
----------------------------
Construye los cuatro notebooks de Google Colab que ejecutan la ARQUITECTURA PROPUESTA del Plan de tesis v7 (los pasos que necesitan GPU
o las imágenes). No se ejecutan aquí: se abren en Colab con GPU.

    notebooks/colab/C1_Datos_Escala_y_Anotacion.ipynb          verificación de datos, escala px→mm por sesión, contornos y defectos
    notebooks/colab/C2_Segmentacion.ipynb                      YOLOv8-seg (y Mask R-CNN) del fruto y de los defectos + convencional (E1)
    notebooks/colab/C3_Clasificador_Directo.ipynb              ResNet-50 de 5 vistas (H3) y balanceo (E5)
    notebooks/colab/C4_Inferencia_Hibrida_y_Experimentos.ipynb  inferencia híbrida, E1-E6 en validación y, al cierre, la prueba (HG, H1-H4)

Uso:  python scripts/construir_notebooks_colab.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SALIDA = ROOT / "notebooks" / "colab"
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

CONFIG = """# ===== Configuración (ajuste solo DRIVE) =====
DRIVE = "/content/drive/MyDrive/LemonQualityClassification"   # carpeta del repositorio en su Google Drive (con data/raw/imagenes/)
LOCAL = "/content/LemonQualityClassification"                 # copia de trabajo en el disco de Colab (mucho más rápido que Drive)

from google.colab import drive
drive.mount("/content/drive")
import os, subprocess, sys, json
assert os.path.isdir(DRIVE), f"No existe {DRIVE}: suba el repositorio a su Drive o corrija la ruta"
subprocess.run(["rsync", "-a", f"{DRIVE}/", f"{LOCAL}/"], check=True)          # trae también lo que dejaron los notebooks anteriores
os.chdir(LOCAL)
sys.path.insert(0, LOCAL)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)

def guardar(*rutas):
    \"\"\"Copia a Drive lo producido en Colab (por defecto logs/, configs/ y data/anotaciones/). Ejecútela después de cada paso largo.\"\"\"
    for r in (rutas or ("logs", "configs", "data/anotaciones")):
        if os.path.isdir(r):
            subprocess.run(["rsync", "-a", f"{LOCAL}/{r}/", f"{DRIVE}/{r}/"], check=True)
        elif os.path.exists(r):
            subprocess.run(["rsync", "-a", f"{LOCAL}/{r}", f"{DRIVE}/{r}"], check=True)
    print("Guardado en Drive:", rutas or "logs, configs, data/anotaciones")

import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO HAY GPU: Entorno de ejecución > Cambiar tipo > GPU")"""

AVISO = """> **Antes de empezar.** Suba a su Google Drive la carpeta del repositorio completa, con las imágenes en `data/raw/imagenes/`
> (`<lote>_<fecha>_<id_fruto>_<vista>.jpeg`), `data/raw/etiquetas.csv` y, si las tiene, las fotos del patrón de cada sesión en
> `data/raw/patrones/patron_<lote>_<fecha>.jpg` (damero de 9 × 6 esquinas, cuadros de 25 mm). En Colab: *Entorno de ejecución → Cambiar tipo de entorno → GPU (T4 o superior)*.
> Cada notebook trabaja sobre una copia local y guarda sus resultados en Drive con `guardar()`."""


def nb_c1():
    return [
        M("""# C1 · Datos, escala px→mm por sesión y anotación (Plan de tesis v7)

**Qué produce:** la escala de cada sesión (`data/raw/calibracion_sesiones.csv`), los contornos del fruto corregidos
(`data/anotaciones/fruto/`) y las máscaras de defecto de la submuestra (`data/anotaciones/defectos/`). Es la entrada de C2 y C4.
No necesita GPU, pero conviene hacerlo en el mismo entorno.

""" + AVISO),
        C(CONFIG),
        M("## 1. Verificación de los datos\nÍndices con rutas válidas en Linux (el índice generado en Windows usa `\\`; el código lo convierte)."),
        C("""!python src/ingesta.py
import pandas as pd
from src import config as C
idx = pd.read_csv("data/processed/indice_imagenes.csv", dtype=str)
faltan = [r for r in idx["ruta"] if not C.ruta_imagen(r).exists()]
print(f"{len(idx)} imágenes en el índice; {len(faltan)} no se encuentran" + (f" (p. ej. {faltan[:3]})" if faltan else ""))
part = pd.read_csv("data/processed/particion.csv", dtype=str)
print(part["subset"].value_counts())       # la partición congelada NO se regenera aquí"""),
        M("""## 2. Escala px→mm por sesión (sección 4.6.3) — **bloquea H1 y la regla por calibre si falta**
La auditoría del sprint final encontró que `calibracion_sesiones.csv` solo cubre 1 de 4 sesiones y que sus fechas están desplazadas.
Si tiene la foto del patrón de cada sesión (tablero de damero de 9 × 6 esquinas y cuadros de 25 mm, a la altura del plano ecuatorial
del fruto), la escala se calcula aquí. Si no, la regla jerárquica **no puede asignar Extra, Primera,
Segunda ni Tercera** en esas sesiones (Fábrica sí, porque se decide antes que el calibre)."""),
        C("""from src import preprocesamiento as pp
from pathlib import Path
if list(Path("data/raw/patrones").glob("patron_*")):
    esc = pp.escalas_de_sesiones(Path("data/raw"))        # escribe data/raw/calibracion_sesiones.csv
    display(esc)
et = pd.read_csv("data/raw/etiquetas.csv", sep=None, engine="python", dtype=str)
cal = pd.read_csv("data/raw/calibracion_sesiones.csv", dtype=str)
ses = et[["lote", "fecha"]].drop_duplicates().merge(cal, on=["lote", "fecha"], how="left")
display(ses)
print("Sesiones SIN escala:", ses["mm_por_px"].isna().sum(), "de", len(ses))
guardar("data/raw/calibracion_sesiones.csv")"""),
        M("""## 3. Contornos del fruto: preanotación semiautomática (sección 4.6.2)
Se preanota con la segmentación clásica y una persona **corrige** en CVAT o Roboflow (formato *YOLO segmentation*). Luego se suben las
etiquetas corregidas a `data/anotaciones/fruto/` (un `.txt` por imagen, mismo nombre que la imagen)."""),
        C("""!python src/anotacion.py preanotar
!python src/anotacion.py horas
# paquete para la herramienta de anotación: imágenes + etiquetas YOLO-seg
import shutil, zipfile
with zipfile.ZipFile("/content/anotacion_fruto.zip", "w") as z:
    for r in idx["ruta"]:
        p = C.ruta_imagen(r)
        lab = Path("data/anotaciones/fruto") / f"{p.stem}.txt"
        if p.exists() and lab.exists():
            z.write(p, f"images/{p.name}"); z.write(lab, f"labels/{lab.name}")
print("Descargue /content/anotacion_fruto.zip, corríjalo en CVAT/Roboflow y suba las etiquetas corregidas a data/anotaciones/fruto/")
guardar()"""),
        M("## 4. Control de calidad de los contornos\nSegunda anotación independiente del 10 % (otro tesista) en `data/anotaciones/fruto_b/`; criterio referencial: IoU ≥ 0,70."),
        C("""!python src/anotacion.py control-calidad
# cuando exista la segunda anotación:
# !python src/anotacion.py iou --dir-a data/anotaciones/fruto --dir-b data/anotaciones/fruto_b"""),
        M("""## 5. Máscaras de defecto: submuestra estratificada
Con la muestra actual (≈ 100 frutos por categoría) la submuestra se reduce proporcionalmente. Las clases son las de
`configs/proyecto.yaml → segmentacion.clases_defecto` (mancha, rayadura, cicatriz, moho, daño mecánico, deformación)."""),
        C("""!python src/anotacion.py submuestra
sub = pd.read_csv("data/anotaciones/submuestra_defectos.csv", dtype=str)
print(sub.groupby(["grupo", "categoria"]).size())
guardar()"""),
    ]


def nb_c2():
    return [
        M("""# C2 · Segmentación neuronal y convencional (E1) — Plan de tesis v7

**Qué produce:** el modelo de segmentación del fruto elegido con validación (YOLOv8-seg; Mask R-CNN como único alternativo), el modelo
de defectos y la configuración convencional de E1, con IoU, Dice y latencia de validación. **La prueba no se usa.**

**Presupuesto del plan:** hasta 8 configuraciones de YOLOv8-seg, 3 de Mask R-CNN y 8 de la convencional; 3 semillas para la elegida.
Para el **avance** puede usar menos configuraciones (`CONFIGS_YOLO = 2`) y declararlo.

""" + AVISO),
        C(CONFIG),
        C("""# Parámetros de esta corrida
CONFIGS_YOLO = 8          # plan: 8   (avance: 2-3)
CONFIGS_MASKRCNN = 0      # plan: 3   (0 = omitir el alternativo)
DEFECTOS = True           # requiere data/anotaciones/defectos/ (C1, paso 5)"""),
        M("## 1. Fruto: YOLOv8-seg"),
        C("""!python src/segmentacion.py preparar --tarea fruto
!python src/segmentacion.py entrenar --tarea fruto --familia yolo --configs {CONFIGS_YOLO} --device cuda:0
guardar()"""),
        C("""if CONFIGS_MASKRCNN:
    !python src/segmentacion.py entrenar --tarea fruto --familia maskrcnn --configs {CONFIGS_MASKRCNN} --device cuda
    guardar()"""),
        M("## 2. Selección con validación y 3 semillas de la elegida"),
        C("""!python src/segmentacion.py elegir --tarea fruto
!python src/segmentacion.py semillas --tarea fruto --device cuda:0
display(pd.concat([pd.read_csv(p) for p in Path("logs/segmentacion/fruto").glob("trials_*.csv")])[["nombre", "iou_medio", "dice_medio", "iou_p10", "latencia_ms_mediana"]])
guardar()""".replace("display(", "import pandas as pd\nfrom pathlib import Path\ndisplay(", 1)),
        M("## 3. Comparador convencional de E1 (mismo presupuesto y criterio, solo validación)"),
        C("""!python src/segmentacion_convencional.py buscar
display(pd.read_csv("logs/segmentacion/fruto/convencional/trials.csv"))
guardar()"""),
        M("## 4. Defectos (submuestra con máscaras)"),
        C("""if DEFECTOS:
    !python src/segmentacion.py preparar --tarea defectos
    !python src/segmentacion.py entrenar --tarea defectos --familia yolo --configs {CONFIGS_YOLO} --device cuda:0
    !python src/segmentacion.py elegir --tarea defectos
    guardar()"""),
        M("""## Qué llevar al avance de tesis
Tabla de IoU/Dice de validación de los candidatos (neuronales y convencionales), la configuración elegida y su variabilidad entre semillas
(`logs/segmentacion/fruto/semillas_elegida.csv`). Son resultados de **desarrollo**: describen la segmentación, no contrastan H1."""),
    ]


def nb_c3():
    return [
        M("""# C3 · Clasificador directo ResNet-50 de 5 vistas (H3) y balanceo (E5) — Plan de tesis v7

ResNet-50 preentrenada con pesos compartidos entre las 5 vistas y promedio de logits; AdamW, coseno, parada temprana. Mismas
particiones e imágenes que el híbrido. **Selección con validación; la prueba no se usa.**

**Presupuesto del plan:** 8 configuraciones (1 semilla c/u) + 3 semillas de la elegida, para cada estrategia de balanceo de E5.
Con una T4, cada entrenamiento con ≈ 300 frutos tarda del orden de 5-15 min. Para el **avance** use `CONFIGS = 2` y solo `ninguno`.

""" + AVISO),
        C(CONFIG),
        C("""CONFIGS = 8                                  # plan: 8   (avance: 2)
BALANCEOS = ["ninguno"]                      # E5 completo: ["ninguno", "pesos", "focal", "aumento", "combinacion"]
WORKERS = 2"""),
        C("""for b in BALANCEOS:
    !python src/entrenar_directo.py buscar --nombre directo_{b} --balanceo {b} --configs {CONFIGS} --device cuda --workers {WORKERS}
    guardar()"""),
        C("""import json, pandas as pd
for b in BALANCEOS:
    r = json.load(open(f"logs/directo/directo_{b}/resumen.json"))
    print(b, "| F1 macro val (3 semillas):", round(r["val_f1_macro_media"], 3), "±", round(r["val_f1_macro_std"], 3), "| semilla mediana", r["semilla_mediana"])
    display(pd.read_csv(f"logs/directo/directo_{b}/trials.csv"))"""),
        M("""## Qué llevar al avance de tesis
F1 macro de validación del clasificador directo (media ± DE entre 3 semillas), sus curvas de entrenamiento y, si se corrió, la tabla de
E5. Es el brazo de comparación de H3: la diferencia con el híbrido se calcula en C4."""),
    ]


def nb_c4():
    return [
        M("""# C4 · Inferencia híbrida y experimentos E1-E6 (Plan de tesis v7)

**Parte A — desarrollo (validación):** inferencia con la segmentación neuronal y con la convencional, variantes de E4 y perturbaciones
de E6, y el análisis de `src/experimentos.py`. Es lo que va al **avance**.

**Parte B — prueba congelada (solo al cierre de la tesis):** congelar modelos y umbrales, inferir la prueba **una sola vez** y calcular
HG y H1-H4. Está protegida por `EJECUTAR_PRUEBA = False` y por la huella SHA-256 del protocolo.

""" + AVISO),
        C(CONFIG),
        C("""EJECUTAR_PRUEBA = False      # True solo con la muestra completa del plan, modelos congelados y umbrales del piloto
E4 = True                    # variantes de corrección de brillo / color (requiere configs/sesiones.yaml para 'brillo_color')
E6 = True                    # perturbaciones leves de luminancia"""),
        M("## A1. Inferencia en validación: brazos de E1 (neuronal y convencional)"),
        C("""!python src/inferir_hibrido.py --subset val --segmentacion neuronal --nombre neuronal_base --device cuda:0
!python src/inferir_hibrido.py --subset val --segmentacion convencional --nombre convencional_base
guardar()"""),
        C("""if E4:
    !python src/inferir_hibrido.py --subset val --preproc brillo --nombre neuronal_e4_brillo --device cuda:0
    !python src/inferir_hibrido.py --subset val --preproc brillo_color --nombre neuronal_e4_brillo_color --device cuda:0
if E6:
    for p in ["luz_mas", "luz_menos", "gamma_alto", "gamma_bajo"]:
        !python src/inferir_hibrido.py --subset val --perturbacion {p} --nombre neuronal_e6_{p} --device cuda:0
guardar()"""),
        M("## A2. Análisis de desarrollo (E1, E2, E3, E4, E5, E6, validez de atributos y latencia)"),
        C("""!python src/experimentos.py analizar
guardar()"""),
        C("""from src import experimentos as ex
r = ex.cargar_ultimo()
D = r["desarrollo"]
import pandas as pd
if "hibrido_val" in D: display(pd.DataFrame(D["hibrido_val"]["por_categoria"]))
for k in ("E4", "E5", "E6"):
    if D.get(k): print(k); display(pd.DataFrame(D[k]))"""),
        M("""### Qué llevar al avance de tesis (Capítulo III)
* F1 macro, kappa y sensibilidad de Fábrica del **híbrido** en validación, con IC, y cuántos frutos quedaron sin categoría por falta de
  escala px→mm.
* **E1** (si hay escala): MAE convencional frente a neuronal; **E2**: sensibilidad de Fábrica con 1 y 5 vistas; **E3**: F1 híbrido
  frente a directo. Todo de **validación**: se presenta como evidencia preliminar, sin aceptar ni rechazar hipótesis.
* La validez de los atributos neuronales frente al panel (comparable con la auditoría del sprint final del modelo clásico)."""),
        M("""## B. Prueba congelada (UNA sola vez, al cierre de la tesis)
Requisitos: partición definitiva (`python src/particion.py --forzar` con la muestra completa), umbrales del piloto congelados, modelos
elegidos y congelados, y los archivos del panel y de los operarios. El protocolo impide repetir la prueba con el mismo nombre."""),
        C("""if EJECUTAR_PRUEBA:
    !python src/experimentos.py congelar --directo directo_ninguno
    !python src/inferir_hibrido.py --subset test --segmentacion neuronal --nombre neuronal_final --device cuda:0
    !python src/inferir_hibrido.py --subset test --segmentacion convencional --nombre convencional_final
    !python src/entrenar_directo.py predecir --nombre directo_ninguno --subset test --device cuda
    !python src/experimentos.py analizar
    guardar()
else:
    print("Prueba NO ejecutada (EJECUTAR_PRUEBA = False).")"""),
    ]


def escribir(nombre: str, celdas: list) -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = celdas
    nb.metadata.update(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                       accelerator="GPU", colab=dict(provenance=[], gpuType="T4"))
    SALIDA.mkdir(parents=True, exist_ok=True)
    ruta = SALIDA / nombre
    nbf.write(nb, ruta)
    return ruta


if __name__ == "__main__":
    for n, f in (("C1_Datos_Escala_y_Anotacion.ipynb", nb_c1), ("C2_Segmentacion.ipynb", nb_c2),
                 ("C3_Clasificador_Directo.ipynb", nb_c3), ("C4_Inferencia_Hibrida_y_Experimentos.ipynb", nb_c4)):
        print(escribir(n, f()))
