# 🍋 Clasificación comercial poscosecha del limón sutil con visión por computadora

Proyecto de tesis (Maestría en IA – UNI), **alineado con el Plan de tesis v7** ([`tesis/Plan_de_Tesis_Limon_UNI_v7.docx`](tesis/Plan_de_Tesis_Limon_UNI_v7.docx)).
Sistema **híbrido**: una red neuronal **solo segmenta** el fruto y sus defectos (YOLOv8-seg; Mask R-CNN como único alternativo); el **calibre**, el **color**,
la **severidad** y la **categoría** (Extra, Primera, Segunda, Tercera, Fábrica) salen de procedimientos analíticos y de una **regla jerárquica** explicable
(Fábrica si S ≥ θ_def o P_am ≥ p_am; si no, calibre 35 / 37 / 39 / 42 mm). Se compara con la **segmentación convencional** (E1), con **una sola vista** (E2),
con un **clasificador directo** ResNet-50 de cinco vistas (E3) y con los **operarios** (H4).

**Autores:** Angel Joel Alvarado Crisanto · Javier Fernandez Purizaca — **Asesor:** Ph.D. Glen Dario Rodriguez Rafael

---

## 🧭 Dos tracks en el repositorio

| Track | Qué es | Dónde se ejecuta | Estado |
|---|---|---|---|
| **A. Arquitectura del plan v7** | Segmentación neuronal + atributos + regla; clasificador directo; experimentos E1–E6; contrastes HG y H1–H4 | **Google Colab con GPU** · [`notebooks/colab/`](notebooks/colab) | Código completo y probado sin GPU (datos sintéticos); **pendiente de ejecutar** con los datos reales |
| **B. Línea base y avances clásicos** | Atributos clásicos de imagen + modelos de *machine learning* (baseline → S6 → validación → S7) | CPU, local · [`notebooks/`](notebooks) | **Ejecutado** (511 frutos, partición `cbd680356a79`, prueba intacta) |

El track B **no** es la arquitectura del plan: es la línea base y el estudio de desarrollo que sostiene el avance (y aporta la evidencia del brazo
*convencional* de E1). Qué resultados van en el avance de tesis: ver [`docs/arquitectura_colab.md`](docs/arquitectura_colab.md#qué-va-en-el-avance-de-tesis).

---

## 🚀 Primeros pasos

```bash
pip install -r requirements.txt          # local (track B); para el track A en Colab: requirements-colab.txt
python -m pytest -q                      # verifica el entorno (no necesita GPU ni imágenes)
```

### Archivos de datos (en `data/raw/`)
| Archivo | Contenido |
|---|---|
| `imagenes/<lote>_<fecha>_<id_fruto>_<vista>.jpg` | vista: `0`, `90`, `180`, `270`, `pedunculo` |
| `etiquetas.csv` | `id_fruto, lote, fecha, calibre_mm_ref, categoria_ref` + `color_panel, severidad_defecto_panel` (0–1) o `severidad_nivel_panel` (0–3), `tipo_defecto`, `piloto` |
| `calibracion_sesiones.csv` | `lote, fecha, mm_por_px` (o se genera con `escalas_de_sesiones` desde `patrones/patron_<lote>_<fecha>.jpg`) — **una fila por sesión** |
| `panel_evaluaciones.csv` | `id_fruto, evaluador, ronda, color, severidad_nivel \| severidad_defecto, [categoria], [rol]` |
| `operarios_clasificaciones.csv` | `id_fruto, operario, ronda, categoria, tiempo_s` (≥ 3 operarios) |
| `configs/sesiones.yaml` *(opcional)* | parches de la carta de color por sesión (E4, variante `brillo_color`) |

Plantillas en [`docs/plantillas/`](docs/plantillas) y diccionario en [`docs/diccionario_datos.md`](docs/diccionario_datos.md).

---

## A. Arquitectura del plan de tesis (Colab, GPU)

Guía paso a paso: 📘 [`docs/arquitectura_colab.md`](docs/arquitectura_colab.md). Los notebooks copian el repositorio desde Google Drive, instalan
`requirements-colab.txt` y guardan todo lo que producen (`logs/`, `models/`, `data/yolo/`) de vuelta en Drive.

| Notebook | Paso del plan | Módulos |
|---|---|---|
| [`C1_Datos_Escala_y_Anotacion`](notebooks/colab/C1_Datos_Escala_y_Anotacion.ipynb) | Ingesta, **escala mm/px por sesión** (patrón 9 × 6, 25 mm), preanotación de contornos, control de calidad, submuestra | `ingesta`, `preprocesamiento`, `anotacion` |
| [`C2_Segmentacion`](notebooks/colab/C2_Segmentacion.ipynb) | YOLOv8-seg / Mask R-CNN del fruto y de los defectos; elección con validación; 3 semillas; **segmentación convencional** ajustada con el mismo criterio (E1) | `segmentacion`, `segmentacion_convencional` |
| [`C3_Clasificador_Directo`](notebooks/colab/C3_Clasificador_Directo.ipynb) | ResNet-50 de 5 vistas (8 configuraciones × 3 semillas) y balanceos (E5) | `modelo_directo`, `entrenar_directo` |
| [`C4_Inferencia_Hibrida_y_Experimentos`](notebooks/colab/C4_Inferencia_Hibrida_y_Experimentos.ipynb) | Inferencia híbrida (neuronal y convencional), E4 y E6; análisis E1–E3 en validación; **congelar** y prueba única (HG, H1–H4) | `inferir_hibrido`, `experimentos`, `contrastes`, `protocolo` |

Orden por línea de comandos (equivalente a los notebooks):

| # | Paso | Comando |
|---|---|---|
| 1 | Ingesta y escala por sesión | `python src/ingesta.py` · `python -c "from src import preprocesamiento as p; p.escalas_de_sesiones('data/raw')"` |
| 2 | Piloto: panel y umbrales | `python src/piloto.py evaluar` · `calibrar` · `congelar --theta-def 2 --p-am 0.30` |
| 3 | Partición (muestra completa) | `python src/particion.py` |
| 4 | Anotación | `python src/anotacion.py preanotar` · `submuestra` · `control-calidad` · `iou` |
| 5 | Segmentación neuronal (GPU) | `python src/segmentacion.py preparar` · `entrenar --tarea fruto` · `elegir --tarea fruto` · `semillas --tarea fruto` · `... --tarea defectos` |
| 6 | Segmentación convencional (E1) | `python src/segmentacion_convencional.py buscar` |
| 7 | Inferencia híbrida en validación | `python src/inferir_hibrido.py --subset val --segmentacion neuronal --nombre neuronal_base` · `--segmentacion convencional --nombre convencional_base` · `--preproc brillo --nombre neuronal_e4_brillo` · `--perturbacion luz_mas --nombre neuronal_e6_luz_mas` |
| 8 | Clasificador directo (GPU) | `python src/entrenar_directo.py buscar --nombre directo_ninguno --balanceo ninguno` (E5: `pesos`, `focal`, `aumento`, `combinacion`) |
| 9 | Análisis de desarrollo (validación) | `python src/experimentos.py analizar` |
| 10 | **Congelar** | `python src/experimentos.py congelar --directo directo_ninguno` |
| 11 | **Prueba, una sola vez** | `python src/inferir_hibrido.py --subset test --nombre neuronal_final` · `--segmentacion convencional --nombre convencional_final` · `python src/entrenar_directo.py predecir --nombre directo_ninguno --subset test` |
| 12 | Contrastes HG y H1–H4 (Holm) | `python src/experimentos.py analizar --hibrido neuronal_final --convencional convencional_final` |

## B. Línea base y avances clásicos (CPU, ejecutado)

| Notebook | Contenido | Corrida |
|---|---|---|
| [`EDA_basico`](notebooks/EDA_basico.ipynb) | Cuotas, diversificación, atajo de sesión (V de Cramér = 1,00) | — |
| [`Feature_Engineering`](notebooks/Feature_Engineering.ipynb) | Atributos clásicos y calibre con segmentación convencional | `logs/fe_runs/20261218_010155` |
| [`Importancia_Variables`](notebooks/Importancia_Variables.ipynb) · [`Baseline_basico`](notebooks/Baseline_basico.ipynb) | Importancia por permutación; baseline y regla | `logs/importancia_runs/20261218_011515`, `logs/baseline_runs/20261218_011537` |
| [`Hiperparametros`](notebooks/Hiperparametros.ipynb) · [`Mejora_Modelo`](notebooks/Mejora_Modelo.ipynb) | Búsqueda y escalera de mejora; sprint S6 (CV anidada, finalista) | `logs/hiperparametros_runs/20261218_011912`, `logs/mejora_runs/20261211_172037`, `logs/mejora_final_runs/20261211_172443` |
| [`Validacion_Experimental`](notebooks/Validacion_Experimental.ipynb) | Ablación, robustez, estabilidad, latencia, errores y *slicing* | `logs/validacion_runs/20261211_172747` |
| [`Sprint_Final_S7`](notebooks/Sprint_Final_S7.ipynb) | Validez de atributos, candidatos, regla de adopción preregistrada, salvaguarda | `logs/sprint_final_runs/20261218_001319` |

**Modelo clásico vigente:** `configs/finalista_clasico.json` (huella `143e2f073c56`): votación suave SVM + Extra-Trees + MLP con la regla *Fábrica primero*
(τ = 0,35). CV anidada ≈ 0,898; validación 0,863 [0,778; 0,932]. Es una **cota optimista** (atajo de sesión) y no sustituye a la arquitectura del plan.
Despliegue de laboratorio: `python src/despliegue_clasico.py exportar` → [`docs/plan_despliegue.md`](docs/plan_despliegue.md).

> ⚠️ **Bloqueos para el track A con los datos actuales** (detalle en [`docs/sprint_final.md`](docs/sprint_final.md)): 3 de 4 sesiones no tienen escala px→mm
> (las fechas de `calibracion_sesiones.csv` no coinciden con las de `etiquetas.csv`), `calibre_mm_ref` es casi constante dentro de Extra/Primera/Segunda,
> y cada categoría proviene de una sola sesión. Sin escala, E1 no es medible y la regla no asigna categorías por calibre; E2 (Fábrica) y la segmentación sí.

---

## 🗂️ Estructura
```
tesis/     Plan_de_Tesis_Limon_UNI_v7.docx · Tesis_Avance_Limon_UNI.docx      informe/figuras/  figuras usadas en el avance
configs/   proyecto.yaml (plan v7: rúbrica, E1–E6, H1–H4), hiperparametros.yaml, fe/baseline/mejora/mejora_final/validacion_experimental/sprint_final.yaml,
           finalista_clasico.json, salvaguarda_revision.json, umbrales_congelados.json, [modelos_congelados.json, sesiones.yaml]
src/
 ├─ config.py · regla_comercial.py · atributos.py                regla jerárquica (S, P_am, calibre), d_est y agregación de vistas
 ├─ ingesta.py · particion.py · eda.py · preprocesamiento.py      índices, partición por cuotas, EDA, escala mm/px, brillo/color (E4), perturbaciones (E6)
 ├─ anotacion.py · segmentacion.py · segmentacion_convencional.py anotación semiautomática, YOLOv8-seg / Mask R-CNN, Otsu + morfología (E1)
 ├─ features_imagen.py · inferir_hibrido.py                       atributos por vista y fase en línea del sistema híbrido
 ├─ modelo_directo.py · entrenar_directo.py                       ResNet-50 de 5 vistas, búsqueda, semillas y balanceo (E5)
 ├─ panel.py · operarios.py · piloto.py                           panel (κ de Fleiss, AC1), operarios, piloto
 ├─ estadistica.py · calibracion.py · contrastes.py               bootstrap, t pareada, McNemar exacta, permutación, Wald, Holm
 ├─ experimentos.py · protocolo.py · potencia.py                  E1–E6, congelamiento y prueba única (SHA-256), potencia
 ├─ matriz_consistencia.py · informe.py · api_inferencia.py       matriz (Anexo 1), informe técnico, API
 └─ track B: extraer_features.py, fe_*.py, transformadores.py, remuestreo.py, modelo_baseline.py, busqueda_hiperparametros.py, importancia.py,
             evidencia_hipotesis.py, mejora_modelo.py, modelo_jerarquico.py, mejora_final.py, validacion_experimental*.py, sprint_final*.py, despliegue_clasico.py
notebooks/ track B (CPU) · colab/ track A (GPU)          scripts/  constructores de notebooks y datos sintéticos de prueba
tests/     pytest (sin GPU)                                docs/     documentación por etapa, matriz y plantillas de datos
```

## 🧭 Matriz de consistencia
Anexo 1 del plan tesis: HG + P1–OE1–H1 … P4–OE4–H4 y **matriz de operacionalización** (X1–X7, Y0–Y6, Z1–Z5) con trazabilidad al repositorio.
📓 [`notebooks/Matriz_Consistencia.ipynb`](notebooks/Matriz_Consistencia.ipynb) · 📄 Word [`docs/Matriz_de_Consistencia.docx`](docs/Matriz_de_Consistencia.docx) ·
📝 Markdown [`docs/matriz_consistencia.md`](docs/matriz_consistencia.md) · ✏️ fuente única `docs/matriz_consistencia.yaml` (`python src/matriz_consistencia.py`).

## 📜 Licencia
Uso académico – Universidad Nacional de Ingeniería (UNI).
