# Arquitectura del plan de tesis en Google Colab

Esta guía explica cómo ejecutar el **track A**, es decir el sistema que propone el Plan de tesis: segmentación neuronal, atributos analíticos y regla jerárquica, junto con el clasificador directo y los experimentos E1 a E6.
También explica **qué resultados van en el avance de tesis**.

## 1. Preparación (una sola vez)

1. Sube la carpeta del repositorio a Google Drive en `MiUnidad/LemonQualityClassification/`. Debe incluir `data/raw/` con las imágenes y los CSV.
2. En Colab, ve a *Entorno de ejecución → Cambiar tipo* y elige **GPU (T4 o superior)**.
3. Cada notebook de `notebooks/colab/` empieza con una celda CONFIG. Esa celda hace cinco cosas:
   - monta Drive;
   - copia el repositorio a `/content` (el disco local es más rápido);
   - instala `requirements-colab.txt`;
   - comprueba la GPU;
   - define `guardar()`, que devuelve a Drive `logs/`, `models/`, `data/processed/`, `data/anotaciones/` y `data/yolo/`.
   Llama a `guardar()` al final de cada bloque largo. Colab borra `/content` cuando se desconecta.

## 2. Orden de ejecución

| Notebook | Qué hace | Qué produce | Tiempo aprox. (T4, ≈ 500 frutos) |
|---|---|---|---|
| **C1_Datos_Escala_y_Anotacion** | Hace la ingesta, calcula la escala mm/px de cada sesión a partir del patrón de ajedrez y comprueba que todas las sesiones la tengan. También preanota los contornos (los exporta para CVAT o Roboflow), hace el control de calidad (IoU entre anotadores) y arma la submuestra | `data/raw/calibracion_sesiones.csv`, `data/anotaciones/` | 10–20 min + corrección manual |
| **C2_Segmentacion** | Entrena YOLOv8-seg (Mask R-CNN es opcional) para el fruto y los defectos, elige con validación, repite con 3 semillas y ajusta la **segmentación convencional** con el mismo criterio | `logs/segmentacion/…/modelo_elegido.json`, `trials*.csv` | 1–3 h con 8 configuraciones; 20–40 min con 2 |
| **C3_Clasificador_Directo** | Entrena ResNet-50 con 5 vistas (8 configuraciones × 3 semillas) y los balanceos de E5 | `logs/directo/<nombre>/` | 2–4 h; 30–60 min con 2 configuraciones |
| **C4_Inferencia_Hibrida_y_Experimentos** | Hace la inferencia híbrida en validación (neuronal y convencional, más E4 y E6) y el análisis E1–E3. Al final, congela y ejecuta la prueba única | `logs/inferencia/<nombre>/`, `logs/resultados/<corrida>/resultados.json` | 10–30 min |

La **prueba** está protegida de tres formas: `EJECUTAR_PRUEBA = False`, la congelación de modelos y umbrales (`experimentos.py congelar`) y la huella SHA-256 de `protocolo.py`.
Solo se ejecuta una vez, cuando se cumplen las tres condiciones siguientes:
- se tiene la muestra completa (1 500 frutos válidos);
- el piloto ya fijó los umbrales;
- todas las sesiones tienen escala.

### Antes de empezar con los datos actuales (≈ 100 frutos por categoría)

- **Escala:** con los datos actuales solo la sesión `L1 · 20261006` tiene mm/px. Hay que corregir las fechas de `calibracion_sesiones.csv` o fotografiar el patrón de las otras sesiones.
  Sin escala, C4 sigue funcionando:
  - informa qué sesiones no tienen escala;
  - mide la segmentación y la sensibilidad de Fábrica (E2);
  - marca E1 como *sin evidencia*;
  - deja *sin categoría* a los frutos que dependen del calibre.
- **Calibre de referencia:** antes de usar E1, verifica fruto a fruto que `calibre_mm_ref` coincide con las planillas del vernier (ver `docs/sprint_final.md`, M1).
- **Presupuesto:** con pocos frutos, usa `CONFIGS_YOLO = 2` en C2 y `CONFIGS = 2` con `BALANCEOS = ["ninguno"]` en C3, y **decláralo** en el avance como desviación del plan (el plan pide 8).

## 3. Qué va en el avance de tesis

El avance se presenta al docente con la **muestra parcial** (511 frutos, partición provisional). Por eso **ningún resultado es confirmatorio** y la prueba no se toca.
La regla es esta: *todo lo que se reporte sale del conjunto de validación (o de la validación cruzada en train) y se presenta como resultado de desarrollo*.

| Resultado | ¿Va en el avance? | Dónde (plantilla UNI) | Cómo presentarlo |
|---|---|---|---|
| EDA, cuotas, diversificación, atajo de sesión | **Sí** (ya ejecutado) | Cap. III – Datos | Descriptivo; justifica por qué la muestra parcial no basta |
| Track B: baseline → S6 → validación experimental → S7 | **Sí** (ya ejecutado) | Cap. III – Línea base y estudio de desarrollo | Línea base clásica. F1 de validación 0,863 [0,778; 0,932] como **cota optimista**. No es la arquitectura propuesta |
| Calibre con segmentación convencional (FE y S7) | **Sí** | Cap. III – E1, brazo convencional | Descriptivo: solo una sesión tiene escala; H1 no es contrastable todavía |
| Auditoría S7 (validez de atributos, bloqueos) | **Sí** | Cap. III – Limitaciones y decisiones | Justifica que la regla necesita la segmentación neuronal |
| Implementación de la arquitectura v7 (módulos, pruebas) | **Sí** | Cap. III – Implementación de la arquitectura propuesta | Tabla de módulos y estado; validada con datos sintéticos |
| **Colab C2**: IoU, Dice y AP de la segmentación en validación | **Sí, si se ejecuta antes de presentar** | Cap. III – Resultados de desarrollo de la arquitectura | Tabla de configuraciones y elegida; IoU de las 3 semillas |
| **Colab C3**: F1 macro del clasificador directo en validación | **Sí, si se ejecuta** | Ídem | Con el presupuesto reducido declarado |
| **Colab C4**: F1 macro del híbrido en validación, sensibilidad de Fábrica 1 vs 5 vistas (E2) y diferencia híbrido − directo (E3) | **Sí, si se ejecuta** | Ídem | Estimación con IC 95 % por bootstrap; **sin valor p ni decisión sobre H2/H3** |
| E1 (MAE convencional frente a neuronal) | **Solo si todas las sesiones tienen escala** | Ídem | Si no, se informa como bloqueado |
| E4, E5, E6 | Opcional | Ídem | Exploratorios |
| Contrastes HG y H1–H4 en la prueba | **No** | Tesis final, Cap. IV | Una sola vez, con 1 500 frutos y todo congelado |

**En resumen:**
- Lo que ya tienes ejecutado sin GPU (baseline y avances) **sí entra**, como línea base y estudio de desarrollo.
- Lo que ejecutes en Colab **también entra**, como resultados de desarrollo de la arquitectura propuesta medidos en validación.
- Ninguno de los dos sustituye a los contrastes, que quedan para la tesis final.

Si no alcanzas a correr Colab antes de la presentación, deja esas tablas como *pendientes de ejecución*. La plantilla de avance ya trae esos marcadores.

## 4. Cómo se lleva cada experimento al código

| Plan v7 | Código | Salida en `resultados.json` |
|---|---|---|
| E1 / H1: convencional frente a neuronal (calibre) | `segmentacion_convencional.py`, `inferir_hibrido.py --segmentacion`, `experimentos.e1_segmentacion`, `contrastes.contraste_h1` | `desarrollo.E1`, `prueba.contrastes.H1` |
| E2 / H2: 1 frente a 5 vistas (Fábrica) | `experimentos.e2_vistas`, `contrastes.contraste_h2` (McNemar exacta) | `desarrollo.E2`, `prueba.contrastes.H2` |
| E3 / H3: híbrido frente a directo | `entrenar_directo.py`, `experimentos.e3_arquitecturas`, `contrastes.contraste_h3` (permutación pareada) | `desarrollo.E3`, `prueba.contrastes.H3` |
| H4: sistema frente a operarios | `operarios.py`, `contrastes.contraste_h4` (Wald, δ = 0,05) | `prueba.contrastes.H4` |
| HG: F1 macro ≥ 0,85 | `contrastes.contraste_general` (IC bootstrap estratificado, B = 5 000) | `prueba.contrastes.HG` |
| E4 / E5 / E6 | `preprocesamiento.py`, `entrenar_directo.py --balanceo`, `PERTURBACIONES_E6` | `desarrollo.E4`, `E5`, `E6` |
| Holm (m = 4) | `contrastes.familia_holm` | `prueba.contrastes.decision` |
