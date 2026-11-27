# Mejora del modelo (indicaciones del docente)

**Indicación del docente:** *mejorar el modelo (usando mejores datasets, más feature engineering o más optimización de hiperparámetros) y, si los modelos no mejoran, probar otro algoritmo u otra arquitectura.*

Todo se ejecuta con `python src/mejora_modelo.py` (≈ 13 min con 2 núcleos; `--rapido` para probar) y se visualiza en `notebooks/Mejora_Modelo.ipynb`. Sirve el **track clásico** (variables por fruto de `data/processed/features_frutos.csv`): el repositorio no incluye las imágenes ni hay GPU, así que el modelo profundo y el sistema híbrido completo del plan v6 siguen pendientes.

## 1. Cómo se tradujo la indicación

| Indicación | Qué se hizo | Dónde |
|---|---|---|
| Mejores datos | Se quitó el **atajo de escala** (las variables en mm solo existen en la sesión de Fábrica) y se midió el atajo de sesión | `fe_columnas.COLS_DEPENDEN_DE_MM`, `mejora_modelo.diagnostico` |
| Más feature engineering | Nuevo conjunto **D** de 9 razones e interacciones **sin escala** (p. ej. `ped_diam_rel`, `area_rel`, `contraste_L`, `defecto_x_amarillez`), probado en 5 combinaciones de variables (A, A+C, A+C+D, A+B+C+D, A+B+C+D+S) | `fe_columnas.COLS_D` |
| Más optimización de hiperparámetros | Presupuesto de **32** candidatos por algoritmo (antes 24), el mismo para todos; espacios nuevos | `configs/mejora.yaml` |
| Otro algoritmo | SVM-RBF, Extra-Trees, Gradient Boosting y MLP, junto a kNN, regresión logística, RF y Naive Bayes | `fe_pipeline.crear_modelo` |
| Otra arquitectura | Votación suave de los 3 mejores y **clasificador jerárquico en dos etapas** (Fábrica con defecto/color; luego calibre con geometría), análogo clásico de la regla jerárquica del plan | `modelo_jerarquico.py` |

**Protocolo (el mismo del baseline):** partición congelada (huella `cbd680356a79`), CV estratificada 5 pliegues × 3 semillas **solo sobre train**, validación como control y **TEST sin tocar** (una prueba lo verifica: `test_la_mejora_no_toca_test`). Cada configuración se compara de forma pareada con la referencia (prueba t corregida de Nadeau y Bengio + Holm).

## 2. Resultados (corrida `20261127_011215`; train 312, val 74, test 125 sin usar)

| Peldaño | Configuración | CV F1 macro | CV recall Fábrica | VAL F1 macro | Δ vs S1 (p Holm) |
|---|---|---|---|---|---|
| S0 | kNN k=5, variables originales **con** mm (baseline) | 0,897 ± 0,029 | 0,941 | 0,934 | — |
| S1 | el mismo kNN **sin** las variables en mm | 0,873 ± 0,039 | 0,810 | 0,877 | — |
| S2 | mejor algoritmo por defecto: Extra-Trees, variables A | 0,904 ± 0,040 | 0,870 | 0,904 | +0,031 (1,00) |
| S3 | mejor optimizado: SVM (C = 12,7; γ = 0,068) | 0,919 ± 0,036 | 0,920 | 0,891 | +0,046 (1,00) |
| S5 | votación suave de SVM + MLP + kNN | **0,922 ± 0,036** | 0,903 | 0,904 | +0,049 (0,65) |
| S5 | clasificador jerárquico en dos etapas | 0,856 ± 0,052 | **0,925** | 0,835 | — |

Archivos de la corrida: `logs/mejora_runs/20261127_011215/` (`escalera.csv`, `comparaciones.csv`, `efecto_hiperparametros.csv`, `hpo_trials.csv`, `diagnostico.json`, `tabla_mejora.md`…).

## 3. Lectura honesta

1. **Ninguna mejora queda demostrada.** De 50 comparaciones frente a S1, 0 alcanzan p Holm < 0,05. La votación (la mejor) tiene p = 0,015 sin corregir, pero 0,65 con Holm, y además es el ganador entre 50 configuraciones: su CV está sesgada hacia arriba. En validación (74 frutos) queda en 0,904, no por encima de lo que ya había con otros modelos.
2. **El baseline original estaba inflado por el atajo de escala.** Quitar las variables en mm baja el kNN de 0,897 a 0,873 y el recall de Fábrica de 0,94 a 0,81 (Fábrica es la única categoría con mm). La referencia correcta es S1, no S0.
3. **Más feature engineering no ayudó.** El conjunto A fue el mejor en promedio (0,866); agregar C, D, B o S lo bajó (0,833–0,857). Es coherente con las ablaciones previas del repositorio. D es invariante a la escala pero no aportó.
4. **Más hiperparámetros ayudó donde el algoritmo es sensible.** SVM pasó de 0,873 a 0,919 (+0,047, p = 0,081 sin corregir) y kNN de 0,873 a 0,902 (+0,028, p = 0,063); en RF, Extra-Trees, MLP, regresión logística, Gradient Boosting y Naive Bayes la ganancia fue de 0,01 o menos. El rango de candidatos de SVM va de 0,33 a 0,92: sin búsqueda, un SVM mal ajustado es peor que cualquier otro modelo.
5. **Otros algoritmos:** los de mayor F1 por defecto fueron Extra-Trees (0,904) y MLP (0,901); Naive Bayes es claramente el peor (0,78). **Otra arquitectura:** la votación sube el promedio y reduce la dispersión entre pliegues; el jerárquico queda 0,017 por debajo del kNN en F1 macro, pero es el que mejor detecta Fábrica (recall 0,925 frente a 0,810 del kNN).

## 4. Datos: por qué el F1 alto no prueba generalización (y qué corregir)

| Hallazgo | Evidencia | Qué hacer |
|---|---|---|
| **La categoría casi coincide con la sesión** | V de Cramér categoría–lote = 1,00 y categoría–fecha = 1,00. Fábrica solo sale de L1·20261006, Segunda de L1·20261018, Extra de L2·20261013; Primera y Tercera de L3·20261015 | Completar la muestra diversificada de la sección 4.4 del plan: cada categoría en ≥ 3 lotes y ≥ 4 fechas, ningún lote o fecha con más del 35 % de una categoría |
| **El modelo identifica la sesión igual o mejor que la categoría** | F1 macro al predecir la sesión: kNN 0,891 y RF 0,907, frente a 0,863 y 0,869 para la categoría | Mientras no haya diversificación, interpretar los F1 como cota optimista |
| **Evaluación intra-sesión** (L3, único lote con dos categorías: Primera y Tercera) | F1 macro 0,91–0,94 en CV (122 frutos) y 0,90–0,97 en validación (29 frutos) | Es la señal más limpia disponible, pero es un solo par de clases muy separadas en calibre |
| **Variables en mm solo para una sesión** | `calibracion_sesiones.csv` trae L1·20261013, L2·20261015 y L3·20261018, pero las sesiones de `etiquetas.csv` son L1·20261018, L2·20261013 y L3·20261015; solo coincide L1·20261006 (100 frutos) | Revisar las fechas de ese archivo. Sin esto H1 (OE1) no es medible en 411 de 511 frutos |
| **Calibre de referencia casi constante por categoría** | Extra: 39,13 ± 0,06 mm; Primera: 37,08 ± 0,21 mm | Confirmar que `calibre_mm_ref` se midió fruto a fruto con el vernier y no se asignó por categoría; H1 depende de ello |
| **57 imágenes duplicadas** (EDA) | El índice de imágenes no guarda hash, así que no se puede saber si un duplicado cae en train y en val | Calcular el hash al ingerir y excluir duplicados antes de particionar |

## 5. Qué sigue

1. **Datos primero:** corregir `calibracion_sesiones.csv`, verificar el calibre de referencia y ampliar la muestra según la sección 4.4. Luego volver a ejecutar `python src/particion.py --forzar` y `python src/mejora_modelo.py`.
2. **Con la muestra diversificada**, congelar **un solo finalista** (hoy: votación de SVM + MLP + kNN sobre el conjunto A) y compararlo una vez con el baseline sobre validación nueva, sin la multiplicidad de 50 comparaciones.
3. **Modelo profundo (cuando haya GPU e imágenes):** el espacio de búsqueda ya está definido (`hiperparametros.yaml: espacio_profundo`). Si el ResNet-50 de 5 vistas no mejora, las alternativas razonables son otra arquitectura de base (EfficientNet o ConvNeXt pequeños) y más aumento de datos dirigido a Tercera y Fábrica; no se ejecutó nada de esto aquí.

## 6. Pruebas

`tests/test_mejora.py` (14 pruebas): exclusión de las variables en mm y de las derivadas de ellas, conjunto D sin estado y sin faltantes, razones invariantes a la distancia, los ocho algoritmos aceptan su espacio, mismo presupuesto para todos, clasificador jerárquico (probabilidades suman 1, sin Fábrica no falla, clonable, sin mm), comparación pareada y **TEST intacto**.
