# Mejora del modelo (indicaciones del docente)

**Indicación del docente:** *mejorar el modelo (usando mejores datasets, más feature engineering o más optimización de hiperparámetros) y, si los modelos no mejoran, probar otro algoritmo u otra arquitectura.*
**Observación posterior:** *cada modelo debe tener su propio manejo de hiperparámetros (no los mismos para todos) y debe indicarse qué modelo se debe utilizar.* Esta versión corrige ambas cosas (sección 1.1 y sección 0).

Todo se ejecuta con `python src/mejora_modelo.py` (≈ 12 min con 2 núcleos; `--rapido` para probar) y el cierre con `python src/mejora_final.py` (≈ 3 min). Se visualiza en `notebooks/Mejora_Modelo.ipynb`. Sirve el **track clásico** (variables por fruto de `data/processed/features_frutos.csv`): el repositorio no incluye las imágenes ni hay GPU, así que el modelo profundo y el sistema híbrido completo siguen pendientes.

## 0. Modelo que se debe utilizar

| | |
|---|---|
| **Modelo** | `configs/finalista_clasico.json` · **finalista_clasico_S6**, huella `143e2f073c56` |
| **Qué es** | Votación suave (promedio de probabilidades) de **SVM-RBF + Extra-Trees + MLP**, más la regla **Fábrica primero**: si P(Fábrica) ≥ 0,35, el fruto es Fábrica; si no, gana la categoría más probable entre las demás |
| **Cada miembro con su propio manejo** | **SVM:** variables A+B+C+D+S (44), escaladas, C = 12,70, γ = 0,068 · **Extra-Trees:** variables A (28), sin escalar, 300 árboles, `max_features = sqrt` (su valor por defecto ganó la búsqueda) · **MLP:** variables A (28), escaladas, 1 capa de 64, `relu`, α = 0,047, tasa de aprendizaje 0,0013 |
| **Cómo se eligió** | Solo con train: cada algoritmo buscó sus propios hiperparámetros (S3), se votó con los 3 mejores (S5) y el cierre S6 fijó τ con predicciones fuera de pliegue y congeló el modelo con huella |
| **Rendimiento esperado** | F1 macro ≈ **0,898** (CV anidada: la estimación honesta del procedimiento) · validación 0,863 [0,780; 0,932] · recall de Fábrica en validación 0,857 |
| **Cómo usarlo** | `python src/despliegue_clasico.py exportar` → `models/finalista_clasico.joblib`; luego `python src/despliegue_clasico.py clasificar --imagenes v0.jpg v90.jpg v180.jpg v270.jpg ped.jpg` |
| **No usar** | S0 (aprovecha el atajo de escala de las variables en mm), el clasificador jerárquico (F1 0,856) ni un algoritmo suelto elegido por su F1 de CV (sesgo del ganador) |

## 1. Cómo se tradujo la indicación

| Indicación | Qué se hizo | Dónde |
|---|---|---|
| Mejores datos | Se quitó el **atajo de escala** (las variables en mm solo existen en la sesión de Fábrica) y se midió el atajo de sesión | `fe_columnas.COLS_DEPENDEN_DE_MM`, `mejora_modelo.diagnostico` |
| Más feature engineering | Conjunto **D** de 9 razones e interacciones **sin escala**, probado en 5 combinaciones (A, A+C, A+C+D, A+B+C+D, A+B+C+D+S); **cada algoritmo elige la suya** | `fe_columnas.COLS_D` |
| Más optimización de hiperparámetros | **Cada algoritmo con su propio espacio, balanceo y presupuesto** (sección 1.1) | `configs/mejora.yaml → modelos` |
| Otro algoritmo | SVM-RBF, Extra-Trees, Gradient Boosting y MLP, junto a kNN, regresión logística, RF y Naive Bayes | `fe_pipeline.crear_modelo` |
| Otra arquitectura | Votación suave de los 3 mejores (cada uno con sus variables) y **clasificador jerárquico en dos etapas** | `modelo_jerarquico.py` |

**Protocolo:** partición congelada (huella `cbd680356a79`), CV estratificada 5 pliegues × 3 semillas **solo sobre train**, validación como control y **TEST sin tocar** (`test_la_mejora_no_toca_test`). Cada configuración se compara de forma pareada con la referencia (prueba t corregida de Nadeau y Bengio + Holm).

### 1.1 Manejo propio de cada algoritmo (corrección)

En la versión anterior, cada algoritmo tenía su espacio, pero el resto del manejo era **común**: todos se compararon en S2 con valores por defecto compartidos, se eligió **un solo** conjunto de variables para todos (el mejor en promedio), todos recibieron **32 candidatos** sin importar el tamaño de su espacio y todos pasaban por el mismo escalado y las mismas opciones de balanceo. Ahora cada algoritmo tiene **su perfil** en `configs/mejora.yaml → modelos`:

| Algoritmo | Familia | ¿Escala? | Balanceo que admite | Valores por defecto propios | Hiperparámetros que busca | Presupuesto |
|---|---|---|---|---|---|---|
| kNN | distancias | sí (la distancia depende de la escala) | ninguno (duplicar frutos deforma los vecindarios) | k = 5, uniforme, p = 2 | k, pesos, p | **36** = rejilla completa 9 × 2 × 2 |
| Regresión logística | lineal | sí | ninguno / pesos | C = 1 | C | 12 (un parámetro) |
| Naive Bayes | probabilístico | no (es invariante a la escala) | ninguno | `var_smoothing` = 1e-9 | `var_smoothing` | 10 (un parámetro) |
| Random Forest | árboles (bagging) | no (cortes por umbral) | ninguno / pesos | 300 árboles, `sqrt` | árboles, profundidad, hoja mínima, `max_features` | 40 |
| Extra-Trees | árboles aleatorizados | no | ninguno / pesos | 300 árboles, `sqrt` | ídem | 40 |
| Gradient Boosting | árboles (boosting) | no | ninguno / pesos | lr 0,1, 100 iteraciones, 31 hojas | lr, iteraciones, hojas, hoja mínima, L2 | **48** (5 parámetros) |
| SVM-RBF | kernel | sí | ninguno / pesos | C = 1, γ = `scale` | C, γ | 40 (dos continuos que interactúan) |
| MLP | red neuronal | sí | ninguno / sobremuestreo | 64 neuronas, `relu`, α = 0,001 | arquitectura, activación, α, tasa de aprendizaje | 40 |

Dos reglas más: **(i)** en S2, cada algoritmo prueba los 5 conjuntos de variables con **sus** valores por defecto y se queda con el suyo; **(ii)** en S3, el candidato 0 de cada búsqueda es **su** valor por defecto, de modo que la optimización nunca termina por debajo de no optimizar. El efecto de optimizar se mide contra ese defecto propio, con las mismas variables y los mismos pliegues.

## 2. Resultados (corrida `20261211_172037`; train 312, val 74, test 125 sin usar)

**S2 · F1 macro de CV por algoritmo y conjunto de variables** (cada uno con sus valores por defecto; en negrita, el que elige cada algoritmo):

| Algoritmo | A | A+C | A+C+D | A+B+C+D | A+B+C+D+S |
|---|---|---|---|---|---|
| Extra-Trees | **0,904** | 0,896 | 0,900 | 0,900 | 0,894 |
| MLP | **0,901** | 0,892 | 0,898 | 0,884 | 0,892 |
| Random Forest | **0,878** | 0,877 | 0,871 | 0,864 | 0,876 |
| SVM | 0,873 | 0,868 | 0,871 | 0,872 | **0,875** |
| kNN | **0,873** | 0,867 | 0,863 | 0,848 | 0,855 |
| Gradient Boosting | 0,865 | **0,877** | 0,865 | 0,869 | 0,862 |
| Regresión logística | 0,857 | **0,860** | 0,849 | 0,848 | 0,855 |
| Naive Bayes | 0,805 | **0,827** | 0,815 | 0,741 | 0,743 |

**S3 · mejor configuración de cada algoritmo tras su propia búsqueda**, y efecto de optimizar frente a su propio defecto:

| Algoritmo | Variables | Mejores hiperparámetros | CV F1 macro | Δ vs. su defecto (p Holm) | VAL F1 |
|---|---|---|---|---|---|
| SVM | A+B+C+D+S | C = 12,70; γ = 0,068 | **0,908** ± 0,030 | +0,034 (1,00) | 0,837 |
| Extra-Trees | A | su valor por defecto | 0,904 ± 0,034 | 0,000 | 0,919 |
| MLP | A | 64 neuronas, α = 0,047, lr = 0,0013 | 0,904 ± 0,036 | +0,003 (1,00) | 0,863 |
| kNN | A | k = 3, uniforme, p = 1 | 0,902 ± 0,038 | +0,028 (0,51) | 0,889 |
| Random Forest | A | 400 árboles, `log2`, pesos de clase | 0,884 ± 0,046 | +0,006 (1,00) | 0,875 |
| Gradient Boosting | A+C | su valor por defecto | 0,877 ± 0,043 | 0,000 | 0,890 |
| Regresión logística | A+C | su valor por defecto (C = 1) | 0,860 ± 0,042 | 0,000 | 0,906 |
| Naive Bayes | A+C | su valor por defecto | 0,827 ± 0,043 | 0,000 | 0,769 |

**Escalera completa:**

| Peldaño | Configuración | CV F1 macro | CV recall Fábrica | VAL F1 macro |
|---|---|---|---|---|
| S0 | kNN k = 5, variables originales **con** mm (baseline) | 0,897 ± 0,029 | 0,941 | 0,934 |
| S1 | el mismo kNN **sin** las variables en mm | 0,873 ± 0,039 | 0,810 | 0,877 |
| S2 | mejor algoritmo con sus valores por defecto: Extra-Trees, A | 0,904 ± 0,034 | 0,892 | 0,919 |
| S3 | mejor optimizado: SVM sobre A+B+C+D+S | 0,908 ± 0,030 | 0,936 | 0,837 |
| S5 | **votación SVM + Extra-Trees + MLP** (cada uno con sus variables) | **0,909** ± 0,043 | 0,903 | 0,863 |
| S5 | clasificador jerárquico en dos etapas | 0,856 ± 0,052 | — | 0,835 |

Archivos de la corrida: `logs/mejora_runs/20261211_172037/` (`perfiles_algoritmos.csv`, `escalera.csv`, `hpo_trials.csv`, `hpo_mejores.csv`, `efecto_hiperparametros.csv`, `comparaciones.csv`, `diagnostico.json`…). La corrida anterior, con manejo común, queda en `logs/mejora_runs/20261127_011215/` como referencia histórica.

## 3. Lectura

1. **Ninguna mejora queda demostrada.** De 50 comparaciones frente a S1, 0 alcanzan p Holm < 0,05. Las únicas diferencias significativas son **empeoramientos** de Naive Bayes con las variables transformadas (B).
2. **Con su propio manejo, optimizar solo ayuda a quien lo necesita.** SVM (+0,034) y kNN (+0,028) mejoran claramente al ajustarse. En Extra-Trees, Gradient Boosting, regresión logística y Naive Bayes, **su propio valor por defecto fue el mejor candidato**, y en MLP y Random Forest la ganancia es ≤ 0,006. Es la consecuencia esperada de darle a cada uno su punto de partida razonable: con un defecto común e inadecuado, la "ganancia por optimizar" parecía mayor de lo que era.
3. **Cada algoritmo prefiere variables distintas.** Los árboles, MLP y kNN rinden mejor con el conjunto **A**. Gradient Boosting, regresión logística y Naive Bayes, con **A+C** (variables de dominio). SVM, con el conjunto completo filtrado (A+B+C+D+S). Forzar un conjunto común, como antes, perjudica a unos para favorecer a otros.
4. **El orden cambió respecto de la versión anterior y eso es información, no un fallo.** Antes, el SVM optimizado sobre A llegaba a 0,919. Ahora el SVM eligió A+B+C+D+S con su valor por defecto (0,875 frente a 0,873 en A, un empate) y, optimizado ahí, llega a 0,908. Elegir las variables antes que los hiperparámetros es un procedimiento secuencial razonable, pero no garantiza la mejor pareja. Buscar ambas cosas a la vez queda como mejora (sección 6).
5. **El baseline original estaba inflado por el atajo de escala.** Quitar las variables en mm baja el kNN de 0,897 a 0,873 y el recall de Fábrica de 0,94 a 0,81. La referencia correcta es S1.

## 4. Datos: por qué el F1 alto no prueba generalización

| Hallazgo | Evidencia | Qué hacer |
|---|---|---|
| **La categoría casi coincide con la sesión** | V de Cramér categoría–lote = 1,00 y categoría–fecha = 1,00 | Completar la muestra diversificada de la sección 4.4 del plan: cada categoría en ≥ 3 lotes y ≥ 4 fechas |
| **El modelo identifica la sesión igual o mejor que la categoría** | F1 macro al predecir la sesión: kNN 0,891 y RF 0,907, frente a 0,863 y 0,869 para la categoría | Interpretar los F1 como cota optimista |
| **Evaluación intra-sesión** (L3, Primera y Tercera) | Votación: F1 0,909 en CV (122 frutos) y 0,965 en validación (29 frutos) | Es la señal más limpia disponible |
| **Variables en mm solo para una sesión** | Solo coincide L1·20261006 entre `calibracion_sesiones.csv` y `etiquetas.csv` | Revisar las fechas de ese archivo; sin esto, H1 no es medible |
| **Calibre de referencia casi constante por categoría** | Extra 39,13 ± 0,06 mm; Primera 37,08 ± 0,21 mm | Confirmar la medición fruto a fruto con el vernier |
| **57 imágenes duplicadas** (EDA) | El índice no guarda hash | Calcular el hash al ingerir y excluir duplicados antes de particionar |

## 5. Sprint final (S6): cierre de la mejora y congelamiento

`python src/mejora_final.py` (configuración en `configs/mejora_final.yaml`; corrida `20261211_172443`). No abre búsquedas nuevas. La CV anidada repite el procedimiento **con el mismo manejo por algoritmo** (cada uno con sus variables y el 30 % de su presupuesto en cada pliegue externo).

| Pregunta | Prueba | Resultado |
|---|---|---|
| ¿Cuánto del F1 del ganador es suerte de haberlo elegido entre 50 configuraciones? | **CV anidada** (15 pliegues externos) | Procedimiento completo: **0,898 ± 0,031**; el finalista sin anidar: 0,909. **Optimismo ≈ 0,011** (antes 0,023). El procedimiento elige Extra-Trees solo en 5 de 15 pliegues y alguna votación en 6: entre los mejores no hay un ganador claro |
| ¿El límite es el algoritmo o los datos? | **Curva de aprendizaje** (20 %–100 % del train) | El finalista pasa de 0,812 (50 frutos) a 0,909 (250) y sigue subiendo (+0,015 por cada 100 frutos). El cuello de botella son los **datos** |
| ¿Se puede priorizar Fábrica sin perder F1 macro? | Regla **Fábrica primero**, τ elegido fuera de pliegue con un criterio fijado antes de ver validación | **τ = 0,35**: recall de Fábrica 0,902 → 0,934 y F1 macro 0,910 → 0,916 |
| ¿Qué queda congelado y cuánto rinde? | **Un** finalista (huella `143e2f073c56`) evaluado **una vez** en validación | F1 macro **0,863 [0,780; 0,932]**, κ 0,831, recall de Fábrica 0,857. Frente a S1: −0,014 de F1 [−0,098; +0,074] y +0,143 de recall de Fábrica [0,000; 0,357] |

**Lectura honesta del cambio.** La estimación honesta del procedimiento no cambia con la corrección (CV anidada 0,898 frente a 0,899 antes). El finalista anterior daba 0,918 en validación y el nuevo da 0,863, pero sus IC se solapan casi por completo, y la validación del nuevo varía entre 0,863 y 0,904 solo por cambiar la semilla. **No se vuelve al modelo anterior por verse mejor en validación**: elegir con validación invalidaría la validación como control. El cambio confirma lo que ya decía la CV anidada: con 312 frutos de una sola sesión por categoría, los mejores algoritmos son estadísticamente indistinguibles y la mejora real tiene que venir de los datos.

## 6. Qué sigue

1. **Datos primero:** corregir `calibracion_sesiones.csv`, verificar el calibre de referencia y ampliar la muestra según la sección 4.4. Luego volver a ejecutar `python src/particion.py --forzar`, `python src/mejora_modelo.py` y `python src/mejora_final.py`.
2. **Buscar variables e hiperparámetros a la vez** para cada algoritmo (el conjunto de variables como un hiperparámetro más de su espacio), en lugar del orden secuencial actual.
3. **Modelo profundo (cuando haya GPU e imágenes):** el espacio ya está definido (`hiperparametros.yaml: espacio_profundo`).

## 7. Pruebas

`tests/test_mejora.py` comprueba el manejo propio: cada algoritmo tiene un perfil completo, los ocho espacios son distintos, el presupuesto es el de cada perfil y empieza en su defecto, los árboles y Naive Bayes no se escalan y kNN sí, el balanceo respeta lo que admite cada algoritmo y **TEST queda intacto**. `tests/test_mejora_final.py` comprueba la regla de Fábrica, que el criterio de τ se aplica tal como se fijó, que cada miembro del finalista conserva sus columnas y su escalado, que no se usan variables en mm y que TEST queda intacto.
