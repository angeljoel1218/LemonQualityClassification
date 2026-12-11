# Validación experimental del modelo congelado (último sprint)

**Curso:** Proyecto de Investigación II (MIA 403) · semanas 13–14 · **Plan de tesis v7**
**Indicación del docente:** *“Mejoras al último Sprint. Vea el documento adjunto, proporciona ideas de posibles mejoras para este Sprint, además del análisis de errores y slicing (si el tipo de data y el tema de tesis lo permite).”*
**Documento guía:** *Catálogo de experimentos del último Sprint* (secciones 3, 5, 13, 14 y 15).

| | |
|---|---|
| **Punto de comparación** | La mejor configuración estable: `configs/finalista_clasico.json`, huella `143e2f073c56`. Es una votación suave de **SVM + Extra-Trees + MLP**, cada uno con sus propias variables, preprocesamiento e hiperparámetros (ver `docs/mejora_modelo.md`, sección 0), más la regla *Fábrica primero* con τ = 0,35 |
| **Código** | [`src/validacion_experimental.py`](../src/validacion_experimental.py) · [`src/validacion_experimental_figuras.py`](../src/validacion_experimental_figuras.py) · [`configs/validacion_experimental.yaml`](../configs/validacion_experimental.yaml) · [`src/despliegue_clasico.py`](../src/despliegue_clasico.py) |
| **Evidencia de ejecución** | Corrida `20261211_172747` en [`logs/validacion_runs/20261211_172747/`](../logs/validacion_runs/20261211_172747/) · resumen [`logs/metrics_validacion.txt`](../logs/metrics_validacion.txt) · notebook [`notebooks/Validacion_Experimental.ipynb`](../notebooks/Validacion_Experimental.ipynb) |
| **Pruebas** | [`tests/test_validacion_experimental.py`](../tests/test_validacion_experimental.py) (14 pruebas; suite completa: 138 en verde) |
| **Plan de despliegue** | [`docs/plan_despliegue.md`](plan_despliegue.md) |
| **Datos** | 511 frutos con 5 vistas cada uno: train 312 / val 74 / test 125. **TEST no se usó.** |

> **Nota de versión.** El finalista se volvió a obtener después de corregir la búsqueda de hiperparámetros para que **cada algoritmo tenga su propio manejo**. Antes era SVM + MLP + kNN con un conjunto de variables común. Todos los experimentos de este documento se repitieron sobre el finalista nuevo.

---

## 1. Qué se eligió del catálogo y por qué

La solución de la tesis es de **visión computacional**: las imágenes de cinco vistas se convierten en atributos medidos (calibre, forma, color, defecto, textura) y un clasificador decide la categoría. Por eso se tomaron experimentos de la sección 5 del catálogo (visión), de la sección 3 (ML tabular, porque el clasificador trabaja sobre atributos) y de la sección 13 (transversales). La sección 14 recomienda para visión una *ablación de componentes* como experimento obligatorio y un *deterioro controlado* como opcional. Se siguió esa recomendación y se añadió lo que pidió el docente.

| Id | Familia del catálogo | Experimento | Pregunta que responde | Vínculo con el plan v7 |
|---|---|---|---|---|
| **X1** | Ablación (**obligatorio**) | Reentrenar el finalista sin un componente: vistas, dimensiones de variables, miembros del ensamble, regla de Fábrica | ¿Qué aporta cada componente? | **E2** (1 vs 5 vistas, H2) y **E2b** |
| **X2** | Robustez (opcional) | Modelo congelado; se deterioran las entradas de validación (vistas, escala, luminancia, b*, ruido, defectos) | ¿Qué pasa si empeora la captura? | **E6** (luminancia) y E2 |
| **X3** | Estabilidad + eficiencia operativa | 10 semillas; latencia p50/p95 por fruto | ¿Son consistentes los resultados? ¿Se cumple ≤ 200 ms? | Nota de la Tabla 3.6 |
| **X4** | Análisis por segmentos + casos exitosos y fallidos | Tipología de errores, slicing, perfil de errores, confianza | ¿Dónde se concentra el error y por qué? | Indicación del docente |

**Reglas aplicadas (sección 15 del catálogo).** Mismos frutos, pliegues (5 × 3 semillas, solo train), métricas y protocolo para todas las variantes. En la ablación se cambia **una** cosa y se reentrena. En la robustez se congela el modelo y solo cambia la entrada. Nada se eligió con validación: validación se evaluó **una vez** por variante como control (IC por bootstrap pareado estratificado, B = 5 000; McNemar exacto). En CV se usa la prueba t corregida de Nadeau y Bengio con Holm por métrica (16 comparaciones). Semillas `[11, 23, 37]` (CV) y `20261211` (bootstrap y perturbaciones).

> **Límite de todo el documento.** Cada categoría sale casi de una sola sesión de captura (V de Cramér = 1,00). Las cifras describen el **modelo clásico congelado** y son una **cota optimista**: no sustituyen la validación externa con la muestra diversificada (sección 4.4 del plan) ni la prueba confirmatoria del sistema híbrido. Las perturbaciones de X2 actúan sobre los atributos, no sobre los píxeles.

---

## 2. X1 · Ablación de componentes (obligatorio)

Cada fila retira un componente y **reentrena** con los mismos pliegues. Δ = variante − finalista; IC 95 % con la varianza corregida de Nadeau y Bengio. Al retirar una dimensión, se le quita **a cada miembro** de entre sus propias variables. “Inferencia con …” es **E2 tal como lo define el plan**: el **mismo** modelo de cinco vistas recibe menos vistas solo al predecir. “Vistas: …” es **E2b**: se reentrena con esas vistas.

| Bloque | Variante | CV F1 macro | Δ F1 [IC 95 %] | p Holm | CV recall Fábrica | Δ recall [IC 95 %] | VAL F1 | VAL recall Fábrica |
|---|---|---|---|---|---|---|---|---|
| Referencia | **Finalista S6 (referencia)** | **0,916** | — | — | **0,935** | — | **0,863** | **0,857** |
| Vistas (E2, inferencia) | Inferencia con 4 ecuatoriales (modelo de 5 vistas) | 0,895 | -0,021 [-0,048; +0,007] | 1,000 | 0,930 | -0,005 [-0,050; +0,040] | 0,877 | 0,857 |
| Vistas (E2, inferencia) | Inferencia con 2 ortogonales (modelo de 5 vistas) | 0,875 | -0,040 [-0,073; -0,008] | 0,262 | 0,930 | -0,005 [-0,050; +0,040] | 0,878 | 0,786 |
| Vistas (E2, inferencia) | Inferencia con 1 vista (0°) (modelo de 5 vistas) | 0,840 | -0,076 [-0,121; -0,030] | 0,051 | 0,924 | -0,011 [-0,074; +0,053] | 0,840 | 0,786 |
| Vistas (E2b) | Vistas: 4 ecuatoriales (sin pedúnculo) | 0,912 | -0,004 [-0,040; +0,032] | 1,000 | 0,941 | +0,006 [-0,039; +0,051] | 0,917 | 0,857 |
| Vistas (E2b) | Vistas: 2 ortogonales (0°, 90°) | 0,893 | -0,023 [-0,055; +0,009] | 1,000 | 0,935 | +0,000 [-0,038; +0,038] | 0,935 | 0,857 |
| Vistas (E2b) | Vistas: 0° + pedúnculo | 0,873 | -0,043 [-0,090; +0,005] | 0,884 | 0,918 | -0,017 [-0,085; +0,051] | 0,864 | 0,786 |
| Vistas (E2b) | Vistas: 1 vista ecuatorial (0°) | 0,873 | -0,043 [-0,087; +0,001] | 0,741 | 0,946 | +0,011 [-0,040; +0,062] | 0,906 | 0,786 |
| Variables | Sin dimensión Calibre | 0,887 | -0,028 [-0,063; +0,006] | 1,000 | 0,930 | -0,005 [-0,050; +0,040] | 0,906 | 0,929 |
| Variables | Sin dimensión Forma | 0,903 | -0,013 [-0,053; +0,027] | 1,000 | 0,935 | +0,000 [-0,036; +0,037] | 0,878 | 0,857 |
| Variables | Sin dimensión Color | 0,841 | -0,074 [-0,128; -0,021] | 0,144 | 0,874 | -0,061 [-0,157; +0,036] | 0,785 | 0,714 |
| Variables | Sin dimensión Defecto | 0,913 | -0,002 [-0,027; +0,022] | 1,000 | 0,925 | -0,010 [-0,096; +0,076] | 0,891 | 0,857 |
| Variables | Sin dimensión Textura | 0,911 | -0,004 [-0,043; +0,034] | 1,000 | 0,918 | -0,017 [-0,095; +0,061] | 0,890 | 0,857 |
| Modelo | Ensamble sin SVM | 0,906 | -0,009 [-0,032; +0,013] | 1,000 | 0,924 | -0,011 [-0,045; +0,023] | 0,863 | 0,857 |
| Modelo | Ensamble sin ET | 0,914 | -0,002 [-0,020; +0,016] | 1,000 | 0,925 | -0,010 [-0,058; +0,038] | 0,863 | 0,857 |
| Modelo | Ensamble sin MLP | 0,924 | +0,008 [-0,025; +0,041] | 1,000 | 0,930 | -0,005 [-0,082; +0,072] | 0,849 | 0,857 |
| Modelo | Sin regla 'Fábrica primero' | 0,909 | -0,007 [-0,029; +0,016] | 1,000 | 0,903 | -0,032 [-0,130; +0,067] | 0,863 | 0,857 |

![Ablación de componentes](../informe/figuras/fig_ablacion_componentes.png)
![Aporte de las vistas](../informe/figuras/fig_ablacion_vistas.png)

### Lectura

1. **Las vistas aportan al F1 macro, con relación dosis-respuesta.** El F1 macro en CV baja de forma monótona con menos vistas: 0,916 → 0,912 → 0,893 → 0,873 reentrenando, y 0,916 → 0,895 → 0,875 → 0,840 si solo se infiere con menos vistas. Usar una sola vista con el modelo de cinco empeora el F1 en **los 15 pliegues** (−0,076 [−0,121; −0,030]; p Holm = 0,051, en el límite). La vista del pedúnculo casi no aporta (−0,004 sin ella).
2. **H2 no encuentra apoyo con estos datos (resultado negativo sustentado).** H2 trata de la **sensibilidad de Fábrica**. En CV, el recall de Fábrica con una sola vista reentrenada es 0,946 frente a 0,935 con cinco, y en inferencia es 0,924 (−0,011 [−0,074; +0,053]). El criterio de relevancia del plan (+15 puntos) queda muy lejos. El slicing (sección 5) explica por qué: casi la mitad de los frutos de Fábrica lo son por **color** (visible desde cualquier vista) y solo **5** frutos de Fábrica en train tienen el defecto fuera de la vista 0°.
3. **El modelo depende sobre todo del color, una señal de atajo.** Quitar **Color** es la mayor pérdida: −0,074 [−0,128; −0,021] en CV, empeora en los 15 pliegues, y −0,078 [−0,158; −0,003] en validación. Quitar **Calibre**, que define cuatro de las cinco categorías comerciales, cuesta solo −0,028 en CV (IC que incluye el cero). La luminancia cambia por **sesión** (L* medio: Extra 45,7, Primera 37,0, Segunda 35,3, Tercera 32,3), así que es una evidencia más del atajo de sesión.
4. **Ningún miembro del ensamble es indispensable.** Las diferencias van de −0,009 (sin SVM) a +0,008 (sin MLP), todas con IC que incluye el cero. Los tres miembros son intercambiables con estos datos.
5. **La regla *Fábrica primero* sube el recall de Fábrica sin costo en F1.** Sin ella, el recall baja 0,032 en CV (IC amplio) y el F1 apenas cambia (−0,007). Se mantiene.
6. **Validación y CV no siempre coinciden, y manda la CV.** En validación, algunas variantes con menos vistas superan a la referencia (por ejemplo 2 vistas ortogonales: 0,935), mientras que en CV, con 312 frutos y 15 pliegues, son peores. Con 74 frutos y un F1 de validación que varía entre 0,863 y 0,904 solo por cambiar la semilla (X3), esas diferencias de validación no son confiables.

---

## 3. X2 · Robustez ante entradas deterioradas (opcional)

El finalista se **congeló** y se deterioraron las entradas de **validación** a nivel de vista, para luego reagregarlas con el mismo código de producción. Las perturbaciones aleatorias se repitieron 20 veces (banda p5–p95). Las deterministas llevan IC pareado del cambio en F1. *Frutos que cambian* = proporción de frutos cuya categoría cambia.

| Familia | Condición | F1 macro | Δ F1 [IC 95 %] o banda p5–p95 | Recall Fábrica | Precisión Fábrica | Frutos que cambian |
|---|---|---|---|---|---|---|
| Referencia | entrada limpia (5 vistas) | 0,863 | — | 0,857 | 0,857 | 0,0 % |
| Vistas disponibles | 4 ecuatoriales | 0,877 | +0,015 [-0,052; +0,083] | 0,857 | 0,800 | 9,5 % |
| Vistas disponibles | 2 ortogonales | 0,878 | +0,015 [-0,054; +0,086] | 0,786 | 0,846 | 12,2 % |
| Vistas disponibles | 1 vista (0°) | 0,840 | -0,023 [-0,119; +0,070] | 0,786 | 0,733 | 21,6 % |
| Vistas perdidas al azar | 1 vista(s) perdida(s) por fruto | 0,893 | p5–p95: 0,863–0,932 | 0,857 | 0,873 | 6,2 % |
| Vistas perdidas al azar | 2 vista(s) perdida(s) por fruto | 0,875 | p5–p95: 0,840–0,906 | 0,850 | 0,883 | 9,5 % |
| Escala de cámara | ×0,90 | 0,837 | -0,026 [-0,079; +0,022] | 0,857 | 0,857 | 6,8 % |
| Escala de cámara | ×0,95 | 0,864 | +0,002 [-0,038; +0,042] | 0,857 | 0,857 | 4,1 % |
| Escala de cámara | ×0,98 | 0,850 | -0,013 [-0,040; +0,000] | 0,857 | 0,857 | 1,4 % |
| Escala de cámara | ×1,02 | 0,876 | +0,014 [+0,000; +0,043] | 0,857 | 0,857 | 1,4 % |
| Escala de cámara | ×1,05 | 0,891 | +0,028 [+0,000; +0,069] | 0,857 | 0,923 | 4,1 % |
| Escala de cámara | ×1,10 | 0,865 | +0,002 [-0,048; +0,050] | 0,857 | 0,923 | 6,8 % |
| Luminancia L* (E6) | -10 | 0,859 | -0,003 [-0,072; +0,059] | 0,857 | 0,857 | 8,1 % |
| Luminancia L* (E6) | -5 | 0,889 | +0,027 [-0,027; +0,082] | 0,857 | 0,857 | 5,4 % |
| Luminancia L* (E6) | -2 | 0,875 | +0,013 [+0,000; +0,040] | 0,857 | 0,857 | 1,4 % |
| Luminancia L* (E6) | +2 | 0,877 | +0,014 [-0,026; +0,057] | 0,857 | 0,857 | 4,1 % |
| Luminancia L* (E6) | +5 | 0,877 | +0,014 [-0,041; +0,070] | 0,857 | 0,923 | 6,8 % |
| Luminancia L* (E6) | +10 | 0,851 | -0,012 [-0,080; +0,053] | 0,857 | 0,923 | 10,8 % |
| Dominante b* | -6 | 0,864 | +0,001 [-0,053; +0,055] | 0,857 | 0,857 | 5,4 % |
| Dominante b* | -3 | 0,876 | +0,014 [+0,000; +0,043] | 0,857 | 0,857 | 1,4 % |
| Dominante b* | +3 | 0,876 | +0,013 [-0,001; +0,041] | 0,857 | 0,857 | 2,7 % |
| Dominante b* | +6 | 0,862 | -0,000 [-0,040; +0,038] | 0,857 | 0,857 | 4,1 % |
| Detección de defectos | área ×0,25 | 0,863 | +0,000 [+0,000; +0,000] | 0,857 | 0,857 | 0,0 % |
| Detección de defectos | área ×0,50 | 0,863 | +0,000 [+0,000; +0,000] | 0,857 | 0,857 | 0,0 % |
| Detección de defectos | área ×0,75 | 0,863 | +0,000 [+0,000; +0,000] | 0,857 | 0,857 | 0,0 % |
| Detección de defectos | área ×1,50 | 0,863 | +0,001 [-0,001; +0,003] | 0,857 | 0,857 | 1,4 % |
| Ruido de medición | σ = 0,05·DE | 0,871 | p5–p95: 0,863–0,876 | 0,857 | 0,857 | 0,8 % |
| Ruido de medición | σ = 0,10·DE | 0,876 | p5–p95: 0,863–0,890 | 0,857 | 0,870 | 1,8 % |
| Ruido de medición | σ = 0,20·DE | 0,879 | p5–p95: 0,850–0,904 | 0,857 | 0,877 | 4,4 % |
| Ruido de medición | σ = 0,40·DE | 0,853 | p5–p95: 0,799–0,893 | 0,861 | 0,861 | 9,2 % |

![Robustez](../informe/figuras/fig_robustez_entradas.png)

### Lectura

**Cómo leer esta tabla.** Con este finalista, el F1 de validación varía entre 0,863 y 0,904 solo por la semilla, y la semilla cambia la categoría del 6,8 % de los frutos (X3). Ese es el **piso de ruido**. Los cambios de F1 menores que ±0,03, o que cambian menos del 7 % de los frutos, no se distinguen de él. Por eso, aquí el indicador más útil es *frutos que cambian*.

1. **Por encima del piso de ruido:** una **sola vista** (cambia el 21,6 % de los frutos y el F1 baja a 0,840), la **luminancia ±10** (8,1 % y 10,8 %), el **ruido de 0,40 DE** (9,2 %), **perder 2 vistas al azar** (9,5 %) y **2 vistas ortogonales** (12,2 %).
2. **Dentro del piso de ruido:** escala ±2 % (1,4 %), L* ±2 (1,4–4,1 %), b* ±3 (1,4–2,7 %) y ruido de hasta 0,10 DE (≤ 1,8 %). El sistema tolera las variaciones pequeñas.
3. **La escala de cámara tiene un efecto moderado.** Con ×0,90 y ×1,10 cambia el 6,8 % de los frutos. El efecto es menor que con el finalista anterior, porque el SVM ahora incluye razones invariantes a la escala (conjunto D). Aun así, el modelo usa variables en píxeles: **soporte fijo de cámara** y calibración por sesión siguen siendo requisitos.
4. **El finalista ya no responde al área de defecto detectada.** Reducir el área detectada hasta ×0,25 no cambia ninguna predicción. Junto con la ablación (quitar la dimensión Defecto: −0,002), significa que el modelo reconoce Fábrica por **color y contexto**, no por el daño medido. Para una regla comercial que define Fábrica por defectos, es un riesgo. El sistema híbrido de la tesis lo corrige por diseño, porque decide Fábrica con la severidad medida (regla jerárquica).

---

## 4. X3 · Estabilidad entre semillas y eficiencia operativa

| Indicador | Resultado |
|---|---|
| F1 macro en validación, 10 semillas | **0,885 ± 0,012** (mín. 0,863 con la semilla 11, la del modelo congelado; máx. 0,904) |
| Recall de Fábrica, 10 semillas | 0,857 en todas |
| Frutos de validación cuya categoría cambia con la semilla | **6,8 %** (5 de 74) |
| Latencia de clasificación (ensamble) | p50 **17,7 ms**, p95 18,3 ms (Extra-Trees con 300 árboles) |
| Agregación por fruto | p50 5,2 ms |
| Extracción clásica de atributos (5 vistas, registrada al extraer) | p50 **1 046 ms**, p95 1 765 ms |
| **Total por fruto** | p50 ≈ **1,07 s**, p95 ≈ 1,79 s, frente al requisito de **≤ 200 ms** |

**Lectura.** El modelo congelado quedó en la semilla menos favorable de las diez (0,863 frente a una media de 0,885). La semilla 11 se fijó en el protocolo antes de ver estos resultados, así que no se cambia. Se reporta para que el lector sepa que la validación de 0,863 es el extremo bajo de la variación. El requisito de 200 ms **no se cumple**. El cuello de botella es la extracción de atributos (≈ 1 s), no el modelo (≈ 23 ms con la agregación).

---

## 5. X4 · Análisis de errores y slicing

**Datos.** Predicciones **fuera de pliegue** sobre los 312 frutos de train (consenso de 3 semillas, sin reutilizar validación) y predicciones del modelo congelado sobre los 74 de validación.

| | Train (fuera de pliegue) | Validación |
|---|---|---|
| Exactitud | 0,923 (24 errores) | 0,865 (10 errores) |
| Calibre adyacente (p. ej. Primera ↔ Segunda) | 9 | 2 |
| Calibre no adyacente (salto de dos o más categorías) | 10 | 4 |
| **Fábrica omitida** (fruta de descarte como comercial: riesgo de calidad) | 3 | 2 |
| **Falso Fábrica** (fruta comercial a industria: pérdida económica) | 2 | 2 |

![Matrices de confusión](../informe/figuras/fig_confusion_finalista.png)

### 5.1 Slicing: exactitud por segmento

⚑ = el IC de Wilson queda entero por debajo de la exactitud global (0,923). *Lift* = tasa de error del segmento ÷ tasa de error global. Los cortes de los terciles se calculan en train y se aplican igual a validación.

| Grupo | Segmento | n | Errores | Exactitud [IC Wilson] | % del error total | Lift | VAL (n · exactitud) |
|---|---|---|---|---|---|---|---|
| Categoría real | Extra | 68 | 3 | 0,956 [0,878; 0,985] | 12 % | 0,57 | 16 · 0,938 |
| Categoría real | Primera | 61 | 6 | 0,902 [0,802; 0,954] | 25 % | 1,28 | 15 · 0,800 |
| Categoría real | Segunda | 61 | 4 | 0,934 [0,843; 0,974] | 17 % | 0,85 | 15 · 0,933 |
| Categoría real | Tercera | 61 | 8 | 0,869 [0,762; 0,932] | 33 % | 1,70 | 14 · 0,786 |
| Categoría real | Fabrica | 61 | 3 | 0,951 [0,865; 0,983] | 12 % | 0,64 | 14 · 0,857 |
| Sesión de captura | L1·20261006 | 61 | 3 | 0,951 [0,865; 0,983] | 12 % | 0,64 | 14 · 0,857 |
| Sesión de captura | L1·20261018 | 61 | 4 | 0,934 [0,843; 0,974] | 17 % | 0,85 | 15 · 0,933 |
| Sesión de captura | L2·20261013 | 68 | 3 | 0,956 [0,878; 0,985] | 12 % | 0,57 | 16 · 0,938 |
| Sesión de captura | L3·20261015 | 122 | 14 | 0,885 [0,817; 0,930] | 58 % | 1,49 | 29 · 0,793 |
| Color (panel) | verde | 284 | 23 | 0,919 [0,881; 0,945] | 96 % | 1,05 | 66 · 0,848 |
| Color (panel) | verde_amarillo | 5 | 0 | 1,000 [0,566; 1,000] | 0 % | 0,00 | 1 · 1,000 |
| Color (panel) | amarillo | 23 | 1 | 0,957 [0,790; 0,992] | 4 % | 0,57 | 7 · 1,000 |
| Severidad (panel) | 0 | 70 | 9 | 0,871 [0,773; 0,931] | 38 % | 1,67 | 20 · 0,900 |
| Severidad (panel) | 0,25 | 167 | 8 | 0,952 [0,908; 0,976] | 33 % | 0,62 | 40 · 0,875 |
| Severidad (panel) | 0,50 | 26 | 4 | 0,846 [0,665; 0,938] | 17 % | 2,00 | 7 · 0,571 |
| Severidad (panel) | ≥ 0,75 | 49 | 3 | 0,939 [0,835; 0,979] | 12 % | 0,80 | 7 · 1,000 |
| Vistas con defecto (detector) | 0 | 222 | 19 | 0,914 [0,870; 0,945] | 79 % | 1,11 | 51 · 0,843 |
| Vistas con defecto (detector) | 1 | 29 | 4 | 0,862 [0,694; 0,945] | 17 % | 1,79 | 13 · 0,923 |
| Vistas con defecto (detector) | 2-3 | 37 | 1 | 0,973 [0,862; 0,995] | 4 % | 0,35 | 5 · 0,800 |
| Vistas con defecto (detector) | 4-5 | 24 | 0 | 1,000 [0,862; 1,000] | 0 % | 0,00 | 5 · 1,000 |
| Defecto detectado | visible en 0° | 50 | 4 | 0,920 [0,812; 0,968] | 17 % | 1,04 | 13 · 0,846 |
| Defecto detectado | no visible en 0° (otra vista) | 40 | 1 | 0,975 [0,871; 0,996] | 4 % | 0,33 | 10 · 1,000 |
| Calibre de referencia | fronterizo (< 0,5 mm de un corte) | 200 | 13 | 0,935 [0,892; 0,962] | 54 % | 0,85 | 50 · 0,880 |
| Calibre de referencia | no fronterizo | 112 | 11 | 0,902 [0,833; 0,944] | 46 % | 1,28 | 24 · 0,833 |
| Calidad de imagen | Nitidez: bajo (≤ 11) | 104 | 10 | 0,904 [0,832; 0,947] | 42 % | 1,25 | 27 · 0,926 |
| Calidad de imagen | Nitidez: medio | 104 | 6 | 0,942 [0,880; 0,973] | 25 % | 0,75 | 24 · 0,833 |
| Calidad de imagen | Nitidez: alto (> 18) | 104 | 8 | 0,923 [0,856; 0,961] | 33 % | 1,00 | 23 · 0,826 |
| Calidad de imagen | Brillo de fondo: bajo (≤ 73) | 104 | 2 | 0,981 [0,933; 0,995] | 8 % | 0,25 | 23 · 0,957 |
| Calidad de imagen | Brillo de fondo: medio | 104 | 8 | 0,923 [0,856; 0,961] | 33 % | 1,00 | 24 · 0,875 |
| Calidad de imagen | Brillo de fondo: alto (> 76) **⚑** | 104 | 14 | 0,865 [0,787; 0,918] | 58 % | 1,75 | 27 · 0,778 |
| Confianza del modelo | [0,0; 0,5) **⚑** | 19 | 11 | 0,421 [0,231; 0,637] | 46 % | 7,53 | 6 · 0,333 |
| Confianza del modelo | [0,5; 0,7) | 46 | 7 | 0,848 [0,718; 0,924] | 29 % | 1,98 | 9 · 0,556 |
| Confianza del modelo | [0,7; 0,9) | 102 | 6 | 0,941 [0,878; 0,973] | 25 % | 0,76 | 21 · 0,905 |
| Confianza del modelo | [0,9; 1,0] | 145 | 0 | 1,000 [0,974; 1,000] | 0 % | 0,00 | 38 · 1,000 |
| Fábrica: motivo (panel) | color amarillo / verde-amarillo | 28 | 1 | 0,964 [0,823; 0,994] | 4 % | 0,46 | 8 · 1,000 |
| Fábrica: motivo (panel) | verde (decide el defecto) | 33 | 2 | 0,939 [0,804; 0,983] | 8 % | 0,79 | 6 · 0,667 |
| Fábrica: detector | sin defecto detectado (0 vistas) | 27 | 2 | 0,926 [0,766; 0,979] | 8 % | 0,96 | 6 · 0,833 |
| Fábrica: detector | verde y sin defecto detectado | 18 | 2 | 0,889 [0,672; 0,969] | 8 % | 1,44 | 2 · 0,500 |
| Fábrica: detector | defecto en 1-3 vistas | 13 | 1 | 0,923 [0,667; 0,986] | 4 % | 1,00 | 3 · 0,667 |
| Fábrica: detector | defecto en 4-5 vistas | 21 | 0 | 1,000 [0,845; 1,000] | 0 % | 0,00 | 5 · 1,000 |
| Fábrica: detector | defecto no visible en 0° | 5 | 0 | 1,000 [0,566; 1,000] | 0 % | 0,00 | — |
| Fábrica: severidad (panel) | 0,25-0,50 | 13 | 0 | 1,000 [0,772; 1,000] | 0 % | 0,00 | 7 · 0,714 |
| Fábrica: severidad (panel) | ≥ 0,75 | 48 | 3 | 0,938 [0,832; 0,979] | 12 % | 0,81 | 7 · 1,000 |

![Slicing](../informe/figuras/fig_slicing_errores.png)

### 5.2 Qué dice el slicing

1. **El error se concentra donde el modelo no puede usar la sesión.** L3·20261015 es la **única sesión con dos categorías** (Primera y Tercera). Su tasa de error es **11,5 %**, frente a 4,4–6,6 % en las demás, y reúne el 58 % de todos los errores. Tercera (lift 1,70) y Primera (1,28) son las categorías con más error. Esa tasa intra-sesión es la estimación más honesta de la dificultad real, y anticipa que el F1 bajará cuando las categorías se mezclen entre sesiones.
2. **El segmento marcado (brillo de fondo alto) es un reflejo de la sesión.** Unos dos tercios del tercil de brillo alto son frutos de L3, cuyas imágenes tienen el fondo más claro. La nitidez no cambia el error (0,904–0,942).
3. **La confianza separa muy bien aciertos y errores.** Los 145 frutos con P(máx) ≥ 0,9 **no tienen ningún error**. Los 65 frutos con confianza < 0,7 tienen una exactitud de 0,72 y reúnen el 75 % de los errores.
4. **Fábrica falla donde el detector no ve nada.** Los frutos de Fábrica verdes sin defecto detectado (18 en train) tienen la menor exactitud del grupo (0,889). Con defecto en 4–5 vistas, el acierto es total.
5. **El slicing por calibre fronterizo no es informativo, y eso es un hallazgo de datos.** El 64 % de los frutos de train está a < 0,5 mm de un corte, porque el calibre de referencia es casi constante dentro de cada categoría y queda pegado al límite. Hay que **verificar que `calibre_mm_ref` se midió fruto a fruto** (H1 depende de ello).

### 5.3 Perfil de los errores (por qué falla)

Diferencia estandarizada entre los errores y los aciertos **de la misma categoría** (`x4_perfil_errores.csv`):

| Categoría (errores/n) | Rasgo que distingue a los errores | Interpretación |
|---|---|---|
| Extra (3/68) | Pedúnculo en px mucho mayor (617 vs 388 px) y más contraste de luminancia | Imágenes de Extra a **otra escala o iluminación**: en px parecen Primera o Segunda |
| Segunda (4/61) | Área menor (243 k vs 341 k px), circularidad 0,43 vs 0,63 | **Máscaras irregulares**: falla de la segmentación clásica, el caso que debe corregir la segmentación neuronal (H1) |
| Tercera (8/61) | Más amarillas (b* 18,5 vs 13,9; mayor croma) | Su color se parece al de otras sesiones: el **atajo de color** las arrastra |
| Primera (6/61) | Pedúnculo más chico en px y más manchas | Mezcla de escala y defecto leve |
| Fábrica (3/61) | Pedúnculo menos circular y **más** manchas detectadas | Errores pese a tener defecto visible: el modelo no usa el área de defecto (X2) |

### 5.4 Casos fallidos para revisión visual

Los 25 errores con mayor confianza están en `x4_casos_fallidos.csv`, con el patrón de nombre de sus cinco imágenes. Los diez primeros:

| Conjunto | Fruto | Sesión | Real | Predicha | Confianza | P(real) | Pista |
|---|---|---|---|---|---|---|---|
| val | LIM105 | L2·20261013 | Extra | Segunda | 0,873 | 0,038 | diam 646 px · L* 38,6 · b* 22,0 · vistas con defecto 0 |
| val | LIM36 | L1·20261006 | Fabrica | Segunda | 0,822 | 0,098 | diam 672 px · L* 32,9 · b* 25,6 · vistas con defecto 0 |
| train-oof | LIM457 | L1·20261018 | Segunda | Tercera | 0,814 | 0,156 | diam 564 px · L* 29,9 · b* 19,3 · vistas con defecto 0 |
| train-oof | LIM394 | L3·20261015 | Tercera | Segunda | 0,780 | 0,101 | diam 664 px · L* 33,6 · b* 13,5 · vistas con defecto 0 |
| train-oof | LIM318 | L3·20261015 | Tercera | Primera | 0,771 | 0,171 | diam 550 px · L* 42,4 · b* 21,9 · vistas con defecto 0 |
| train-oof | LIM107 | L2·20261013 | Extra | Segunda | 0,742 | 0,117 | diam 585 px · L* 41,8 · b* 25,9 · vistas con defecto 0 |
| train-oof | LIM77 | L1·20261006 | Fabrica | Extra | 0,725 | 0,207 | diam 266 px · L* 33,1 · b* 25,0 · vistas con defecto 0 |
| train-oof | LIM292 | L3·20261015 | Primera | Segunda | 0,706 | 0,118 | diam 560 px · L* 36,5 · b* 17,9 · vistas con defecto 0 |
| train-oof | LIM415 | L1·20261018 | Segunda | Tercera | 0,693 | 0,009 | diam 606 px · L* 32,6 · b* 16,7 · vistas con defecto 0 |
| train-oof | LIM227 | L3·20261015 | Primera | Tercera | 0,641 | 0,291 | diam 564 px · L* 36,0 · b* 17,2 · vistas con defecto 0 |

Se recomienda abrir las imágenes de LIM105 y LIM107 (Extra a otra escala), LIM36 (Fábrica sin defecto detectado, clasificada como Segunda) y LIM77 (Fábrica con 266 px de diámetro, la mitad de lo normal en su sesión: posible error de segmentación o de captura).

### 5.5 Revisión manual por baja confianza

![Confianza y predicción selectiva](../informe/figuras/fig_confianza_revision.png)

En train (fuera de pliegue), derivar a revisión el 10 % de menor confianza (umbral P(máx) < 0,55) sube la exactitud de 0,923 a 0,964 y evita 14 de los 24 errores. **Aplicado sin cambios a validación** en el despliegue (umbral de train + validación de entradas), se derivan 14 de 74 frutos (18,9 %) que contienen **6 de los 10 errores**, y la exactitud de los frutos que el sistema clasifica solo es **0,933** (60 frutos), frente a 0,865 sin revisión. Con este finalista, la revisión por confianza sí funciona como salvaguarda.

---

## 6. Ideas de mejora (priorizadas por la evidencia)

| # | Mejora | Evidencia que la motiva | Cómo se validaría | Prioridad |
|---|---|---|---|---|
| 1 | **Completar la muestra diversificada** (cada categoría en ≥ 3 lotes y ≥ 4 fechas) | X1: el modelo depende del color más que del calibre; X4: el error es 11,5 % en la única sesión con dos categorías | Repetir X1 y X4: “sin Color” debería perder menos y “sin Calibre” más | **Crítica** |
| 2 | **Calibración px→mm por sesión** y soporte fijo de cámara; corregir las fechas de `calibracion_sesiones.csv` | X2: con escala ×0,90 o ×1,10 cambia el 6,8 % de los frutos; X4: errores de Extra a otra escala | Reentrenar con variables en mm y repetir la perturbación de escala | **Alta** |
| 3 | **Decidir Fábrica con el defecto medido** (regla jerárquica del híbrido) | X2: subdetectar el defecto no cambia nada; X1: quitar Defecto cuesta −0,002 | E3 del plan: híbrido frente a directo, con recall de Fábrica por tipo de defecto | **Alta** |
| 4 | **Corrección de color con carta** (E4 del plan) e iluminación controlada | X1: Color es la dimensión dominante; X2: L* ±10 cambia el 8–11 % de los frutos | E4 + repetir la perturbación de luminancia | **Alta** |
| 5 | **Segmentación neuronal (H1)** | X4: errores de Segunda con máscaras irregulares | E1 del plan + sensibilidad a defectos | **Alta** |
| 6 | **Muestreo dirigido para H2**: Fábrica con daño fuera de la vista 0° | X1: H2 sin apoyo; solo 5 casos de ese tipo en train | E2 en la prueba congelada | Media-alta |
| 7 | **Buscar variables e hiperparámetros a la vez** por algoritmo | `docs/mejora_modelo.md`: el SVM eligió sus variables con su defecto y luego rindió menos que sobre A | Repetir S3 con el conjunto de variables como hiperparámetro y la CV anidada | Media |
| 8 | **Revisión manual + validación de entradas** (ya implementada) | X4: P ≥ 0,9 sin errores; el despliegue captura 6 de 10 errores en validación | Medir la tasa de derivación en la muestra nueva | Media (hecha) |
| 9 | **Reducir la latencia de extracción** | X3: 1,07 s por fruto frente a 200 ms | Experimento de resolución (F1 frente a ms) | Media |
| 10 | **Verificar `calibre_mm_ref`** fruto a fruto | X4: el 64 % de los frutos queda a < 0,5 mm de un corte | Auditoría de la planilla del vernier | **Alta** (bloquea H1) |

---

## 7. Conclusiones actualizadas

1. **El modelo a utilizar es el finalista congelado** `143e2f073c56`: votación SVM + Extra-Trees + MLP, cada uno con su propio manejo, más la regla *Fábrica primero*. Ninguna variante ablacionada lo supera (Holm).
2. **Componentes que aportan.** La **captura de varias vistas** aporta al F1 macro (de 0,840 a 0,916 al pasar de 1 a 5 vistas en inferencia; peor en los 15 pliegues). La **regla de Fábrica** aporta recall de Fábrica (+0,032). El ensamble es redundante.
3. **H2 no encuentra apoyo con la muestra actual.** Es un resultado negativo sustentado, por falta de frutos de Fábrica con daño oculto a la vista 0°.
4. **El hallazgo más importante es negativo para la generalización.** El modelo depende del **color**, que codifica la sesión, y no del **defecto medido**. El error es 11,5 % en la única sesión con dos categorías. El F1 de ≈ 0,90 es una **cota superior**: la prioridad son los datos y el sistema híbrido, no más ajuste del modelo clásico.
5. **Robustez y operación.** El sistema tolera variaciones pequeñas, por debajo del piso de ruido de la semilla. Exige captura controlada (≥ 4 vistas ecuatoriales, cámara fija, iluminación estable). Es estable en sus predicciones con confianza alta, pero su validación varía ±0,012 con la semilla. La extracción de atributos (≈ 1 s) incumple los 200 ms.
6. **Para la hipótesis general.** El IC de validación [0,780; 0,932] incluye valores por debajo de 0,85. Con estos datos no podría afirmarse la HG, y la prueba confirmatoria debe hacerse con la muestra diversificada. Los experimentos quedan listos para repetirse sobre ella sin cambiar código: `python src/validacion_experimental.py`.

---

## 8. Reproducibilidad

```bash
python src/mejora_modelo.py                         # búsqueda con manejo propio por algoritmo (≈ 12 min)
python src/mejora_final.py                          # cierre: CV anidada, τ, congelamiento (≈ 3 min)
python src/validacion_experimental.py               # este documento (≈ 2 min; --rapido para probar)
python src/validacion_experimental_figuras.py       # vuelve a dibujar las figuras desde la última corrida
python scripts/construir_notebook_validacion.py     # notebook con tablas y figuras
python src/despliegue_clasico.py exportar           # modelo congelado + manifiesto (SHA-256)
python -m pytest -q tests/test_validacion_experimental.py
```

Archivos de la corrida (`logs/validacion_runs/<corrida>/`): `x1_ablacion_resumen.csv`, `x1_comparacion_cv.csv`, `x1_comparacion_val.csv`, `x1_ablacion_pliegues.csv`, `x1_oof_referencia.csv`, `x2_robustez.csv`, `x3_estabilidad_semillas.csv`, `x3_latencia.json`, `x4_slicing.csv`, `x4_tipos_error.csv`, `x4_perfil_errores.csv`, `x4_casos_fallidos.csv`, `x4_prediccion_selectiva.csv`, `x4_predicciones_train_oof.csv`, `x4_predicciones_val.csv`, `x4_matrices_confusion.json`, `config.json` y `resumen.txt`.

> `logs/` está en `.gitignore`. Para que los enlaces funcionen en GitHub: `git add -f logs/validacion_runs/20261211_172747 logs/metrics_validacion.txt logs/mejora_runs/20261211_172037 logs/mejora_final_runs/20261211_172443`.

**Numeración de experimentos.** El código anterior usa la numeración del plan v6 (E3 = corrección de color, E4 = balanceo, E5 = perturbaciones). Este documento usa la del **plan v7**: E1 segmentación, E2 vistas, E3 híbrido vs. directo, E4 corrección de color, E5 balanceo, E6 perturbaciones de luminancia.
