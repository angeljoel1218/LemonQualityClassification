# Informe de avance: EDA, Feature Engineering y Baseline con variantes de datos


## 1. Resumen

- Datos: 511 frutos y 2555 imágenes; 5 de 5 categorías presentes; 3 lotes y 4 fechas.
- EDA: 0 capturas incompletas, 57 imágenes duplicadas, 0 muy borrosas y 4 etiquetas que contradicen el calibre.
- Cuotas mínimas: faltan frutos en Extra (211), Primera (219), Segunda (219), Tercera (170), Fabrica (170).
- Feature Engineering: 30 variables originales y 10 de dominio; calibre extraído con MAE 5.65 mm (meta ≤ 1,0 mm) y sesgo +1.42 mm.
- Mejor configuración de FE por validación cruzada: A+B|rf (F1 macro 0.914 ± 0.034).
- Importancia de variables: la dimensión que más sostiene el F1 macro es Color (caída de 0.32 al permutarla).
- Baseline: knn con F1 macro 0.897 ± 0.029 frente a 0.072 de la referencia (clase mayoritaria).
- Variantes de datos: ninguna mostró una mejora estadísticamente demostrada sobre el baseline (Holm, α = 0,05); las diferencias observadas están dentro de la variabilidad entre pliegues.
- Anexo A: matriz de consistencia (problema, objetivos, hipótesis, variables e indicadores) con el estado de la evidencia de cada hipótesis en este repositorio.


## 2. Datos

*Frutos por categoría frente a la cuota mínima.*

| Categoría | Frutos | Cuota mínima | Faltan | Cumple | % |
|---|---|---|---|---|---|
| Extra | 109 | 320 | 211 | No | 21.3 |
| Primera | 101 | 320 | 219 | No | 19.8 |
| Segunda | 101 | 320 | 219 | No | 19.8 |
| Tercera | 100 | 270 | 170 | No | 19.6 |
| Fabrica | 100 | 270 | 170 | No | 19.6 |

![Figura 1. Frutos por categoría y cuota mínima.](figuras/fig_cuotas.png)
*Figura 1. Frutos por categoría y cuota mínima.*

Unidad de análisis: el fruto (5 imágenes: 4 ecuatoriales y 1 de pedúnculo). Variable objetivo: categoría de referencia construida con calibre medido, evaluación ciega del panel y adjudicación. Lote y fecha solo agrupan; no son entradas del modelo.


## 3. Análisis exploratorio de datos (EDA)


### 3.1 Calidad de los datos

*Verificaciones de calidad de etiquetas e imágenes.*

| Verificación | Casos |
|---|---|
| frutos totales | 511 |
| id fruto duplicados | 0 |
| sin categoria ref | 0 |
| categoria invalida | 0 |
| sin calibre ref | 0 |
| calibre fuera de rango(25-60mm) | 52 |
| frutos sin imagenes | 0 |
| frutos sin etiqueta | 0 |
| capturas incompletas | 0 |

Imágenes: 0 ilegibles, 57 duplicadas exactas y 0 muy borrosas (nitidez atípicamente baja). Resoluciones: 564x1280, 705x1600, 720x1280, 747x1279, 756x1600, 818x1279, 824x1280, 830x1279, 849x1279, 864x1536, 900x1600, 960x1280, 1200x1600, 1600x900.


### 3.2 Calibre y consistencia con la categoría

![Figura 2. Calibre de referencia por categoría; líneas = umbrales de 35, 37 y 39 mm.](figuras/fig_calibre.png)
*Figura 2. Calibre de referencia por categoría; líneas = umbrales de 35, 37 y 39 mm.*

Etiquetas no-Fábrica que contradicen su calibre: 4. Frutos fronterizos (a ±0,5 mm de un umbral): 343 (67.1 %); son los más sensibles al error de medición y exigen la mayor precisión del sistema.


### 3.3 Cobertura y riesgo de atajos

V de Cramér entre categoría y lote = 1.00; entre categoría y fecha = 1.00 (0 = independiente, 1 = totalmente asociado). Valores altos indicarían que el contexto de captura predice la categoría (atajo).

*Brillo, nitidez y saturación medios por lote (diferencias grandes = iluminación distinta entre sesiones).*

| Lote | Brillo | Nitidez | Saturación |
|---|---|---|---|
| L1 | 163.2 | 103.6 | 29.0 |
| L2 | 162.2 | 17.8 | 39.4 |
| L3 | 162.3 | 13.1 | 27.2 |


### 3.4 Hallazgos y acciones

*Hallazgos del EDA y acciones.*

| Hallazgo | Casos | Acción propuesta |
|---|---|---|
| Imágenes duplicadas | 57 | Eliminar duplicados y verificar el proceso de captura. |
| Etiqueta contradice calibre | 4 | Revisar con el panel y remedir el calibre. |
| Cuotas sin cumplir | 989 | Recolección dirigida de las categorías deficitarias. |


## 4. Feature Engineering

Cada fruto se resume en 30 variables originales (geometría, color CIELAB sobre superficie sana, defectos, textura; agregadas por fruto: calibre = mediana de las vistas ecuatoriales, color = media, defecto = máximo de las 5 vistas) y 10 variables de dominio (croma, matiz, amarillez, distancia a los umbrales de calibre, entre otras). Las transformaciones con estado se ajustan solo con train dentro de un Pipeline.


### 4.1 Validación de la extracción

Calibre de la imagen frente al calibrador (n = 100): MAE 5.65 mm, RMSE 7.22 mm, sesgo +1.42 mm. Defecto de la imagen frente a la severidad del panel: Spearman = 0.16.

![Figura 3. Validación de las variables extraídas contra el estándar de referencia.](figuras/fig_validacion.png)
*Figura 3. Validación de las variables extraídas contra el estándar de referencia.*


### 4.2 Partición congelada

*Frutos por subconjunto (partición por fruto, huella cbd680356a79).*

| Categoría | Train | Val | Test |
|---|---|---|---|
| Extra | 68 | 16 | 25 |
| Primera | 61 | 15 | 25 |
| Segunda | 61 | 15 | 25 |
| Tercera | 61 | 14 | 25 |
| Fabrica | 61 | 14 | 25 |


### 4.3 Ablaciones de Feature Engineering

*Ablación A (originales), B (transformaciones), C (dominio), S (colinealidad): media ± desviación en CV sobre train.*

| Configuración | #var | CV F1 macro | CV recall Fábrica | Val F1 macro | Ajuste (s) |
|---|---|---|---|---|---|
| REF\|dummy | 30 | 0.072 ± 0.002 | 0.000 ± 0.000 | 0.071 | 0.01 |
| A\|knn | 30 | 0.897 ± 0.029 | 0.941 ± 0.076 | 0.934 | 0.01 |
| A+B\|knn | 50 | 0.889 ± 0.036 | 0.941 ± 0.092 | 0.920 | 0.02 |
| A+C\|knn | 40 | 0.885 ± 0.039 | 0.913 ± 0.089 | 0.935 | 0.01 |
| A+B+C\|knn | 68 | 0.880 ± 0.040 | 0.945 ± 0.060 | 0.920 | 0.03 |
| A+B+C+S\|knn | 54 | 0.883 ± 0.032 | 0.945 ± 0.060 | 0.920 | 0.27 |
| A\|logreg | 30 | 0.862 ± 0.040 | 0.882 ± 0.124 | 0.920 | 0.02 |
| A+B\|logreg | 50 | 0.889 ± 0.037 | 0.979 ± 0.037 | 0.960 | 0.04 |
| A+C\|logreg | 40 | 0.863 ± 0.035 | 0.887 ± 0.127 | 0.947 | 0.01 |
| A+B+C\|logreg | 68 | 0.888 ± 0.037 | 0.995 ± 0.020 | 0.974 | 0.05 |
| A+B+C+S\|logreg | 54 | 0.881 ± 0.040 | 0.946 ± 0.071 | 0.933 | 0.28 |
| A\|rf | 30 | 0.901 ± 0.036 | 0.951 ± 0.050 | 0.904 | 0.44 |
| A+B\|rf | 50 | 0.914 ± 0.034 | 1.000 ± 0.000 | 0.945 | 0.41 |
| A+C\|rf | 40 | 0.899 ± 0.029 | 0.962 ± 0.065 | 0.946 | 0.42 |
| A+B+C\|rf | 68 | 0.899 ± 0.025 | 1.000 ± 0.000 | 0.960 | 0.4 |
| A+B+C+S\|rf | 54 | 0.901 ± 0.029 | 1.000 ± 0.000 | 0.949 | 0.66 |
| A_sin_escala\|knn | 30 | 0.423 ± 0.048 | 0.295 ± 0.091 | 0.372 | 0.01 |
| A_sin_escala\|logreg | 30 | 0.784 ± 0.043 | 0.832 ± 0.101 | 0.724 | 0.41 |

![Figura 4. F1 macro por configuración de Feature Engineering.](figuras/fig_fe_ablacion.png)
*Figura 4. F1 macro por configuración de Feature Engineering.*


### 4.4 Importancia de variables

Se combinan cuatro métodos que fallan de forma distinta: permutación fuera de muestra (en cada pliegue de la validación cruzada sobre train se mide cuánto cae el F1 macro al barajar una variable), permutación agrupada por dimensión (Calibre, Forma, Color, Defecto, Textura), impureza de Random Forest e información mutua. Se añade una columna aleatoria de control: una variable solo se considera informativa si supera claramente su importancia. No se usa el conjunto de prueba.

- Dimensión que más sostiene el F1 macro (rf): Color (caída de 0.32).
- Dimensión que más sostiene cada clase (caída de F1): Extra: Color (0.22); Fabrica: Color (0.25); Primera: Color (0.40); Segunda: Color (0.40); Tercera: Color (0.31).
- Variables individuales que se distinguen del ruido (superan el umbral del control y ayudan en >= 60 % de los pliegues): rf 2 de 40, logreg 11 de 40.
- Acuerdo entre métodos (correlación de Spearman de los rangos, promedio): 0.45.

![Figura 5. Caída de F1 (macro y por clase) al permutar juntas todas las variables de una dimensión.](figuras/fig_importancia_dimensiones.png)
*Figura 5. Caída de F1 (macro y por clase) al permutar juntas todas las variables de una dimensión.*

![Figura 6. Importancia por permutación fuera de muestra por variable (barras = media ± desviación; línea = umbral del control de ruido).](figuras/fig_importancia_permutacion.png)
*Figura 6. Importancia por permutación fuera de muestra por variable (barras = media ± desviación; línea = umbral del control de ruido).*

*Diez variables mejor posicionadas por consenso de rangos (menor rango medio = más importante).*

| Variable | Dimensión | Perm. rf | Perm. logreg | Impureza RF | Info. mutua | Rango medio | Supera ruido |
|---|---|---|---|---|---|---|---|
| circularidad | Forma | 0.033 | 0.073 | 0.064 | 0.648 | 2.2 | sí |
| ped_diam_px | Calibre | 0.012 | 0.06 | 0.05 | 0.478 | 5.8 | no |
| long_polar_px | Calibre | 0.017 | 0.013 | 0.046 | 0.592 | 6.8 | no |
| a_std | Color | 0.007 | 0.078 | 0.039 | 0.473 | 7.5 | no |
| area_px | Calibre | 0.011 | 0.037 | 0.035 | 0.484 | 7.8 | no |
| indice_amarillez | Color | 0.008 | 0.034 | 0.023 | 0.633 | 10.0 | no |
| aspecto | Forma | 0.01 | 0.043 | 0.03 | 0.417 | 11.8 | no |
| L_std | Color | 0.004 | 0.019 | 0.031 | 0.508 | 12.5 | no |
| razon_a_b | Color | -0.001 | 0.032 | 0.074 | 0.694 | 12.5 | no |
| a_media | Color | 0.005 | 0.022 | 0.034 | 0.427 | 12.5 | no |

Lectura: la importancia por variable subestima la de las variables redundantes (p. ej. el calibre en píxeles y en milímetros, o el área: cada una se compensa con las demás); por eso se reporta también la importancia agrupada. Un cociente de redundancia (grupo / suma de individuales) mayor que 1 indica información compartida entre variables de la dimensión: Color 9.5, Calibre 3.0, Forma 1.9, Textura 3.3, Defecto 0.5, Control (ruido) 0.1. Una importancia alta no implica causalidad ni que la variable sea necesaria si hay otra equivalente.


### 4.5 Limitaciones conocidas

- El color no está corregido con la carta de color entre sesiones (preprocesamiento pendiente): el análisis de deriva por lote/fecha mide el efecto.
- La escala px→mm depende de calibracion_sesiones.csv; sin ella no hay calibre en mm.
- Los umbrales de color y defecto de las variables de dominio son valores de ejemplo hasta fijarlos con el panel en el piloto.
- La segmentación clásica asume fondo uniforme; con la carta de color cerca del fruto conviene usar las máscaras del modelo de segmentación.


## 5. Baseline

Referencia mínima antes de cualquier modelo complejo: clasificadores simples sobre las variables originales (A) con imputación por mediana y escalado. Modelos: referencia por clase mayoritaria (dummy), kNN (k = 5) y Naive Bayes gaussiano. Misma partición congelada y mismos pliegues que Feature Engineering; la validación cruzada usa solo train y el conjunto de prueba no se toca.

*Baseline: media ± desviación en validación cruzada (train) y F1 macro en validación.*

| Modelo | CV F1 macro | CV F1 Fábrica | CV recall Fábrica | CV PR-AUC Fábrica | Val F1 macro | Latencia (ms/fruto) |
|---|---|---|---|---|---|---|
| dummy | 0.072 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.195 ± 0.006 | 0.071 | 2132 |
| knn | 0.897 ± 0.029 | 0.968 ± 0.042 | 0.941 ± 0.076 | 0.982 ± 0.037 | 0.934 | 2133 |
| gnb | 0.833 ± 0.036 | 0.984 ± 0.029 | 1.000 ± 0.000 | 0.995 ± 0.020 | 0.877 | 2132 |

![Figura 7. Matriz de confusión en validación del mejor baseline.](figuras/fig_confusion.png)
*Figura 7. Matriz de confusión en validación del mejor baseline.*

Métrica central: F1 macro (hipótesis de la tesis), acompañada del F1, recall y PR-AUC de la clase Fábrica, que es la crítica: un falso negativo envía un fruto defectuoso a una categoría comercial superior.


## 6. Variantes de datos

Se cambia el dato, no el modelo, y una sola cosa por vez. V1: número de imágenes por fruto (1, 2, 4 ecuatoriales y 5); las features se re-agregan usando solo esas vistas en todos los subconjuntos. V2: balanceo de clases en train (sobremuestreo y submuestreo aleatorios, aplicados solo dentro del ajuste para no contaminar validación).

*Variantes frente al baseline del mismo modelo. Δ = diferencia media pareada por pliegue; p = prueba t corregida para CV repetida con corrección de Holm.*

| Modelo | Variante | CV F1 macro | Δ F1 | p (Holm) | Veredicto | CV F1 Fábrica | Δ F1 Fáb. | Lat. (ms) |
|---|---|---|---|---|---|---|---|---|
| gnb | BASE | 0.833 ± 0.036 | - | - | referencia | 0.984 ± 0.029 | - | 2132 |
| gnb | V1_1vista | 0.606 ± 0.053 | -0.226 | 0.000 | empeora | 0.997 ± 0.010 | +0.013 | 221 |
| gnb | V1_2vistas | 0.783 ± 0.105 | -0.049 | 1.000 | sin evidencia | 0.984 ± 0.029 | +0.000 | 465 |
| gnb | V1_4ecuatoriales | 0.821 ± 0.048 | -0.012 | 1.000 | sin evidencia | 0.984 ± 0.029 | +0.000 | 902 |
| gnb | V2_sobremuestreo | 0.828 ± 0.042 | -0.005 | 1.000 | sin evidencia | 0.984 ± 0.029 | +0.000 | 2132 |
| gnb | V2_submuestreo | 0.831 ± 0.036 | -0.001 | 1.000 | sin evidencia | 0.984 ± 0.029 | +0.000 | 2132 |
| knn | BASE | 0.897 ± 0.029 | - | - | referencia | 0.968 ± 0.042 | - | 2133 |
| knn | V1_1vista | 0.842 ± 0.039 | -0.055 | 0.030 | empeora | 0.918 ± 0.058 | -0.050 | 223 |
| knn | V1_2vistas | 0.865 ± 0.055 | -0.032 | 1.000 | sin evidencia | 0.925 ± 0.065 | -0.044 | 466 |
| knn | V1_4ecuatoriales | 0.896 ± 0.033 | -0.001 | 1.000 | sin evidencia | 0.955 ± 0.051 | -0.013 | 903 |
| knn | V2_sobremuestreo | 0.886 ± 0.036 | -0.011 | 1.000 | sin evidencia | 0.968 ± 0.042 | +0.000 | 2134 |
| knn | V2_submuestreo | 0.898 ± 0.030 | +0.001 | 1.000 | sin evidencia | 0.968 ± 0.042 | +0.000 | 2134 |

![Figura 8. F1 macro por variante (gris = baseline, azul = V1 vistas, naranja = V2 balanceo; línea punteada = referencia dummy).](figuras/fig_variantes.png)
*Figura 8. F1 macro por variante (gris = baseline, azul = V1 vistas, naranja = V2 balanceo; línea punteada = referencia dummy).*


### 6.1 Número de vistas: precisión frente a costo

![Figura 9. F1 macro y latencia de extracción según las imágenes usadas por fruto.](figuras/fig_vistas_latencia.png)
*Figura 9. F1 macro y latencia de extracción según las imágenes usadas por fruto.*

Usar 1 vista en lugar de 5 reduce la latencia de extracción de 2133 a 222 ms por fruto (medida en esta máquina; solo la extracción de features). Si la precisión no cae de forma demostrable, menos vistas simplifican la captura; si cae, se justifica el protocolo multi-vista.


### 6.2 Balanceo de clases

El sobremuestreo duplica frutos minoritarios (solo en train); el submuestreo descarta frutos de las clases mayoritarias y reduce el entrenamiento a la cantidad de la clase más pequeña. Con clases de pocos frutos, ambos son inestables: priorizar la recolección dirigida antes que depender del remuestreo.


### 6.3 Cómo leer la comparación

Una diferencia solo se considera mejora si la prueba t corregida, con Holm, da p < 0,05. Los pliegues y semillas no son independientes, por lo que la prueba es aproximada y conservadora; con pocos frutos, diferencias de 0,05 a 0,10 en F1 son ruido. Para la comparación final entre sistemas, usar McNemar o bootstrap pareado sobre el conjunto de prueba.


## 7. Conclusiones y siguientes pasos

- Lectura automática (hechos a validar): V1_1vista (gnb) Δ F1 macro -0.226, empeora; V1_1vista (knn) Δ F1 macro -0.055, empeora; V1_2vistas (gnb) Δ F1 macro -0.049, sin evidencia.
- Prioridad de datos: completar las categorías y cuotas faltantes antes de interpretar diferencias entre variantes.
- Implementar la corrección de color con la carta y el cálculo de mm_por_px por sesión.
- Entrenar el clasificador directo (ResNet-50, 5 vistas) y la segmentación del sistema híbrido sobre la misma partición para la comparación final (python src/experimentos.py).

> Interpretación del equipo: [completar con qué variante conviene conservar, por qué, y qué se hará con los hallazgos del EDA].


## 8. Reproducibilidad

*Elementos para repetir el análisis.*

| Elemento | Valor |
|---|---|
| Huella de la partición | cbd680356a79 |
| Corrida de Feature Engineering | 20261218_010155 |
| Corrida de baseline | 20261218_022103 |
| Corrida de importancia | 20261218_011515 |
| Configuración (hash) | FE 9ff2bbb5a747 \| baseline 848a0490629c |
| Versiones | Python 3.11.9, scikit-learn 1.9.1, pandas 3.0.6 |
| Semillas / pliegues | 3 semillas x 5 pliegues |
| Comandos | ingesta.py → particion.py → extraer_features.py → fe_experimentos.py → modelo_baseline.py → informe.py |

## Anexo A. Matriz de consistencia

**Proyecto:** Sistema de visión por computadora basado en aprendizaje profundo para la clasificación comercial poscosecha del limón sutil en Olmos  
**Autores:** Angel Joel Alvarado Crisanto · Javier Fernandez Purizaca  
**Asesor:** Ph.D. Glen Dario Rodriguez Rafael

*Fuente: Plan de tesis v7 (Tabla A1; hipótesis en la sección 3.3 y Tabla 3.6, variables en la Tabla 3.7 y experimentos E1 a E6 en la Tabla 4.4). Los códigos X, Y y Z remiten a la matriz de operacionalización. Los umbrales de la rúbrica (a1-a3, θ_def, h_am, p_am) son provisionales hasta ratificarlos tras la prueba piloto.*

| Problema | Objetivos | Hipótesis | Variables (independientes y dependientes) | Indicadores |
|---|---|---|---|---|
| **GENERAL** | | | | |
| **Problema general**<br>¿En qué medida un sistema de visión por computadora basado en aprendizaje profundo y arquitectura híbrida permite alcanzar un desempeño adecuado en la clasificación comercial poscosecha del limón sutil en cinco categorías, bajo condiciones controladas en los centros de acopio del distrito de Olmos, Lambayeque? | **Objetivo general**<br>Desarrollar un sistema de visión por computadora basado en aprendizaje profundo y arquitectura híbrida que permita clasificar el limón sutil en cinco categorías comerciales (Extra, Primera, Segunda, Tercera y Fábrica) durante la poscosecha, alcanzando un F1 macro igual o superior a 0,85, respecto a un estándar de referencia independiente, en los centros de acopio del distrito de Olmos, Lambayeque, bajo condiciones controladas. | **Hipótesis general**<br>El sistema de visión por computadora basado en aprendizaje profundo y arquitectura híbrida alcanza un F1 macro igual o superior a 0,85 en la clasificación comercial poscosecha del limón sutil en cinco categorías, respecto a un estándar de referencia independiente, bajo condiciones controladas. | **Var. independiente(s):**<br>• X. Sistema de visión por computadora basado en aprendizaje profundo y arquitectura híbrida (segmentación neuronal, atributos analíticos y regla jerárquica). Factores comparados: X1 método de segmentación (E1), X2 número de vistas (E2), X3 arquitectura de clasificación (E3) y X4 método de clasificación (sistema frente a operarios). Exploratorios: X5 preprocesamiento (E4), X6 balanceo (E5) y X7 iluminación (E6)<br>**Var. dependiente(s):**<br>• Y. Clasificación comercial poscosecha del limón sutil en cinco categorías. Dimensiones: Y0 desempeño global, Y1 exactitud del calibre, Y2 sensibilidad de Fábrica, Y3 desempeño por arquitectura y Y4 concordancia con el estándar de referencia<br>**Var. interviniente(s):**<br>• Z1 lote, fecha y prevalencia · Z2 fiabilidad del estándar de referencia (panel) · Z3 tiempo entre cosecha y captura · Z4 características de los operarios · Z5 escala de captura por sesión (mm/píxel) | • Y0: F1 macro del sistema frente al estándar de referencia, en el conjunto de prueba congelado<br>• Criterio de contraste de la HG: límite inferior del IC 95 % (bootstrap por fruto estratificado por categoría, B = 5 000) ≥ 0,85; α = 0,05, contraste único<br>• Complementarios (descriptivos): exactitud balanceada, kappa, sensibilidad por clase y matriz de confusión |
| **ESPECÍFICOS** | | | | |
| P1. ¿En qué medida la segmentación basada en aprendizaje profundo mejora la exactitud de la estimación del calibre ecuatorial del limón sutil respecto a la segmentación mediante técnicas convencionales de procesamiento digital de imágenes? | OE1. Mejorar la exactitud de la estimación del calibre ecuatorial del limón sutil mediante segmentación basada en aprendizaje profundo y calibración geométrica, respecto a las técnicas convencionales de procesamiento digital de imágenes, alcanzando un error absoluto medio no mayor de 0,50 mm. | H1. La segmentación basada en aprendizaje profundo y calibración geométrica reduce el error absoluto medio de la estimación del calibre ecuatorial del limón sutil respecto a la segmentación mediante técnicas convencionales de procesamiento digital de imágenes, alcanzando un error absoluto medio no mayor de 0,50 mm. | **Var. independiente(s):**<br>• X1. Método de segmentación: convencional (umbral de Otsu y morfología) frente a neuronal (YOLOv8-seg o Mask R-CNN), con las mismas imágenes, la misma calibración y el mismo cálculo del diámetro (E1)<br>**Var. dependiente(s):**<br>• Y1. Exactitud de la estimación del calibre: MAE en mm (principal); RMSE, sesgo, límites de acuerdo, concordancia exacta por calibre y exactitud dentro de una categoría adyacente<br>**Var. interviniente(s):**<br>• Z5 escala de captura por sesión (mm/píxel) | • Δ = MAE_conv − MAE_prop > 0 (t pareada unilateral; Wilcoxon de sensibilidad) y MAE_prop < 0,50 mm (t de una muestra); p(H1) = el mayor<br>• Diferencia mínima relevante: 0,10 mm (≈ un píxel); error reportado en 34,5; 35; 36; 37; 38; 39 y 42 mm |
| P2. ¿En qué medida la captura de múltiples vistas mejora la sensibilidad (recall) de clasificación de los limones correspondientes a la categoría Fábrica, respecto a la captura de una sola vista? | OE2. Incrementar la sensibilidad de clasificación de los limones correspondientes a la categoría Fábrica mediante la integración de cinco vistas del fruto (0°, 90°, 180°, 270° y pedúnculo), respecto a la clasificación basada en una sola vista ecuatorial, considerando un incremento de al menos 15 puntos porcentuales como criterio de relevancia práctica. | H2. La integración de cinco vistas del limón sutil incrementa la sensibilidad de clasificación de la categoría Fábrica respecto a la clasificación basada en una sola vista ecuatorial (0°), evaluada sobre los mismos frutos del conjunto de prueba. | **Var. independiente(s):**<br>• X2. Número de vistas: una vista ecuatorial (0°) frente a cinco vistas (0°, 90°, 180°, 270° y pedúnculo), con el mismo modelo (E2)<br>**Var. dependiente(s):**<br>• Y2. Sensibilidad de Fábrica: recall de Fábrica; sensibilidad por tipo de defecto (secundaria) | • Superioridad: Δ > 0 con McNemar exacta unilateral sobre los frutos de Fábrica; IC por bootstrap pareado<br>• Relevancia práctica: Δ estimado ≥ 15 puntos porcentuales; mejora poblacional ≥ 15 pp solo si el límite inferior del IC supera 0,15 |
| P3. ¿En qué medida una arquitectura híbrida basada en la estimación de atributos visuales y reglas de clasificación comercial mejora el desempeño de clasificación del limón sutil respecto a una arquitectura de clasificación directa? | OE3. Mejorar el desempeño de la clasificación comercial del limón sutil mediante una arquitectura híbrida basada en la estimación de atributos visuales y reglas jerárquicas, respecto a una arquitectura de clasificación directa, considerando una mejora de 0,05 en el F1 macro como criterio de relevancia práctica. | H3. La arquitectura híbrida basada en la estimación de atributos visuales y reglas jerárquicas presenta un F1 macro superior al de una arquitectura de clasificación directa del limón sutil. | **Var. independiente(s):**<br>• X3. Arquitectura de clasificación: directa (ResNet-50 con cinco vistas y promedio de logits) frente a híbrida (segmentación neuronal, atributos analíticos y regla jerárquica) (E3)<br>**Var. dependiente(s):**<br>• Y3. Desempeño por arquitectura: F1 macro de cada arquitectura y su diferencia (híbrida − directa) | • Superioridad: diferencia > 0 con prueba de permutación pareada por fruto (10 000); IC por bootstrap pareado estratificado (B = 5 000)<br>• Relevancia práctica: diferencia estimada ≥ 0,05; mejora ≥ 0,05 solo si el límite inferior del IC la supera |
| P4. ¿Es la concordancia del sistema de visión por computadora con el estándar de referencia independiente no inferior a la concordancia obtenida por los operarios encargados de la clasificación comercial del limón sutil? | OE4. Alcanzar una concordancia con el estándar de referencia independiente no inferior a la obtenida por los operarios encargados de la clasificación comercial del limón sutil, considerando un margen de no inferioridad de 0,05 en el coeficiente kappa. | H4. La concordancia del sistema de visión por computadora con el estándar de referencia independiente no es inferior a la concordancia promedio de los operarios clasificadores, considerando un margen de no inferioridad de 0,05 en el coeficiente kappa. | **Var. independiente(s):**<br>• X4. Método de clasificación: clasificación manual por operarios (al menos tres) frente a clasificación mediante el sistema, sobre los mismos frutos<br>**Var. dependiente(s):**<br>• Y4. Concordancia con el estándar de referencia: kappa del sistema y de cada operario; κ_sis − κ_op<br>**Var. interviniente(s):**<br>• Z4 características de los operarios (experiencia y turno; tiempo por fruto) | • H0: κ_sis − κ_op ≤ −0,05 frente a Ha: κ_sis − κ_op > −0,05; prueba de Wald unilateral con error estándar bootstrap pareado por fruto<br>• Comparaciones por operario como análisis secundario (McNemar con Holm); la no inferioridad no se interpreta como superioridad |

### Matriz de operacionalización de variables

| Variable | Definición conceptual | Definición operacional | Dimensión | Indicadores | Escala / unidad | Instrumento / técnica | Criterio (hipótesis) |
|---|---|---|---|---|---|---|---|
| **X. Sistema de visión por computadora basado en aprendizaje profundo y arquitectura híbrida (independiente)** | Sistema que captura cinco vistas del fruto, segmenta el fruto y sus defectos con una red neuronal, estima de forma analítica el calibre, el color y la severidad de los defectos, y asigna la categoría comercial con una regla jerárquica explícita (primero Fábrica, después calibre). | YOLOv8-seg (Mask R-CNN como único alternativo) entrenado con contornos y máscaras anotadas; calibración píxel-milímetro por sesión; regla comercial de la Tabla 4.2. Se compara en cuatro factores confirmatorios (E1 a E3 y operarios) y tres exploratorios (E4 a E6). | X1. Método de segmentación | Convencional (Otsu y morfología) / neuronal (modelo elegido con validación) | Nominal (2 niveles) | E1: mismas imágenes, misma escala y mismo cálculo del diámetro (src/segmentacion_convencional.py, src/segmentacion.py) | H1: Δ MAE > 0 y MAE_prop < 0,50 mm |
|  |  |  | X2. Número de vistas | 1 vista ecuatorial (0°) / 5 vistas (0°, 90°, 180°, 270° y pedúnculo) | Nominal (2 niveles) | Protocolo de captura; E2 con el mismo modelo sobre los mismos frutos | H2: Δ sensibilidad de Fábrica > 0 (McNemar exacta) |
|  |  |  | X3. Arquitectura de clasificación | Directa (ResNet-50, 5 vistas, promedio de logits) / híbrida (segmentación, atributos y regla) | Nominal (2 niveles) | E3: mismas imágenes, particiones y presupuesto de ajuste (src/entrenar_directo.py) | H3: Δ F1 macro > 0 (permutación pareada) |
|  |  |  | X4. Método de clasificación | Operarios (≥ 3) / sistema | Nominal (2 niveles) | Formato de clasificación de operarios, a ciegas, sobre los frutos de prueba | H4: κ_sis − κ_op > −0,05 (Wald) |
|  |  |  | X5. Preprocesamiento de iluminación y color | Ninguno / corrección de brillo / corrección de brillo y color con carta | Nominal (3 niveles) | Carta de color por sesión; src/preprocesamiento.py (E4) | Exploratorio: IC 95 %, sin contraste |
|  |  |  | X6. Estrategia de balanceo | Ninguna / pesos de clase / focal loss / aumento dirigido / combinación | Nominal (5 niveles) | Entrenamiento del clasificador directo (E5) | Exploratorio: IC 95 %, sin contraste |
|  |  |  | X7. Condición de iluminación | Controlada / cambio moderado de luminancia | Nominal (2 niveles) | Perturbaciones de luminancia sobre validación (E6) | Exploratorio: % de frutos que conservan la categoría |
| **Y. Clasificación comercial poscosecha del limón sutil (dependiente)** | Asignación de cada fruto a una de las cinco categorías comerciales (Extra, Primera, Segunda, Tercera y Fábrica) según el calibre ecuatorial, el color y la condición superficial, conforme al estándar de referencia operacional. | Acuerdo, fruto por fruto, entre la categoría que asigna el sistema y la del estándar de referencia independiente (calibre medido con vernier, panel de agrónomos y adjudicación), medido en el conjunto de prueba congelado. | Y0. Desempeño de clasificación comercial | F1 macro (principal); exactitud balanceada, sensibilidad por clase, kappa y matriz de confusión | Razón [0; 1] | Matriz de confusión frente al estándar; bootstrap estratificado por fruto (B = 5 000) | HG: límite inferior del IC 95 % del F1 macro ≥ 0,85 |
|  |  |  | Y1. Exactitud de la estimación del calibre | MAE en mm (principal); RMSE, sesgo, límites de acuerdo, concordancia exacta y adyacente | Razón (mm); proporción | Calibrador vernier; Bland-Altman | H1: Δ MAE > 0 y MAE_prop < 0,50 mm |
|  |  |  | Y2. Sensibilidad de clasificación de Fábrica | Recall de Fábrica con 5 vistas y con 1 vista; por tipo de defecto (secundaria) | Razón (puntos porcentuales) | Mismos frutos de Fábrica de la prueba; panel agronómico | H2: Δ > 0; relevancia ≥ 15 pp |
|  |  |  | Y3. Desempeño por arquitectura | F1 macro de cada arquitectura y su diferencia | Razón [−1; 1] | Prueba congelada; permutación pareada y bootstrap pareado | H3: Δ > 0; relevancia ≥ 0,05 |
|  |  |  | Y4. Concordancia con el estándar de referencia | Kappa del sistema y de cada operario; κ_sis − κ_op | Razón [−2; 2] | Formato de operarios (≥ 3, mismos frutos); bootstrap pareado por fruto | H4: κ_sis − κ_op > −0,05 |
|  |  |  | Y5. Calidad de segmentación y de defectos (secundaria) | IoU, Dice y AP de máscara; sensibilidad por tipo de defecto | Razón [0; 1] | Contornos y máscaras anotados; segunda anotación del 10 % | Control de calidad: IoU entre anotadores ≥ 0,70 (no es hipótesis) |
|  |  |  | Y6. Rendimiento y estabilidad (secundaria) | Latencia mediana y percentil 95 por fruto; % de frutos que conservan la categoría | Razón (ms); proporción | Registro de tiempos de la inferencia y de la API | Requerimiento de ingeniería: ≤ 200 ms (no es hipótesis) |
| **Z. Condiciones del dato y de la evaluación (interviniente (se controla))** | Factores ajenos al sistema que pueden alterar la relación entre X e Y: procedencia del fruto, calidad del estándar de referencia, estado del fruto al capturarlo, perfil de los operarios y escala de captura. | Se registran por fruto o por sesión y se controlan con el diseño muestral (cuotas y diversificación de la sección 4.4), con criterios mínimos de calidad y con la partición agrupada por fruto. | Z1. Lote, fecha y prevalencia | % de cada categoría por lote y por fecha; número de lotes y de fechas | Nominal; proporción | Ficha de registro de captura; src/eda.py | ≥ 3 lotes y ≥ 4 fechas; ningún lote o fecha > 35 % de una categoría |
|  |  |  | Z2. Fiabilidad del estándar de referencia | κ de Fleiss sobre la decisión Fábrica, AC1 de Gwet y repetibilidad del panel | Razón [0; 1] | Panel de agrónomos con rúbrica; frutos reevaluados | κ de Fleiss ≥ 0,75 (control de calidad del dato) |
|  |  |  | Z3. Tiempo entre cosecha y captura | Horas desde la cosecha hasta la captura | Razón (h) | Ficha de registro por fruto | Dentro de la ventana máxima que fije el piloto |
|  |  |  | Z4. Características de los operarios | Experiencia, turno y tiempo por fruto | Razón; nominal | Formato de clasificación de operarios | Se reportan; al menos tres operarios |
|  |  |  | Z5. Escala de captura por sesión | mm por píxel de cada sesión (lote × fecha) | Razón (mm/píxel) | Patrón fotografiado en cada sesión (data/raw/calibracion_sesiones.csv) | Toda sesión con escala propia; sin ella el calibre en mm no es medible |

### Trazabilidad con el repositorio

| Hipótesis / objetivo | Qué lo contrasta | Evidencia en el repositorio | Estado |
|---|---|---|---|
| Datos (Tabla 4.1 y sección 4.4) | Ingesta, EDA, cuotas, diversificación, partición por cuotas con prueba balanceada y lote reservado | src/ingesta.py, src/particion.py, src/eda.py | Parcial |
| Piloto (4.6.7) | κ de Fleiss y repetibilidad del panel, MAE, viabilidad de captura; congelamiento de umbrales | src/panel.py, src/piloto.py | Pendiente |
| H1 / OE1 (E1) | Segmentación convencional frente a neuronal con la misma escala y el mismo d_est; t pareada + t de una muestra; código listo y probado, pendiente de ejecutar (Colab, datos completos) | src/segmentacion_convencional.py, src/segmentacion.py, src/inferir_hibrido.py, src/calibracion.py, notebooks/colab/C2 y C4 | Parcial |
| H2 / OE2 (E2) | 1 vista (0°) frente a 5 vistas con el mismo modelo: sensibilidad de Fábrica, McNemar exacta; código listo y probado, pendiente de ejecutar (Colab, datos completos) | src/experimentos.py (e2_vistas), notebooks/colab/C4 | Parcial |
| H3 / OE3 (E3) | Híbrido (YOLOv8-seg + atributos + regla) frente a ResNet-50 de 5 vistas; permutación pareada; código listo y probado, pendiente de ejecutar (Colab, datos completos) | src/entrenar_directo.py, src/experimentos.py (e3_arquitecturas), notebooks/colab/C3 y C4 | Parcial |
| H4 / OE4 | Sistema frente a operarios: Wald unilateral de κ_sis − κ_op con δ = 0,05; código listo y probado, pendiente de ejecutar (Colab, datos completos) | src/operarios.py, src/contrastes.py | Parcial |
| Exploratorios (E4, E5, E6) | Preprocesamiento, balanceo y perturbaciones de luminancia, solo con validación; código listo y probado, pendiente de ejecutar (Colab, datos completos) | src/preprocesamiento.py, src/entrenar_directo.py, src/experimentos.py | Parcial |
| Hipótesis general | F1 macro ≥ 0,85 (límite inferior del IC 95 %, bootstrap estratificado B = 5 000) sobre la prueba congelada | src/contrastes.py (contraste_general), src/protocolo.py | Pendiente |
| Línea base y avances sin GPU (modelo clásico) | Baseline, feature engineering, hiperparámetros, mejora, validación experimental y sprint final con atributos clásicos | src/modelo_baseline.py … src/sprint_final.py, docs/ | Implementado |
| Potencia estadística (Anexo 2) | Simulación Monte Carlo reproducible con semillas fijas | src/potencia.py | Implementado |

### Observaciones de consistencia (para revisar con el asesor)

1. Consistencia vertical (plan v7): PG → OG → HG → Y0 (F1 macro) y Pi → OEi → Hi → Yi se corresponden uno a uno; Xi es el factor que contrasta Hi (X1-E1, X2-E2, X3-E3, X4-operarios).
2. Familias de contraste (sección 3.3.2): la HG se evalúa sola (α = 0,05) y {H1, H2, H3, H4} con corrección de Holm (m = 4). Cada hipótesis específica tiene un valor p de una prueba calibrada bajo su nula; la proporción de réplicas bootstrap que incumplen un umbral no se usa como valor p. La potencia se verificó también con α/4 = 0,0125 (Anexo 2).
3. E1, E2 y E3 son confirmatorios; E4, E5 y E6 son exploratorios y se eligen solo con validación. La prueba se evalúa una sola vez con modelos y umbrales congelados (src/protocolo.py).
4. Tamaño de muestra: el plan exige 1 500 frutos válidos (Tabla 4.1). Con los 511 frutos actuales la partición es PROVISIONAL y no sirve para la evaluación confirmatoria.
5. Escala píxel-milímetro: con los datos actuales solo la sesión L1 · 20261006 (Fábrica) tiene escala; calibracion_sesiones.csv tiene fechas que no corresponden a las sesiones de etiquetas.csv. Sin escala, H1 no es medible y la regla no puede asignar categorías por calibre (docs/sprint_final.md).
6. Calibre de referencia: casi constante dentro de Extra, Primera y Segunda y sin correlación con el diámetro en píxeles; debe verificarse fruto a fruto con las planillas del vernier antes de E1 (docs/sprint_final.md, M1).
7. Atajo de sesión: cada categoría proviene casi por completo de una sola sesión (V de Cramér = 1,00); los F1 del modelo clásico de desarrollo son una cota optimista hasta contar con la muestra diversificada de la sección 4.4.
8. Los umbrales de la rúbrica (a1–a3, θ_def, h_am, p_am) se fijan con el panel en el piloto y se congelan antes de la recolección definitiva.
