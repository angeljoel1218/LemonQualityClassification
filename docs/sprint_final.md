# Sprint final S7 · Últimas mejoras del modelo

**Curso:** Proyecto de Investigación II (MIA 403) · cierre del último sprint · **Plan de tesis v7**
**Punto de partida:** las ideas de mejora priorizadas en [`docs/validacion_experimental.md`](validacion_experimental.md) (sección 6).
Aquí se ejecutan las que no necesitan GPU ni imágenes nuevas, con el mismo protocolo del Sprint 4.

| | |
|---|---|
| **Código** | [`src/sprint_final.py`](../src/sprint_final.py) · [`src/sprint_final_figuras.py`](../src/sprint_final_figuras.py) · [`configs/sprint_final.yaml`](../configs/sprint_final.yaml) · variables nuevas en [`src/fe_columnas.py`](../src/fe_columnas.py) (`crear_features_luz_relativa`) |
| **Evidencia** | Corrida `20261218_001319` en [`logs/sprint_final_runs/20261218_001319/`](../logs/sprint_final_runs/20261218_001319/) · resumen [`logs/metrics_sprint_final.txt`](../logs/metrics_sprint_final.txt) · notebook [`notebooks/Sprint_Final_S7.ipynb`](../notebooks/Sprint_Final_S7.ipynb) |
| **Artefactos congelados** | [`configs/salvaguarda_revision.json`](../configs/salvaguarda_revision.json) (ligado a la huella `143e2f073c56`) · `models/finalista_clasico.joblib` + manifiesto reexportados |
| **Pruebas** | [`tests/test_sprint_final.py`](../tests/test_sprint_final.py) (12 pruebas; suite completa: 150 en verde) |
| **Datos** | 511 frutos con 5 vistas: train 312 / val 74 / test 125. **TEST no se usó**, tampoco en la auditoría. |

| Id | Qué se hizo | Ideas de mejora |
|---|---|---|
| **M1** | Auditoría de la validez de los atributos medidos frente a la referencia: calibre, escala por sesión, defecto y color | 2, 3, 10 |
| **M2** | Cinco candidatos de mejora, cada uno con un solo cambio respecto del finalista S6, más su robustez a la captura | 3, 4, 7 |
| **M3** | Regla de adopción **preregistrada** en `configs/sprint_final.yaml` antes de la corrida completa | — |
| **M4** | Salvaguarda de revisión manual: umbral de confianza, conformal por clase (Mondrian) o ambos, **elegida con train** | 8 |

> **Resultado en una línea.** Ningún candidato cumple la regla de adopción y **se mantiene el finalista S6** (`143e2f073c56`).
> La auditoría M1 explica la causa. El calibre de referencia de Extra, Primera y Segunda no parece medido fruto a fruto, y 3 de las 4 sesiones no tienen escala px→mm.
> Además, el detector clásico de defectos confunde la superficie de la sesión de Extra con daño. Con estos datos, ajustar más el clasificador no corrige el atajo de sesión: la prioridad pasa a los datos y a la segmentación neuronal.

---

## 1. M1 · Validez de los atributos medidos (train + val)

![Validez de los atributos](../informe/figuras/fig_s7_validez_atributos.png)

| Nivel | Hallazgo |
|---|---|
| **BLOQUEA H1** | `calibre_mm_ref` es casi constante dentro de Extra (39,13 ± 0,06 mm; 74 % de los frutos en 39,1), Primera (37,08 ± 0,24; 80 % en 37,1) y Segunda (35,29 ± 0,30). Un vernier aplicado a frutos reales daría una dispersión de varios milímetros dentro del intervalo de cada categoría |
| **BLOQUEA H1** | Dentro de cada categoría comercial, el calibre de referencia **no correlaciona** con el diámetro medido en píxeles (ρ de Spearman entre −0,22 y +0,29; global −0,25). Dentro de una sesión la escala es fija, así que un fruto más grande en mm debería verse más grande en px |
| **BLOQUEA H1** | 3 de 4 sesiones no tienen escala px→mm: L1·20261018, L2·20261013 y L3·20261015 |
| REVISAR | `calibracion_sesiones.csv` tiene tres filas (L1·20261013, L2·20261015, L3·20261018) que no corresponden a ninguna sesión de las etiquetas. Las fechas parecen desplazadas una posición |
| REVISAR | 3 frutos tienen un calibre de referencia fuera del intervalo de su propia categoría: 1 de Primera (35,1 mm) y 2 de Tercera (hasta 37,9 mm) |
| REVISAR | La escala implícita (vernier ÷ px) va de 0,056 a 0,090 mm/px según la sesión. La distancia de cámara no fue constante, así que **las variables en px codifican la sesión** |
| **LIMITA H3** | El defecto medido por la segmentación clásica no sigue la severidad del panel dentro de Fábrica (ρ = −0,20). Su AUC para detectar Fábrica es 0,70 |
| **LIMITA H3** | La compuerta de defecto de la regla (S ≥ θ_def = 2, umbral del piloto) envía a Fábrica al **43 % de los Extra** y al 35 % de los Fábrica. El detector clásico confunde la superficie de la sesión L2 con daño |
| VÁLIDO | P_am discrimina el color del panel (AUC = 0,94 frente a 0,75 con b* medio). Es el único atributo de la regla con validez aceptable |

**Qué significa.** Dos observaciones del Sprint 4 tienen ahora una explicación medida:

1. **El modelo no usa el área de defecto, y hace bien.** En el Sprint 4, subdetectar el defecto no cambiaba ninguna predicción (X2), y quitar la dimensión Defecto no costaba F1 (X1). Con un detector que marca más daño en Extra que en Fábrica (área media 0,08 frente a 0,04), ignorarlo es lo correcto. Decidir Fábrica con el defecto medido (idea 3) exige primero la **segmentación neuronal de defectos** (E1/E3 del plan).
2. **H1 no se puede contrastar con la planilla actual.** H1 compara el MAE de dos segmentaciones frente al vernier. Si `calibre_mm_ref` no es una medición por fruto, el MAE mediría la distancia a un valor asignado por categoría. Hay que recuperar las planillas del vernier, o volver a medir, antes de la prueba congelada.

Acciones concretas (en orden):

1. Verificar en las planillas de campo si `calibre_mm_ref` se midió por fruto. Si se completó con un valor por categoría, volver a medir con vernier, por lo menos en la submuestra de 500 de la anotación.
2. Corregir `calibracion_sesiones.csv`: una fila por **sesión real** (lote + fecha), a partir de la foto del patrón de cada sesión (`python -c "from src import preprocesamiento as p; p.escalas_de_sesiones('data/raw')"`).
3. Fijar la distancia cámara-fruto con un soporte y registrar el patrón en cada sesión.

---

## 2. M2 · Candidatos de mejora y robustez

Cada candidato cambia **una** cosa en **todos** los miembros del finalista. Cada miembro conserva su preprocesamiento e hiperparámetros. Todos se reentrenan con los mismos pliegues del Sprint 4 (CV 5 × 3 semillas sobre train). Δ = candidato − S6, con IC 95 % de Nadeau y Bengio y Holm por métrica. VAL se evalúa una sola vez por candidato.

| Candidato | Por qué se probó | CV F1 | Δ F1 [IC 95 %] | Δ recall Fábrica | VAL F1 | VAL precisión Fábrica |
|---|---|---|---|---|---|---|
| **Finalista S6 (referencia)** | — | **0,916** | — | — | **0,863** | 0,857 |
| + P_am (color de la regla) | M1: el atributo medido más válido; el finalista no lo usa | 0,915 | −0,001 [−0,026; +0,024] | −0,010 | 0,890 | 0,923 |
| + atributos de la regla (P_am, S, A_def) | Idea 3: que Fábrica use el defecto medido | 0,916 | +0,000 [−0,025; +0,026] | −0,010 | 0,851 | 0,800 |
| Luminancia relativa al fondo (E4) | Idea 4: el fondo de la cabina como referencia blanca por imagen | 0,913 | −0,002 [−0,025; +0,020] | −0,005 | 0,876 | 0,857 |
| Invariante a la escala (sin px absolutos) | Idea 2: prueba del atajo de escala | 0,887 | −0,028 [−0,063; +0,006] | −0,005 | 0,906 | 0,929 |
| Compuerta de la regla jerárquica (umbrales del piloto) | Idea 3: Fábrica por regla, el finalista decide el resto | 0,800 | **−0,115 [−0,146; −0,085]** (p Holm < 0,001) | +0,027 | 0,744 | **0,538** |

**Robustez del modelo congelado**: porcentaje de frutos de VAL que cambian de categoría ante cada deterioro de captura.

| Candidato | Escala ×0,90 / ×1,10 | Exposición ×0,85 / ×1,15 | b* −6 / +6 | Defecto ×0,5 / ×2 | 2 vistas perdidas |
|---|---|---|---|---|---|
| Finalista S6 | 6,8 / 6,8 | 4,1 / 4,1 | 5,4 / 4,1 | 0,0 / 1,4 | 9,6 |
| + P_am | 8,1 / 1,4 | 4,1 / 4,1 | 5,4 / 5,4 | 0,0 / 1,4 | 7,0 |
| + atributos de la regla | 8,1 / 6,8 | 8,1 / 5,4 | 5,4 / 8,1 | 2,7 / 1,4 | 9,9 |
| Luminancia relativa | 6,8 / 6,8 | **0,0** / 4,1 | 4,1 / 5,4 | 0,0 / 1,4 | 9,5 |
| Invariante a la escala | **0,0 / 0,0** | 2,7 / 8,1 | 4,1 / 5,4 | 0,0 / 0,0 | 7,6 |
| Compuerta de la regla | 5,4 / 6,8 | 4,1 / 4,1 | 5,4 / 4,1 | 1,4 / 5,4 | 10,5 |

![Candidatos](../informe/figuras/fig_s7_candidatos.png)

### Lectura

1. **Añadir atributos de la regla no aporta.** P_am, la severidad S y el área A_def dejan el F1 igual (±0,001) y no suben el recall de Fábrica. El color ya está representado por b*, croma y matiz. El defecto clásico no es válido (M1).
2. **La luminancia relativa al fondo cancela una caída de exposición** (×0,85: 0 % de cambios frente a 4,1 %). No cancela una subida (×1,15), porque los miembros usan otras variables que dependen de L* y no se normalizaron (L_std, contraste_L, índice de amarillez = b*/L*). Con F1 igual, es la corrección más barata para E4 mientras no exista la carta de color. Queda disponible en `fe_columnas.py`.
3. **Quitar las longitudes en px elimina la sensibilidad a la escala (0 % de cambios), pero cuesta F1 en CV (−0,028).** Esa pérdida es otra evidencia del atajo: parte del F1 de S6 viene de que cada sesión, y por lo tanto cada categoría, se fotografió a una distancia distinta. En VAL la variante sube a 0,906, pero con 74 frutos y una variación de ±0,012 solo por la semilla (Sprint 4, X3), manda la CV.
4. **La compuerta de la regla con atributos clásicos es el peor candidato.** Sube el recall de Fábrica (+0,027 en CV; 1,000 en VAL), pero la precisión de Fábrica cae a 0,538: casi la mitad de lo que manda a industria es fruta comercial, sobre todo Extra. Es la confirmación experimental de M1. La regla jerárquica de la tesis solo funcionará con la segmentación neuronal de defectos.

---

## 3. M3 · Regla de adopción (preregistrada)

Criterio fijado en `configs/sprint_final.yaml` antes de la corrida completa. Un candidato es **admisible** si cumple dos condiciones:

- **(a) No inferior en F1 macro:** el límite inferior del IC 95 % de ΔF1 en CV es ≥ −0,02.
- **(b) Más seguro:** sube el recall de Fábrica en ≥ 0,02, o reduce en ≥ 25 % la tasa media de cambios ante escala y exposición.

Entre los admisibles se adopta el de mayor F1 en CV.

| Candidato | (a) No inferior | (b) Recall | (b) Robustez (reducción) | Admisible |
|---|---|---|---|---|
| + P_am | no (−0,026) | no | no (19 %) | no |
| + atributos de la regla | no (−0,025) | no | no (−31 %) | no |
| Luminancia relativa | no (−0,025) | no | no (19 %) | no |
| Invariante a la escala | no (−0,063) | no | **sí (50 %)** | no |
| Compuerta de la regla | no (−0,146) | **sí** | no (6 %) | no |

**Decisión: se mantiene el finalista S6** (`143e2f073c56`). VAL: F1 macro 0,863 [0,778; 0,932]; recall de Fábrica 0,857 [0,643; 1,000]. No se escribió `configs/finalista_clasico_s7.json`.

Tres candidatos tienen un ΔF1 prácticamente nulo, pero el límite inferior de su IC (≈ −0,025) queda apenas por debajo del margen. Con 312 frutos de train, la CV no tiene precisión para demostrar una no inferioridad de 0,02. La muestra completa del plan (880 frutos de train) la tendría.

---

## 4. M4 · Salvaguarda de revisión manual

Se compararon tres reglas de derivación a revisión, todas calibradas con las predicciones **fuera de pliegue** de train (media de 3 semillas):

- **Umbral de confianza** (Sprint 4): revisión si P(máx) < 0,55, el umbral que deja clasificar solo al 90 % de train.
- **Conformal Mondrian** (α = 0,10): cada clase tiene su propio cuantil de no conformidad, así que la cobertura del 90 % se garantiza **por clase**, también para Fábrica. Hay revisión si el conjunto de categorías plausibles no es exactamente {predicción}, o si incluye Fábrica sin que esa sea la predicción.
- **Combinado:** revisión si cualquiera de las dos reglas la pide.

La salvaguarda se eligió **con train**: la que captura más errores sin derivar más del 20 % de los frutos. VAL solo se reporta.

| Regla | Conjunto | Revisión | Errores capturados | Exactitud de lo automático | Fábrica omitida sin revisión |
|---|---|---|---|---|---|
| **Umbral de confianza (elegida)** | train (fuera de pliegue) | 10,3 % | 15 de 24 | 0,968 | 1 |
| Conformal α = 0,10 | train (fuera de pliegue) | 5,8 % | 9 de 24 | 0,949 | 3 |
| Combinado | train (fuera de pliegue) | 10,3 % | 15 de 24 | 0,968 | 1 |
| **Umbral de confianza (elegida)** | validación | 13,5 % | 6 de 10 | 0,938 | 1 |
| Conformal α = 0,10 | validación | 8,1 % | 3 de 10 | 0,897 | 2 |
| Sin revisión | validación | 0 % | 0 de 10 | 0,865 | 2 |

![Revisión manual](../informe/figuras/fig_s7_revision.png)

**Lectura.** Con α = 0,10, los conjuntos conformales son casi siempre de una sola clase (68 de 74 en VAL). Eso pasa porque la exactitud fuera de pliegue (≈ 0,92) ya supera la cobertura pedida, así que el método deriva poco y captura menos errores. A igual tasa de revisión, las dos curvas son parecidas (figura): la ventaja del conformal no es capturar más, sino **garantizar la cobertura por clase**. En VAL la cobertura fue 0,85, con Segunda en 0,73 (n = 15). Esa garantía vale solo si los frutos nuevos son intercambiables con los de train; con sesiones nuevas hay que recalibrar.

**Qué se desplegó.** Queda la regla del umbral (P máx < 0,55), ahora elegida con un criterio explícito y guardada en `configs/salvaguarda_revision.json`. El clasificador desplegado devuelve además `categorias_plausibles`, el conjunto conformal. Ese conjunto es informativo para el operario y no cambia la derivación. Si la muestra diversificada cambia la elección, basta con volver a ejecutar `python src/sprint_final.py` y `python src/despliegue_clasico.py exportar`.

---

## 5. Conclusiones del sprint final

1. **El modelo a utilizar sigue siendo el finalista S6** (`143e2f073c56`). Ninguna de las cinco mejoras factibles sin datos nuevos cumple la regla preregistrada. Tres no cambian el F1 y dos lo empeoran.
2. **El cuello de botella es la referencia y la captura, no el algoritmo.** La planilla de calibre no parece medida fruto a fruto, la escala px→mm falta en 3 de 4 sesiones y la distancia de cámara cambió entre sesiones. Mientras eso siga así, **H1 no es contrastable**.
3. **La regla jerárquica necesita la segmentación neuronal de defectos.** Con el detector clásico, la compuerta de defecto envía a industria al 43 % de los Extra (precisión de Fábrica 0,54 en VAL). Este es el argumento empírico más fuerte de la tesis a favor de E1/E3.
4. **Queda disponible una corrección de exposición sin estado**: la luminancia relativa al fondo. Cancela las caídas de exposición sin perder F1. Debe evaluarse otra vez, junto con la carta de color, en E4.
5. **La revisión manual por confianza queda justificada con train**: captura 6 de los 10 errores de VAL con un 13,5 % de derivación. El conjunto conformal se informa como evidencia para el operario.

## 6. Reproducibilidad

```bash
python src/sprint_final.py                             # M1-M4 + congelamiento (≈ 1,5 min con 2 núcleos; --rapido para probar sin congelar)
python src/sprint_final_figuras.py                     # vuelve a dibujar las figuras desde la última corrida completa
python scripts/construir_notebook_sprint_final.py      # notebook con tablas y figuras
python src/despliegue_clasico.py exportar              # reexporta el finalista con la salvaguarda elegida
python -m pytest -q tests/test_sprint_final.py
```

Archivos de la corrida (`logs/sprint_final_runs/<corrida>/`): `m1_calibre_por_categoria.csv`, `m1_escala_por_sesion.csv`, `m1_calibracion_huerfana.csv`, `m1_regla_por_categoria.csv`, `m1_puntos.csv`, `m1_indicadores.json`, `m2_resumen.csv`, `m2_pliegues.csv`, `m2_comparacion_cv.csv`, `m2_comparacion_val.csv`, `m2_robustez.csv`, `m3_decision.csv`, `m4_oof_elegido.csv`, `m4_revision_comparacion.csv`, `m4_curva_revision.csv`, `m4_conjuntos_val.csv`, `m4_conformal.json`, `config.json` y `resumen.txt`.

> `logs/` está en `.gitignore`. Para versionar la evidencia: `git add -f logs/sprint_final_runs/20261218_001319 logs/metrics_sprint_final.txt`.
