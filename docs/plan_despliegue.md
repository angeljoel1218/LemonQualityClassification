# Plan de despliegue mínimo (semana 14)

**Alcance.** Despliegue de **laboratorio** para apoyar la evaluación experimental de la tesis. No es un sistema de línea: no incluye faja en movimiento, rotación automática, sincronización ni separación física (sección 1.2.2 del plan v7). El sistema propone una categoría con su evidencia y deriva a una persona los casos dudosos. **No reemplaza al operario.**

## 1. Qué se despliega

| Versión | Estado | Componentes | Dónde corre |
|---|---|---|---|
| **v0 · finalista clásico** (este Sprint) | **Lista**: `src/despliegue_clasico.py` | Segmentación clásica → atributos por vista → agregación por fruto → variables derivadas (C, D) → votación SVM + Extra-Trees + MLP (cada uno con sus variables y preprocesamiento) + regla *Fábrica primero* (τ = 0,35) → validación de entradas → revisión manual por baja confianza | CPU de laboratorio, sin GPU |
| v1 · sistema híbrido de la tesis | Pendiente de los pesos de YOLOv8-seg y de la muestra diversificada | Segmentación neuronal → calibre d_est en mm, severidad S, P_am → regla jerárquica | `src/api_inferencia.py` (FastAPI) en una estación con GPU |

La v0 existe para tener desde ya un flujo completo, versionado y medible. La v1 la reemplaza cuando supere la prueba congelada (HG, H1–H4).

## 2. Artefactos y trazabilidad

```bash
python src/despliegue_clasico.py exportar                       # ajusta SOLO con train y guarda:
#   models/finalista_clasico.joblib            modelo (≈ 1,3 MB, comprimido)
#   models/finalista_clasico_manifiesto.json   huella del finalista (143e2f073c56), huella de la partición (cbd680356a79),
#                                              SHA-256 del modelo, columnas, τ, umbral de revisión, rangos de train,
#                                              control en validación (F1 0,863) y versiones de Python, scikit-learn y numpy
python src/despliegue_clasico.py clasificar --imagenes v0.jpg v90.jpg v180.jpg v270.jpg ped.jpg
python src/despliegue_clasico.py clasificar --fruto LIM105      # desde data/processed/features_vistas.csv
```

Al cargar, el clasificador **verifica el SHA-256** contra el manifiesto y se niega a correr si no coincide. Cada respuesta incluye la huella del modelo que la produjo.

**Salida (JSON):** `categoria`, `probabilidades` por clase, `confianza`, `revision_manual` (sí/no), `alertas` (texto) y `ms_agregacion_y_clasificacion`.

## 3. Salvaguardas derivadas de los experimentos de validación

| Salvaguarda | Regla | Evidencia (docs/validacion_experimental.md) |
|---|---|---|
| Vistas incompletas | Con menos de 4 vistas ecuatoriales segmentadas → revisión manual y pedir una nueva captura | X1/X2: con una vista el F1 cae 0,076 en CV y cambia la categoría del 21,6 % de los frutos; con dos, del 12,2 % |
| Escala fuera de rango | Diámetro o área en px fuera del rango de train (±3 %) → alerta “revisar distancia de cámara o calibración” y revisión | X2: con escala ×0,90 o ×1,10 cambia el 6,8 % de los frutos; X4: errores de Extra a otra escala |
| Luminancia o color fuera de rango | L* o b* fuera del rango de train → alerta “revisar iluminación o balance de blancos” y revisión | X2: L* ±10 cambia la categoría del 8–11 % de los frutos |
| Baja confianza | P(máx) < 0,55 (umbral fijado con train fuera de pliegue para derivar ≈ 10 %) → revisión manual | X4: con confianza ≥ 0,9 no hay errores; con < 0,7 la exactitud es 0,72 y se concentra el 75 % de los errores |

**Comprobado en validación:** el modelo exportado reproduce el **100 %** de las predicciones de validación (`docs/validacion_experimental.md`). Deriva 14 de 74 frutos (18,9 %), entre ellos **6 de los 10 errores**, y la exactitud de los 60 frutos que clasifica solo es **0,933** (frente a 0,865 sin revisión). **Limitación conocida:** 4 errores pasan sin aviso. Son errores sistemáticos (escala, color), así que las salvaguardas no sustituyen la calibración ni los datos diversificados.

## 4. Requisitos de operación (protocolo de captura)

Los fija la robustez medida en X2 y deben quedar en el protocolo de la sección 4.6 del plan:

1. **Soporte fijo de cámara.** Variación de distancia < 2 %, con el patrón de calibración fotografiado en **cada sesión** (`calibracion_sesiones.csv` con fechas correctas).
2. **Iluminación controlada** en cabina, con carta de color por sesión. Tolerancia de ±2 unidades de L* en la carta.
3. **Cinco vistas por fruto** (0°, 90°, 180°, 270° y pedúnculo). Si alguna falla la segmentación, se repite la captura.
4. **Registro** de lote, fecha, operador de captura y versión del modelo en cada clasificación.

## 5. Monitoreo mínimo

Se registra por sesión (una línea por fruto, en CSV) y se revisa al cierre:

| Indicador | Alerta si |
|---|---|
| Tasa de revisión manual | > 25 % (esperado ≈ 10–19 %) |
| Distribución de la confianza | La mediana cae más de 0,1 frente a la sesión anterior |
| Fracción de frutos con alerta de escala o de luminancia | > 5 %: revisar cámara o iluminación antes de seguir |
| Concordancia con la revisión manual | En los frutos revisados, exactitud del sistema < 0,85 |
| Latencia p95 por fruto | > 2 s con la v0 (≈ 1,8 s medido; objetivo de la tesis: 200 ms con la v1 optimizada) |

## 6. Actualización y reversión

- **Actualizar:** reentrenar **solo** con train de una partición congelada nueva (cuando llegue la muestra diversificada), repetir `python src/validacion_experimental.py` y `python -m pytest -q`, y exportar. La nueva versión tiene otra huella y otro SHA-256.
- **Criterio para pasar a producción de laboratorio:** que las pruebas pasen, que el F1 macro en validación no sea menor que el de la versión vigente (IC pareado) y que la robustez a escala y luminancia no empeore.
- **Revertir:** conservar el `.joblib` y el manifiesto anteriores y volver a apuntar a ellos. No hay estado que migrar.

## 7. Riesgos

| Riesgo | Impacto | Mitigación |
|---|---|---|
| Atajo de sesión (la categoría coincide con la sesión) | Desempeño real menor que el medido | Muestra diversificada antes de cualquier uso fuera del laboratorio; repetir X1 y X4 |
| Cambio de cámara o de distancia | Caída de F1 sin aviso visible | Alerta de escala + patrón en cada sesión + mm en la v1 |
| Detector de defectos menos sensible (v1) | Fábrica omitida: fruta de descarte como comercial | Validar la sensibilidad a defectos de la segmentación neuronal frente a la clásica (X2) |
| Latencia de extracción de ≈ 1 s | No apto para línea | Fuera de alcance; reducir resolución y paralelizar vistas en la v1 |

## 8. Cronograma de la semana 14

| Día | Actividad | Entregable |
|---|---|---|
| 1 | Exportar la v0 y ejecutar las pruebas en un **entorno limpio** (`pip install -r requirements.txt`) | Manifiesto + reporte de pytest |
| 2 | Prueba con 20 frutos nuevos capturados con el protocolo (sin usarlos para entrenar) | CSV de clasificaciones + alertas |
| 3 | Revisión manual de los derivados; tasa de revisión y concordancia | Tabla de monitoreo |
| 4 | Ajustes al protocolo de captura según las alertas | Protocolo actualizado (sección 4.6) |
| 5 | Documentar y versionar (`git tag v0-laboratorio`) | Este documento + README |


## Actualización del sprint final (S7)

- La salvaguarda de revisión se eligió **con train** entre umbral de confianza, conformal por clase (Mondrian, α = 0,10) y la combinación de ambos (`python src/sprint_final.py`). Se mantuvo el **umbral** (P máx < 0,55): en train captura 15 de 24 errores derivando el 10 % de los frutos; en VAL, 6 de 10 con el 13,5 %. Queda en `configs/salvaguarda_revision.json`, ligado a la huella del finalista.
- `exportar` lee ese archivo si la huella coincide y lo copia al manifiesto. `clasificar` devuelve además `categorias_plausibles`, el conjunto conformal con cobertura del 90 % por clase, como evidencia para el operario.
- Antes de pasar a la v1 hay que resolver lo que bloquea la auditoría de validez (`docs/sprint_final.md`, sección 1): calibre de referencia medido fruto a fruto, escala px→mm de cada sesión y segmentación neuronal de defectos.
