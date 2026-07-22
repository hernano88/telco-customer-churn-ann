# Predicción de baja de clientes Telco · Caso reproducible con ANN

[English version](README.md) · [Ficha técnica del modelo](docs/MODEL_CARD.md) · [Métricas generadas](reports/metrics.json)

Caso integral de clasificación binaria que transforma datos de clientes en una lista priorizada para acciones de retención. El proyecto limpia y codifica el dataset IBM Telco Customer Churn, entrena una red neuronal artificial (ANN), selecciona un umbral operativo sobre validación y evalúa la decisión final una única vez sobre un conjunto de prueba no utilizado durante el desarrollo.

La conclusión principal es práctica: **la accuracy, por sí sola, no alcanza para un problema de retención desbalanceado**. El umbral debe considerar el costo de contactar a un cliente frente al costo de no detectar una baja probable.

## Pregunta de negocio

¿Qué clientes deberían recibir una acción preventiva de retención?

El modelo estima la probabilidad de churn. Se informan dos alternativas:

- **Umbral estándar 0,50:** menos falsas alarmas y mayor precisión.
- **Umbral 0,20 orientado a recall:** detecta muchas más bajas y resulta apropiado cuando perder un cliente es más costoso que realizar un contacto de retención.

El valor 0,20 se eligió únicamente sobre el conjunto externo de validación, maximizando F2 para dar más peso al recall de churn. El conjunto de prueba no se utilizó para ajustar ese umbral.

## Flujo de trabajo

```mermaid
flowchart LR
    A["Dataset IBM Telco<br/>7.043 filas"] --> B["Limpieza<br/>se eliminan 11 TotalCharges inválidos"]
    B --> C["26 variables de entrada<br/>escalado · mapeo · one-hot"]
    C --> D["División estratificada<br/>ajuste · validación · prueba"]
    D --> E["ANN feed-forward<br/>26 → 15 unidades ocultas"]
    E --> F["Probabilidad de churn"]
    F --> G["Umbral 0,50<br/>prioriza precisión"]
    F --> H["Umbral 0,20<br/>prioriza recall"]
    G --> I["Decisión de retención"]
    H --> I
```

## Resultados verificados

El conjunto de prueba contiene 1.407 clientes, de los cuales 374 presentan churn real. Todas las cifras provienen de [`reports/metrics.json`](reports/metrics.json), generado por el pipeline incluido en el repositorio.

| Alternativa sobre prueba | Accuracy | Precisión churn | Recall churn | F1 churn | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Predecir “no churn” para todos | 73,42% | 0,00% | 0,00% | 0,00% | — |
| Umbral estándar 0,50 | **78,68%** | **64,34%** | 44,39% | 52,53% | **82,91%** |
| Umbral orientado a recall 0,20 | 71,93% | 48,30% | **79,95%** | **60,22%** | **82,91%** |

Con 0,20 el modelo identifica **299 de 374** bajas reales y omite 75. Con 0,50 identifica 166 y omite 208. La política más agresiva aumenta los falsos positivos de 92 a 320; por eso el umbral correcto depende de la capacidad del equipo de retención y de la relación entre el costo del contacto y el valor del cliente.

![Comparación de métricas por umbral](reports/model_metrics.svg)

![Matrices de confusión sobre prueba](reports/confusion_matrices.svg)

## Datos y preparación

El pipeline descarga el dataset público [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d), valida y registra su checksum en cada reporte generado y no guarda el dataset completo en Git.

- 7.043 filas de origen y 7.032 modeladas luego de remover 11 registros sin `TotalCharges` válido.
- Clase positiva: `Churn = Yes`; tasa de churn modelada: 26,58%.
- Se elimina `customerID` porque es un identificador y no una señal de comportamiento.
- `tenure`, `MonthlyCharges` y `TotalCharges` se escalan con `MinMaxScaler`.
- `InternetService`, `Contract` y `PaymentMethod` se codifican con one-hot encoding.
- Los campos binarios se mapean de forma consistente, incluyendo “No internet service” y “No phone service”.
- Entrada final del modelo: 26 variables transformadas.

El archivo [`data/telco_sample.csv`](data/telco_sample.csv) es sintético y se utiliza únicamente para probar offline el contrato de preprocesamiento.

## Modelo y diseño de evaluación

- ANN feed-forward con `MLPClassifier`, capas ocultas `(26, 15)`, activaciones ReLU, optimizador Adam y parada temprana.
- División estratificada: 4.500 filas de ajuste, 1.125 de validación externa y 1.407 de prueba sin tocar.
- El conjunto de ajuste reserva internamente un 15% exclusivamente para la parada temprana.
- `random_state=42` para facilitar la reproducción.
- ROC-AUC evalúa el ordenamiento de probabilidades sin depender del umbral.
- F2 sobre validación externa selecciona el umbral orientado a recall.

El prototipo original en Keras utilizaba los mismos tamaños de capas ocultas 26/15. Su captura se conserva en [`fotos/deep.PNG`](fotos/deep.PNG) como antecedente; la implementación actual y sus métricas se pueden reproducir completamente desde el código.

## Ejecución local

Se recomienda Python 3.11 o superior.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
python -m unittest discover -s tests -v
```

`python -m src.train` descarga el CSV de IBM y regenera los archivos JSON, CSV y SVG de `reports/`. También se puede indicar un CSV local mediante `--data-source ruta/al/archivo.csv`.

## Estructura

```text
.
├── src/train.py                 # limpieza, entrenamiento, evaluación y reportes
├── tests/test_pipeline.py       # pruebas offline de preparación y umbrales
├── data/telco_sample.csv        # muestra sintética para las pruebas
├── reports/                     # métricas y evidencia visual reproducible
├── docs/MODEL_CARD.md           # supuestos, limitaciones y uso previsto
└── fotos/deep.PNG               # prototipo original en Keras preservado
```

## Limitaciones y uso responsable

Este es un caso de portfolio, no un sistema productivo de retención. El dataset público es una muestra estática y no una prueba temporal; el modelo no demuestra por qué un cliente se da de baja; las probabilidades no se presentan como proyecciones comerciales calibradas; y todavía no se validó la equidad por subgrupos. Una implementación real necesitaría datos actuales de la empresa, validación temporal, calibración y monitoreo de drift, explicabilidad, revisión de equidad, controles de seguridad y un umbral económico acordado con el negocio.

La salida debe asistir decisiones humanas y ofertas respetuosas al cliente, no producir acciones punitivas automáticas.

## Resumen para entrevista

> Construí un pipeline reproducible de clasificación de churn con una red neuronal feed-forward. En lugar de informar solamente accuracy, mantuve un conjunto de prueba sin tocar y seleccioné en validación un umbral orientado a recall. El modelo alcanza 0,829 de ROC-AUC; con el umbral 0,20 detecta aproximadamente el 80% de las bajas, haciendo explícito el intercambio entre precisión y carga operativa que debe resolverse con la economía de retención.
