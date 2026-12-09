# Predicción de entregas tardías en e-commerce

Proyecto de **Data Science y Machine Learning** orientado a predecir si un pedido llegará tarde a destino (`late_delivery`), utilizando exclusivamente información disponible **al momento del despacho**.

El objetivo es desarrollar un modelo de clasificación que permita identificar anticipadamente pedidos con riesgo de retraso, evitando el uso de variables posteriores al despacho o a la entrega que puedan generar *data leakage*.

## Acceso al proyecto

- **Repositorio:** https://github.com/mahkzi/Projects-Machine-Learning

## Contexto y problema de negocio

La operación logística analizada presenta una proporción considerable de entregas tardías: **56,32% de los pedidos presentan retrasos** (28.162 de 50.000 envíos).

En un e-commerce, los incumplimientos de los plazos prometidos pueden afectar la satisfacción y retención de clientes, además de generar sobrecostos operativos relacionados con transporte, almacenamiento, devoluciones y reprocesamiento.

El proyecto busca desarrollar una herramienta de apoyo para los equipos de **logística y atención al cliente**, que permita identificar pedidos con mayor probabilidad de retraso y facilitar la toma de decisiones preventivas, como cambios de transportista (*carrier*), ajustes de rutas o priorización de envíos.

## Dataset

- **Fuente:** `Dataset_Envios.csv`.
- **Tipo:** dataset sintético de envíos de e-commerce.
- **Volumen:** 50.000 registros y 30 columnas originales.
- **Calidad inicial:** sin filas duplicadas.
- **Cobertura temporal:** fechas comprendidas entre el 1 de enero y el 31 de diciembre de 2026.
- **Variable objetivo:** `late_delivery`, variable binaria con categorías `Yes` y `No`.

### Distribución de la variable objetivo

| Clase | Cantidad | Proporción |
|---|---:|---:|
| Yes (entrega tardía) | 28.162 | 56,32% |
| No (entrega a tiempo) | 21.838 | 43,68% |
| **Total** | **50.000** | **100%** |

La distribución establece un baseline de aproximadamente **56,32% de accuracy**, correspondiente a un clasificador trivial que predice siempre la clase mayoritaria (`Yes`).

Este valor funciona como referencia inicial para evaluar si los modelos desarrollados consiguen aprender patrones útiles.

## Objetivo y criterios de evaluación

El problema se aborda como una tarea de **clasificación binaria**, utilizando `late_delivery` como variable objetivo.

El criterio de negocio prioriza:

- **Maximizar Recall:** identificar la mayor cantidad posible de pedidos que efectivamente llegarán tarde.
- **Mantener Precision ≥ 0,70:** procurar que al menos 7 de cada 10 pedidos identificados como potencialmente tardíos efectivamente presenten retrasos.

Este enfoque busca equilibrar la detección de retrasos con la cantidad de alertas incorrectas que podrían generar intervenciones operativas innecesarias.

### Métricas de evaluación

Se utilizan las siguientes métricas:

- **Precision:** proporción de predicciones positivas que son correctas.
- **Recall:** proporción de entregas tardías reales que fueron identificadas por el modelo.
- **F1-score:** media armónica entre Precision y Recall.
- **ROC-AUC:** capacidad del modelo para distinguir entre ambas clases.
- **PR-AUC:** evaluación del equilibrio entre Precision y Recall a distintos umbrales de clasificación.

## Hipótesis de trabajo

Durante el análisis exploratorio se plantearon cinco hipótesis para investigar posibles factores asociados a los retrasos logísticos.

| Hipótesis | Descripción | Variable principal |
|---|---|---|
| H1 - Categoría | Existen diferencias en la tasa de entrega tardía entre las distintas categorías de productos. | `product_category` |
| H2 - Precio | Los pedidos de mayor valor monetario presentan una menor tasa de entrega tardía. | `order_value_usd` |
| H3 - Prioridad | Los pedidos de menor prioridad (`Low` frente a `Urgent`) presentan una mayor tasa de retraso. | `order_priority` |
| H4 - Distancia | A mayor distancia entre origen y destino, mayores probabilidades de retraso. | `distance_km` |
| H5 - Multifactorialidad | Los retrasos logísticos se asocian a múltiples factores y no a una única variable. | Múltiples variables |

Las hipótesis se investigan mediante análisis exploratorio, visualizaciones y herramientas estadísticas de acuerdo con la naturaleza de las variables.

## Metodología y etapas del proyecto

El notebook desarrolla un flujo de trabajo de Data Science que abarca desde la comprensión del problema hasta el entrenamiento, optimización y evaluación de modelos predictivos.

### 1. Contexto de negocio

- Definición del problema y su impacto operativo.
- Identificación de la variable objetivo.
- Definición de objetivos y criterios de evaluación.
- Formulación de hipótesis de trabajo.

### 2. Data Acquisition

- Importación de librerías y dependencias.
- Conexión con Google Drive.
- Lectura del dataset `Dataset_Envios.csv`.

### 3. Data Understanding

- Inspección de dimensiones y estructura del dataset.
- Elaboración del diccionario de variables.
- Identificación de tipos de datos.
- Análisis de valores nulos.
- Distribución de la variable objetivo.

### 4. Data Wrangling

- Auditoría y análisis de valores faltantes.
- Verificación de registros duplicados.
- Comprobación de consistencia entre variables relacionadas con las entregas.
- Identificación y exclusión de identificadores.
- Detección y exclusión de variables con potencial *data leakage*.
- Revisión de valores atípicos (*outliers*).
- Conversión y preparación de tipos de datos.

Se presta especial atención a evitar que el modelo utilice información que no estaría disponible al momento de realizar una predicción.

### 5. Análisis exploratorio de datos (EDA)

Se desarrolla un análisis univariado, bivariado y multivariado para comprender el comportamiento de las variables y sus posibles relaciones con la variable objetivo.

- Análisis de distribuciones numéricas y categóricas.
- Identificación de patrones y comportamientos relevantes.
- Comparación de tasas de entrega tardía entre diferentes grupos.
- Exploración de relaciones entre variables logísticas.
- Visualización de posibles asociaciones y tendencias.

### 6. Contraste de hipótesis

Se investigan las hipótesis planteadas mediante herramientas estadísticas y pruebas de asociación, considerando el tipo de variable y los supuestos de cada método.

El objetivo es complementar la exploración visual con evidencia estadística y distinguir entre patrones observados y asociaciones estadísticamente significativas.

### 7. Preparación de datos para Machine Learning

- Selección de variables predictoras.
- Definición de la variable objetivo.
- Separación de los conjuntos de entrenamiento y prueba.
- Identificación de variables numéricas y categóricas.
- Construcción de transformaciones y etapas de preprocesamiento.
- Implementación de `Pipeline` y `ColumnTransformer`.

El preprocesamiento se integra en los pipelines para mantener una separación adecuada entre entrenamiento y evaluación, evitando filtraciones de información.

### 8. Entrenamiento y comparación de modelos

Se implementan distintos algoritmos de clasificación para comparar su rendimiento:

- `DummyClassifier`: modelo de referencia (*baseline*).
- `DecisionTreeClassifier`: árbol de decisión.
- `RandomForestClassifier`: conjunto de árboles de decisión.
- `XGBClassifier`: algoritmo de Gradient Boosting basado en árboles.

Los modelos se evalúan mediante validación cruzada estratificada (`StratifiedKFold`) y distintas métricas de clasificación.

### 9. Optimización de hiperparámetros

Se exploran diferentes configuraciones de los modelos mediante búsqueda de hiperparámetros, utilizando `HalvingRandomSearchCV`.

El objetivo es encontrar configuraciones que mejoren el rendimiento predictivo y se aproximen a los criterios operativos establecidos.

### 10. Evaluación y selección del modelo

Se comparan los resultados obtenidos considerando:

- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC.

La selección del modelo considera especialmente la capacidad de detectar entregas tardías sin superar el nivel de falsas alertas tolerado por el negocio.

## Stack tecnológico

| Área | Tecnologías |
|---|---|
| Entorno de desarrollo | Google Colab |
| Lenguaje | Python |
| Manipulación de datos | Pandas, NumPy |
| Visualización | Matplotlib, Seaborn |
| Estadística | SciPy, Statsmodels |
| Machine Learning | Scikit-learn, XGBoost |
| Gestión de archivos | Pathlib |
| Almacenamiento | Google Drive |

### Principales herramientas de Scikit-learn

- `Pipeline`
- `ColumnTransformer`
- `StratifiedKFold`
- `cross_validate`
- `HalvingRandomSearchCV`
- `DummyClassifier`
- `DecisionTreeClassifier`
- `RandomForestClassifier`

## Ejecución del proyecto

El proyecto fue desarrollado en **Google Colab** y utiliza Google Drive para acceder al dataset.

### Requisitos previos

1. Tener una cuenta de Google.
2. Tener acceso a Google Colab.
3. Disponer del archivo `Dataset_Envios.csv`.
4. Almacenar el dataset en una ubicación accesible desde Google Drive.

### Pasos para ejecutar

1. Abrir el [notebook desde GitHub](https://github.com/mahkzi/Projects-Machine-Learning/blob/main/Proyecto_Final_Data_ScienceII.ipynb).
2. Seleccionar la opción para abrirlo en Google Colab.
3. Conectar Google Drive cuando el notebook lo solicite.
4. Verificar la ubicación del archivo `Dataset_Envios.csv`.
5. Modificar la variable `ruta` en la celda de adquisición de datos para indicar la ubicación correspondiente al archivo CSV.
6. Ejecutar las celdas en orden para reproducir el procesamiento, análisis, entrenamiento y evaluación de los modelos.

### Configuración de la ruta del dataset

No es necesario replicar la estructura de carpetas utilizada durante el desarrollo original.

Cada usuario puede almacenar el archivo CSV en la ubicación que prefiera dentro de su Google Drive. Solamente debe actualizar la variable `ruta` para que apunte al archivo correspondiente.

Por ejemplo:

```python
# Ruta utilizada durante el desarrollo original
ruta = "/content/drive/MyDrive/DATA-SCIENCE/Data-Science-II/Dataset_Envios.csv"
```

Si el archivo se encuentra en otra carpeta:

```python
# Ejemplo de una ubicación alternativa
ruta = "/content/drive/MyDrive/MiCarpeta/Dataset_Envios.csv"
```

La ruta debe modificarse en la celda de adquisición de datos, sin necesidad de cambiar el resto del código.

## Consideraciones y limitaciones

- **Dataset sintético:** los datos no representan necesariamente el comportamiento de una operación logística real. Los resultados deben interpretarse dentro del contexto del dataset utilizado.
- **Generalización:** el rendimiento obtenido sobre estos datos no garantiza resultados equivalentes al aplicar el modelo en otros entornos o empresas.
- **Disponibilidad de información:** el modelo se limita a variables disponibles al momento del despacho, excluyendo información posterior que pueda generar *data leakage*.
- **Asociación y causalidad:** las relaciones estadísticas identificadas no implican necesariamente relaciones causales.
- **Reproducibilidad:** para ejecutar el proyecto es necesario disponer del dataset y configurar correctamente su ruta de acceso.

---

**Proyecto desarrollado en el marco de Data Science II.**
