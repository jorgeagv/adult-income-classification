# Adult Income Classification

Este proyecto implementa un modelo de regresión logística para predecir si una persona gana más o menos de 50.000 USD al año, utilizando el conjunto de datos Adult Census Income.

La solución está desarrollada de forma didáctica y modular, con separación clara entre:

- preparación y limpieza de datos
- análisis exploratorio
- entrenamiento del modelo
- evaluación de métricas
- visualización de resultados

El objetivo principal es construir un pipeline de clasificación binaria desde cero, aplicando gradiente descendiente y analizando métricas como precisión, recall, F1-score y matriz de confusión.

## Introducción

El problema de clasificación de ingresos se basa en predecir la variable objetivo:

- 0: income <= 50K
- 1: income > 50K

El conjunto de datos contiene características demográficas, laborales y socioeconómicas, y se usa para entrenar un modelo capaz de distinguir entre dos categorías.

Este repositorio está orientado a un enfoque académico y de aprendizaje, por lo que la lógica del modelo fue implementada manualmente para comprender mejor el funcionamiento de la regresión logística, la activación sigmoide y la función de costo.

## Objetivo del proyecto

- Entender el flujo completo de un problema de clasificación binaria
- Preparar los datos para entrenar un modelo
- Implementar la regresión logística
- Evaluar el rendimiento con métricas interpretables
- Visualizar los resultados de forma clara

## Estructura del repositorio

```text
adult-income-classification/
├── data/
│   └── adult.csv
├── src/
│   ├── eda.py
│   ├── main.py
│   ├── model.py
│   ├── preprocessing.py
│   └── sklearn_model.py
├── README.md
├── report.pdf
├── requirements.txt
└── .gitignore
```

### Descripción de archivos

- `data/adult.csv`: conjunto de datos original usado para entrenar y evaluar el modelo.
- `src/eda.py`: análisis exploratorio de datos, visualizaciones y revisión de distribución de variables.
- `src/preprocessing.py`: limpieza, división estratificada, codificación y normalización de variables.
- `src/model.py`: implementación del modelo de regresión logística y cálculo de métricas.
- `src/sklearn_model.py`: implementación del modelo de Gradient Boosting, entrenamiento y cálculo de métricas.
- `src/main.py`: flujo principal del proyecto, entrenamiento, evaluación e impresión de resultados.
- `README.md`: documentación resumida del proyecto y guía de uso.
- `report.pdf`: documento adicional con el análisis y conclusiones del proyecto.
- `requirements.txt`: dependencias del proyecto necesarias para ejecutar el código.

## Requisitos

Se recomienda usar Python 3.10 o superior.

Dependencias principales:

- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn

## Cómo correr el proyecto

### 1. Clonar o abrir el repositorio

```bash
git clone https://github.com/jorgeagv/adult-income-classification.git
cd adult-income-classification
```

### 2. Crear un entorno virtual

#### Linux/macOS

```bash
python -m venv .venv
source .venv/bin/activate
```

#### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Ejecutar el programa principal

```bash
cd src
python main.py
```

Esto ejecutará:

- carga del dataset
- preprocesamiento
- entrenamiento de los modelos
- impresión de métricas por conjunto
- visualización de las matrices de confusión
- gráfico del costo durante el entrenamiento

> Nota: el análisis exploratorio de datos (EDA) está comentado en el flujo principal. Si deseas ejecutarlo, debes quitar el comentario de la llamada correspondiente en `src/main.py` antes de correr el programa.

## Modelo implementado

El proyecto utiliza regresión logística binaria con gradiente descendiente.

El flujo del modelo es:

1. hipótesis lineal:
   - $z = X \cdot w + b$
2. activación sigmoide:
   - $\sigma(z) = \frac{1}{1 + e^{-z}}$
3. función de costo:
   - $J(w, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$
   - donde $\hat{y}_i = \sigma(z_i)$ y $y_i \in \{0,1\}$
4. actualización de parámetros con gradiente descendente:
   - $w := w - \alpha \frac{\partial J}{\partial w}$
   - $b := b - \alpha \frac{\partial J}{\partial b}$
   - donde $\alpha$ es la tasa de aprendizaje

En la práctica, los gradientes se calculan como:

- $\frac{\partial J}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}_i - y_i) \kern{5pt} x_i{}_j$
- $\frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m}(\hat{y}_i - y_i)$

Esto significa que cada peso y el bias se actualizan restando el gradiente multiplicado por la tasa de aprendizaje, reduciendo así el costo en cada iteración.

## Modelo con framework

Además de la implementación manual de regresión logística, el proyecto incluye una versión con framework basada en Gradient Boosting, que se usa como modelo final recomendado por su mejor equilibrio entre generalización y rendimiento en la clase positiva.

Esta parte del proyecto se mantiene como una implementación práctica y reproducible del flujo con librerías, complementando la lógica manual sin reemplazar el objetivo del código original.

## Métricas de evaluación

El modelo produce métricas clave para decidir su desempeño:

- Accuracy
- Precision
- Recall
- F1-score
- Matriz de confusión

Estas métricas se observan tanto para entrenamiento, validación y prueba, con una salida legible por consola y gráficos para cada conjunto.
## Notas

Este proyecto está pensado para fines educativos y de experimentación. La lógica fue construida de manera clara y explícita para facilitar la comprensión del proceso de aprendizaje supervisado.
