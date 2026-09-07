from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda import run_eda
from model import LogisticRegressionGD, binary_metrics
from preprocessing import preprocess_data
from sklearn_model import train_sklearn_model


def print_metrics_summary(title, metrics):
    print(f"\n{'=' * 72}")
    print(f"{title:^72}")
    print(f"{'=' * 72}")
    print(f"Accuracy : {metrics['accuracy']:.4%}")
    print(f"Precision: {metrics['precision']:.4%}")
    print(f"Recall   : {metrics['recall']:.4%}")
    print(f"F1 Score : {metrics['f1_score']:.4%}")
    print("\nMatriz de confusión:")
    print(
        pd.DataFrame(
            metrics['confusion_matrix'],
            index=['Real <=50K', 'Real >50K'],
            columns=['Pred <=50K', 'Pred >50K'],
        ).to_string(index=True)
    )


def plot_confusion_matrix(ax, metrics, title):
    matrix = metrics['confusion_matrix']
    ax.imshow(matrix, cmap='Blues')
    ax.set_title(title)
    ax.set_xlabel('Predicción')
    ax.set_ylabel('Real')
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['<=50K', '>50K'])
    ax.set_yticklabels(['<=50K', '>50K'])

    for i in range(2):
        for j in range(2):
            value = matrix[i, j]
            text_color = 'white' if value > matrix.max() / 2 else 'black'
            ax.text(j, i, str(value), ha='center', va='center', color=text_color, fontsize=12)


def metric_score(metrics):
    """Evalúa el balance entre las métricas principales."""
    values = [
        metrics['accuracy'],
        metrics['precision'],
        metrics['recall'],
        metrics['f1_score'],
    ]

    return min(values) * np.mean(values)


def find_best_threshold(y_true, probabilities):
    """Selecciona el umbral con mejor balance de precision, recall y F1."""
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.arange(0.40, 0.61, 0.01):
        predictions = (probabilities >= threshold).astype(int)
        metrics = binary_metrics(y_true, predictions)
        score = metric_score(metrics)
        if score > best_score:
            best_threshold = float(threshold)
            best_score = score
    return best_threshold


def find_best_hyperparameters(datasets):
    """Busca learning rate y L2 con una configuracion rapida."""
    search_epochs = 10000
    learning_rates = [0.05, 0.1]
    l2_strengths = [0.0, 0.001]
    class_weights = [None, 'balanced', {0: 1.0, 1: 1.25}]
    best_configuration = None
    best_score = -1.0
    train_features = datasets['X_train'].to_numpy()
    validation_features = datasets['X_val'].to_numpy()
    target = datasets['y_train'].to_numpy()

    for learning_rate in learning_rates:
        for l2_strength in l2_strengths:
            for class_weight in class_weights:
                candidate = LogisticRegressionGD(
                    learning_rate=learning_rate,
                    epochs=search_epochs,
                    tolerance=1e-5,
                    l2_strength=l2_strength,
                    class_weight=class_weight,
                )
                candidate.fit(train_features, target)
                probabilities = candidate.sigmoid(
                    candidate.hypothesis(validation_features)
                )
                threshold = find_best_threshold(
                    datasets['y_val'], probabilities
                )
                metrics = binary_metrics(
                    datasets['y_val'],
                    (probabilities >= threshold).astype(int),
                )
                score = metric_score(metrics)
                if score > best_score:
                    best_score = score
                    best_configuration = {
                        'learning_rate': learning_rate,
                        'l2_strength': l2_strength,
                        'class_weight': class_weight,
                        'epochs': 20000,
                        'threshold': threshold,
                        'score': score,
                    }

    return best_configuration


def main():
    print("=" * 40)
    print("Adult Census Income")
    print("Regresión Logística")
    print("=" * 40)

    print("Cargando conjunto de datos...")
    data_path = Path(__file__).resolve().parent / '../data/adult.csv'
    df = pd.read_csv(data_path)
    print(f"Registros: {len(df)}")
    print(f"Caracteristicas: {df.shape[1]}")

    # print("\nEjecutando análisis exploratorio de datos (EDA)...")
    # run_eda(df)

    print("\nPreprocesamiento...")
    datasets = preprocess_data(df)
    print(f"Muestras de entrenamiento: {len(datasets['X_train'])}")
    print(f"Muestras de validación: {len(datasets['X_val'])}")
    print(f"Muestras de prueba: {len(datasets['X_test'])}")
    print(f"Características después del preprocesamiento: {datasets['X_train'].shape[1]}")

    print("\nAjustando hiperparametros...")
    configuration = find_best_hyperparameters(datasets)
    print(
        "Mejor configuracion: "
        f"learning_rate={configuration['learning_rate']}, "
        f"l2_strength={configuration['l2_strength']}, "
        f"class_weight={configuration['class_weight']}, "
        f"epochs={configuration['epochs']}"
    )

    print("\nEntrenando modelo...")
    model = LogisticRegressionGD(
        learning_rate=configuration['learning_rate'],
        l2_strength=configuration['l2_strength'],
        class_weight=configuration['class_weight'],
        epochs=configuration['epochs'],
        tolerance=1e-7,
    )
    model.fit(datasets['X_train'].to_numpy(), datasets['y_train'].to_numpy())

    train_features = datasets['X_train'].to_numpy()
    validation_features = datasets['X_val'].to_numpy()
    test_features = datasets['X_test'].to_numpy()
    validation_probabilities = model.sigmoid(
        model.hypothesis(validation_features)
    )
    threshold = find_best_threshold(
        datasets['y_val'], validation_probabilities
    )
    print(f"Umbral seleccionado en validacion: {threshold:.2f}")

    print(f"\n{'=' * 72}")
    print(f"{'Resultados del Entrenamiento':^72}")
    print(f"{'=' * 72}")
    print(f"Iteraciones ejecutadas: {len(model.loss_history)}")
    print(f"Costo inicial: {model.loss_history[0]:.6f}")
    print(f"Costo final: {model.loss_history[-1]:.6f}")

    train_metrics = binary_metrics(
        datasets['y_train'], model.predict(train_features, threshold)
    )
    validation_metrics = binary_metrics(
        datasets['y_val'], model.predict(validation_features, threshold)
    )
    test_metrics = binary_metrics(
        datasets['y_test'], model.predict(test_features, threshold)
    )

    print_metrics_summary('Métricas de entrenamiento', train_metrics)
    print_metrics_summary('Métricas de validación', validation_metrics)
    print_metrics_summary('Métricas de prueba', test_metrics)

    print("\nImplementacion con Framework")
    print("Ajustando hiperparametros del framework...")
    sklearn_model, sklearn_configuration = train_sklearn_model(datasets)
    print("Entrenamiento del modelo framework completado.")
    sklearn_threshold = sklearn_configuration['threshold']
    sklearn_train_metrics = binary_metrics(
        datasets['y_train'],
        (sklearn_model.predict_proba(train_features)[:, 1] >= sklearn_threshold).astype(int),
    )
    sklearn_validation_metrics = binary_metrics(
        datasets['y_val'],
        (sklearn_model.predict_proba(validation_features)[:, 1] >= sklearn_threshold).astype(int),
    )
    sklearn_test_metrics = binary_metrics(
        datasets['y_test'],
        (sklearn_model.predict_proba(test_features)[:, 1] >= sklearn_threshold).astype(int),
    )
    print(
        "Configuracion del framework: "
        f"C={sklearn_configuration['C']}, "
        f"class_weight={sklearn_configuration['class_weight']}, "
        f"umbral={sklearn_threshold:.2f}"
    )
    print_metrics_summary('Framework - Métricas de Entrenamiento', sklearn_train_metrics)
    print_metrics_summary('Framework - Métricas de Validación', sklearn_validation_metrics)
    print_metrics_summary('Framework - Métricas de Prueba', sklearn_test_metrics)

    framework_fig, framework_axes = plt.subplots(1, 3, figsize=(15, 5))
    framework_fig.suptitle(
        'Implementacion con Framework - Matrices de Confusion',
        fontsize=16,
    )
    plot_confusion_matrix(
        framework_axes[0], sklearn_train_metrics, 'Entrenamiento'
    )
    plot_confusion_matrix(
        framework_axes[1], sklearn_validation_metrics, 'Validacion'
    )
    plot_confusion_matrix(
        framework_axes[2], sklearn_test_metrics, 'Prueba'
    )
    framework_fig.tight_layout()

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle(
        'Implementacion Manual - Regresion Logistica',
        fontsize=16,
        y=1.02,
    )

    axes[0, 0].plot(model.loss_history, color='navy', linewidth=2)
    axes[0, 0].set_title('Evolucion del costo durante el entrenamiento')
    axes[0, 0].set_xlabel('Iteración')
    axes[0, 0].set_ylabel('Costo')
    axes[0, 0].grid(alpha=0.2)

    plot_confusion_matrix(axes[0, 1], train_metrics, 'Entrenamiento')
    plot_confusion_matrix(axes[1, 0], validation_metrics, 'Validación')
    plot_confusion_matrix(axes[1, 1], test_metrics, 'Prueba')

    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
