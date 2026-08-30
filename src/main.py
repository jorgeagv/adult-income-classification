from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from eda import run_eda
from model import LogisticRegressionGD, binary_metrics
from preprocessing import preprocess_data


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

    print("\nEntrenando modelo...")

    model = LogisticRegressionGD(learning_rate=0.05, epochs=15000, tolerance=1e-7)
    model.fit(datasets['X_train'].to_numpy(), datasets['y_train'].to_numpy())

    print(f"\n{'=' * 72}")
    print(f"{'Resultados del Entrenamiento':^72}")
    print(f"{'=' * 72}")
    print(f"Iteraciones ejecutadas: {len(model.loss_history)}")
    print(f"Costo inicial: {model.loss_history[0]:.6f}")
    print(f"Costo final: {model.loss_history[-1]:.6f}")

    train_metrics = binary_metrics(
        datasets['y_train'], model.predict(datasets['X_train'].to_numpy())
    )
    validation_metrics = binary_metrics(
        datasets['y_val'], model.predict(datasets['X_val'].to_numpy())
    )
    test_metrics = binary_metrics(
        datasets['y_test'], model.predict(datasets['X_test'].to_numpy())
    )

    print_metrics_summary('Métricas de entrenamiento', train_metrics)
    print_metrics_summary('Métricas de validación', validation_metrics)
    print_metrics_summary('Métricas de prueba', test_metrics)

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle('Adult Census Income - Regresión Logística', fontsize=16, y=1.02)

    axes[0, 0].plot(model.loss_history, color='navy', linewidth=2)
    axes[0, 0].set_title('Costo durante el entrenamiento')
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
