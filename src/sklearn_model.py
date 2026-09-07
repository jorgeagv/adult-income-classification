import numpy as np
from sklearn.linear_model import LogisticRegression

from model import binary_metrics

def _metric_score(metrics):
    values = [
        metrics['accuracy'],
        metrics['precision'],
        metrics['recall'],
        metrics['f1_score'],
    ]
    return min(values) * np.mean(values)


def _find_best_threshold(y_true, probabilities):
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.arange(0.40, 0.61, 0.01):
        predictions = (probabilities >= threshold).astype(int)
        score = _metric_score(binary_metrics(y_true, predictions))
        if score > best_score:
            best_threshold = float(threshold)
            best_score = score
    return best_threshold


def train_sklearn_model(datasets):
    """Entrena y selecciona una regresion logistica con scikit-learn."""
    candidates = [
        (0.1, None),
        (1.0, None),
        (10.0, None),
        (0.1, {0: 1.0, 1: 1.25}),
        (1.0, {0: 1.0, 1: 1.25}),
        (10.0, {0: 1.0, 1: 1.25}),
    ]
    best_model = None
    best_configuration = None
    best_score = -1.0
    train_features = datasets['X_train'].to_numpy()
    validation_features = datasets['X_val'].to_numpy()
    target = datasets['y_train'].to_numpy()

    for c_value, class_weight in candidates:
        candidate = LogisticRegression(
            C=c_value,
            class_weight=class_weight,
            max_iter=1000,
            solver='lbfgs',
            random_state=42,
        )
        candidate.fit(train_features, target)
        probabilities = candidate.predict_proba(validation_features)[:, 1]
        threshold = _find_best_threshold(
            datasets['y_val'], probabilities
        )
        metrics = binary_metrics(
            datasets['y_val'],
            (probabilities >= threshold).astype(int),
        )
        score = _metric_score(metrics)
        if score > best_score:
            best_score = score
            best_model = candidate
            best_configuration = {
                'C': c_value,
                'class_weight': class_weight,
                'threshold': threshold,
            }

    return best_model, best_configuration
