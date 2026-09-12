import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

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
    """Entrena modelo de GradientBoosting."""
    train_features = datasets['X_train'].to_numpy()
    validation_features = datasets['X_val'].to_numpy()
    y_train = datasets['y_train'].to_numpy()
    y_val = datasets['y_val'].to_numpy()

    best_model = None
    best_configuration = None
    best_score = -1.0

    for n_estimators in [100, 150, 200]:
        for learning_rate in [0.02, 0.05, 0.1]:
            for max_depth in [1, 2, 3]:
                for min_samples_split in [2, 4, 8]:
                    candidate = GradientBoostingClassifier(
                        n_estimators=n_estimators,
                        learning_rate=learning_rate,
                        max_depth=max_depth,
                        min_samples_split=min_samples_split,
                        random_state=42,
                    )
                    candidate.fit(train_features, y_train)
                    probabilities = candidate.predict_proba(validation_features)[:, 1]
                    threshold = _find_best_threshold(y_val, probabilities)

                    validation_predictions = (probabilities >= threshold).astype(int)
                    validation_metrics = binary_metrics(y_val, validation_predictions)
                    score = _metric_score(validation_metrics)

                    if score > best_score:
                        best_score = score
                        best_model = candidate
                        best_configuration = {
                            'model_name': 'GradientBoosting',
                            'n_estimators': n_estimators,
                            'learning_rate': learning_rate,
                            'max_depth': max_depth,
                            'min_samples_split': min_samples_split,
                            'threshold': threshold,
                        }

    best_model.fit(train_features, y_train)
    return best_model, best_configuration
