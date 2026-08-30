import numpy as np


class LogisticRegressionGD:
    """Regresion logistica binaria entrenada con descenso de gradiente."""

    def __init__(self, learning_rate=0.05, epochs=15000, tolerance=1e-7):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.tolerance = tolerance
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def hypothesis(self, features):
        """Calcula la hipotesis lineal z = X @ w + b."""
        return np.dot(features, self.weights) + self.bias

    def sigmoid(self, z):
        """Aplica la funcion sigmoid para convertir logits en probabilidades."""
        return 1 / (1 + np.exp(-z))

    def cross_entropy(self, y_true, y_prob):
        """Calcula la funcion de costo de entropia cruzada binaria."""
        return -np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))

    def fit(self, features, target):
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        self.weights = np.zeros(features.shape[1])
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.epochs):
            logits = self.hypothesis(features)
            probabilities = self.sigmoid(logits)
            errors = probabilities - target

            weight_gradient = np.dot(features.T, errors) / len(target)
            bias_gradient = np.mean(errors)
            self.weights -= self.learning_rate * weight_gradient
            self.bias -= self.learning_rate * bias_gradient

            current_loss = self.cross_entropy(target, probabilities)
            self.loss_history.append(current_loss)

            if len(self.loss_history) > 1 and abs(self.loss_history[-2] - current_loss) < self.tolerance:
                break
        return self

    def predict(self, features, threshold=0.5):
        """Devuelve la clase predicha para cada muestra."""
        features = np.asarray(features, dtype=float)
        probabilities = self.sigmoid(self.hypothesis(features))
        return (probabilities >= threshold).astype(int)


def binary_metrics(y_true, y_pred):
    """Calcula metricas binarias."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    confusion_matrix = np.zeros((2, 2), dtype=int)
    for real_class, predicted_class in zip(y_true, y_pred):
        confusion_matrix[real_class, predicted_class] += 1

    true_negative = confusion_matrix[0, 0]
    false_positive = confusion_matrix[0, 1]
    false_negative = confusion_matrix[1, 0]
    true_positive = confusion_matrix[1, 1]
    accuracy = (true_positive + true_negative) / len(y_true)
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1_score = 2 * precision * recall / max(precision + recall, 1e-15)
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'confusion_matrix': confusion_matrix,
    }
