"""Fit a ridge predictor of the query F1 of each reporting prefix."""

import numpy as np

from .backbone import TOP_K

ALPHAS = ("intercept_only", 10.0, 1.0, 0.1, 0.01)


def prefix_f1(candidate_ids, gold_ids):
    """Compute the ten supervised utilities from the full observed event sets."""
    hits = np.stack([np.isin(row, gold) for row, gold in zip(candidate_ids, gold_ids)])
    counts = np.asarray([len(gold) for gold in gold_ids])
    return 2 * hits.cumsum(axis=1) / (counts[:, None] + np.arange(1, TOP_K + 1))


def _features(scores, expected_count):
    return np.column_stack((np.log(np.maximum(scores, 1e-30)), np.log1p(expected_count)))


class EventSelector:
    def __init__(self, center, scale, weights, intercept):
        self.center = center
        self.scale = scale
        self.weights = weights
        self.intercept = intercept

    @classmethod
    def _fit_ridge(cls, features, utilities, alpha):
        center = features.mean(axis=0)
        scale = features.std(axis=0)
        scale[scale < 1e-8] = 1.0
        inputs = (features - center) / scale
        intercept = utilities.mean(axis=0)
        weights = np.zeros((features.shape[1], utilities.shape[1]))
        if alpha != "intercept_only":
            covariance = inputs.T @ inputs / len(features)
            covariance += alpha * np.eye(features.shape[1])
            weights = np.linalg.solve(covariance, inputs.T @ (utilities - intercept) / len(features))
        return cls(center, scale, weights, intercept)

    def _predict_utilities(self, features):
        values = (features - self.center) / self.scale
        return np.clip(values @ self.weights + self.intercept, 0.0, 1.0)

    @classmethod
    def fit(cls, scores, expected_count, timestamps, utilities):
        """Tune on the next half of the first ten validation snapshots and refit on both halves."""
        dates = np.unique(timestamps)[:10]
        if len(dates) < 2:
            raise ValueError("Selector calibration requires at least two validation snapshots.")
        midpoint = len(dates) // 2
        initial = np.isin(timestamps, dates[:midpoint])
        selection = np.isin(timestamps, dates[midpoint:])
        refit = np.isin(timestamps, dates)
        features = _features(scores, expected_count)
        validation_utilities = utilities[selection]
        results = []
        for alpha in ALPHAS:
            model = cls._fit_ridge(features[initial], utilities[initial], alpha)
            chosen = model._predict_utilities(features[selection]).argmax(axis=1)
            results.append(validation_utilities[np.arange(len(chosen)), chosen].mean())
        # The candidate order resolves validation ties toward stronger regularization.
        return cls._fit_ridge(features[refit], utilities[refit], ALPHAS[int(np.argmax(results))])

    def sizes(self, scores, expected_count):
        """Choose a prefix of length 1 through 10 for each query."""
        return 1 + self._predict_utilities(_features(scores, expected_count)).argmax(axis=1)
