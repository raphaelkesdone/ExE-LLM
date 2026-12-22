"""Supervised binary model for purchase-intent probabilities."""

from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .probability_calibrator import ProbabilityCalibrator


class IntentPredictor:
    """Train a logistic intent model and optionally calibrate held-out scores."""

    def __init__(self, random_state: int = 42, max_iter: int = 1000) -> None:
        self._scaler = StandardScaler()
        self._model = LogisticRegression(random_state=random_state, max_iter=max_iter)
        self._calibrator: Optional[ProbabilityCalibrator] = None
        self._feature_names = None

    def _matrix(self, rows: Sequence[Mapping[str, float]], fitting: bool = False) -> np.ndarray:
        if not rows:
            raise ValueError("at least one feature row is required")
        names = tuple(sorted(rows[0]))
        if not names:
            raise ValueError("feature rows cannot be empty")
        if any(tuple(sorted(row)) != names for row in rows):
            raise ValueError("all feature rows must have the same feature names")
        matrix = np.asarray([[row[name] for name in names] for row in rows], dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError("features must contain only finite numbers")
        if fitting:
            self._feature_names = names
            return self._scaler.fit_transform(matrix)
        if self._feature_names is None:
            raise RuntimeError("intent predictor has not been fitted")
        if names != self._feature_names:
            raise ValueError("feature names and ordering must match training data")
        return self._scaler.transform(matrix)

    def fit(
        self,
        features: Sequence[Mapping[str, float]],
        outcomes: Iterable[int],
        calibration_features: Optional[Sequence[Mapping[str, float]]] = None,
        calibration_outcomes: Optional[Iterable[int]] = None,
    ):
        outcomes = np.asarray(list(outcomes))
        if len(features) != len(outcomes) or not np.isin(outcomes, [0, 1]).all():
            raise ValueError("features and binary outcomes must have equal lengths")
        outcomes = outcomes.astype(int)
        if len(np.unique(outcomes)) != 2:
            raise ValueError("intent training outcomes must contain both classes")
        matrix = self._matrix(features, fitting=True)
        self._model.fit(matrix, outcomes)

        if (calibration_features is None) != (calibration_outcomes is None):
            raise ValueError("calibration features and outcomes must be supplied together")
        if calibration_features is not None:
            raw_scores = self.predict_probability(calibration_features, calibrated=False)
            self._calibrator = ProbabilityCalibrator().fit(raw_scores, calibration_outcomes)
        return self

    def predict_probability(
        self, features: Sequence[Mapping[str, float]], calibrated: bool = True
    ) -> np.ndarray:
        matrix = self._matrix(features)
        probabilities = self._model.predict_proba(matrix)[:, 1]
        if calibrated and self._calibrator is not None:
            return self._calibrator.predict(probabilities)
        return probabilities

    def feature_contributions(self, features: Mapping[str, float]):
        """Return log-odds contributions relative to the training mean."""
        self._matrix([features])
        standardized = self._scaler.transform(
            np.asarray([[features[name] for name in self._feature_names]], dtype=float)
        )[0]
        contributions = self._model.coef_[0] * standardized
        return {
            name: float(contributions[index])
            for index, name in enumerate(self._feature_names)
        }
