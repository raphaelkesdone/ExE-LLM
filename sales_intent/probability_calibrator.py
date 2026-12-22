"""Held-out probability calibration for binary intent scores."""

from typing import Iterable

import numpy as np
from sklearn.isotonic import IsotonicRegression


class ProbabilityCalibrator:
    """Calibrate validation-set probabilities with isotonic regression."""

    def __init__(self) -> None:
        self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._is_fitted = False

    def fit(self, probabilities: Iterable[float], outcomes: Iterable[int]):
        probabilities = np.asarray(list(probabilities), dtype=float)
        outcomes = np.asarray(list(outcomes))
        if probabilities.ndim != 1 or outcomes.ndim != 1 or len(probabilities) != len(outcomes):
            raise ValueError("probabilities and outcomes must be equally sized 1-D sequences")
        if len(probabilities) < 2:
            raise ValueError("at least two calibration observations are required")
        if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("calibration probabilities must be finite and between 0 and 1")
        if not np.isin(outcomes, [0, 1]).all() or len(np.unique(outcomes)) < 2:
            raise ValueError("calibration outcomes must contain both binary classes")
        outcomes = outcomes.astype(int)
        self._model.fit(probabilities, outcomes)
        self._is_fitted = True
        return self

    def predict(self, probabilities: Iterable[float]) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("calibrator has not been fitted")
        probabilities = np.asarray(list(probabilities), dtype=float)
        if probabilities.ndim != 1:
            raise ValueError("probabilities must be a 1-D sequence")
        if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("probabilities must be finite and between 0 and 1")
        return np.asarray(self._model.predict(probabilities), dtype=float)
