"""Discrete-time survival model for right-censored time-to-purchase data."""

from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class PurchaseHorizonPredictor:
    """Estimate purchase hazards and cumulative purchase probabilities.

    ``durations`` are elapsed days from a defined origin. For a censored
    account, its observed duration contributes only intervals known to have
    elapsed fully; a partially observed interval is not labeled as a negative.
    """

    def __init__(
        self,
        interval_ends: Sequence[int] = (7, 14, 30, 60, 90),
        random_state: int = 42,
        max_iter: int = 1000,
    ) -> None:
        ends = tuple(int(value) for value in interval_ends)
        if not ends or any(value <= 0 for value in ends) or tuple(sorted(set(ends))) != ends:
            raise ValueError("interval_ends must be strictly increasing positive day counts")
        self.interval_ends = ends
        self._starts = (0,) + ends[:-1]
        self._scaler = StandardScaler()
        self._model = LogisticRegression(random_state=random_state, max_iter=max_iter)
        self._feature_names = None

    def _features(self, rows: Sequence[Mapping[str, float]], fitting: bool = False) -> np.ndarray:
        if not rows:
            raise ValueError("at least one feature row is required")
        names = tuple(sorted(rows[0]))
        if not names or any(tuple(sorted(row)) != names for row in rows):
            raise ValueError("all feature rows must have the same non-empty feature names")
        matrix = np.asarray([[row[name] for name in names] for row in rows], dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError("features must contain only finite numbers")
        if fitting:
            self._feature_names = names
            return self._scaler.fit_transform(matrix)
        if self._feature_names is None:
            raise RuntimeError("purchase-horizon predictor has not been fitted")
        if names != self._feature_names:
            raise ValueError("feature names and ordering must match training data")
        return self._scaler.transform(matrix)

    def fit(
        self,
        features: Sequence[Mapping[str, float]],
        durations: Iterable[float],
        event_observed: Iterable[bool],
    ):
        durations = np.asarray(list(durations), dtype=float)
        event_observed = np.asarray(list(event_observed))
        if len(features) != len(durations) or len(durations) != len(event_observed):
            raise ValueError("features, durations, and event_observed must have equal lengths")
        if not np.isin(event_observed, [False, True, 0, 1]).all():
            raise ValueError("event_observed values must be boolean")
        event_observed = event_observed.astype(bool)
        if len(durations) == 0 or not np.isfinite(durations).all() or np.any(durations < 0):
            raise ValueError("durations must be a non-empty sequence of finite non-negative days")

        scaled_features = self._features(features, fitting=True)
        expanded_x = []
        expanded_y = []
        for row, duration, observed in zip(scaled_features, durations, event_observed):
            for index, (start, end) in enumerate(zip(self._starts, self.interval_ends)):
                if duration < start:
                    break
                interval_vector = np.zeros(len(self.interval_ends), dtype=float)
                interval_vector[index] = 1.0
                if observed and duration <= end:
                    expanded_x.append(np.concatenate((row, interval_vector)))
                    expanded_y.append(1)
                    break
                if duration >= end:
                    expanded_x.append(np.concatenate((row, interval_vector)))
                    expanded_y.append(0)
                    continue
                # Censoring inside an interval gives no known outcome for it.
                break

        if not expanded_y or len(set(expanded_y)) != 2:
            raise ValueError(
                "training data must produce both event and non-event interval rows; "
                "include observed purchases and adequate follow-up"
            )
        self._model.fit(np.asarray(expanded_x), np.asarray(expanded_y))
        return self

    def _hazards(self, features: Sequence[Mapping[str, float]]) -> np.ndarray:
        scaled = self._features(features)
        rows = []
        for feature_row in scaled:
            for index in range(len(self.interval_ends)):
                interval_vector = np.zeros(len(self.interval_ends), dtype=float)
                interval_vector[index] = 1.0
                rows.append(np.concatenate((feature_row, interval_vector)))
        probabilities = self._model.predict_proba(np.asarray(rows))
        positive_index = list(self._model.classes_).index(1)
        return probabilities[:, positive_index].reshape(len(features), len(self.interval_ends))

    def predict_hazards(self, features: Sequence[Mapping[str, float]]) -> np.ndarray:
        """Conditional purchase probability for each configured time interval."""
        return self._hazards(features)

    def predict_cumulative_probabilities(
        self, features: Sequence[Mapping[str, float]]
    ) -> Sequence[Dict[int, float]]:
        hazards = self._hazards(features)
        survival = np.cumprod(1.0 - hazards, axis=1)
        cumulative = 1.0 - survival
        return [
            {end: float(probability) for end, probability in zip(self.interval_ends, row)}
            for row in cumulative
        ]

    def predict(
        self, features: Sequence[Mapping[str, float]]
    ) -> Sequence[Dict[str, object]]:
        hazards = self._hazards(features)
        results = []
        for row in hazards:
            survival_before = 1.0
            interval_masses = []
            for hazard in row:
                interval_masses.append(survival_before * float(hazard))
                survival_before *= 1.0 - float(hazard)
            best_index = int(np.argmax(interval_masses))
            results.append({
                "hazards": {
                    end: float(hazard)
                    for end, hazard in zip(self.interval_ends, row)
                },
                "cumulative_probabilities": {
                    end: float(1.0 - survival)
                    for end, survival in zip(
                        self.interval_ends, np.cumprod(1.0 - row)
                    )
                },
                "most_likely_window": [
                    self._starts[best_index],
                    self.interval_ends[best_index],
                ],
                "window_probability_mass": float(interval_masses[best_index]),
                "probability_beyond_final_interval": float(survival_before),
            })
        return results

    def feature_contributions(self, features: Mapping[str, float]) -> Mapping[str, float]:
        """Return shared covariate contributions to interval log-hazards."""
        self._features([features])
        standardized = self._scaler.transform(
            np.asarray([[features[name] for name in self._feature_names]], dtype=float)
        )[0]
        coefficients = self._model.coef_[0][:len(self._feature_names)]
        return {
            name: float(coefficients[index] * standardized[index])
            for index, name in enumerate(self._feature_names)
        }
