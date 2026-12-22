"""Utilities for preserving model-scale feature contributions."""

from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple


@dataclass(frozen=True)
class FeatureContribution:
    feature_name: str
    value: float
    evidence_ids: Tuple[str, ...]


def linear_log_odds_attributions(
    contributions: Mapping[str, float],
    feature_evidence_ids: Mapping[str, Sequence[str]],
    limit: int = 5,
) -> Tuple[FeatureContribution, ...]:
    """Rank linear-model contributions and attach only observed evidence IDs.

    Values stay on the model's log-odds scale; they are not percentages and
    must not be added to or described as a probability.
    """
    if limit < 0:
        raise ValueError("limit must be non-negative")
    attributable = []
    for name, value in contributions.items():
        ids = tuple(feature_evidence_ids.get(name, ()))
        if ids:
            attributable.append(FeatureContribution(name, float(value), ids))
    attributable.sort(key=lambda item: (-abs(item.value), item.feature_name))
    return tuple(attributable[:limit])
