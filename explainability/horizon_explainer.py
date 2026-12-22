"""Evidence-linked explanations of discrete-time purchase-horizon estimates."""

from typing import Mapping, Sequence

from .evidence_extractor import EvidenceBundle
from .feature_attribution import linear_log_odds_attributions


class HorizonExplainer:
    """Explain a model-derived purchase window without asking an LLM to choose it."""

    def explain(
        self,
        prediction: Mapping[str, object],
        evidence: EvidenceBundle,
        contributions: Mapping[str, float],
        limit: int = 5,
    ):
        window = prediction.get("most_likely_window")
        if not isinstance(window, (tuple, list)) or len(window) != 2:
            raise ValueError("prediction must include a two-bound most_likely_window")

        factors = linear_log_odds_attributions(
            contributions, evidence.feature_evidence_ids, limit
        )
        statements = []
        for factor in factors:
            sign = "+" if factor.value >= 0 else ""
            statements.append({
                "feature": factor.feature_name,
                "contribution_log_hazard": factor.value,
                "evidence_ids": list(factor.evidence_ids),
                "text": (
                    f"{factor.feature_name.replace('_', ' ')} contributed "
                    f"{sign}{factor.value:.3f} to the interval log-hazard "
                    "relative to the training baseline."
                ),
            })

        return {
            "most_likely_window_days": [int(window[0]), int(window[1])],
            "window_probability_mass": float(prediction["window_probability_mass"]),
            "cumulative_probabilities": dict(prediction["cumulative_probabilities"]),
            "probability_beyond_final_interval": float(
                prediction["probability_beyond_final_interval"]
            ),
            "method": "discrete_time_survival",
            "statements": statements,
            "evidence": [
                {
                    "evidence_id": record.evidence_id,
                    "category": record.category,
                    "text": record.text,
                    "timestamp": record.timestamp,
                }
                for record in evidence.records
            ],
        }
