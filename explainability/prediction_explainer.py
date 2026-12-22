"""Deterministic, evidence-cited explanations for purchase-intent scores."""

from typing import Mapping

from .evidence_extractor import EvidenceBundle
from .feature_attribution import linear_log_odds_attributions

_FEATURE_LABELS = {
    "days_since_first_interaction": "Account interaction history",
    "days_since_last_interaction": "Recency of the latest interaction",
    "interactions_last_14d": "Interactions in the last 14 days",
    "interactions_last_30d": "Interactions in the last 30 days",
    "pricing_visits_last_14d": "Pricing-page visits in the last 14 days",
    "demo_engagements_last_30d": "Demo engagement in the last 30 days",
    "webinars_attended_last_30d": "Webinar attendance in the last 30 days",
    "sales_interactions_last_30d": "Sales interactions in the last 30 days",
    "activity_growth_14d": "Change in activity over the last 14 days",
    "has_observed_interactions": "Observed interaction history",
    "structural_similarity_to_converted_accounts": (
        "Structural similarity to converted accounts"
    ),
    "shared_converted_neighbors": "Shared graph neighbors with converted accounts",
    "semantic_similarity_to_converted_accounts": (
        "Semantic similarity to converted accounts"
    ),
}


class PredictionExplainer:
    """Turn measured linear contributions into factual, clickable statements."""

    def explain(
        self,
        evidence: EvidenceBundle,
        contributions: Mapping[str, float],
        limit: int = 5,
    ):
        items = linear_log_odds_attributions(
            contributions, evidence.feature_evidence_ids, limit
        )
        statements = []
        for item in items:
            label = _FEATURE_LABELS.get(
                item.feature_name, item.feature_name.replace("_", " ")
            )
            sign = "+" if item.value >= 0 else ""
            statements.append({
                "feature": item.feature_name,
                "contribution_log_odds": item.value,
                "evidence_ids": list(item.evidence_ids),
                "text": (
                    f"{label} contributed {sign}{item.value:.3f} log-odds "
                    "relative to the training baseline."
                ),
            })
        return {
            "method": "linear_model_contributions",
            "contribution_scale": "log_odds_relative_to_training_mean",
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
