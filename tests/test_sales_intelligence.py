import unittest
from datetime import datetime, timedelta, timezone

from explainability import EvidenceExtractor, HorizonExplainer, PredictionExplainer
from sales_intent import (
    InteractionEvent,
    IntentPredictor,
    PurchaseHorizonPredictor,
    extract_temporal_features,
)


class TemporalFeatureTests(unittest.TestCase):
    def test_features_use_only_observed_events_and_keep_evidence_ids(self):
        as_of = datetime(2026, 12, 22, tzinfo=timezone.utc)
        events = [
            InteractionEvent(
                "pricing-1", as_of - timedelta(days=2), "pricing_visit", "Pricing page"
            ),
            InteractionEvent(
                "webinar-1", as_of - timedelta(days=9), "webinar_attendance", "Product webinar"
            ),
            InteractionEvent(
                "future-1", as_of + timedelta(days=1), "sales_interaction", "Future call"
            ),
        ]

        features = extract_temporal_features(events, as_of)

        self.assertEqual(features.values["pricing_visits_last_14d"], 1)
        self.assertEqual(features.values["webinars_attended_last_30d"], 1)
        self.assertEqual(features.values["sales_interactions_last_30d"], 0)
        self.assertNotIn("future-1", features.feature_evidence_ids["interactions_last_30d"])
        self.assertEqual(features.feature_evidence_ids["pricing_visits_last_14d"], ("pricing-1",))

    def test_unknown_event_types_count_as_activity_not_as_sales_signals(self):
        features = extract_temporal_features(
            [InteractionEvent("e1", 10, "unknown", "Unclassified")], 10
        )
        self.assertEqual(features.values["interactions_last_14d"], 1)
        self.assertEqual(features.values["sales_interactions_last_30d"], 0)
        self.assertEqual(features.values["has_observed_interactions"], 1)

    def test_graph_features_require_observed_supporting_events(self):
        event = InteractionEvent("edge-17", 10, "relationship", "Account-to-product edge")
        features = extract_temporal_features(
            [event],
            10,
            graph_signals={"shared_converted_neighbors": 3},
            graph_evidence_ids={"shared_converted_neighbors": ["edge-17"]},
        )
        self.assertEqual(features.values["shared_converted_neighbors"], 3)
        bundle = EvidenceExtractor().extract([event], features)
        self.assertEqual(bundle.feature_evidence_ids["shared_converted_neighbors"], ("edge-17",))
        with self.assertRaisesRegex(ValueError, "observed event IDs"):
            extract_temporal_features(
                [event],
                10,
                graph_signals={"shared_converted_neighbors": 3},
                graph_evidence_ids={"shared_converted_neighbors": ["missing-edge"]},
            )


class ModelTests(unittest.TestCase):
    def test_intent_model_and_grounded_explanation(self):
        rows = [
            {"pricing_visits_last_14d": 0.0, "sales_interactions_last_30d": 0.0},
            {"pricing_visits_last_14d": 1.0, "sales_interactions_last_30d": 0.0},
            {"pricing_visits_last_14d": 2.0, "sales_interactions_last_30d": 1.0},
            {"pricing_visits_last_14d": 3.0, "sales_interactions_last_30d": 2.0},
            {"pricing_visits_last_14d": 0.0, "sales_interactions_last_30d": 1.0},
            {"pricing_visits_last_14d": 1.0, "sales_interactions_last_30d": 2.0},
        ]
        model = IntentPredictor().fit(rows, [0, 0, 1, 1, 0, 1])
        probabilities = model.predict_probability([rows[-1]])
        self.assertGreaterEqual(probabilities[0], 0)
        self.assertLessEqual(probabilities[0], 1)
        calibrated = IntentPredictor().fit(
            rows,
            [0, 0, 1, 1, 0, 1],
            calibration_features=rows[:4],
            calibration_outcomes=[0, 0, 1, 1],
        ).predict_probability([rows[-1]])
        self.assertGreaterEqual(calibrated[0], 0)
        self.assertLessEqual(calibrated[0], 1)

        event = InteractionEvent("pricing-event", 100, "pricing_visit", "Viewed pricing")
        feature_set = extract_temporal_features([event], 100)
        bundle = EvidenceExtractor().extract([event], feature_set)
        explanation = PredictionExplainer().explain(
            bundle, model.feature_contributions(rows[-1])
        )
        self.assertTrue(explanation["statements"])
        self.assertTrue(all(
            statement["evidence_ids"]
            for statement in explanation["statements"]
        ))
        self.assertEqual(explanation["contribution_scale"], "log_odds_relative_to_training_mean")

    def test_censored_partial_interval_is_not_labeled_as_a_negative(self):
        model = PurchaseHorizonPredictor(interval_ends=(7, 14))
        with self.assertRaisesRegex(ValueError, "both event and non-event"):
            model.fit(
                [{"activity": 1.0}, {"activity": 0.0}],
                durations=[5, 2],
                event_observed=[True, False],
            )

    def test_horizon_probabilities_are_monotonic_and_window_is_model_derived(self):
        rows = [
            {"activity": float(index % 4), "sales": float(index // 2)}
            for index in range(12)
        ]
        durations = [2, 4, 6, 9, 12, 18, 24, 35, 45, 70, 95, 120]
        observed = [True, False, True, True, False, True, False, True, False, True, True, False]
        model = PurchaseHorizonPredictor().fit(rows, durations, observed)
        prediction = model.predict([rows[3]])[0]
        cumulative = list(prediction["cumulative_probabilities"].values())
        expected_cumulative = []
        survival = 1.0
        for hazard in prediction["hazards"].values():
            survival *= 1.0 - hazard
            expected_cumulative.append(1.0 - survival)

        self.assertEqual(cumulative, sorted(cumulative))
        for actual, expected in zip(cumulative, expected_cumulative):
            self.assertAlmostEqual(actual, expected)
        lower, upper = prediction["most_likely_window"]
        self.assertIn(upper, model.interval_ends)
        self.assertLess(lower, upper)
        event = InteractionEvent("event-1", 100, "sales_interaction", "Sales call")
        feature_set = extract_temporal_features([event], 100)
        evidence = EvidenceExtractor().extract([event], feature_set)
        result = HorizonExplainer().explain(
            prediction, evidence, model.feature_contributions(rows[3])
        )
        self.assertEqual(result["most_likely_window_days"], [lower, upper])


if __name__ == "__main__":
    unittest.main()
