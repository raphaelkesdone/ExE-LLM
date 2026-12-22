"""Extract leakage-safe behavioral features from timestamped interactions."""

from dataclasses import dataclass
from datetime import date, datetime, time, timezone
import math
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

from .events import InteractionEvent, Timestamp

_DAY_SECONDS = 24 * 60 * 60


@dataclass(frozen=True)
class TemporalFeatureSet:
    values: Mapping[str, float]
    feature_evidence_ids: Mapping[str, Tuple[str, ...]]


def _time_value(value: Union[Timestamp, date, datetime]) -> float:
    if isinstance(value, datetime):
        normalized = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
        return normalized.timestamp() / _DAY_SECONDS
    if isinstance(value, date):
        return datetime.combine(value, time.min, tzinfo=timezone.utc).timestamp() / _DAY_SECONDS
    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("timestamps must be finite")
        return numeric
    text = str(value).strip()
    try:
        numeric = float(text)
    except ValueError:
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            parsed = date.fromisoformat(text)
            return _time_value(parsed)
        return _time_value(parsed)
    if not math.isfinite(numeric):
        raise ValueError("timestamps must be finite")
    return numeric


def extract_temporal_features(
    events: Iterable[InteractionEvent],
    as_of: Union[Timestamp, date, datetime],
    epsilon: float = 1.0,
    graph_signals: Optional[Mapping[str, float]] = None,
    graph_evidence_ids: Optional[Mapping[str, Sequence[str]]] = None,
) -> TemporalFeatureSet:
    """Summarize only events observed on or before ``as_of``.

    Event categories are deliberately explicit; free text is not classified
    heuristically. Activity growth compares the latest 14 days with the prior
    14 days and uses ``epsilon`` to keep a zero-activity baseline finite.
    Optional graph signals must be computed from the caller's labeled graph
    context and identify the source event IDs supporting each signal.
    """
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be a positive finite number")

    cutoff = _time_value(as_of)
    graph_feature_names = {
        "structural_similarity_to_converted_accounts",
        "shared_converted_neighbors",
        "semantic_similarity_to_converted_accounts",
    }
    graph_signals = graph_signals or {}
    graph_evidence_ids = graph_evidence_ids or {}
    unknown_signals = set(graph_signals) - graph_feature_names
    unknown_evidence = set(graph_evidence_ids) - graph_feature_names
    if unknown_signals or unknown_evidence:
        raise ValueError(
            "unknown graph signal names: "
            + ", ".join(sorted(unknown_signals | unknown_evidence))
        )
    if set(graph_signals) - set(graph_evidence_ids):
        raise ValueError("each supplied graph signal must include supporting evidence IDs")
    if set(graph_evidence_ids) - set(graph_signals):
        raise ValueError("graph evidence IDs require a corresponding graph signal")
    normalized_graph_ids = {}
    for name, value in graph_signals.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"graph signal {name!r} must be finite")
        ids = graph_evidence_ids[name]
        if isinstance(ids, str):
            ids = (ids,)
        else:
            ids = tuple(ids)
        if not ids or any(not isinstance(evidence_id, str) or not evidence_id for evidence_id in ids):
            raise ValueError(f"graph signal {name!r} must cite at least one evidence ID")
        if len(set(ids)) != len(ids):
            raise ValueError(f"graph signal {name!r} contains duplicate evidence IDs")
        normalized_graph_ids[name] = ids
    graph_evidence_ids = normalized_graph_ids

    observed = []
    seen_ids = set()
    for event in events:
        if not isinstance(event.event_id, str) or not event.event_id:
            raise ValueError("each interaction must have a stable event_id")
        if not isinstance(event.event_type, str) or not event.event_type:
            raise ValueError("each interaction must have an explicit event_type")
        if event.event_id in seen_ids:
            raise ValueError("event_id values must be unique")
        seen_ids.add(event.event_id)
        timestamp = _time_value(event.timestamp)
        if timestamp <= cutoff:
            observed.append((timestamp, event))
    observed.sort(key=lambda item: (item[0], item[1].event_id))
    observed_ids = {event.event_id for _, event in observed}
    unavailable_graph_ids = {
        evidence_id
        for ids in graph_evidence_ids.values()
        for evidence_id in ids
        if evidence_id not in observed_ids
    }
    if unavailable_graph_ids:
        raise ValueError(
            "graph signals must cite observed event IDs: "
            + ", ".join(sorted(unavailable_graph_ids))
        )

    if not observed:
        values = {
            "days_since_first_interaction": 0.0,
            "days_since_last_interaction": 0.0,
            "interactions_last_14d": 0.0,
            "interactions_last_30d": 0.0,
            "pricing_visits_last_14d": 0.0,
            "demo_engagements_last_30d": 0.0,
            "webinars_attended_last_30d": 0.0,
            "sales_interactions_last_30d": 0.0,
            "activity_growth_14d": 0.0,
            "has_observed_interactions": 0.0,
        }
        values.update({name: 0.0 for name in graph_feature_names})
        values.update({name: float(value) for name, value in graph_signals.items()})
        feature_evidence = {name: () for name in values}
        feature_evidence.update({
            name: tuple(ids)
            for name, ids in graph_evidence_ids.items()
        })
        return TemporalFeatureSet(values, feature_evidence)

    first_time, _ = observed[0]
    last_time, _ = observed[-1]

    def in_window(timestamp: float, days: float) -> bool:
        return cutoff - days < timestamp <= cutoff

    def ids_for(predicate) -> Tuple[str, ...]:
        return tuple(event.event_id for timestamp, event in observed if predicate(timestamp, event))

    recent_14 = [item for item in observed if in_window(item[0], 14.0)]
    previous_14 = [
        item for item in observed
        if cutoff - 28.0 < item[0] <= cutoff - 14.0
    ]

    values: Dict[str, float] = {
        "days_since_first_interaction": max(0.0, cutoff - first_time),
        "days_since_last_interaction": max(0.0, cutoff - last_time),
        "interactions_last_14d": float(len(recent_14)),
        "interactions_last_30d": float(sum(in_window(ts, 30.0) for ts, _ in observed)),
        "pricing_visits_last_14d": float(sum(
            in_window(ts, 14.0) and event.event_type == "pricing_visit"
            for ts, event in observed
        )),
        "demo_engagements_last_30d": float(sum(
            in_window(ts, 30.0) and event.event_type == "demo_engagement"
            for ts, event in observed
        )),
        "webinars_attended_last_30d": float(sum(
            in_window(ts, 30.0) and event.event_type == "webinar_attendance"
            for ts, event in observed
        )),
        "sales_interactions_last_30d": float(sum(
            in_window(ts, 30.0) and event.event_type == "sales_interaction"
            for ts, event in observed
        )),
        "activity_growth_14d": (
            len(recent_14) - len(previous_14)
        ) / (len(previous_14) + epsilon),
        "has_observed_interactions": 1.0,
    }
    values.update({name: 0.0 for name in graph_feature_names})
    values.update({name: float(value) for name, value in graph_signals.items()})

    feature_evidence_ids = {
        "days_since_first_interaction": (observed[0][1].event_id,),
        "days_since_last_interaction": (observed[-1][1].event_id,),
        "interactions_last_14d": ids_for(lambda ts, _: in_window(ts, 14.0)),
        "interactions_last_30d": ids_for(lambda ts, _: in_window(ts, 30.0)),
        "pricing_visits_last_14d": ids_for(
            lambda ts, event: in_window(ts, 14.0) and event.event_type == "pricing_visit"
        ),
        "demo_engagements_last_30d": ids_for(
            lambda ts, event: in_window(ts, 30.0) and event.event_type == "demo_engagement"
        ),
        "webinars_attended_last_30d": ids_for(
            lambda ts, event: in_window(ts, 30.0) and event.event_type == "webinar_attendance"
        ),
        "sales_interactions_last_30d": ids_for(
            lambda ts, event: in_window(ts, 30.0) and event.event_type == "sales_interaction"
        ),
        "activity_growth_14d": ids_for(
            lambda ts, _: cutoff - 28.0 < ts <= cutoff
        ),
        "has_observed_interactions": tuple(event.event_id for _, event in observed),
    }
    feature_evidence_ids.update({name: () for name in graph_feature_names})
    feature_evidence_ids.update({
        name: tuple(ids)
        for name, ids in graph_evidence_ids.items()
    })
    return TemporalFeatureSet(values, feature_evidence_ids)
