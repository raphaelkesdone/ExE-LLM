"""Build auditable evidence records from observed graph/CRM interactions."""

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Tuple

from sales_intent.events import InteractionEvent
from sales_intent.temporal_feature_extractor import TemporalFeatureSet


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    category: str
    text: str
    timestamp: str
    feature_names: Tuple[str, ...]


@dataclass(frozen=True)
class EvidenceBundle:
    records: Tuple[Evidence, ...]
    feature_evidence_ids: Mapping[str, Tuple[str, ...]]

    def by_id(self) -> Dict[str, Evidence]:
        return {record.evidence_id: record for record in self.records}


class EvidenceExtractor:
    """Keep only source events referenced by the temporal feature extraction."""

    def extract(
        self,
        events: Iterable[InteractionEvent],
        feature_set: TemporalFeatureSet,
    ) -> EvidenceBundle:
        feature_ids = {
            name: tuple(ids)
            for name, ids in feature_set.feature_evidence_ids.items()
        }
        event_features: Dict[str, list] = {}
        for feature_name, evidence_ids in feature_ids.items():
            for evidence_id in evidence_ids:
                event_features.setdefault(evidence_id, []).append(feature_name)

        events_by_id = {}
        for event in events:
            if event.event_id in events_by_id:
                raise ValueError("event_id values must be unique")
            events_by_id[event.event_id] = event

        missing_ids = set(event_features) - set(events_by_id)
        if missing_ids:
            raise ValueError(
                "feature evidence references unknown event IDs: "
                + ", ".join(sorted(missing_ids))
            )

        records = []
        for evidence_id in sorted(event_features):
            event = events_by_id[evidence_id]
            detail = event.text.strip() or f"{event.event_type} interaction"
            records.append(Evidence(
                evidence_id=evidence_id,
                category=event.event_type,
                text=detail,
                timestamp=str(event.timestamp),
                feature_names=tuple(sorted(event_features[evidence_id])),
            ))
        return EvidenceBundle(tuple(records), feature_ids)
