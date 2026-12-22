"""Normalized interaction records consumed by the sales-intelligence modules."""

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Mapping, Optional, Union

Timestamp = Union[str, int, float, date, datetime]


@dataclass(frozen=True)
class InteractionEvent:
    """A source event with a stable identifier and an explicit event category.

    Numeric timestamps are interpreted as days on a shared timeline. ISO date
    strings and ``datetime``-compatible ISO timestamps are also accepted.
    """

    event_id: str
    timestamp: Timestamp
    event_type: str
    text: str = ""
    source_id: Optional[Union[str, int]] = None
    target_id: Optional[Union[str, int]] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
