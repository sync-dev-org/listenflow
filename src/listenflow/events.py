from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Literal, TypeAlias

from listenflow._metadata import MetadataRecord, _validate_metadata


@dataclass(frozen=True, slots=True)
class TranscriptEventBase:
    utterance_id: int
    ts_offset_s: float


@dataclass(frozen=True, slots=True)
class UtteranceStart(TranscriptEventBase):
    kind: ClassVar[Literal["utterance_start"]] = "utterance_start"


@dataclass(frozen=True, slots=True)
class Partial(TranscriptEventBase):
    text: str
    speaker: int | str | None = None
    kind: ClassVar[Literal["partial"]] = "partial"


@dataclass(frozen=True, slots=True)
class Final(TranscriptEventBase):
    """A committed result, optionally containing engine-defined metadata records.

    Text may be empty when metadata is present. Metadata is keyword-only and
    defaults to (), and participates in equality and hashing. Records contain
    built-in immutable values; invalid structures raise TypeError and nonfinite
    floats raise ValueError at construction.
    """

    text: str
    speaker: int | str | None = None
    metadata: tuple[MetadataRecord, ...] = field(default=(), kw_only=True)
    kind: ClassVar[Literal["final"]] = "final"

    def __post_init__(self) -> None:
        _validate_metadata(self.metadata)


@dataclass(frozen=True, slots=True)
class UtteranceEnd(TranscriptEventBase):
    kind: ClassVar[Literal["utterance_end"]] = "utterance_end"


TranscriptEvent: TypeAlias = UtteranceStart | Partial | Final | UtteranceEnd
