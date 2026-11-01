from __future__ import annotations

import math


type MetadataValue = str | int | float | bool | None | tuple[MetadataValue, ...]
type MetadataRecord = tuple[tuple[str, MetadataValue], ...]


def _validate_metadata(metadata: tuple[MetadataRecord, ...]) -> None:
    if type(metadata) is not tuple:
        raise TypeError("metadata must be a tuple of records")
    for record in metadata:
        if type(record) is not tuple:
            raise TypeError("each metadata record must be a tuple of key/value pairs")
        for pair in record:
            if type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str:
                raise TypeError("metadata pairs must be tuples of a str key and a value")
            _validate_metadata_value(pair[1])


def _validate_metadata_value(value: MetadataValue) -> None:
    if type(value) is tuple:
        for item in value:
            _validate_metadata_value(item)
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError("metadata float values must be finite")
    elif value is not None and type(value) not in (str, int, bool):
        raise TypeError("metadata values must be str, int, float, bool, None, or tuples of values")
