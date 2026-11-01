# Transcript event API

These names are available directly from `listenflow`. All events carry `utterance_id` and
`ts_offset_s`, an offset in seconds from the start of input audio. Text events also carry an
optional speaker label. Append final text to the committed transcript and use partial text for
provisional display according to the engine's declared partial mode.

## Final metadata

`Final.metadata` is a keyword-only `tuple[MetadataRecord, ...]` field with default `()`.
`MetadataValue` and `MetadataRecord` are public type aliases available from `listenflow`:

```python
from listenflow import Final, MetadataRecord, MetadataValue

details: MetadataValue = ("phrase", 2, None)
record: MetadataRecord = (("reason", "phrase"), ("details", details))
final = Final(1, 0.5, "", metadata=(record,))
```

`MetadataValue` is `str | int | float | bool | None | tuple[MetadataValue, ...]`; floats must be
finite. `MetadataRecord` is `tuple[tuple[str, MetadataValue], ...]`. Only built-in immutable values
are accepted. Record order and key/value pair order are preserved, including repeated keys.
The engine module defines keys, meanings, and units; the core passes records through unchanged.

Both `FinalObservation` and `Final` validate metadata at construction. Invalid structures, such as
dicts, lists, custom objects, or callable values, raise `TypeError`. NaN and infinities raise
`ValueError`, including inside nested tuples. Valid results support hashing and pickle round trips.
`Final` equality and hashing include metadata. Existing positional arguments and pattern matching
remain unchanged.

Empty text with metadata produces `Final(text="", metadata=...)`; neither text nor metadata
produces no final event. Metadata-only results have the ordinary utterance ID, source timestamp,
and optional speaker. They produce no empty `Partial` and do not commit earlier provisional text
when the utterance or input ends. Utterances skipped by `min_voiced_s` produce only the start/end
pair and create no metadata.

Both [`transcribe()` and `transcribe_utterance()`](transcription.md) include metadata-only finals.
Check `Final.text` to determine whether words were recognized. A final event count or a non-empty
collector result does not establish that text is present.

## Event reference

::: listenflow.events.TranscriptEvent

::: listenflow.events.UtteranceStart

::: listenflow.events.Partial

::: listenflow.events.Final

::: listenflow.events.UtteranceEnd
