# listenflow

Convert a stream of clean, 16 kHz mono PCM audio into asynchronous transcript events. `listenflow`
provides engine-neutral contracts, shared utterance boundaries, and health snapshots for speech
recognition engines.

The core package has no runtime dependencies and does not include a speech recognition model.
Engine modules are separate distributions and will be published individually as the needed modules
become ready. To transcribe audio, supply an engine that implements `STTEngineBase`.

The application supplies audio capture, audio cleanup, network transport, a persistent server, and
process supervision. It also decides readiness and recovery policy, and owns speech synthesis,
dialogue control, and LLM calls.

## Install

Requires Python 3.12 or 3.13. Licensed under
[MIT](https://github.com/sync-dev-org/listenflow/blob/main/LICENSE).

```console
pip install listenflow
```

## Use an engine

An engine exposes `capabilities`, loads and trials its model with `prepare()`, accepts an
`AsyncIterator[bytes]` through `stream()`, and reports progress through `health()`. Use `async with`
to prepare it on entry and release its resources on exit. Use one engine instance on one event loop.

```python
from collections.abc import AsyncIterator

from listenflow import Final, STTEngineBase


async def recognize_stream(engine: STTEngineBase, pcm_chunks: AsyncIterator[bytes]) -> None:
    async with engine:
        async for event in engine.stream(pcm_chunks):
            if isinstance(event, Final):
                print(event.utterance_id, event.ts_offset_s, event.text)

    snapshot = engine.health()
    print(snapshot.processed_pcm_chunks, snapshot.emitted_events)
```

Pass an engine instance and an audio source to `recognize_stream`. The core installation supplies the
contract; the engine supplies recognition. For the shared PCM helpers, select
`EngineInputFormat.PCM_S16LE` for signed 16-bit little-endian samples or `EngineInputFormat.PCM_F32`
for little-endian float32 samples. Both use 16 kHz mono audio, and each chunk must contain whole
samples. Match the audio representation to the engine's declared input format.

### Complete PCM input

For audio already held as `bytes`, use `transcribe(engine, pcm)` to collect the engine's `Final`
events in a `list[Final]`, in utterance order:

```python
from listenflow import Final, STTEngineBase, transcribe


async def recognize_pcm(engine: STTEngineBase, pcm: bytes) -> list[Final]:
    async with engine:
        return await transcribe(engine, pcm)
```

The caller prepares and closes the engine; `transcribe()` only consumes its `stream()`.
Supply complete PCM matching the engine's input format. The function preserves each final event's
utterance ID, timestamp, text, speaker label, and metadata, excludes other event types, and includes
metadata-only results with empty `text`. It returns `[]` when no `Final` is emitted. Stream errors
propagate unchanged. The application reads audio files and converts formats before calling the
function.

See the [complete PCM transcription API](https://sync-dev-org.github.io/listenflow/api/transcription/).

### One caller-selected utterance

Use `transcribe_utterance(engine, pcm)` when the application has selected the audio range of one
utterance, including any pauses within it:

```python
from listenflow import Final, STTEngineBase, transcribe_utterance


async def recognize_utterance(engine: STTEngineBase, pcm: bytes) -> list[Final]:
    async with engine:
        return await transcribe_utterance(engine, pcm)
```

The engine must declare `engine.capabilities.single_utterance == True`. The function requests
`engine.stream(pcm_chunks, segmentation=Segmentation.SINGLE)` and collects its final events.
`Segmentation` is available from `listenflow`; `AUTO` is the default for ordinary `stream()` calls.
SINGLE retains all supplied audio through end of input and decodes it once, regardless of chunk
boundaries or internal silence. Voice detection and `min_voiced_s` do not filter this input.
Empty PCM is not decoded and returns `[]`. Audio with neither final text nor metadata returns `[]`;
metadata-only `Final` events are included even when their `text` is empty.
Offsets and utterance IDs start from this call's input, and earlier final events remain unchanged.

The application owns the retained audio and chooses which contiguous range to submit again when
speech continues. The caller prepares and closes the engine. Unsupported SINGLE requests raise
`ConfigurationError` before recognition; overlapping recognition raises `EngineStateError`
without disturbing the active stream. `transcribe()` continues to use the engine's default
segmentation.

### Synchronous callers

Use the core's three helpers to call an engine from synchronous code:

- `run_sync()` runs an awaitable on the library's shared background event loop and waits for its result.
- `iterate_sync()` converts an asynchronous iterable into a synchronous iterator.
- `iterate_async()` converts a synchronous iterable into an asynchronous iterator, reading the input in worker threads.

Operations passed through `run_sync()` and `iterate_sync()` use the same background event loop,
so the following preparation, recognition, and closure keep the engine on one event loop:

```python
from collections.abc import Iterable
from contextlib import closing

from listenflow import Final, STTEngineBase, iterate_async, iterate_sync, run_sync


def transcribe_sync(engine: STTEngineBase, pcm_chunks: Iterable[bytes]) -> None:
    try:
        run_sync(engine.prepare())
        with closing(iterate_sync(engine.stream(iterate_async(pcm_chunks)))) as events:
            for event in events:
                if isinstance(event, Final):
                    print(event.utterance_id, event.ts_offset_s, event.text)
    finally:
        run_sync(engine.aclose())
```

The helpers support callers in multiple threads and inside an already running event loop.
Calling `run_sync()` or `iterate_sync()` from the shared background event loop thread raises
`EngineStateError`; use `await` or `async for` there instead.
Keep all asynchronous operations on a given engine on the same event loop. If a synchronous
caller is interrupted while waiting in `run_sync()` or `iterate_sync()`, the helper cancels the
background operation and waits for its cleanup before propagating the interruption. Closing an
`iterate_sync()` iterator also waits for asynchronous cleanup; `contextlib.closing` ensures this
happens when the loop stops early or its body raises an exception.

See the [synchronous helper API](https://sync-dev-org.github.io/listenflow/api/sync/).
For complete PCM input, use `run_sync(transcribe(engine, pcm))` between
`run_sync(engine.prepare())` and `run_sync(engine.aclose())` on the same background event loop.

## Transcript events

Every event has an `utterance_id`, a `ts_offset_s` measured in seconds from the start of the input
audio, and a `kind`.

| Event | Kind | Meaning |
| --- | --- | --- |
| `UtteranceStart` | `utterance_start` | An utterance has started. |
| `Partial` | `partial` | Provisional text, with an optional speaker label. |
| `Final` | `final` | A committed result, with optional speaker and metadata records; text may be empty. |
| `UtteranceEnd` | `utterance_end` | The utterance has ended. |

Use `Partial` for a provisional display according to the engine's `partial_mode`. Append `Final`
events to the committed transcript; committed text is not revised. An utterance can contain more
than one `Final` event. `TranscriptEvent` is the union of the four event types.

### Records attached to final results

`FinalObservation` and `Final` have a keyword-only `metadata: tuple[MetadataRecord, ...]` field,
defaulting to `()`. The types are exported from `listenflow`:

- `MetadataValue`: `str`, `int`, finite `float`, `bool`, `None`, or a tuple of these values, including nested tuples.
- `MetadataRecord`: `tuple[tuple[str, MetadataValue], ...]`, an ordered sequence of key/value pairs.

For example, an engine can report a decision without returning text:

```python
from listenflow import FinalObservation, MetadataRecord

record: MetadataRecord = (("reason", "phrase"),)
observation = FinalObservation("", source_offset_s=0.0, metadata=(record,))
```

The session or pipeline passes these records to the corresponding `Final` without interpreting
their keys or values. Each engine module defines their meanings and units. Only built-in immutable
values are accepted. Invalid structures raise `TypeError` at construction; NaN and infinities raise
`ValueError`, including inside tuples. Valid records support hashing and pickle.

`FinalObservation` equality and hashing use `text`, `source_offset_s`, and `speaker`, excluding
metadata. Repeating the same observation in one utterance keeps the first result and its records.
`Final` equality and hashing include metadata. Records must accompany the original observation;
they cannot be added or replaced later.

A result with empty text and non-empty metadata emits `Final(text="", metadata=...)`, without an
empty `Partial` or a later commitment of the preceding provisional text. A result with neither
text nor metadata emits no `Final`. Both `transcribe()` and `transcribe_utterance()` retain
metadata-only results. Check each `Final.text` for recognized words; a `Final` count or a non-empty
collector result does not establish that text was recognized.

## Capabilities and health

`EngineCapabilities` is an immutable, static declaration that can be read before preparation
and after closure:

| Field | Describes |
| --- | --- |
| `languages` | Accepted language codes, as a `frozenset[str]`. An empty set means the engine has no language argument and declares no languages. |
| `auto_language` | Whether a language of `None` selects automatic detection. |
| `single_utterance` | Whether SINGLE is supported; defaults to `False`. |
| `max_concurrency` | Maximum number of model operations that may run at once on one engine. Accepts positive integers excluding booleans and defaults to `1`. In listenflow, preparation runs exclusively and recognition runs one stream at a time for every value. |
| `transport` | In-process, WebSocket, gRPC, or HTTP per utterance. |
| `input_format` | The audio representation accepted by the engine. |
| `partial_mode` | Replace, append, commit-only, or no provisional output. |
| `finalization` | One or more ways the engine commits text or closes an utterance. |
| `timestamp_detail` | No timestamps, or segment, word, token, or sample offsets. |
| `diarization` | No speaker labels, segment labels, word labels, or mutable spans. |

`HealthSnapshot` reports held values immediately without I/O or waiting for model operations:

| Field | Meaning |
| --- | --- |
| `state` | `EngineState.UNPREPARED`, `READY`, or `CLOSED`. Loading and failed preparation remain `UNPREPARED`. Closing starts the `CLOSED` state. |
| `busy` | A model operation is in progress, including recognition cleanup. Waiting calls alone do not make it true. |
| `last_progress_monotonic_s` | Time in `time.monotonic()` seconds of the last processed PCM chunk or completed utterance decode; `None` before any progress. Event delivery does not update it. |
| `processed_pcm_chunks`, `emitted_events` | Recognition counters. |
| `decoding_utterance_id`, `pending_decode_utterances` | Current utterance decode and number of waiting utterances. |
| `bias_application` | Optional `BiasApplicationSnapshot` describing recognition prompt application. |

The application interprets these values and decides when an engine is ready or stalled.

## Operation lifetime and errors

`prepare()` loads the model and performs trial inference. A second successful preparation does
nothing; a failed preparation can be retried. Environment failures are reported by `prepare()`.
The engine's declared `max_concurrency` limits how many model operations may run at once.
Operations that must wait are served in arrival order, and callers can cancel while waiting.
Preparation runs exclusively, so recognition waits for it to finish. Recognition starts on the
first event read. A second stream started during recognition or its cleanup raises
`EngineStateError` without disturbing the first stream.

`aclose()` cancels active and waiting operations, waits for native work to finish, then releases
resources. The closed engine cannot be prepared or used for recognition again. Overlapping
`aclose()` calls share one release attempt. If release fails, each waiting call receives the same
error, and the next `aclose()` retries release. After resources have been released, further
`aclose()` calls do nothing and finish normally.
Capabilities and health remain readable after closure, including after a failed release.

When stopping before the end of a stream, explicitly await the iterator's `aclose()` or use
`contextlib.aclosing`. Consumer cancellation and early closure deliver cancellation to inference
and wait for its cleanup before the engine can be reused. Native work may need to run to completion.
Caller cancellation remains `asyncio.CancelledError`; cancellation by the engine's `aclose()` and
operations after closure raise `EngineClosedError`. The caller supplies timeouts when needed.

When a module's load, recognition, or release hook raises an `STTError`, the core propagates that
same exception. It wraps other `Exception` instances from those hooks in `InferenceError` and
keeps the original exception as `__cause__`. A caller's PCM iterator can raise its own exception,
which propagates unchanged. Incomplete PCM samples raise `ConfigurationError`.

The following engine errors inherit from `STTError` and support the corresponding standard handler:

| Error | Standard base | Meaning |
| --- | --- | --- |
| `ConfigurationError` | `ValueError` | Invalid engine configuration or input, including incomplete PCM samples. |
| `EngineStateError` | `RuntimeError` | Recognition before preparation or a concurrent stream. |
| `EngineClosedError` | `EngineStateError` | An operation on a closed engine or cancelled by engine closure. |
| `InferenceError` | `RuntimeError` | Runtime failure. |
| `EnvironmentUnavailableError` | `RuntimeError` | Missing native components, libraries, or devices. |

Import an installed engine module explicitly with `import listenflow.<name>`.
Before that import, accessing the module as `listenflow.<name>` raises `AttributeError`.
If the module is missing, the explicit import raises Python's standard `ModuleNotFoundError`,
whose `name` identifies the missing module.

Standalone PCM, utterance, model-source, and capability helpers retain their standard validation
errors. An utterance without final text or metadata remains a normal start/end event pair.

## Build an engine module

Subclass `STTEngineBase` in a separate package and call `super().__init__()` in your constructor.
The parent implements `prepare()`, `stream()`, `aclose()`, `async with`, and common health fields.
The module owns its recognition runtime, configuration, and supported platforms and implements:

| Hook | Responsibility |
| --- | --- |
| `capabilities` | Return the static `EngineCapabilities` property. |
| `async _load()` | Load resources and run trial inference. Clean up resources from an unsuccessful load. |
| `async _release()` | Return resources from a successful load. |
| `_recognize(pcm_chunks, *, segmentation=Segmentation.AUTO)` | Return an asynchronous transcript iterator. Finish native work and close owned iterators before returning from cancellation or early closure. |
| `_health_details()` | Return a mapping of recognition fields only; the default is empty. |

Call the parent's `_mark_progress()` after processing a PCM chunk or completing an utterance decode.
Map native and upstream errors into the appropriate `STTError` subclass and chain the original
exception as the cause. See [Operation lifetime and errors](#operation-lifetime-and-errors) for
how the core propagates hook exceptions. A hook that cannot interrupt native inference must wait
for it to finish.

Import core helpers from the package root. Use `from listenflow import validate_input_format`
to validate an engine's `input_format` against an `accepted` tuple of `EngineInputFormat` members,
with the engine's name as `target`. The function returns an accepted member unchanged. An unsupported
format or a value that is not an `EngineInputFormat` raises `ValueError` naming the target and
accepted formats.

For an engine that decodes complete utterances, use `UtteranceDecodePipeline` to share audio
segmentation and transcript event handling. Pass `on_progress=self._mark_progress` from the engine's
constructor to keep the progress timestamp in the parent, and return the pipeline's recognition
counters and decode fields from `_health_details()`. For an engine with its own streaming
recognition, use `UtteranceBoundarySession` to translate PCM and recognition observations into events.

To support one caller-selected utterance, declare `EngineCapabilities.single_utterance=True`,
accept the `segmentation` keyword in `_recognize()`, and forward it to
`pipeline.stream(pcm_chunks, segmentation=segmentation)`. Close that iterator on cancellation or
early consumer closure. The pipeline implements SINGLE without voice filtering or segmentation.
AUTO calls omit the keyword when invoking `_recognize`, so existing modules with the one-argument
hook keep working. See the [engine API](https://sync-dev-org.github.io/listenflow/api/engine/)
for a hook example.

## Utterance boundaries

- Voice detection uses fixed 256-sample (16 ms) blocks at 16 kHz. A block is voiced when its RMS
  reaches `voice_rms_threshold`, a normalized full-scale RMS amplitude. s16le samples are divided
  by 32768; f32le values are used directly. The threshold defaults to `0.01` (about -40 dBFS) and
  must be a finite `float` greater than `0.0` and at most `1.0`.
- `has_voice(chunk, *, input_format=..., voice_rms_threshold=...)` returns true when any block in
  that chunk is voiced. Each call starts its own blocks and measures the final short block using
  its actual sample count, without zero padding. The session and pipeline retain incomplete blocks
  across chunks, so empty chunks and different chunk sizes do not change block alignment.
- `UtteranceBoundarySettings` configures the silence threshold, RMS threshold, preroll, and
  minimum voiced span (`min_voiced_s`, default `0.0`). In AUTO mode, the pipeline skips decoding
  shorter utterances and emits only `UtteranceStart` and `UtteranceEnd`, without creating metadata;
  the start event remains immediate.
  The voiced span runs from the first voiced block's start to the last voiced block's end.
  Silence closes an utterance at the first block boundary at or beyond `silence_threshold_s` after
  the last voiced block: the silence duration is rounded up to blocks. The default `0.8` seconds
  is exactly 50 blocks. The decoder receives audio through that closing block. An open utterance
  at end of input closes at the actual input end, without adding silence.
- `UtteranceBoundarySession` tracks audio offsets and utterance IDs. Feed PCM through
  `observe_pcm()` and recognition results through `observe_provisional()` or `observe_final()`.
  Call `finish_input()` when input ends, then drain `finalize_events()`.
  A start detected in the final short block is returned there, or before a recognition observation
  with text or metadata received first. `maybe_end_event()` waits until that start has been delivered.
  When you retain PCM for decoding, configure the session's `min_voiced_s` (default `0.0`).
  After receiving `UtteranceEnd`, call `session.get_boundary_result(end.utterance_id)` for the
  `UtteranceBoundaryResult`. It reports whether to decode and the voiced start and end offsets
  in seconds from the start of input.
- `UtteranceDecodePipeline` receives PCM while decoding closed utterances in order. Its async
  `decode_utterance` callback receives a `ClosedUtterance` and returns an iterable of
  `ProvisionalObservation` or `FinalObservation` records. `stream()` yields transcript events
  in utterance order and completes outstanding decoding when input ends normally. Failure or early
  closure cancels an active decode and waits for its cleanup before allowing reuse.
  With `segmentation=Segmentation.SINGLE`, it instead decodes all non-empty PCM once at end of
  input and emits a single start/end pair. Both modes share event handling and cleanup.
- `on_progress` optionally forwards PCM-processing and decode-completion notifications to an engine.
  With this callback, the pipeline stores no timestamp. Used on its own, the pipeline records
  `last_progress_monotonic_s`. Reading events does not advance progress.

See the [utterance API](https://sync-dev-org.github.io/listenflow/api/utterances/) for the session and
pipeline interfaces.

Replace the removed peak-amplitude keyword `voice_threshold` with `voice_rms_threshold` in settings,
session construction, and `has_voice` calls. Passing `voice_threshold` raises `TypeError` with RMS
configuration guidance. Choose the new threshold in normalized full-scale RMS units; an old peak
value such as `0.1` is not an equivalent RMS threshold. For example:

```python
from listenflow import UtteranceBoundarySettings

settings = UtteranceBoundarySettings(voice_rms_threshold=0.01)
```

For settings and sessions, only the first argument, `silence_threshold_s`, can be positional.
All following fields require keywords. A second positional argument raises the same migration
`TypeError`, preventing an old positional peak threshold from being interpreted as RMS.

## Offline models

`OfflineModelDirectorySource` identifies a model directory with an absolute path:

```python
from pathlib import Path

from listenflow import OfflineModelDirectorySource

model_source = OfflineModelDirectorySource(str(Path("models/speech").resolve()))
```

Pass this value to an engine that accepts an offline model source. The engine defines the directory
layout and validates its contents. The application provisions the files; the core does not download
models.

## Documentation

The [documentation guide](https://sync-dev-org.github.io/listenflow/) links to the API reference for
engines, complete PCM transcription, synchronous helpers, transcript events, utterance boundaries,
and offline models.

## Development

Run from the repository root:

```console
uv sync
uv lock --check
uv run pytest
uv run ruff check
uv run ruff format --check
uv build --wheel
uv run --group docs mkdocs build --strict
```
