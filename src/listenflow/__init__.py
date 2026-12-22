"""listenflow core library: PCM stream input, transcript events output."""

from __future__ import annotations

__path__ = __import__("pkgutil").extend_path(__path__, __name__)

from listenflow._version import __version__
from listenflow._metadata import MetadataRecord, MetadataValue
from listenflow.engine import (
    ClosedUtterance,
    DiarizationMode,
    EngineCapabilities,
    EngineInputFormat,
    EngineTransport,
    FinalizationMode,
    FinalObservation,
    OfflineModelDirectorySource,
    PartialMode,
    ProvisionalObservation,
    Segmentation,
    TimestampDetail,
    UtteranceBoundaryResult,
    UtteranceBoundarySettings,
    UtteranceBoundarySession,
    UtteranceDecodePipeline,
    has_voice,
    validate_input_format,
)
from listenflow.base import STTEngineBase
from listenflow.events import Final, Partial, TranscriptEvent, UtteranceEnd, UtteranceStart
from listenflow.health import BiasApplicationSnapshot, EngineState, HealthSnapshot
from listenflow.sync import iterate_async, iterate_sync, run_sync
from listenflow.transcription import transcribe, transcribe_utterance
from listenflow.errors import (
    ConfigurationError,
    EngineClosedError,
    EngineStateError,
    EnvironmentUnavailableError,
    InferenceError,
    STTError,
)

__all__ = [
    "BiasApplicationSnapshot",
    "ClosedUtterance",
    "ConfigurationError",
    "DiarizationMode",
    "EngineCapabilities",
    "EngineClosedError",
    "EngineInputFormat",
    "EngineState",
    "EngineStateError",
    "EngineTransport",
    "EnvironmentUnavailableError",
    "Final",
    "FinalObservation",
    "FinalizationMode",
    "HealthSnapshot",
    "InferenceError",
    "MetadataRecord",
    "MetadataValue",
    "OfflineModelDirectorySource",
    "Partial",
    "PartialMode",
    "ProvisionalObservation",
    "STTEngineBase",
    "STTError",
    "Segmentation",
    "TimestampDetail",
    "TranscriptEvent",
    "UtteranceEnd",
    "UtteranceStart",
    "UtteranceBoundaryResult",
    "UtteranceBoundarySettings",
    "UtteranceBoundarySession",
    "UtteranceDecodePipeline",
    "__version__",
    "has_voice",
    "iterate_async",
    "iterate_sync",
    "run_sync",
    "transcribe",
    "transcribe_utterance",
    "validate_input_format",
]
