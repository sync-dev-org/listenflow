from __future__ import annotations

import inspect
import pickle
import struct
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import FrozenInstanceError, replace
from typing import get_type_hints

import pytest

import listenflow as lf


_RECORDS = (
    (("reason", "phrase"), ("values", ("text", 3, 0.25, True, None, (False, -2)))),
    (("reason", "repeat"), ("reason", "phrase"), ("empty", ())),
)
_VOICE = struct.pack("<h", 1000) * 256
_SILENCE = b"\0\0" * 256


@pytest.mark.req("SP-LF-103")
def test_metadata_types_and_keyword_only_fields_preserve_existing_construction() -> None:
    """記録の型を公開し、既存の位置引数とパターン照合を保って記録を省略できる。"""
    assert {"MetadataValue", "MetadataRecord"} <= set(lf.__all__)
    assert lf.MetadataValue is not None
    for record_type, args, match_args in (
        (lf.FinalObservation, ("hello", 0.25, 7), ("text", "source_offset_s", "speaker")),
        (lf.Final, (3, 0.25, "hello", 7), ("utterance_id", "ts_offset_s", "text", "speaker")),
    ):
        record = record_type(*args)
        assert record.metadata == ()
        assert record_type.__match_args__ == match_args
        parameter = inspect.signature(record_type).parameters["metadata"]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default == ()
        assert get_type_hints(record_type)["metadata"] == tuple[lf.MetadataRecord, ...]
        with pytest.raises(TypeError):
            record_type(*args, _RECORDS)


@pytest.mark.req("SP-LF-103")
@pytest.mark.req("SP-LF-105")
@pytest.mark.parametrize("record_type", [lf.FinalObservation, lf.Final])
@pytest.mark.parametrize("metadata", [_RECORDS, ((),)])
def test_metadata_is_immutable_hashable_and_survives_pickle(record_type, metadata) -> None:
    """組み込みの値で作る複数の記録は並びを保ち、hash と pickle ができる。"""
    record = _record(record_type, metadata)
    assert record.metadata == metadata
    restored = pickle.loads(pickle.dumps(record))
    assert restored == record
    assert restored.metadata == metadata
    assert hash(restored) == hash(record)
    with pytest.raises(FrozenInstanceError):
        record.metadata = ()


def _record(record_type, metadata):
    if record_type is lf.FinalObservation:
        return record_type("hello", 0.25, 7, metadata=metadata)
    return record_type(3, 0.25, "hello", 7, metadata=metadata)


@pytest.mark.req("SP-LF-103")
def test_observation_identity_ignores_metadata_but_final_identity_includes_it() -> None:
    """記録だけが違う観測は同じ観測となり、利用側が受け取る確定の結果は区別できる。"""
    observation = lf.FinalObservation("hello", 0.25, 7, metadata=_RECORDS)
    other = replace(observation, metadata=((("reason", "other"),),))
    assert observation == other
    assert hash(observation) == hash(other)
    assert len({observation, other}) == 1
    final = lf.Final(3, 0.25, "hello", 7, metadata=observation.metadata)
    other_final = replace(final, metadata=other.metadata)
    assert final != other_final
    assert len({final, other_final}) == 2


@pytest.mark.req("SP-LF-105")
@pytest.mark.parametrize("record_type", [lf.FinalObservation, lf.Final])
@pytest.mark.parametrize(
    "metadata",
    [
        pytest.param(None, id="none"),
        pytest.param({}, id="mapping"),
        pytest.param([], id="outer-list"),
        pytest.param(([],), id="record-list"),
        pytest.param(({},), id="record-mapping"),
        pytest.param((("reason", "phrase"),), id="missing-record-wrapper"),
        pytest.param(((("reason",),),), id="short-pair"),
        pytest.param(((("reason", "phrase", "extra"),),), id="long-pair"),
        pytest.param(((["reason", "phrase"],),), id="pair-list"),
        pytest.param((((1, "phrase"),),), id="non-string-key"),
        pytest.param(((("reason", {"nested": "phrase"}),),), id="mapping-value"),
        pytest.param(((("reason", ["phrase"]),),), id="list-value"),
        pytest.param(((("reason", ("phrase", object())),),), id="nested-object"),
        pytest.param(((("reason", lambda: "phrase"),),), id="callable"),
        pytest.param(((("reason", b"phrase"),),), id="bytes"),
        pytest.param(((("reason", {"phrase"}),),), id="set"),
        pytest.param(((("reason", 1j),),), id="complex"),
    ],
)
def test_invalid_metadata_structure_is_rejected_at_construction(record_type, metadata) -> None:
    """記録の外側、記録、key と値の組、値のいずれの型違いも構築時に断る。"""
    with pytest.raises(TypeError, match="metadata"):
        _record(record_type, metadata)


@pytest.mark.req("SP-LF-105")
@pytest.mark.parametrize("record_type", [lf.FinalObservation, lf.Final])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("nested", [False, True])
def test_nonfinite_metadata_values_are_rejected_at_any_depth(record_type, value, nested) -> None:
    """有限でない float は、tuple の中の値も含めて構築時に ValueError で断る。"""
    if nested:
        value = ("detail", (value,))
    with pytest.raises(ValueError, match="metadata"):
        _record(record_type, ((("score", value),),))


@pytest.mark.req("SP-LF-105")
@pytest.mark.req("SP-LF-029")
def test_observation_records_retain_order_and_outer_utterance_coordinates() -> None:
    """複数の記録の内容と並びを読み替えず、発話の番号、時刻、話者とともに届ける。"""
    session = lf.UtteranceBoundarySession(0.016, voice_rms_threshold=0.01, utterance_id=7)
    events = session.observe_final(lf.FinalObservation("hello", 1.25, 3, metadata=_RECORDS))
    assert events == [
        lf.UtteranceStart(7, 1.25),
        lf.Partial(7, 1.25, "hello", 3),
        lf.Final(7, 1.25, "hello", 3, metadata=_RECORDS),
    ]


@pytest.mark.req("SP-LF-106")
@pytest.mark.req("SP-LF-006")
@pytest.mark.parametrize("text", ["hello", ""])
def test_duplicate_observation_keeps_the_first_metadata_in_each_utterance(text: str) -> None:
    """記録だけを変えた同じ観測は再発行せず、次の発話では独立した結果として届ける。"""
    session = lf.UtteranceBoundarySession(0.016, voice_rms_threshold=0.01)
    first = lf.FinalObservation(text, 0.008, 7, metadata=_RECORDS)
    replacement = replace(first, metadata=((("reason", "other"),),))
    for utterance_id in (1, 2):
        session.observe_pcm(_VOICE)
        events = session.observe_final(first)
        final = next(event for event in events if isinstance(event, lf.Final))
        assert final == lf.Final(utterance_id, 0.008, text, 7, metadata=_RECORDS)
        assert session.observe_final(replacement) == []
        assert final.metadata == _RECORDS
        session.finish_input()
        assert session.finalize_events() == [lf.UtteranceEnd(utterance_id, 0.016 * utterance_id)]


@pytest.mark.req("SP-LF-106")
@pytest.mark.req("SP-LF-103")
@pytest.mark.req("SP-LF-005")
@pytest.mark.parametrize("with_voice", [False, True])
def test_empty_first_observation_prevents_later_metadata_in_current_utterance(
    with_voice: bool,
) -> None:
    """空の最初の観測は通知を出さず、同じ発話への記録の後付けを断る。"""
    session = lf.UtteranceBoundarySession(0.016, voice_rms_threshold=0.01)
    if with_voice:
        assert session.observe_pcm(_VOICE) == [lf.UtteranceStart(1, 0.0)]
    first = lf.FinalObservation("", 0.008, 7)
    repeated = replace(first, metadata=_RECORDS)

    assert session.observe_final(first) == []
    assert session.observe_final(repeated) == []
    session.finish_input()
    assert session.finalize_events() == ([lf.UtteranceEnd(1, 0.016)] if with_voice else [])


@pytest.mark.req("SP-LF-106")
@pytest.mark.req("SP-LF-103")
@pytest.mark.req("SP-LF-005")
async def test_empty_first_observation_prevents_later_metadata_only_in_same_closed_utterance() -> (
    None
):
    """閉じた発話の空の観測へ記録を後付けせず、別の発話の同じ観測は独立して届ける。"""
    first = lf.FinalObservation("", 0.008, 7)
    repeated = replace(first, metadata=_RECORDS)
    decoded: list[int] = []

    async def decode(utterance: lf.ClosedUtterance) -> list[lf.FinalObservation]:
        decoded.append(utterance.utterance_id)
        return [first, repeated] if utterance.utterance_id == 1 else [repeated]

    pipeline = lf.UtteranceDecodePipeline(
        boundary_settings=lf.UtteranceBoundarySettings(silence_threshold_s=0.016, preroll_s=0.0),
        decode_utterance=decode,
    )
    events = [event async for event in pipeline.stream(_chunks((_VOICE + _SILENCE) * 2))]

    assert decoded == [1, 2]
    assert events == [
        lf.UtteranceStart(1, 0.0),
        lf.UtteranceEnd(1, 0.032),
        lf.UtteranceStart(2, 0.032),
        lf.Final(2, 0.008, "", 7, metadata=_RECORDS),
        lf.UtteranceEnd(2, 0.064),
    ]


@pytest.mark.req("SP-LF-106")
@pytest.mark.req("SP-LF-005")
@pytest.mark.parametrize("at_input_end", [False, True])
@pytest.mark.parametrize("with_provisional", [False, True])
def test_metadata_only_final_closes_without_empty_partial_or_old_provisional(
    at_input_end: bool, with_provisional: bool
) -> None:
    """記録だけの確定は空の途中通知を作らず、古い仮説を確定せずに発話を一度だけ閉じる。"""
    session = lf.UtteranceBoundarySession(0.016, voice_rms_threshold=0.01)
    events = session.observe_pcm(_VOICE)
    if with_provisional:
        events += session.observe_provisional(lf.ProvisionalObservation("pending", 2, 0.004))
    events += session.observe_final(lf.FinalObservation("", 0.008, 7, metadata=_RECORDS))
    assert not session.has_unfinalized_provisional
    if at_input_end:
        session.finish_input()
        events += session.finalize_events()
        end_s = 0.016
    else:
        events += session.observe_pcm(_SILENCE)
        end = session.maybe_end_event()
        assert end is not None
        events.append(end)
        end_s = 0.032
    assert events == [
        lf.UtteranceStart(1, 0.0),
        *([lf.Partial(1, 0.004, "pending", 2)] if with_provisional else []),
        lf.Final(1, 0.008, "", 7, metadata=_RECORDS),
        lf.UtteranceEnd(1, end_s),
    ]
    assert session.finalize_events() == []
    assert session.maybe_end_event() is None


class _Engine(lf.STTEngineBase):
    def __init__(self, text: str, metadata: tuple, *, provisional=False, min_voiced_s=0.0):
        super().__init__()
        self.text = text
        self.metadata = metadata
        self.provisional = provisional
        self.decoded: list[lf.ClosedUtterance] = []
        self.pipeline = lf.UtteranceDecodePipeline(
            boundary_settings=lf.UtteranceBoundarySettings(
                silence_threshold_s=0.016, preroll_s=0.0, min_voiced_s=min_voiced_s
            ),
            decode_utterance=self._decode,
            on_progress=self._mark_progress,
        )

    @property
    def capabilities(self) -> lf.EngineCapabilities:
        return lf.EngineCapabilities(
            transport=lf.EngineTransport.IN_PROCESS,
            input_format=lf.EngineInputFormat.PCM_S16LE,
            partial_mode=lf.PartialMode.REPLACE,
            finalization=frozenset({lf.FinalizationMode.LOCAL_VAD}),
            timestamp_detail=lf.TimestampDetail.SEGMENT,
            diarization=lf.DiarizationMode.SEGMENT_LABEL,
            languages=frozenset(),
            auto_language=False,
            single_utterance=True,
        )

    async def _load(self) -> None:
        pass

    async def _release(self) -> None:
        pass

    async def _decode(self, utterance):
        self.decoded.append(utterance)
        final = lf.FinalObservation(self.text, 0.008, 7, metadata=self.metadata)
        if self.provisional:
            return [
                lf.ProvisionalObservation("pending", 2, 0.004),
                final,
                replace(final, metadata=((("reason", "other"),),)),
            ]
        return [final]

    async def _recognize(self, pcm_chunks, *, segmentation=lf.Segmentation.AUTO):
        async with aclosing(self.pipeline.stream(pcm_chunks, segmentation=segmentation)) as events:
            async for event in events:
                yield event


async def _chunks(pcm: bytes) -> AsyncIterator[bytes]:
    yield pcm


async def _recognize(engine: _Engine, entry: str, pcm: bytes) -> list[lf.TranscriptEvent]:
    if entry == "transcribe":
        return await lf.transcribe(engine, pcm)
    if entry == "transcribe_utterance":
        return await lf.transcribe_utterance(engine, pcm)
    return [event async for event in engine.stream(_chunks(pcm))]


@pytest.mark.req("SP-LF-104")
@pytest.mark.req("SP-LF-005")
@pytest.mark.req("SP-LF-069")
@pytest.mark.req("SP-LF-097")
@pytest.mark.parametrize("entry", ["stream", "transcribe", "transcribe_utterance"])
@pytest.mark.parametrize("text", ["hello", ""])
@pytest.mark.parametrize("metadata", [(), _RECORDS, ((),)])
async def test_stream_and_collectors_preserve_text_and_metadata_combinations(
    entry: str, text: str, metadata: tuple
) -> None:
    """文字と記録の有無を三つの入口で扱い、両方ない時だけ確定の結果を返さない。"""
    async with _Engine(text, metadata) as engine:
        events = await _recognize(engine, entry, _VOICE)
        expected = []
        if text or metadata:
            expected.append(lf.Final(1, 0.008, text, 7, metadata=metadata))
        if entry == "stream":
            expected = [
                lf.UtteranceStart(1, 0.0),
                *([lf.Partial(1, 0.008, text, 7)] if text else []),
                *expected,
                lf.UtteranceEnd(1, 0.016),
            ]
        assert events == expected
        assert engine.decoded == [lf.ClosedUtterance(1, _VOICE, 0.0, 0.016)]


@pytest.mark.req("SP-LF-106")
@pytest.mark.req("SP-LF-005")
@pytest.mark.parametrize("entry", ["stream", "transcribe", "transcribe_utterance"])
@pytest.mark.parametrize("with_silence", [False, True])
async def test_decoded_metadata_only_final_does_not_commit_old_provisional(
    entry: str, with_silence: bool
) -> None:
    """閉じた発話の記録だけの確定を一度届け、先行する仮説を入力や発話の終わりで確定しない。"""
    pcm = _VOICE + (_SILENCE if with_silence else b"")
    async with _Engine("", _RECORDS, provisional=True) as engine:
        events = await _recognize(engine, entry, pcm)
        final = lf.Final(1, 0.008, "", 7, metadata=_RECORDS)
        if entry == "stream":
            assert events == [
                lf.UtteranceStart(1, 0.0),
                lf.Partial(1, 0.004, "pending", 2),
                final,
                lf.UtteranceEnd(1, 0.032 if with_silence else 0.016),
            ]
        else:
            assert events == [final]


@pytest.mark.req("SP-LF-094")
@pytest.mark.req("SP-LF-095")
@pytest.mark.req("SP-LF-104")
@pytest.mark.req("SP-LF-098")
@pytest.mark.parametrize("entry", ["stream", "transcribe", "transcribe_utterance"])
@pytest.mark.parametrize("with_silence", [False, True])
async def test_short_utterance_skips_decode_and_metadata_except_in_single_mode(
    entry: str, with_silence: bool
) -> None:
    """短い発話の自動認識は記録も作らず、一発話の指定では最短の秒数を適用しない。"""
    pcm = _VOICE + (_SILENCE if with_silence else b"")
    end_s = 0.032 if with_silence else 0.016
    async with _Engine("", _RECORDS, min_voiced_s=0.032) as engine:
        events = await _recognize(engine, entry, pcm)
        if entry == "transcribe_utterance":
            assert events == [lf.Final(1, 0.008, "", 7, metadata=_RECORDS)]
            assert engine.decoded == [lf.ClosedUtterance(1, pcm, 0.0, end_s)]
        else:
            expected = (
                [lf.UtteranceStart(1, 0.0), lf.UtteranceEnd(1, end_s)] if entry == "stream" else []
            )
            assert events == expected
            assert engine.decoded == []
