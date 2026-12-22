from collections.abc import AsyncIterator
from dataclasses import FrozenInstanceError

import pytest

import listenflow
from listenflow import (
    ClosedUtterance,
    Final,
    FinalObservation,
    Partial,
    UtteranceBoundarySession,
    UtteranceBoundarySettings,
    UtteranceDecodePipeline,
    UtteranceEnd,
    UtteranceStart,
)


_SILENCE = b"\x00\x00"
_VOICE = b"\x00\x20"


@pytest.mark.req("SP-LF-113")
@pytest.mark.parametrize(
    ("ending", "voice_samples", "minimum", "voice_end_s", "end_s", "accepted"),
    [
        pytest.param("silence", 256, 0.032, 0.144, 0.208, False, id="silence-short"),
        pytest.param("silence", 256, 0.016, 0.144, 0.208, True, id="silence-equal"),
        pytest.param("silence", 512, 0.016, 0.160, 0.224, True, id="silence-long"),
        pytest.param("input", 255, 0.016, 0.1439375, 0.1439375, False, id="input-short"),
        pytest.param("input", 256, 0.016, 0.144, 0.144, True, id="input-equal"),
        pytest.param("input", 257, 0.016, 0.1440625, 0.1440625, True, id="input-long"),
    ],
)
async def test_closed_pcm_voice_span_and_acceptance_match_pipeline_decoding(
    ending: str,
    voice_samples: int,
    minimum: float,
    voice_end_s: float,
    end_s: float,
    accepted: bool,
) -> None:
    """声の範囲と受理の結果を発話 ID で読み、同じ PCM を受理した時だけ pipeline が一回文字起こしする。"""
    chunks = [_SILENCE * 2048, _VOICE * voice_samples]
    if ending == "silence":
        chunks.append(_SILENCE * 1024)

    session = UtteranceBoundarySession(
        silence_threshold_s=0.064, voice_rms_threshold=0.01, min_voiced_s=minimum
    )
    start = UtteranceStart(1, 0.128)
    end = UtteranceEnd(1, end_s)
    events = [event for chunk in chunks for event in session.observe_pcm(chunk)]
    if ending == "silence":
        assert events == [start]
        assert session.maybe_end_event() == end
    else:
        session.finish_input()
        assert events + session.finalize_events() == [start, end]
    result = session.get_boundary_result(end.utterance_id)
    assert (result.utterance_id, result.voiced_start_offset_s, result.voiced_end_offset_s) == (
        1,
        0.128,
        voice_end_s,
    )
    assert result.accepted is accepted

    async def source() -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield chunk

    decoded_ids: list[int] = []

    async def decode(utterance: ClosedUtterance) -> tuple[FinalObservation, ...]:
        decoded_ids.append(utterance.utterance_id)
        return (FinalObservation("decoded", 0.128),)

    pipeline = UtteranceDecodePipeline(
        boundary_settings=UtteranceBoundarySettings(
            silence_threshold_s=0.064, preroll_s=0.032, min_voiced_s=minimum
        ),
        decode_utterance=decode,
    )
    expected = [UtteranceStart(1, 0.096)]
    if accepted:
        expected.extend([Partial(1, 0.128, "decoded"), Final(1, 0.128, "decoded")])
    assert [event async for event in pipeline.stream(source())] == [*expected, end]
    assert decoded_ids == ([1] if accepted else [])


@pytest.mark.req("SP-LF-113")
def test_closed_pcm_results_are_retained_by_id() -> None:
    """二つの発話の範囲と受理の結果を保持し、先に閉じた発話を後から同じ値で読める。"""
    session = UtteranceBoundarySession(0.016, voice_rms_threshold=0.01, min_voiced_s=0.032)
    silence = _SILENCE * 256

    assert session.observe_pcm(_VOICE * 256 + silence) == [UtteranceStart(1, 0.0)]
    assert session.maybe_end_event() == UtteranceEnd(1, 0.032)
    first = session.get_boundary_result(1)
    assert (first.utterance_id, first.voiced_start_offset_s, first.voiced_end_offset_s) == (
        1,
        0.0,
        0.016,
    )
    assert first.accepted is False

    assert session.observe_pcm(_VOICE * 512 + silence) == [UtteranceStart(2, 0.032)]
    assert session.maybe_end_event() == UtteranceEnd(2, 0.080)
    second = session.get_boundary_result(2)
    assert (second.utterance_id, second.voiced_start_offset_s, second.voiced_end_offset_s) == (
        2,
        0.032,
        0.064,
    )
    assert second.accepted is True
    assert session.get_boundary_result(1) == first
    assert session.get_boundary_result(2) == second


@pytest.mark.req("SP-LF-113")
@pytest.mark.req("SP-LF-114")
def test_public_boundary_results_accept_every_voiced_span_by_default() -> None:
    """root の公開 API は既定で全発話を受理し、終了した ID の値を変更できない形で返す。"""
    from listenflow import UtteranceBoundaryResult

    assert "UtteranceBoundaryResult" in listenflow.__all__
    session = UtteranceBoundarySession(0.016, voice_rms_threshold=0.01)
    assert session.observe_pcm(_VOICE * 256 + _SILENCE * 256) == [UtteranceStart(1, 0.0)]
    with pytest.raises(ValueError, match="utterance_id 1"):
        session.get_boundary_result(1)
    assert session.maybe_end_event() == UtteranceEnd(1, 0.032)
    assert session.get_boundary_result(1) == UtteranceBoundaryResult(1, 0.0, 0.016, True)

    assert session.observe_pcm(_VOICE) == []
    session.finish_input()
    assert session.finalize_events() == [UtteranceStart(2, 0.032), UtteranceEnd(2, 0.0320625)]
    result = session.get_boundary_result(2)
    assert result == UtteranceBoundaryResult(2, 0.032, 0.0320625, True)
    with pytest.raises(FrozenInstanceError):
        result.accepted = False
    with pytest.raises(ValueError, match="utterance_id 99"):
        session.get_boundary_result(99)


@pytest.mark.req("SP-LF-095")
@pytest.mark.req("SP-LF-114")
@pytest.mark.parametrize(
    "invalid_value",
    [
        -0.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "0.016",
        pytest.param(10**400, id="integer-overflows-float"),
    ],
)
def test_session_rejects_invalid_minimum_with_the_settings_error(invalid_value: object) -> None:
    """session は設定と同じ例外の型と説明で不正な最小有声長を拒否する。"""
    with pytest.raises(ValueError, match="min_voiced_s") as settings_error:
        UtteranceBoundarySettings(min_voiced_s=invalid_value)
    with pytest.raises(type(settings_error.value)) as session_error:
        UtteranceBoundarySession(0.064, voice_rms_threshold=0.01, min_voiced_s=invalid_value)
    assert str(session_error.value) == str(settings_error.value)
