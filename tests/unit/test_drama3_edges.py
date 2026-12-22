"""Regression tests for detached end sounds in otherwise complete takes."""

import io
import wave
from pathlib import Path

import httpx
import pytest

from yakbox.audiobook.cache import (
    cache_miss_reason,
    cached_chunk,
    chunk_cache_paths,
    store_cached_chunk,
)
from yakbox.errors import ArtifactError
from yakbox.speech.drama3 import Drama3Service
from yakbox.speech.drama3_edges import detached_ending
from yakbox.speech.models import Drama3Options, SpeechSynthesisRequest


def _signal(windows: int, amplitude: int = 7000) -> bytes:
    sample = amplitude.to_bytes(2, "little", signed=True)
    return sample * (441 * windows)


def _wav(pcm: bytes) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", ""))
        wav.writeframes(pcm)
    return out.getvalue()


_SPEECH = _signal(100)
_GAP = _signal(65, 22)
_BURST = _signal(11, 3600)
_BAD = _wav(_SPEECH + _GAP + _BURST)
_GOOD = _wav(_SPEECH + _GAP)


@pytest.mark.parametrize(
    ("pcm", "flag"),
    [
        (_SPEECH + _GAP + _BURST, True),
        (_SPEECH + _GAP + _signal(1, 1400), True),
        (_SPEECH + _GAP + _signal(50) + _signal(2, 0), True),
        (_SPEECH + _GAP + _signal(1)[:24] + bytes(441 * 2 * 40 - 24), True),
        (_SPEECH + _GAP + _BURST + _signal(12, 0), False),
        (_SPEECH + _GAP + _signal(15, 350), False),
        (_SPEECH + _GAP + _signal(70), False),
        (_SPEECH + _signal(12, 0) + _BURST, False),
        (_SPEECH + _GAP, False),
        (_GAP + _BURST, False),
        (_BURST, False),
        (_SPEECH, False),
    ],
)
def test_separate_cutoffs_from_breaths_releases_and_leading_silence(
    pcm: bytes, flag: bool
) -> None:
    with wave.open(io.BytesIO(_wav(pcm))) as wav:
        assert detached_ending(wav) is flag


def test_span_detection_cannot_borrow_speech_from_previous_take() -> None:
    with wave.open(io.BytesIO(_BAD)) as wav:
        assert detached_ending(wav, start=len(_SPEECH) // 2) is False
        assert detached_ending(wav, end=len(_SPEECH) // 2) is False
        assert detached_ending(wav) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [True, False])
async def test_retry_once_before_publishing_even_with_normal_stop(
    tmp_path: Path, *, recover: bool
) -> None:
    target = tmp_path / "out.wav"
    target.write_bytes(b"prior")
    requests = []

    def serve(request: httpx.Request) -> httpx.Response:
        requests.append(request.content)
        return httpx.Response(
            200,
            headers={"X-Finish-Reason": "stop"},
            content=_GOOD if recover and len(requests) > 1 else _BAD,
        )

    req = SpeechSynthesisRequest(
        "Private.", "narrator", "drama3", drama3=Drama3Options("local")
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        service = Drama3Service(client)
        if recover:
            await service.synthesize_to_file(req, target, overwrite=True)
            assert target.read_bytes() == _GOOD
        else:
            with pytest.raises(ArtifactError, match="detached") as failure:
                await service.synthesize_to_file(req, target, overwrite=True)
            assert "Private" not in str(failure.value)
            assert target.read_bytes() == b"prior"
    assert len(requests) == 2 and requests[0] == requests[1]


def test_cache_rechecks_verified_content_only_for_drama3(tmp_path: Path) -> None:
    key = "2" * 64
    source = tmp_path / "source.wav"
    source.write_bytes(_BAD)
    req = SpeechSynthesisRequest(
        "Hello.", "narrator", "drama3", drama3=Drama3Options("local")
    )
    store_cached_chunk(tmp_path, key, source, request=req)
    audio, meta = chunk_cache_paths(tmp_path, key)
    assert cache_miss_reason(audio, meta, key) == "cache_detached_ending"
    assert cached_chunk(tmp_path, key) is None
    assert source.read_bytes() == audio.read_bytes() == _BAD
    other = "3" * 64
    store_cached_chunk(
        tmp_path,
        other,
        source,
        request=SpeechSynthesisRequest("Hello.", "narrator", "fake"),
    )
    assert cached_chunk(tmp_path, other) is not None
    replacement = tmp_path / "clean.wav"
    replacement.write_bytes(_GOOD)
    store_cached_chunk(tmp_path, key, replacement, request=req)
    assert cached_chunk(tmp_path, key) == audio
    assert audio.read_bytes() == _GOOD


@pytest.mark.parametrize(
    ("pcm", "stalled"),
    [
        (_signal(310, 10) + _SPEECH, True),
        (_SPEECH + _signal(300, 0), True),
        (_SPEECH + _signal(290, 10), False),
        (_SPEECH + _signal(350, 10) + _SPEECH, False),
    ],
)
def test_stalled_edges_are_distinct_from_internal_pauses(
    tmp_path: Path, pcm: bytes, *, stalled: bool
) -> None:
    key = "8" * 64
    src = tmp_path / "stalled.wav"
    src.write_bytes(_wav(pcm))
    req = SpeechSynthesisRequest(
        "A test.", "narrator", "drama3", drama3=Drama3Options("local")
    )
    store_cached_chunk(tmp_path, key, src, request=req)
    audio, meta = chunk_cache_paths(tmp_path, key)
    assert cache_miss_reason(audio, meta, key) == (
        "cache_excessive_edge_silence" if stalled else None
    )
