from __future__ import annotations

import struct
import wave
from pathlib import Path

import pytest

from yakbox.audiobook.assembly_manifest import create_assembly_manifest
from yakbox.errors import ArtifactError
from yakbox.speech.pacing import pace_joins
from yakbox.speech.waves import (
    WavJoinPart,
    boundary_pause_milliseconds,
    concatenate_wavs,
    wav_join_boundaries,
    wav_part_timings,
    write_silence,
)


def _tone(
    path: Path, *, frames: int = 2_400, sample: int = 10_000, rate: int = 24_000
) -> None:
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        writer.writeframes(struct.pack("<h", sample) * frames)


def test_semantic_join_adds_stable_pause_and_fades_edges(tmp_path: Path) -> None:
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    output = tmp_path / "joined.wav"
    _tone(first)
    _tone(second)

    concatenate_wavs(
        (
            WavJoinPart(first, "sentence"),
            WavJoinPart(second, "end"),
        ),
        output,
    )

    with wave.open(str(output), "rb") as audio:
        assert audio.getframerate() == 24_000
        assert audio.getnframes() == 2_400 + 2_400 + 2_400
        audio.setpos(2_399)
        assert struct.unpack("<h", audio.readframes(1))[0] == 0
        audio.setpos(4_800)
        assert 0 < struct.unpack("<h", audio.readframes(1))[0] < 10_000


def test_explicit_pause_keeps_native_pcm_format_without_extra_gap(
    tmp_path: Path,
) -> None:
    speech = tmp_path / "speech.wav"
    pause = tmp_path / "pause.wav"
    output = tmp_path / "joined.wav"
    _tone(speech, frames=240)
    write_silence(
        pause,
        100,
        sample_rate=24_000,
        channels=1,
        sample_width=2,
    )

    concatenate_wavs(
        (
            WavJoinPart(speech, "paragraph"),
            WavJoinPart(pause, "explicit_pause", explicit_pause=True),
        ),
        output,
    )

    with wave.open(str(output), "rb") as audio:
        assert audio.getnframes() == 240 + 2_400


def test_join_does_not_overwrite_without_explicit_permission(tmp_path: Path) -> None:
    speech = tmp_path / "speech.wav"
    output = tmp_path / "joined.wav"
    _tone(speech)
    output.write_bytes(b"existing")

    with pytest.raises(ArtifactError, match="already exists"):
        concatenate_wavs((WavJoinPart(speech),), output)

    assert output.read_bytes() == b"existing"


def test_semantic_pause_policy_is_explicit_and_reviewable() -> None:
    assert boundary_pause_milliseconds("sentence") == 100
    assert boundary_pause_milliseconds("paragraph") == 250
    assert boundary_pause_milliseconds("clause") == 40
    assert boundary_pause_milliseconds("word") == 0
    assert boundary_pause_milliseconds("hard") == 0
    assert boundary_pause_milliseconds("unknown") == 0


def test_join_boundaries_match_exact_assembled_part_starts(tmp_path: Path) -> None:
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    third = tmp_path / "third.wav"
    _tone(first, frames=2_400)
    _tone(second, frames=4_800)
    _tone(third, frames=2_400)
    parts = (
        WavJoinPart(first, "sentence"),
        WavJoinPart(second, "clause"),
        WavJoinPart(third, "end"),
    )

    boundaries = wav_join_boundaries(parts)

    assert boundaries[0].at_seconds == pytest.approx(0.2)
    assert boundaries[0].previous_end_seconds == pytest.approx(0.1)
    assert boundaries[0].inserted_pause_ms == 100
    assert boundaries[1].at_seconds == pytest.approx(0.44)
    assert boundaries[1].previous_end_seconds == pytest.approx(0.4)
    assert boundaries[1].inserted_pause_ms == 40


def test_fractional_pause_frame_matches_the_written_join(tmp_path: Path) -> None:
    tone = tmp_path / "tone.wav"
    output = tmp_path / "output.wav"
    _tone(tone, frames=1, rate=11_027)
    parts = (WavJoinPart(tone, "paragraph"), WavJoinPart(tone))
    (boundary,) = wav_join_boundaries(parts)
    concatenate_wavs(parts, output)

    with wave.open(str(output), "rb") as audio:
        assert boundary.at_seconds * audio.getframerate() == pytest.approx(
            audio.getnframes() - 1
        )


@pytest.mark.parametrize("evidence_only", [True, False])
@pytest.mark.parametrize("missing_bytes", [1, 2])
def test_join_rejects_truncated_pcm(
    tmp_path: Path, evidence_only: bool, missing_bytes: int
) -> None:
    tone = tmp_path / "truncated.wav"
    output = tmp_path / "output.wav"
    _tone(tone)
    with tone.open("r+b") as stream:
        stream.truncate(tone.stat().st_size - missing_bytes)

    with pytest.raises(ArtifactError, match="truncated"):
        parts = (WavJoinPart(tone),)
        if evidence_only:
            wav_join_boundaries(parts)
        else:
            concatenate_wavs(parts, output)
    assert not output.exists()


def test_boundary_reader_checks_channel_layout(tmp_path: Path) -> None:
    mono, stereo = tmp_path / "mono.wav", tmp_path / "stereo.wav"
    _tone(mono)
    write_silence(stereo, 10, sample_rate=24_000, channels=2)

    with pytest.raises(ArtifactError, match="incompatible"):
        wav_join_boundaries((WavJoinPart(mono), WavJoinPart(stereo)))


def test_join_translates_unreadable_first_part(tmp_path: Path) -> None:
    output = tmp_path / "output.wav"
    with pytest.raises(ArtifactError, match="PCM WAV part"):
        concatenate_wavs((WavJoinPart(tmp_path / "missing.wav"),), output)
    assert not output.exists()


def test_large_join_reads_in_multiple_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tone = tmp_path / "tone.wav"
    output = tmp_path / "output.wav"
    frame_count = 200_000
    _tone(tone, frames=frame_count)
    original = wave.Wave_read.readframes
    requests: list[int] = []

    def read(reader: wave.Wave_read, count: int) -> bytes:
        requests.append(count)
        return original(reader, count)

    monkeypatch.setattr(wave.Wave_read, "readframes", read)
    concatenate_wavs((WavJoinPart(tone),), output)
    assert max(requests) < frame_count
    assert sum(requests) == frame_count + 1
    assert output.read_bytes() == tone.read_bytes()


def test_negative_silence_is_rejected_before_opening_output(tmp_path: Path) -> None:
    output = tmp_path / "output.wav"
    with pytest.raises(ArtifactError, match="silence duration"):
        write_silence(output, -1, sample_rate=24_000)
    assert not output.exists()


def test_assembly_manifest_counts_fractional_frame_pauses_at_native_rate(
    tmp_path: Path,
) -> None:
    part = tmp_path / "voice.wav"
    _tone(part, frames=150, rate=22051)
    parts = (WavJoinPart(part, "paragraph"), WavJoinPart(part))
    output = tmp_path / "chapter.wav"
    concatenate_wavs(parts, output)
    manifest = create_assembly_manifest(
        workspace=tmp_path,
        target="default",
        chapter_id="one",
        synthesis_fingerprint="sample",
        raw_audio=output,
        chunk_ids=("first", "second"),
        texts=("One.", "Two."),
        speakers=("reader",) * 2,
        profiles=("voice",) * 2,
        source_paths=(tmp_path / "book.md",) * 2,
        source_lines=((1, 1), (2, 2)),
        boundaries=("paragraph", "end"),
        cache_fingerprints=(None, None),
        parts=parts,
    )
    first, second = manifest.chunks
    assert first.inserted_pause_after_frames == 5512
    assert first.end_frame + first.inserted_pause_after_frames == second.start_frame
    assert second.end_frame == manifest.total_frames


def _speech_with_edges(path: Path, before: int, after: int) -> WavJoinPart:
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 10_000, 0, "NONE", ""))
        out.writeframes(
            bytes(20 * before) + struct.pack("<h", 900) * 1000 + bytes(20 * after)
        )
    return WavJoinPart(path, "paragraph")


@pytest.mark.parametrize(
    ("tail", "head", "goal", "expected", "padding"),
    [
        (0, 0, 500, 500, 500),
        (110, 80, 320, 320, 130),
        (800, 100, 320, 320, 0),
        (800, 500, 200, 240, 0),
        (0, 900, 500, 500, 0),
    ],
)
def test_speech_gap_accounts_for_existing_quiet_edges(
    tmp_path: Path, *, tail: int, head: int, goal: int, expected: int, padding: int
) -> None:
    left = _speech_with_edges(tmp_path / "a.wav", 0, tail)
    right = _speech_with_edges(tmp_path / "b.wav", head, 0)
    before = left.path.read_bytes(), right.path.read_bytes()
    parts = pace_joins((left, right), (goal, None))
    dest = tmp_path / "output.wav"
    concatenate_wavs(parts, dest)
    timings = list(wav_part_timings(parts))
    assert timings[0].pause_after_frames == 10 * padding
    assert wav_join_boundaries(parts)[0].at_seconds == timings[1].start_frame / 10_000
    with wave.open(str(dest), "rb") as audio:
        assert audio.getnframes() == timings[1].end_frame == 2000 + expected * 10
        audio.setpos(1000)
        assert audio.readframes(expected * 10) == bytes(expected * 20)
    assert (left.path.read_bytes(), right.path.read_bytes()) == before


def test_pacing_respects_explicit_pauses_and_uncertain_edges(tmp_path: Path) -> None:
    speech = _speech_with_edges(tmp_path / "speech.wav", 0, 600)
    quiet = tmp_path / "pause.wav"
    _tone(quiet, sample=0)
    for other in (WavJoinPart(quiet), WavJoinPart(speech.path, explicit_pause=True)):
        parts = (speech, other, speech)
        assert pace_joins(parts, (320, 320, 700)) == parts
    assert pace_joins((speech, speech), (None, 320)) == (speech, speech)


def test_adjacent_paced_joins_preserve_middle_speech(tmp_path: Path) -> None:
    speech = _speech_with_edges(tmp_path / "speech.wav", 700, 800)
    left, middle, right = pace_joins((speech,) * 3, (320, 500, None))
    assert middle.trim_start_frames and middle.trim_end_frames
    times = list(wav_part_timings((left, middle, right)))
    assert times[-1].end_frame == (700 + 300 + 320 + 500 + 800) * 10


def test_gap_never_trims_past_a_quiet_consonant(tmp_path: Path) -> None:
    left = tmp_path / "left.wav"
    with wave.open(str(left), "wb") as out:
        out.setparams((1, 2, 10_000, 0, "NONE", ""))
        out.writeframes(
            struct.pack("<h", 900) * 1000
            + bytes(10000)
            + struct.pack("<h", 390)
            + bytes(9998)
        )
    right = _speech_with_edges(tmp_path / "right.wav", 0, 0)
    paced, _ = pace_joins((WavJoinPart(left), right), (200, None))
    assert 0 < paced.trim_end_frames <= 3500


@pytest.mark.parametrize("trim", [-1, 2400, 2401])
def test_invalid_trim_fails_in_writer_and_timeline(tmp_path: Path, trim: int) -> None:
    path = tmp_path / "source.wav"
    _tone(path)
    parts = (WavJoinPart(path, trim_end_frames=trim),)
    with pytest.raises(ArtifactError, match="edge trim"):
        list(wav_part_timings(parts))
    with pytest.raises(ArtifactError, match="edge trim"):
        concatenate_wavs(parts, tmp_path / "out.wav")
    assert not (tmp_path / "out.wav").exists()
