from __future__ import annotations

import wave
from pathlib import Path

import pytest

from yakbox.audiobook import memory_budget, transcript_export
from yakbox.speech.alignment import AlignmentResult, AlignmentToken, lexical_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("available", "cap", "jobs"),
    [
        (8, 1, 1),
        (20, 4, 1),
        (80, 16, 3),
        (None, 4, 1),
    ],
)
async def test_memory_pressure_bounds_batch_and_media_work(
    monkeypatch: pytest.MonkeyPatch, available: int | None, cap: int, jobs: int
) -> None:
    monkeypatch.setattr(memory_budget, "available_memory_percent", lambda: available)
    budget = memory_budget.AdaptiveBatchBudget()
    assert await budget.request_size() == cap
    assert await memory_budget.media_jobs(3, memory_aware=True) == jobs
    assert await memory_budget.media_jobs(3, memory_aware=False) == 3
    budget.reduce_after_failure(4)
    assert await budget.request_size() == min(cap, 2)


@pytest.mark.asyncio
async def test_transcript_windows_keep_boundary_words_once_and_cap_end_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "chapter.wav"
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, 8_000, 16_000, "NONE", ""))
        writer.writeframes(bytes(32_000))
    monkeypatch.setattr(transcript_export, "_WINDOW_SECONDS", 1)
    monkeypatch.setattr(transcript_export, "_OVERLAP_SECONDS", 0.25)
    ranges: list[tuple[float, float]] = []

    class Recognizer:
        fingerprint = "test"

        async def align(
            self, audio: Path, expected_text: str, *, language: str
        ) -> AlignmentResult:
            pytest.fail(
                f"Expected a bounded recognition window for {audio.name} in {language} "
                f"with {len(expected_text)} expected characters"
            )

        async def align_window(
            self,
            audio: Path,
            expected_text: str,
            *,
            language: str,
            start_seconds: float,
            end_seconds: float,
        ) -> AlignmentResult:
            assert audio == path and not expected_text and language == "en"
            ranges.append((start_seconds, end_seconds))
            transcript = (
                "Around the edge!" if len(ranges) == 1 else "Edge! Then beyond."
            )
            timings = (
                [(0.75, 0.87), (0.87, 0.94), (0.94, 1.10)]
                if len(ranges) == 1
                else [(0.94, 1.10), (1.3, 1.5), (1.85, 2.07)]
            )
            return AlignmentResult(
                tuple(
                    AlignmentToken(lexical_tokens(word)[0], start, end)
                    for word, (start, end) in zip(
                        transcript.split(), timings, strict=True
                    )
                ),
                (),
                "test",
                "test",
                self.fingerprint,
                transcript=transcript,
            )

    captions = await transcript_export._recognize_chapter(Recognizer(), path, "en")
    assert ranges == [(0.0, 1.25), (0.75, 2.0)]
    assert len(captions) == 1
    assert captions[0].text == "Around the Edge! Then beyond."
    assert captions[0].end == 2.0


def test_caption_after_gap_can_use_full_character_budget() -> None:
    words = (
        AlignmentToken("Intro", 0, 1),
        AlignmentToken("a" * 42, 2, 3),
        AlignmentToken("b" * 41, 3, 4),
    )

    captions = transcript_export._captions(words)

    assert [caption.text for caption in captions] == [
        "Intro",
        "a" * 42 + "\n" + "b" * 41,
    ]
