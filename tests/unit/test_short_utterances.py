from __future__ import annotations

import json
import math
import struct
import wave
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import override

import pytest
from tests.support.documents import change_json_field
from tests.support.short_speech import (
    ExpectedTextAligner,
    LongFakeSpeechService,
    make_candidate,
)

from yakbox._files import sha256_file
from yakbox.audio.crop import (
    SpeechIslandEvidence,
    SpeechRegion,
    crop_aligned_wav,
    detect_speech_regions,
    inspect_speech_islands,
    pad_wav_silence,
    wav_duration_seconds,
)
from yakbox.errors import ArtifactError, BuildError, ValidationError
from yakbox.local_alignment import MlxWhisperAligner
from yakbox.speech import short_synthesis
from yakbox.speech.alignment import (
    AlignmentResult,
    AlignmentSegment,
    AlignmentToken,
    DecodePassEvidence,
    lexical_tokens,
    validate_carrier_alignment,
    validate_extracted_alignment,
)
from yakbox.speech.models import AudioFormat, SpeechArtifact, SpeechSynthesisRequest
from yakbox.speech.phonemes import PhonemeAlignmentResult, PhonemeToken
from yakbox.speech.services import FakeSpeechService
from yakbox.speech.short_synthesis import (
    _acoustic_reason_codes,
    _apply_phoneme_gate,
    _rank_candidates,
    _speech_island_gap_ms,
    synthesize_short_utterance,
)
from yakbox.speech.short_utterances import (
    CarrierPosition,
    ShortUtterancePolicy,
    ShortUtteranceStrategy,
    adapt_target_punctuation,
    carrier_recipes,
    classify_short_utterance,
)


def test_ranking_uses_confidence_without_a_context_strategy_bias(
    tmp_path: Path,
) -> None:
    policy = ShortUtterancePolicy(prefer_natural_context=False)
    direct = make_candidate(
        tmp_path,
        index=1,
        position=CarrierPosition.DIRECT,
        confidence=0.9,
        leading_ms=35,
    )
    contextual = make_candidate(
        tmp_path,
        index=2,
        position=CarrierPosition.MIDDLE,
        confidence=0.8,
        leading_ms=30,
    )
    higher_confidence_context = make_candidate(
        tmp_path,
        index=3,
        position=CarrierPosition.MIDDLE,
        confidence=0.99,
        leading_ms=80,
    )

    assert _rank_candidates((direct, contextual), policy=policy) is direct
    assert (
        _rank_candidates((direct, higher_confidence_context), policy=policy)
        is higher_confidence_context
    )


def test_ranking_prefers_natural_context_within_confidence_tolerance(
    tmp_path: Path,
) -> None:
    direct = make_candidate(
        tmp_path,
        index=1,
        position=CarrierPosition.DIRECT,
        confidence=0.90,
        leading_ms=30,
    )
    natural = make_candidate(
        tmp_path,
        index=2,
        position=CarrierPosition.MIDDLE,
        confidence=0.88,
        leading_ms=30,
        natural=True,
    )

    assert _rank_candidates((direct, natural), policy=ShortUtterancePolicy()) is natural
    assert (
        _rank_candidates(
            (direct, natural),
            policy=ShortUtterancePolicy(prefer_natural_context=False),
        )
        is direct
    )


def test_ranking_penalizes_internal_pauses_within_confidence_tolerance(
    tmp_path: Path,
) -> None:
    continuous = make_candidate(
        tmp_path,
        index=1,
        position=CarrierPosition.MIDDLE,
        confidence=0.80,
        leading_ms=30,
        regions=(SpeechRegion(0.03, 0.95),),
    )
    fragmented = make_candidate(
        tmp_path,
        index=2,
        position=CarrierPosition.MIDDLE,
        confidence=0.82,
        leading_ms=30,
        regions=(
            SpeechRegion(0.03, 0.20),
            SpeechRegion(0.40, 0.60),
            SpeechRegion(0.80, 0.95),
        ),
    )

    assert (
        _rank_candidates(
            (continuous, fragmented),
            policy=ShortUtterancePolicy(prefer_natural_context=False),
        )
        is continuous
    )


def test_acoustic_gate_rejects_audio_that_ends_on_active_speech() -> None:
    evidence = SpeechIslandEvidence(
        duration_seconds=0.54,
        regions=(SpeechRegion(0.03, 0.54),),
        islands=(SpeechRegion(0.03, 0.54),),
        primary_island=SpeechRegion(0.03, 0.54),
        detached_prefix=(),
        detached_suffix=(),
        leading_silence_ms=30,
        trailing_silence_ms=0,
    )

    assert "insufficient_trailing_silence" in _acoustic_reason_codes(
        evidence, ShortUtterancePolicy()
    )


def _result(
    *words: str,
    confidence: float | None = 0.95,
    regions: tuple[SpeechRegion, ...] = (),
) -> AlignmentResult:
    tokens = tuple(
        AlignmentToken(word, index * 0.25 + 0.1, index * 0.25 + 0.3, confidence)
        for index, word in enumerate(words)
    )
    return AlignmentResult(tokens, regions, "fake", "fake", "f" * 64)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("No.", ("no",)),
        ("You first in?", ("you", "first", "in")),
        ("don't stop", ("don't", "stop")),
        ("state-of-the-art A.I. 609", ("state-of-the-art", "a", "i", "609")),
        ("Élan\u2019s answer", ("élan\u2019s", "answer")),
    ],
)
def test_lexical_tokens_are_unicode_aware(text: str, expected: tuple[str, ...]) -> None:
    assert lexical_tokens(text) == expected


def test_risk_classification_applies_to_any_speaker_text() -> None:
    policy = ShortUtterancePolicy(maximum_words=3)

    assert classify_short_utterance("Wren asked.", policy).risky
    assert classify_short_utterance("You first in?", policy).risky
    assert not classify_short_utterance("Did anyone touch him?", policy).risky
    assert not classify_short_utterance(
        "__YAKBOX_PAUSE_MS=50__", policy, explicit_pause=True
    ).risky


def test_explicit_sentence_boundary_allows_bounded_rhetorical_pause() -> None:
    result = AlignmentResult(
        tokens=(
            AlignmentToken("static", 0.0, 0.2, 0.9),
            AlignmentToken("so", 0.75, 0.9, 0.9),
            AlignmentToken("what", 0.9, 1.1, 0.9),
        ),
        speech_regions=(SpeechRegion(0.0, 1.1),),
        backend="fake",
        model="fake",
        fingerprint="f" * 64,
    )

    punctuated = validate_extracted_alignment(
        result,
        target_text="Static? So what?",
        minimum_confidence=0.5,
        maximum_extra_speech_ms=60,
        minimum_duration_seconds=0.1,
        maximum_duration_seconds=2.0,
        maximum_internal_token_gap_ms=350,
    )
    unpunctuated = validate_extracted_alignment(
        result,
        target_text="Static so what?",
        minimum_confidence=0.5,
        maximum_extra_speech_ms=60,
        minimum_duration_seconds=0.1,
        maximum_duration_seconds=2.0,
        maximum_internal_token_gap_ms=350,
    )

    assert punctuated.accepted
    assert unpunctuated.reason_codes == ("excessive_internal_pause",)
    policy = ShortUtterancePolicy(speech_island_gap_ms=300)
    assert _speech_island_gap_ms("Static? So what?", policy) == 900
    assert _speech_island_gap_ms("You first in?", policy) == 300


def test_punctuation_does_not_excuse_an_unrelated_internal_pause() -> None:
    result = AlignmentResult(
        tokens=(
            AlignmentToken("wait", 0.0, 0.2, 0.9),
            AlignmentToken("now", 0.3, 0.5, 0.9),
            AlignmentToken("keep", 1.2, 1.4, 0.9),
            AlignmentToken("moving", 1.5, 1.7, 0.9),
        ),
        speech_regions=(SpeechRegion(0.0, 1.7),),
        backend="fake",
        model="fake",
        fingerprint="f" * 64,
    )

    decision = validate_extracted_alignment(
        result,
        target_text="Wait, now keep moving.",
        minimum_confidence=0.5,
        maximum_extra_speech_ms=60,
        minimum_duration_seconds=0.1,
        maximum_duration_seconds=2.0,
        maximum_internal_token_gap_ms=350,
    )

    assert decision.reason_codes == ("excessive_internal_pause",)


def test_carrier_matrix_is_bounded_deterministic_and_adapts_commas() -> None:
    policy = ShortUtterancePolicy(
        strategy=ShortUtteranceStrategy.CONTEXT_EXTRACT,
        candidate_count=5,
        carrier_positions=(CarrierPosition.MIDDLE,),
    )

    first = carrier_recipes(
        "No,",
        policy,
        seed_material="chapter:24",
        previous_context="Liora studied the room.",
        next_context="She moved toward the window.",
    )
    repeated = carrier_recipes(
        "No,",
        policy,
        seed_material="chapter:24",
        previous_context="Liora studied the room.",
        next_context="She moved toward the window.",
    )

    assert first == repeated
    assert len(first) == 5
    assert len({item.seed for item in first}) == 5
    assert first[0].text == "No,"
    assert first[-1].natural
    assert "No." in first[-1].text
    assert adapt_target_punctuation("Third,") == "Third."
    assert all(item.text.count("No") == 1 for item in first)

    stable_dialogue = carrier_recipes(
        "You first in?",
        policy,
        seed_material="0001-chapter-one-room-609:17",
    )
    assert stable_dialogue[2].seed == 5_299_994

    one_sided = carrier_recipes(
        "Anyone touch him?",
        policy,
        seed_material="chapter:25",
        previous_context="You first in?",
    )
    assert one_sided[-1].natural
    assert one_sided[-1].text == (
        "You first in? Anyone touch him? Then the conversation continued."
    )


def test_carrier_matrix_retries_safe_layouts_with_new_seeds() -> None:
    policy = ShortUtterancePolicy(
        strategy=ShortUtteranceStrategy.CONTEXT_EXTRACT,
        candidate_count=7,
        carrier_positions=(CarrierPosition.MIDDLE,),
    )

    recipes = carrier_recipes(
        "Yes, Mara replied.",
        policy,
        seed_material="chapter:146",
        previous_context="Wren asked the question.",
        next_context="Then he waited.",
    )

    assert len(recipes) == 7
    assert recipes[5].text == recipes[0].text
    assert recipes[6].text == recipes[1].text
    assert len({item.seed for item in recipes}) == 7


@pytest.mark.parametrize(
    ("recognized", "target", "reason"),
    [
        (("or", "wren", "asked"), "Wren asked.", "unexpected_prefix"),
        (("liora", "added", "it"), "Liora added.", "unexpected_suffix"),
        (("wren", "asks"), "Wren asked.", "target_substituted"),
        (("no", "no"), "No.", "target_repeated"),
        ((), "No.", "target_missing"),
    ],
)
def test_extracted_alignment_rejects_reported_lexical_failures(
    recognized: tuple[str, ...], target: str, reason: str
) -> None:
    decision = validate_extracted_alignment(
        _result(*recognized),
        target_text=target,
        minimum_confidence=0.5,
        maximum_extra_speech_ms=60,
        minimum_duration_seconds=0.05,
        maximum_duration_seconds=2.0,
    )

    assert not decision.accepted
    assert reason in decision.reason_codes


def test_carrier_alignment_requires_exact_carrier_and_one_target() -> None:
    exact = validate_carrier_alignment(
        _result("the", "exchange", "continued", "wren", "asked", "then", "silence"),
        expected_text="The exchange continued. Wren asked. Then silence.",
        target_text="Wren asked.",
        minimum_confidence=0.8,
    )
    ambiguous = validate_carrier_alignment(
        _result("no", "then", "no"),
        expected_text="No. Then no.",
        target_text="No.",
        minimum_confidence=0.8,
    )

    assert exact.accepted
    assert exact.start_seconds == pytest.approx(0.85)
    assert exact.end_seconds == pytest.approx(1.3)
    assert ambiguous.reason_codes == ("target_ambiguous",)


def test_explicit_alignment_alias_accepts_spelling_without_hiding_extra_words() -> None:
    aliases = {"liora": ("leora",)}
    exact = validate_extracted_alignment(
        _result("leora", "added"),
        target_text="Liora added.",
        minimum_confidence=0.5,
        maximum_extra_speech_ms=60,
        minimum_duration_seconds=0.05,
        maximum_duration_seconds=2.0,
        token_aliases=aliases,
    )
    extra = validate_extracted_alignment(
        _result("leora", "added", "it"),
        target_text="Liora added.",
        minimum_confidence=0.5,
        maximum_extra_speech_ms=60,
        minimum_duration_seconds=0.05,
        maximum_duration_seconds=2.0,
        token_aliases=aliases,
    )

    assert exact.accepted
    assert extra.reason_codes == ("unexpected_suffix",)


@pytest.mark.parametrize("apostrophe", ["'", "\N{RIGHT SINGLE QUOTATION MARK}"])
def test_explicit_alignment_alias_accepts_possessive_inflection(
    apostrophe: str,
) -> None:
    aliases = {"liora": ("leora",)}
    decision = validate_extracted_alignment(
        _result(f"leora{apostrophe}s", "jaw", "tightened"),
        target_text=f"Liora{apostrophe}s jaw tightened.",
        minimum_confidence=0.5,
        maximum_extra_speech_ms=60,
        minimum_duration_seconds=0.05,
        maximum_duration_seconds=2.0,
        token_aliases=aliases,
    )

    assert decision.accepted


def test_alias_equivalent_decode_passes_resolve_spelling_only_consensus() -> None:
    decode_passes = (
        DecodePassEvidence("authority", "", ("or", "rex", "ant"), (), 0.8, False),
        DecodePassEvidence("sampled", "", ("or", "rex", "ant"), (), 0.8, False),
        DecodePassEvidence("prompt", "", ("or", "rex", "an"), (), 0.8, False),
    )
    result = replace(
        _result("or", "rex", "ant", confidence=0.8),
        decode_passes=decode_passes,
        consensus_reason_codes=("decode_consensus_mismatch",),
        prompt_sensitivity="prompt_changed",
    )

    decision = validate_extracted_alignment(
        result,
        target_text="Aw rex an",
        minimum_confidence=0.5,
        maximum_extra_speech_ms=60,
        minimum_duration_seconds=0.05,
        maximum_duration_seconds=3.0,
        token_aliases={"aw": ("or",), "an": ("ant",)},
    )

    assert decision.accepted


def test_aliases_do_not_hide_decode_pass_with_extra_word() -> None:
    decode_passes = (
        DecodePassEvidence("authority", "", ("or", "rex", "ant"), (), 0.8, False),
        DecodePassEvidence("sampled", "", ("or", "rex", "ant", "now"), (), 0.8, False),
        DecodePassEvidence("prompt", "", ("or", "rex", "an"), (), 0.8, False),
    )
    result = replace(
        _result("or", "rex", "ant", confidence=0.8),
        decode_passes=decode_passes,
        consensus_reason_codes=("decode_consensus_mismatch",),
        prompt_sensitivity="prompt_changed",
    )

    decision = validate_extracted_alignment(
        result,
        target_text="Aw rex an",
        minimum_confidence=0.5,
        maximum_extra_speech_ms=60,
        minimum_duration_seconds=0.05,
        maximum_duration_seconds=3.0,
        token_aliases={"aw": ("or",), "an": ("ant",)},
    )

    assert not decision.accepted
    assert "decode_consensus_mismatch" in decision.reason_codes
    assert "prompt_sensitive_transcript" in decision.reason_codes


def test_extracted_alignment_rejects_nonlexical_prefix_energy() -> None:
    decision = validate_extracted_alignment(
        _result("no", regions=(SpeechRegion(0.0, 0.08),)),
        target_text="No.",
        minimum_confidence=0.5,
        maximum_extra_speech_ms=60,
        minimum_duration_seconds=0.05,
        maximum_duration_seconds=2.0,
    )

    assert not decision.accepted
    assert "unexpected_prefix_speech" in decision.reason_codes


def test_low_confidence_and_duration_are_hard_gates() -> None:
    low = validate_extracted_alignment(
        _result("no", confidence=0.2),
        target_text="No.",
        minimum_confidence=0.5,
        maximum_extra_speech_ms=60,
        minimum_duration_seconds=0.05,
        maximum_duration_seconds=2.0,
    )
    long = validate_extracted_alignment(
        AlignmentResult(
            (AlignmentToken("no", 0.1, 2.5, 0.9),),
            (),
            "fake",
            "fake",
            "f" * 64,
        ),
        target_text="No.",
        minimum_confidence=0.5,
        maximum_extra_speech_ms=60,
        minimum_duration_seconds=0.05,
        maximum_duration_seconds=1.5,
    )

    assert low.reason_codes == ("low_confidence",)
    assert long.reason_codes == ("excessive_token_duration",)


def _write_tone_with_silence(path: Path) -> None:
    rate = 16_000
    samples: list[int] = []
    for index in range(rate):
        seconds = index / rate
        audible = 0.2 <= seconds < 0.7
        value = round(8_000 * math.sin(2 * math.pi * 220 * seconds)) if audible else 0
        samples.append(value)
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        writer.writeframes(b"".join(struct.pack("<h", value) for value in samples))


def _write_detached_tones(path: Path) -> None:
    rate = 16_000
    samples: list[int] = []
    for index in range(round(rate * 1.6)):
        seconds = index / rate
        audible = 0.02 <= seconds < 0.1 or 0.55 <= seconds < 1.45
        value = round(8_000 * math.sin(2 * math.pi * 220 * seconds)) if audible else 0
        samples.append(value)
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        writer.writeframes(b"".join(struct.pack("<h", value) for value in samples))


def test_speech_islands_find_detached_prefix_and_dominant_utterance(
    tmp_path: Path,
) -> None:
    source = tmp_path / "detached.wav"
    _write_detached_tones(source)

    evidence = inspect_speech_islands(source, island_gap_ms=300)

    assert len(evidence.islands) == 2
    assert evidence.primary_island is not None
    assert evidence.primary_island.start_seconds == pytest.approx(0.55, abs=0.01)
    assert evidence.detached_prefix_ms == pytest.approx(80, abs=10)
    assert evidence.detached_suffix == ()


def test_crop_retains_padding_refines_edges_and_applies_fades(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    target = tmp_path / "target.wav"
    _write_tone_with_silence(source)
    regions = detect_speech_regions(source)

    evidence = crop_aligned_wav(
        source,
        target,
        start_seconds=0.22,
        end_seconds=0.68,
        pre_roll_ms=30,
        post_roll_ms=40,
        fade_ms=8,
        speech_regions=regions,
    )

    assert 0.49 <= wav_duration_seconds(target) <= 0.58
    assert evidence.crop_start_seconds <= 0.22
    assert evidence.crop_end_seconds >= 0.68
    with wave.open(str(target), "rb") as audio:
        content = audio.readframes(audio.getnframes())
    first = struct.unpack("<h", content[:2])[0]
    last = struct.unpack("<h", content[-2:])[0]
    assert abs(first) < 500
    assert abs(last) < 500


def test_pcm_edge_padding_supplies_only_the_missing_silence(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    target = tmp_path / "target.wav"
    _write_tone_with_silence(source)
    before = wav_duration_seconds(source)

    pad_wav_silence(
        source,
        target,
        leading_ms=3.25,
        trailing_ms=7.75,
    )

    assert wav_duration_seconds(target) == pytest.approx(before + 0.011, abs=0.0001)


def test_crop_refuses_padding_that_reaches_separate_speech(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    target = tmp_path / "target.wav"
    _write_tone_with_silence(source)

    with pytest.raises(ArtifactError, match="adjacent speech"):
        crop_aligned_wav(
            source,
            target,
            start_seconds=0.4,
            end_seconds=0.6,
            pre_roll_ms=50,
            post_roll_ms=50,
            fade_ms=8,
            speech_regions=(SpeechRegion(0.34, 0.39),),
        )


def test_crop_protects_short_region_just_after_asr_word_end(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    target = tmp_path / "target.wav"
    _write_tone_with_silence(source)

    evidence = crop_aligned_wav(
        source,
        target,
        start_seconds=0.22,
        end_seconds=0.68,
        pre_roll_ms=30,
        post_roll_ms=40,
        fade_ms=8,
        speech_regions=(SpeechRegion(0.69, 0.75),),
    )

    assert evidence.crop_end_seconds >= 0.75


def test_crop_does_not_expand_across_one_continuous_carrier_region(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.wav"
    target = tmp_path / "target.wav"
    _write_tone_with_silence(source)

    crop_aligned_wav(
        source,
        target,
        start_seconds=0.3,
        end_seconds=0.5,
        pre_roll_ms=20,
        post_roll_ms=20,
        fade_ms=8,
        speech_regions=(SpeechRegion(0.2, 0.9),),
    )

    assert wav_duration_seconds(target) < 0.35


class _CountingLongFakeSpeechService(LongFakeSpeechService):
    def __init__(self) -> None:
        self.calls = 0

    @override
    async def synthesize_to_file(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        self.calls += 1
        return await super().synthesize_to_file(
            request,
            destination,
            overwrite=overwrite,
        )


class _DetachedSpeechService(FakeSpeechService):
    @override
    async def synthesize_to_file(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        del request
        if destination.exists() and not overwrite:
            raise ArtifactError(f"Output already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        _write_detached_tones(destination)
        return SpeechArtifact(
            path=destination,
            backend="fake",
            voice="fake",
            output_format=AudioFormat.WAV,
            bytes_written=destination.stat().st_size,
            sha256=sha256_file(destination),
            duration_seconds=1.6,
            sample_rate=16_000,
        )


class _RefinementAligner:
    @property
    def fingerprint(self) -> str:
        return "b" * 64

    async def align(
        self,
        audio: Path,
        expected_text: str,
        *,
        language: str,
    ) -> AlignmentResult:
        del language
        words = lexical_tokens(expected_text)
        refined = audio.name.endswith("-refined.wav")
        if not refined:
            words = ("or", *words)
        start = 0.03 if refined else 0.55
        end = wav_duration_seconds(audio) - 0.04 if refined else 1.45
        step = (end - start) / len(words)
        tokens = tuple(
            AlignmentToken(word, start + index * step, start + (index + 1) * step, 0.99)
            for index, word in enumerate(words)
        )
        return AlignmentResult(tokens, (), "fake", "fake", self.fingerprint)


class _LowFinalConsonantAligner:
    fingerprint = "p" * 64

    async def align(
        self,
        audio: Path,
        expected_text: str,
        *,
        language: str,
    ) -> PhonemeAlignmentResult:
        del audio, expected_text
        return PhonemeAlignmentResult(
            phonemes=(
                PhonemeToken("θ", 0.1, 0.2, 0.9),
                PhonemeToken("ɜ", 0.2, 0.3, 0.9),
                PhonemeToken("d", 0.3, 0.4, 0.1),
            ),
            backend="wav2vec2-ctc",
            model="fake",
            fingerprint=self.fingerprint,
            language=language,
        )


class _StrongBoundaryPhonemeAligner:
    fingerprint = "q" * 64

    async def align(
        self,
        audio: Path,
        expected_text: str,
        *,
        language: str,
    ) -> PhonemeAlignmentResult:
        del audio, expected_text
        return PhonemeAlignmentResult(
            phonemes=(
                PhonemeToken("j", 0.06, 0.12, 0.9),
                PhonemeToken("n", 0.82, 0.87, 0.95),
            ),
            backend="wav2vec2-ctc",
            model="fake",
            fingerprint=self.fingerprint,
            language=language,
        )


class _OneWordBoundaryPhonemeAligner:
    fingerprint = "r" * 64

    async def align(
        self,
        audio: Path,
        expected_text: str,
        *,
        language: str,
    ) -> PhonemeAlignmentResult:
        del audio, expected_text
        return PhonemeAlignmentResult(
            phonemes=(
                PhonemeToken("j", 0.10, 0.20, 0.3),
                PhonemeToken("ɛ", 0.20, 0.30, 0.05),
                PhonemeToken("s", 0.30, 0.40, 0.95),
            ),
            backend="wav2vec2-ctc",
            model="fake",
            fingerprint=self.fingerprint,
            language=language,
        )


class _TooShortPhonemeAligner:
    fingerprint = "s" * 64

    async def align(
        self,
        audio: Path,
        expected_text: str,
        *,
        language: str,
    ) -> PhonemeAlignmentResult:
        del audio, expected_text, language
        raise BuildError("Audio is too short for the expected phoneme sequence")


@pytest.mark.asyncio
async def test_candidate_pipeline_prefers_verified_context_and_writes_safe_report(
    tmp_path: Path,
) -> None:
    policy = ShortUtterancePolicy(
        strategy=ShortUtteranceStrategy.CONTEXT_EXTRACT,
        candidate_count=3,
        minimum_pause_ms=100,
        minimum_edge_silence_ms=0,
        pre_roll_ms=20,
        post_roll_ms=20,
        require_review_for_one_word=False,
        keep_candidates=True,
    )
    request = SpeechSynthesisRequest(text="Wren asked.", voice="nick")
    recipes = carrier_recipes(request.text, policy, seed_material="chapter:1")
    destination = tmp_path / "selected.wav"
    qa = tmp_path / "qa"
    aligner = ExpectedTextAligner()

    result = await synthesize_short_utterance(
        service=LongFakeSpeechService(),
        aligner=aligner,
        request=request,
        destination=destination,
        recipes=recipes,
        policy=policy,
        language="en-US",
        qa_directory=qa,
    )

    assert destination.is_file()
    assert result.selected.recipe.position is CarrierPosition.MIDDLE
    assert result.report == qa / "report.json"
    report = result.report.read_text(encoding="utf-8")
    assert "Wren asked" not in report
    assert '"target_word_count": 2' in report
    assert aligner.calls == 5


@pytest.mark.asyncio
async def test_candidate_generation_cache_survives_evaluation_policy_change(
    tmp_path: Path,
) -> None:
    base = ShortUtterancePolicy(
        strategy=ShortUtteranceStrategy.CONTEXT_EXTRACT,
        candidate_count=2,
        minimum_pause_ms=100,
        minimum_edge_silence_ms=0,
        require_review_for_one_word=False,
        keep_candidates=True,
    )
    request = SpeechSynthesisRequest(text="Wren asked.", voice="nick")
    recipes = carrier_recipes(request.text, base, seed_material="chapter:cache")
    service = _CountingLongFakeSpeechService()
    cache = tmp_path / "candidate-cache"

    first = await synthesize_short_utterance(
        service=service,
        aligner=ExpectedTextAligner(),
        request=request,
        destination=tmp_path / "first.wav",
        recipes=recipes,
        policy=base,
        language="en",
        qa_directory=tmp_path / "qa-first",
        candidate_cache_directory=cache,
    )
    calls = service.calls
    changed = replace(base, minimum_alignment_confidence=0.45)
    second = await synthesize_short_utterance(
        service=service,
        aligner=ExpectedTextAligner(),
        request=request,
        destination=tmp_path / "second.wav",
        recipes=recipes,
        policy=changed,
        language="en",
        qa_directory=tmp_path / "qa-second",
        candidate_cache_directory=cache,
    )

    assert calls > 0
    assert service.calls == calls
    assert all(item.generation_cache_hit for item in second.candidates)
    assert first.selected.recipe == second.selected.recipe


@pytest.mark.asyncio
async def test_candidate_evaluation_cache_skips_alignment_on_identical_rerun(
    tmp_path: Path,
) -> None:
    policy = ShortUtterancePolicy(
        strategy=ShortUtteranceStrategy.CONTEXT_EXTRACT,
        candidate_count=2,
        minimum_pause_ms=100,
        minimum_edge_silence_ms=0,
        require_review_for_one_word=False,
        keep_candidates=True,
    )
    request = SpeechSynthesisRequest(text="Wren asked.", voice="nick")
    recipes = carrier_recipes(request.text, policy, seed_material="chapter:stages")
    cache = tmp_path / "candidate-cache"

    first_aligner = ExpectedTextAligner()
    await synthesize_short_utterance(
        service=LongFakeSpeechService(),
        aligner=first_aligner,
        request=request,
        destination=tmp_path / "first.wav",
        recipes=recipes,
        policy=policy,
        language="en",
        qa_directory=tmp_path / "qa-first",
        candidate_cache_directory=cache,
    )
    second_aligner = ExpectedTextAligner()
    result = await synthesize_short_utterance(
        service=LongFakeSpeechService(),
        aligner=second_aligner,
        request=request,
        destination=tmp_path / "second.wav",
        recipes=recipes,
        policy=policy,
        language="en",
        qa_directory=tmp_path / "qa-second",
        candidate_cache_directory=cache,
    )

    assert second_aligner.calls == 0
    assert all(item.generation_cache_hit for item in result.candidates)
    assert all(item.evaluation_cache_hit for item in result.candidates)


@pytest.mark.asyncio
async def test_candidate_extraction_cache_survives_evaluation_policy_change(
    tmp_path: Path,
) -> None:
    base = ShortUtterancePolicy(
        strategy=ShortUtteranceStrategy.CONTEXT_EXTRACT,
        candidate_count=2,
        minimum_pause_ms=100,
        minimum_edge_silence_ms=0,
        require_review_for_one_word=False,
        keep_candidates=True,
    )
    request = SpeechSynthesisRequest(text="Wren asked.", voice="nick")
    recipes = carrier_recipes(request.text, base, seed_material="chapter:extract")
    cache = tmp_path / "candidate-cache"
    await synthesize_short_utterance(
        service=LongFakeSpeechService(),
        aligner=ExpectedTextAligner(),
        request=request,
        destination=tmp_path / "first.wav",
        recipes=recipes,
        policy=base,
        language="en",
        qa_directory=tmp_path / "qa-first",
        candidate_cache_directory=cache,
    )

    changed = replace(base, minimum_extracted_confidence=0.1)
    result = await synthesize_short_utterance(
        service=LongFakeSpeechService(),
        aligner=ExpectedTextAligner(),
        request=request,
        destination=tmp_path / "second.wav",
        recipes=recipes,
        policy=changed,
        language="en",
        qa_directory=tmp_path / "qa-second",
        candidate_cache_directory=cache,
    )

    context_candidates = tuple(
        item
        for item in result.candidates
        if item.recipe.position is not CarrierPosition.DIRECT
    )
    assert context_candidates
    assert all(item.extraction_cache_hit for item in context_candidates)


@pytest.mark.asyncio
async def test_candidate_evaluation_cache_survives_ranking_policy_change(
    tmp_path: Path,
) -> None:
    base = ShortUtterancePolicy(
        strategy=ShortUtteranceStrategy.CONTEXT_EXTRACT,
        candidate_count=2,
        minimum_pause_ms=100,
        minimum_edge_silence_ms=0,
        require_review_for_one_word=False,
        keep_candidates=True,
    )
    request = SpeechSynthesisRequest(text="Wren asked.", voice="nick")
    recipes = carrier_recipes(request.text, base, seed_material="chapter:select")
    cache = tmp_path / "candidate-cache"
    await synthesize_short_utterance(
        service=LongFakeSpeechService(),
        aligner=ExpectedTextAligner(),
        request=request,
        destination=tmp_path / "first.wav",
        recipes=recipes,
        policy=base,
        language="en",
        qa_directory=tmp_path / "qa-first",
        candidate_cache_directory=cache,
    )

    changed = replace(base, candidate_confidence_tolerance=0.1)
    aligner = ExpectedTextAligner()
    result = await synthesize_short_utterance(
        service=LongFakeSpeechService(),
        aligner=aligner,
        request=request,
        destination=tmp_path / "second.wav",
        recipes=recipes,
        policy=changed,
        language="en",
        qa_directory=tmp_path / "qa-second",
        candidate_cache_directory=cache,
    )

    assert base.evaluation_fingerprint == changed.evaluation_fingerprint
    assert base.selection_fingerprint != changed.selection_fingerprint
    assert aligner.calls == 0
    assert all(item.evaluation_cache_hit for item in result.candidates)


@pytest.mark.asyncio
async def test_candidate_pipeline_refines_detached_prefix_and_revalidates(
    tmp_path: Path,
) -> None:
    policy = ShortUtterancePolicy(
        strategy=ShortUtteranceStrategy.DIRECT,
        require_review_for_one_word=False,
        keep_candidates=True,
    )
    request = SpeechSynthesisRequest(text="Anyone touch him?", voice="caro")

    result = await synthesize_short_utterance(
        service=_DetachedSpeechService(),
        aligner=_RefinementAligner(),
        request=request,
        destination=tmp_path / "selected.wav",
        recipes=carrier_recipes(request.text, policy, seed_material="chapter:5"),
        policy=policy,
        language="en",
        qa_directory=tmp_path / "qa",
    )

    assert result.selected.acoustic_refined
    assert result.selected.acoustic is not None
    assert result.selected.acoustic.detached_prefix == ()
    assert result.selected.acoustic.leading_silence_ms <= 120
    assert wav_duration_seconds(tmp_path / "selected.wav") < 1.1


@pytest.mark.asyncio
async def test_candidate_pipeline_rejects_weak_final_phoneme(
    tmp_path: Path,
) -> None:
    policy = ShortUtterancePolicy(
        strategy=ShortUtteranceStrategy.DIRECT,
        candidate_count=1,
        minimum_edge_silence_ms=0,
        require_review_for_one_word=False,
        keep_candidates=True,
    )
    request = SpeechSynthesisRequest(text="Third.", voice="nick")

    with pytest.raises(BuildError, match="low_phoneme_confidence"):
        await synthesize_short_utterance(
            service=LongFakeSpeechService(),
            aligner=ExpectedTextAligner(),
            phoneme_aligner=_LowFinalConsonantAligner(),
            minimum_phoneme_confidence=0.2,
            request=request,
            destination=tmp_path / "selected.wav",
            recipes=carrier_recipes(request.text, policy, seed_material="chapter:3"),
            policy=policy,
            language="en-us",
            qa_directory=tmp_path / "qa",
        )

    report = (tmp_path / "qa" / "report.json").read_text(encoding="utf-8")
    assert '"symbol": "d"' in report
    assert '"phoneme_confidence": 0.1' in report


@pytest.mark.asyncio
async def test_phoneme_edge_can_clear_underestimated_whisper_suffix(
    tmp_path: Path,
) -> None:
    evaluation = make_candidate(
        tmp_path,
        index=3,
        position=CarrierPosition.MIDDLE,
        confidence=0.8,
        leading_ms=30,
        regions=(SpeechRegion(0.03, 0.61), SpeechRegion(0.65, 0.999)),
    )
    evaluation = replace(
        evaluation,
        accepted=False,
        reason_codes=("unexpected_suffix_speech",),
    )

    result = await _apply_phoneme_gate(
        evaluation,
        aligner=_StrongBoundaryPhonemeAligner(),
        target_text="You first in?",
        language="en-us",
        minimum_confidence=0.2,
        policy=ShortUtterancePolicy(maximum_extra_speech_ms=60),
    )

    assert result.accepted
    assert result.reason_codes == ()


@pytest.mark.asyncio
async def test_phoneme_edge_does_not_clear_speech_beyond_word_tail_cap(
    tmp_path: Path,
) -> None:
    evaluation = make_candidate(
        tmp_path,
        index=3,
        position=CarrierPosition.MIDDLE,
        confidence=0.8,
        leading_ms=30,
        regions=(SpeechRegion(0.03, 0.61), SpeechRegion(0.65, 1.01)),
    )
    evaluation = replace(
        evaluation,
        accepted=False,
        reason_codes=("unexpected_suffix_speech",),
    )

    result = await _apply_phoneme_gate(
        evaluation,
        aligner=_StrongBoundaryPhonemeAligner(),
        target_text="You first in?",
        language="en-us",
        minimum_confidence=0.2,
        policy=ShortUtterancePolicy(maximum_extra_speech_ms=60),
    )

    assert not result.accepted
    assert result.reason_codes == ("unexpected_suffix_speech",)


@pytest.mark.asyncio
async def test_strong_full_phoneme_path_can_clear_only_low_asr_confidence(
    tmp_path: Path,
) -> None:
    evaluation = make_candidate(
        tmp_path,
        index=3,
        position=CarrierPosition.DIRECT,
        confidence=0.1,
        leading_ms=30,
    )
    evaluation = replace(
        evaluation,
        accepted=False,
        reason_codes=("low_confidence",),
    )

    result = await _apply_phoneme_gate(
        evaluation,
        aligner=_StrongBoundaryPhonemeAligner(),
        target_text="Truth, Wren thought.",
        language="en-us",
        minimum_confidence=0.2,
        policy=ShortUtterancePolicy(),
    )

    assert result.accepted
    assert result.reason_codes == ()
    assert result.phoneme_path_confidence == pytest.approx(0.925)


@pytest.mark.asyncio
async def test_strong_one_word_boundary_can_clear_marginal_asr_confidence(
    tmp_path: Path,
) -> None:
    evaluation = make_candidate(
        tmp_path,
        index=1,
        position=CarrierPosition.DIRECT,
        confidence=0.53,
        leading_ms=30,
    )
    evaluation = replace(
        evaluation,
        accepted=False,
        reason_codes=("low_confidence",),
    )

    result = await _apply_phoneme_gate(
        evaluation,
        aligner=_OneWordBoundaryPhonemeAligner(),
        target_text="Yes.",
        language="en-us",
        minimum_confidence=0.2,
        policy=ShortUtterancePolicy(),
    )

    assert result.accepted
    assert result.reason_codes == ()
    assert result.phoneme_confidence == pytest.approx(0.95)
    assert result.phoneme_path_confidence == pytest.approx(0.3)


@pytest.mark.asyncio
async def test_phoneme_failure_rejects_only_its_candidate(tmp_path: Path) -> None:
    evaluation = make_candidate(
        tmp_path,
        index=1,
        position=CarrierPosition.DIRECT,
        confidence=0.9,
        leading_ms=30,
    )

    result = await _apply_phoneme_gate(
        evaluation,
        aligner=_TooShortPhonemeAligner(),
        target_text="Everybody did.",
        language="en-us",
        minimum_confidence=0.2,
        policy=ShortUtterancePolicy(),
    )

    assert not result.accepted
    assert result.reason_codes == ("phoneme_alignment_failed",)


@pytest.mark.asyncio
async def test_candidate_pipeline_rejects_every_prefixed_transcript(
    tmp_path: Path,
) -> None:
    policy = ShortUtterancePolicy(
        strategy=ShortUtteranceStrategy.CONTEXT_EXTRACT,
        candidate_count=2,
        minimum_pause_ms=0,
        require_review_for_one_word=False,
        keep_candidates=True,
    )
    request = SpeechSynthesisRequest(text="Wren asked.", voice="nick")

    with pytest.raises(BuildError, match="No short-utterance candidate"):
        await synthesize_short_utterance(
            service=LongFakeSpeechService(),
            aligner=ExpectedTextAligner(prefix="or"),
            request=request,
            destination=tmp_path / "selected.wav",
            recipes=carrier_recipes(request.text, policy, seed_material="chapter:1"),
            policy=policy,
            language="en",
            qa_directory=tmp_path / "qa",
        )

    assert not (tmp_path / "selected.wav").exists()
    assert (tmp_path / "qa" / "report.json").is_file()


@pytest.mark.asyncio
async def test_one_word_candidate_stops_for_review_without_committing(
    tmp_path: Path,
) -> None:
    policy = ShortUtterancePolicy(
        strategy=ShortUtteranceStrategy.CONTEXT_EXTRACT,
        candidate_count=2,
        minimum_pause_ms=0,
        minimum_edge_silence_ms=0,
        require_review_for_one_word=True,
        keep_candidates=True,
    )
    request = SpeechSynthesisRequest(text="No.", voice="caro")

    with pytest.raises(BuildError, match="requires listening review"):
        await synthesize_short_utterance(
            service=LongFakeSpeechService(),
            aligner=ExpectedTextAligner(),
            request=request,
            destination=tmp_path / "selected.wav",
            recipes=carrier_recipes(request.text, policy, seed_material="chapter:2"),
            policy=policy,
            language="en",
            qa_directory=tmp_path / "qa",
        )

    assert not (tmp_path / "selected.wav").exists()
    assert (tmp_path / "qa" / "report.json").is_file()
    review = tmp_path / "qa" / "listening-review.toml"
    assert review.is_file()

    review.write_text(
        review.read_text(encoding="utf-8").replace(
            'status = "pending"', 'status = "pass"'
        ),
        encoding="utf-8",
    )
    result = await synthesize_short_utterance(
        service=LongFakeSpeechService(),
        aligner=ExpectedTextAligner(),
        request=request,
        destination=tmp_path / "selected.wav",
        recipes=carrier_recipes(request.text, policy, seed_material="chapter:2"),
        policy=policy,
        language="en",
        qa_directory=tmp_path / "qa",
    )

    assert (tmp_path / "selected.wav").is_file()
    assert result.review_required is False


@pytest.mark.asyncio
async def test_mlx_aligner_is_lazy_local_and_does_not_prompt_expected_text(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "speech.wav"
    expected_audio = str(audio)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"test")
    _write_tone_with_silence(audio)

    class _FakeMlx:
        def __init__(self) -> None:
            self.options: dict[str, object] = {}

        def transcribe(self, audio: object, **options: object) -> Mapping[str, object]:
            assert audio == expected_audio
            self.options = options
            return {
                "segments": [
                    {
                        "start": 0.2,
                        "end": 0.7,
                        "avg_logprob": -0.2,
                        "compression_ratio": 1.0,
                        "no_speech_prob": 0.01,
                        "temperature": 0.0,
                        "words": [
                            {
                                "word": " Wren",
                                "start": 0.2,
                                "end": 0.45,
                                "probability": 0.9,
                            },
                            {
                                "word": " asked.",
                                "start": 0.45,
                                "end": 0.7,
                                "probability": 0.8,
                            },
                        ],
                    }
                ]
            }

    fake = _FakeMlx()
    aligner = MlxWhisperAligner(model=str(model))
    aligner._module = fake

    result = await aligner.align(audio, "Or Wren asked.", language="en-US")

    assert tuple(token.text for token in result.tokens) == ("wren", "asked")
    assert fake.options["path_or_hf_repo"] == str(model)
    assert fake.options["word_timestamps"] is True
    assert fake.options["condition_on_previous_text"] is False
    assert fake.options["language"] == "en"
    assert "initial_prompt" not in fake.options
    assert result.speech_regions


@pytest.mark.asyncio
async def test_mlx_aligner_uses_prompt_only_to_refine_an_exact_authority_pass(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "speech.wav"
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"test")
    _write_tone_with_silence(audio)

    class _FakeMlx:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def transcribe(self, audio: object, **options: object) -> Mapping[str, object]:
            del audio
            self.calls.append(options)
            prompted = "initial_prompt" in options
            start = 0.24 if prompted else 0.20
            return {
                "text": " Wren asked.",
                "language": "en",
                "segments": [
                    {
                        "start": start,
                        "end": 0.7,
                        "avg_logprob": -0.2,
                        "compression_ratio": 1.0,
                        "no_speech_prob": 0.01,
                        "temperature": 0.0,
                        "words": [
                            {
                                "word": " Wren",
                                "start": start,
                                "end": 0.45,
                                "probability": 0.9,
                            },
                            {
                                "word": " asked.",
                                "start": 0.45,
                                "end": 0.7,
                                "probability": 0.8,
                            },
                        ],
                    }
                ],
            }

    fake = _FakeMlx()
    aligner = MlxWhisperAligner(model=str(model))
    aligner._module = fake

    result = await aligner.align(audio, "Wren asked.", language="en")

    assert len(fake.calls) == 2
    assert "initial_prompt" not in fake.calls[0]
    assert fake.calls[1]["initial_prompt"] == "Wren asked."
    assert result.timing_source == "prompted_exact_match"
    assert result.tokens[0].start_seconds == 0.24


@pytest.mark.asyncio
async def test_mlx_aligner_preserves_malformed_words_as_rejection_evidence(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "speech.wav"
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"test")
    _write_tone_with_silence(audio)

    class _FakeMlx:
        def transcribe(self, audio: object, **options: object) -> Mapping[str, object]:
            del audio, options
            return {
                "segments": [
                    {
                        "start": 0.2,
                        "end": 0.7,
                        "avg_logprob": -0.2,
                        "compression_ratio": 1.0,
                        "no_speech_prob": 0.01,
                        "temperature": 0.0,
                        "words": [
                            {
                                "word": " Wren",
                                "start": 0.2,
                                "end": 0.45,
                                "probability": 0.9,
                            },
                            {"word": " hidden", "start": "bad", "end": 0.5},
                            {
                                "word": " asked.",
                                "start": 0.45,
                                "end": 0.7,
                                "probability": 0.8,
                            },
                        ],
                    }
                ]
            }

    aligner = MlxWhisperAligner(model=str(model), prompted_timing=False)
    aligner._module = _FakeMlx()
    result = await aligner.align(audio, "Wren asked.", language="en")
    decision = validate_extracted_alignment(
        result,
        target_text="Wren asked.",
        minimum_confidence=0.2,
        maximum_extra_speech_ms=60,
        minimum_duration_seconds=0.1,
        maximum_duration_seconds=2.0,
    )

    assert "segment_0_word_1_timing_missing" in result.issues
    assert decision.accepted is False
    assert "segment_0_word_1_timing_missing" in decision.reason_codes


@pytest.mark.parametrize(
    "field,value",
    [
        ("maximum_words", 0),
        ("candidate_count", 0),
        ("candidate_count", 0.5),
        ("pre_roll_ms", True),
        ("carrier_positions", ()),
        ("minimum_alignment_confidence", 1.1),
        ("alignment_timeout_seconds", 0),
        ("maximum_edge_silence_ms", -1),
        ("alignment_backend", ""),
        ("alignment_aliases", (("two words", ("x",)),)),
        ("alignment_aliases", (("x", ()),)),
        ("alignment_aliases", (("x", ("two words",)),)),
    ],
)
def test_short_utterance_policy_rejects_unusable_settings(
    field: str, value: object
) -> None:
    with pytest.raises(ValidationError):
        replace(ShortUtterancePolicy(), **{field: value})


def test_phoneme_cache_round_trips_and_rejects_changed_identity_or_corruption(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "selected.wav"
    audio.write_bytes(b"first take")
    result = PhonemeAlignmentResult(
        phonemes=(PhonemeToken("a", 0, 0.2, 0.9),),
        backend="test",
        model="local",
        fingerprint="abc",
        language="en",
    )

    def read() -> PhonemeAlignmentResult | None:
        return short_synthesis._read_phoneme_cache(
            tmp_path,
            audio=audio,
            aligner_fingerprint="abc",
            target_text="A",
            language="en",
        )

    assert read() is None
    short_synthesis._write_phoneme_cache(
        tmp_path,
        audio=audio,
        aligner_fingerprint="abc",
        target_text="A",
        language="en",
        result=result,
    )
    assert read() == result
    (path,) = tmp_path.rglob("*.json")
    stored = path.read_bytes()
    for field, value in (
        ("key", "other"),
        ("phonemes.0.confidence", True),
        ("issues", 4),
    ):
        path.write_bytes(stored)
        change_json_field(path, field, value)
        assert read() is None
    path.write_bytes(stored)
    audio.write_bytes(b"different take")
    assert read() is None


@pytest.mark.parametrize(
    "token,reason",
    [
        (AlignmentToken("no", math.nan, 0.2, 0.9), "nonfinite_token_timing"),
        (AlignmentToken("no", 0.2, 0.1, 0.9), "invalid_token_timing"),
        (AlignmentToken("no", -0.1, 0.2, 0.9), "nonmonotonic_token_timing"),
        (AlignmentToken("no", 0.1, 0.2, 1.1), "invalid_token_confidence"),
        (AlignmentToken("no", 0.1, 0.2, None), "confidence_missing"),
        (AlignmentToken("no", 0.1, 0.2, 0.3), "low_confidence"),
        (AlignmentToken("no thanks", 0.1, 0.2, 0.9), "carrier_transcript_mismatch"),
    ],
)
def test_carrier_gate_reports_unusable_word_evidence(
    token: AlignmentToken, reason: str
) -> None:
    decision = validate_carrier_alignment(
        replace(_result(), tokens=(token,)),
        expected_text="no",
        target_text="no",
        minimum_confidence=0.75,
    )
    assert not decision.accepted
    assert reason in decision.reason_codes


@pytest.mark.parametrize(
    "segment,reason",
    [
        (AlignmentSegment(float("inf"), 1), "nonfinite_segment_timing"),
        (AlignmentSegment(0.1, 0.1), "invalid_segment_timing"),
        (
            AlignmentSegment(0, 1, average_log_probability=-1.1),
            "low_segment_log_probability",
        ),
        (
            AlignmentSegment(0, 1, compression_ratio=2.5),
            "high_segment_compression_ratio",
        ),
        (
            AlignmentSegment(0, 1, no_speech_probability=0.7),
            "high_no_speech_probability",
        ),
    ],
)
def test_carrier_gate_applies_whisper_segment_evidence(
    segment: AlignmentSegment, reason: str
) -> None:
    decision = validate_carrier_alignment(
        replace(_result("no"), segments=(segment,)),
        expected_text="no",
        target_text="no",
        minimum_confidence=0.75,
    )
    assert not decision.accepted
    assert decision.reason_codes == (reason,)


@pytest.mark.parametrize(
    "target,words,reason",
    [
        ("", ("no",), "empty_target"),
        ("please", ("no",), "target_missing"),
        ("yes", ("yes", "please") * 3, "probable_repetition_loop"),
    ],
)
def test_carrier_gate_requires_a_distinct_target(
    target: str, words: tuple[str, ...], reason: str
) -> None:
    decision = validate_carrier_alignment(
        _result(*words),
        expected_text=" ".join(words),
        target_text=target,
        minimum_confidence=0.75,
    )
    assert reason in decision.reason_codes
    assert not decision.accepted


@pytest.mark.parametrize(
    "confidence,minimum_duration,regions,reason",
    [
        (None, 0.1, (), "confidence_missing"),
        (0.9, 0.5, (), "duration_too_short"),
        (0.9, 0.1, (SpeechRegion(0.5, 0.8),), "unexpected_suffix_speech"),
    ],
)
def test_extracted_speech_requires_confidence_duration_and_clean_tail(
    confidence: float | None,
    minimum_duration: float,
    regions: tuple[SpeechRegion, ...],
    reason: str,
) -> None:
    decision = validate_extracted_alignment(
        _result("no", confidence=confidence, regions=regions),
        target_text="no",
        minimum_confidence=0.5,
        maximum_extra_speech_ms=50,
        minimum_duration_seconds=minimum_duration,
        maximum_duration_seconds=2,
    )
    assert not decision.accepted
    assert decision.reason_codes == (reason,)


def test_listening_approval_binds_schema_report_candidate_and_audio(
    tmp_path: Path,
) -> None:
    selected = make_candidate(
        tmp_path,
        index=1,
        position=CarrierPosition.DIRECT,
        confidence=0.9,
        leading_ms=30,
    )
    assert selected.full_audio is not None
    _write_tone_with_silence(selected.full_audio)
    report = tmp_path / "report.json"
    report.write_text("{}")
    assert not short_synthesis._review_is_approved(None, selected)
    assert not short_synthesis._review_is_approved(report, selected)
    review = tmp_path / "listening-review.toml"
    report.write_text('{"revision":2}')
    assert not short_synthesis._review_is_approved(report, selected)
    approved = review.read_text().replace('"pending"', '"pass"')
    for old, new, message in (
        ('"pass"', '"rejected"', "not approved"),
        ("schema_version = 1", "schema_version = 2", "schema is invalid"),
        (sha256_file(report), "0" * 64, "match its report"),
        ("selected_candidate = 1", "selected_candidate = 2", "different candidate"),
        (sha256_file(selected.full_audio), "f" * 64, "match selected audio"),
        ("schema_version = 1", "[", "Cannot read"),
    ):
        review.write_text(approved.replace(old, new))
        with pytest.raises(BuildError, match=message):
            short_synthesis._review_is_approved(report, selected)
    review.write_text(approved)
    assert short_synthesis._review_is_approved(report, selected)


@pytest.mark.parametrize(
    "field",
    [
        "alignment_timeout_seconds",
        "maximum_segment_compression_ratio",
        "minimum_segment_average_log_probability",
        "join_inspection_window_seconds",
        "hallucination_silence_threshold",
    ],
)
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_policy_rejects_nonfinite_settings_at_construction(
    field: str, value: float
) -> None:
    with pytest.raises(ValidationError, match=field):
        replace(ShortUtterancePolicy(), **{field: value})


def test_policy_preserves_persisted_stage_fingerprints() -> None:
    policy = ShortUtterancePolicy(
        candidate_count=7,
        carrier_positions=(CarrierPosition.DIRECT,),
        pre_roll_ms=12,
        maximum_edge_silence_ms=151,
        candidate_confidence_tolerance=0.125,
        join_inspection_window_seconds=2.5,
    )
    assert (
        policy.fingerprint,
        policy.generation_fingerprint,
        policy.extraction_fingerprint,
        policy.evaluation_fingerprint,
        policy.selection_fingerprint,
        policy.join_fingerprint,
    ) == (
        "ebc140c63a88dc32267a564e9e75c3818008c7dfeb88197bd8d336df70dfe997",
        "f928238bc3c0eafe60dddd93eea2bf030631943ec8752fb78f4c6940c7a4b5a3",
        "6f66ece941b3264e9683a8db27290a297e2a75599ce08440ae2a8a9af9404cea",
        "3ee53e5faf3835ff1e0b8b1bdf450a92f568b98da2158da068b7a9af17e23b55",
        "8c83759e6b1304bb27b2f364ff05fb2e1bb654f3ff987695ef59912ad53699b0",
        "b7b27dc823c0d6bd132761e12d38c06e6d7459a8197bc215bd640319827d6ec6",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"accepted": "false"},
        {"accepted": True, "reason_codes": ["low_confidence"]},
        {"accepted": False, "reason_codes": []},
        {"reason_codes": "error"},
        {"reason_codes": [1]},
        {"acoustic_refined": "false"},
        {"confidence": math.nan},
        {"confidence": 1.5},
        {"crop": "invalid"},
        {"acoustic": []},
        {"signal_quality": {"peak_dbfs": "unknown"}},
    ],
)
async def test_invalid_cached_decisions_recompute_and_return_durable_audio(
    tmp_path: Path, changes: dict[str, object]
) -> None:
    policy = ShortUtterancePolicy(
        strategy=ShortUtteranceStrategy.CONTEXT_EXTRACT,
        candidate_count=2,
        minimum_pause_ms=100,
        minimum_edge_silence_ms=0,
        require_review_for_one_word=False,
    )
    request = SpeechSynthesisRequest(text="Wren asked.", voice="nick")
    recipes = carrier_recipes(request.text, policy, seed_material="chapter:stages")
    cache = tmp_path / "cache"

    async def render(
        destination: Path, aligner: ExpectedTextAligner, qa: Path | None
    ) -> short_synthesis.ShortUtteranceSelection:
        return await synthesize_short_utterance(
            service=LongFakeSpeechService(),
            aligner=aligner,
            request=request,
            destination=destination,
            recipes=recipes,
            policy=policy,
            language="en",
            qa_directory=qa,
            candidate_cache_directory=cache,
        )

    first = await render(
        tmp_path / "original.wav", ExpectedTextAligner(), tmp_path / "qa"
    )
    assert first.selected.full_audio is not None and first.selected.full_audio.is_file()
    assert first.selected.extracted_audio == tmp_path / "original.wav"
    entries = list((cache / "evaluations").rglob("*.json"))
    assert entries
    for entry in entries:
        raw = json.loads(entry.read_bytes())
        entry.write_text(json.dumps(raw | changes))
    aligner = ExpectedTextAligner()
    destination = tmp_path / "selected.wav"
    result = await render(destination, aligner, None)
    assert aligner.calls > 0
    assert all(not item.evaluation_cache_hit for item in result.candidates)
    assert result.selected.extracted_audio == destination
    assert destination.read_bytes() == (tmp_path / "original.wav").read_bytes()
    assert result.report is None
    for item in result.candidates:
        assert item.full_audio is None and item.initial_extracted_audio is None
        assert item.extracted_audio == (
            destination if item is result.selected else None
        )
