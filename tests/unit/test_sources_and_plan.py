from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from yakbox.audiobook import planner
from yakbox.audiobook.backend import BackendSession
from yakbox.audiobook.build import execute_prepared, prepare_build
from yakbox.audiobook.manifest import load_manifest
from yakbox.audiobook.planner import plan_audiobook, shard_plan
from yakbox.audiobook.repairs import ApprovedRepair
from yakbox.audiobook.sources import (
    AttributionContextPosition,
    AttributionTagKind,
    ChunkBoundary,
    Pause,
    SpeechSegment,
    apply_pronunciations,
    audit_pronunciations,
    chunk_text,
    normalize_sources,
    plan_text_chunks,
)
from yakbox.contracts import schema_uri
from yakbox.errors import BuildError, ValidationError


def _write_routed_workspace(
    tmp_path: Path,
    source_text: str,
    *,
    assistance: str = "warn",
    mara_cfg_weight: float = 0.3,
) -> Path:
    (tmp_path / "book.md").write_text(source_text, encoding="utf-8")
    for name in ("narrator", "mara", "wren"):
        (tmp_path / f"{name}.wav").write_bytes(name.encode())
    manifest_path = tmp_path / "yakbox.toml"
    manifest_path.write_text(
        '"$schema" = "https://yakbox.dev/schemas/audiobook-manifest-v1.schema.json"\n'
        'schema_version = 1\nsources = ["book.md"]\n'
        '[book]\ntitle = "Routed Book"\n'
        '[voices.narrator]\ndisplay_name = "Narrator"\n'
        'reference_audio = "narrator.wav"\n'
        '[voices.mara]\ndisplay_name = "Mara"\n'
        'reference_audio = "mara.wav"\n'
        '[voices.wren]\ndisplay_name = "Wren (male)"\n'
        'reference_audio = "wren.wav"\n'
        '[profiles.narrator]\nbackend = "chatterbox-local"\n'
        'voice = "narrator"\ndevice = "cpu"\n'
        '[profiles.mara]\nbackend = "chatterbox-local"\n'
        'voice = "mara"\ndevice = "cpu"\n'
        '[profiles.wren]\nbackend = "chatterbox-local"\n'
        'voice = "wren"\ndevice = "cpu"\n'
        '[characters.narrator]\nprofile = "narrator"\n'
        '[characters.mara]\nprofile = "mara"\n'
        f"cfg_weight = {mara_cfg_weight}\nexaggeration = 0.7\nseed = 17\n"
        '[characters.wren]\ndisplay_name = "Wren"\nprofile = "wren"\n'
        "[dialogue]\n"
        f'attribution_assistance = "{assistance}"\n'
        "short_utterance_words = 3\n"
        '[targets.default]\nprofile = "narrator"\nchunk_chars = 500\n',
        encoding="utf-8",
    )
    return manifest_path


def test_normalizes_directives_and_pronunciations(book_workspace: Path) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    document = normalize_sources(
        manifest.sources,
        pronunciations=manifest.pronunciations,
        max_pause_ms=manifest.max_pause_ms,
    )

    assert len(document.chapters) == 1
    assert any(isinstance(item, Pause) for item in document.chapters[0].segments)
    spoken = " ".join(
        item.text
        for item in document.chapters[0].segments
        if isinstance(item, SpeechSegment)
    )
    assert "brief opening" in spoken


def test_pronunciation_audit_reports_usage_locations_and_shadowing(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text("# One\n\nNew York and unused text.\n", encoding="utf-8")
    pronunciations = tmp_path / "pronunciations.toml"
    pronunciations.write_text(
        "schema_version = 1\n\n"
        '[[terms]]\nwritten = "New York"\nspoken = "New York City"\n'
        'status = "approved"\nenabled = true\npriority = 10\n\n'
        '[[terms]]\nwritten = "York"\nspoken = "Yorkshire"\n'
        'status = "approved"\nenabled = true\n\n'
        '[[terms]]\nwritten = "missing"\nspoken = "present"\n'
        'status = "approved"\nenabled = true\n',
        encoding="utf-8",
    )

    audit = audit_pronunciations((source,), pronunciations)

    by_written = {rule.written: rule for rule in audit.rules}
    assert by_written["New York"].applied == 1
    assert by_written["New York"].locations[0].start_line == 3
    assert by_written["York"].matches == 1
    assert by_written["York"].shadowed == 1
    assert by_written["missing"].unused
    assert audit.unused_rules == 1
    assert audit.shadowed_matches == 1


def test_exclude_only_and_omitted_markdown(tmp_path: Path) -> None:
    source = tmp_path / "chapter.md"
    source.write_text(
        "# Test\n\n"
        "Speak [the label](https://example.com), but not `code`.\n\n"
        "<!-- yakbox:speech:exclude:start -->hidden"
        "<!-- yakbox:speech:exclude:end -->"
        "<!-- yakbox:speech:only:start -->spoken alternate"
        "<!-- yakbox:speech:only:end -->\n",
        encoding="utf-8",
    )
    document = normalize_sources((source,))
    spoken = " ".join(
        item.text
        for item in document.chapters[0].segments
        if isinstance(item, SpeechSegment)
    )
    assert "the label" in spoken
    assert "https" not in spoken
    assert "code" not in spoken
    assert "hidden" not in spoken
    assert "spoken alternate" in spoken


def test_rejects_unbalanced_directive(tmp_path: Path) -> None:
    source = tmp_path / "bad.md"
    source.write_text(
        "<!-- yakbox:speech:exclude:start -->never closes", encoding="utf-8"
    )
    with pytest.raises(ValidationError, match="unclosed"):
        normalize_sources((source,))


def test_pause_is_standalone_and_source_lines_survive_exclusion(
    tmp_path: Path,
) -> None:
    source = tmp_path / "chapter.md"
    source.write_text(
        "# Test\n\n"
        "<!-- yakbox:speech:exclude:start -->\n"
        "hidden\n"
        "over lines\n"
        "<!-- yakbox:speech:exclude:end -->\n\n"
        "<!-- yakbox:speech:pause ms=250 -->\n\n"
        "Spoken on line nine.\n",
        encoding="utf-8",
    )
    chapter = normalize_sources((source,)).chapters[0]

    pause = next(item for item in chapter.segments if isinstance(item, Pause))
    spoken = next(item for item in chapter.segments if isinstance(item, SpeechSegment))
    assert pause.milliseconds == 250
    assert pause.source.start_line == 8
    assert spoken.source.start_line == 10


def test_rejects_inline_or_malformed_pause_directives(tmp_path: Path) -> None:
    source = tmp_path / "bad.md"
    source.write_text(
        "# Bad\n\nText <!-- yakbox:speech:pause ms=10 --> inline.",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="own line"):
        normalize_sources((source,))

    source.write_text(
        "# Bad\n\n<!-- yakbox:speech:pause milliseconds=10 -->",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="malformed"):
        normalize_sources((source,))


def test_speaker_directive_routes_dialogue_and_narrates_attribution(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        "# One\n\nNarration before the argument.\n\n"
        "<!-- yakbox:speech:speaker name=wren -->\n\n"
        '"Mara, step away from the console," Wren said.\n\n'
        "Narration resumes after Wren speaks.\n",
        encoding="utf-8",
    )

    document = normalize_sources((source,))
    speech = tuple(
        item
        for item in document.chapters[0].segments
        if isinstance(item, SpeechSegment)
    )

    assert [item.speaker for item in speech] == [
        "narrator",
        "wren",
        "narrator",
        "narrator",
    ]
    assert [item.speaker_explicit for item in speech] == [
        False,
        True,
        False,
        False,
    ]
    assert [item.text for item in speech[1:3]] == [
        "Mara, step away from the console,",
        "Wren said.",
    ]
    assert speech[1].source.start_line == 7


def test_narrator_directive_can_override_profile_without_splitting_dialogue(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        "# One\n\n"
        "<!-- yakbox:speech:speaker name=narrator profile=narrator-retry -->\n\n"
        '"No cameras," the clerk said.\n\nNarration resumes.\n',
        encoding="utf-8",
    )

    document = normalize_sources((source,))
    speech = tuple(
        item
        for item in document.chapters[0].segments
        if isinstance(item, SpeechSegment)
    )

    assert [item.text for item in speech] == [
        '"No cameras," the clerk said.',
        "Narration resumes.",
    ]
    assert [item.speaker for item in speech] == ["narrator", "narrator"]
    assert [item.profile_override for item in speech] == ["narrator-retry", None]


def test_character_directive_can_override_attribution_profile(tmp_path: Path) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        "# One\n\n"
        "<!-- yakbox:speech:speaker name=liora profile=liora-retry "
        "narrator_profile=narrator-retry -->\n\n"
        '"Quill," Liora said.\n',
        encoding="utf-8",
    )

    speech = tuple(
        item
        for item in normalize_sources((source,)).chapters[0].segments
        if isinstance(item, SpeechSegment)
    )

    assert [item.text for item in speech] == ["Quill,", "Liora said."]
    assert [item.speaker for item in speech] == ["liora", "narrator"]
    assert [item.profile_override for item in speech] == [
        "liora-retry",
        "narrator-retry",
    ]


def test_routed_dialogue_splits_action_tags_and_multiple_quotes(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        "# One\n\n"
        "<!-- yakbox:speech:speaker name=mara -->\n\n"
        "Mara faced him. “No,” Mara said. “I will not leave.”\n\n"
        "<!-- yakbox:speech:speaker name=wren -->\n\n"
        "This entire unquoted turn belongs to Wren.\n\n"
        "<!-- yakbox:speech:speaker name=mara -->\n\n"
        "“An unmatched quote remains one character turn.\n",
        encoding="utf-8",
    )

    speech = tuple(
        item
        for item in normalize_sources((source,)).chapters[0].segments
        if isinstance(item, SpeechSegment)
    )

    assert [item.speaker for item in speech] == [
        "narrator",
        "mara",
        "narrator",
        "mara",
        "wren",
        "mara",
    ]
    assert [item.text for item in speech[:4]] == [
        "Mara faced him.",
        "No,",
        "Mara said.",
        "I will not leave.",
    ]
    assert speech[4].speaker_explicit
    assert speech[5].speaker_explicit


def test_routed_dialogue_can_strip_tags_and_keep_action_prose(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        "# One\n\n"
        "<!-- yakbox:speech:speaker name=wren -->\n\n"
        "Wren crossed the room. “No,” Wren said. "
        "“What could be doing that?” Wren asked. He tapped the panel. "
        "“Some kind of magic?”\n\n"
        "<!-- yakbox:speech:speaker name=wren -->\n\n"
        "Wren asked, “Ready?” He tapped the panel.\n",
        encoding="utf-8",
    )

    retained = normalize_sources((source,))
    stripped = normalize_sources(
        (source,),
        strip_attribution_tags=True,
    )
    speech = tuple(
        item
        for item in stripped.chapters[0].segments
        if isinstance(item, SpeechSegment)
    )

    assert [item.speaker for item in speech] == [
        "narrator",
        "wren",
        "narrator",
        "wren",
        "wren",
        "narrator",
    ]
    assert [item.text for item in speech] == [
        "Wren crossed the room.",
        "No. What could be doing that?",
        "He tapped the panel.",
        "Some kind of magic?",
        "Ready?",
        "He tapped the panel.",
    ]
    assert all("asked" not in item.text and "said" not in item.text for item in speech)
    assert stripped.sha256 != retained.sha256


def test_tag_stripping_does_not_rewrite_narrator_dialogue(tmp_path: Path) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        '# One\n\n"What happened?" Wren asked.\n',
        encoding="utf-8",
    )

    speech = tuple(
        item
        for item in normalize_sources(
            (source,),
            strip_attribution_tags=True,
        )
        .chapters[0]
        .segments
        if isinstance(item, SpeechSegment)
    )

    assert [(item.speaker, item.text) for item in speech] == [
        ("narrator", '"What happened?" Wren asked.')
    ]


def test_expressive_attribution_tags_preserve_silent_context_or_narration(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        "# One\n\n"
        "<!-- yakbox:speech:speaker name=wren -->\n\n"
        '"Leave," Wren snapped. "Now."\n',
        encoding="utf-8",
    )

    contextual = tuple(
        item
        for item in normalize_sources(
            (source,),
            strip_attribution_tags=True,
        )
        .chapters[0]
        .segments
        if isinstance(item, SpeechSegment)
    )
    narrated = tuple(
        item
        for item in normalize_sources(
            (source,),
            strip_attribution_tags=True,
            expressive_tag_handling="narrate",
        )
        .chapters[0]
        .segments
        if isinstance(item, SpeechSegment)
    )
    discarded = tuple(
        item
        for item in normalize_sources(
            (source,),
            strip_attribution_tags=True,
            expressive_tag_handling="strip",
        )
        .chapters[0]
        .segments
        if isinstance(item, SpeechSegment)
    )

    assert [(item.speaker, item.text) for item in contextual] == [
        ("wren", "Leave. Now.")
    ]
    assert contextual[0].attribution_context[0].text == "Wren snapped."
    assert contextual[0].attribution_context[0].kind is AttributionTagKind.EXPRESSIVE
    assert [(item.speaker, item.text) for item in narrated] == [
        ("wren", "Leave,"),
        ("narrator", "Wren snapped."),
        ("wren", "Now."),
    ]
    assert discarded[0].attribution_context == ()


def test_pure_attribution_is_retained_as_hidden_context(tmp_path: Path) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        '# One\n\n<!-- yakbox:speech:speaker name=wren -->\n\n"No," Wren said.\n',
        encoding="utf-8",
    )

    speech = next(
        item
        for item in normalize_sources(
            (source,),
            strip_attribution_tags=True,
        )
        .chapters[0]
        .segments
        if isinstance(item, SpeechSegment)
    )

    assert speech.text == "No."
    assert speech.attribution_context[0].kind is AttributionTagKind.PURE
    assert speech.attribution_context[0].text == "Wren said."
    assert speech.attribution_context[0].position is AttributionContextPosition.AFTER


def test_hidden_attribution_context_is_planned_without_exposing_text(
    tmp_path: Path,
) -> None:
    manifest_path = _write_routed_workspace(
        tmp_path,
        '# One\n\n<!-- yakbox:speech:speaker name=wren -->\n\n"No," Wren said.\n',
    )
    manifest = load_manifest(manifest_path)
    document = normalize_sources(
        manifest.sources,
        strip_attribution_tags=True,
    )

    plan = plan_audiobook(manifest, document)
    synthesis = next(node for node in plan.nodes if node.stage.value == "synthesize")
    short_index = synthesis.chunks.index("No.")
    context = synthesis.chunk_attribution_contexts[short_index][0]
    serialized = plan.to_dict(root=tmp_path)

    assert context.text == "Wren said."
    assert context.position is AttributionContextPosition.AFTER
    assert "Wren said." not in json.dumps(serialized)
    chunk = cast(
        list[dict[str, object]],
        cast(list[dict[str, object]], serialized["nodes"])[0]["chunks"],
    )[short_index]
    assert (
        cast(list[dict[str, object]], chunk["attribution_context"])[0]["position"]
        == "after"
    )


def test_interrupted_dialogue_tag_preserves_single_sentence_punctuation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        "# One\n\n<!-- yakbox:speech:speaker name=wren -->\n\n"
        '"If you think," Wren said, "that I am leaving, you are wrong."\n',
        encoding="utf-8",
    )

    speech = tuple(
        item
        for item in normalize_sources((source,), strip_attribution_tags=True)
        .chapters[0]
        .segments
        if isinstance(item, SpeechSegment)
    )

    assert [(item.speaker, item.text) for item in speech] == [
        ("wren", "If you think that I am leaving, you are wrong.")
    ]
    assert speech[0].attribution_context[0].text == "Wren said,"


def test_first_attribution_can_be_retained_for_each_speaker_and_scene(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        "# One\n\n"
        "<!-- yakbox:speech:speaker name=wren -->\n\n"
        '"No," Wren said.\n\n'
        "<!-- yakbox:speech:speaker name=wren -->\n\n"
        '"Stay," Wren said.\n\n'
        "---\n\n"
        "<!-- yakbox:speech:speaker name=wren -->\n\n"
        '"Again," Wren said.\n',
        encoding="utf-8",
    )

    speech = tuple(
        item
        for item in normalize_sources(
            (source,),
            strip_attribution_tags=True,
            retain_first_attribution_per_scene=True,
        )
        .chapters[0]
        .segments
        if isinstance(item, SpeechSegment)
    )

    assert [(item.speaker, item.text) for item in speech] == [
        ("wren", "No,"),
        ("narrator", "Wren said."),
        ("wren", "Stay."),
        ("wren", "Again,"),
        ("narrator", "Wren said."),
    ]


def test_untagged_turn_does_not_consume_first_attribution_retention(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        "# One\n\n"
        "<!-- yakbox:speech:speaker name=wren -->\n\n"
        '"No."\n\n'
        "<!-- yakbox:speech:speaker name=wren -->\n\n"
        '"Stay," Wren said.\n',
        encoding="utf-8",
    )

    speech = tuple(
        item
        for item in normalize_sources(
            (source,),
            strip_attribution_tags=True,
            retain_first_attribution_per_scene=True,
        )
        .chapters[0]
        .segments
        if isinstance(item, SpeechSegment)
    )

    assert [(item.speaker, item.text) for item in speech] == [
        ("wren", "No."),
        ("wren", "Stay,"),
        ("narrator", "Wren said."),
    ]


def test_reviewed_dialogue_routes_assign_sidecar_speakers(tmp_path: Path) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        '# One\n\n"What could be doing that?" Wren asked. "Magic?"\n',
        encoding="utf-8",
    )
    routes = tmp_path / "dialogue-routes.toml"
    routes.write_text(
        '"$schema" = "https://yakbox.dev/schemas/dialogue-routes-v1.schema.json"\n'
        "schema_version = 1\n\n"
        "[[routes]]\n"
        'source = "book.md"\n'
        "line = 3\n"
        'speaker = "wren"\n'
        'status = "approved"\n',
        encoding="utf-8",
    )

    speech = tuple(
        item
        for item in normalize_sources(
            (source,),
            strip_attribution_tags=True,
            dialogue_routes=routes,
        )
        .chapters[0]
        .segments
        if isinstance(item, SpeechSegment)
    )

    assert [(item.speaker, item.text) for item in speech] == [
        ("wren", "What could be doing that? Magic?")
    ]


def test_dialogue_routes_must_be_reviewed_and_match_a_paragraph(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text('# One\n\n"Ready?" Wren asked.\n', encoding="utf-8")
    routes = tmp_path / "dialogue-routes.toml"
    template = (
        '"$schema" = "https://yakbox.dev/schemas/dialogue-routes-v1.schema.json"\n'
        "schema_version = 1\n\n"
        "[[routes]]\n"
        'source = "book.md"\n'
        "line = {line}\n"
        'speaker = "wren"\n'
        'status = "{status}"\n'
    )
    routes.write_text(template.format(line=3, status="suggested"), encoding="utf-8")

    with pytest.raises(ValidationError, match="require review"):
        normalize_sources((source,), dialogue_routes=routes)

    routes.write_text(template.format(line=99, status="approved"), encoding="utf-8")
    with pytest.raises(ValidationError, match="does not match a spoken paragraph"):
        normalize_sources((source,), dialogue_routes=routes)


def test_routed_dialogue_preserves_internal_clause_and_sentence_boundaries(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        "# One\n\n"
        "<!-- yakbox:speech:speaker name=character-1 -->\n\n"
        '"Third," she said. "A maid found him. Rask was first uniform up."\n',
        encoding="utf-8",
    )

    speech = tuple(
        item
        for item in normalize_sources((source,)).chapters[0].segments
        if isinstance(item, SpeechSegment)
    )

    assert [item.text for item in speech] == [
        "Third,",
        "she said.",
        "A maid found him. Rask was first uniform up.",
    ]
    assert [item.boundary_after for item in speech] == [
        ChunkBoundary.CLAUSE,
        ChunkBoundary.SENTENCE,
        ChunkBoundary.PARAGRAPH,
    ]


def test_routed_dialogue_strips_only_paired_character_quote_delimiters(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        "# One\n\n"
        "<!-- yakbox:speech:speaker name=character-1 -->\n\n"
        "«Stay here.»\n\n"
        '"Quoted narration keeps its delimiters."\n',
        encoding="utf-8",
    )

    speech = tuple(
        item
        for item in normalize_sources((source,)).chapters[0].segments
        if isinstance(item, SpeechSegment)
    )

    assert [item.speaker for item in speech] == ["character-1", "narrator"]
    assert [item.text for item in speech] == [
        "Stay here.",
        '"Quoted narration keeps its delimiters."',
    ]


def test_speaker_directive_changes_document_identity_and_must_be_used(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text("# One\n\nSame words.\n", encoding="utf-8")
    narrator_hash = normalize_sources((source,)).sha256
    source.write_text(
        "# One\n\n<!-- yakbox:speech:speaker name=wren -->\n\nSame words.\n",
        encoding="utf-8",
    )
    assert normalize_sources((source,)).sha256 != narrator_hash

    source.write_text(
        "# One\n\n<!-- yakbox:speech:speaker name=wren -->\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match=r"book\.md:3:.*precede speech"):
        normalize_sources((source,))

    source.write_text(
        "# One\n\nText <!-- yakbox:speech:speaker name=wren --> inline.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="own line"):
        normalize_sources((source,))


@given(
    text=st.text(
        alphabet=st.sampled_from(tuple("abc ABC.?!,;")),
        min_size=1,
        max_size=500,
    ),
    maximum=st.integers(min_value=1, max_value=50),
)
def test_chunking_is_deterministic_and_never_exceeds_provider_limit(
    text: str,
    maximum: int,
) -> None:
    first = chunk_text(text, maximum)
    second = chunk_text(text, maximum)

    assert first == second
    assert all(chunk and len(chunk) <= maximum for chunk in first)


def test_chunking_does_not_split_combining_or_joiner_sequences() -> None:
    assert chunk_text("a\u0301b", 2) == ("a\u0301", "b")
    with pytest.raises(ValidationError, match="grapheme"):
        chunk_text("a\u0301", 1)
    with pytest.raises(ValidationError, match="grapheme"):
        chunk_text("👩\u200d💻", 2)
    with pytest.raises(ValidationError, match="grapheme"):
        chunk_text("🇺🇸X", 1)


@pytest.mark.parametrize("maximum", [3, 4, 5, 7])
def test_chunking_preserves_graphemes_after_many_hard_boundaries(maximum: int) -> None:
    text = "a\u0301b👩\u200d💻🇺🇸x" * 40
    chunks = chunk_text(text, maximum)

    assert "".join(chunks) == text
    assert all(len(chunk) <= maximum for chunk in chunks)
    assert all(not chunk.startswith(("\u0301", "\u200d", "💻")) for chunk in chunks)
    assert all("🇺🇸" in chunk for chunk in chunks if "🇺" in chunk or "🇸" in chunk)


def test_chunking_prioritizes_sentence_boundaries_over_later_words() -> None:
    chunks = plan_text_chunks("Alpha sentence. beta gamma delta epsilon", 28)

    assert chunks[0].text == "Alpha sentence."
    assert chunks[0].boundary is ChunkBoundary.SENTENCE


def test_plan_marks_short_narration_with_split_fingerprints(
    book_workspace: Path,
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    document = normalize_sources(
        manifest.sources,
        pronunciations=manifest.pronunciations,
    )

    plan = plan_audiobook(manifest, document)
    synthesis = next(node for node in plan.nodes if node.stage == "synthesize")
    serialized = plan.to_dict(root=manifest.root)
    nodes = cast(list[dict[str, object]], serialized["nodes"])
    chunks = cast(list[dict[str, object]], nodes[0]["chunks"])
    short_marker = cast(dict[str, object], chunks[2]["short_utterance"])

    assert synthesis.chunk_short_utterances[0] is None
    assert synthesis.chunk_short_utterances[1] is None
    assert synthesis.chunk_short_utterances[2] is not None
    assert synthesis.chunk_short_utterances[2].word_count == 3
    assert synthesis.chunk_short_utterances[2].generation_fingerprint == (
        manifest.short_utterances.generation_fingerprint
    )
    assert synthesis.chunk_short_utterances[2].extraction_fingerprint == (
        manifest.short_utterances.extraction_fingerprint
    )
    assert synthesis.chunk_short_utterances[2].evaluation_fingerprint == (
        manifest.short_utterances.evaluation_fingerprint
    )
    assert short_marker["reason"] == "word_count"


def test_whisper_qa_change_does_not_invalidate_synthesis(
    book_workspace: Path,
) -> None:
    manifest = load_manifest(book_workspace / "yakbox.toml")
    manifest = replace(
        manifest,
        whisper_qa=replace(manifest.whisper_qa, chapter_verification=True),
    )
    document = normalize_sources(
        manifest.sources,
        pronunciations=manifest.pronunciations,
    )
    original = plan_audiobook(manifest, document)
    changed = replace(
        manifest,
        whisper_qa=replace(
            manifest.whisper_qa,
            manuscript_aliases=(("asterion", ("asterian",)),),
        ),
    )
    revised = plan_audiobook(changed, document)
    original_synthesis = next(
        node for node in original.nodes if node.stage == "synthesize"
    )
    revised_synthesis = next(
        node for node in revised.nodes if node.stage == "synthesize"
    )
    original_verify = next(
        node for node in original.nodes if node.stage == "verify_manuscript"
    )
    revised_verify = next(
        node for node in revised.nodes if node.stage == "verify_manuscript"
    )

    assert original_synthesis.fingerprint == revised_synthesis.fingerprint
    assert original_verify.fingerprint != revised_verify.fingerprint


@pytest.mark.parametrize(
    ("term", "match"),
    [
        (
            'written = "word"\nspoken = "say"\nstatus = "unknown"\n',
            "invalid status",
        ),
        (
            'written = "word"\nspoken = "say"\nstatus = ["approved"]\n',
            "invalid status",
        ),
        (
            'written = "word"\nspoken = "say"\nstatus = "approved"\nmatch = []\n',
            "match must be",
        ),
        (
            'written = "word"\nspoken = "say"\nstatus = "approved"\ncase = {}\n',
            "case must be",
        ),
        (
            'written = "word"\nspoken = "say"\nstatus = "approved"\nmatch = "regex"\n',
            "match must be",
        ),
        (
            'written = "word"\nspoken = "say"\nstatus = "approved"\nenabled = "yes"\n',
            "enabled must be boolean",
        ),
        (
            'written = "word"\nspoken = "say"\nstatus = "approved"\nlanguage = 42\n',
            "language must be a non-empty string",
        ),
        (
            'written = "word"\nspoken = "say"\nstatus = "approved"\nnotes = 42\n',
            "notes must be a string",
        ),
    ],
)
def test_pronunciation_contract_rejects_ambiguous_values(
    tmp_path: Path,
    term: str,
    match: str,
) -> None:
    source = tmp_path / "book.md"
    source.write_text("# One\n\nA word.", encoding="utf-8")
    pronunciations = tmp_path / "pronunciations.toml"
    pronunciations.write_text(
        "schema_version = 1\n[[terms]]\n" + term,
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match=match):
        normalize_sources((source,), pronunciations=pronunciations)


def test_pronunciation_rules_require_utf8(tmp_path: Path) -> None:
    rules = tmp_path / "pronunciations.toml"
    rules.write_bytes(b"\xff")
    with pytest.raises(ValidationError, match="Cannot read pronunciation file"):
        apply_pronunciations("A word", rules)


def test_pronunciation_schema_version_cannot_be_a_boolean(tmp_path: Path) -> None:
    rules = tmp_path / "pronunciations.toml"
    rules.write_text("schema_version = true\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="requires schema_version"):
        apply_pronunciations("A word", rules)


def test_direct_pronunciations_match_decomposed_unicode(tmp_path: Path) -> None:
    rules = tmp_path / "pronunciations.toml"
    rules.write_text(
        'schema_version = 1\n[[terms]]\nwritten = "café"\nspoken = "coffee"\n'
        'status = "approved"\n',
        encoding="utf-8",
    )
    assert apply_pronunciations("cafe\u0301, café.", rules) == "coffee, coffee."


def test_pronunciations_replace_many_matches_in_original_order(tmp_path: Path) -> None:
    rules = tmp_path / "pronunciations.toml"
    rules.write_text(
        'schema_version = 1\n[[terms]]\nwritten = "a b"\nspoken = "b"\n'
        'priority = 1\nstatus = "approved"\n'
        '[[terms]]\nwritten = "b"\nspoken = "other"\nstatus = "approved"\n',
        encoding="utf-8",
    )
    assert apply_pronunciations("a b, b. " * 10_000, rules) == "b, other. " * 10_000


@pytest.mark.parametrize(
    "directive,message",
    [
        ("<!-- YAKBOXPAUSE20 -->", "reserved directive marker"),
        (f"<!-- yakbox:speech:pause ms={'9' * 5_000} -->", "invalid pause duration"),
    ],
)
def test_invalid_pause_directives_are_reported(
    tmp_path: Path, directive: str, message: str
) -> None:
    source = tmp_path / "book.md"
    source.write_text(f"# One\n\n{directive}\n\nA word.\n", encoding="utf-8")
    with pytest.raises(ValidationError, match=message):
        normalize_sources((source,))


@pytest.mark.parametrize(
    "version,status,message",
    [
        ("true", '"approved"', "require schema_version"),
        ("1", '["approved"]', "invalid status"),
    ],
)
def test_dialogue_routes_reject_invalid_toml_types(
    tmp_path: Path, version: str, status: str, message: str
) -> None:
    source = tmp_path / "book.md"
    source.write_text("# One\n\n“Hello.”\n", encoding="utf-8")
    routes = tmp_path / "routes.toml"
    routes.write_text(
        '"$schema" = "https://yakbox.dev/schemas/dialogue-routes-v1.schema.json"\n'
        f'schema_version = {version}\n[[routes]]\nsource = "book.md"\n'
        f'line = 3\nspeaker = "guest"\nstatus = {status}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match=message):
        normalize_sources((source,), dialogue_routes=routes)


def test_twenty_chapter_plan_is_deterministic(tmp_path: Path) -> None:
    source = tmp_path / "book.md"
    source.write_text(
        "\n".join(f"# Chapter {index}\n\nText {index}." for index in range(1, 22)),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "yakbox.toml"
    manifest_path.write_text(
        '"$schema" = '
        '"https://yakbox.dev/schemas/audiobook-manifest-v1.schema.json"\n'
        'schema_version = 1\nsources = ["book.md"]\n'
        '[book]\ntitle = "Twenty One"\n'
        '[profiles.default]\nbackend = "fake"\nvoice = "narrator"\n'
        '[targets.default]\nprofile = "default"\n',
        encoding="utf-8",
    )
    manifest = load_manifest(manifest_path)
    document = normalize_sources(manifest.sources)
    first = plan_audiobook(manifest, document)
    second = plan_audiobook(manifest, document)

    assert len(document.chapters) == 21
    assert first == second
    synthesis = next(node for node in first.nodes if node.stage.value == "synthesize")
    assert len(synthesis.chunk_sources) == len(synthesis.chunks)
    serialized = first.to_dict(root=tmp_path)
    nodes = cast(list[dict[str, object]], serialized["nodes"])
    chunks = cast(list[dict[str, object]], nodes[0]["chunks"])
    source_value = cast(dict[str, object], chunks[0]["source"])
    assert source_value["path"] == "book.md"
    assert cast(int, source_value["start_line"]) > 0
    shards = shard_plan(first, 4)
    chapter_ids = [node.chapter_id for shard in shards for node in shard]
    assert set(chapter_ids) == {chapter.id for chapter in document.chapters}

    selected = plan_audiobook(manifest, document, chapter_selector="2-4,7")
    assert {node.chapter_id for node in selected.nodes} == {
        document.chapters[index - 1].id for index in (2, 3, 4, 7)
    }
    with pytest.raises(ValueError, match="starts after"):
        plan_audiobook(manifest, document, chapter_selector="4-2")


def test_local_plan_applies_backend_limit_and_records_boundaries(
    tmp_path: Path,
) -> None:
    source = tmp_path / "book.md"
    source.write_text("# One\n\n" + "word " * 300, encoding="utf-8")
    manifest_path = tmp_path / "yakbox.toml"
    manifest_path.write_text(
        '"$schema" = "https://yakbox.dev/schemas/audiobook-manifest-v1.schema.json"\n'
        'schema_version = 1\nsources = ["book.md"]\n'
        '[book]\ntitle = "Book"\n'
        '[voices.narrator]\ndisplay_name = "Narrator"\n'
        '[profiles.default]\nbackend = "chatterbox-local"\nvoice = "narrator"\n'
        '[targets.default]\nprofile = "default"\nchunk_chars = 2800\n',
        encoding="utf-8",
    )
    manifest = load_manifest(manifest_path)

    plan = plan_audiobook(manifest, normalize_sources(manifest.sources))
    synthesis = next(node for node in plan.nodes if node.stage.value == "synthesize")

    assert max(map(len, synthesis.chunks)) <= 500
    assert len(synthesis.chunk_boundaries) == len(synthesis.chunks)
    assert synthesis.chunk_boundaries[-1] == "paragraph"


def test_plan_records_character_routes_settings_and_attribution_findings(
    tmp_path: Path,
) -> None:
    manifest_path = _write_routed_workspace(
        tmp_path,
        "# One\n\nThe observatory lights dimmed while Mara watched the array.\n\n"
        "<!-- yakbox:speech:speaker name=wren -->\n\n"
        '"Mara, step away from the console before it locks onto us," Wren said.\n\n'
        "<!-- yakbox:speech:speaker name=mara -->\n\n"
        '"I have waited twelve years for this answer, and I am staying," Mara said.\n\n'
        "<!-- yakbox:speech:speaker name=mara -->\n\n"
        '"No."\n\n'
        '"It already knows both of our names."\n',
    )
    manifest = load_manifest(manifest_path)
    plan = plan_audiobook(manifest, normalize_sources(manifest.sources))
    synthesis = next(node for node in plan.nodes if node.stage.value == "synthesize")

    speech_routes = tuple(route for route in synthesis.chunk_routes if route.speaker)
    assert [route.speaker for route in speech_routes] == [
        "narrator",
        "wren",
        "narrator",
        "mara",
        "narrator",
        "mara",
        "narrator",
    ]
    mara_routes = tuple(route for route in speech_routes if route.speaker == "mara")
    assert all(route.profile == "mara" for route in mara_routes)
    assert all(route.cfg_weight == 0.3 for route in mara_routes)
    assert all(route.exaggeration == 0.7 for route in mara_routes)
    assert all(route.seed == 17 for route in mara_routes)
    assert {finding.code for finding in plan.attribution_findings} == {
        "short-dialogue",
        "unrouted-dialogue",
    }

    serialized = plan.to_dict(root=tmp_path)
    nodes = cast(list[dict[str, object]], serialized["nodes"])
    chunks = cast(list[dict[str, object]], nodes[0]["chunks"])
    assert chunks[0]["speaker"] == "narrator"
    assert chunks[1]["speaker"] == "wren"
    assert chunks[3]["performance"] == {
        "cfg_weight": 0.3,
        "exaggeration": 0.7,
        "seed": 17,
    }


def test_routing_policy_unknown_speakers_and_performance_change_fingerprints(
    tmp_path: Path,
) -> None:
    source_text = (
        "# One\n\n<!-- yakbox:speech:speaker name=mara -->\n\n"
        '"This turn is long enough to synthesize naturally," Mara said.\n'
    )
    manifest_path = _write_routed_workspace(tmp_path, source_text)
    first_manifest = load_manifest(manifest_path)
    document = normalize_sources(first_manifest.sources)
    first = plan_audiobook(first_manifest, document)

    changed_path = _write_routed_workspace(
        tmp_path,
        source_text,
        mara_cfg_weight=0.4,
    )
    changed_manifest = load_manifest(changed_path)
    changed = plan_audiobook(
        changed_manifest,
        normalize_sources(changed_manifest.sources),
    )
    assert changed.fingerprint != first.fingerprint

    error_path = _write_routed_workspace(
        tmp_path,
        '# One\n\n<!-- yakbox:speech:speaker name=unknown -->\n\n"Who am I?"\n',
    )
    error_manifest = load_manifest(error_path)
    with pytest.raises(ValidationError, match="Unknown character: unknown"):
        plan_audiobook(error_manifest, normalize_sources(error_manifest.sources))


def test_attribution_assistance_can_be_disabled_or_enforced(tmp_path: Path) -> None:
    source_text = '# One\n\n"Unrouted dialogue is narrated."\n'
    off_path = _write_routed_workspace(tmp_path, source_text, assistance="off")
    off_manifest = load_manifest(off_path)
    assert not plan_audiobook(
        off_manifest, normalize_sources(off_manifest.sources)
    ).attribution_findings

    error_path = _write_routed_workspace(tmp_path, source_text, assistance="error")
    error_manifest = load_manifest(error_path)
    with pytest.raises(ValidationError, match="Attribution assistance found 1"):
        plan_audiobook(error_manifest, normalize_sources(error_manifest.sources))


@pytest.mark.parametrize(
    ("wren_profile", "mara_profile", "shared"),
    [("mara", "mara", True), ("mara", "wren", False), ("wren", "wren", True)],
)
def test_shared_voice_warning_uses_the_two_per_turn_profiles(
    tmp_path: Path, wren_profile: str, mara_profile: str, shared: bool
) -> None:
    path = _write_routed_workspace(
        tmp_path,
        "# One\n\n"
        f"<!-- yakbox:speech:speaker name=wren profile={wren_profile} -->\n\n"
        "I have been expecting you.\n\n"
        f"<!-- yakbox:speech:speaker name=mara profile={mara_profile} -->\n\n"
        "Please show me the way.\n",
    )
    manifest = load_manifest(path)
    plan = plan_audiobook(manifest, normalize_sources(manifest.sources))
    assert (
        "shared-voice-transition" in {f.code for f in plan.attribution_findings}
    ) is shared


def test_assistance_detects_quoted_turns_after_prose_and_in_guillemets(
    tmp_path: Path,
) -> None:
    path = _write_routed_workspace(
        tmp_path, "# One\n\nWren leaned closer. “I have a question.”\n\n«Ask away.»\n"
    )
    manifest = load_manifest(path)
    plan = plan_audiobook(manifest, normalize_sources(manifest.sources))
    assert [f.source.start_line for f in plan.attribution_findings] == [3, 5]


def test_one_repair_index_serves_all_chapters_in_a_plan(
    book_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = book_workspace / "source/book.md"
    source.write_text("# One\n\nFirst line.\n\nSecond line.\n\n# Two\n\nAnother line.")
    manifest = load_manifest(book_workspace / "yakbox.toml")
    document = normalize_sources(manifest.sources)
    original = plan_audiobook(manifest, document)
    first = original.nodes[0]
    decision = ApprovedRepair(
        chunk_id=first.chunk_ids[0],
        text_sha256=hashlib.sha256(first.chunks[0].encode()).hexdigest(),
        profile="default",
        audio_path=book_workspace / "approved.wav",
        audio_sha256="a" * 64,
        source_path="source/book.md",
        source_start_line=3,
        source_end_line=3,
        repair_id="take-one",
        take=1,
    )
    calls = []

    def decisions(workspace: Path, target: str) -> tuple[ApprovedRepair, ...]:
        calls.append((workspace, target))
        return (decision,)

    monkeypatch.setattr(planner, "load_approved_repairs", decisions)
    updated = plan_audiobook(manifest, document)
    assert calls == [(manifest.root, "default")]
    assert updated.nodes[0].chunk_repair_fingerprints == (decision.fingerprint, None)
    assert updated.nodes[-1].fingerprint == original.nodes[-1].fingerprint


def test_only_chapters_using_replaced_voice_reference_change(tmp_path: Path) -> None:
    path = _write_routed_workspace(
        tmp_path,
        "# One\n\n<!-- yakbox:speech:speaker name=wren -->\n\nA routed line.\n"
        "\n# Two\n\nAn ordinary narrator line.\n",
    )
    manifest = load_manifest(path)
    document = normalize_sources(manifest.sources)
    before = plan_audiobook(manifest, document)
    (tmp_path / "wren.wav").write_bytes(b"replacement reference audio")
    after = plan_audiobook(manifest, document)
    changed = [
        a.id
        for a, b in zip(before.nodes, after.nodes, strict=True)
        if a.fingerprint != b.fingerprint
    ]
    assert changed == [n.id for n in before.nodes if n.chapter_id == "0001-one"]
    assert any(n.chapter_id == "0002-two" for n in after.nodes)


def test_verified_plan_is_independent_of_workspace_and_cache_location(
    tmp_path: Path,
) -> None:
    plans = []
    for name in ("original", "relocated"):
        workspace = tmp_path / name
        workspace.mkdir()
        config = _write_routed_workspace(workspace, "# One\n\nA sentence.")
        with config.open("a") as manifest_file:
            manifest_file.write(
                f'\n[whisper_qa]\nchapter_verification=true\ncache_directory="cache-{name}"\n'
            )
        manifest = load_manifest(config)
        plans.append(plan_audiobook(manifest, normalize_sources(manifest.sources)))
    original, relocated = plans
    assert any(node.stage == "verify_manuscript" for node in original.nodes)
    assert [(node.id, node.fingerprint) for node in original.nodes] == [
        (node.id, node.fingerprint) for node in relocated.nodes
    ]
    assert original.fingerprint == relocated.fingerprint


def test_pause_identity_survives_project_relocation(tmp_path: Path) -> None:
    nodes = []
    for name in ("original", "relocated"):
        root = tmp_path / name
        root.mkdir()
        path = _write_routed_workspace(
            root,
            "# One\n\nAn opening.\n\n"
            "<!-- yakbox:speech:pause ms=250 -->\n\nAn ending.\n",
        )
        manifest = load_manifest(path)
        nodes.append(
            plan_audiobook(manifest, normalize_sources(manifest.sources)).nodes[0]
        )
    original, relocated = nodes
    assert original.chunk_ids == relocated.chunk_ids
    assert original.fingerprint == relocated.fingerprint
    assert any(isinstance(p, planner.PauseChunk) for p in original.iter_parts())
    legacy = replace(
        original,
        chunks=("__YAKBOX_PAUSE_MS=250__",),
        chunk_boundaries=("end",),
        chunk_sources=(),
        chunk_ids=(),
    )
    (part,) = legacy.iter_parts()
    assert isinstance(part, planner.SpeechChunk)
    assert part.text == "__YAKBOX_PAUSE_MS=250__"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("executor", "runtime", "expected"),
    [
        ("in-process", True, "LocalChatterboxService"),
        ("local-process", False, "IsolatedLocalSpeechService"),
        ("local-process", True, "PersistentLocalSpeechService"),
    ],
)
async def test_profile_opens_configured_local_executor(
    tmp_path: Path, executor: str, runtime: bool, expected: str
) -> None:
    manifest = load_manifest(_write_routed_workspace(tmp_path, "# Test\n\nA line.\n"))
    manifest = replace(manifest, runtime=replace(manifest.runtime, enabled=runtime))
    config = BackendSession.for_profile(
        replace(manifest.profile("wren"), executor=executor)
    )
    async with config.open(manifest, tmp_path / "worker.log") as service:
        assert type(service).__name__ == expected


@pytest.mark.asyncio
async def test_build_refuses_changed_reference_after_planning(tmp_path: Path) -> None:
    path = _write_routed_workspace(tmp_path, "# One\n\nA plain narrator line.\n")
    manifest = load_manifest(path)
    prepared = prepare_build(manifest, through_stage="synthesize")
    (tmp_path / "narrator.wav").write_bytes(b"changed after planning")
    with pytest.raises(BuildError, match="inputs changed"):
        await execute_prepared(prepared, dry_run=False, resume=False, progress=None)
    assert not prepared.nodes[0].output.exists()


@pytest.mark.parametrize(
    "old,new",
    [
        ("schema_version = 1", "schema_version = 2"),
        ("schema_version = 1", "schema_version = 1\nextra = 1"),
        ("[[routes]]", "[[routes]]\nother = true"),
        ('source = "story.md"', "source = false"),
        ('source = "story.md"', 'source = "unknown.md"'),
        ('speaker = "ada"', 'speaker = "bad name"'),
        ("line = 3", "line = true"),
        ('status = "approved"', 'status = "unknown"'),
        ('status = "approved"', 'status = "approved"\nenabled = 1'),
    ],
)
def test_dialogue_routes_require_declared_sources_and_valid_speaker_assignments(
    tmp_path: Path, old: str, new: str
) -> None:
    source = tmp_path / "story.md"
    source.write_text("# First\n\nHello.\n")
    route = tmp_path / "routes.toml"
    template = (
        f'"$schema" = "{schema_uri("dialogue-routes")}"\n'
        'schema_version = 1\n[[routes]]\nsource = "story.md"\n'
        'line = 3\nspeaker = "ada"\nstatus = "approved"'
    )
    route.write_text(template.replace(old, new))
    with pytest.raises(ValidationError):
        normalize_sources((source,), dialogue_routes=route)


@pytest.mark.parametrize(
    "old,new",
    [
        ("schema_version = 1", "schema_version = true"),
        ("[[terms]]", "[[terms]]\nunknown = 2"),
        ('written = "short"', "written = true"),
        ('spoken = "brief"', 'spoken = ""'),
        ("enabled = true", "enabled = 1"),
        ("enabled = true", 'enabled = true\npriority = "first"'),
        ("enabled = true", 'enabled = true\ncase = "unknown"'),
        ("enabled = true", 'enabled = true\nmatch = "unknown"'),
    ],
)
def test_normalization_rejects_invalid_pronunciation_rules(
    book_workspace: Path, old: str, new: str
) -> None:
    path = book_workspace / "pronunciations.toml"
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValidationError):
        normalize_sources((book_workspace / "source/book.md",), pronunciations=path)


@pytest.mark.parametrize(
    "source,message",
    [
        ("<!-- just a comment -->", "No speakable content"),
        ("<!-- yakbox:audio:cue invalid -->", "invalid audio cue"),
        (
            "<!-- yakbox:speech:speaker name=mara -->\n\n"
            "<!-- yakbox:speech:speaker name=wren -->\n\nHello.",
            "unused directive",
        ),
        (
            "<!-- yakbox:speech:exclude:start -->\n<!-- yakbox:speech:only:start -->",
            "nested or overlapping",
        ),
        ("<!-- yakbox:speech:only:end -->", "unmatched speech directive"),
        (
            "<!-- yakbox:speech:only:start -->\n<!-- yakbox:speech:pause ms=12 -->",
            "pause cannot appear",
        ),
        ("<!-- yakbox:speech:pause ms=999999 -->", "pause must be between"),
    ],
)
def test_manuscript_normalization_reports_invalid_directive_at_source(
    tmp_path: Path, source: str, message: str
) -> None:
    path = tmp_path / "book.md"
    path.write_text(source)
    with pytest.raises(ValidationError, match=message):
        normalize_sources((path,))


def test_normalization_reports_unreadable_text_and_invalid_tag_policy(
    tmp_path: Path,
) -> None:
    path = tmp_path / "story.md"
    path.write_bytes(b"\xff")
    with pytest.raises(ValidationError, match=r"story\.md"):
        normalize_sources((path,))
    with pytest.raises(ValidationError, match="expressive_tag_handling"):
        normalize_sources((path,), expressive_tag_handling="unknown")


@pytest.mark.parametrize(
    "content,message",
    [
        ("schema_version=1\nother=true", "Unknown pronunciation keys"),
        ("schema_version=1\nterms=1", "records"),
        ("schema_version=1\nterms=[1]", "must be a table"),
        (
            "schema_version=1\n"
            + '[[terms]]\nstatus="approved"\nwritten="sea"\nspoken="see"\n' * 2,
            "duplicates",
        ),
    ],
)
def test_invalid_pronunciation_files_prevent_partial_application(
    tmp_path: Path, content: str, message: str
) -> None:
    path = tmp_path / "book.md"
    path.write_text("Sea.")
    rules = tmp_path / "pronunciations.toml"
    rules.write_text(content)
    with pytest.raises(ValidationError, match=message):
        normalize_sources((path,), pronunciations=rules)


@pytest.mark.parametrize("subject", ["name tag", "nametag", "sign", "badge"])
def test_routed_attribution_keeps_written_identification(
    tmp_path: Path, subject: str
) -> None:
    source = tmp_path / "book.md"
    detail = f"His {subject} said Sam."
    source.write_text(
        "# One\n\n<!-- yakbox:speech:speaker name=clerk -->\n\n"
        f"“No,” the clerk said. He turned. {detail}\n"
    )
    chapter = normalize_sources((source,), strip_attribution_tags=True).chapters[0]
    assert [
        (s.speaker, s.text) for s in chapter.segments if isinstance(s, SpeechSegment)
    ] == [("clerk", "No."), ("narrator", f"He turned. {detail}")]
