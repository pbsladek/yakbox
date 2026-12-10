from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path

import httpx
import pytest
from jsonschema import Draft202012Validator
from tests.support.corpus import write_voice, write_voice_registry
from tests.support.documents import change_json_field

from yakbox.errors import ValidationError
from yakbox.schemas import load_schema
from yakbox.speech import analysis_corpus_passages as passages
from yakbox.speech.analysis_corpus_archives import (
    CorpusSourceArchive,
    CorpusSourceArchiveInventory,
    download_corpus_source_archives,
    load_corpus_source_archive_inventory,
    write_corpus_source_archive_inventory,
)
from yakbox.speech.analysis_corpus_passages import (
    prepare_expanded_corpus_source_inventory,
)
from yakbox.speech.analysis_corpus_sources import (
    load_corpus_source_inventory,
    load_licensed_voice_sources,
    prepare_corpus_source_inventory,
    write_corpus_source_inventory,
)
from yakbox.speech.analysis_corpus_text_sources import (
    download_corpus_text_sources,
    load_corpus_text_source_inventory,
    write_corpus_text_source_inventory,
)


def test_source_inventory_is_deterministic_licensed_and_schema_valid(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "voice.wav"
    registry = tmp_path / "voices.toml"
    output = tmp_path / "corpus"
    report = output / "inventory.json"
    write_voice(audio)
    write_voice_registry(registry, audio)

    first = prepare_corpus_source_inventory(
        registry,
        repository_root=tmp_path,
        output_root=output,
    )
    second = prepare_corpus_source_inventory(
        registry,
        repository_root=tmp_path,
        output_root=output,
    )
    write_corpus_source_inventory(report, first)

    assert first.fingerprint == second.fingerprint
    assert len(first.windows) == 1
    assert first.source_cluster_count == 1
    assert len({item.source_passage_group for item in first.windows}) == 1
    assert len({item.source_window_id for item in first.windows}) == 1
    assert all(item.frame_count >= 4 * 16_000 for item in first.windows)
    assert tuple(item.start_frame for item in first.windows) == tuple(
        sorted(item.start_frame for item in first.windows)
    )
    Draft202012Validator(load_schema("speech-corpus-source-inventory")).validate(
        json.loads(report.read_text(encoding="utf-8"))
    )
    assert load_corpus_source_inventory(report, audio_root=output) == first


def test_source_inventory_loader_rejects_tampered_audio(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "voice.wav"
    registry = tmp_path / "voices.toml"
    output = tmp_path / "corpus"
    report = output / "inventory.json"
    write_voice(audio)
    write_voice_registry(registry, audio)
    inventory = prepare_corpus_source_inventory(
        registry,
        repository_root=tmp_path,
        output_root=output,
    )
    write_corpus_source_inventory(report, inventory)
    first_window = output / inventory.windows[0].relative_audio_path
    first_window.write_bytes(first_window.read_bytes() + b"tamper")

    with pytest.raises(ValidationError, match="audio digest differs"):
        load_corpus_source_inventory(report, audio_root=output)


def test_source_archives_download_once_and_verify_registered_digest(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "voice.wav"
    registry = tmp_path / "voices.toml"
    output = tmp_path / "sources"
    report = output / "archives.json"
    payload = b"digest-pinned public-domain source"
    source_digest = hashlib.sha256(payload).hexdigest()
    write_voice(audio)
    write_voice_registry(registry, audio, source_digest=source_digest)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=payload, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = download_corpus_source_archives(
            registry,
            repository_root=tmp_path,
            output_root=output,
            client=client,
        )
        second = download_corpus_source_archives(
            registry,
            repository_root=tmp_path,
            output_root=output,
            client=client,
        )
    write_corpus_source_archive_inventory(report, first)

    assert second == first
    assert len(requests) == 1
    assert (output / first.archives[0].relative_path).read_bytes() == payload
    Draft202012Validator(load_schema("speech-corpus-source-archives")).validate(
        json.loads(report.read_text(encoding="utf-8"))
    )
    assert load_corpus_source_archive_inventory(report, archive_root=output) == first


def test_public_domain_source_texts_are_discovered_pinned_and_reverified(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "voice.wav"
    registry = tmp_path / "voices.toml"
    output = tmp_path / "texts"
    report = output / "inventory.json"
    words = ("alpha beta gamma delta epsilon " * 30).strip() + "\n"
    payload = words.encode()
    requests: list[httpx.Request] = []
    write_voice(audio)
    write_voice_registry(registry, audio)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if str(request.url) == "https://example.invalid/catalog":
            content = b'<a href="https://texts.invalid/book">Online text</a>'
            return httpx.Response(
                200,
                content=content,
                headers={"content-type": "text/html"},
                request=request,
            )
        if str(request.url) == "https://texts.invalid/book":
            content = b'<a href="/book.txt">Plain Text UTF-8</a>'
            return httpx.Response(
                200,
                content=content,
                headers={"content-type": "text/html"},
                request=request,
            )
        assert str(request.url) == "https://texts.invalid/book.txt"
        return httpx.Response(
            200,
            content=payload,
            headers={"content-type": "text/plain; charset=utf-8"},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        inventory = download_corpus_text_sources(
            registry,
            repository_root=tmp_path,
            output_root=output,
            client=client,
        )
    write_corpus_text_source_inventory(report, inventory)

    assert [str(request.url) for request in requests] == [
        "https://example.invalid/catalog",
        "https://texts.invalid/book",
        "https://texts.invalid/book.txt",
    ]
    assert inventory.sources[0].text_url == "https://texts.invalid/book.txt"
    assert inventory.sources[0].token_count == 150
    assert (output / inventory.sources[0].relative_plain_path).read_bytes() == payload
    Draft202012Validator(load_schema("speech-corpus-text-sources")).validate(
        json.loads(report.read_text(encoding="utf-8"))
    )
    assert load_corpus_text_source_inventory(report, text_root=output) == inventory

    plain = output / inventory.sources[0].relative_plain_path
    plain.write_text("tampered source text", encoding="utf-8")
    with pytest.raises(ValidationError, match="file identity differs"):
        load_corpus_text_source_inventory(report, text_root=output)


def test_collection_source_text_is_selected_by_title_and_reader(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "voice.wav"
    registry = tmp_path / "voices.toml"
    output = tmp_path / "texts"
    payload = ("collection source words " * 50).encode()
    write_voice(audio)
    write_voice_registry(registry, audio)
    registry.write_text(
        registry.read_text(encoding="utf-8").replace(
            'source_work = "Example"',
            'source_work = "Collection: Target Story"',
        ),
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://example.invalid/catalog":
            content = b"""
<table>
  <tr><td>Other Story</td><td>
    <a href="https://texts.invalid/other.txt">Etext</a>
  </td><td>Other Reader</td></tr>
  <tr><td>Target Story</td><td>
    <a href="https://texts.invalid/target.txt">Etext</a>
  </td><td>Reader One</td></tr>
</table>
"""
            return httpx.Response(
                200,
                content=content,
                headers={"content-type": "text/html"},
                request=request,
            )
        assert str(request.url) == "https://texts.invalid/target.txt"
        return httpx.Response(
            200,
            content=payload,
            headers={"content-type": "text/plain"},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        inventory = download_corpus_text_sources(
            registry,
            repository_root=tmp_path,
            output_root=output,
            client=client,
        )

    assert inventory.sources[0].text_url == "https://texts.invalid/target.txt"


def test_expanded_passages_are_independent_quiet_bounded_clusters(
    tmp_path: Path,
) -> None:
    prompt = tmp_path / "voice.wav"
    source_audio = tmp_path / "source.wav"
    registry = tmp_path / "voices.toml"
    archive_root = tmp_path / "archives"
    output = tmp_path / "expanded"
    write_voice(prompt)
    write_voice(source_audio, seconds=40)
    payload = source_audio.read_bytes()
    source_digest = hashlib.sha256(payload).hexdigest()
    write_voice_registry(
        registry,
        prompt,
        source_digest=source_digest,
        source_url="https://example.invalid/source.wav",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        archives = download_corpus_source_archives(
            registry,
            repository_root=tmp_path,
            output_root=archive_root,
            client=client,
        )
    inventory = prepare_expanded_corpus_source_inventory(
        registry,
        archives,
        repository_root=tmp_path,
        archive_root=archive_root,
        output_root=output,
        passage_starts_seconds=(0, 12, 24),
        extraction_seconds=10,
    )
    report = output / "inventory.json"
    write_corpus_source_inventory(report, inventory)

    assert inventory.source_cluster_count == 3
    assert len(inventory.windows) == 3
    assert {item.archive_start_milliseconds for item in inventory.windows} == {
        0,
        12_000,
        24_000,
    }
    assert all(item.frame_count >= 5 * 16_000 for item in inventory.windows)
    assert load_corpus_source_inventory(report, audio_root=output) == inventory


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", False),
        ("windows", {}),
        ("windows", []),
        ("windows.0", {}),
        ("windows.0.relative_audio_path", "../voice.wav"),
        ("windows.0.relative_audio_path", "missing.wav"),
        ("windows.0.audio_digest", "bad"),
        ("windows.0.voice", False),
        ("windows.0.frame_count", True),
        ("windows.0.rights_id", "unknown"),
        (
            "windows.0.fingerprint",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        ),
        ("source_cluster_count", 0),
        (
            "fingerprint",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        ),
    ],
)
def test_source_inventory_rejects_corrupt_window_metadata(
    tmp_path: Path, field: str, value: object
) -> None:
    audio = tmp_path / "voice.wav"
    registry = tmp_path / "voices.toml"
    write_voice(audio)
    write_voice_registry(registry, audio)
    root = tmp_path / "corpus"
    inventory = prepare_corpus_source_inventory(
        registry, repository_root=tmp_path, output_root=root
    )
    path = tmp_path / "inventory.json"
    write_corpus_source_inventory(path, inventory)
    change_json_field(path, field, value)
    with pytest.raises(ValidationError):
        load_corpus_source_inventory(path, audio_root=root)


@pytest.mark.parametrize(
    "old,new",
    [
        ("schema_version = 1", "schema_version = true"),
        ("rights_policy", "alien"),
        ("reader-one", "Invalid Name"),
        ('file = "voice.wav"', "file = false"),
        ('file = "voice.wav"', 'file = "../voice.wav"'),
        ('file = "voice.wav"', 'file = "gone.wav"'),
        (
            'license_id = "LicenseRef-LibriVox-Public-Domain-US"',
            'license_id = "unknown"',
        ),
        ("source_start_seconds = 0", "source_start_seconds = -1"),
        ("duration_seconds = 20", "duration_seconds = true"),
        ("https://example.invalid/source.wav", "http://example.invalid/source.wav"),
        ("pcm_bits = 16", "other_key = 16"),
    ],
)
def test_voice_source_registry_rejects_unusable_or_unlicensed_sources(
    tmp_path: Path, old: str, new: str
) -> None:
    audio = tmp_path / "voice.wav"
    registry = tmp_path / "voices.toml"
    write_voice(audio)
    write_voice_registry(registry, audio)
    original = registry.read_text()
    assert old in original
    registry.write_text(original.replace(old, new))
    with pytest.raises(ValidationError):
        load_licensed_voice_sources(registry, repository_root=tmp_path)


@pytest.fixture
def registered_archive(tmp_path: Path) -> tuple[Path, Path, Path]:
    prompt = tmp_path / "voice.wav"
    write_voice(prompt)
    registry = tmp_path / "voices.toml"
    root = tmp_path / "archives"
    root.mkdir()
    archive = root / "source.wav"
    with wave.open(str(archive), "wb") as writer:
        writer.setparams((1, 2, 1000, 0, "NONE", ""))
        for second in range(391):
            writer.writeframesraw(second.to_bytes(2, "little") * 1000)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    url = "https://example.invalid/source.wav"
    write_voice_registry(registry, prompt, source_url=url, source_digest=digest)
    source = CorpusSourceArchive(
        "reader-one",
        "Reader One",
        archive.name,
        url,
        digest,
        archive.stat().st_size,
        "LicenseRef-LibriVox-Public-Domain-US",
        "https://librivox.org/pages/public-domain/",
    )
    inventory = CorpusSourceArchiveInventory(
        hashlib.sha256(registry.read_bytes()).hexdigest(), (source,)
    )
    path = root / "inventory.json"
    write_corpus_source_archive_inventory(path, inventory)
    return registry, root, path


def test_passage_cli_publishes_reproducible_verified_windows(
    registered_archive: tuple[Path, Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    registry, archive_root, path = registered_archive
    output = tmp_path / "passages"
    report = output / "inventory.json"
    args = [
        "--voice-registry",
        str(registry),
        "--repository-root",
        str(tmp_path),
        "--archive-root",
        str(archive_root),
        "--archive-inventory",
        str(path),
        "--output-root",
        str(output),
        "--report-output",
        str(report),
    ]
    assert passages.main(args) == 0
    first = json.loads(capsys.readouterr().out)
    inventory = load_corpus_source_inventory(report, audio_root=output)
    assert first == {
        "source_cluster_count": 3,
        "window_count": 3,
        "fingerprint": inventory.fingerprint,
    }
    assert tuple(item.archive_start_milliseconds for item in inventory.windows) == (
        120000,
        240000,
        360000,
    )
    assert passages.main(args) == 0
    assert json.loads(capsys.readouterr().out) == first


@pytest.mark.parametrize(
    "field,value",
    [
        ("archives", {}),
        ("archives", []),
        ("archives.0", {}),
        ("archives.0.relative_path", "../other"),
        ("archives.0.voice", False),
        ("archives.0.source_digest", "bad"),
        ("archives.0.size_bytes", True),
        ("archives.0.size_bytes", 100),
        ("archives.0.fingerprint", "a" * 64),
        ("archive_count", 0),
    ],
)
def test_archive_loader_rejects_unbound_sources(
    registered_archive: tuple[Path, Path, Path], field: str, value: object
) -> None:
    _, root, path = registered_archive
    change_json_field(path, field, value)
    with pytest.raises(ValidationError):
        load_corpus_source_archive_inventory(path, archive_root=root)
