from __future__ import annotations

import importlib
import struct
import sys
import wave
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from importlib import util as importlib_util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar, Protocol, cast

import pytest
from tests.support.model_files import snapshot_files

from yakbox import local
from yakbox.chatterbox_models import record_snapshot
from yakbox.errors import (
    ArtifactError,
    BackendUnavailableError,
    ModelIntegrityError,
    ValidationError,
)
from yakbox.local import (
    LocalChatterboxService,
    _import_chatterbox_module,
    _resolve_device,
    _wav_duration,
)
from yakbox.speech import (
    AudioFormat,
    ChatterboxSynthesisOptions,
    SpeechSynthesisRequest,
    SpeechTransformationRequest,
    open_speech_backend,
)
from yakbox.speech.workers import IsolatedLocalSpeechService


class _Model:
    sr = 24_000

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
        self.prepare_calls: list[tuple[str, float]] = []
        self.conds: object = object()
        self.conditioning_calls: list[object] = []
        self.ref_dict: object = object()
        self.conversion_references: list[object] = []

    def generate(self, *args: object, **kwargs: object) -> object:
        self.calls.append((args, kwargs))
        self.conditioning_calls.append(self.conds)
        if "audio" in kwargs:
            if "target_voice_path" in kwargs:
                self.ref_dict = kwargs["target_voice_path"]
            self.conversion_references.append(self.ref_dict)
        return object()

    def prepare_conditionals(self, path: str, *, exaggeration: float) -> None:
        self.prepare_calls.append((path, exaggeration))
        self.conds = (path, exaggeration)


class _Factory:
    model = _Model()
    loads = 0

    @classmethod
    def from_pretrained(cls, *, device: str) -> _Model:
        assert device == "cpu"
        cls.loads += 1
        return cls.model

    @classmethod
    def from_local(cls, directory: Path, device: str) -> _Model:
        assert directory.is_dir() and device == "cpu"
        cls.loads += 1
        return cls.model


class _AudioWriter:
    fail = False
    frames = 2_400

    @classmethod
    def save(cls, path: str, _waveform: object, sample_rate: int) -> None:
        assert sample_rate == 24_000
        assert Path(path).suffix == ".wav"
        with wave.open(path, "wb") as writer:
            writer.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            writer.writeframes(b"\0\0" * cls.frames)
        if cls.fail:
            raise RuntimeError("simulated writer failure")


class _Torch:
    inference_mode = nullcontext
    seeds: ClassVar[list[int]] = []
    cuda = SimpleNamespace(is_available=lambda: False)
    backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))

    @classmethod
    def manual_seed(cls, seed: int) -> None:
        cls.seeds.append(seed)


class _ResourceCompat(Protocol):
    def resource_filename(self, package: str, resource: str) -> str: ...


class _ImportedTTS(Protocol):
    ChatterboxTTS: type[_Factory]


@pytest.fixture(autouse=True)
def _reset_fakes() -> None:
    _Factory.model = _Model()
    _Factory.loads = 0
    _AudioWriter.fail = False
    _AudioWriter.frames = 2_400
    _Torch.seeds = []


@pytest.fixture
def mocked_chatterbox(monkeypatch: pytest.MonkeyPatch) -> None:
    original = importlib.import_module

    def load(name: str, package: str | None = None) -> object:
        if name == "chatterbox.tts":
            return SimpleNamespace(ChatterboxTTS=_Factory)
        if name == "chatterbox.tts_turbo":
            return SimpleNamespace(ChatterboxTurboTTS=_Factory)
        if name == "chatterbox.vc":
            return SimpleNamespace(ChatterboxVC=_Factory)
        if name == "torch":
            return _Torch
        return original(name, package)

    monkeypatch.setattr(importlib, "import_module", load)
    monkeypatch.setattr("yakbox.local.TorchAudioWriter", _AudioWriter)


@pytest.mark.asyncio
async def test_short_local_tts_is_typed_cached_and_atomic(
    tmp_path: Path, mocked_chatterbox: None
) -> None:
    _ = mocked_chatterbox
    _Factory.model.conds = {"voice": "builtin"}
    service = LocalChatterboxService(device="cpu")
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"reference")

    first = await service.synthesize_to_file(
        SpeechSynthesisRequest(
            text="Hi.",
            voice="narrator",
            backend="chatterbox-local",
            output_format=AudioFormat.WAV,
            reference_audio=reference,
        ),
        tmp_path / "first.wav",
    )
    await service.synthesize_to_file(
        SpeechSynthesisRequest(text="Yo.", voice="narrator"),
        tmp_path / "second.wav",
    )

    assert first.path.stat().st_size > 44
    assert first.sample_rate == 24_000
    assert _Factory.loads == 1
    assert _Factory.model.calls[0] == (
        ("Hi.",),
        {},
    )
    assert _Factory.model.prepare_calls == [(str(reference), 0.5)]
    assert _Factory.model.conditioning_calls == [
        (str(reference), 0.5),
        {"voice": "builtin"},
    ]


@pytest.mark.asyncio
async def test_short_local_voice_conversion_uses_reference(
    tmp_path: Path, mocked_chatterbox: None
) -> None:
    _ = mocked_chatterbox
    source = tmp_path / "source.wav"
    reference = tmp_path / "target.wav"
    source.write_bytes(b"source")
    reference.write_bytes(b"target")

    artifact = await LocalChatterboxService(device="cpu").transform_to_file(
        SpeechTransformationRequest(
            input_path=source,
            voice="character",
            reference_audio=reference,
        ),
        tmp_path / "converted.wav",
    )

    assert artifact.path.stat().st_size > 44
    assert _Factory.model.calls == [
        ((), {"audio": str(source), "target_voice_path": str(reference)})
    ]


@pytest.mark.asyncio
async def test_local_voice_conversion_restores_the_default_reference(
    tmp_path: Path, mocked_chatterbox: None
) -> None:
    _ = mocked_chatterbox
    audio = tmp_path / "input.wav"
    audio.touch()
    custom = tmp_path / "reference.wav"
    custom.touch()
    service = LocalChatterboxService(device="cpu")
    default = _Factory.model.ref_dict

    for index, prompt in enumerate((None, custom, None)):
        await service.transform_to_file(
            SpeechTransformationRequest(audio, "narrator", reference_audio=prompt),
            tmp_path / f"converted-{index}.wav",
        )

    assert _Factory.model.conversion_references == [default, str(custom), default]
    assert _Factory.loads == 1


@pytest.mark.asyncio
async def test_short_local_tts_applies_typed_chatterbox_controls(
    tmp_path: Path,
    mocked_chatterbox: None,
) -> None:
    _ = mocked_chatterbox
    await LocalChatterboxService(device="cpu").synthesize_to_file(
        SpeechSynthesisRequest(
            text="Hi.",
            voice="narrator",
            chatterbox=ChatterboxSynthesisOptions(
                cfg_weight=0.4,
                exaggeration=0.7,
                seed=42,
            ),
        ),
        tmp_path / "controlled.wav",
    )

    assert _Factory.model.calls == [
        (("Hi.",), {"cfg_weight": 0.4, "exaggeration": 0.7})
    ]
    assert _Torch.seeds == [42]


@pytest.mark.asyncio
async def test_auto_device_resolves_to_cpu_when_accelerators_are_unavailable(
    tmp_path: Path, mocked_chatterbox: None
) -> None:
    _ = mocked_chatterbox

    await LocalChatterboxService(device="auto").synthesize_to_file(
        SpeechSynthesisRequest(text="Hi.", voice="narrator"),
        tmp_path / "auto.wav",
    )

    assert _Factory.loads == 1


@pytest.mark.asyncio
async def test_local_writer_failure_leaves_no_partial_destination(
    tmp_path: Path, mocked_chatterbox: None
) -> None:
    _ = mocked_chatterbox
    destination = tmp_path / "failed.wav"
    _AudioWriter.fail = True

    with pytest.raises(RuntimeError, match="writer failure"):
        await LocalChatterboxService(device="cpu").synthesize_to_file(
            SpeechSynthesisRequest(text="Hi.", voice="narrator"),
            destination,
        )

    assert not destination.exists()
    assert not tuple(tmp_path.glob("*part*"))


@pytest.mark.asyncio
async def test_local_output_collision_prevents_loading_or_running_the_model(
    tmp_path: Path, mocked_chatterbox: None
) -> None:
    _ = mocked_chatterbox
    destination = tmp_path / "existing.wav"
    destination.write_bytes(b"previous take")
    service = LocalChatterboxService(device="cpu")
    with pytest.raises(ArtifactError, match="already exists"):
        await service.synthesize_to_file(
            SpeechSynthesisRequest("Hi.", "narrator"), destination
        )
    assert not service.model_loaded
    assert _Factory.loads == 0
    assert _Factory.model.calls == []
    assert destination.read_bytes() == b"previous take"


@pytest.mark.asyncio
async def test_generation_limit_output_is_rejected_before_commit(
    tmp_path: Path, mocked_chatterbox: None
) -> None:
    _ = mocked_chatterbox
    destination = tmp_path / "truncated.wav"
    _AudioWriter.frames = 24_000 * 38

    with pytest.raises(ArtifactError, match="generation limit"):
        await LocalChatterboxService(device="cpu").synthesize_to_file(
            SpeechSynthesisRequest(text="Long text.", voice="narrator"),
            destination,
        )

    assert not destination.exists()
    assert not tuple(tmp_path.glob("*part*"))


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [True, False])
async def test_long_generation_limit_retries_semantic_parts_only_once(
    tmp_path: Path,
    mocked_chatterbox: None,
    monkeypatch: pytest.MonkeyPatch,
    recover: bool,
) -> None:
    _ = mocked_chatterbox
    text = (
        "The clouds gathered above the coast before the rain started. "
        "The boats passed the lighthouse as the last light faded from the harbor."
    )
    destination = tmp_path / "speech.wav"
    service = LocalChatterboxService(device="cpu")
    save = _AudioWriter.save

    def emit(path: str, waveform: object, rate: int) -> None:
        first_attempt = len(_Factory.model.calls) == 1
        _AudioWriter.frames = 24_000 * 38 if first_attempt or not recover else 2_400
        save(path, waveform, rate)

    monkeypatch.setattr(_AudioWriter, "save", staticmethod(emit))
    request = SpeechSynthesisRequest(text, "narrator")
    if not recover:
        with pytest.raises(ArtifactError, match="generation limit"):
            await service.synthesize_to_file(request, destination)
        assert len(_Factory.model.calls) == 2
        assert not destination.exists()
        return

    artifact = await service.synthesize_to_file(request, destination)
    rendered = [str(args[0]) for args, _ in _Factory.model.calls]
    assert rendered[0] == text
    assert " ".join(rendered[1:]) == text
    assert all(len(part) <= len(text) // 2 for part in rendered[1:])
    assert artifact.path == destination and artifact.duration_seconds


@pytest.mark.asyncio
async def test_reference_conditioning_is_prepared_once_per_voice(
    tmp_path: Path, mocked_chatterbox: None
) -> None:
    _ = mocked_chatterbox
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"reference")
    service = LocalChatterboxService(device="cpu")
    for index, emotion in enumerate((0.5, 0.7, 0.5)):
        await service.synthesize_to_file(
            SpeechSynthesisRequest(
                text=f"Line {index}.",
                voice="narrator",
                reference_audio=reference,
                chatterbox=ChatterboxSynthesisOptions(exaggeration=emotion),
            ),
            tmp_path / f"line-{index}.wav",
        )

    assert _Factory.loads == 1
    assert _Factory.model.prepare_calls == [(str(reference), 0.5)]
    assert [kwargs["exaggeration"] for _, kwargs in _Factory.model.calls] == [
        0.5,
        0.7,
        0.5,
    ]
    assert service.conditioning_cache_entries == 1


@pytest.mark.asyncio
async def test_reference_conditioning_lru_reuses_voice_after_switch(
    tmp_path: Path, mocked_chatterbox: None
) -> None:
    _ = mocked_chatterbox
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    first.write_bytes(b"first-reference")
    second.write_bytes(b"second-reference")
    service = LocalChatterboxService(device="cpu", conditioning_cache_size=2)

    for index, reference in enumerate((first, second, first), start=1):
        await service.synthesize_to_file(
            SpeechSynthesisRequest(
                text=f"Line {index}.",
                voice=f"voice-{index}",
                reference_audio=reference,
            ),
            tmp_path / f"line-{index}.wav",
        )

    assert _Factory.loads == 1
    assert _Factory.model.prepare_calls == [
        (str(first), 0.5),
        (str(second), 0.5),
    ]
    assert service.model_loaded
    assert service.conditioning_cache_entries == 2


@pytest.mark.asyncio
async def test_long_local_text_uses_semantic_chunks(
    tmp_path: Path, mocked_chatterbox: None
) -> None:
    _ = mocked_chatterbox
    text = "First sentence. " + "word " * 120 + "Final sentence."

    artifact = await LocalChatterboxService(device="cpu").synthesize_to_file(
        SpeechSynthesisRequest(text=text, voice="narrator"),
        tmp_path / "long.wav",
    )

    assert artifact.path.is_file()
    assert len(_Factory.model.calls) >= 2
    assert all(len(cast(str, call[0][0])) <= 500 for call in _Factory.model.calls)


def test_perth_resource_compat_is_narrow_and_removed_after_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = ModuleType("perth.perth_net")
    package.__file__ = str(tmp_path / "perth" / "perth_net" / "__init__.py")
    monkeypatch.setitem(sys.modules, "perth.perth_net", package)
    monkeypatch.delitem(sys.modules, "pkg_resources", raising=False)
    original = importlib.import_module

    def load(name: str, package: str | None = None) -> object:
        if name != "chatterbox.tts":
            return original(name, package)
        compat = cast(_ResourceCompat, sys.modules["pkg_resources"])
        assert compat.resource_filename("perth.perth_net", "pretrained") == str(
            tmp_path / "perth" / "perth_net" / "pretrained"
        )
        return SimpleNamespace(ChatterboxTTS=_Factory)

    monkeypatch.setattr(importlib_util, "find_spec", lambda _name: None)
    monkeypatch.setattr(importlib, "import_module", load)

    imported = cast(_ImportedTTS, _import_chatterbox_module("chatterbox.tts"))

    assert imported.ChatterboxTTS is _Factory
    assert "pkg_resources" not in sys.modules


@pytest.mark.asyncio
@pytest.mark.parametrize("variant", ["original", "turbo"])
async def test_explicit_variants_load_verified_local_snapshots(
    tmp_path: Path,
    mocked_chatterbox: None,
    variant: str,
) -> None:
    _ = mocked_chatterbox
    root = snapshot_files(tmp_path / "model", variant)
    record = record_snapshot(
        root, variant=variant, repository="ResembleAI/chatterbox", revision="a" * 40
    )
    options = ChatterboxSynthesisOptions(
        variant=variant,
        model_directory=root,
        model_fingerprint=str(record["fingerprint"]),
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
    )
    service = LocalChatterboxService()
    artifact = await service.synthesize_to_file(
        SpeechSynthesisRequest("A line.", "narrator", chatterbox=options),
        tmp_path / "audio.wav",
    )
    assert artifact.path.is_file()
    assert _Factory.loads == 1
    assert _Factory.model.calls[0][1] == {
        "temperature": 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
    }
    (root / "ve.safetensors").write_bytes(b"modified")
    with pytest.raises(ModelIntegrityError):
        await service.synthesize_to_file(
            SpeechSynthesisRequest("Another line.", "narrator", chatterbox=options),
            tmp_path / "invalid.wav",
        )
    assert not (tmp_path / "invalid.wav").exists()


@pytest.mark.asyncio
async def test_mlx_turbo_uses_local_loader_native_seed_and_audio_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = snapshot_files(tmp_path / "model", "mlx-turbo")
    record = record_snapshot(
        root,
        variant="mlx-turbo",
        repository="mlx-community/chatterbox-turbo",
        revision="a" * 40,
        license_id="Apache-2.0",
    )
    calls: list[object] = []
    model = SimpleNamespace(sample_rate=24000, _conds=None)

    def load(path: Path) -> object:
        calls.append(path)
        return model

    def generate(text: str, **options: object) -> object:
        calls.append((text, options))
        return iter((SimpleNamespace(audio=object(), sample_rate=24000),))

    model.generate = generate
    original = importlib.import_module

    def module(name: str, package: str | None = None) -> object:
        return {
            "mlx_audio.tts.utils": SimpleNamespace(load_model=load),
            "mlx_audio.audio_io": SimpleNamespace(sf_write=_AudioWriter.save),
            "mlx.core": SimpleNamespace(
                random=SimpleNamespace(seed=_Torch.manual_seed)
            ),
            "huggingface_hub": SimpleNamespace(hf_hub_download=lambda **_options: None),
        }.get(name) or original(name, package)

    monkeypatch.setattr(importlib, "import_module", module)
    options = ChatterboxSynthesisOptions(
        variant="mlx-turbo",
        model_directory=root,
        model_fingerprint=str(record["fingerprint"]),
        seed=42,
    )
    artifact = await LocalChatterboxService(device="auto").synthesize_to_file(
        SpeechSynthesisRequest("A line.", "narrator", chatterbox=options),
        tmp_path / "mlx.wav",
    )
    assert artifact.path.is_file()
    assert calls == [root, ("A line.", {"split_pattern": None, "stream": False})]
    assert _Torch.seeds == [42]


@pytest.mark.asyncio
@pytest.mark.parametrize("isolated", [False, True])
async def test_transient_backends_honor_requested_cast_cache_size(
    isolated: bool,
) -> None:
    async with open_speech_backend(
        "chatterbox-local", isolated_local=isolated, local_conditioning_cache_size=2
    ) as service:
        assert isinstance(service, (IsolatedLocalSpeechService, LocalChatterboxService))
        assert service.conditioning_cache_size == 2


@pytest.mark.asyncio
async def test_original_zero_guidance_preserves_a_zero_float32_weight(
    tmp_path: Path, mocked_chatterbox: None
) -> None:
    _ = mocked_chatterbox
    service = LocalChatterboxService()
    await service.synthesize_to_file(
        SpeechSynthesisRequest(
            text="A calm morning.",
            voice="reader",
            chatterbox=ChatterboxSynthesisOptions(cfg_weight=0),
        ),
        tmp_path / "zero-guidance.wav",
    )
    weight = _Factory.model.calls[0][1]["cfg_weight"]
    assert isinstance(weight, float) and weight > 0
    assert struct.pack("f", weight) == struct.pack("f", 0.0)


@pytest.mark.asyncio
async def test_reference_encoder_runs_in_inference_mode_before_caching(
    tmp_path: Path, mocked_chatterbox: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = mocked_chatterbox
    called_in_context = []
    active = False

    @contextmanager
    def inference_mode() -> Generator[None]:
        nonlocal active
        active = True
        try:
            yield
        finally:
            active = False

    def prepare(path: str, *, exaggeration: float) -> None:
        called_in_context.append(active)
        _Factory.model.conds = (path, exaggeration)

    monkeypatch.setattr(_Torch, "inference_mode", inference_mode)
    monkeypatch.setattr(_Factory.model, "prepare_conditionals", prepare)
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"voice")
    service = LocalChatterboxService()
    for name in ("first", "second"):
        await service.synthesize_to_file(
            SpeechSynthesisRequest(
                text="Come in.", voice="reader", reference_audio=reference
            ),
            tmp_path / f"{name}.wav",
        )

    def generate(**_kwargs: object) -> object:
        called_in_context.append(active)
        return object()

    monkeypatch.setattr(_Factory.model, "generate", generate)
    await service.transform_to_file(
        SpeechTransformationRequest(reference, "reader", reference_audio=reference),
        tmp_path / "converted.wav",
    )
    assert called_in_context == [True, True]
    assert not active


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_device_uses_available_accelerator(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, expected: str
) -> None:
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert _resolve_device(" AUTO ") == expected


def test_missing_backends_fail_before_creating_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        local._resolve_device(" ")
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(BackendUnavailableError, match="not installed"):
        local._resolve_device("auto")
    with pytest.raises(ValidationError, match="cache size"):
        LocalChatterboxService(conditioning_cache_size=0)
    service = LocalChatterboxService(device="cpu")
    request = SpeechSynthesisRequest("Hi.", "narrator")
    with pytest.raises(BackendUnavailableError, match="not loaded"):
        service._prepare_tts_reference(request, 0.5)
    dest = tmp_path / "out.wav"
    monkeypatch.setitem(sys.modules, "chatterbox.tts", None)
    with pytest.raises(BackendUnavailableError, match="not installed"):
        service._synthesize_one(request, dest, overwrite=False)
    assert not dest.exists()


@pytest.mark.asyncio
async def test_output_constraints_precede_local_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = LocalChatterboxService(device="cpu")
    dest = tmp_path / "out.wav"
    with pytest.raises(ValidationError, match="writes WAV"):
        await service.synthesize_to_file(
            SpeechSynthesisRequest("Hi.", "a", output_format=AudioFormat.MP3), dest
        )
    (tmp_path / "in.wav").touch()
    request = SpeechTransformationRequest(input_path=tmp_path / "in.wav", voice="a")
    dest.write_bytes(b"existing")
    with pytest.raises(ArtifactError, match="already exists"):
        await service.transform_to_file(request, dest)
    monkeypatch.setitem(sys.modules, "chatterbox.vc", None)
    with pytest.raises(BackendUnavailableError, match="not installed"):
        await service.transform_to_file(request, dest, overwrite=True)
    assert dest.read_bytes() == b"existing"


@pytest.mark.asyncio
async def test_evicted_reference_is_reencoded_when_a_character_returns(
    tmp_path: Path, mocked_chatterbox: None
) -> None:
    del mocked_chatterbox
    service = LocalChatterboxService(device="cpu", conditioning_cache_size=1)
    for index, name in enumerate(("Anna", "Ben", "Anna")):
        reference = tmp_path / f"{name}.wav"
        reference.write_bytes(name.encode())
        await service.synthesize_to_file(
            SpeechSynthesisRequest("Hello.", name, reference_audio=reference),
            tmp_path / f"{index}.wav",
        )
    assert [Path(path).stem for path, _ in _Factory.model.prepare_calls] == [
        "Anna",
        "Ben",
        "Anna",
    ]
    assert service.conditioning_cache_entries == 1


def test_mlx_rejects_cpu_even_for_verified_model(tmp_path: Path) -> None:
    root = snapshot_files(tmp_path / "model", "mlx-turbo")
    record = record_snapshot(
        root,
        variant="mlx-turbo",
        repository="mlx-community/chatterbox-turbo",
        revision="a" * 40,
        license_id="Apache-2.0",
    )
    options = ChatterboxSynthesisOptions(
        variant="mlx-turbo",
        model_directory=root,
        model_fingerprint=str(record["fingerprint"]),
    )
    with pytest.raises(ValidationError, match="requires device auto or mps"):
        LocalChatterboxService(device="cpu")._load_tts(options)


def test_corrupt_or_empty_wav_reports_backend_artifact_failure(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"not audio")
    with pytest.raises(ArtifactError, match="unreadable WAV"):
        _wav_duration(audio)
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    with pytest.raises(ArtifactError, match="empty WAV"):
        _wav_duration(audio)
