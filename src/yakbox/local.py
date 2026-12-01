"""Lazy local Chatterbox adapter.

The adapter intentionally blocks in its async method when used directly. Audiobook
builds isolate it in a worker process; GPU calls are never sent to a thread.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import math
import sys
import tempfile
import wave
from collections import OrderedDict
from contextlib import AbstractContextManager, nullcontext
from copy import copy
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

from yakbox._files import atomic_output_path, sha256_file
from yakbox.chatterbox_models import SnapshotVerifier
from yakbox.errors import ArtifactError, BackendUnavailableError, ValidationError
from yakbox.local_mps import manage_decoder_memory, prepare_turbo_reference
from yakbox.local_torch_audio import TorchAudioWriter
from yakbox.speech.capabilities import BackendCapabilities
from yakbox.speech.chunking import (
    CHATTERBOX_CHUNK_CHARACTERS,
    TextChunk,
    plan_text_chunks,
)
from yakbox.speech.models import (
    AudioFormat,
    ChatterboxSynthesisOptions,
    SpeechArtifact,
    SpeechSynthesisRequest,
    SpeechTransformationRequest,
)
from yakbox.speech.waves import WavJoinPart, concatenate_wavs

_CHATTERBOX_GENERATION_LIMIT_SECONDS = 38.0
_MINIMUM_SPLIT_RETRY_CHARACTERS = 120


class _GenerationLimitError(ArtifactError):
    """The model reached its native output limit before completing a chunk."""


class _AudioWriter(Protocol):
    def save(self, path: str, waveform: object, sample_rate: int) -> None: ...


class _ChatterboxModel(Protocol):
    sr: int
    conds: object

    def generate(self, *args: object, **kwargs: object) -> object: ...

    def prepare_conditionals(self, audio_path: str, *, exaggeration: float) -> None: ...


class _ChatterboxFactory(Protocol):
    @classmethod
    def from_pretrained(cls, *, device: str) -> _ChatterboxModel: ...

    @classmethod
    def from_local(cls, directory: Path, device: str) -> _ChatterboxModel: ...


class _ChatterboxTTSModule(Protocol):
    ChatterboxTTS: _ChatterboxFactory


class _ChatterboxVoiceConverter(Protocol):
    sr: int
    ref_dict: object

    def generate(self, *, audio: str, **kwargs: object) -> object: ...


class _ChatterboxVCFactory(Protocol):
    def from_pretrained(self, *, device: str) -> _ChatterboxVoiceConverter: ...


class _ChatterboxVCModule(Protocol):
    ChatterboxVC: _ChatterboxVCFactory


class _TorchSeed(Protocol):
    def manual_seed(self, seed: int) -> object: ...


class _TorchInference(Protocol):
    def inference_mode(self) -> AbstractContextManager[object]: ...


class _DeviceAvailability(Protocol):
    def is_available(self) -> bool: ...


class _TorchBackends(Protocol):
    mps: _DeviceAvailability


class _TorchRuntime(_TorchSeed, Protocol):
    cuda: _DeviceAvailability
    backends: _TorchBackends


class _PerthPkgResourcesCompat(ModuleType):
    """Supply Perth's one legacy resource lookup during its import."""

    def resource_filename(self, package: str, resource: str) -> str:
        module = sys.modules.get(package)
        module_file = getattr(module, "__file__", None)
        if not isinstance(module_file, str):
            raise ImportError(f"Cannot locate package resources for {package}")
        return str(Path(module_file).resolve().parent / resource)


class LocalChatterboxService:
    capabilities = BackendCapabilities(
        name="chatterbox-local",
        synthesis=True,
        transformation=True,
        streaming=False,
        hosted=False,
        output_formats=("wav",),
        supports_reference_voice=True,
    )

    def __init__(
        self, *, device: str = "cpu", conditioning_cache_size: int = 8
    ) -> None:
        if conditioning_cache_size < 1:
            raise ValidationError("Chatterbox conditioning cache size must be positive")
        self.device = device
        self.conditioning_cache_size = conditioning_cache_size
        self._tts_model: _ChatterboxModel | None = None
        self._default_conditioning: object = None
        self._model_identity: tuple[str, str | None] | None = None
        self._snapshot_verifier = SnapshotVerifier()
        self._vc_model: _ChatterboxVoiceConverter | None = None
        self._tts_reference_key: tuple[str, float | None] | None = None
        self._tts_conditioning_cache: OrderedDict[tuple[str, float | None], object] = (
            OrderedDict()
        )

    def unload(self) -> None:
        """Release models and reference conditioning held by this service."""
        self._tts_model = None
        self._default_conditioning = None
        self._tts_reference_key = None
        self._tts_conditioning_cache.clear()
        self._model_identity = None
        self._vc_model = None

    @property
    def model_loaded(self) -> bool:
        """Return whether the TTS weights are resident in this process."""
        return self._tts_model is not None

    @property
    def conditioning_cache_entries(self) -> int:
        """Return the number of reusable reference-conditioning objects."""
        return len(self._tts_conditioning_cache)

    async def synthesize_to_file(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        return self._synthesize_sync(request, destination, overwrite=overwrite)

    async def transform_to_file(
        self,
        request: SpeechTransformationRequest,
        destination: Path,
        *,
        overwrite: bool = False,
    ) -> SpeechArtifact:
        return self._transform_sync(request, destination, overwrite=overwrite)

    def _synthesize_sync(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool,
    ) -> SpeechArtifact:
        if request.output_format is not AudioFormat.WAV:
            raise ValidationError("Local Chatterbox currently writes WAV")
        if destination.exists() and not overwrite:
            raise ArtifactError(f"Output already exists: {destination}")
        chunks = plan_text_chunks(request.text, CHATTERBOX_CHUNK_CHARACTERS)
        return self._render_chunks(
            request, destination, chunks, overwrite=overwrite, allow_split_retry=True
        )

    def _render_chunks(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        chunks: tuple[TextChunk, ...],
        *,
        overwrite: bool,
        allow_split_retry: bool,
    ) -> SpeechArtifact:
        if len(chunks) == 1:
            options = request.chatterbox
            if options is None or options.seed is None:
                options = _direct_chunk_options(request, 1, chunks[0].text)
            return self._render_part(
                replace(request, chatterbox=options),
                destination,
                overwrite=overwrite,
                allow_split_retry=allow_split_retry,
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".yakbox-chatterbox-", dir=destination.parent
        ) as temporary_dir:
            root = Path(temporary_dir)
            parts: list[WavJoinPart] = []
            for index, chunk in enumerate(chunks, start=1):
                path = root / f"chunk-{index:04d}.wav"
                options = _direct_chunk_options(request, index, chunk.text)
                self._render_part(
                    replace(request, text=chunk.text, chatterbox=options),
                    path,
                    overwrite=False,
                    allow_split_retry=allow_split_retry,
                )
                parts.append(WavJoinPart(path, chunk.boundary.value))
            concatenate_wavs(tuple(parts), destination, overwrite=overwrite)
        return SpeechArtifact(
            path=destination.resolve(),
            backend="chatterbox-local",
            voice=request.voice,
            output_format=AudioFormat.WAV,
            bytes_written=destination.stat().st_size,
            sha256=sha256_file(destination),
            duration_seconds=_wav_duration(destination),
            sample_rate=int(self._tts_model.sr) if self._tts_model else None,
        )

    def _render_part(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool,
        allow_split_retry: bool,
    ) -> SpeechArtifact:
        try:
            return self._synthesize_one(request, destination, overwrite=overwrite)
        except _GenerationLimitError:
            length = len(request.text.strip())
            if not allow_split_retry or length < _MINIMUM_SPLIT_RETRY_CHARACTERS:
                raise
            shorter = plan_text_chunks(request.text, length // 2)
            return self._render_chunks(
                request,
                destination,
                shorter,
                overwrite=overwrite,
                allow_split_retry=False,
            )

    def _synthesize_one(
        self,
        request: SpeechSynthesisRequest,
        destination: Path,
        *,
        overwrite: bool,
    ) -> SpeechArtifact:
        try:
            options = request.chatterbox or ChatterboxSynthesisOptions()
            writer = self._load_tts(options)
        except ImportError as error:
            raise BackendUnavailableError(
                "Local Chatterbox is not installed; install with: "
                'uv tool install "yakbox[local]"'
            ) from error
        if self._tts_model is None:
            raise BackendUnavailableError("Local Chatterbox model is not loaded")
        kwargs, exaggeration = _generation_controls(request)
        self._prepare_tts_reference(request, exaggeration)
        waveform = self._tts_model.generate(request.text, **kwargs)
        sample_rate = int(self._tts_model.sr)
        with atomic_output_path(destination, overwrite=overwrite) as temporary:
            writer.save(str(temporary), waveform, sample_rate)
            duration = _validate_synthesis_duration(temporary)
        return SpeechArtifact(
            path=destination.resolve(),
            backend="chatterbox-local",
            voice=request.voice,
            output_format=AudioFormat.WAV,
            bytes_written=destination.stat().st_size,
            sha256=sha256_file(destination),
            duration_seconds=duration,
            sample_rate=sample_rate,
        )

    def _load_tts(self, options: ChatterboxSynthesisOptions) -> _AudioWriter:
        identity = (options.variant, options.model_fingerprint)
        if options.model_directory is not None:
            self._snapshot_verifier.verify(
                options.model_directory,
                variant=options.variant,
                fingerprint=options.model_fingerprint,
            )
        if self._model_identity != identity:
            # Avoid holding two model variants in worker memory at once.
            self._tts_model = None
            self._default_conditioning = None
            self._tts_reference_key = None
            self._tts_conditioning_cache.clear()
            self._model_identity = None
        if options.variant == "mlx-turbo":
            if self.device not in {"auto", "mps"}:
                raise ValidationError("MLX Turbo requires device auto or mps")
            from yakbox.local_mlx import MlxAudioWriter, MlxTurboModel  # noqa: PLC0415 - lazy optional runtime

            if self._tts_model is None or self._model_identity != identity:
                if options.model_directory is None:
                    raise ValidationError("MLX Turbo requires a local model directory")
                self._set_tts_model(MlxTurboModel(options.model_directory), identity)
            return MlxAudioWriter()
        module = _import_chatterbox_module(
            "chatterbox.tts_turbo" if options.variant == "turbo" else "chatterbox.tts"
        )
        factory = cast(
            _ChatterboxFactory,
            getattr(
                module,
                "ChatterboxTurboTTS" if options.variant == "turbo" else "ChatterboxTTS",
            ),
        )
        if self._tts_model is None or self._model_identity != identity:
            self.device = _resolve_device(self.device)
            model = (
                factory.from_local(options.model_directory, self.device)
                if options.model_directory is not None
                else factory.from_pretrained(device=self.device)
            )
            if str(getattr(model, "device", None)) == "mps":
                manage_decoder_memory(model)
            self._set_tts_model(model, identity)
        return TorchAudioWriter()

    def _set_tts_model(
        self, model: _ChatterboxModel, identity: tuple[str, str | None]
    ) -> None:
        self._tts_model = model
        self._model_identity = identity
        self._default_conditioning = copy(model.conds)
        self._tts_reference_key = None
        self._tts_conditioning_cache.clear()

    def _prepare_tts_reference(
        self,
        request: SpeechSynthesisRequest,
        exaggeration: float,
    ) -> None:
        if self._tts_model is None:
            raise BackendUnavailableError("Local Chatterbox model is not loaded")
        if request.reference_audio is not None:
            # Original Chatterbox adjusts emotion in generate(), after loading
            # the speaker embedding and reference tokens. Both are voice-specific.
            variant = request.chatterbox.variant if request.chatterbox else "original"
            reference_key = (
                sha256_file(request.reference_audio),
                None if variant == "original" else exaggeration,
            )
            if reference_key != self._tts_reference_key:
                cached = self._tts_conditioning_cache.get(reference_key)
                if cached is None:
                    _encode_reference(
                        self._tts_model,
                        request.reference_audio,
                        request.chatterbox,
                        exaggeration,
                    )
                    cached = self._tts_model.conds
                    self._tts_conditioning_cache[reference_key] = cached
                    while (
                        len(self._tts_conditioning_cache) > self.conditioning_cache_size
                    ):
                        self._tts_conditioning_cache.popitem(last=False)
                else:
                    self._tts_conditioning_cache.move_to_end(reference_key)
                    self._tts_model.conds = cached
                self._tts_reference_key = reference_key
        elif self._tts_reference_key is not None:
            self._tts_model.conds = copy(self._default_conditioning)
            self._tts_reference_key = None

    def _transform_sync(
        self,
        request: SpeechTransformationRequest,
        destination: Path,
        *,
        overwrite: bool,
    ) -> SpeechArtifact:
        if destination.exists() and not overwrite:
            raise ArtifactError(f"Output already exists: {destination}")
        try:
            vc_module = cast(
                _ChatterboxVCModule,
                _import_chatterbox_module("chatterbox.vc"),
            )
            factory = vc_module.ChatterboxVC
        except ImportError as error:
            raise BackendUnavailableError(
                "Local Chatterbox is not installed; install with: "
                'uv tool install "yakbox[local]"'
            ) from error
        if self._vc_model is None:
            self.device = _resolve_device(self.device)
            self._vc_model = factory.from_pretrained(device=self.device)
        kwargs: dict[str, object] = {}
        if request.reference_audio is not None:
            kwargs["target_voice_path"] = str(request.reference_audio)
        default_reference = self._vc_model.ref_dict
        try:
            with _conditioning_context(None):
                waveform = self._vc_model.generate(
                    audio=str(request.input_path), **kwargs
                )
        finally:
            # Chatterbox replaces its resident reference when a target is supplied.
            self._vc_model.ref_dict = default_reference
        sample_rate = int(self._vc_model.sr)
        with atomic_output_path(destination, overwrite=overwrite) as temporary:
            TorchAudioWriter().save(str(temporary), waveform, sample_rate)
        return SpeechArtifact(
            path=destination.resolve(),
            backend="chatterbox-local",
            voice=request.voice,
            output_format=AudioFormat.WAV,
            bytes_written=destination.stat().st_size,
            sha256=sha256_file(destination),
            sample_rate=sample_rate,
        )


def _encode_reference(
    model: _ChatterboxModel,
    path: Path,
    options: ChatterboxSynthesisOptions | None,
    exaggeration: float,
) -> None:
    with _conditioning_context(options):
        if (
            options
            and options.variant == "turbo"
            and str(getattr(model, "device", None)) == "mps"
        ):
            prepare_turbo_reference(model, str(path), exaggeration)
        else:
            model.prepare_conditionals(str(path), exaggeration=exaggeration)


def _conditioning_context(
    options: ChatterboxSynthesisOptions | None,
) -> AbstractContextManager[object]:
    if options is not None and options.variant == "mlx-turbo":
        return nullcontext()
    torch = cast(_TorchInference, importlib.import_module("torch"))
    return torch.inference_mode()


def _generation_controls(
    request: SpeechSynthesisRequest,
) -> tuple[dict[str, object], float]:
    options = request.chatterbox
    if options is None:
        return {}, 0.5
    kwargs: dict[str, object] = {}
    if options.cfg_weight is not None:
        # Original 0.1.7 builds a two-row decoder even for zero guidance, but
        # creates the second input only for positive weights. This value selects
        # that input path and rounds to exactly zero in the float32 logits.
        kwargs["cfg_weight"] = (
            math.ulp(0.0)
            if options.variant == "original" and options.cfg_weight == 0
            else options.cfg_weight
        )
    exaggeration = options.exaggeration if options.exaggeration is not None else 0.5
    if options.exaggeration is not None:
        kwargs["exaggeration"] = exaggeration
    if options.seed is not None:
        if options.variant == "mlx-turbo":
            module = importlib.import_module("mlx.core")
            module.random.seed(options.seed)
        else:
            torch = cast(_TorchSeed, importlib.import_module("torch"))
            torch.manual_seed(options.seed)
    for name in ("temperature", "top_p", "repetition_penalty"):
        if (value := getattr(options, name)) is not None:
            kwargs[name] = value
    return kwargs, exaggeration


def _import_chatterbox_module(name: str) -> object:
    """Import Chatterbox while bridging Perth's removed resource API."""

    if (
        sys.modules.get("pkg_resources") is not None
        or importlib.util.find_spec("pkg_resources") is not None
    ):
        return importlib.import_module(name)
    previous = sys.modules.get("pkg_resources")
    sys.modules["pkg_resources"] = _PerthPkgResourcesCompat("pkg_resources")
    try:
        return importlib.import_module(name)
    finally:
        if previous is None:
            del sys.modules["pkg_resources"]
        else:
            sys.modules["pkg_resources"] = previous


def _resolve_device(device: str) -> str:
    """Resolve Yakbox's optional ``auto`` value to an explicit torch device."""

    normalized = device.strip().casefold()
    if not normalized:
        raise ValidationError("Local Chatterbox device must not be empty")
    if normalized != "auto":
        return normalized
    try:
        torch = cast(_TorchRuntime, importlib.import_module("torch"))
    except ImportError as error:
        raise BackendUnavailableError(
            "Local Chatterbox is not installed; install with: "
            'uv tool install "yakbox[local]"'
        ) from error
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _direct_chunk_options(
    request: SpeechSynthesisRequest, chunk_index: int, text: str
) -> ChatterboxSynthesisOptions:
    options = request.chatterbox or ChatterboxSynthesisOptions()
    base_seed = options.seed if options.seed is not None else 0
    material = f"{base_seed}:{chunk_index}:{text}".encode()
    seed = int.from_bytes(hashlib.sha256(material).digest()[:4], "big")
    return replace(options, seed=seed)


def _validate_synthesis_duration(path: Path) -> float:
    duration = _wav_duration(path)
    if duration >= _CHATTERBOX_GENERATION_LIMIT_SECONDS:
        raise _GenerationLimitError(
            "Local Chatterbox output approached its generation limit; "
            "reduce the synthesis chunk size"
        )
    return duration


def _wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as audio:
            frames = audio.getnframes()
            sample_rate = audio.getframerate()
    except (OSError, EOFError, wave.Error) as error:
        raise ArtifactError("Local Chatterbox produced an unreadable WAV") from error
    if frames < 1 or sample_rate < 1:
        raise ArtifactError("Local Chatterbox produced an empty WAV")
    return frames / sample_rate
