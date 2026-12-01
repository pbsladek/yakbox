"""Control unused Metal allocations during Chatterbox's autoregressive decode."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Protocol, cast

from yakbox.local_mps_cache import decoder_cache_factory

_CHECK_INTERVAL_TOKENS = 16
_CACHE_ALLOWANCE_BYTES = 2 * 1024**3


class _MpsAllocator(Protocol):
    def driver_allocated_memory(self) -> int: ...
    def current_allocated_memory(self) -> int: ...
    def empty_cache(self) -> None: ...


class _DecoderConfig(Protocol):
    num_hidden_layers: int


type _Inputs = tuple[object, ...]
type _Options = dict[str, object]


class _Decoder(Protocol):
    config: _DecoderConfig

    def register_forward_pre_hook(
        self, hook: Callable[[object, _Inputs, _Options], None], *, with_kwargs: bool
    ) -> object: ...


class _T3(Protocol):
    tfmr: _Decoder


class _Chatterbox(Protocol):
    t3: _T3


def manage_decoder_memory(model: object) -> None:
    """Trim idle buffers between decode steps while preserving live model tensors."""
    allocator = cast(_MpsAllocator, importlib.import_module("torch.mps"))
    decoder = cast(_Chatterbox, model).t3.tfmr
    layer_count = decoder.config.num_hidden_layers
    new_cache = decoder_cache_factory()
    steps = 0

    def prepare_step(_module: object, _inputs: _Inputs, options: _Options) -> None:
        nonlocal steps
        if options.get("use_cache") and options.get("past_key_values") is None:
            options["past_key_values"] = new_cache(layer_count)
        steps += 1
        if steps % _CHECK_INTERVAL_TOKENS == 0:
            inactive = (
                allocator.driver_allocated_memory()
                - allocator.current_allocated_memory()
            )
            if inactive > _CACHE_ALLOWANCE_BYTES:
                allocator.empty_cache()

    decoder.register_forward_pre_hook(prepare_step, with_kwargs=True)


class _Samples(Protocol):
    def astype(self, dtype: str, *, copy: bool) -> _Samples: ...


class _TurboReferenceEncoder(Protocol):
    def norm_loudness(
        self, wav: object, sr: int, target_lufs: int = -27
    ) -> _Samples: ...

    def prepare_conditionals(self, path: str, *, exaggeration: float) -> None: ...


def prepare_turbo_reference(model: object, path: str, exaggeration: float) -> None:
    """Keep Turbo's loudness-normalized reference representable on Metal."""
    encoder = cast(_TurboReferenceEncoder, model)
    normalize = encoder.norm_loudness

    def normalize_float32(wav: object, sr: int, target_lufs: int = -27) -> _Samples:
        return normalize(wav, sr, target_lufs).astype("float32", copy=False)

    # Upstream 0.1.7 applies a NumPy float64 gain before the MPS tokenizer.
    # Override only this instance's normalization for this reference encoding.
    attributes = vars(encoder)
    previous = attributes.get("norm_loudness")
    attributes["norm_loudness"] = normalize_float32
    try:
        encoder.prepare_conditionals(path, exaggeration=exaggeration)
    finally:
        if previous is None:
            del attributes["norm_loudness"]
        else:
            attributes["norm_loudness"] = previous
