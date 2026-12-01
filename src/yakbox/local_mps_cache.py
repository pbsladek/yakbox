"""Append-only attention storage for Chatterbox's single-sequence MPS decode."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, Protocol, Self

_BLOCK_TOKENS = 64


class _Tensor(Protocol):
    shape: tuple[int, ...]

    def new_empty(self, shape: tuple[int, ...]) -> Self: ...
    def narrow(self, dim: int, start: int, length: int) -> Self: ...
    def copy_(self, source: Self) -> Self: ...


def _append(storage: _Tensor | None, states: _Tensor, start: int, end: int) -> _Tensor:
    if storage is None or end > storage.shape[-2]:
        capacity = ((end + _BLOCK_TOKENS - 1) // _BLOCK_TOKENS) * _BLOCK_TOKENS
        grown = states.new_empty((*states.shape[:-2], capacity, states.shape[-1]))
        if storage is not None and start:
            grown.narrow(-2, 0, start).copy_(storage.narrow(-2, 0, start))
        storage = grown
    storage.narrow(-2, start, end - start).copy_(states)
    return storage


def decoder_cache_factory() -> Callable[[int], object]:
    """Load Transformers lazily and create an independent cache per utterance."""
    cache_utils = importlib.import_module("transformers.cache_utils")
    # The base class is optional. Keep the tensor contract structural so this
    # adapter can be checked with or without PyTorch and Transformers installed.
    dynamic_layer: Any = cache_utils.DynamicLayer

    class BlockLayer(dynamic_layer):
        key_storage: _Tensor | None = None
        value_storage: _Tensor | None = None

        def update(
            self,
            key_states: _Tensor,
            value_states: _Tensor,
            *_args: object,
            **_kwargs: object,
        ) -> tuple[_Tensor, _Tensor]:
            start = self.get_seq_length()
            end = start + key_states.shape[-2]
            self.key_storage = _append(self.key_storage, key_states, start, end)
            self.value_storage = _append(self.value_storage, value_states, start, end)
            self.is_initialized = True
            self.keys = self.key_storage.narrow(-2, 0, end)
            self.values = self.value_storage.narrow(-2, 0, end)
            return self.keys, self.values

    def new_cache(layer_count: int) -> object:
        return cache_utils.Cache(layers=[BlockLayer() for _ in range(layer_count)])

    return new_cache
