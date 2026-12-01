from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from yakbox import local_mps
from yakbox._process_memory import process_memory_bytes
from yakbox.local_mps import prepare_turbo_reference


def test_mps_decoder_releases_only_excess_idle_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allocator = Mock()
    allocator.current_allocated_memory.return_value = 7 * 1024**3
    allocator.driver_allocated_memory.side_effect = [8 * 1024**3, 16 * 1024**3]
    monkeypatch.setattr(
        local_mps, "importlib", SimpleNamespace(import_module=lambda _: allocator)
    )
    new_cache = Mock()
    monkeypatch.setattr(local_mps, "decoder_cache_factory", lambda: new_cache)
    decoder = Mock()
    decoder.config.num_hidden_layers = 30
    local_mps.manage_decoder_memory(SimpleNamespace(t3=SimpleNamespace(tfmr=decoder)))
    callback = decoder.register_forward_pre_hook.call_args.args[0]
    options = {"use_cache": True}
    callback(decoder, (), options)
    assert options["past_key_values"] is new_cache.return_value
    for _ in range(30):
        callback(decoder, (), options)
    new_cache.assert_called_once_with(30)
    allocator.empty_cache.assert_not_called()
    callback(decoder, (), {})
    allocator.empty_cache.assert_called_once_with()


def test_process_memory_measures_this_process_and_handles_exited_pid() -> None:
    assert (process_memory_bytes(os.getpid()) or 0) > 0
    assert process_memory_bytes(2**31 - 1) is None


@pytest.mark.parametrize("fail", [False, True])
def test_turbo_preserves_normalized_audio_and_restores_encoder(fail: bool) -> None:
    samples = Mock()
    received = []

    class Encoder:
        def norm_loudness(self, wav: str, sr: int, target_lufs: int = -27) -> Mock:
            assert (wav, sr, target_lufs) == ("input", 24_000, -24)
            return samples

        def prepare_conditionals(self, path: str, *, exaggeration: float) -> None:
            assert (path, exaggeration) == ("voice.wav", 0.0)
            received.append(self.norm_loudness("input", 24_000, -24))
            if fail:
                raise ValueError("invalid reference")

    encoder = Encoder()
    if fail:
        with pytest.raises(ValueError, match="invalid reference"):
            prepare_turbo_reference(encoder, "voice.wav", 0.0)
    else:
        prepare_turbo_reference(encoder, "voice.wav", 0.0)
    samples.astype.assert_called_once_with("float32", copy=False)
    assert received == [samples.astype.return_value]
    assert "norm_loudness" not in vars(encoder)
