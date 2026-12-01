"""Cold-worker regression for alternating reference voices on Apple Silicon."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Protocol, cast

import pytest

from yakbox._process_memory import process_memory_bytes
from yakbox.local_mps_cache import decoder_cache_factory
from yakbox.speech.models import ChatterboxSynthesisOptions, SpeechSynthesisRequest
from yakbox.speech.workers import IsolatedLocalSpeechService

pytestmark = pytest.mark.live

# A cold original-model worker previously exceeded 65 GiB on this passage.
_MAXIMUM_FIXTURE_FOOTPRINT = 16 * 1024**3
_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "local-chatterbox-e2e"
_VOICES = _FIXTURE.parents[2] / "examples" / "local-chatterbox" / "voices"


@pytest.mark.asyncio
async def test_mps_cast_switch_preserves_voice_and_bounds_worker_memory(
    tmp_path: Path,
) -> None:
    if os.environ.get("YAKBOX_RUN_LOCAL_MPS_CAST") != "1":
        pytest.skip("set YAKBOX_RUN_LOCAL_MPS_CAST=1 for the Mac cast regression")
    if sys.platform != "darwin":
        pytest.skip("requires Apple Silicon and PyTorch MPS")
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.fail("the Mac cast regression requires an available MPS device")
    text = (_FIXTURE / "source" / "book.md").read_text().split("\n\n")[1]
    service = IsolatedLocalSpeechService(device="mps", conditioning_cache_size=2)
    hashes: list[str] = []
    peak = 0
    try:
        for index, voice in enumerate(("andy-minter", "caro-davy", "andy-minter")):
            request = SpeechSynthesisRequest(
                text=text,
                voice=voice,
                reference_audio=_VOICES / f"{voice}.wav",
                chatterbox=ChatterboxSynthesisOptions(seed=42, exaggeration=0.44),
            )
            async with asyncio.TaskGroup() as group:
                render = group.create_task(
                    service.synthesize_to_file(request, tmp_path / f"{index}.wav")
                )
                while not render.done():
                    await asyncio.wait((render,), timeout=0.25)
                    if (pid := service.worker_pid) is not None:
                        peak = max(peak, process_memory_bytes(pid) or 0)
                        assert peak < _MAXIMUM_FIXTURE_FOOTPRINT, peak
            hashes.append(render.result().sha256)
        assert peak > 0
        assert hashes[0] == hashes[2]
        assert hashes[1] != hashes[0]
        assert service.conditioning_cache_entries == 2
    finally:
        await service.aclose()


class _TensorView(Protocol):
    def data_ptr(self) -> int: ...


class _AttentionCache(Protocol):
    def update(
        self, keys: object, values: object, layer_idx: int
    ) -> tuple[_TensorView, _TensorView]: ...


def test_mps_attention_cache_preserves_every_frame_across_block_boundaries() -> None:
    if os.environ.get("YAKBOX_RUN_LOCAL_MPS_CAST") != "1" or sys.platform != "darwin":
        pytest.skip("requires the Mac cast regression")
    torch = pytest.importorskip("torch")
    cache = cast(_AttentionCache, decoder_cache_factory()(1))
    pieces = []
    addresses = []
    for length in (63, 1, 1, 64, 10):
        keys = torch.arange(4 * length * 8, device="mps", dtype=torch.float32).reshape(
            2, 2, length, 8
        )
        pieces.append(keys)
        actual_keys, actual_values = cache.update(keys, -keys, 0)
        expected = torch.cat(pieces, dim=-2)
        assert torch.equal(actual_keys, expected)
        assert torch.equal(actual_values, -expected)
        addresses.append(actual_keys.data_ptr())
    assert addresses[0] == addresses[1]
    assert addresses[1] != addresses[2]
    assert addresses[3] == addresses[4]
