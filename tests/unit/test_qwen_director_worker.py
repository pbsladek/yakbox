"""Exercise the optional director's audio and generation protocol offline."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from yakbox.speech import qwen_director_worker as worker


@pytest.mark.parametrize(
    ("device", "paired"), [("cpu", False), ("mps", True), ("cuda", True)]
)
def test_offline_director_uses_per_take_sample_offsets_and_decodes_answer_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, device: str, paired: bool
) -> None:
    torch, transformers, soundfile, signal = (MagicMock() for _ in range(4))
    libraries = MagicMock()
    libraries.import_module.side_effect = {
        "torch": torch,
        "transformers": transformers,
        "soundfile": soundfile,
        "scipy.signal": signal,
    }.__getitem__
    monkeypatch.setattr(worker, "importlib", libraries)
    torch.backends.mps.is_available.return_value = device == "mps"
    torch.cuda.is_available.return_value = device == "cuda"
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    processor_loader = transformers.Qwen2_5OmniProcessor.from_pretrained
    model_loader = transformers.Qwen2_5OmniForConditionalGeneration.from_pretrained
    processor = processor_loader.return_value
    model = model_loader.return_value.thinker.eval.return_value.to.return_value
    processor.return_value.to.return_value.input_ids.shape = (1, 32)
    processor.batch_decode.return_value = [" E2 "]
    soundfile.info.return_value.samplerate = 44100
    soundfile.read.return_value = (MagicMock(), 44100)
    samples = list(range(16000))
    signal.resample_poly.side_effect = [samples, list(reversed(samples))]

    paths = ["reference", "solo"] if paired else ["solo"]
    spans = [(0.125, 0.25), (0.5, 0.75)] if paired else [(0.5, 0.75)]
    passage = {
        "text": "Rain.",
        "before": "",
        "after": "",
        "times": spans,
        "id": "chunk",
    }
    result = worker._generate(
        {"focus": "both", "brief": "", "recordings": paths, "passages": [passage]},
        tmp_path,
    )
    assert result == {"chunk": "E2"}
    processor_loader.assert_called_once_with(tmp_path, local_files_only=True)
    assert model_loader.call_args.kwargs["local_files_only"]
    assert not model_loader.call_args.kwargs["enable_audio_output"]
    processor.return_value.to.assert_called_once_with(device, dtype)
    assert signal.resample_poly.call_args.args[1:] == (16000, 44100)
    clips = processor.call_args.kwargs["audio"]
    assert clips == ([samples, samples[::-1]] if paired else [samples])
    assert len(soundfile.read.call_args_list) == len(paths)
    for call, path, (start, end) in zip(
        soundfile.read.call_args_list, paths, spans, strict=True
    ):
        assert call.args == (path,)
        assert call.kwargs["start"] == round(start * 44100)
        assert call.kwargs["stop"] == round(end * 44100)
    assert model.generate.call_args.kwargs["do_sample"] is False
    model.generate.return_value.__getitem__.assert_called_once_with(
        (slice(None), slice(32, None))
    )
