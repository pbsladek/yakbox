import pytest

from yakbox.audiobook.chapter_cues import _timeline_frames
from yakbox.errors import ArtifactError


@pytest.mark.parametrize("second_start", [2, 8])
def test_mix_timeline_rejects_reversed_or_overlapping_chunks(second_start: int) -> None:
    timeline: dict[str, object] = {
        "synthesis_fingerprint": "current",
        "total_frames": 20,
        "chunks": [
            {"start_frame": 4, "end_frame": 10},
            {"start_frame": second_start, "end_frame": 16},
        ],
    }

    with pytest.raises(ArtifactError, match="invalid mix timing"):
        _timeline_frames(timeline, "current", 2)
