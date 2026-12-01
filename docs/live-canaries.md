# Live backend canaries

Normal tests never download a model or synthesize with
real Chatterbox. Live canaries are separately marked, disabled by default, and
use only the text `Hi.`.

## Local Chatterbox

The local canary uses one isolated worker, one thread, one short request, and a
bounded timeout:

```console
uv sync --frozen --all-groups --extra local
YAKBOX_RUN_LOCAL_LIVE=1 \
YAKBOX_LIVE_LOCAL_DEVICE=auto \
uv run pytest --force-enable-socket -m live \
  tests/live/test_local_chatterbox_live.py
```

The `Local model canary` GitHub workflow requires a deliberately configured self-hosted runner carrying
the `yakbox-chatterbox` label. It does not consume a general hosted runner or
attempt a whole chapter.

On Apple Silicon, the round-trip canary runs the real Chatterbox worker and
then inspects its WAV with the pinned local Whisper model. It checks that the
matching transcript passes and an intentionally different transcript fails.
Install the [Whisper runtime and model](whisper-and-short-audio.md#install-and-verify-the-runtime)
before running it.

```console
uv sync --frozen --all-groups --extra local --extra alignment
HF_HUB_OFFLINE=1 YAKBOX_RUN_LOCAL_ROUNDTRIP=1 YAKBOX_LIVE_LOCAL_DEVICE=auto \
  uv run --no-sync pytest -m live tests/live/test_local_chatterbox_live.py -k whisper
```

## Local narration E2E

The canary does not assess audiobook behavior or narration quality. The
separate opt-in local E2E suite runs the real CLI across validation, planning,
twenty-five-voice auditioning, a full raw/mastered/MP3 build, inspection, and cache
reuse. It preserves a technical report and human listening scorecard. See
[Local narration QA](local-narration-qa.md) for the command, corpus, metrics,
and review procedure.

### Apple Silicon cast and memory regression

With the local extra and cached original Chatterbox weights, run
`YAKBOX_RUN_LOCAL_MPS_CAST=1 uv run pytest -m live tests/live/test_local_mps_cast.py`.
It renders the same passage as Andy Minter, Caro Davy, and Andy Minter again
in one MPS worker. It checks that the returning voice produces identical PCM,
that the other voice differs, and that the worker stays below the fixture's
16 GiB physical-footprint budget.
