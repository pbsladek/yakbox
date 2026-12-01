# Local narration QA

## Smoke tests

Install the local extra and run one short synthesis request to check that a
Chatterbox worker can load the model and write a WAV.

```console
uv sync --frozen --all-groups --extra local
YAKBOX_RUN_LOCAL_LIVE=1 YAKBOX_LIVE_LOCAL_DEVICE=auto \
  uv run --no-sync pytest --force-enable-socket -m live \
  tests/live/test_local_chatterbox_live.py::test_short_local_chatterbox_canary
```

On Apple Silicon, install the [Whisper runtime and model](whisper-and-short-audio.md#install-and-verify-the-runtime)
to check that the generated speech passes for the expected text and fails for
a different transcript.

```console
uv sync --frozen --all-groups --extra local --extra alignment
HF_HUB_OFFLINE=1 YAKBOX_RUN_LOCAL_ROUNDTRIP=1 YAKBOX_LIVE_LOCAL_DEVICE=auto \
  uv run --no-sync pytest -m live tests/live/test_local_chatterbox_live.py -k whisper
```

To check cast switching and memory use on MPS, run the following with the
original Chatterbox weights cached. The test renders Andy, Caro, then Andy
in one worker and checks voice identity and peak physical footprint.

```console
YAKBOX_RUN_LOCAL_MPS_CAST=1 uv run --no-sync pytest -m live tests/live/test_local_mps_cast.py
```

## Build and listen to a chapter

The end-to-end test runs the CLI, auditions every fixture voice, builds a
character-routed chapter, and checks cache reuse. The manual GitHub Actions
canary workflow can also run it on a configured self-hosted runner.

```console
uv sync --frozen --all-groups --extra local
YAKBOX_RUN_LOCAL_E2E=1 \
YAKBOX_LIVE_LOCAL_DEVICE=auto \
YAKBOX_LOCAL_E2E_OUTPUT="$PWD/build/local-chatterbox-e2e" \
uv run --no-sync pytest --force-enable-socket -m live -s \
  tests/live/test_local_chatterbox_e2e.py
```

Each run creates a new `run-*` directory with narration and dialogue auditions,
the raw chapter, the mastered WAV, and the delivery MP3. The technical report,
`qa/report.json`, records file hashes, loudness, peaks, speaking rate, and the
source lines and frame positions of joins. It checks silence at planned pauses
and signal discontinuities at their edges. The thresholds and required voices
are defined in `tests/fixtures/local-chatterbox-e2e/qa.toml`.

Listen once without the manuscript to judge whether the dialogue and events
are clear. Then follow the source and use the join timestamps to check
pronunciation, pauses, character changes, and continuity. The fixture routes
Andy Minter to narration, Caro Davy to Mara, and Nick Whitley to Wren.

Use the rubric in `qa/listening-review.md` and record the decision in
`qa/listening-review.toml`. Keep the review pending until a named reviewer
records the preferred profile, approved settings, timezone-aware review time,
scores for each voice and chapter dimension, and observations for each required
join. Approval requires passing scores and joins and an empty list of blocking
defects. A passing technical report alone cannot establish narration quality.

Validate the review against the original report hash, substituting the actual
run directory:

```console
YAKBOX_NARRATION_REVIEW="$PWD/build/local-chatterbox-e2e/run-123/qa/listening-review.toml" \
  uv run pytest -m live tests/live/test_narration_review.py
```
