# Getting started

## Install

Yakbox supports macOS and Linux with Python 3.14. Install the default CLI without
PyTorch from [PyPI](https://pypi.org/project/yakbox/):

```console
uv tool install --python 3.14 yakbox
```

Install local Chatterbox only on a machine intended to run the model:

<!-- x-release-please-start-version -->
```console
uv tool install --python 3.14 "yakbox[local]==0.7.0" \
  --overrides https://raw.githubusercontent.com/pbsladek/yakbox/v0.7.0/constraints/chatterbox-security-overrides.txt
```
<!-- x-release-please-end -->

On Apple Silicon, add the local MLX Whisper aligner when using verified
context extraction for short utterances:

<!-- x-release-please-start-version -->
```console
uv tool install --python 3.14 "yakbox[local,alignment]==0.7.0" \
  --overrides https://raw.githubusercontent.com/pbsladek/yakbox/v0.7.0/constraints/chatterbox-security-overrides.txt
```
<!-- x-release-please-end -->

The aligner is optional and runs locally. Install the pinned Whisper model
explicitly with `yakbox whisper models install`; audiobook builds never
download it. The model uses about 1.61 GB on disk.

For optional phoneme-level forced alignment, install
`yakbox[local,alignment,phoneme]`, install eSpeak NG with the platform package
manager, and run `yakbox whisper phoneme-models install`. Builds remain
offline; model downloads occur only through the explicit install command.

FFmpeg and FFprobe are required for mastering, encoding, inspection, and M4B
assembly. Run `yakbox doctor` after installation.

## Build a tiny book

```console
yakbox init my-book
cd my-book
yakbox validate
yakbox chapters
yakbox plan
yakbox audition --profile default --text "A short voice check."
yakbox build --dry-run
yakbox build
yakbox status
yakbox release check --write-manifest
```

`build --dry-run` shows each chapter's new synthesis, cached chunks, approved
repairs, and stages that still need to run.

The starter manifest uses the fake backend, so this workflow is fast and
offline. The fake backend produces test fixtures, not listening-quality audio.
Switch the profile to `chatterbox-local` when the source and plan
are correct. For a new project, select the backend at creation instead:

```console
yakbox init local-book --backend chatterbox-local
```

Local dependencies and voice references must be configured separately; see
[workspace initialization](operations.md#initialize-a-workspace).

The normal build DAG is:

```text
normalized source
  -> raw synthesis
  -> mastered WAV chapter
  -> optional manuscript-verification release gate
  -> delivery MP3 chapter
  -> technical inspection
  -> optional M4B and immutable release evidence
```

Mastered WAV chapters are retained as the production masters. MP3 chapters are
the default delivery set. M4B assembly is optional.

## Everyday loop

Use `yakbox audition` for short, isolated profile comparisons. Use
`yakbox preview` for a bounded sample that does not mutate production state.
Then run `yakbox build`; unchanged nodes are digest-verified and reused.
With an isolated local worker, the build releases Chatterbox after the last
chapter that needs new speech. A shared workspace runtime follows its idle
timeout.

Add `--play` to `preview` or `audition` to open generated audio in the default
desktop player. For example:

```console
yakbox preview --text "A short listening check." --play
```

In another terminal, `yakbox status --watch` refreshes chapter and stage
progress every two seconds. Press Ctrl+C to stop watching. See the
[operations guide](operations.md#watch-a-build) for output modes and recovery.

Interrupted builds retain append-only journals and resume by default:

```console
yakbox build
yakbox build --no-resume
```

`--no-resume` starts a new run but still permits safe artifact reuse. Expert
stage selectors cannot make an incomplete graph releasable:

```console
yakbox build --through synthesize
yakbox build --from master
yakbox build --stage inspect
yakbox build --changed
yakbox build --changed --since RELEASE_ID
yakbox build --failed
yakbox build --missing
yakbox build --missing --max-chapters 3
yakbox build --cache-only
yakbox build --memory-aware
```

Use `chapters` to find an ID and its source range for `--chapter`.
`plan` and `build --dry-run` show a time range when matching local run
history covers the pending stages. They account for current chapter and
speech-cache reuse. An unknown range identifies the stages that need
timing history.
`--cache-only` reuses finished chapters and assembles pending chapters from
verified speech. If any selected chunk requires synthesis, the build lists
the missing chunk IDs before rendering. The speech backend stays closed.

On Apple Silicon, `--memory-aware` uses measured available memory to limit
local synthesis batch size and reduce parallel media work when memory is
tight. If a worker runs out of memory or is killed, Yakbox retries missing
chunks in smaller batches and keeps completed audio. Set
`memory_aware = true` on a target to use this mode for queued builds too.

`--chapter 2-4,7` accepts one selector containing ranges and comma-separated
titles or chapter IDs. `--chapters` remains a compatibility alias; it is not a
repeatable option.
Targets can inherit from another target and define their normal stage range.
Starter projects include `--mode draft`, `--mode proof`, and `--mode release`
targets. Interactive builds show live node progress; `--json`, `--quiet`,
non-TTY output, and `--no-progress` remain clean for automation.
`--quiet` and `--verbose` are mutually exclusive.

Use `--missing --max-chapters 3` to build at most three missing or stale
chapters in manuscript order. Run the same command again for the next group.

Repeat `--target` to build several targets sequentially. The first failure
stops the invocation. Use `--exclude-chapter` to omit a chapter by its ID,
number, title, or a supported range. Repeat the option to omit several.

```console
yakbox build --target proof --target default --exclude-chapter appendix --media-jobs 1
```

`--media-jobs` sets FFmpeg concurrency for the current invocation. It does
not change the manifest or invalidate cached artifacts. Use `build --publish`
to publish a local snapshot after a full build passes the release checks.
See [Artifacts, cleanup, and releases](artifacts-and-releases.md).

Use `build --keep-going` to finish independent chapters after a chapter
stage fails. The command exits with status 1 if any stage failed. A later
build reuses completed work. Use `--refresh-from master` or
`--refresh-from encode_mp3` to regenerate media for the selected chapters.
The refresh requires valid inputs from earlier stages and keeps raw narration.

All commands accept `--help`. Put global machine-output options before the
command, for example `yakbox --json plan`.
