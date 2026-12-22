# Getting started

## Install

Yakbox supports macOS and Linux with Python 3.14. Install the default CLI without
PyTorch from [PyPI](https://pypi.org/project/yakbox/):

```console
uv tool install --python 3.14 yakbox
```

For local Chatterbox, install the [build prerequisites](installing-and-releasing.md#local-chatterbox)
and run these commands from a Yakbox checkout with both constraint files.

<!-- x-release-please-start-version -->
```console
uv tool install --python 3.14 "yakbox[local]==0.10.0" \
  --overrides constraints/chatterbox-security-overrides.txt \
  --excludes constraints/chatterbox-excludes.txt
```
<!-- x-release-please-end -->

On Apple Silicon, add the local MLX Whisper aligner when using verified
context extraction for short utterances:

<!-- x-release-please-start-version -->
```console
uv tool install --python 3.14 "yakbox[local,alignment]==0.10.0" \
  --overrides constraints/chatterbox-security-overrides.txt \
  --excludes constraints/chatterbox-excludes.txt
```
<!-- x-release-please-end -->

The aligner is optional and runs locally. Install the pinned Whisper model
explicitly with `yakbox setup models whisper install`; audiobook builds never
download it. The model uses about 1.61 GB on disk.

For optional phoneme-level forced alignment, install
`yakbox[local,alignment,phoneme]`, install eSpeak NG with the platform package
manager, and run `yakbox setup models phonemes install`. Builds remain
offline; model downloads occur only through the explicit install command.

FFmpeg and FFprobe are required for mastering, encoding, inspection, and M4B
assembly. Run `yakbox doctor` after installation.

## Build a tiny book

```console
yakbox init my-book --demo
cd my-book
yakbox check
yakbox preview --chapter 1
yakbox plan
yakbox build
yakbox status
yakbox release publish
```

`plan` shows each chapter's new synthesis, cached chunks, approved
repairs, and stages that still need to run.

The demo uses the fake backend to generate test audio offline. To start a
production book with Chatterbox, import the manuscript and check your setup.

```console
yakbox init local-book --source manuscript.docx
yakbox doctor --manifest local-book/yakbox.toml --deep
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

Use `yakbox preview` to hear a short manuscript sample with its configured
speakers. Use `yakbox audio compare` to compare profiles on the same text.
Then run `yakbox build`; unchanged nodes are digest-verified and reused.
With an isolated local worker, the build releases Chatterbox after the last
chapter that needs new speech. A shared workspace runtime follows its idle
timeout.

Add `--play` to `preview` or `audio compare` to open generated audio in the default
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
yakbox build --select changed
yakbox build --select changed --since RELEASE_ID
yakbox build --select failed
yakbox build --select missing
yakbox build --select missing --limit 3
yakbox build --cache-only
yakbox build --memory-aware
```

Use `yakbox project chapters` to find an ID and its source range for `--chapter`.
`plan` accepts the same chapter, target, and stage selections as `build`.
It estimates the pending work from matching local runs, accounting for
chapter and speech-cache reuse. If timing history is missing, the plan names
the stages it cannot estimate.
`--cache-only` reuses finished chapters and assembles pending chapters from
verified speech. If any selected chunk requires synthesis, the build lists
the missing chunk IDs before rendering. The speech backend stays closed.

On Apple Silicon, `--memory-aware` uses measured available memory to limit
local synthesis batch size and reduce parallel media work when memory is
tight. If a worker runs out of memory or is killed, Yakbox retries missing
chunks in smaller batches and keeps completed audio. Set
`memory_aware = true` on a target to use this mode for queued builds too.

`--chapter 2-4,7` accepts ranges, titles, and chapter IDs. Each term must
match, and every chapter in a range must exist. An exact chapter ID takes
precedence when it also looks like a range. Previews and profile
comparisons select one chapter. Production projects start with a single
target. The demo also includes draft, proof, and release targets.
Interactive builds show live node progress. Use `--quiet` to hide progress
and success messages while keeping errors on stderr. A completed build
prints the audio directory and the counts of files written and reused.

Use `--select missing --limit 3` to build at most three missing or stale
chapters in manuscript order. Run the same command again for the next group.

Repeat `--target` to build several targets sequentially. The first failure
stops the invocation. Use `--exclude-chapter` to omit a chapter by its ID,
number, title, or a supported range. Repeat the option to omit several.

```console
yakbox build --target proof --target default --exclude-chapter appendix --media-jobs 1
```

`--media-jobs` sets FFmpeg concurrency for the current invocation. It does
not change the manifest or invalidate cached artifacts. Use `release publish --build`
to publish a local snapshot after a full build passes the release checks.
See [Artifacts, cleanup, and releases](artifacts-and-releases.md).

Use `build --keep-going` to finish independent chapters after a chapter
stage fails. If the speech backend fails to start, the run records the affected
synthesis node and continues with the next chapter. The command exits with
status 1 if any stage failed. A later
build reuses completed work. Use `--refresh-from master` or
`--refresh-from encode_mp3` to regenerate media for the selected chapters.
The refresh requires valid inputs from earlier stages and keeps raw narration.

Run `yakbox --help` for the book workflow and command groups. Project commands
look for the nearest `yakbox.toml` in the current directory or its parents.
Pass `--manifest path/to/yakbox.toml` to select another project. Use
`yakbox plan --json` or `yakbox --json plan` for structured output.
An incremental plan with no changes returns empty node lists and zero
pending stages in the same plan document.
Output flags such as `--quiet` also work on either side of the command.
