# Doctor, configuration, security, and troubleshooting

## Configuration formats

Yakbox user-authored configuration uses TOML or YAML only. Existing project,
voice, pronunciation, dialogue-route, QA-review, and global configuration files
remain TOML. Structured batch inputs and Whisper join specifications use YAML;
JSON configuration files are rejected.

JSON remains in generated reports, journals, CLI `--json` output, JSON Schema
documents, SBOMs, and upstream model files such as `config.json`. Those files
are machine protocols or evidence rather than user configuration. A `$schema`
URI ending in `.schema.json` identifies the standard JSON Schema document and
does not change the TOML or YAML format of the file that references it.

## Doctor

```console
yakbox doctor
yakbox doctor yakbox.toml --target default
yakbox doctor yakbox.toml --backend chatterbox-local --deep
yakbox --json doctor
yakbox doctor --strict
```

The default is offline and read-only. It checks Python/package configuration,
FFmpeg/FFprobe, workspace paths, source readability, free storage, locks, and
atomic writes. `--deep` inspects local runtime/device readiness without loading
a model. Doctor does not contact hosted speech services.

`--strict` also returns exit code 1 when a diagnostic has `warn` status. Skipped
checks remain allowed. Without `--strict`, warnings retain exit code 0 when
there are no failures. The JSON envelope's status and exit code reflect this
policy; the nested Doctor report's `healthy` field continues to describe the
absence of failed checks.

## Initialize a workspace

Set the book metadata when creating a new project:

```console
yakbox init my-book --title "My Book" --author "Author Name" \
  --narrator "Narrator Name" --language en
```

The defaults are `My Audiobook`, `Author Name`, `Narrator Name`, and `en`.
All four metadata values must contain non-whitespace text. `--language` sets
book metadata; it does not select a different synthesis model. Quotes,
backslashes, and Unicode are safely encoded in `yakbox.toml`. Initialization
refuses an existing manifest and preserves existing `pronunciations.toml`
and `source/book.md` files.

To start with an existing manuscript, repeat `--source` in book order.

```console
yakbox init my-book --source opening.md --source chapter-two.txt
yakbox init word-book --source manuscript.docx
yakbox init epub-book --source manuscript.epub
```

Yakbox copies the UTF-8 files into `source/` and records that order in the
manifest. Give the input files distinct names.

Choose a backend when creating the project:

```console
yakbox init local-book --backend chatterbox-local
```

`--backend` accepts `fake` (the default) or `chatterbox-local`.
The local starter uses CPU execution with one model process and one thread.
Install the local dependencies separately using the
[installation guide](installing-and-releasing.md). For voice cloning, configure
your authorized reference audio and its rights basis in the manifest.
Creating a project does not load models or download anything.

Add `--credits` to `init` to create opening and closing Markdown passages from
the title, author, and narrator. Yakbox places the passages before and after
the manuscript files in the manifest.

Project commands look for the nearest `yakbox.toml` in the current
directory or its parents. An explicit manifest path takes precedence.

DOCX and EPUB imports write editable Markdown under `source/`. DOCX heading
styles, including styles based on Heading 1 or Heading 2, define chapter
breaks. EPUB chapter breaks follow headings or spine documents. Yakbox imports
the book title, author, and language when you leave those options unset.
Check the generated chapter list with `yakbox chapters`. Images and page
layout stay in the original document.

## Queue builds

Use one queue file for several books or editions.

```console
yakbox queue --file ~/books/queue.json add /books/novel/yakbox.toml --target release
yakbox queue --file ~/books/queue.json add /books/next/yakbox.toml --chapter 1-3
yakbox queue --file ~/books/queue.json run
```

From another terminal, use `queue list` to see completed chapters and
`queue pause` to stop after the active chapter. Use `queue resume` followed
by `queue run` to continue. Use `queue list --estimate` to see a time range
for the remaining work based on successful local runs and current reuse.
An interrupted runner can restart with
`queue run`, which verifies existing chapter artifacts before reusing them.
Before rendering, the queue checks storage for all pending chapters in the
job. It reads build history once per job, locks the target, and shares one
speech session across chapters. The lock and session close when the job
finishes or pauses. A failed job pauses the queue so you can correct it
before retrying.
Publish finished editions with the usual release command.

## Listen to previews and auditions

Add `--play` to open generated audio in the desktop's default audio player:

```console
yakbox preview --text "A short listening check." --play
yakbox audition --profile default --text "Compare this voice." --play
yakbox audition --profile narrator --profile guest --text "Compare voices." --play
```

The last command requires profiles named `narrator` and `guest`. Audition
samples open in render order; whether they queue or use separate windows
depends on the player. Playback uses `open` on macOS and `xdg-open` on Linux,
so it requires a configured desktop audio application. Player-launch attempts
have a 15-second timeout. A launch failure returns an error and leaves the
generated audio available at the path in the message.

Without `--play`, these commands only generate and report their artifacts.
`--json` can be combined with `--play`: player diagnostics stay out of the
single JSON response. Launching a player does not approve a listening review
or establish narration quality.

To hear a scene with its planned speakers and spoken text, select one chapter
and an inclusive source line range.

```console
yakbox preview --chapter 1 --lines 80-110 --play
```

The preview renders complete planned chunks that overlap those lines. It keeps
pronunciation and dialogue-tag settings and writes a separate preview WAV.
Select at most 2,000 spoken characters and 30 seconds of explicit pauses.
The preview uses direct synthesis and leaves chapter mastering and QA to builds.

## Watch a build

In another terminal, run:

```console
yakbox status --watch
yakbox status --target draft --watch
yakbox status --watch --interval 5 --exit-when-done
```

By default, watch refreshes every two seconds until Ctrl+C, which exits with code
130. It follows the most recently active run for the selected target and
shows completed chapters and stages, reused stages, failures, and active
chapter/stage pairs. It can display an in-progress build before `run.json`
exists and wait for the first build in a new project. An unfinished run with
no target lock is shown as `stopped`.

Builds, release snapshots, assembly, cleanup, and restore take an operating-system
lock on both the target and its output directory. Give each target a separate
output directory. If a process is killed, the kernel releases its locks and
the next build can resume. Leave the lock files in place.

Use `--interval SECONDS` to set a finite, positive refresh interval.
`--exit-when-done` stops at the first terminal run snapshot, including a run
that finished before watching began. It exits 0 for `complete` and 1 for
`failed`, `cancelled`, `interrupted`, or `stopped`. With no run yet, it keeps
waiting. These two options require `--watch`.

Watch mode is read-only. It ignores an incomplete final journal append until
the next refresh and never repairs or truncates the journal. Complete corrupt
records stop the command with an error. Interactive terminals update in
place; redirected output appends a plain snapshot at each refresh.

`--watch` cannot be combined with `--json` or `--quiet`. Use ordinary
`yakbox --json status` for the existing single-document status response.

## Run history and artifact explanations

Ordinary status returns saved `run.json` summaries for the selected target,
newest modification time first, with run ID as the tie-breaker. Runs that
have not written a summary appear only in watch mode. Limit history with:

```console
yakbox status --target default --latest
yakbox status --timings
yakbox --json status --target default --limit 5
```

`--latest` is shorthand for one summary. It cannot be combined with `--limit`,
and neither option can be combined with `--watch`. Filtering and limiting run
history leave the target's artifact totals unchanged. JSON keeps the same
`runs`, `managed_artifacts`, `managed_bytes`, and `unknown_files` fields.

On a failed run, `--latest` shows the chapter and stage, the source lines when
available, and a retry command with the saved profile, stage range, and
resource limits. `--timings` shows elapsed time, time per stage, and the
three slowest chapters from saved performance reports.
It defaults to the latest run. Add `--limit 5` to compare recent runs.

`yakbox explain --artifact VALUE` accepts a planned node ID or its output
path. An unmatched value returns a validation error instead of an empty
successful result. Unknown target, profile, voice, and character names include
close spelling suggestions when available.

## Configuration

User configuration is optional TOML at
`~/.config/yakbox/config.toml`, or `YAKBOX_CONFIG`:

```toml
[defaults]
backend = "fake"
```

Supported environment overrides are `YAKBOX_CONFIG` and `YAKBOX_BACKEND`.
Legacy `[cloud]` settings and provider environment variables are ignored.
See the [migration guide](migration.md#local-models-only) for retired commands.

Missing or malformed manifests are application failures because manifest
loading performs domain validation and may report several related issues.
Direct file arguments such as audio, batch, and shard inputs are validated by Click as usage errors before an operation begins.

Text input accepts `--text-file PATH` or `--text-file -` for stdin. Unreadable
files and invalid UTF-8 return a usage error (exit 2, `invalid_argument` in
JSON) with guidance for correcting the input; errors do not quote its contents.

## Security

- Worker environments omit credentials and unrelated process settings.
- Output and restore paths are contained beneath declared roots.
- Reference voice use requires an explicit rights basis. Keep licenses and
  consent evidence with project records.

## Failure recovery

Build failures identify the failed stage in the journal and progress stream.
A synthesis failure includes the chunk number, source lines, and error category.
Backend exception text stays out of these records because it can contain the
submitted passage.

After a failure or interruption, inspect the workspace and rerun the build:

```console
yakbox status
yakbox artifacts verify
yakbox doctor yakbox.toml
yakbox build
```

Cancellation waits for active media processes and background writers before
releasing the target lock. On resume, Yakbox checks completed artifacts against
the plan and their sidecars. It regenerates unreadable or truncated cached
chunks. If verification reports changed audio, investigate the mismatch before
accepting it. See [Artifacts and releases](artifacts-and-releases.md).

A persistent runtime stays active during synthesis and starts its idle timer
when the operation finishes. Polling status leaves the timer alone. A stop
request cancels active synthesis, waits for its workers and writers, and then
removes the endpoint. On macOS the memory limit includes Metal memory charged
to the server and workers. The runtime checks the limit between operations.
See [Persistent local runtime](manifests-and-sources.md#persistent-local-runtime).

## Troubleshooting

`FFmpeg is required`: install FFmpeg and ensure both `ffmpeg` and `ffprobe` are
on `PATH`, then rerun Doctor.

`Local Chatterbox package is not installed`: install `yakbox[local]` in the
same environment using the versioned security override command in the
[installation guide](installing-and-releasing.md). Start with a one-sentence
direct test. Worker heartbeat logs are under
`.yakbox/runs/RUN_ID/logs/local-worker.log`.

`build already locked`: another target build/cleanup may be active. Do not
delete an active lock. Use Doctor and inspect the recorded run first.

`stage prerequisite ... missing`: a `--from` build requires digest-verified
outputs from earlier stages. Build from synthesis or remove the stage bound.

## Automation and shell completion

Use `--json` before the command. JSON is a versioned, single-document envelope
with a stable `command` discriminator, snake-case error codes, statuses, and
exit codes 0, 1, 2, and 130.

Click completion can be installed for the current shell:

```console
yakbox completion --shell bash > ~/.yakbox-complete.bash
yakbox completion --shell zsh > ~/.yakbox-complete.zsh
yakbox completion --shell fish > ~/.config/fish/completions/yakbox.fish
```

For Bash, source `~/.yakbox-complete.bash` in `~/.bashrc`; for Zsh, source
`~/.yakbox-complete.zsh` in `~/.zshrc`. Bash completion requires Bash 4.4 or
newer. Create the Fish destination directory first and restart the shell.
Regenerate completion after upgrading command surfaces. The command prints
the raw script without terminal formatting; `--json completion --shell zsh`
instead returns the script and shell in the standard CLI envelope. The
existing `_YAKBOX_COMPLETE=SHELL_source yakbox` interface remains available.

For commands that accept an audiobook manifest, completion also suggests its
target and profile names after `--target`, `--profile`, and `--profiles`.
It reads the command's manifest argument, or `yakbox.toml` in the current
directory. Missing or invalid manifests produce no name suggestions.
Completion stays offline and does not load models.
