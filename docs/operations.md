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
yakbox --json status --target default --limit 5
```

`--latest` is shorthand for one summary. It cannot be combined with `--limit`,
and neither option can be combined with `--watch`. Filtering and limiting run
history leave the target's artifact totals unchanged. JSON keeps the same
`runs`, `managed_artifacts`, `managed_bytes`, and `unknown_files` fields.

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

Every build stage journals its start, completion, or failure. A failed or
cancelled build releases its target lock and is resumed by the next ordinary
`yakbox build`. Completed artifacts are reused only after their sidecar,
planned path, identity, dependencies, fingerprint, size, and digest match.
Sidecar paths must stay inside the target's managed output root.
When a build needs a chunk again, an unreadable cache sidecar or a truncated
cached WAV counts as a cache miss. Backend startup failures appear in run
history and can be resumed. After a retry completes or reuses a previously
failed stage, `yakbox build --failed` no longer selects it from the resumed run.

Cancellation stops active FFmpeg/FFprobe processes and waits for background
writers to finish before releasing the target lock. A filesystem copy already
in progress must finish before cancellation returns; another build cannot
start writing the same target during that interval. Mixed-format chunk
conversion uses the same media concurrency limit as mastering and encoding,
and skips chunks already in the required PCM format.

Audio inspection and canonical analysis use the first audio stream (`a:0`)
consistently, including files with multiple audio tracks. Quality measurements
are cached independently of policy limits for an unchanged file within the
current process. Changing a policy re-evaluates the stored measurements;
changing the file invalidates them. Edge-silence limits below 250 ms are
measured without the former 250 ms detection floor. Decimal and scientific
notation in FFmpeg timestamps are supported, including silence starts within
one sample of zero. Media diagnostics are drained continuously with a bounded
in-memory tail; required quality metrics are extracted as they arrive.

Existing mastered, delivery, and inspection artifacts need to rebuild under
the updated media algorithms.

Use these read-only checks before repairing anything:

```console
yakbox status
yakbox artifacts verify
yakbox doctor yakbox.toml
```

FFmpeg, FFprobe, local-worker, disk preflight, and stage failures retain the run journal and do not leave owned
`.part` or chunk files. If valid audio was externally changed,
`yakbox artifacts verify` reports the mismatch; rebuild from source rather
than accepting unexplained bytes.

Local worker timeouts cover stalled request writes as well as waits for
per-item progress. Analysis batch deadlines cover the worker handshake,
request write, and response reads.
Rejected analysis-worker handshakes and response frames discard the process,
so the next request starts with a fresh handshake.

Completed speech chunks share file storage with their synthesis-cache entry
when the filesystem supports hard links. Normalization replaces its staging
file, preserving the original cached audio.

Persistent-runtime idle shutdown counts time since the latest completed
speech operation, including failed operations. Status polling leaves the idle
timer alone. The runtime stays alive while an operation is active.

Persistent Chatterbox inference runs in a supervised child process. Status and
stop requests remain responsive while it is busy. Shutdown cancels active
synthesis, waits for its child process and writers, then removes the endpoint;
queued requests cannot start new inference during shutdown. The memory limit
uses the current memory of the server and its synthesis workers. On macOS,
this includes the Metal allocations charged to each process. The runtime checks
its limit between operations.

Bounded Whisper inspection materializes only the requested PCM range plus one
second of context on either side. Word, segment, signal, and clip coordinates
are returned in the original chapter's time base. Its independent, unprompted
transcription has a bounded in-process cache keyed by audio and decoder options;
changing expected text never substitutes a prompted decode for that evidence.
Decoded audio is shared by the passes for a request. The updated alignment
fingerprint invalidates prior cached results.

Repair assembly streams unchanged chapter sections and retains only a short
output tail for crossfades. Speech-region detection also reads bounded PCM
windows. Replacement audio is prepared once, and multi-repair assembly still
uses the immutable source frame coordinates and one output commit.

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
