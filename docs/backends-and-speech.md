# Backends and direct speech

## Backend selection

```console
yakbox setup backends list
yakbox setup backends capabilities fake
yakbox setup backends capabilities chatterbox-local
```

`fake` produces deterministic test audio. `chatterbox-local` generates speech
with original Chatterbox, PyTorch Turbo, or Apple Silicon MLX Turbo.

## Local Chatterbox

Install the local runtime with its [security overrides and exclusions](getting-started.md).
PyTorch defaults to CPU. Set `device = "auto"` to resolve
to CUDA, MPS, or CPU before the upstream model is loaded. Long direct inputs,
previews, and audiobook chapters use the same semantic 500-character maximum.
If a long chunk reaches the model's output limit, Yakbox retries it once in
shorter semantic parts. It publishes the joined output only if every part
finishes within the limit.

Chatterbox synthesis and voice conversion write PCM16 WAV. The CLI can encode
standalone speech as MP3 with `audio speak --format mp3`. Audiobook builds encode
delivery MP3s in their separate FFmpeg stage. A voice-conversion
request without a reference uses the model's default voice, even after an
earlier request used a custom reference.

`audio speak --out sample.mp3` selects MP3 from the file extension. An explicit
`--format` must match the extension when one is present.
`audio speak --profile NAME` uses the current project's nearest manifest.
Pass `--manifest` to use a profile from another project.

```console
yakbox audio speak "A short test." \
  --backend chatterbox-local --voice narrator --out short.wav
yakbox audio convert input.wav \
  --backend chatterbox-local --voice narrator --out converted.wav
yakbox audio batch lines.csv \
  --backend chatterbox-local --voice narrator --out-dir local-output
yakbox audio verify short.wav
yakbox setup models chatterbox status
```

On Apple Silicon, original and PyTorch Turbo Chatterbox use the MPS backend
when selected with `device = "mps"` or resolved by `auto`. The worker caches voice references across character turns.
Original Chatterbox reuses the speaker encoding when only exaggeration changes.
Set `cfg_weight = 0` to disable classifier-free guidance on the original model.

Use an authorized reference recording with a documented rights basis.
Select its named profile on the build target to keep the voice, reference
path, and synthesis settings together.

Chunk audio is assembled at the backend's native PCM format. Explicit pauses
inherit that format, while sentence, clause, and paragraph boundaries receive
stable spacing and short fades. A deterministic per-chunk seed is derived from
the profile seed and chunk identity so cached and regenerated builds agree.

## Archived models

To build offline from a known model, download a trusted snapshot at its full
40-character commit. Keep the weights, tokenizer, configuration, model card,
and license together. Use real files in the archive.

```console
hf download ResembleAI/chatterbox --revision FULL_40_CHARACTER_COMMIT \
  --local-dir models/chatterbox-original
yakbox setup models chatterbox record models/chatterbox-original --variant original \
  --repository ResembleAI/chatterbox --revision FULL_40_CHARACTER_COMMIT
yakbox setup models chatterbox verify models/chatterbox-original --variant original
```

Recording writes a file inventory and fingerprint to
`yakbox-chatterbox-model.toml`. Verification checks the file set, sizes, and
hashes. Set both model fields on the profile, using the fingerprint printed
by the record command:

```toml
[profiles.archived]
backend = "chatterbox-local"
voice = "narrator"
device = "cpu"
variant = "original"
model_directory = "models/chatterbox-original"
model_fingerprint = "COPY_THE_RECORDED_64_HEX_FINGERPRINT"
```

- **Original.** Keep `ve.safetensors`, `t3_cfg.safetensors`,
  `s3gen.safetensors`, `tokenizer.json`, and `conds.pt`.
- **Turbo.** Record `ResembleAI/chatterbox-turbo` with `--variant turbo`.
  Keep `ve.safetensors`, `t3_turbo_v1.safetensors`,
  `s3gen_meanflow.safetensors`, and that revision's tokenizer files.
- **MLX Turbo.** Install the `analysis-qwen` extra and select `device = "auto"`
  or `"mps"`. Record the local conversion with `--variant mlx-turbo` and its
  reviewed `--license MIT` or `--license Apache-2.0`. Include the
  `chatterbox_turbo` configuration, converted weights, `conds.safetensors`,
  tokenizer files, and `s3tokenizer/model.safetensors`. Preserve the original
  notices and review the auxiliary tokenizer's source, revision, and license
  separately.

After verifying a snapshot, print a profile you can paste into the manifest.

```console
yakbox setup models chatterbox verify models/chatterbox-original --variant original \
  --profile-snippet archived
```

The snippet includes the verified model path and fingerprint and uses the
logical voice `narrator`. Change the voice name if your project uses another.

Both Turbo variants reject nonzero `cfg_weight` and `exaggeration`. PyTorch
uses the upstream PerTh watermark. Check voice quality after changing a model
or device with the [local narration QA procedure](local-narration-qa.md).

## Verified short utterances

Chatterbox can add sounds or words to isolated one-, two-, and three-word
requests. The opt-in `context_extract` strategy synthesizes deterministic
longer carriers, locates the target with local MLX Whisper word timestamps,
crops at guarded PCM boundaries, and transcribes the extracted result again.
Candidates with a missing, substituted, repeated, prefixed, or suffixed word
are rejected. An independent energy detector also guards against extra speech
that Whisper did not tokenize.

Install the `local` and `alignment` extras and the pinned Whisper model on
Apple Silicon. One-word results require a listening review bound to the audio
hash by default. See [Whisper inspection and short-audio QA](whisper-and-short-audio.md)
for setup, inspection, and review.

## Direct text sources

Text-taking commands accept one of a positional value, a file, or stdin:

```console
yakbox audio speak "One line." --backend fake --out one.wav
yakbox audio speak --text-file passage.txt --backend fake --out passage.wav
printf 'Piped text.' | yakbox audio speak --text-file - --backend fake --out pipe.wav
```

Use an audiobook's voice profile and pronunciations for a standalone line.

```console
yakbox audio speak "A short announcement." --manifest yakbox.toml --profile default \
  --format mp3 --out announcement.mp3
```

When `--profile` is omitted, Yakbox uses the default target's profile.
The manifest supplies the backend, voice, and model settings. MP3 synthesis
requires FFmpeg and FFprobe and defaults to `speech.mp3`. Set `--speed` from
`0.5` to `2.0` to change the playback tempo of WAV or MP3 speech while
preserving pitch. Tempo changes also require FFmpeg and FFprobe.
For clips under 200 ms, faster playback shortens edge silence to preserve
the speech. Such clips can run longer than the requested tempo would imply.

For a one-off clone, pass a recording you have permission to use.

```console
yakbox audio speak "A short announcement." --reference-audio authorized-voice.wav
```

A direct reference selects local Chatterbox by default. For a manifest
profile, set its logical voice's reference in the manifest.

Pass `--seed N` to set the Chatterbox sampling seed for a standalone line.
Use the same model, text, device, and generation settings when rerendering.

`yakbox audio batch` runs local synthesis sequentially. It validates every input
record before writing audio. CSV requires a unique `text` header, and YAML
requires text values to be strings. Quote YAML text that resembles a number,
boolean, or date. Empty batches and structured records with blank text fail
before synthesis. Plain-text batches skip blank lines.

Use the optional `output` field in CSV or YAML to choose a WAV filename
within the output directory. Each name must be unique. Named outputs keep
their checkpoints when rows are reordered. Use `--only intro,credits` to
render just those rows, by `id` or output filename or stem, in input order.
A targeted run can replace those rows' checkpointed files. Pass `--resume`
to reuse rows whose inputs and audio still match.

```csv
text,output
Welcome to the story.,intro.wav
Thanks for listening.,credits.wav
```

To render rows with different voices, pass `--manifest yakbox.toml` and add a
`profile` column or key. Rows without a profile use the default target's
profile. Each row gets the selected profile's voice and manuscript
pronunciation rules. For local Chatterbox, add an optional `seed` column or
key with an integer from 0 to 4,294,967,295. Changing a seed invalidates only
that row's checkpoint. An omitted seed uses the profile or backend default.

Rerun a batch with `--resume` to reuse files whose input, synthesis settings,
and digest still match. Keep the `.yakbox-batch/` checkpoints in the output
directory. Yakbox regenerates changed or damaged outputs with a checkpoint
and refuses to overwrite existing files without one. Use `--format mp3`
for delivery-ready clips. Yakbox converts scripted `.wav` filenames to
`.mp3` and keeps separate checkpoints for the two formats. MP3 encoding
requires FFmpeg and FFprobe.

Use audiobook builds for chunk caching, durable journals, and resumable
chapter-scale work.

Join standalone PCM WAV clips in playback order.

```console
yakbox audio join intro.wav narration.wav credits.wav --out episode.wav
```

Yakbox fades the join edges. It converts mixed PCM formats to the first
clip's sample rate with FFmpeg and preserves the source files.

To prepare a reference excerpt, select a time range in a PCM WAV.

```console
yakbox audio clip recording.wav --start 01:20 --end 01:40 --out reference.wav
```

Use seconds, `MM:SS`, or `HH:MM:SS`, with optional fractional seconds.
Yakbox rounds each timestamp to the nearest sample frame and preserves the
recording's sample rate, channels, and bit depth. Add `--fade-ms 10` to
soften both cut points while keeping the same frame count. On short clips,
Yakbox limits each fade to half the clip.

## Audition matrices

```console
yakbox audio compare --profile local \
  --text "A brief comparison." \
  --matrix cfg_weight=0.4,0.6 \
  --matrix exaggeration=0.3,0.5
```

Yakbox generates one audition per combination. The report lists the settings
for each file and provides a manifest snippet for the one you choose.

## Local executor and cache reuse

A Chatterbox profile with `executor = "in-process"` runs synthesis in the
calling process. With `executor = "local-process"`, the build opens an
isolated worker or connects to the workspace runtime when enabled. An isolated
worker closes after the last chapter that needs new speech, even when later
chapters still need mastering or verification. The persistent runtime follows
its configured idle timeout.

Replacing a character's reference recording changes the cache identity for
that character's lines and the chapters that contain them. Device and executor
also participate in local render identity. The first build with these keys
can regenerate local audio previously cached by 0.6.0.
