# Backends and direct speech

## Backend selection

```console
yakbox backends list
yakbox backends capabilities fake
yakbox backends capabilities chatterbox-local
```

`fake` produces deterministic test audio. `chatterbox-local` generates speech
with original Chatterbox, PyTorch Turbo, or Apple Silicon MLX Turbo.

## Local Chatterbox

Install the local runtime with its [versioned security overrides](getting-started.md).
PyTorch defaults to CPU. Set `device = "auto"` to resolve
to CUDA, MPS, or CPU before the upstream model is loaded. Long direct inputs,
previews, and audiobook chapters use the same semantic 500-character maximum.
If a long chunk reaches the model's output limit, Yakbox retries it once in
shorter semantic parts. It publishes the joined output only if every part
finishes within the limit.

Chatterbox synthesis and voice conversion write PCM16 WAV directly. Direct
and worker-backed synthesis reject MP3 requests. Audiobook builds create
delivery MP3s during the separate FFmpeg encoding stage. A voice-conversion
request without a reference uses the model's default voice, even after an
earlier request used a custom reference.

```console
yakbox tts "A short test." \
  --backend chatterbox-local --voice narrator --out short.wav
yakbox vc input.wav \
  --backend chatterbox-local --voice narrator --out converted.wav
yakbox batch lines.csv \
  --backend chatterbox-local --voice narrator --out-dir local-output
yakbox verify short.wav
yakbox models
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
yakbox models --record models/chatterbox-original --variant original \
  --repository ResembleAI/chatterbox --revision FULL_40_CHARACTER_COMMIT
yakbox models --verify models/chatterbox-original --variant original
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
yakbox tts "One line." --backend fake --out one.wav
yakbox tts --text-file passage.txt --backend fake --out passage.wav
printf 'Piped text.' | yakbox tts --text-file - --backend fake --out pipe.wav
```

`yakbox batch` runs local synthesis sequentially. It validates every input
record before writing audio. CSV requires a unique `text` header, and YAML
requires text values to be strings. Quote YAML text that resembles a number,
boolean, or date. Empty batches and structured records with blank text fail
before synthesis. Plain-text batches skip blank lines.

Use audiobook builds for chunk caching, durable journals, and resumable
chapter-scale work.

## Audition matrices

```console
yakbox audition --profile local \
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
