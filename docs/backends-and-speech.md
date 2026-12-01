# Backends and direct speech

## Backend selection

```console
yakbox backends list
yakbox backends capabilities fake
yakbox backends capabilities chatterbox-local
```

`fake` is deterministic test audio. `chatterbox-local` is the on-device
PyTorch backend. Whisper and the other speech-analysis adapters run locally
through isolated workers; they are analysis engines rather than TTS backends.
Hosted speech backends are no longer supported.

## Local Chatterbox

Local direct commands remain synchronous. Audiobook builds isolate local model
execution in a worker process, use one model sequentially, and never share a
PyTorch model through threads or `asyncio.to_thread()`.

CPU is the default device. `auto` remains available as an opt-in and resolves
to CUDA, MPS, or CPU before the upstream model is loaded. Long direct inputs,
previews, and audiobook chapters use the same semantic 500-character maximum.
Reference-voice conditionals are prepared once per reference and exaggeration
setting instead of being recomputed for each chunk.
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
when selected with `device = "mps"` or resolved by `auto`. During decoding,
Yakbox grows each layer's attention cache in blocks of 64 tokens and passes
only the populated portion to the decoder. It also periodically releases
unused Metal buffers. Each reference voice is
encoded in inference mode and can be reused across character turns. Original
Chatterbox reuses the speaker encoding when only exaggeration changes. PyTorch
Turbo keeps loudness-normalized reference audio in float32 on Metal. In
original Chatterbox, `cfg_weight = 0` disables classifier-free guidance.

Keep auditions short. Profile controls include `device`, `cfg_weight`,
`exaggeration`, `seed`, worker timeout, and one-process resource declarations.
Reference audio must have a documented rights basis.
Yakbox adds no additional watermark; upstream Chatterbox embeds its PerTh
watermark in generated local speech.

The local Chatterbox example includes the provenance-tracked Caro Davy, Nick
Whitley, Andy Minter, and Ruth Golding LibriVox prompts. Its default target uses
Caro Davy. Change only the target's `profile` value to select another voice;
the logical voice identity, prompt path, and tuning remain together in the
named profile.

Chunk audio is assembled at the backend's native PCM format. Explicit pauses
inherit that format, while sentence, clause, and paragraph boundaries receive
stable spacing and short fades. A deterministic per-chunk seed is derived from
the profile seed and chunk identity so cached and regenerated builds agree.

Upstream now describes Chatterbox as retired research and no longer maintained.
The existing MIT-licensed code and model snapshots can be archived and used
locally. See [keeping Chatterbox usable](chatterbox-maintenance.md) for verified
local snapshots, Turbo/MLX profiles, private mirrors, and maintaining a fork.
The published package pins several stale ML/UI dependencies.
Yakbox applies reviewed, versioned uv overrides to fixed
releases and audits the complete local stack as a release blocker. Use the
local installation command in the
[installation guide](installing-and-releasing.md); omitting its override file
is intentionally unsupported. The default yakbox install does not contain the
machine-learning stack.

Resemble Perth 1.0.1 still uses the removed `pkg_resources.resource_filename`
API to locate its bundled watermark model. Yakbox supplies that one resource
lookup through a temporary `importlib`-based compatibility bridge while Perth
imports, allowing the secure Setuptools release to remain installed. The
bridge does not replace or disable the upstream watermark implementation.
Torchaudio 2.11 writes audio through TorchCodec, so the local extra includes
the matching BSD-licensed TorchCodec runtime instead of failing after model
generation.

## Verified short utterances

Chatterbox can add sounds or words to isolated one-, two-, and three-word
requests. The opt-in `context_extract` strategy synthesizes deterministic
longer carriers, locates the target with local MLX Whisper word timestamps,
crops at guarded PCM boundaries, and transcribes the extracted result again.
Candidates with a missing, substituted, repeated, prefixed, or suffixed word
are rejected. An independent energy detector also guards against extra speech
that Whisper did not tokenize.

This path currently requires Apple Silicon, the `local` and `alignment`
extras, and the explicitly installed, pinned 1.61 GB Whisper Large-v3-Turbo model. One-word results require a
hash-bound listening review by default. Candidate audio and privacy-safe reports
are retained when `keep_candidates = true`; manuscript and carrier text are
represented by hashes in reports. See the
[short-utterance design and test plan](short-utterance-synthesis.md).
Use [Whisper inspection and short-audio QA](whisper-and-short-audio.md) for
model management, take inspection, focused generation, and listening review.

## Direct text sources

Text-taking commands accept one of a positional value, a file, or stdin:

```console
yakbox tts "One line." --backend fake --out one.wav
yakbox tts --text-file passage.txt --backend fake --out passage.wav
printf 'Piped text.' | yakbox tts --text-file - --backend fake --out pipe.wav
```

The direct commands and audiobook nodes share validation, backend resolution,
artifact models, and errors. Direct commands are useful
for testing and automation, but the audiobook lifecycle is the primary
interface for chapter-scale work.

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

The Cartesian product is deterministic. Outputs are profile-named ordinary
audio files plus a report containing resolved values and a persistable
manifest snippet. Listening and choosing does not create hidden approval
state.
