# Manifests, sources, and pronunciations

`yakbox.toml` is the only required project file. Paths are relative to its
directory, and generated output must not contain source files.

```toml
"$schema" = "https://yakbox.dev/schemas/audiobook-manifest-v1.schema.json"
schema_version = 1
sources = ["source/book.md"]
pronunciations = "pronunciations.toml"

[book]
title = "Example Book"
author = "Example Author"
narrator = "Example Narrator"
language = "en"
subtitle = "An Example"
publisher = "Example Press"
genre = "Science Fiction"
series = "Example Cycle"
series_position = 1
isbn = "9780000000000"
publication_date = "2026-07-31"
cover = "assets/cover.jpg"

[voices.narrator]
display_name = "Narrator"
rights_basis = "not_applicable"

[profiles.local]
backend = "chatterbox-local"
voice = "narrator"
device = "cpu"
cfg_weight = 0.5
exaggeration = 0.5
seed = 42
max_processes = 1
threads_per_process = 1
worker_timeout_seconds = 3600

[targets.default]
profile = "local"
output_root = "build/yakbox"
chunk_chars = 500
mastering = true
mastering_lufs = -18.0
mastering_true_peak_dbfs = -3.0
wav_sample_rate = 44100
mp3_bitrate = "192k"
m4b = false
m4b_bitrate = "192k"
media_concurrency = 2

[targets.release]
extends = "default"
output_root = "build/yakbox-release"
m4b = true
quality_min_lufs = -23.0
quality_max_lufs = -16.0
quality_max_true_peak_dbfs = -1.0
quality_max_leading_silence_seconds = 2.0
quality_max_trailing_silence_seconds = 2.0

[retention]
keep_successful_runs = 3
audition_days = 30
preview_days = 7
raw_until_release = true
```

Logical voices describe identity, consent/rights, and optional reference
audio. Profiles describe backend render settings. Targets describe execution,
formats, limits, and output policy. Keeping those concerns separate allows the
same narrator identity to be auditioned on more than one backend.

Local Chatterbox defaults to `cpu`. Set `device = "auto"` only when Yakbox
should select CUDA, then MPS, then CPU from the available PyTorch runtimes.
Chatterbox requests are capped at 500 characters even when a target declares a
larger generic `chunk_chars` value. The base seed defaults to `0`; each request
derives a stable chunk-specific seed from it.

The `sources` array can mix explicit paths with globs such as
`"source/chapter-*.md"`. Each glob adds matching Markdown and text files in
filename order at its position in the array. Use zero-padded filenames to
keep numbered chapters in order. A glob that matches no source files is an
error.

Set `mp3_quality` from 0 to 9 for variable-bitrate chapter delivery. Smaller
numbers favor quality and larger sizes. Omit it to use `mp3_bitrate`.

With mastering enabled, `mastering_lufs` sets the integrated loudness
target from −70 to −5 LUFS. `mastering_true_peak_dbfs` sets the true-peak
ceiling from −9 to 0 dBFS. Changing either setting remasters and re-encodes
affected chapters using their existing narration. Set `wav_bit_depth = 16`
for smaller masters or `24` for 24-bit PCM. Mastering defaults to 24 bits.
With mastering disabled, a bit-depth setting preserves the source channel
layout and sample rate. Omitting it keeps the original WAV.

Set `sentence_pause_ms` or `paragraph_pause_ms` on a target to change the
silence inserted at those joins. Each takes an integer from 0 to 30,000.
The defaults are 100 ms for sentence joins and 250 ms for paragraph joins.
Explicit manuscript pauses take precedence. Set `chapter_lead_ms` and
`chapter_tail_ms` to add silence at the chapter edges. Both default to 0
and accept up to 30,000 ms. Yakbox reassembles and remasters the chapters
from cached speech when you change these settings.

Set `title`, `subtitle`, or `narrator` on a target to override the shared
book credits for that edition. The overrides are recorded in published
snapshots and embedded in MP3 and M4B delivery metadata. M4B stores the
subtitle in the description field. Credit edits reuse existing speech and
WAV masters.

## Spoken locale

Set `spoken_locale = "en-GB"` on a target to expand written numbers for
synthesis. Supported values are `en-US`, `en-GB`, `fr-FR`, and `es-ES`.
Yakbox uses the locale's decimal and grouping separators, reads ISO and
slash-form dates, and expands common currencies, units, and abbreviations.
It speaks explicit positive and negative signs.
For example, `£1.20` becomes “one pound and twenty pence” in an English
edition. Explicit pronunciation rules run first. Source Markdown stays
editable in its original written form.

Standalone speech and batches that use the manifest inherit the default
target's locale. Build targets can choose their own locale independently.

## Music and sound cues

Put audio files inside the workspace and name them in the manifest.

```toml
[audio_cues.intro]
path = "audio/opening.wav"
mode = "insert"
gain_db = -9
fade_in_ms = 50
fade_out_ms = 250

[audio_cues.room]
path = "audio/room-tone.wav"
mode = "overlay"
gain_db = -22
```

Place each cue on its own line inside a chapter, between spoken blocks.

```markdown
# Chapter One

<!-- yakbox:audio:cue name=intro -->

The station clock read midnight.

<!-- yakbox:audio:cue name=room -->

A door opened at the end of the platform.
```

Use `insert` to add to chapter duration or `overlay` to mix under the
narration. An overlay ends with the chapter. Yakbox mixes cues during
mastering, even when loudness normalization is disabled. Changing a cue,
its placement, or its audio file reuses the existing narration. The output
storage estimate includes explicit pauses and inserted cues. Free-space
checks also reserve room for temporary cue audio and chapter mixes.

## Character voices and performance

Use a character's `mix` table to balance the finished audio.

```toml
[characters.mara.mix]
gain_db = -3
bass_db = 2
treble_db = -1
pan = 0.25
```

Gain accepts -24 to +24 dB. Bass and treble are gentle shelving filters
that accept -12 to +12 dB. Yakbox lowers the whole mix if a boost would clip,
preserving the relative levels between characters. Pan runs from -1 on the
left to 1 on the right.
A cast target with panning writes stereo masters for every chapter so the
chapters assemble together. Mix edits rebuild the affected delivery audio
from the existing narration.

Set `match_cast_levels = true` on a build target to balance character
dialogue against that chapter's narrator during mastering. This is off by
default. Yakbox measures the 60th percentile RMS of 20 ms windows above
−45 dBFS in each turn. It skips turns with less than 100 ms of activity.
It matches each dialogue role's median to the narrator's median and corrects
65% of the remaining difference per line, up to a total automatic adjustment
of ±10 dB. Narration within 2 dB of its median stays unchanged. For louder
or softer narration Yakbox corrects 65% of the excess, capped at ±3.5 dB.
The gain stays constant throughout a line, preserving dynamics
within the performance. A character's manual gain is added to that adjustment
within the existing ±24 dB limit. EQ and pan still apply.

Solo targets, chapters without dialogue, and chapters with no measurable
narrator get no automatic adjustment. The raw recording, timing, and
synthesis cache stay intact. Use a cache-only build to compare mixes.
Check the mastered audio for timbre, background noise and intentional
whispers. Level matching cannot repair a poor recording.

Set `single_voice = true` on a target for a solo edition of a cast manuscript.
Yakbox renders the full prose and spoken attribution with the target's
profile and ignores speaker routing for that edition. A separate cast target
can use the same source files.

Map the narrator and each speaking character to a declared profile. Character
names are lowercase identifiers because the same names appear in source
directives and plan output.

```toml
[characters.narrator]
display_name = "Narrator"
profile = "andy-minter"
gender = "male"

[characters.character-1]
display_name = "Character 1"
profile = "caro-davy"
gender = "female"
cfg_weight = 0.34
exaggeration = 0.44
seed = 42

[characters.character-2]
display_name = "Character 2"
profile = "nick-whitley"
gender = "male"
cfg_weight = 0.2
exaggeration = 0.44
seed = 42

[characters.character-3]
display_name = "Character 3"
profile = "ruth-golding"
gender = "female"

[characters.character-4]
display_name = "Character 4"
profile = "bill-boerst"
gender = "male"

[characters.character-5]
display_name = "Character 5"
profile = "john-greenman"
gender = "male"

[dialogue]
attribution_assistance = "warn"
short_utterance_words = 3
strip_attribution_tags = true
expressive_tag_handling = "context"
retain_first_attribution_per_scene = false
# routes = "dialogue-routes.toml"

[whisper_qa]
chapter_verification = true
cache_enabled = true
cache_directory = ".yakbox/cache/whisper"
join_coalesce_gap_ms = 100
manuscript_aliases = { mara = ["marah"] }
phoneme_alignment = true
phoneme_backend = "wav2vec2-ctc"
phoneme_model = "facebook/wav2vec2-lv-60-espeak-cv-ft"
phoneme_revision = "c43348bbaa5a77692c8e7bf3409d683474fdf2a4"
phoneme_language = "en-us"
minimum_phoneme_confidence = 0.2

[short_utterances]
strategy = "context_extract"
maximum_words = 3
candidate_count = 5
prefer_natural_context = true
carrier_positions = ["middle"]
alignment_backend = "mlx-whisper"
alignment_model = "mlx-community/whisper-large-v3-turbo"
alignment_revision = "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"
alignment_aliases = { liora = ["leora"] }
decode_consensus = true
prompt_sensitivity = true
maximum_consensus_timing_delta_ms = 180
hallucination_silence_threshold = 0.8
automatic_join_inspection = true
join_inspection_window_seconds = 1.5
minimum_alignment_confidence = 0.5
minimum_extracted_confidence = 0.2
minimum_one_word_confidence = 0.6
minimum_short_phrase_confidence = 0.5
maximum_segment_temperature = 0.2
candidate_confidence_tolerance = 0.05
maximum_extra_speech_ms = 60
acoustic_refinement = true
acoustic_threshold_dbfs = -48.0
speech_island_gap_ms = 300
minimum_edge_silence_ms = 10
maximum_edge_silence_ms = 120
minimum_pause_ms = 180
pre_roll_ms = 30
post_roll_ms = 40
fade_ms = 8
failure = "error"
require_review_for_one_word = true
keep_candidates = true
```

The bundled local example continues the generic mapping through
`character-24`: Karen Savage, Amanda Friday, Cori Samuel, Mil Nicholson, and
Lucy Burgoyne occupy female slots 6–10; Mark F. Smith, Bob Neufeld, Mark
Nelson, David Barnes, Simon Evers, Gregg Margarite, Tony Foster, Martin
Geeson, Phil Chenevert, and Peter Yearsley occupy male slots 11–20; Kirsten
Ferreri, Sibella Denton, and Laurie Anne Walden occupy female slots 21–23.
John Burlinson occupies male slot 24. These are editable defaults, not inferred
casting rules.

The settings under a character override that character's Chatterbox profile.
They don't change the profile used by anyone else. All routed profiles must use
the narrator's backend, executor, and Chatterbox device so one open worker can
switch voices safely between chunks.

`gender` is role metadata and accepts `female`, `male`, or `unspecified`. It
does not select or transform a voice. Choose the actual voice with `profile`;
this keeps role metadata separate from synthesis behavior.

Change `characters.narrator.profile` to select a different default narrator.
Keep `targets.default.profile` set to the same profile so the target remains
clear to readers and continues to work if the character map is removed.

Short-utterance context extraction is opt-in; omit its table or use
`strategy = "direct"` to retain ordinary synthesis. On Apple Silicon,
`context_extract` uses the optional local MLX Whisper adapter to verify and
time every marked narrator or character chunk at or below `maximum_words`.
Candidate count, carrier position, confidence, timing, crop padding, review,
and retention behavior are manifest settings. A custom alignment model must
provide an immutable `alignment_revision`. The default model revision is also
pinned explicitly above so project intent remains visible. Explicit
`alignment_aliases` handle reviewed ASR spelling variants for invented names;
they canonicalize exact single tokens and do not alter synthesis text or permit
extra words.

`whisper_qa.chapter_verification` adds a managed chapter-verification node and
blocks MP3 encoding and release publication when it fails. The
content-addressed cache is workspace-scoped and may be moved or disabled
without changing output semantics. Reviewed single-token spelling and
homophone variants belong in `whisper_qa.manuscript_aliases`; unlike
`short_utterances.alignment_aliases`, they affect only the final chapter
comparison and do not invalidate synthesized short-utterance candidates.
`phoneme_alignment` adds an independent
IPA/CTC forced-alignment gate to context-extracted short utterances; it requires
the `phoneme` extra, the pinned model, and the external eSpeak NG executable.

## Markdown normalization

Level-one and level-two headings start chapters. Speakable paragraphs, lists,
quotes, and link text are normalized through CommonMark. Code and non-speech
markup are not treated as narration.

Add a stable ID to a chapter heading to keep its synthesis identity when
renaming or moving it.

```markdown
# The Night Train {#night-train}
```

The suffix is omitted from the chapter title and spoken text. IDs must be
unique across the book, start with a lowercase ASCII letter, and contain up
to 80 lowercase ASCII letters, digits, hyphens, or underscores. Use the ID
with `--chapter`. Run `yakbox project chapters` to see IDs and source line ranges.
If you add one to an existing chapter, the first build uses
the new identity.

Speech chunks prefer paragraph, sentence, clause, and word boundaries in that
order and never split a Unicode grapheme. Plans record the chosen boundary;
assembly applies stable boundary spacing and short PCM fades.

Use namespaced HTML comments when printed and spoken text differ:

```markdown
Visible setup.

<!-- yakbox:speech:exclude:start -->
This remains in the manuscript but is not spoken.
<!-- yakbox:speech:exclude:end -->

<!-- yakbox:speech:only:start -->
This narration-only bridge is spoken.
<!-- yakbox:speech:only:end -->

<!-- yakbox:speech:pause ms=750 -->
```

Route one paragraph by placing a speaker directive on its own line immediately
before that paragraph:

```markdown
The receiver woke with a pale blue pulse.

<!-- yakbox:speech:speaker name=character-2 -->

“Step away from the console,” the second technician said. “If it recognizes
us, we may never get another chance to leave.”

<!-- yakbox:speech:speaker name=character-1 -->

“We have waited years for this answer,” the first technician said. “I will not
let fear choose for us now.”

The signal sharpened. Every unmarked paragraph returns to the narrator.
```

A speaker directive applies to exactly the next spoken paragraph. Within a
routed paragraph, paired straight, curly, or guillemet double quotation marks
identify the character's spoken text. Yakbox routes the quoted spans to the
character and surrounding action back to the narrator. With
`strip_attribution_tags = true`, common speech tags are omitted—including
`Wren said`, `she replied`, and `asked Wren`—because the routed voice already
identifies the speaker. Action beats without a speech-attribution verb remain
on the narrator route. Descriptions of written words such as “His name
tag said Sam” and “The sign said Closed” also stay in narration.
Set the field to `false` (the compatibility default) to
have the narrator read every tag.

Tag stripping also handles an attribution between two quoted spans. For
example, `“What could be doing that?” Wren asked. “Some kind of magic?”`
becomes one Wren turn: `What could be doing that? Some kind of magic?`. If a
quote ends in a comma solely because a tag follows it, Yakbox closes it with a
period when the tag is removed. An interrupted sentence such as `“If you
think,” Wren said, “that I am leaving...”` instead becomes `If you think that I
am leaving...`; removing the tag does not split the sentence. Unmarked narrator
dialogue is never rewritten.

Yakbox classifies recognized tags as pure (`said`, `asked`, `replied`) or
expressive (`snapped`, `whispered`, `with contempt`).
`expressive_tag_handling = "context"` is the default: expressive tags are not
spoken, but they are available as hidden carrier context when a short line is
synthesized and cropped. Use `"narrate"` to keep expressive tags on the
narrator route, or `"strip"` to discard that performance context. Pure stripped
tags are also available to short-utterance synthesis. Build plans contain only
their kind, position, and SHA-256 digest—not their text.

Set `retain_first_attribution_per_scene = true` to have the narrator speak the
first recognized tag for each routed character after a level-one or level-two
heading and after each Markdown thematic break (`---`, `***`, or `___`). Later
tags for that character are stripped normally. An untagged first turn does not
consume the retained introduction.

The paired quote delimiters identify the route but are not submitted to speech
synthesis; punctuation inside them is otherwise preserved. A routed paragraph
without paired double quotation marks remains one character turn. The directive
does not remain active and cannot be placed inline. `yakbox plan --json` records
the resolved speaker, profile, and performance settings for every speech chunk.

To retry one narrator paragraph with another declared profile while preserving
the logical narrator and dialogue parsing, add `profile=` to the one-shot
directive:

```markdown
<!-- yakbox:speech:speaker name=narrator profile=narrator-retry -->

“No cameras,” the clerk said.
```

The override profile must exist in `[profiles]`. It affects only that paragraph
and is included in source identity, planning, and artifact lineage.
For routed character dialogue, `narrator_profile=` retries only the surrounding
action or attribution while preserving the configured character voice:

```markdown
<!-- yakbox:speech:speaker name=liora narrator_profile=narrator-retry -->

"Quill," Liora said.
```

Speaker changes inside one source paragraph preserve their local punctuation:
commas use the configured clause pause, sentence-ending punctuation uses the
sentence pause, and only the final routed span uses the paragraph pause. This
avoids inserting a full paragraph break between a line and its attribution.
Artifact sidecars keep the primary narrator in `logical_voice` for backward
compatibility and list the complete routed cast in `logical_voices`.

### Reviewed dialogue route sidecars

For manuscripts without inline speaker directives, configure a reviewed route
file and generate conservative suggestions:

```toml
[dialogue]
routes = "dialogue-routes.toml"
strip_attribution_tags = true
expressive_tag_handling = "context"
retain_first_attribution_per_scene = false
```

```console
yakbox project dialogue routes suggest --manifest yakbox.toml
```

The generated TOML records the source-relative path, paragraph start line,
speaker, reason, and `status = "suggested"`. Review each entry and change its
status to `approved` or `rejected`; suggested routes deliberately fail builds.
Then validate exact line matching and declared speakers:

```console
yakbox project dialogue routes check --manifest yakbox.toml
```

Approved routes behave like one-shot inline speaker directives. Yakbox rejects
duplicate, stale, out-of-workspace, undeclared, and inline-conflicting entries
instead of guessing. Regenerate and review the sidecar after moving manuscript
paragraphs.

Before synthesis, write a local, explicit-text transformation report:

```console
yakbox project dialogue preview --manifest yakbox.toml --out dialogue-preview.json
```

The versioned report shows every routed paragraph, final spoken spans, speakers,
and stripped tags. It intentionally contains manuscript text, stays inside the
workspace, and will not overwrite an existing file unless `--force` is passed.

Attribution assistance is advisory and never rewrites the manuscript. In
`warn` mode, `check` and `plan` report quoted paragraphs that still use the
narrator (including dialogue after an action beat and dialogue in guillemets),
very short routed turns, and adjacent characters that share one voice after
per-turn profile overrides. Route suggestions match written character names
before pronunciation rules change their spoken form. Use `off` to suppress the findings or `error` to make any finding fail
validation. A line such as “No.” often sounds abrupt when rendered alone;
keeping it inside a fuller attributed turn usually gives the model enough
context for a natural read.

Directives are paired, validated with source locations, and bounded by
`source.max_pause_ms`. `yakbox check` and `yakbox plan` perform no model
load or network operation.

## Pronunciations

Pronunciations are an explicit, reviewable TOML sidecar:

```toml
schema_version = 1

[[terms]]
written = "Weyland"
spoken = "Way land"
language = "en"
match = "whole_word"
case = "sensitive"
priority = 100
status = "approved"
enabled = true
notes = "Auditioned in the selected narrator voice."
```

Only enabled, approved entries are applied. Replacement is deterministic and
non-recursive. A source or pronunciation change invalidates only dependent
nodes. Explicit `yakbox audio compare --text/--text-file` and `yakbox preview`
samples apply the same manifest lexicon as chapter-derived samples and
production builds, so a voice comparison does not silently bypass a tested
pronunciation.

Audit the lexicon before a paid or long local render:

```console
yakbox project pronunciations audit
yakbox project pronunciations audit --fail-unused
yakbox project pronunciations audit --term Weyland
```

The report identifies applied rules, unused approved rules, priority-shadowed
matches, and manuscript line locations. `--term` selects rules by their
written form and shows where each rule applied and which rules blocked it.
Combine it with `--fail-unused` to check only the selected rules.

Use UTF-8 `.md` or `.txt` sources. Keep manuscript files, the pronunciation
sidecar, and licensed reference audio under normal project backup/versioning;
they are never cleanup candidates.
# Localized repair defaults

The optional `[repairs]` table controls the normal editing loop without tying
the build engine to a particular book:

```toml
[repairs]
mode = "context"
takes = 4
minimum_passing_takes = 2
whisper_qa = true
rebuild_on_approval = true
```

See [Localized regeneration and repair](localized-repair.md) for the selection,
audition, approval, and rebuild commands.

## Persistent local runtime

Local model startup can be retained across separate CLI commands:

```toml
[runtime]
enabled = true
idle_timeout_seconds = 900
conditioning_cache_size = 8
# maximum_memory_bytes = 51539607552
```

A normal build releases its synthesis worker after rendering the last chapter
that needs speech. The final assembly, mastering, and manuscript verification
can then use that memory. Final WAV and MP3 inspections share the target
`media_concurrency` limit. Set it to 1 to inspect the files sequentially.

With this opt-in policy, local speech and MLX Whisper requests use one
authenticated loopback process scoped to the manifest directory. It lazily
loads each model, forwards each chapter batch to its synthesis worker in order,
keeps up to the configured number of voice-conditioning
states, stops after the idle timeout, and can stop after a request if the
configured memory ceiling is exceeded. In `yakbox --json setup runtime status`,
`memory_usage_bytes` measures the current combined memory of the runtime and
its synthesis worker. On macOS it uses physical footprint, which includes
Metal allocations. On Linux it uses resident memory. The limit is checked at
request boundaries. Short-lived synthesis workers also honor
`conditioning_cache_size`.

Each runtime request and response supports up to 16 MiB of UTF-8 JSON,
including the terminating newline. Larger messages are rejected; the limit
applies to the complete batch rather than to each speech chunk.

```console
yakbox setup runtime start --manifest yakbox.toml
yakbox setup runtime status --manifest yakbox.toml
yakbox setup runtime stop --manifest yakbox.toml
```

The endpoint token is stored mode `0600` under `.yakbox/runtime/`; status output
never includes it. When `enabled = false` (the default), existing isolated
per-command workers remain unchanged.

## Archived Chatterbox models and variants

A local Chatterbox profile can set `variant` to `original` (default), `turbo`,
or `mlx-turbo`. `model_directory` and `model_fingerprint` select a previously
recorded, verified snapshot and must be supplied together. Relative model
paths resolve against the manifest directory. Turbo variants reject nonzero
`cfg_weight` and `exaggeration`. Optional positive `temperature`, `top_p`
(at most 1), and `repetition_penalty` controls participate in cache identity.
See [Archived models](backends-and-speech.md#archived-models) for the required
files and verification commands.

### Model-specific `.tts.md`

Attach a performance script to a synthesis profile with `tts_markdown`. The
manuscript in `sources` supplies the spoken words, speaker routes, pronunciation
rules and QA transcript. Each routed profile uses its own script. An omitted
section uses the canonical chunk. Original and Drama 3 can therefore share a
manuscript and have independent delivery choices.

Generate a starter script before attaching it. The output path is relative
to the manifest directory and must be new. The optional `--profile` selects
the voice profile whose routed passages to export from the target.

For a cast, use `--all-profiles` to export everyone in reading order.
This option and `--profile` are mutually exclusive. Set `tts_markdown`
to that same file on every participating profile. A heading must belong
to a voice using that file. Timing and direction are read per turn,
and the profile still supplies each speaker's reference and defaults.

```console
yakbox project tts-markdown --manifest examples/tiny-book/yakbox.cast.toml --all-profiles --out cast-template.tts.md
```

```console
yakbox project tts-markdown --manifest examples/tiny-book/yakbox.drama3.toml --chapter 1 --out my-reading.drama3.tts.md
```

Set `tts_markdown = "my-reading.drama3.tts.md"` in the appropriate
`[profiles.NAME]` table. Keep the file outside the build outputs and the
manuscript source list. Delete any sections that do not need changes. Keep the
generated chapter and chunk ID headings. Each heading addresses one normalized
passage, after dialogue routing, pronunciations and chunk splitting.

```markdown
## 0001-the-parcel/bf32c2066317a482052aeebb

> Direction: softly, with a hint of surprise

[sighs] Mara found a parcel marked Yakbox outside her door.
```

Drama 3 supports the inline point cues `[sighs]` and `[laughs]`. A direction
above the performance text replaces the profile direction for that chunk.
The Original profile accepts punctuation and capitalization edits.
Keep its seed, CFG weight and exaggeration in TOML. Yakbox checks the spoken
words against the canonical passage. Omitted, inserted or reordered words are
errors. Scene previews (`preview --chapter 1 --lines 3-3`) and builds use the
same performance request. Free-text auditions have no manuscript anchor.
Existing approved repair audio takes precedence during assembly.

For timing and approved passages, the second chapter of the tiny Drama 3
example uses these optional controls before the text.

```markdown
## 0002-the-walk/8c8f230b74010df5791708a8

> Gap after: 500ms
> Keep: true

She followed the map to the old footbridge and found a tiny locked box.
```

`Gap after` sets a target of 200 to 2000 milliseconds between spoken passages.
It takes precedence over a target's paragraph or sentence pause. Yakbox counts
quiet audio at both edges and adds only the remaining silence. If needed it
shortens quiet edges in the assembled copy, leaving margins of at least 150 ms
after speech and 90 ms before speech where available. It never shortens an
explicit manuscript pause. The last passage has no following gap. If Yakbox
cannot locate speech near both edges, it uses the normal join policy. Listen
for breaths and soft consonants when reviewing close dialogue.

`Keep: true` tells the director to leave that section unchanged on future
passes. Keep the cached takes and voice settings to reproduce the recording.
Changing only this flag does not affect synthesis or assembly.

After manuscript or chunk-size edits, export a fresh template for any affected
sections. If an obsolete heading prevents planning, temporarily detach the old
script while exporting. Punctuation, cue or direction edits change the matching
synthesis cache key. A gap edit reassembles the chapter from cached audio and
reruns downstream stages. Other profiles retain their existing cache keys.

### Local Qwen2.5-Omni performance direction

`yakbox project direct` drafts a new Drama 3 performance script for one
chapter. First render the solo or cast chapter. For a cast, Qwen receives
the current speaker, the voice's effective direction, speaker labels on the
surrounding lines and silent attribution notes. A cast draft combines the
scripts used by the primary profile and the voices in that chapter. If two
scripts disagree on a heading, resolve the conflict before directing.
Keep a shared script on every cast profile across chapters so edits to a
character absent from a later chapter carry forward.

To also compare a reference reading such as Chatterbox
Original, pass `--reference-manifest original/yakbox.toml`. Use the same
relative manuscript path, pronunciation rules, single-voice setting and
chunk boundaries in each project.
Use separate targets or workspaces so both raw WAVs and assembly timelines
are available.

Use a separate Python environment for the optional director. On Apple
Silicon, install the [Pillow build prerequisites](installing-and-releasing.md#local-chatterbox)
and run the following from the Yakbox checkout. The shared overrides pin
PyTorch, Transformers and the patched Pillow source. If you have an older
director environment, create a fresh one and update `--python`. Updating
Yakbox alone leaves that environment unchanged.

```sh
QWEN_ENV="$PWD/build/qwen-director"
uv venv --python 3.14 "$QWEN_ENV"
uv pip install --python "$QWEN_ENV/bin/python" \
  --overrides constraints/chatterbox-security-overrides.txt \
  torch torchvision==0.28.0 transformers accelerate==1.16.0 \
  librosa==0.11.0 scipy soundfile
uv pip check --python "$QWEN_ENV/bin/python"
```

Point `--model` at a complete local
`Qwen/Qwen2.5-Omni-7B` snapshot. The trial used revision
`ae9e1690543ffd5c0221dc27f79834d0294cba00`. The worker loads local weights
only. Yakbox's regular build environment stays independent of this runtime.

```sh
yakbox project direct --manifest drama/yakbox.toml --chapter 1 \
  --focus both --point-cues \
  --python "$QWEN_ENV/bin/python" --model "$QWEN_MODEL" \
  --brief "Understated mystery. The witness covers fear with dry humor." \
  --out chapter-1.scene.tts.md
```

`--target` and `--reference-target` each default to `default`.
`--current-assembly` accepts a saved Drama 3 assembly JSON for that exact
build. Yakbox verifies each raw audio digest, ordered chunk IDs, spoken-text
hashes and frame ranges before extracting each passage by its own timestamps.
Each decision includes up to three preceding and two following speech
passages from the chapter plus the optional brief.

| Focus | Result |
| --- | --- |
| `--focus delivery` (default) | Suggest acting directions and preserve timing controls. |
| `--focus pacing` | Keep the existing delivery and suggest gaps only. |
| `--focus both` | Consider acting and timing together. |

Qwen can leave a gap unchanged or select 320, 500, 700 or 950 ms. If it
chooses the longest pause consecutively, Yakbox uses 320 ms for short routed or quoted
exchanges, 500 ms for other dialogue and 700 ms for narration in that run.
Review these suggestions for exceptions such as a revelation or a scene change.

With `--point-cues`, delivery and combined passes can also suggest one
`[laughs]` or `[sighs]` at a matching English narrative action. Yakbox offers
that choice only for a single recognized action in unquoted narration
without existing cues. It adds the cue directly after the action words.
Review the result for context and timing before rendering.

Repeat `--keep-chunk ID` for passages to preserve, using the ID after the
slash in a performance-script heading. This applies to the current pass.
Use `> Keep: true` in the script for ongoing protection.
The model chooses a delivery from 20 preset acting directions or asks to
retain the current take. For example, it can select quiet disbelief,
understated humor, restrained fear, clearer articulation, a more measured
pace or a slight change of inflection for a reply. Yakbox ignores question
directions on lines without a question mark. Only an exact choice can add a
direction. Yakbox preserves the manuscript wording and existing inline cues.
It retains prior directions when the model chooses to keep a take or returns
an invalid answer. The output includes existing sections for other chapters
so scripts can be built up one chapter at a time.

Review the new file, then set `tts_markdown = "chapter-1.scene.tts.md"`
in the participating Drama 3 profiles and preview or build the chapter. The output path
is relative to the Drama 3 workspace. Use a fresh filename for each pass.
The JSON result reports `path` and counts of changed `directions`, `gaps`
and `point_cues`. One section can contribute to more than one count.

### Review and redo individual passages

After building a chapter, use local Whisper to find words or transitions
worth hearing again. Set `WHISPER_BIN` and `WHISPER_MODEL` following
[the native runtime setup](backends-and-speech.md#local-fish-audio-drama-3).
This example reviews the tiny book without loading Qwen or writing a draft.

```sh
book=examples/tiny-book/yakbox.drama3.toml
yakbox build --manifest "$book" --chapter 1
yakbox project direct --manifest "$book" --chapter 1 --review-only \
  --whisper-bin "$WHISPER_BIN" --whisper-model "$WHISPER_MODEL"
```

Use the reported seconds to audition the raw chapter. With `--json`,
`data.review` includes counts for `reviewed`, `cached`, `selected` and
`differences`. The `passages` array lists passages with differences or
timing flags, including protected takes. Each item gives its chunk ID,
start time, missing, extra and changed word counts, protection status,
flags and any measurable rate and gap. A single substitution selects a
routed character reply up to `dialogue.short_utterance_words` words long
(default three) with `short_reply_substitution`. Other single substitutions
are listed for review. Whisper can mishear proper
names, homophones and technical terms. These counts guide listening and
do not certify the spoken text.

To compare with an earlier build, add `--reference-manifest` and, if needed,
`--reference-target` to the review command. Both takes must align to the same
planned words. Yakbox applies the current book's language and reviewed
aliases to both recordings. JSON adds `reference_review`. The text view
also lists passages with more differences in the current reading.

To direct only the selected passages, use the Qwen environment described
above and a fresh output path.

```sh
yakbox project direct --manifest "$book" --chapter 1 \
  --whisper-bin "$WHISPER_BIN" --whisper-model "$WHISPER_MODEL" \
  --only-flagged --focus both --point-cues \
  --python "$QWEN_ENV/bin/python" --model "$QWEN_MODEL" \
  --brief "Warm, conversational. Let the surprise land quietly." \
  --out chapter-1.pickups.tts.md
```

- Delivery candidates include possible missing or extra words, multiple
  substitutions, and English passages of at least ten words outside
  105–195 words per minute. Rate excludes leading and trailing quiet audio.
- A `detached_ending` flag marks an isolated sound near the end of a
  passage, even if the transcript matches. Listen through the final word
  and into the next line. The sound can make the measured gap appear
  shorter than the pause after the intended speech. Inspect the take before
  changing the gap. Protected passages remain visible in the report.
- `excessive_edge_silence` identifies at least three seconds of quiet
  at the start or end of a take. Check for missing words before retiming it.
- Timing candidates have a measured gap below 240 ms or above 1,050 ms
  between adjacent speech passages at sentence or paragraph boundaries.
  Explicit pauses and chapter endings stay outside this check. Measurements
  use the gap editor's 10 ms windows. Unmeasurable edges have no timing flag.
- In selective mode Qwen considers clear diction, easing a rush or carrying
  a slow thought forward. It can keep the reading. A delivery flag alone
  preserves the gap and a gap flag alone preserves delivery. An approved
  repair, `> Keep: true` or `--keep-chunk` excludes that passage from Qwen.
  Without `--only-flagged`, Qwen can use the full acting palette and the
  same review hints. Without Whisper options, the director runs on its own.

Whisper processes up to 128 clips per invocation. Its private cache under
`whisper_qa.cache_directory/native-review-v1` stores hashes and counts,
without audio or transcripts. Repeated reviews reuse unchanged PCM even
when a passage moves within a chapter. The words, sample rate, language,
aliases, binary and model files also enter the cache key. Set
`whisper_qa.cache_enabled = false` to skip reading and writing it.
Qwen reads only the selected time ranges. It skips model startup if the
requested focus leaves no eligible passages.

Review the draft before changing the profile's `tts_markdown`. After the
next build, repeat the review and listen in context. Keep the earlier
script and render available for comparison. This optional check operates
on raw takes independently of the build's chapter verification policy.
