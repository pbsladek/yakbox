# Whisper inspection and short-audio QA

Yakbox uses local MLX Whisper as an independent check on risky one- to
three-word Chatterbox output. Whisper does not decide what the script should
say. The first, unprompted transcription remains authoritative. A second pass
may use the expected text to improve word boundaries, but only after the first
pass already matches every expected token. The prompted pass cannot turn a
failed transcript into a pass.

This feature currently supports Apple Silicon macOS. It is optional and never
downloads a model during an audiobook build.

## Install and verify the runtime

Install the [alignment extra](getting-started.md#install) on Apple Silicon, then
install and verify the pinned model:

```console
yakbox setup models whisper install
yakbox setup models whisper status
yakbox setup models whisper verify
yakbox doctor --whisper
```

`yakbox setup models whisper path` prints the resolved local snapshot. All four
model commands accept `--model` and `--revision`. A remote model must have an
immutable revision. `status`, `verify`, `path`, `doctor`, `build`, and
`short-test` are local-only; only `models install` may use the network.

Whisper results are cached by the audio digest, aligner fingerprint, language,
time range, and a hash of the expected text. The default cache is
`.yakbox/cache/whisper`. Commands that use this cache, such as
`verify-manuscript` and `inspect-joins`, accept `--no-cache`. Standalone
`transcribe` and `reinspect` run fresh recognition. Cached documents omit the
expected manuscript and full transcript.

Run `yakbox doctor --whisper --deep` when you want to load the model and test
the word-timestamp call. The normal doctor check reports the platform, Python
package, pinned revision, cache path, model size and fingerprint, and free
storage without loading model weights.

## Inspect an existing take

```console
yakbox audio analysis transcribe take.wav --expected "You first in?"
yakbox --json audio analysis transcribe take.wav --expected "You first in?"
```

The report includes the recognized text, word times and probabilities, a token
diff when expected text is supplied, segment log probability, compression
ratio, no-speech probability, temperature, language, speech islands, edge
speech, and parser errors. It also
shows an independently sampled best-of decode, its agreement score, timing drift, and
the result of an expected-prompt sensitivity pass. Invalid numbers, missing
words, out-of-bounds times, and nonmonotonic times are retained as rejection
reasons. They are never silently dropped.

The unprompted decode remains authoritative. If the prompted pass fixes a word,
the report marks it `prompt_rescued`, but the original mismatch still fails.
If greedy and sampled decoding disagree, the report fails with
`decode_consensus_mismatch`. A timing difference above the configured limit
fails with `decode_timing_instability`.

Use a targeted reinspection when a full paragraph report points to one suspect
range:

```console
yakbox audio analysis reinspect paragraph.wav \
  --start 4.20 --end 6.10 --expected "You first in?" \
  --out build/whisper/you-first-in.json
```

This uses Whisper's clip-timestamp path. Times in the report remain relative to
the original audio, so they can be compared directly with an editor timeline.
Detected speech regions are bounded to the selected window. The
`edge_speech` report includes detected speech before the first and after
the last word, along with the raw timestamp gaps that include silence.

## Qualify synthesized voice profiles

Voice-reference quality must be measured through the synthesizer. A clear
source recording can still clone poorly, so `qualify-voices` consumes the WAVs
and `audition.json` produced by `yakbox audio compare`, not the source prompts.
Every profile must synthesize exactly the same sustained passage.

```console
yakbox audio compare --manifest yakbox.toml \
  --profile andy-minter --profile ruth-golding \
  --profile caro-davy --profile nick-whitley \
  --profile candidate-voice \
  --text-file voice-quality.txt

yakbox audio analysis qualify-voices artifacts/auditions/RUN_ID/audition.json \
  --expected-file voice-quality.txt \
  --baseline andy-minter --baseline ruth-golding \
  --baseline caro-davy --baseline nick-whitley \
  --out artifacts/auditions/RUN_ID/voice-quality.json
```

The baseline voices must already have passed human listening review. Yakbox
derives conservative thresholds from that cohort and checks transcript
accuracy, word confidence, independent-decode agreement, segment log
probability, compression and no-speech evidence, clipping, boundary jumps, VAD
disagreement, stationary tones, and leading or trailing silence. Results are
`baseline`, `high_quality`, `suspect`, or `baseline_invalid`; any suspect voice
makes the command exit nonzero.

Pitch, accent, timbre, and speaking rate are descriptive only. They are not
quality gates. Whisper also cannot prove that a performance is pleasant,
emotionally appropriate, or free of every subtle artifact, so automated
qualification supplements rather than replaces a short listening review.

MLX Whisper processes one decode at a time per Yakbox process. The deadline
includes time spent waiting. If a caller times out during native inference,
the next decode waits for the running one to finish. A request that expires
in the queue never starts inference.

## Verify a complete chapter

```console
yakbox audio analysis verify-manuscript \
  build/mastered/0001-room-609.wav source/01-room-609.md \
  --out build/reports/0001-room-609.manuscript.json
```

Yakbox normalizes the Markdown with the same source parser used by audiobook
builds, then aligns the full transcription against every expected lexical
token. The report gives token counts, token accuracy, bounded mismatch previews,
and audio times for substitutions, additions, and deletions. It stores a hash
of the normalized manuscript instead of copying the complete chapter into the
report. When one source file contains several chapters, select one with
`--chapter CHAPTER_ID`. Pass the build's pronunciation file with
`--pronunciations` when applicable.

To make this a build and release gate, enable it in the repository manifest:

```toml
[whisper_qa]
chapter_verification = true
```

Yakbox then inserts `verify_manuscript` between `master` and `encode_mp3` for
every chapter. A mismatch stops the graph before delivery encoding. Release
checks independently require a passing verification artifact bound to the
current master WAV digest. Moving the workspace or changing the Whisper cache
location preserves the verification fingerprint.

## Inspect every audio join

Create a YAML join specification from the same timeline or assembly data used to make the
chapter:

```yaml
joins:
  - at_seconds: 12.48
    boundary: dialogue
    expected_before: Wren asked.
    expected_after: Anyone touch him?
  - at_seconds: 18.02
    boundary: sentence
```

Then inspect all joins in one run:

```console
yakbox audio analysis inspect-joins build/mastered/0001-room-609.wav \
  --spec build/0001-room-609.joins.yaml \
  --out build/reports/0001-room-609.joins.json
```

Join configuration accepts only `.yaml` or `.yml`. The `--out` file is a
generated, schema-versioned report and therefore remains JSON.

Each join gets a targeted decode-consensus pass plus a PCM check at the exact
sample boundary. Yakbox reports transcript mismatches, repeated words or
phrases, words crossing a splice, clicks, local peak changes, and the silence on
both sides. Supplying `expected_before` and `expected_after` enables exact local
text verification; without them, the command still checks decoding stability,
repetition, and the waveform.

Context-free windows that overlap, or are separated by at most 100 ms by
default, are decoded once and projected back onto each exact join. Joins with
expected context remain separate so prompt-sensitivity evidence stays local.
The report records the physical join count and the smaller Whisper window
count. Change the merge distance with `--coalesce-gap-ms` or
`whisper_qa.join_coalesce_gap_ms`.

## Inspect final consonants with forced phoneme alignment

Install the optional runtime and pinned Apache-2.0 acoustic model. eSpeak NG is
an external phonemizer and must also be installed on the host:

```console
uv sync --extra phoneme
brew install espeak-ng
yakbox setup models phonemes install
yakbox setup models phonemes status
```

Then inspect a suspect take:

```console
yakbox audio analysis inspect-phonemes third.wav \
  --expected "Third." --out build/whisper/third.phonemes.json
```

The report contains a forced start, end, and path confidence for every expected
IPA phoneme. The hard gate scores the final acoustic boundary: a lone final
consonant must pass itself, while a natural final consonant cluster is scored as
a cluster. This makes a weak or clipped final `/d/` visible without rejecting a
normally unreleased `/t/` in a cluster such as `/skt/`. The implementation uses
a pinned Wav2Vec2 phoneme CTC model and Yakbox's deterministic Viterbi path; it
does not use torchaudio's removed forced-alignment API.

Vowel-final words such as “No” retain complete phoneme evidence but are not
rejected on vowel-model confidence. Their endings are instead protected by the
exact Whisper transcript, duration, speech-island, stationary-voicing, pitch,
and waveform gates.

Phoneme evidence may clear only a lone `low_confidence` Whisper reason when the
unprompted transcript is already exact, decode consensus is stable, every other
gate passes, the final boundary passes, and the median full phoneme path is at
least 0.60. It cannot rescue a substituted, missing, added, or unstable word.
For a one-word consonant-final clip, an exact stable transcript may instead use
a minimum 0.50 Whisper confidence plus a minimum 0.80 final-boundary confidence;
this prevents an accent-sensitive vowel from vetoing a clean word ending.
Boundary reconciliation includes up to 70 ms of tolerance for the acoustic
model's frame quantization, with a hard 130 ms word-tail ceiling. This is added
only after the phoneme and transcript gates pass.

The cropper applies a stricter 25 ms tolerance when an energy region begins just
after an ASR word boundary, but protects it only when the complete region ends
within 130 ms of that boundary. Longer adjacent speech remains a hard failure.

A candidate that is too short for a valid CTC phoneme path is rejected with
`phoneme_alignment_failed`; it does not abort the phrase. Yakbox continues with
the next deterministic carrier. Missing runtimes and invalid installation state
still fail the build globally.

`candidate_count` is a hard maximum, not a count of unique carrier layouts.
After every safe direct, synthetic, and natural layout has been tried once,
Yakbox cycles the same bounded layouts with new deterministic seeds. Generation
still stops as soon as two candidates pass, so only difficult phrases pay for
the additional retries.

Internal word gaps retain the configured 350 ms limit unless the source has an
explicit internal sentence boundary, such as “Static? So what?” That deliberate
rhetorical boundary permits up to 900 ms; ordinary phrases such as “You first
in?” do not receive the wider allowance.

Enable the independent phoneme gate for context-extracted short utterances:

```toml
[whisper_qa]
phoneme_alignment = true
minimum_phoneme_confidence = 0.2
phoneme_language = "en-us"
```

A candidate must pass Whisper, waveform and acoustic checks, plus the final
phoneme-boundary gate. Evidence for every phoneme is written into the
short-utterance QA report and participates in the evaluation fingerprint.
Generation, extraction, evaluation, join inspection, and chapter verification
use separate identities, so changing a QA threshold cannot invalidate ordinary
narration.

Full carrier waveforms, extracted target WAVs, evaluated candidates, phoneme
alignments, and Whisper alignments use separate content-addressed caches. An
evaluation-threshold change reuses the exact extracted bytes; a ranking-only
change reuses complete evaluations and performs no alignment. The QA report
exposes generation, extraction, and evaluation cache hits for each candidate.
Yakbox recomputes cached evaluations with malformed or contradictory decisions.
The Python synthesis result points to the selected WAV at its destination.
Carrier and intermediate WAV paths are available when a QA directory is supplied.
Risky clips run as a chapter preflight before long narration, and all failures
are reported together.

The exact-text gate is necessary but not sufficient. Yakbox also rejects low
confidence, suspicious Whisper segments, unexpected speech before or after the
target, excessive pauses between target words, detached acoustic islands,
clipping, boundary clicks, excessive token duration, prolonged stationary
voicing, pitch variation, high-frequency energy, and strong
disagreement between fixed and adaptive energy detectors.

## Generate a focused short-utterance package

```console
yakbox audio short-test --manifest yakbox.toml \
  --profile nick-whitley \
  --text "You first in?" \
  --previous-context "The door buckled behind them." \
  --next-context "Liora checked the corridor."
```

Each run gets its own directory below `build/short-tests`. It contains the
direct take, full carrier takes, initial crops, any refined crops, the selected
WAV, `report.json`, and `short-test.json`. The test manifest records the exact
text used by each recipe. QA reports keep manuscript text private by storing
text hashes instead.

`candidate_count` is a maximum generation budget. Yakbox evaluates recipes in
deterministic order and stops after two candidates pass every hard gate, then
ranks those passing candidates. If fewer than two pass, it exhausts the matrix
so a difficult phrase retains every available recovery attempt.

Use the review commands after listening:

```console
yakbox audio short-review list build/short-tests
yakbox audio short-review play build/short-tests/RUN/report.json
yakbox audio short-review approve build/short-tests/RUN/report.json \
  --notes "Clean consonants and natural ending"
yakbox audio short-review reject build/short-tests/RUN/report.json \
  --notes "Extra syllable before No"
```

An approval is bound to the complete QA report, selected candidate number, and
selected audio checksum. Regenerating either the report or audio invalidates
the decision. One-word audiobook output still stops for listening review unless
`require_review_for_one_word = false` is set explicitly.

Before changing the default short-utterance strategy, listen to the one-word
`Third.` and `No.` crops in context for extra speech, clipped consonants, and
audible joins. The full Chapter 1 listening review must pass without blocking
short-utterance defects.

## Calibrate threshold changes

```console
yakbox audio analysis calibrate
yakbox --json audio analysis calibrate --out build/whisper-calibration.json
```

The checked-in v1 corpus freezes evidence for the failures found during the
chapter-one tests: prefixed “Wren asked,” suffixed “Liora added,” elongated
“No,” unnatural pauses in “You first in,” low-confidence “Third,” and known
good controls. The report tracks false accepts, false rejects, token accuracy,
crop-boundary error, consonant-sensitive case accuracy, listening scores, and a
fingerprint that binds the corpus to the active policy thresholds. The command
also records its evaluation runtime and peak Python memory; live model timing
remains part of the explicit `doctor --whisper --deep` smoke test.

CI requires zero false accepts and zero false rejects on this frozen corpus.
That protects threshold changes without requiring the Apple-only model on
Linux runners.

## Configuration

To opt into context extraction, configure the project in `yakbox.toml`:

```toml
[whisper_qa]
chapter_verification = false
cache_enabled = true
cache_directory = ".yakbox/cache/whisper"
join_coalesce_gap_ms = 100
phoneme_alignment = false
phoneme_backend = "wav2vec2-ctc"
phoneme_model = "facebook/wav2vec2-lv-60-espeak-cv-ft"
phoneme_revision = "c43348bbaa5a77692c8e7bf3409d683474fdf2a4"
phoneme_language = "en-us"
phoneme_timeout_seconds = 180.0
minimum_phoneme_confidence = 0.2

[short_utterances]
strategy = "context_extract"
alignment_backend = "mlx-whisper"
alignment_model = "mlx-community/whisper-large-v3-turbo"
alignment_revision = "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"
prompted_timing = true
alignment_timeout_seconds = 180.0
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
minimum_segment_average_log_probability = -1.0
maximum_segment_compression_ratio = 2.4
maximum_segment_no_speech_probability = 0.6
maximum_segment_temperature = 0.2
maximum_extra_speech_ms = 60
maximum_internal_token_gap_ms = 350
maximum_token_duration_ms = 1200

maximum_clipped_sample_ratio = 0.005
maximum_boundary_jump_ratio = 0.35
maximum_vad_disagreement_ms = 500
maximum_stationary_voiced_ms = 1200
```

Treat these as calibrated safety settings. Run `yakbox audio analysis calibrate` and
listen to a representative short-test set before changing them.

When context extraction opens Whisper during a build,
`automatic_join_inspection = true` also checks every non-explicit chunk splice
immediately after WAV assembly. Its versioned report is written under
`OUTPUT_ROOT/qa/joins/`. A failed join stops the build. Explicit pause chunks
are still checked for clicks and unstable speech, but their deliberate silence
is not treated as an excessive internal pause.

PCM click evidence is the hard join gate. Window-level Whisper concerns such as
low confidence, timing instability, a word spanning the declared boundary, or
source-authored repeated tokens are retained as `diagnostic_reason_codes` in
the join report. They do not fail the splice because short-utterance QA and the
whole-manuscript transcript gate own lexical correctness.

Whole-manuscript verification expands hyphenated spoken compounds and applies
the manifest's scoped `alignment_aliases` before comparing tokens. Exact
canonical transcript equality remains the hard release gate. Decode consensus,
minimum-confidence, token-duration, and narrative-pause findings remain visible
as `diagnostic_reason_codes`; they do not replace or weaken the exact lexical
comparison.

General inspection also selects confidence thresholds by clip type. One-word
clips use the strictest word-confidence, no-speech, duration, and fallback
temperature limits. Short phrases, sentences, join windows, and chapters each
have separate defaults. `audio analysis transcribe --clip-type TYPE` can override the
automatic one-word, short-phrase, or sentence classification for a deliberate
test. The report always records the chosen profile.
