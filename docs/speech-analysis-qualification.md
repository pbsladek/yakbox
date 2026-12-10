# Qualifying the experimental speech-analysis models

Normal audiobook builds use version 1 manifests and the public
`yakbox audio analysis` commands. The internal ensemble uses Whisper and Parakeet
for recognition, Qwen ASR for disputed or high-risk passages, and a separate
Qwen forced aligner for timing. Changing the public build policy requires
an approved cutover report.

## Model provenance

The [model registry](../src/yakbox/data/speech-model-registry-v1.toml)
pins upstream and converted revisions, conversion recipes, precision, and
per-file hashes. Clean conversions of Whisper Large-v3-Turbo and both Qwen
BF16 models reproduced the registered files byte for byte. Parakeet's model
card supplies its conversion script. The [candidate registry](../src/yakbox/data/speech-model-candidates-v1.toml)
keeps the Qwen 8-bit alternatives separate from the selected BF16 models.

## Corpus and approval

1. Use `yakbox.speech.analysis_corpus_text_sources` to collect licensed source
   text and `yakbox.speech.analysis_corpus_text_anchors` to match it to audio.
   Run each module with `uv run python -m MODULE --help` for its inputs.
2. Review the transcript exceptions and the source-anchor audit sample against
   the recordings. Use `yakbox.speech.analysis_corpus_review` with the
   authoring file, inventory, and audio root. Its `status` subcommand reports
   progress. Use `approve CASE_ID --reviewer-label-file PATH` after listening.
   Complete both boundary-review passes and accept the final timing labels.
3. Freeze the decision rules and risk variants before fitting thresholds on the
   calibration partition. Test on independent held-out passages. The
   [evaluation protocol](../src/yakbox/data/speech-evaluation-protocol-v1.toml)
   requires at least 52 source-passage/voice clusters for each defect class.
   Compare Qwen BF16 with 8-bit and Parakeet offline with streaming on the full
   corpus. Record reviewer approval for the transcripts, rules, and thresholds.
4. Run the [performance protocol](../src/yakbox/data/speech-performance-protocol-v1.toml)
   on the reference M5. Measure cold and warm runs, cache reuse, repair time,
   model loads, and complete delivery verification.
5. Run release preflight from a clean release worktree. Retain the worker SBOMs,
   installed-wheel tests, model and runtime verification, real-model endurance
   results, and listening review with the evaluation. The cutover check returns
   `ready = false` for missing, stale, failed, or mismatched evidence.

## Local model checks

The analysis batch deadline includes waiting for the accelerator, starting the
worker, verifying its identity, and saving item results.

Run `yakbox setup runtime verify --json` to check the installed analysis
runtimes. If a requested runtime is missing or fails verification, the command
returns exit code 1 and a `partial_failure` report with per-runtime results.

The real-model suite requires Apple Silicon, Python 3.14, and all four
registered models installed and verified. Install the optional loaders before
running the smoke tests:

```console
uv sync --frozen --all-groups --extra alignment \
  --extra analysis-parakeet --extra analysis-qwen
YAKBOX_RUN_SPEECH_ANALYSIS_LIVE=1 \
  uv run --no-sync pytest -m live tests/live/test_multi_model_speech_analysis.py
```

Run the long-lived worker gate separately. It refuses a call count below 150:

```console
YAKBOX_RUN_SPEECH_ANALYSIS_LIVE=1 \
YAKBOX_RUN_SPEECH_ANALYSIS_ENDURANCE=1 \
  uv run --no-sync pytest -m live \
  tests/live/test_multi_model_speech_analysis.py::test_long_lived_workers_endure_stable_repeated_inference
```

After explicitly installing the pinned qualification candidates, run the
non-default precision and streaming smoke comparisons with:

```console
uv run --no-sync python -c 'from yakbox.speech.model_registry import ModelRegistry, default_qualification_model_root, load_qualification_model_registry; registry = ModelRegistry(default_qualification_model_root(), data=load_qualification_model_registry()); [registry.install(engine) for engine in registry.engines()]'
YAKBOX_RUN_SPEECH_ANALYSIS_LIVE=1 \
YAKBOX_RUN_SPEECH_ANALYSIS_CANDIDATES=1 \
  uv run --no-sync pytest -m live tests/live/test_multi_model_speech_analysis.py \
  -k 'qwen_8bit or parakeet_streaming'
```

After rebuilding both Qwen BF16 models with the registry's exact converter,
upstream revisions, and `--dtype bfloat16 --model-domain stt` recipe, verify
the output directories with:

```console
YAKBOX_QWEN_ASR_REBUILD=/path/to/qwen-asr-bf16 \
YAKBOX_QWEN_FORCED_REBUILD=/path/to/qwen-forced-bf16 \
  uv run --no-sync pytest -m live \
  tests/live/test_multi_model_speech_analysis.py::test_clean_qwen_bf16_rebuilds_match_pinned_snapshots
```
