# Code quality review

> Historical document: hosted Resemble support has since been removed.
> Current behavior is local-only; see [migration](migration.md#local-models-only).

Review date: 2026-07-31

This review covers the Python package, tests, CI workflows, dependency
metadata, and developer documentation. It uses the repository's locked Ruff,
`ty`, pytest, and coverage configuration as the executable source of truth.
Import Linter and Mutmut additionally measure dependency boundaries and test
effectiveness.

## Executive result

The project has strong functional and safety foundations: typed domain models,
schema-tested machine output, atomic filesystem operations, offline-by-default
tests, and multi-platform CI. The main weakness was that complexity rules were
configured but disabled across the files that needed them most.

The review found seven production functions above the McCabe limit of 10. The
largest had complexity 29 and 96 statements. File-wide exemptions hid those
findings, along with excessive branch, statement, return, and parameter counts.
The configured lint command therefore passed without enforcing its stated
design limit.

Those exemptions have been removed. All production functions now pass the
configured complexity, branch, statement, return, total-parameter, and
positional-parameter limits. The quality configuration itself is covered by a
test so these gates cannot be silently weakened by adding a production
file-wide exemption.

## Findings and changes

### Complexity and responsibility

The cloud batch workflow mixed run setup, resume recovery, queue management,
journaling, usage accounting, interruption recovery, and reporting in one
function. It now uses typed settings and run-state objects with separate phases
for each responsibility. Resume handling separately validates identity,
indexes attempts, verifies artifacts, restores completed rows, and reconstructs
usage.

Manifest loading now separates file I/O, contract validation, book parsing,
source options, path resolution, and cross-reference checks. Markdown source
normalization separately extracts source events and builds typed chapter
items. The build CLI callback now translates Click inputs into a typed options
object and delegates selection, preflight, progress, execution, and output.

The resulting Ruff complexity audit reports no `C901`, `PLR0911`, `PLR0912`,
`PLR0913`, `PLR0915`, or unsuppressed `PLR0917` findings.

### Lint policy

The lint gate now also checks complete annotations, unused arguments, blind
exception handling, return structure, common security mistakes, and stray
`print` calls. Production file-wide exemptions are gone. Remaining line-level
exemptions are limited to:

- Click callback signatures defined by the framework;
- lazy imports that keep optional model backends optional;
- callback, worker-protocol, task, and keyring isolation boundaries;
- fixed, argument-vector subprocess calls with `shell=False`;
- third-party override annotations that require `Any`.

Every exemption names its rule and explains the boundary. Complexity, branch,
statement, and return-count rules cannot be exempted under the repository
standard.

### Exception handling

Configuration and manifest diagnostics previously caught every exception. They
now catch the domain errors they can report meaningfully. The doctor command
also catches only expected application and operating-system failures.

Seventeen broad catches remain. Nine re-raise after rollback, durable journal
recovery, or contextual error translation. Eight deliberately isolate an
external callback, queue job, worker request, or keyring operation and carry a
documented `BLE001` exemption. This distinction is enforced by Ruff.

### Tests and coverage

The default suite remains deterministic and offline. At the end of the review,
214 tests pass and four live/performance tests remain explicitly deselected.
Branch-aware coverage is 79.10%, above the enforced floor of 75%.

The lowest-covered production areas are the CLI adapters and optional backend
process paths. Their lower coverage reflects platform, credential, and model
boundaries, but they remain the best targets for the next coverage increase.
The floor should move upward as direct tests are added; it must never be lowered
to accommodate a change.

### Runtime and toolchain

Yakbox supports Python 3.14 only. Package metadata, Ruff, `ty`, the lockfile,
documentation, and CI agree on that runtime. The project and workflows
accept `uv>=0.13.0` without an upper version ceiling, and workflows install
the latest stable uv. A current local installation can run the same gates as CI.

### CLI and SDK contracts

The visible CLI now has a reviewed 42-command snapshot. Every command and
option has semantic help, meaningful defaults are visible, and common option
families live in shared decorators. JSON envelopes identify the command,
publish an exit code that matches the process, reject structurally invalid
status combinations, and use stable error codes. Unexpected failures no longer
expose exception details.

Credential resolution is centralized and tested across explicit arguments,
environment variables, keyring profiles, legacy configuration, and missing
credentials. Hosted work cannot enter through the generic local batch command.
Legacy credential flags and plaintext configuration remain compatible but emit
source-aware migration warnings.

The Python SDK now has explicit facade exports, typed request objects, shared
audio enums, validated hosted-pricing identifiers, stable exception codes, and
semantic public docstrings. Its exports, signatures, enum members, and error
codes are reviewed in `tests/public-api-v1.yaml`. CI installs the built wheel
into an isolated environment, imports every public export, and type-checks a
representative consumer without resolving the source tree.

## Residual design risks

`audiobook/build.py` and `cli.py` are still large modules. Their functions meet
the enforced limits, and CLI help plus shared option families have moved into
dedicated modules. Module-size growth is now guarded: `cli.py` may not exceed
3,000 lines, and new command families should be introduced in cohesive modules
instead of raising that cap. Release management remains the strongest
extraction candidate in `audiobook/build.py`.

The 75% coverage threshold is an initial ratchet. A sensible next milestone is
80%, reached through direct tests of CLI error paths, optional backend lifecycle
handling, cloud journal failures, and release preflight behavior—not by omitting
hard-to-test code from coverage.

### Architecture and mutation testing

Five Import Linter contracts now keep the CLI, neutral speech domain, audio
processing, concrete backends, and subpackage dependency cycles within their
documented boundaries. All five contracts pass across the current 49-module,
162-dependency import graph.

The first Mutmut baseline covers five safety-critical modules and generated
315 covered mutants. Tests killed 261 for an 82.86% mutation score; 54 survived,
and none lacked tests, timed out, appeared suspicious, were interrupted, or
crashed. Scheduled CI enforces an 80% floor and retains the machine-readable
statistics. The survivors are a prioritized queue for strengthening observable
filesystem and artifact assertions.

Live providers, local model execution, and scheduled performance baselines are
outside the default suite by design. Changes to those paths still require their
documented opt-in canaries before release.

## Performance and correctness follow-up: 2026-10-10

This follow-up reviews filesystem commits, artifact and cache cleanup, hosted
request queues, journals, runtime lifecycle, worker protocols, text chunking,
and audio processing. It uses controlled offline reproductions and local
benchmarks. It does not establish real-model narration quality or hosted
provider compatibility.

### Fixed findings

- **P1: byte writes could overwrite a competing writer.**
  `atomic_write_bytes(overwrite=False)` checked existence and then replaced the
  destination. A file created between those operations was overwritten. Byte
  writes now share the exclusive commit primitive used by media output and
  sync the parent directory after publication. Empty byte files remain valid.
- **P1: synthesis cache cleanup could delete files outside the workspace.**
  A cache-root symlink made the external directory its own containment boundary.
  Cache discovery now validates the root against the workspace and validates
  each entry against the cache root. Cleanup also revalidates every candidate
  before deleting any file, rejects regenerated or newly pinned entries, and
  retains pinned entries even when their cache metadata is corrupt.
- **P1: cancelling a journal append stopped the writer.**
  Cancellation cancelled the acknowledgement future; completing that future
  raised `InvalidStateError`. The writer now checks acknowledgement state.
  Separately, disk failure could drain the queue while a blocked producer
  resumed into a queue with no consumer. Failed writers now shut down the
  queue and wake those producers. Regression tests fill the real 100-record
  queue and exercise cancellation during a durable append.
- **P1: cancelling a hosted batch could leave provider work running.**
  Queue filling happened outside the cancellation handler. Cancellation while
  waiting for capacity therefore bypassed dispatcher cleanup. Enqueueing is
  now covered by that handler. Closing the service shuts down its queue,
  cancels active workers, and rejects later single or batch operations with a
  domain error.
- **P2: the runtime idle timer ignored later activity.**
  The original timer expired even if an authenticated request had updated
  `last_activity`. The server now recalculates the remaining idle period and
  keeps an active operation alive. Nonfinite timeout values are rejected.
- **P2: chunking copied the remaining input on every iteration.**
  Chunking now advances an offset through one string and copies bounded chunk
  windows. A comparison against the previous implementation passed 300 cases
  covering semantic boundaries and Unicode graphemes. The default suite adds
  repeated grapheme-boundary tests; the performance suite adds an 8-million-
  character baseline.

The new failure reproductions failed against the previous implementations and
passed after the corresponding fixes. The package-owned worker archive was
rebuilt because it includes the changed filesystem helper.

### Chunking measurements

The following timings use CPython 3.14.4 on the local Apple Silicon host,
500-character chunks, and repeated `word ` input. They are local samples,
separate from the performance suite's traced-memory limits.

| Characters | Chunks | Before | After |
| ---: | ---: | ---: | ---: |
| 1,000,000 | 2,000 | 0.050 s | 0.028 s |
| 4,000,000 | 8,000 | 0.471 s | 0.109 s |
| 8,000,000 | 16,000 | 1.281 s | 0.222 s |

The largest input improved by approximately 5.8 times. These measurements
cover planning work; they do not measure TTS or ASR inference.

### Open findings

**P1: persistent Chatterbox inference blocks its control plane.**
`LocalChatterboxService.synthesize_to_file()` invokes synchronous inference
inside its async method. The persistent runtime awaits that method on the
same event loop that serves status and stop requests. A controlled 250 ms
inference stub delayed a 10 ms heartbeat to 260 ms. Real inference exceeding
the five-second connection timeout can therefore make a running runtime
appear unhealthy. `ensure_local_runtime()` can then attempt another startup.
Move inference behind a responsive process supervisor and test health,
shutdown, and duplicate-start prevention with a deliberately slow worker.
Preserve the documented rule against sharing a PyTorch model across threads.

**P1 for loader upgrades: dependency pins and qualification metadata drift.**
[Dependabot PR #20](https://github.com/pbsladek/yakbox/pull/20) changes the
Parakeet worker pin to 0.5.3 and the Qwen worker pin to 0.5.8. The matching
`BUILT_IN_WORKERS` definitions and model registry still identify 0.5.2 and
0.4.8. An offline status reproduction with the upgraded installed versions
reports `backend_package_unqualified` for both families. A successful worker
handshake does not exercise model loading. Before releasing those upgraded
loaders, update their reviewed provenance and worker definitions together and
run the documented model qualification. Keep the historical qualification
record distinct from evidence for a new package version.

**P2: repair splicing expands complete audio into Python integers.**
`audio.splice._read_wave()` decodes the entire source into a tuple, and
crossfades repeatedly copy accumulated output. A 30-second mono 24 kHz PCM16
fixture occupied 1,440,044 bytes on disk and peaked at 36,173,729 bytes of
Python heap during decoding alone, approximately 25 times the file size.
Long chapters and multiple replacements increase both memory and copy work.
Stream unchanged prefixes and suffixes and decode only replacement windows
plus bounded context, using compact sample buffers. Preserve sample format,
frame coordinates, and the current splice evidence in comparison tests.

### Verification

The default offline suite passed 788 tests with 79.00% branch coverage; 20 live
and performance tests were deselected. All three performance baselines passed
when run explicitly. Ruff formatting and lint, `ty`, all eight import contracts,
workflow validation with Actionlint, and all four lockfile checks passed.

A clean temporary Git snapshot built the wheel and source distribution using
the release helper. Both passed strict Twine metadata checks. Isolated wheel
consumers exercised the public SDK and packaged worker. Isolated wheel and
source installs both printed the snapshot commit with `yakbox --version`, and
the builder restored the source metadata afterward. These checks used macOS
and CPython 3.14.4; Linux CI, real-model qualification, and live-provider tests
were not run. No release or remote repository change was made.

## Performance follow-up: runtime and model preservation

The persistent Chatterbox control-plane issue is fixed by reusing the
cancellable local worker supervisor. Tests run a deliberately slow child
process and verify responsive status and stop requests. Shutdown cancels active
operations before waiting for client connections, terminates the child, and
rejects queued inference after stopping begins. Default-voice restoration now
reuses the saved conditioning object without reloading model weights.

Repair assembly streams unchanged chapter PCM and retains a bounded overlap
tail. Thirty-two controlled comparisons against the previous implementation
matched byte for byte across PCM widths, mono/stereo, short/long sources, and
single/multiple replacements. Golden-output regressions preserve those bytes.
The explicit performance suite includes a ten-minute source repair constrained
to less than 8 MiB of traced Python heap and a two-minute speech-region scan
constrained to less than 1 MiB. All eight offline performance checks passed on
the local macOS/Python 3.14 host. These are fixture measurements, not model
inference or listening-quality evidence.

Whisper prepares a bounded PCM range with one second of context, restores
absolute result coordinates, and decodes its input once per request. A bounded
in-process cache reuses independent unprompted recognition when only expected
text changes. Prompted timing and sensitivity passes remain separate; a prompt
rescue cannot replace the independent lexical result.

The packaged Parakeet/Qwen locks again match the reviewed loader definitions
and registry. A regression checks all three against each other. Newer loaders
and the existing quantized candidates retain their real-model qualification
requirements. Optional original/Turbo/MLX model snapshots now have explicit
source revisions, file digests, and load-time verification; their integration
tests do not approve a new model as the default narrator.

## Bug audit: 2026-11-29

The audit fixed 39 defects in local batch synthesis, the isolated Chatterbox
worker, PCM processing, audio inspection, and manuscript handling. The table
records the failure, the corresponding fix, and its regression coverage.

### WAV joining and audio analysis

Tests in [test_speech_waves.py](../tests/unit/test_speech_waves.py) and
[test_audio_media_regressions.py](../tests/unit/test_audio_media_regressions.py)
use generated PCM input.

| # | Class | Failure and fix | Unit regression |
| --- | --- | --- | --- |
| 1 | Timing | Join evidence rounded fractional pause frames differently from the WAV writer. Both now use the same integer frame count. | `test_fractional_pause_frame_matches_the_written_join` |
| 2 | Format validation | Join evidence accepted different channel layouts and sample widths at the same rate. It now checks the full PCM layout. | `test_boundary_reader_checks_channel_layout` |
| 3 | Data integrity | The join could commit truncated audio and report a transition beyond the available frames. Both paths now verify the declared frame data. | `test_join_rejects_truncated_pcm` |
| 4 | Error handling | Opening a bad first input could surface a WAV writer error about unset output parameters. The input is opened and validated before the writer. | `test_join_translates_unreadable_first_part` |
| 5 | Memory | Joining a large WAV loaded the entire part into memory and copied it for fades. The body now streams in blocks and only the edges are modified. | `test_large_join_reads_in_multiple_blocks`, `test_semantic_join_adds_stable_pause_and_fades_edges` |
| 6 | Input validation | Negative silence duration could write an empty WAV. Invalid durations and PCM formats now fail before opening the output. | `test_negative_silence_is_rejected_before_opening_output` |
| 7 | Audio quality | Opposite-phase stereo channels could hide clipping and peak levels in the mono mix. The measurements now use samples from every channel. | `test_opposite_phase_channels_cannot_hide_clipping` |
| 8 | Audio quality | The adaptive detector reported unsigned 8-bit digital silence as speech. Zero energy now uses a finite silence floor below the detection threshold. | `test_unsigned_eight_bit_silence_is_not_classified_as_speech` |
| 9 | Data integrity | Cropping and padding could accept PCM with fewer whole frames than the header declared. The shared PCM reader now checks the byte count. | `test_padding_rejects_truncated_whole_frames` |
| 10 | Input validation | Nonfinite crop times raised Python arithmetic errors. The crop now rejects them with an artifact error. | `test_invalid_crop_parameters_fail_before_output` |
| 11 | Input validation | Negative crop padding could trim aligned speech and negative fade or search values had misleading effects. The crop rejects negative parameters. | `test_invalid_crop_parameters_fail_before_output` |
| 12 | Timing | A zero crossing search window could still move the crop by a frame. Zero now preserves the requested boundaries. | `test_zero_crossing_window_zero_preserves_requested_crop` |
| 13 | Input validation | Nonfinite WAV padding reached frame conversion and raised an arithmetic error. Padding now requires finite, nonnegative durations. | `test_pad_wav_rejects_nonfinite_time` |
| 14 | Performance | Comparing fixed and adaptive speech regions rescanned both lists for each boundary. The overlap calculation now makes a linear pass over the ordered regions. | `test_vad_disagreement_handles_long_alternating_regions` |
| 15 | Concurrent data integrity | Audio inspection could accept its second measurement even when the file changed during that attempt. It now returns only a stable measurement. | `test_inspection_refuses_a_file_that_changes_during_both_attempts` |

### Batch input and manuscript handling

Unit tests are in [test_textutils.py](../tests/unit/test_textutils.py) and
[test_sources_and_plan.py](../tests/unit/test_sources_and_plan.py). The JSON
error and no-output contract is covered in
[test_local_only.py](../tests/integration/test_local_only.py).

| # | Class | Failure and fix | Regression |
| --- | --- | --- | --- |
| 16 | Input validation | Repeated CSV headers silently replaced values. The parser now rejects duplicate headers. | `test_csv_rejects_duplicate_headers` |
| 17 | Input validation | CSV accepted an unterminated quoted record. Strict CSV parsing now reports a validation error. | `test_csv_rejects_unterminated_quoted_records` |
| 18 | Data correctness | YAML numbers, nulls, and collections in `text` could become narrated strings. The text field now requires a string. | `test_yaml_marks_nonstring_fields_invalid` |
| 19 | Data correctness | A nonstring YAML voice override could silently select the default voice. The parser now marks incorrectly typed optional fields invalid. | `test_yaml_marks_nonstring_fields_invalid` |
| 20 | Privacy | Batch YAML parse errors could include manuscript snippets. Diagnostics now provide the parser's line and column. | `test_malformed_yaml_is_rejected` |
| 21 | CLI contract | Batch parsing happened outside the CLI's domain-error boundary. File and parse failures now take the structured validation path. | `test_local_batch_reports_validation_failures_before_writing` |
| 22 | Batch behavior | A malformed or blank structured row could be skipped in a successful batch. The command validates every row before writing audio. | `test_empty_batch_records_fail_validation`, `test_local_batch_reports_validation_failures_before_writing` |
| 23 | Batch behavior | Empty input could report success with zero files. The batch now returns a validation error. | `test_empty_batch_records_fail_validation`, `test_local_batch_reports_validation_failures_before_writing` |
| 24 | Error handling | Invalid UTF-8 in a pronunciation file escaped as a decoding exception. Loading now returns a domain validation error. | `test_pronunciation_rules_require_utf8` |
| 25 | Input validation | TOML arrays or tables in enum-like fields raised unhashable-type errors. Pronunciation and dialogue route loaders now report the invalid field. | `test_pronunciation_contract_rejects_ambiguous_values`, `test_dialogue_routes_reject_invalid_toml_types` |
| 26 | Schema validation | The pronunciation and dialogue route loaders accepted `true` as schema version 1. Both now require an integer version. | `test_pronunciation_schema_version_cannot_be_a_boolean`, `test_dialogue_routes_reject_invalid_toml_types` |
| 27 | Unicode correctness | Direct pronunciation replacement missed decomposed characters that matched in chapter parsing. Both entry points now use NFC for matching. | `test_direct_pronunciations_match_decomposed_unicode` |
| 28 | Performance | Each pronunciation replacement rebuilt the whole paragraph. The replacement pass now combines the original spans and replacements into one string. | `test_pronunciations_replace_many_matches_in_original_order`, `test_pronunciation_audit_reports_usage_locations_and_shadowing` |
| 29 | Manuscript directives | A literal internal pause marker could become a real narration pause. Source validation now treats it as reserved. | `test_invalid_pause_directives_are_reported` |
| 30 | Error handling | An oversized pause numeral escaped as a Python integer-conversion error. The parser now reports an invalid duration at the source line. | `test_invalid_pause_directives_are_reported` |

### Isolated local worker

Tests in [test_workers.py](../tests/unit/test_workers.py) exercise the worker
service with controlled process and stream doubles.

| # | Class | Failure and fix | Unit regression |
| --- | --- | --- | --- |
| 31 | Async task lifecycle | Request cancellation could leave a stdout reader waiting after the request ended. The response reader now cancels and awaits that task. | `test_cancelled_worker_request_cleans_child_partial_files` |
| 32 | Concurrent file ownership | A queued request could remove an active request's partial file in the same service. Cleanup now runs under the request lock. | `test_queued_worker_request_leaves_active_part_until_it_gets_the_lock` |
| 33 | File cleanup | Brackets in an output name could match another file during stale-part cleanup. The cleanup matches literal destination names. | `test_worker_part_cleanup_treats_destination_metacharacters_literally` |
| 34 | Protocol and memory | Result indices were ignored, so duplicate, out-of-order, or excessive frames could be buffered as valid output. The worker now enforces the expected index and item limit. | `test_desynchronized_protocol_discards_worker` |
| 35 | Protocol | A completion frame could claim a different result count and still succeed. The declared, received, and requested counts must now agree. | `test_desynchronized_protocol_discards_worker` |
| 36 | Protocol recovery | Several invalid response paths left the worker available for reuse. A desynchronized worker is now discarded. | `test_desynchronized_protocol_discards_worker` |
| 37 | Time limits | NaN or infinite values could defeat worker time or heartbeat limits. The service now requires finite, positive limits. | `test_worker_rejects_nonfinite_time_budgets` |
| 38 | Async process lifecycle | Shutdown could be cancelled before reaping the process, and the deadline covered the exit wait only. The shutdown deadline covers pipe draining and exit, with reaping in cleanup. | `test_cancelling_shutdown_still_reaps_worker` |
| 39 | Observability | Worker memory could remain reported after its process exited. Closing or discarding the process now clears the measurement. | `test_cancelling_shutdown_still_reaps_worker`, `test_desynchronized_protocol_discards_worker` |

### Audit verification

The default offline suite passed 1,608 tests on macOS with CPython 3.14.4.
Branch-aware coverage was 85.66%, above the 85% floor. The default run
deselected 24 live and performance cases. All eight explicit performance
tests passed. A sample of 44 behavioral regression cases also failed against
the unpatched source and passed with the fixes.

On the same host, a controlled join of two 120-second, mono 24 kHz PCM WAV
parts reduced peak traced Python heap from 16.61 MiB to 0.51 MiB. The fixed
and adaptive speech region comparison took about 0.6 ms for 2,000 regions
per input, down from about 719 ms on that fixture.

The frozen development sync, Ruff formatting and lint, `ty`, all seven
import contracts, Actionlint, and all four lockfile checks passed. The
commit-stamped package build and strict Twine checks passed in a disposable
Git snapshot. The wheel passed the SDK and packaged-worker smoke tests, and
the wheel and source installs both reported the snapshot commit. The
loopback runtime tests used local socket permissions. Live model and provider
tests and Linux CI were outside this verification run.

## Follow-up bug audit

This pass fixed 20 additional defects in build recovery, release evidence,
journals, and the persistent local runtime.

| # | Class | Failure and fix | Regression |
| --- | --- | --- | --- |
| 1 | Build recovery | A backend startup failure left the run looking interrupted. The build now records a failed journal event and summary. The next build can resume the same run. | `test_backend_start_failure_is_visible_and_resumable` |
| 2 | Build selection | A failed node could remain eligible for `build --failed` after a resumed run completed or reused it. The selector now clears that failure when it encounters the successful event. | `test_failed_node_selector_forgets_recovered_nodes` |
| 3 | Cache recovery | Invalid UTF-8 in cache metadata aborted the build. The entry now counts as a cache miss. | `test_synthesis_cache_rejects_damaged_entries` |
| 4 | Audio integrity | A cached WAV with a valid header and truncated PCM could pass the cache lookup. The lookup now verifies that the declared frames are present. | `test_synthesis_cache_rejects_damaged_entries` |
| 5 | Atomic replacement | Cache materialization unlinked the destination before copying. If the copy fails, the existing file now survives. | `test_materializing_cache_keeps_previous_destination_on_failure` |
| 6 | Contract validation | The sidecar reader coerced invalid sizes, protection flags, and identity fields. The reader and schema now enforce the types used by valid sidecars. | `test_artifact_reader_rejects_wrong_field_types` |
| 7 | Concurrent verification | An artifact could disappear between the initial check and hashing, turning a normal verification failure into an exception. The verifier now reports a missing file. | `test_verifying_artifact_removed_during_hash_reports_missing` |
| 8 | Release validation | Malformed media sidecars or manuscript verification reports could crash the release check. They now produce incomplete-release diagnostics. | `test_release_check_reports_corrupt_sidecars_in_json_cli`, `test_release_verification_rejects_unreadable_report_object` |
| 9 | Release integrity | Readiness checks could accept a sidecar that declared a different artifact path. They now verify the sidecar path matches the file being checked. | `test_release_check_reports_corrupt_sidecars_in_json_cli` |
| 10 | Release integrity | A sidecar could report an incorrect file size while retaining a valid digest. The release check now verifies both. | `test_release_check_reports_corrupt_sidecars_in_json_cli` |
| 11 | Journal recovery | A newline-terminated record with invalid UTF-8 escaped as a decoding exception. The journal now reports the corrupt record number and preserves the file. | `test_journal_reports_a_complete_record_with_invalid_utf8` |
| 12 | Journal contract | The journal reader accepted boolean `true` as schema version 1. It now requires the integer. | `test_journal_rejects_a_boolean_schema_version` |
| 13 | Runtime recovery | A non-UTF-8 endpoint file prevented status and stop from completing. They now treat an unreadable endpoint as unavailable. | `test_non_utf8_runtime_endpoint_is_ignored` |
| 14 | Runtime validation | Invalid port values could reach the connection attempt. The endpoint parser now rejects them first. | `test_bad_runtime_endpoint_port_is_ignored` |
| 15 | Runtime status | A malformed health reply could report a running service or raise a conversion exception. Status now treats invalid fields as an unavailable runtime. | `test_invalid_runtime_health_reply_reports_unavailable` |
| 16 | Startup recovery | A nonpositive or out-of-range PID could keep a stale startup lock in place or crash PID validation. Invalid PIDs now count as stale. | `test_runtime_start_lock_with_invalid_pid_is_stale` |
| 17 | Async timing | A health probe could exceed the startup deadline. The deadline now covers the whole wait, including the probe in progress. | `test_runtime_startup_deadline_includes_the_inflight_health_probe` |
| 18 | Resource cleanup | Failure to publish endpoint metadata could leave the listener open. Shutdown now runs even if publication fails. | `test_runtime_closes_listener_if_endpoint_publication_fails` |
| 19 | Runtime ownership | A shutting-down runtime could delete a replacement endpoint that had already been published. It now checks endpoint ownership before removal. | `test_runtime_shutdown_keeps_another_servers_endpoint` |
| 20 | Connection lifecycle | A client that connected without sending a request could keep the runtime waiting indefinitely. The server now closes the idle connection after the request-read deadline. | `test_runtime_disconnects_a_client_that_never_sends_a_request` |

Regression tests are in [test_failure_recovery.py](../tests/integration/test_failure_recovery.py),
[test_artifacts.py](../tests/unit/test_artifacts.py),
[test_incremental_build_evidence.py](../tests/unit/test_incremental_build_evidence.py),
[test_journals.py](../tests/unit/test_journals.py), and
[test_local_runtime.py](../tests/unit/test_local_runtime.py).

The default offline suite passed 1,643 tests with 85.75% branch-aware coverage
on macOS with Python 3.14.4. All eight performance tests passed. A replay
against the original source reproduced 31 regression failures. Ruff, `ty`,
all seven import contracts, Actionlint, and the root lockfile check passed.
The wheel and source distribution built from a disposable Git snapshot and
passed strict Twine validation.
