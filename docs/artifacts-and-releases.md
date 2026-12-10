# Artifacts, cleanup, and releases

Yakbox keeps state and output separate:

```text
.yakbox/runs/       append-only journals, summaries, worker logs
.yakbox/cache/      verified reusable synthesis chunks
.yakbox/locks/      target locks
.yakbox/trash/      reversible cleanup quarantine
build/yakbox/raw/
build/yakbox/mastered/
build/yakbox/reports/
build/yakbox/release/
build/yakbox/auditions/
build/yakbox/previews/
```

Every managed artifact has a typed sidecar with identity, stage fingerprint,
digest, size, dependencies, run, and provenance. Unknown files are reported
but never adopted or removed automatically.

```console
yakbox artifacts list
yakbox artifacts list --limit 10
yakbox artifacts list --voice narrator --kind delivery --limit 10
yakbox artifacts usage
yakbox artifacts verify
yakbox artifacts cache list
yakbox status
yakbox project explain --chapter 0001
```

Artifact listings retain deterministic path ordering. `--voice` matches both
a single recorded logical voice and a voice included in mixed narration.
`--kind` and `--voice` filter first, then `--limit` selects up to that many
matching artifacts. The limit must be a positive integer; omitting it lists
all matches. These options also apply to `--json artifacts list` and never
change artifact files or metadata.

`artifacts verify --repair-metadata` is explicit recovery: it first validates
the current audio/JSON payload, then accepts those bytes and refreshes only
size/digest metadata. Repair reads the sidecar again under the output lock.
If a rebuild replaced it since verification, the command reports the affected
artifact and leaves the newer record intact. Run verification again to inspect
the current record. Do not use it to conceal unexplained corruption; retain
the old journal and investigate first.

For manuscript verification, MP3 encoding, and inspection, the working sidecar
records the input WAV digest in `master_sha256`. After accepting changed master
bytes, run `yakbox build` to refresh those stages for the affected chapter.
Release checking refuses stale delivery and verification evidence. A build also
refreshes older working sidecars that lack the input digest on their next use.
Existing release snapshots retain their recorded digests.

## Cleanup and recovery

Cleanup prints a revalidated plan by default:

```console
yakbox artifacts clean
yakbox artifacts clean --kind preview --older-than 7
yakbox artifacts clean --apply
yakbox artifacts trash list
yakbox artifacts trash restore CLEANUP_ID
yakbox artifacts trash restore CLEANUP_ID --path previews/RUN/sample.wav
yakbox artifacts trash purge CLEANUP_ID --yes
yakbox artifacts trash purge --all --yes
```

Cleanup JSON includes `applied` and the quarantine path in `trash`. A preview
returns `false` and `null` for those fields.

The preview groups eligible payload bytes by artifact kind. Applying the plan
moves those bytes to quarantine and frees zero payload bytes. The reported
size estimates how much a purge can reclaim. Shared storage can reduce the
actual savings.

Apply moves eligible artifacts and sidecars into quarantine atomically under a
target lock. Restore verifies digests and refuses collisions. Purge is the only
irreversible step. Omitting `CLEANUP_ID` requires an explicit `--all`; `--yes`
is always required.

Normal cleanup protects:

- sources, pronunciations, config, and unknown files;
- active or interrupted runs;
- the current plan's mastered WAVs, delivery MP3s, inspection reports, and all
  immutable release evidence;
- artifacts owned by configured recent successful runs;
- raw synthesis until a release exists when `raw_until_release = true`.

Audition and preview expiration are independently configurable.
Master/delivery files left by chapters removed from the current plan become
eligible after their run-retention window; current chapter outputs do not.

The synthesis cache has an independent, preview-first policy:

```console
yakbox artifacts cache clean --max-age-days 30
yakbox artifacts cache clean --max-bytes 2147483648 --apply
```

Chunks referenced by a current assembly are pinned, including entries with
invalid cache metadata. Inventory also reports an invalid entry when only its
fingerprint-named JSON sidecar remains. In that case its size and modification
time describe the surviving sidecar, and cleanup counts it as one entry.
Invalid unpinned entries are always candidates. A byte limit keeps the newest
valid unpinned chunks. Apply rechecks every candidate
before deleting anything and refuses a plan whose entries changed or acquired
a pin. During synthesis, multiple chapters can use the cache concurrently.
Cleanup needs exclusive access and reports a lock error if a chapter is using
the cache. Retry cleanup after that chapter finishes. A chapter starting
during eviction waits until cleanup releases the lock. Cache roots and entries
must stay inside their managed workspace. Applying cache cleanup removes only cache
files; built chapter audio and source files remain untouched.

## Release

The default release retains mastered WAV chapters and matching ordered MP3
chapters. M4B is optional:

```toml
[targets.default]
mastering = true
wav_sample_rate = 44100
mp3_bitrate = "192k"
m4b = true
m4b_bitrate = "192k"
```

```console
yakbox artifacts inspect
yakbox release assemble
yakbox release check
yakbox release publish --label "Library edition"
yakbox release list
yakbox release diff RELEASE_ID_1 RELEASE_ID_2
```

`release check` reports readiness. `release publish` creates an immutable local
snapshot and prints its release ID. Add `--build` to run a full build with the
configured target first. Use `--label "Library edition"` to identify the
snapshot in `release list`.
Targets that omit required stages are rejected before a combined build starts.
The JSON result is the release report, with a nested `build` result when
`--build` runs.

Use `yakbox release assemble --chapter 2-4` on an M4B-enabled target to package an
excerpt. Yakbox validates the selected mastered WAVs and uses their manuscript
titles. A partial assembly can run before the rest of the book is built.

Export a published snapshot by ID or use `latest` to select the newest
snapshot for the target. Write to a new path outside managed build output.

```console
yakbox release export RELEASE_ID --format mp3 --out ./delivery
yakbox release export latest --out ./book.m4b
yakbox release export RELEASE_ID --format flac --chapter 2-4 \
  --playlist --include-cover --out ./delivery.zip
```

An `.m4b` destination renders one audiobook using the snapshot's saved metadata
and bitrate. For older snapshots that lack a saved bitrate, assembly and export
use the current target’s `m4b_bitrate`. `release diff` uses the same fallback and
reports bitrate changes even when the archived chapter audio is identical.

A `.zip` destination packs the chapter files into a ZIP. For
chapter exports, Yakbox verifies the files and writes `SHA256SUMS`.
Use `--format wav` for the original masters or `--format flac` for
lossless copies encoded with FFmpeg. Select chapters by saved number, range,
ID, or title. Each selector must match, and ranges must fit within the release.
The optional M3U8 playlist contains the selected chapters in release order. `--include-cover` adds the verified original artwork to the
export and checksum file. It requires a snapshot that archived the artwork.
Use `--filename-style title` for filenames such as
`03 - The Night Train.mp3`. The leading number comes from the full release,
and the playlist and checksums use the exported names.

`release list` shows immutable snapshots for the selected target, newest first.
It shows the chapter count, total playback time, and archived WAV and MP3
sizes. Duration and sizes come from the saved snapshot or its surviving
files. Separately assembled M4Bs are listed
by `yakbox artifacts list --kind release`.

Release check re-inspects media and verifies graph completeness, ordering,
metadata, paths, sizes, and digests. It refuses missing or incomplete stage
output. Inspection reports include integrated LUFS, true peak, loudness range,
and leading/trailing silence. Optional target thresholds turn those metrics
into release gates.

Writing release evidence copies the verified WAV and MP3 sets into a new,
release-ID-scoped immutable directory. On filesystems with copy-on-write
cloning, releases share audio extents with matching verified files. Each
snapshot has its own file so a later edit or deletion affects only that
file. Yakbox falls back to verified copies when cloning is unavailable.
The release manifest records shared and copied audio bytes. Output storage
budgets still count logical file sizes.

Its manifest records book and chapter
metadata, cover digest, artifact digests, node fingerprints, logical-voice
provenance, and backend/FFmpeg versions. MP3 and M4B outputs receive available
book metadata and cover art; M4B chapters use manuscript titles. MP3 track tags include the chapter number and the full book's chapter count.
The M4B assembly fingerprint includes those titles in chapter order. A later source
rebuild replaces only mutable working artifacts, so older release snapshots
remain byte-for-byte verifiable and are never silently replaced.

To assemble an M4B from the archived masters and book metadata, use
`yakbox release assemble --release RELEASE_ID`. Only the manifest's target settings and
the snapshot are needed, even if the original source and working audio were
removed. New snapshots archive the original cover and
verify it before assembly. Older releases can use a workspace cover whose
digest matches the release. When masters have different sample rates,
assembly normalizes them to the highest source rate before AAC encoding.
Yakbox publishes the archived M4B and its artifact record together.

## Timed transcripts

Export WebVTT and SRT captions from the archived chapter masters.

```console
yakbox setup models whisper install
yakbox release transcripts RELEASE_ID --chapter 1-3 --format both --out ./captions
```

Transcript export uses local MLX Whisper on Apple Silicon. It verifies each
selected WAV against the snapshot, uses the release language, and writes one
caption file per chapter and format. The captions follow the finished audio
timeline, including inserted sound cues. Use `--model` and `--revision`
to select another locally available model.

For distributed local work, `yakbox project shards export` creates stable shard
manifests and `yakbox project shards verify` proves complete, non-overlapping
recombination before release.
