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
yakbox explain --chapter 0001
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
yakbox inspect
yakbox assemble
yakbox release check
yakbox release check --write-manifest
yakbox release diff RELEASE_ID_1 RELEASE_ID_2
```

Release check re-inspects media and verifies graph completeness, ordering,
metadata, paths, sizes, and digests. It refuses missing or incomplete stage
output. Inspection reports include integrated LUFS, true peak, loudness range,
and leading/trailing silence. Optional target thresholds turn those metrics
into release gates.

Writing release evidence copies the verified WAV and MP3 sets into a new,
release-ID-scoped immutable directory. Its manifest records book and chapter
metadata, cover digest, artifact digests, node fingerprints, logical-voice
provenance, and backend/FFmpeg versions. MP3 and M4B outputs receive available
book metadata and cover art; M4B chapters use manuscript titles. The M4B
assembly fingerprint includes those titles in chapter order. A later source
rebuild replaces only mutable working artifacts, so older release snapshots
remain byte-for-byte verifiable and are never silently replaced.

For distributed local work, `yakbox shards export` creates stable shard
manifests and `yakbox shards verify` proves complete, non-overlapping
recombination before release.
