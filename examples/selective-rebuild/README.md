# Selective rebuild

Build the project once, then edit only the text under `# Second Stop`:

```console
yakbox build
yakbox plan
yakbox explain --chapter 0002
yakbox build --dry-run --chapter 0002
yakbox build --missing --max-chapters 1
```

Only the changed chapter and its dependent mastering, MP3, and inspection
nodes are regenerated. Digest-verified artifacts for the other chapters are
reused.

Use `yakbox build --exclude-chapter "Second Stop" --media-jobs 1` to render
the first chapter with one media job at a time.

For a problem in one spoken passage, use the smaller repair loop:

```console
yakbox --json plan
yakbox repair locate 0002-second-stop 0.05 --raw
yakbox repair plan --chunk-id CHUNK_ID
yakbox repair generate --chunk-id CHUNK_ID
yakbox repair approve REPAIR_ID --take 1
```

The final command reconstructs the chapter from the approved take and cached
chunks. It doesn't resynthesize the rest of the chapter.


To remaster one chapter from its verified narration, run
`yakbox build --chapter 0002 --refresh-from master`. For a full build, pass
`--keep-going` to finish other chapters if one fails.
