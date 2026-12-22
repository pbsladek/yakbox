# Migration guide

## From one-off scripts

Start with `yakbox init new-book`. Set `sources` in `yakbox.toml` to the
existing UTF-8 manuscript files and move pronunciation rules into
`pronunciations.toml`. Choose a voice profile with a short audition. Run
`yakbox check` and `yakbox plan` before building. Keep old outputs until
the new release passes its media and digest checks.

## Local models only

Yakbox no longer ships hosted Resemble synthesis, the cloud and authentication
commands, or the credentials extra.

For an existing project:

1. Change each hosted profile to `backend = "chatterbox-local"`.
2. Remove `voice_uuid`, `project_uuid`, `use_hd`, and hosted-only profile fields.
3. Set the profile's logical `voice` and configure an authorized local reference
   recording and rights basis when cloning a voice.
4. Install the local dependencies using the overrides and exclusions in the
   [installation guide](installing-and-releasing.md).
5. Run `yakbox check`, a short audition, and `yakbox plan` before
   rebuilding. Local and hosted audio have different fingerprints and cannot
   share synthesis-cache entries.

Legacy `[cloud]` configuration and provider environment variables are ignored.
Yakbox does not read or delete old keyring entries; remove saved Resemble tokens
using your operating system's credential manager if desired.

Existing JSON schema versions and historical usage fields remain readable.
New local build reports set `hosted_work` and `hosted_usage` to `null`.
Legacy target spending/concurrency fields and backend-neutral usage types remain accepted
for record compatibility but have no effect on local execution.

## Preview a version 2 manifest

Keep version 1 for normal builds. To inspect the experimental version 2
migration and see each finding's code, run:

```console
yakbox --json project migrate manifest --manifest yakbox.toml --check
```

The preview preserves the written words as the expected transcript and treats
pronunciation hints separately. A changed tokenization, custom decode setting,
or legacy confidence threshold can require review.

After reviewing the findings, write a draft in a fresh directory. For example,
when the only required acknowledgment concerns confidence thresholds, run:

```console
yakbox project migrate manifest --manifest yakbox.toml --write --out draft/yakbox.toml \
  --resolve recognizer_thresholds_require_recalibration
```

Repeat `--resolve CODE` for each reviewed finding that requires it. The draft
may include a converted pronunciation file. Omitting `--out` backs up
the original manifest and replaces it in place.
