# Tiny book

This example exercises the complete audiobook workflow without downloading a
model or contacting a hosted provider.

```console
yakbox check
yakbox plan
yakbox audio compare --profile default --text "A short voice check."
yakbox build
yakbox status --timings
yakbox --json status --target default --limit 5
yakbox artifacts list --voice narrator --limit 5
yakbox release publish --build
yakbox release list
yakbox artifacts clean
```

To create a separate starter project with your own book metadata, run:

```console
yakbox init ../my-book --demo --title "My Book" --author "Author Name" \
  --narrator "Narrator Name" --language en
```

Existing pronunciation and manuscript files are preserved during initialization.
Add `--backend chatterbox-local` to create a local narration profile; install
its dependencies separately before generating audio.
`yakbox doctor --strict` treats diagnostic warnings as failures for automation.
Generate a completion script with `yakbox setup completion --shell zsh`; see the
[operations guide](../../docs/operations.md#automation-and-shell-completion)
for installation commands for Bash, Zsh, and Fish.

The fake backend creates test audio, not listening-quality narration. Replace
the profile in `yakbox.toml` with a local Chatterbox profile when
you are ready to render a real book.

On a desktop, generate a sample and open it in your default audio player:

```console
yakbox preview --chapter 1 --play
yakbox preview --text "A short voice check." --play
yakbox audio compare --profile default --text "Another voice check." --play
```

While a build runs in another terminal, use `yakbox status --watch` to follow
its chapter and stage progress. Press Ctrl+C to stop watching.
Use `yakbox wait RUN_ID` to wait for a specific build or `yakbox wait --next`
to wait for a new run.

Inspect the JSON plan for artifact IDs, then pass one to
`yakbox project explain --artifact ID`. A misspelled artifact ID returns an error.
Shell completion suggests this manifest's targets and profiles. Unknown names
also offer close spelling suggestions when available.

To read sample text from a UTF-8 file, run
`yakbox preview --text-file source/book.md`. Use `--text-file -` for stdin;
unreadable files and invalid UTF-8 return a usage error with guidance.

To cancel the build itself, press Ctrl+C in its build terminal. Yakbox keeps
the target locked until media writers stop; run `yakbox build` again to resume.
See [failure recovery](../../docs/operations.md#failure-recovery) for artifact
validation and media inspection behavior.

For a standalone line with this book's voice and pronunciation settings:

```console
yakbox audio speak "A short sample." --manifest yakbox.toml --profile default --format mp3
```


When starting a new book, add `--credits` to generate editable opening
and closing passages from the title, author, and narrator.
