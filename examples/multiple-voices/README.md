# Cast and solo narration

Build two solo editions and a cast edition from one manuscript.

```console
yakbox check
yakbox project chapters
yakbox audio compare --target narrator-edition --profile narrator --profile character --text "A short test."
yakbox build --target narrator-edition
yakbox build --target character-edition
yakbox build --target cast-edition --memory-aware
```

The solo editions speak the traveler's attribution with their selected voice.
The cast edition routes the marked dialogue to the character profile. The
narrator edition adds opening and closing silence, custom pauses, and
16-bit WAV masters. It also expands the written date when speaking it.
The cast edition pans the traveler slightly right and lowers its gain.
The narrator and cast editions use their own credits.

Build the first two editions sequentially with one invocation.

```console
yakbox build --target narrator-edition --target character-edition
```
