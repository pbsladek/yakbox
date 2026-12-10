# Local Chatterbox

Andy Minter narrates the sample. Caro Davy and Nick Whitley read the first two
character roles. The [manifest](yakbox.toml) maps all 25 reference voices to
profiles and roles. The example uses CPU and a shared local runtime.

Install the [local Chatterbox extra](../../docs/getting-started.md) and run
these commands from the example directory.

```console
yakbox doctor --manifest yakbox.toml --backend chatterbox-local --deep
yakbox check
yakbox plan
yakbox audio compare --profile caro-davy --text "A short voice check."
yakbox preview --chapter 1 --lines 7-15
yakbox build
```

To compare voices, audition the same passage with each profile:

```console
yakbox audio compare --profile andy-minter --profile caro-davy --text-file voice-quality.txt
```

For automated comparison against the four reviewed baseline voices, follow
[Qualify synthesized voice profiles](../../docs/whisper-and-short-audio.md#qualify-synthesized-voice-profiles).
Use `voice-quality.txt` for the passage and select the candidate plus all four
baseline profiles.

Choose a different narrator in `yakbox.toml` and keep the target profile in
sync:

```toml
[characters.narrator]
profile = "andy-minter" # or any profile declared in this manifest

[targets.default]
profile = "andy-minter"
```

Unmarked paragraphs use the narrator. A `yakbox:speech:speaker` directive
routes quoted dialogue in the next paragraph to a character. The narrator
reads the surrounding action. An unquoted routed paragraph uses the assigned
voice throughout. Set `strip_attribution_tags = false` to retain tags such as
“the first technician said.” For manuscripts without directives, see
[reviewed dialogue routes](../../docs/manifests-and-sources.md#reviewed-dialogue-route-sidecars).

The [voice registry](voices/voices.toml) records each prompt's source, rights,
transformation, and checksum. LibriVox recordings are public domain in the
United States. Copyright can differ elsewhere. The readers have not endorsed
Yakbox or speech generated from these prompts. See the
[voice classifications](voices/quality.toml) and the
[chapter listening procedure](../../docs/local-narration-qa.md).

On Apple Silicon, install the `local` and `alignment` extras and run
`yakbox setup models whisper install`. Set
`short_utterances.strategy = "context_extract"` to generate and crop a
longer utterance. Keep `require_review_for_one_word = true` for release work.
See [Whisper inspection and short-audio QA](../../docs/whisper-and-short-audio.md).

## Compare an explicit model variant

To compare PyTorch Turbo, copy a profile and retain its authorized reference
voice, then add `variant = "turbo"`. Remove nonzero CFG/exaggeration overrides
from that profile and any routed character overrides. Select the new profile
explicitly for an audition. The original profiles keep their current model.

For long-term offline use, record the existing model snapshot and add its
`model_directory` and `model_fingerprint` to the profile. See
[Archived models](../../docs/backends-and-speech.md#archived-models) for snapshot
requirements and the record and verify commands.


For a standalone line with an authorized reference recording, run
`yakbox audio speak "A short voice check." --reference-audio authorized-voice.wav`.
