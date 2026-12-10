# M4B release

This project retains mastered WAV chapters, creates delivery MP3 chapters, and
enables an additional M4B assembly:

```console
yakbox check
yakbox build
yakbox artifacts inspect
yakbox release publish --label "First edition"
yakbox release assemble
```

FFmpeg and FFprobe are required. The M4B is an additional release artifact;
it does not replace the WAV masters or MP3 chapter set.

Inspect the embedded chapter titles and timestamps with
`ffprobe -v error -show_chapters -of json PATH_TO_M4B`. This example produces
“Morning” followed by “Evening”.

For an excerpt or a separate delivery folder, use the built chapter masters
or a saved release ID.

```console
yakbox release assemble --chapter 1
yakbox release list
yakbox release assemble --release RELEASE_ID
yakbox release export latest --out ./book.m4b
yakbox release export RELEASE_ID --format flac --chapter 1 --filename-style title \
  --playlist --out ./delivery.zip
```


To run the build from a persistent queue:

```console
yakbox queue add
yakbox queue list --estimate --json
yakbox queue run
```

On Apple Silicon with the local MLX Whisper model installed, export captions
from a published release:

```console
yakbox release transcripts RELEASE_ID --format both --out ./captions
```
