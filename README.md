# yakbox

Yakbox is a local-first audiobook build system. It turns Markdown manuscripts
into generated narration, mastered WAV chapters, delivery MP3 chapters, and
verified releases.

Chatterbox generates speech locally. Optional Whisper checks compare the audio
with the manuscript.

## Install

Yakbox supports macOS and Linux with Python 3.14. Install the CLI from
[PyPI](https://pypi.org/project/yakbox/) with
[uv](https://docs.astral.sh/uv/):

```console
uv tool install --python 3.14 yakbox
yakbox --version
yakbox doctor
```

To upgrade, run `uv tool upgrade yakbox`.

For local Chatterbox synthesis, install the `local` extra with the matching
security overrides:

<!-- x-release-please-start-version -->
```console
uv tool install --python 3.14 "yakbox[local]==0.6.0" \
  --overrides https://raw.githubusercontent.com/pbsladek/yakbox/v0.6.0/constraints/chatterbox-security-overrides.txt
```
<!-- x-release-please-end -->

FFmpeg and FFprobe are required to master, encode, inspect, and assemble audio.

## Build an audiobook

```console
yakbox init my-book
cd my-book
yakbox validate
yakbox plan
yakbox build
yakbox release check --write-manifest
```

The starter project uses the offline fake backend to exercise the build. For
narration, install the local extra and start with
`yakbox init my-book --backend chatterbox-local`. Use reference recordings
you have permission to use. The bundled examples include voice provenance and
checksums. See the [third-party notices](THIRD_PARTY_NOTICES.md).

Follow the [getting started guide](docs/getting-started.md) for a first build.
The [examples](examples/README.md) cover character voices, pronunciations,
selective rebuilding, and M4B assembly. The [documentation](docs/README.md)
covers configuration, troubleshooting, the Python API, and releases.
