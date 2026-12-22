# yakbox

Yakbox is a local-first audiobook build system that uses AI models for
narration, performance direction, and audio review. It turns Markdown
manuscripts into mastered WAV chapters, delivery MP3s, and verified releases.

Chatterbox and Fish Audio Drama 3 support single-narrator and full-cast
productions. Qwen2.5-Omni can guide delivery and pacing in Drama 3, and
Whisper can check the narration against the manuscript.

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

For local Chatterbox synthesis, follow the [build prerequisites](docs/installing-and-releasing.md#local-chatterbox)
and run the following from a Yakbox checkout with both constraint files.

<!-- x-release-please-start-version -->
```console
uv tool install --python 3.14 "yakbox[local]==0.10.0" \
  --overrides constraints/chatterbox-security-overrides.txt \
  --excludes constraints/chatterbox-excludes.txt
```
<!-- x-release-please-end -->

FFmpeg and FFprobe are required to master, encode, inspect, and assemble audio.

## Build an audiobook

```console
yakbox init my-book --demo
cd my-book
yakbox check
yakbox plan
yakbox build
yakbox release publish
```

The demo uses the offline fake backend to exercise the build. For Chatterbox,
install the local extra and run `yakbox init my-book --source manuscript.docx`.
For Drama 3, follow the
[local server setup](docs/backends-and-speech.md#local-fish-audio-drama-3).

Use reference recordings you have permission to use. The bundled examples
include voice provenance and checksums. See the
[third-party notices](THIRD_PARTY_NOTICES.md).

Follow the [getting started guide](docs/getting-started.md) for a first build.
The [examples](examples/README.md) cover character voices, pronunciations,
selective rebuilding, and M4B assembly. The [documentation](docs/README.md)
covers configuration, troubleshooting, the Python API, and releases.
