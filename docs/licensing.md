# Licensing and third-party material

Yakbox source code is distributed under the MIT License. The repository should
remain reusable for commercial and noncommercial work without hidden asset
restrictions.

## Software

Prefer MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, or ISC for dependencies and
incorporated software. Another OSI-approved license needs explicit review for
distribution obligations and compatibility with Yakbox's MIT license. Do not
add software with an unknown, source-unavailable, noncommercial, or otherwise
proprietary license.

The lockfile, vulnerability audit, generated CycloneDX SBOM, and release
attestations cover the resolved software supply chain. A dependency update must
also include a license review; a vulnerability result is not a license result.
The required PyYAML configuration parser is MIT-licensed and is invoked only
through its safe loaders.

Release PRs use Google's Apache-2.0-licensed
[Release Please action](https://github.com/googleapis/release-please-action/blob/v5.0.2/LICENSE),
pinned to the v5.0.2 commit. It runs in GitHub Actions; its source is not vendored
or included as a Yakbox runtime dependency.

Development type checks use the Apache-2.0 [types-regex stubs](https://pypi.org/project/types-regex/).

Parallel test runs use the MIT-licensed [pytest-xdist](https://pypi.org/project/pytest-xdist/3.8.0/)
and [execnet](https://pypi.org/project/execnet/2.1.2/).

Contract tests use the MIT-licensed `rfc3339-validator`, `rfc3986-validator`,
and `six` packages to validate timestamps and URIs.

The release metadata checker uses Apache-2.0 Twine, Readme Renderer,
Requests Toolbelt, `id`, and `rfc3986`, plus MIT `nh3`. These are development
dependencies and are not vendored in Yakbox. Docutils is also used by the
checker: its parsing library is public domain with BSD-licensed components.
Its upstream GPL-licensed Emacs editor support is outside the installed
library and is not redistributed by Yakbox. This review accepts the parser
for development metadata checks; it does not authorize bundling the editor
support. See [Docutils copying terms](https://docutils.sourceforge.io/COPYING.html).

The 2026-10-30 dependency refresh adds no new distributions to the four locked
environments. PyPI metadata for the updated releases was checked for license
changes. Pillow 13.0.0 retains MIT-CMU terms: preserve its copyright and
permission notice when redistributing it. The existing MPL-2.0 dependencies
Certifi and Hypothesis retain their file-level source and notice obligations;
Distlib retains PSF-2.0 terms, and Python Dateutil retains its Apache-2.0/BSD
choice. These updates do not vendor their code into Yakbox.

The 2026-11-30 dependency refresh adds Apache-2.0-licensed
[lazy-importer](https://pypi.org/project/lazy-importer/0.1.0/) to the root lock
through the optional Diffusers stack. The Parakeet and Qwen worker locks now include
[Pydantic](https://github.com/pydantic/pydantic/blob/main/LICENSE),
[pydantic-core](https://github.com/pydantic/pydantic-core/blob/main/LICENSE),
[annotated-types](https://github.com/annotated-types/annotated-types/blob/main/LICENSE),
and [typing-inspection](https://github.com/pydantic/typing-inspection/blob/main/LICENSE)
through Typer. All four use the MIT license. Python Dateutil 4.0.0 declares
BSD-3-Clause. Yakbox does not vendor these dependencies.

The 2026-12-22 security update uses the MIT-CMU
[Pillow source fix](https://github.com/python-pillow/Pillow/commit/f1d7ae17507a9131ee5f7599dd045a6ef4d40e08).
The constraints and lockfile pin the archive digest. The license and notice
obligations above still apply. Transformers, Hugging Face Hub, and Kernels
use Apache-2.0. Cryptography offers Apache-2.0 or BSD-3-Clause. Filelock,
Tomlkit, and Truststore use MIT. HTTPX2, HTTPCore2, and HTTPX2-JSFetch use
BSD-3-Clause. Docutils retains the parser terms above. No code is vendored.

The Whisper worker keeps Torch below 2.15 because that release introduces
[`nvidia-cuda-cccl`](https://pypi.org/project/nvidia-cuda-cccl/13.3.4.3.1/),
which declares `LicenseRef-NVIDIA-Proprietary`. The refresh excludes that new
dependency under this repository's software policy.

## Media, reference voices, and documentation assets

Bundled media must be public domain, CC0, or CC BY 4.0. Attribution required by
CC BY must remain with redistributed copies. Do not bundle material under CC
BY-NC, CC BY-ND, an unknown license, or informal permission that cannot be
verified. ShareAlike material needs explicit compatibility review and should
not be treated as a repository default.

Every third-party asset record must include:

- the local filename and SHA-256 digest;
- the creator or performer and original work;
- stable source, catalog, and rights URLs;
- the source-file digest when a local derivative is bundled;
- the transformation interval and output format when applicable; and
- a no-endorsement statement for reference voices.

Automated tests must verify that every bundled media file has exactly one
record, its bytes match the recorded digest, and its declared rights identifier
is allowed. Generated build outputs, auditions, and caches remain unversioned.

## Included LibriVox prompts

The local Chatterbox example contains twenty-five qualified 20-second prompts.
LibriVox
states that its recordings are public domain in the United States and can be
modified or used commercially. Copyright status may differ outside the United
States. The complete reader list and per-file record are in
`examples/local-chatterbox/voices/voices.toml`.

Public-domain copyright status does not imply endorsement and does not settle
every jurisdiction's personality, publicity, or synthetic-voice rules. Users
remain responsible for the laws and consent requirements that apply to their
use.

## Optional MLX Whisper alignment

The Apple Silicon `alignment` extra uses MIT-licensed MLX Whisper and OpenAI
Whisper software. Its default model is `mlx-community/whisper-large-v3-turbo`,
an MLX conversion of Whisper Large-v3-Turbo, pinned by immutable revision in the default
manifest parser. `yakbox setup models whisper install` downloads model files to a
user cache; builds never download them. They are not part of
Yakbox distributions. Treat a custom model as a separate licensing review even
when its loader code is MIT-licensed.

## Optional multi-model speech analysis

The speech-analysis extras add two permissively licensed runtimes:

- `parakeet-mlx` is Apache-2.0 licensed; and
- `mlx-audio` is MIT licensed. Yakbox imports only its local speech-to-text
  implementation. The explicit `mlx-turbo` profile also imports its MIT-licensed
  Chatterbox Turbo implementation. It does not initialize the package's server,
  microphone, or speech-to-speech features.

The reviewed model set is installed only by the explicit model lifecycle
service. Model files stay in the user's platform cache and are not included in
Yakbox wheels or source distributions.

| Yakbox engine | Model | License |
| --- | --- | --- |
| `whisper` | OpenAI Whisper Large-v3-Turbo, MLX conversion | MIT |
| `parakeet` | NVIDIA Parakeet TDT 0.6B v3, MLX conversion | CC BY 4.0 |
| `qwen` | Qwen3-ASR 1.7B BF16, MLX conversion | Apache-2.0 |
| `qwen-forced` | Qwen3-ForcedAligner 0.6B BF16, MLX conversion | Apache-2.0 |

The separate qualification-only registry also pins the official MLX-community
8-bit affine, group-size-64 conversions of Qwen3-ASR 1.7B and
Qwen3-ForcedAligner 0.6B. They remain Apache-2.0, stay outside the default model
set, and cannot be selected by a book manifest. They exist only for measured
BF16 non-inferiority comparisons.

Parakeet's CC BY 4.0 terms require attribution when its weights are shared.
Preserve the model name, NVIDIA as the model provider, the license, and links
to the upstream and converted model cards. Do not imply endorsement.

The packaged registry at
`src/yakbox/data/speech-model-registry-v1.toml` is the authoritative record for
package versions and hashes, immutable model revisions, file allowlists,
checksums, source URLs, conversion recipes, and license identifiers. The
qualification candidates use the same controls in
`src/yakbox/data/speech-model-candidates-v1.toml` but carry no default-model
authority. See [speech-analysis qualification](speech-analysis-qualification.md)
for conversion evidence and the checks required to change the selected model.

## Optional phoneme forced alignment

The `phoneme` extra uses BSD-licensed PyTorch, Apache-2.0 Transformers, and
Meta's Apache-2.0 `facebook/wav2vec2-lv-60-espeak-cv-ft` model. The model is
pinned, downloaded only by an explicit command, and is not redistributed by
Yakbox.

Expected text is converted to IPA by an external eSpeak NG executable. eSpeak
NG is GPL-3.0-or-later. Yakbox does not vendor, link, download, or redistribute
it; the optional backend invokes a separately installed command. This is an
explicitly reviewed exception to the repository's permissive-dependency
preference. Deployments that cannot accept that runtime obligation should keep
`phoneme_alignment = false`.

## Archived Chatterbox models

The original and Turbo upstream model cards declare MIT licensing, as does
`chatterbox-tts`. Keep their source revision, original license, model card,
and notices with any mirror or fork. A local model record inventories trusted
files; it does not independently determine their licensing or consent status.
Model weights remain user-managed and are not bundled in Yakbox distributions.
MLX conversions and the auxiliary S3TokenizerV2 snapshot require their own
source/revision/license review before recording the combined local file set.
See [Archived models](backends-and-speech.md#archived-models).
