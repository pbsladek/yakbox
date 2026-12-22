# Installing and releasing yakbox

## Install the CLI

Yakbox supports macOS and Linux with Python 3.14. Windows is not supported.
The default installation is small and does not install PyTorch. Install the
latest release from PyPI:

```console
uv tool install --python 3.14 yakbox
yakbox --version
yakbox doctor
```

To upgrade, run `uv tool upgrade yakbox`. You can also install a specific
wheel URL from GitHub Releases; dependencies still come from the configured
package index.

For library use inside a Python 3.14 environment, install from PyPI:

```console
python -m pip install yakbox
```

## Local Chatterbox

Use a Yakbox checkout containing both files under `constraints/`. The 0.9.0
tag predates the exclusion file, so use the updated checkout for that release.
Afterward, match the checkout to the release you install.

The local extra builds Pillow from the [upstream ImageMath fix](https://github.com/python-pillow/Pillow/pull/10641)
until a patched wheel ships. Install the Xcode command line tools and
`brew install jpeg-turbo` on macOS. On Ubuntu install `build-essential`,
`libjpeg-dev`, and `zlib1g-dev`. The default CLI needs none of these.

Run one of the following commands from the checkout root.

<!-- x-release-please-start-version -->
```console
uv tool install --python 3.14 "yakbox[local]==0.10.0" \
  --overrides constraints/chatterbox-security-overrides.txt \
  --excludes constraints/chatterbox-excludes.txt
uv tool install --python 3.14 "yakbox[local,alignment]==0.10.0" \
  --overrides constraints/chatterbox-security-overrides.txt \
  --excludes constraints/chatterbox-excludes.txt
```
<!-- x-release-please-end -->

Keep both flags. The overrides pin the reviewed dependencies and the exclusion
omits Chatterbox’s unused Gradio demo and its orjson dependency. For a source
checkout, `uv sync --frozen --extra local` applies both automatically.
Install FFmpeg and FFprobe separately for mastering, encoding, inspection,
and assembly.

On Apple Silicon, the `alignment` extra enables local Whisper inspection,
chapter verification, and short-utterance extraction. Install its pinned model
before use with `yakbox setup models whisper install`.

## Verify release checksums

Each GitHub Release contains a platform-independent wheel, a source archive,
`SHA256SUMS`, four CycloneDX SBOMs, and a preflight report. Download every asset
so all entries in the checksum manifest can be verified:

<!-- x-release-please-start-version -->
```console
gh release download v0.10.0 --repo pbsladek/yakbox --dir yakbox-release
cd yakbox-release
shasum -a 256 -c SHA256SUMS
uv tool install --python 3.14 ./yakbox-*.whl
```
<!-- x-release-please-end -->

On Linux, use `sha256sum -c SHA256SUMS` for the checksum step. GitHub also
produces build-provenance and SBOM attestations. Verify a downloaded wheel with:

```console
gh attestation verify yakbox-*.whl --repo pbsladek/yakbox
```

## Release with one command

Merge the changes to `main`, authenticate with `gh auth login`, and run:

```console
make release
```

Release Please uses Conventional Commits to prepare a version and changelog.
Preparation updates the lockfile, packaged worker, and marked installation
examples. The command waits for CI on the prepared commit, merges the release
PR under normal branch rules, and waits for GitHub and PyPI to publish the
same tested wheel and source archive. Local unpushed changes are excluded.

If publication fails, keep the release PR labeled `autorelease: pending` and
rerun `make release` after correcting the failure. A retry preserves an
existing tag's commit and verifies already-uploaded file hashes. Conflicting
files stop publication. Completion marks the PR `autorelease: tagged`.

Use `make release-runs` to find a run and `make release-watch RUN_ID=12345`
to follow it. For an explicit dispatch, set `RELEASE_REF` and `RELEASE_TAG`
to the prepared ref and tag. The tag must match the selected project version.
Use `make release-preflight` from a clean checkout to test packaging locally.
It writes the distributions to `dist/` and evidence to `release-metadata/`.
Installed distributions report the tested commit with `yakbox --version`.

## Publisher setup

In GitHub's Actions settings, allow workflows to create pull requests. Create
a GitHub environment named `pypi` and configure a PyPI Trusted Publisher
with these values:

| Field | Value |
| --- | --- |
| Project | `yakbox` |
| Owner | `pbsladek` |
| Repository | `yakbox` |
| Workflow | `release.yml` |
| Environment | `pypi` |

For an existing project, add the publisher under **Manage > Publishing** on
PyPI. For a first upload, configure a [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
The release workflow obtains short-lived credentials through GitHub OIDC.
