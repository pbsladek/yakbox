# Changelog

Release Please maintains this file from Conventional Commits.

## [0.10.1](https://github.com/pbsladek/yakbox/compare/v0.10.0...v0.10.1) (2026-12-30)


### Maintenance

* **deps-dev:** update uv-build requirement ([#65](https://github.com/pbsladek/yakbox/issues/65)) ([55c4cfd](https://github.com/pbsladek/yakbox/commit/55c4cfdc0529fe8e8ed71207f94977d76c41a94b))
* **deps:** bump googleapis/release-please-action from 5.0.2 to 5.0.4 ([#64](https://github.com/pbsladek/yakbox/issues/64)) ([c8fcd0b](https://github.com/pbsladek/yakbox/commit/c8fcd0bbf0a0774058bcac2ac1d2bb681de8d01b))

## [0.10.0](https://github.com/pbsladek/yakbox/compare/v0.9.1...v0.10.0) (2026-12-22)


### Features

* add Drama 3, Qwen direction, cast narration and Whisper review ([#61](https://github.com/pbsladek/yakbox/issues/61)) ([efc494d](https://github.com/pbsladek/yakbox/commit/efc494d023732e5ab345b0d89ffec2d2f0000948))

## [0.9.1](https://github.com/pbsladek/yakbox/compare/v0.9.0...v0.9.1) (2026-12-22)


### Bug Fixes

* **deps:** secure the local speech, Qwen and packaging locks ([#59](https://github.com/pbsladek/yakbox/issues/59)) ([8fc149d](https://github.com/pbsladek/yakbox/commit/8fc149d31a5c5a399647a827631b9fb06229ea19))


### Maintenance

* **deps:** bump release-please-action to 5.0.2 ([#60](https://github.com/pbsladek/yakbox/issues/60)) ([5e55f3a](https://github.com/pbsladek/yakbox/commit/5e55f3ada894daef7b5c43780bc7bbc7bd22feb0))
* **deps:** bump setup-uv to 10.4.2 in all workflows and release assets ([#58](https://github.com/pbsladek/yakbox/issues/58)) ([96c6186](https://github.com/pbsladek/yakbox/commit/96c61866aabf54ec7d3efed5fa36f24dac2609e2))

## [0.9.0](https://github.com/pbsladek/yakbox/compare/v0.8.0...v0.9.0) (2026-12-10)


### Features

* simplify the CLI and improve audiobook build and release reporting ([#56](https://github.com/pbsladek/yakbox/issues/56)) ([7f8b188](https://github.com/pbsladek/yakbox/commit/7f8b18886b929601a668f0d67eea189a6a18a643))

## [0.8.0](https://github.com/pbsladek/yakbox/compare/v0.7.0...v0.8.0) (2026-12-04)


### Features

* expand audiobook production and release workflows ([#53](https://github.com/pbsladek/yakbox/issues/53)) ([4bdc1f9](https://github.com/pbsladek/yakbox/commit/4bdc1f9d4c736dc908a9c7d26007038eb79cc1db))


### Bug Fixes

* identify WAV inputs before FFmpeg probing ([#55](https://github.com/pbsladek/yakbox/issues/55)) ([cb82144](https://github.com/pbsladek/yakbox/commit/cb821445fe80af22b404f795caab1f71fc8401f8))

## [0.7.0](https://github.com/pbsladek/yakbox/compare/v0.6.0...v0.7.0) (2026-12-01)


### Features

* improve audiobook build reliability and resource use ([#51](https://github.com/pbsladek/yakbox/issues/51)) ([0f4cdb9](https://github.com/pbsladek/yakbox/commit/0f4cdb971d2d913ea0301f0da3e7a206dced9e20))

## [0.6.0](https://github.com/pbsladek/yakbox/compare/v0.5.0...v0.6.0) (2026-12-01)


### Features

* improve local audiobook performance and multi-character validation ([#49](https://github.com/pbsladek/yakbox/issues/49)) ([fbdef57](https://github.com/pbsladek/yakbox/commit/fbdef572187297699e7da759937167dc7939e85f))


### Bug Fixes

* preserve speaker routing, repair audio, and Whisper verification ([fbdef57](https://github.com/pbsladek/yakbox/commit/fbdef572187297699e7da759937167dc7939e85f))


### Performance

* reduce Metal memory use and speed up local chapter synthesis ([fbdef57](https://github.com/pbsladek/yakbox/commit/fbdef572187297699e7da759937167dc7939e85f))


### Dependencies

* refresh Python dependencies and release tooling ([fbdef57](https://github.com/pbsladek/yakbox/commit/fbdef572187297699e7da759937167dc7939e85f))

## [0.5.0](https://github.com/pbsladek/yakbox/compare/v0.4.2...v0.5.0) (2026-11-26)


### Features

* **cli:** improve workspace setup, status, and completion ([#44](https://github.com/pbsladek/yakbox/issues/44)) ([43d5718](https://github.com/pbsladek/yakbox/commit/43d5718ec90a3b2b3d59020a732f88e30d629ca8))


### Maintenance

* **deps:** bump astral-sh/setup-uv from 10.3.3 to 10.4.0 ([#48](https://github.com/pbsladek/yakbox/issues/48)) ([434ba55](https://github.com/pbsladek/yakbox/commit/434ba5520b34efe71478e275f44cdf67408208cd))

## [0.4.2](https://github.com/pbsladek/yakbox/compare/v0.4.1...v0.4.2) (2026-11-07)


### Maintenance

* **deps:** bump the python group across 2 directories with 2 updates ([#36](https://github.com/pbsladek/yakbox/issues/36)) ([b5b183e](https://github.com/pbsladek/yakbox/commit/b5b183e205f6d8d113c75e6c52984b584c02b850))

## [0.4.1](https://github.com/pbsladek/yakbox/compare/v0.4.0...v0.4.1) (2026-10-30)


### Bug Fixes

* **deps:** patch vulnerable dependencies and refresh lockfiles  ([#41](https://github.com/pbsladek/yakbox/issues/41)) ([8c9bbe6](https://github.com/pbsladek/yakbox/commit/8c9bbe6b521d7b0131404e1aab955192fd9161b1))

## [0.4.0](https://github.com/pbsladek/yakbox/compare/v0.3.2...v0.4.0) (2026-10-14)


### Features

* **cli:** add backend setup, playback, and live build status ([#33](https://github.com/pbsladek/yakbox/issues/33)) ([be3aa91](https://github.com/pbsladek/yakbox/commit/be3aa91e34ecb102f01578b7702194114533de96))


### Bug Fixes

* **release:** keep generated installation examples executable ([#35](https://github.com/pbsladek/yakbox/issues/35)) ([5c91eab](https://github.com/pbsladek/yakbox/commit/5c91eab56ff2ad26fa2bd10fc7da4a1dbd99279e))

## [0.3.2](https://github.com/pbsladek/yakbox/compare/v0.3.1...v0.3.2) (2026-10-14)


### Bug Fixes

* **release:** publish every release to GitHub and PyPI ([#31](https://github.com/pbsladek/yakbox/issues/31)) ([d620928](https://github.com/pbsladek/yakbox/commit/d620928b01881e7d24e267fdca2590071561ad0e))

## [0.3.1](https://github.com/pbsladek/yakbox/compare/v0.3.0...v0.3.1) (2026-10-14)


### Bug Fixes

* **release:** handle pending publication as a normal handoff ([#29](https://github.com/pbsladek/yakbox/issues/29)) ([397eb67](https://github.com/pbsladek/yakbox/commit/397eb67b1eb08d2689b31cc1c063f8083a8fcebb))

## [0.3.0](https://github.com/pbsladek/yakbox/compare/v0.2.2...v0.3.0) (2026-10-14)


### Features

* **cli:** add small workflow conveniences and repair release preparation ([#26](https://github.com/pbsladek/yakbox/issues/26)) ([fdafeb3](https://github.com/pbsladek/yakbox/commit/fdafeb34fe1be64366b21646dd7d96ec7d16b88b))


### Bug Fixes

* **release:** pipe paginated PR responses to jq ([#28](https://github.com/pbsladek/yakbox/issues/28)) ([9dbcb03](https://github.com/pbsladek/yakbox/commit/9dbcb033f3efe1004dc93cb10933a5cd76dce03f))

## [0.2.2](https://github.com/pbsladek/yakbox/compare/v0.2.1...v0.2.2) (2026-10-14)


### Bug Fixes

* **ci:** release lease v5 ([2c718ec](https://github.com/pbsladek/yakbox/commit/2c718ec155af10a759c419ce7fe36dda4d04a487))
* **ci:** release lease v5 ([5b4f19c](https://github.com/pbsladek/yakbox/commit/5b4f19cfab879b3310ff53d8d30bbc50f97ea359))

## 0.2.1

Published before Release Please was introduced. See the
[GitHub release](https://github.com/pbsladek/yakbox/releases/tag/v0.2.1)
for its release notes and artifacts.
