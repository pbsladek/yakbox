# Pronunciation-heavy manuscript

This example keeps reviewed pronunciations in a typed TOML sidecar and uses
speech-only markup where printed and spoken text differ.

```console
yakbox check
yakbox plan
yakbox project pronunciations audit --term "Weyland"
yakbox audio compare --profile default --chapter 0001
yakbox build
```

Edit a rule, rerun `yakbox plan`, and use `yakbox project explain --chapter 0001` to
see the affected fingerprints before rebuilding.
