# Code quality standard

## Required checks

Run these commands from the repository root:

```console
uv sync --frozen --all-groups
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run lint-imports --no-cache
uv run pytest --cov=yakbox --cov-branch
uv lock --check
uv run python -m yakbox._build
uv run twine check --strict dist/*
```

Use uv 0.13.10 or newer. This version includes the
[ZIP validation fix](https://github.com/astral-sh/uv/releases/tag/0.13.10).
CI installs the latest stable uv and runs the same checks on Python 3.14
across Linux and macOS.
Python 3.14 is the repository's sole supported runtime. The type check covers
the package, tests, and Python workflow scripts. Preserve wrapped signatures
with parameter specifications, mark method overrides with `@override`, and
validate decoded values before constructing domain objects. The wheel consumer
uses `assert_type` to check the SDK types visible to callers.

## Pull requests and merges

CI runs on pull requests targeting `main`, pushes to `main`, and merge-queue
groups. Feature-branch pushes rely on their pull request run. The `CI gate`
check passes only when quality, both platform test jobs, and packaging succeed;
failed, cancelled, or skipped jobs fail the gate. Configure the repository's
`main` ruleset to require this check and a pull request before merging, with
up-to-date branches or a merge queue. Workflow files alone do not enforce those
repository settings.

Quality includes root and packaged-worker lock freshness and vulnerability
audits, plus Actionlint validation of every workflow. Jobs have time limits,
and both CI and release runs retain coverage and JUnit diagnostics after a test
failure. The package job exercises isolated wheel and source installs, SDK
imports and typing, PyPI metadata and README validation, and the packaged
analysis workers before a merge.
CI also runs the tiny-book quickstart from the guide against the installed
wheel and checks the published WAV and MP3 against their release checksums.
Wheel and source installs must print the package version and the build commit
with `yakbox --version`, matching the commit tested by CI.

Dependabot checks the root project, the three worker projects, and pinned
GitHub Actions. CI checks lock freshness before project tools can update a
lockfile. Worker tests verify each adapter's exact pin, frozen dependency
graph, and isolation. Changes to qualified model loaders also require
[speech-analysis qualification](speech-analysis-qualification.md).
For release preparation, retries, and publication, see
[Installing and releasing Yakbox](installing-and-releasing.md).

Update dependencies with `uv lock --upgrade`, then run
`uv lock --project src/yakbox/runtimes/FAMILY --upgrade` for each worker.
Keep the distributed security override file consistent with the reviewed root
lock, review new dependency licenses, and run the checks above. Do not hand-edit
a lockfile.

## Architecture contracts

Import Linter checks repository-level dependency boundaries on every pull
request and release. The contracts in `pyproject.toml` enforce that:

- application modules do not import the CLI entrypoint (`__main__` is the
  intentional exception);
- speech models, capabilities, and guardrails do not depend on concrete local backends;
- audio processing does not depend on audiobook orchestration, diagnostics,
  speech, or concrete backends;
- the manifest, planner, and synthesis cache stay independent of build execution
  and repair orchestration;
- imports within the audio, audiobook, diagnostics, and speech packages
  remain acyclic.

Run `uv run lint-imports --no-cache` after moving responsibilities or changing
imports. Update a contract only when the intended architecture changes; do not
add an ignored import merely to make a dependency violation pass.

## Complexity and function design

Ruff enforces these limits on production and test code:

- cyclomatic complexity: at most 10 per function (`C901`)
- branches: at most 12 per function (`PLR0912`)
- statements: at most 50 per function (`PLR0915`)
- return statements: at most 6 per function (`PLR0911`)
- positional parameters: at most 5 (`PLR0917`)
- total parameters: at most 20 (`PLR0913`); only framework-injected CLI
  callbacks may exceed this

Treat the limits as design feedback, not targets to work around. Split parsing,
validation, orchestration, side effects, and serialization into named phases.
Use a typed options or context dataclass when a workflow carries many related
values. CLI callbacks should translate framework inputs and delegate; they
should not contain the application workflow.

Do not suppress `C901`, `PLR0912`, or `PLR0915`. Production-wide and file-wide
lint exemptions are not allowed. A line-level exemption is acceptable only
when an external framework dictates the shape of the code or a boundary must
deliberately catch or load something dynamically. Every exemption must name the
rule and include a short reason on the same line.

## Comments

Use a short sentence to explain why a constraint, workaround, or test setup
matters. Remove comments that repeat the code. Check each explanation against
the implementation when editing it.

## Types and contracts

All functions must have complete parameter and return annotations. Keep
`object` at untrusted decoding boundaries and narrow it through validation.
Avoid `Any`; when a third-party override requires it, document that exception
at the annotation.

Use typed dataclasses, enums, and domain exceptions for values that cross
module boundaries. Machine-readable output is a public API: update its JSON
Schema, compatibility tests, examples, and documentation in the same change.
Breaking fields require a new schema version.

### Interface contract metrics

Interface coverage is enforced separately from statement coverage:

- the complete visible CLI leaf-command set is reviewed as a snapshot;
- every visible command and option has help, and every meaningful default is
  shown;
- `cli.py` is capped at 3,000 lines while command presentation lives in
  `cli_help.py`; new command families should move into cohesive modules rather
  than raising the cap;
- the public SDK's exports, signatures, enum members, and exception codes match
  `tests/public-api-v2.yaml`;
- every public callable and public method has a docstring, and every export is
  named in `docs/python-api.md`;
- the built wheel is installed into an isolated virtual environment, then
  imported and type-checked through `tests/package_sdk_consumer.py` without
  resolving the source tree;
- schema tests reject invalid envelopes instead of validating only
  producer-generated examples; and
- local-only regression tests reject retired hosted commands and backends.

Stable machine error codes use lowercase snake case and do not depend on Python
class names. CLI JSON includes a `command` discriminator, and its declared exit
code must match the process exit code. Unexpected exceptions return a bounded
`internal_error` without implementation detail.

## Errors and boundaries

Catch the narrowest exception that can be handled. Ruff's `BLE` rules reject
blind exception handling. Catching `Exception` is reserved for isolation
boundaries such as worker protocols, callbacks, task supervisors, and
third-party plugin APIs. Those catches must either re-raise, preserve durable
failure state, or translate the error into a bounded and redacted domain
result.

Never log credentials, provider tokens, full manuscript text, or unbounded
third-party error bodies. Preserve cancellation and do not convert programmer
errors into successful or ambiguous results.

## Filesystem, subprocess, and security

Use `pathlib.Path` and the safe primitives in `yakbox._files`. Managed paths
must remain below their declared root. Durable output must use a sibling
temporary file and an atomic commit. Destructive operations need a plan,
managed-root validation, and rollback or quarantine behavior.

Subprocesses must use argument vectors with `shell=False`, bounded timeouts,
captured output, and checked or explicitly interpreted exit codes. Executable
names and path inputs must come from fixed commands or validated values. Ruff's
security rules are part of the required lint gate.

## Tests and coverage

The default suite is deterministic and offline. Provider calls use mocks, audio
builds prefer the fake backend, and socket access remains limited to loopback.
Live and performance suites require explicit markers and opt-in configuration.

The default suite must cover at least 93% of statements and branch outcomes
combined, including code run in Python subprocesses. Test the success path,
expected failures, and important branches for new behavior and bug fixes.
Directly test branches in changed safety-critical code, including artifact
commits, resume validation, cleanup, budgets, schemas, and credential redaction.

For each new or changed manifest setting, identify the earliest build stage it
affects, or state that it leaves built artifacts unchanged. In its regression
test, change just that setting after a successful build. Assert which stages
rerun and which chapters or upstream artifacts the build reuses.

Tests should assert observable contracts. Avoid tests coupled to private call
order unless ordering is itself part of the behavior. Use temporary workspaces,
fixed clocks or injected randomness where needed, and bounded asynchronous
operations.

### Running and organizing tests

Use `uv run pytest tests/unit` for component and contract tests, and
`uv run pytest tests/integration` for CLI, build, and process workflows.
A plain `uv run pytest` runs both suites serially. On a multicore machine,
use `uv run pytest -n 4 --dist=worksteal` to run both suites in parallel.
CI and release jobs use two workers for the full suite with branch coverage.
For a single test or module, omit `-n` to avoid worker startup time.
Use `--durations=10` to see the slowest tests and fixtures.

The scheduled benchmarks run serially with
`uv run pytest -m performance tests/performance`. Live tests have their own
opt-in requirements in [Local narration QA](local-narration-qa.md#smoke-tests).

Put reusable speech doubles, model builders, and QA measurements in
`tests/support/`. Keep helpers used by one test module beside their tests.
Ruff flags imports from test suite directories so a targeted unit run can
load its helpers without importing another suite.

Use `book_workspace` for a fresh copy of the tiny book, especially when
testing first builds, interruption, cache creation, or run history. Use
`built_book_workspace` in integration tests that start with finished
artifacts. Each test gets private copies of the real media and sidecars from
one session build. Journals, synthesis caches, and locks start fresh.
The default suite still runs the full 21-chapter build, resume, and release.

### Mutation testing

The weekly Linux assurance workflow runs Mutmut over the covered lines in the
safety-critical filesystem, runtime-contract, artifact, journal, and compatibility-guardrail
modules listed under `[tool.mutmut]`. It requires at least an 80%
mutation score, rejects mutants with no associated tests, and uploads the JSON
statistics for review.

Run the same scope locally on macOS or Linux with:

```console
uv run mutmut run --max-children 1
uv run mutmut results
uv run mutmut browse
```

The single child avoids pytest temporary-directory cleanup races on macOS;
increment it only after verifying the host. Mutmut requires process-fork
support. Treat surviving mutants as
test-design prompts: add an observable assertion when the mutation changes
behavior, and document equivalent mutants during review. Add new
safety-critical modules to `only_mutate` as their tests become suitable, then
ratchet the score upward; do not shrink the scope to preserve the score.

## Dependencies and review

Declare dependencies in `pyproject.toml` and let `uv` update `uv.lock`. Keep
optional model dependencies lazy so importing Yakbox does not load or require a
model runtime. Dependency audits, package builds, and isolated wheel/sdist smoke
tests are release gates.

Repository licensing follows [the licensing policy](licensing.md). Every
versioned third-party asset needs a machine-readable provenance record and an
automated checksum test. Unknown, noncommercial, and no-derivatives rights are
not acceptable for bundled assets. Review the license of every new direct
software dependency before locking it; prefer MIT, Apache-2.0, BSD, or ISC.

Review changes in this order:

1. Correctness, data loss, security, and compatibility risks.
2. Error handling, cancellation, resource ownership, and deterministic output.
3. Complexity, typing, duplication, naming, and module boundaries.
4. Tests, documentation, and operational diagnostics.

The author must report which required checks ran and explain any check that
could not run. Generated audio, build output, secrets, and unrelated formatting
must not appear in the change.
