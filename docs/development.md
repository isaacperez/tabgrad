# Development environment and commands

This document is the source of truth for preparing a Tabgrad development
environment and running repository commands. A command is required only after
it is listed here and its configuration exists in the repository.

## Reproducible environment rules

Run commands from the repository root unless a command below states otherwise.
Use the versions selected by committed version files, manifests, and lockfiles.
Do not rely on an undocumented global package, shell alias, editor action, or
machine-specific path.

When the project selects Node.js, Python, Pyodide, browsers, or other tools,
record their supported versions in committed configuration and update this
document in the same change. A contributor must be able to distinguish a
required tool from an optional tool used for one specialized environment.

Do not install or update dependencies as an incidental side effect of a test.
Setup commands may install the versions recorded by the manifests and
lockfiles. Verification commands must fail clearly when setup is missing rather
than silently changing the persistent environment.

Keep credentials and local configuration outside version control. Provide a
documented example file with placeholder values when a required local setting
cannot have a safe default. Never place real secrets in an example, test,
fixture, log, or generated artifact.

## Install project agent skills

Tabgrad's agent skills are contributor procedures, not library source or build
dependencies. They are maintained in a separate private Git repository. Public
clones and CI do not download, require or validate that repository. The public
rules in `CONTRIBUTING.md` and `docs/` remain authoritative for every contributor.
The agent-specific routing in `AGENTS.md` requires the relevant skills when an
agent performs that workflow; without them, report the missing installation
rather than improvising a replacement.

An authorized maintainer clones the skill repository outside the library and
follows its installation guide to link its `skills` directory at
`.agents/skills` in each intended Tabgrad checkout. Use a durable local location,
not a temporary directory. Git ignores that project-local path. Do not force-add
it or copy the private content into public documentation, packages or CI.
An existing directory or link must be inspected and preserved before migration;
installation must not overwrite it. Contributors without access should request
setup from the maintainer only when they need the agent workflow, not to build,
test or contribute to Tabgrad by ordinary means.

New clones and worktrees need their own local link. An older checkout may still
track skills: do not replace those files under unrelated work. Integrate the
reviewed migration when safe, preserve any local skill edits, and then install
the external collection. Skills read project documents from the active Tabgrad
checkout, never relative to private storage. Restart Codex if skill discovery
has not refreshed. Project-local links avoid exposing Tabgrad procedures in
unrelated projects.

Edits through these links belong to the separate repository. Review and commit
them there, and push under the usual publication authority to back them up.
Changing public rules still requires updating their skill consumers; review
both revisions together under [instruction review](agent-instruction-review.md).
All worktrees linked to one skill clone share its updates, so do not update
that clone during an active check or review without invalidating affected
evidence. Removing public tracked files does not remove historical copies from
Git; rewriting history is a separate action, not part of this setup.

## Understand the development stack

The development machine and the browser do not need the same software.
Contributors compile Tabgrad and check it against an independent reference;
application users load prebuilt files. In particular, a Python-looking API
does not mean that the browser installs or executes the official PyTorch
runtime.

| Part of the stack | Responsibility | Where it runs |
| --- | --- | --- |
| Python compatibility source | Present the supported Python API and translate language-level calls | Inside Pyodide in the browser |
| Pyodide | Execute Python and provide its connection to JavaScript; it does not implement Tabgrad tensor arithmetic | Loaded by the application host; installed locally as a development dependency for integration checks |
| TypeScript and emitted JavaScript | Own tensor semantics and coordinate execution; TypeScript is compiled before distribution | Compiler on the development machine; emitted JavaScript in the browser |
| Rust and WebAssembly | Compile and execute Tabgrad's CPU numerical kernels | Rust toolchain on the development machine; prebuilt WebAssembly in the browser |
| WGSL and WebGPU | Express and execute GPU numerical work under the accepted backend architecture | Browser-provided WebGPU; no native GPU toolkit is installed by the user |
| Native CPython and official PyTorch | Run development tools and establish independent compatibility expectations | Development machine only; never a fallback tensor engine in the browser |
| Node.js, npm, and installed test browsers | Build, resolve development packages, and check real browser behavior | Development machine and configured CI jobs |

The [architecture guide](architecture/README.md) explains why these
responsibilities are separate. The [dependency register](dependencies.md)
owns exact dependency versions, origins and licenses; the setup sections below
explain how to prepare them. A technology's role in the architecture is not a
claim that every public operation or browser is supported: those claims belong
in the [compatibility record](compatibility.md).

## Prepare the repository tooling environment

Repository tooling uses Python 3.11. Create and activate a
virtual environment, then install the locked development dependencies:

```console
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r requirements-dev.lock
```

The activation command shown above is for POSIX shells. Use the activation
command provided by Python's `venv` module on another shell. Dependency setup
downloads packages and writes only to the selected virtual environment and
the package manager's ordinary cache.

## Prepare the browser-runtime build environment

Building the browser runtime requires two toolchains because they own different
artifacts. Node.js runs the TypeScript compiler and repository scripts. Rust
compiles numerical CPU kernels to WebAssembly. Neither toolchain is shipped to
or installed by a web application that uses the resulting files.

| Tool | Selected version or requirement | Why it is needed |
| --- | --- | --- |
| Node.js | `22.12.0`, selected by `.node-version` | Run build, test, manifest, and measurement scripts |
| npm | `11.1.0`, selected by `packageManager` in `package.json` | Install the exact `package-lock.json` resolution and run stable commands |
| Pyright | `1.1.413`, selected by `package.json` and `package-lock.json` | Check maintained Python types without executing Python code; works alongside Ruff |
| Rust compiler and standard library | `1.98.1`, selected by `rust-toolchain.toml` | Compile Rust kernel source for checks and the WebAssembly target |
| WebAssembly Rust target | `wasm32-unknown-unknown` | Produce browser-portable CPU modules without an operating-system interface |
| Rustfmt and Clippy | Components from the selected Rust toolchain | Check Rust formatting and static diagnostics |
| Chrome and Firefox | Releases with baseline WebAssembly and WebAssembly SIMD | Run real-browser integration; exact tested releases belong in verification evidence |

Install Node.js with a version manager that reads `.node-version`, or provide
the exact selected version by an equivalent controlled method. An ordinary
Node.js installation includes npm; verify that its version matches
`package.json`. If it differs, deliberately select the pinned release before
installing dependencies:

```console
npm install --global npm@11.1.0 --ignore-scripts --no-audit --no-fund
```

This setup command changes the active Node.js installation and npm's cache; it
does not run a repository package lifecycle script.

Install `rustup` from the official Rust distribution channel and make its
`cargo` executable available on `PATH`. Then install the repository-selected
compiler, target, and quality components:

```console
rustup toolchain install 1.98.1 --profile minimal --component rustfmt --component clippy --target wasm32-unknown-unknown
```

The minimal profile avoids documentation and unrelated targets. Rustup writes
to its configured toolchain and Cargo directories. On its standard POSIX
installation those directories are below `.rustup` and `.cargo` in the user's
home directory; adding `.cargo/bin` to `PATH` is a shell-environment action,
not a repository change.

Install the locked JavaScript development dependency from the repository root:

```console
npm ci --ignore-scripts --no-audit --no-fund
```

This command downloads TypeScript, Pyodide, Pyright and their locked dependencies and
writes `node_modules/` plus npm's ordinary
cache. It runs no package lifecycle scripts, performs no audit network request,
and does not change `package-lock.json`. Use `npm install` only when deliberately
changing the manifest and lockfile together under the dependency policy.

The browser suite uses installed Chrome and Firefox executables; it does not
download browsers. On macOS and the GitHub Actions Linux runner it checks the
standard application paths. Set `TABGRAD_CHROME` or `TABGRAD_FIREFOX` to an
absolute executable path on another installation. Each test starts one
headless browser at a time with a disposable profile and a loopback-only HTTP
server, then terminates the process and removes that profile. Set
`TABGRAD_BROWSER` to `Chrome` or `Firefox` to run just that browser; leave it
unset to preserve the full local sequence.

Disposable Chrome also disables ordinary extensions and built-in extensions
with background pages. A fresh profile alone does not exclude their processes
and resource use. The two [Chrome tooling switches](https://github.com/GoogleChrome/chrome-launcher/blob/main/docs/chrome-flags-for-tools.md#commonly-unwanted-browser-features)
apply only to the launched test instance; they do not change the user's browser
settings, GPU selection or sandbox. On macOS, the same instance uses a mock
keychain rather than depending on access to the user's real keychain.

The harness sets [`MOZ_DISABLE_UPDATE_PROCESSING`](https://bugzilla.mozilla.org/show_bug.cgi?id=2055849)
for disposable Firefox page processes. A pending browser update can take over
startup before Firefox opens the test page. This setting applies to the test
process's startup. Ordinary Firefox launches handle updates as usual.

The browser sequence also checks the Python script binding with the locked
Pyodide assets from `node_modules/pyodide/`. Each browser runs ordinary Python
observation and lifecycle checks in two fresh profiles: unmodified JSPI
capabilities, then controlled absence of JSPI before loading Pyodide. The output
records the observed capability in each case; controlled absence is not a claim
about an older native browser. These runs remain sequential and separate from
the direct JavaScript scalar/SIMD checks. The harness serves only its named
Pyodide runtime files, not the complete dependency tree.
Node integration tests reuse one Pyodide interpreter for their script-binding
cases; no test installs packages or downloads an interpreter.

Each browser also runs the application-owned interpreter-worker fixture with
native and controlled-absent JSPI, without cross-origin isolation. A separate
isolated run uses a four-byte shared test gate to park Python and verify
independent host admission and close. The host releases that gate after its
checks, and the wait has a five-second failure bound; it is not a CPU runtime
dependency or a numerical stress workload. Worker fixture scripts are served
as explicitly registered assets, not mistaken for page navigations. All runs
remain sequential.

The browser harness distinguishes two bounded waits. Navigation has 60 seconds
to request the test page; after that request, the application has 30 seconds to
load its artifacts, execute, and report a result. It does not retry a failed
run. A failure reports the selected browser and version, elapsed time, last
reported lifecycle phase, bounded request history without query data, process
exit state, and bounded standard error. Profile-cleanup failures are reported
without replacing the primary execution failure.

Use the [browser diagnostics reference](reference/browser-diagnostics.md) to
interpret passive incoming traffic separately from associated requests, and
failure-time observations separately from final cleanup. Its bounded records
preserve missing, incomplete and unavailable evidence without changing token
authority, deadlines or failure outcomes. They do not establish a browser root
cause or make raw failure logs safe to publish.

Process termination and diagnostic capture have different lifetimes. The
harness sends `SIGTERM` to the process it launched and joins its exit, allowing
two seconds before escalating to `SIGKILL` and a further two seconds to confirm
exit. Sending a signal is not proof of termination. A failed join remains a
failure even if the page reported success or the local stderr channel closed.

After the join attempt, the harness closes its stderr receiving handle and
allows two seconds to confirm local handle closure. It retains at most 16,384
stderr characters. `standardErrorTruncated` records that the size limit omitted
text; `standardErrorClosedEarly` separately records that capture stopped before
natural end-of-file. Failed runs include both flags in their diagnostics. A
successful run whose capture ended without EOF prints an explicit `NOTE`, but
does not print raw stderr or run access data. Such a run establishes its page
result, process exit and local cleanup, not a complete auxiliary-service log.

This distinction matters because a browser can start an updater or another
auxiliary service that inherits stderr and outlives the disposable browser.
The harness does not wait for or kill those services, change browser update
settings, or infer full process-tree retirement from a stdio event. Browser
fixtures remain responsible for the application and backend cleanup promised
by their assertions before they report success; terminating a browser or
closing a diagnostic stream does not prove device drain.

## Prepare Python integration and its compatibility oracle

Pyodide and native Python serve different purposes. `npm ci` installs the
pinned Pyodide 314.0.6 distribution under `node_modules/pyodide/`, including
its interpreter WebAssembly and Python standard-library archive. Integration
checks serve these local assets; they must not download an interpreter during
a test. The application host supplies Pyodide to Tabgrad, as described in the
[attachment contract](architecture/python-integration.md). No wheel installer,
NumPy package, or official PyTorch runtime is needed for that browser path.

Official PyTorch is a development-only **oracle**: an independently implemented
reference used to establish expected Python values, metadata, and errors.
Install it only when generating or checking compatibility evidence, not for
ordinary repository tooling or direct JavaScript builds. The selected oracle
is PyTorch 2.14.0. Its source tag identifies
`2b3ec34829036a65cd9d1398ea72a0167dc37470`; the selected official wheel reports
build revision `08187d9e0fba026dc8217405802ab5381dc88d90`. The
[dependency record](dependencies.md#python-integration-and-oracle-dependencies)
explains this distinction. Record the actual build revision when collecting
reference results rather than substituting the tag revision.

The committed oracle lock selects CPython 3.11 wheels for macOS 14 or later on
Apple Silicon. It deliberately does not select Linux CUDA packages or claim
to prepare another native platform. This restriction is on reference
generation, not on the browser distribution. Use the prepared `.venv`:

```console
.venv/bin/python -m pip install --only-binary=:all: --require-hashes -r requirements-oracle.lock
```

The command installs the exact PyTorch wheel and its transitive dependencies
into `.venv`; it can update packages there, including `setuptools`. It writes
the ordinary pip cache, performs no source build, and installs no CUDA toolkit.
The selected PyTorch wheel alone is approximately 127 MB compressed; its
installed footprint is larger. Do not confuse this contributor download with
the browser application's download. On another native platform, stop before
installation and establish a reviewed platform-specific oracle resolution.

To update that lock deliberately, resolve `requirements-oracle.in` using pip
23.2.1 in the same prepared CPython 3.11/macOS arm64 environment. The dry run
can download wheels into pip's cache but does not install them. Keep its report
outside version control, review the resolution, and translate it with the
maintained generator:

```console
.venv/bin/python -m pip install --dry-run --ignore-installed --only-binary=:all: --report /tmp/tabgrad-oracle-resolution.json -r requirements-oracle.in
node scripts/write-oracle-lock.mjs /tmp/tabgrad-oracle-resolution.json
```

The generator checks the report's platform, direct requirements, origins, and
SHA-256 digests before replacing `requirements-oracle.lock`. It performs no
network request. The package manager owns dependency resolution; do not edit
the resulting wheel URLs or hashes by hand. Review licenses and run the
affected compatibility checks after a deliberate update.

PyTorch can warn on import that NumPy is unavailable. This environment does
not install NumPy: the oracle uses tensor/list interfaces, not NumPy
interoperation. Preserve that warning in evidence and do not count NumPy-based
checks as covered. Limit native oracle work to one intra-operation and one
inter-operation thread and small CPU tensors; importing a large package is not
permission to run a large benchmark.

## Use the prepared environment

Run repository Python commands with the interpreter in `.venv`. On POSIX
systems, use `.venv/bin/python`; on Windows, use the corresponding interpreter
under `.venv\Scripts`. Calling that interpreter directly does not require
activating the environment first.

Before the first Python command in a task, confirm that the interpreter exists
and can load the required tool. If the environment is missing, uses the wrong
Python version, or lacks a locked dependency, do not fall back to a global
interpreter and do not install or update packages silently. Report the failed
check and the setup command above. Creating or repairing the environment may
download packages and change persistent local state, so perform it only when
that setup is authorized.

## Diagnose GitHub access

GitHub CLI commands that inspect or change remote state require network access
in addition to a stored credential. When an agent needs GitHub, it must run a
bounded read-only request such as `gh api user --jq .login` with the network
access required by its execution environment. Requesting that access does not
authorize a GitHub mutation.

A GitHub command that ran without network access cannot establish whether a
credential is valid. Treat a connection, name-resolution, sandbox, or other
transport failure as an environment failure. Retry only the minimum read-only
request with network access before drawing an authentication conclusion. An
authentication response from GitHub shows a credential problem; a response
that denies a repository, project, or operation while the user identity is
valid shows an authorization or credential-scope problem. Preserve the exact
command, access conditions, exit status, and useful output in the diagnosis.

The in-app browser and GitHub CLI do not establish access for each other. Do
not open a browser or run `gh auth login`, `gh auth refresh`, `gh auth logout`,
or another credential-changing command as an automatic fallback. First
establish the failure with network access, then explain the evidence and obtain
the user's authorization before changing credentials. Never print or persist a
token in repository files, command output, logs, or issue content.

## Prepare and preview the static website

The website is a private build package under `website/`, independent of the
library's compiler, Rust toolchain and package version. Select Node **22.23.4**
from `website/.node-version` and npm **11.1.0** from its manifest; the root
`.node-version` still selects the library toolchain. No Rust or native PyTorch
setup is needed for website work. Disable Astro telemetry and prepare the
locked packages without lifecycle scripts, then explicitly install the diagram
renderer browser:

```console
export ASTRO_TELEMETRY_DISABLED=1
export PUPPETEER_SKIP_DOWNLOAD=true
npm ci --prefix website --ignore-scripts --no-audit --no-fund
npm exec --prefix website -- puppeteer browsers install chrome
```

The last command downloads the Chrome for Testing revision selected by the
locked Puppeteer package into its ordinary cache. `PUPPETEER_CACHE_DIR` may
select an isolated cache. Browser installation is setup, never an implicit
side effect of a check. Linux needs the browser's ordinary shared libraries
and an available Chrome sandbox; do not disable the sandbox to hide a setup
failure. Ubuntu's AppArmor policy can prevent the downloaded Chrome for Testing
from using user namespaces. When Google Chrome is already installed, Chromium
[documents using its existing sandbox helper](https://chromium.googlesource.com/chromium/src/+/main/docs/security/apparmor-userns-restrictions.md)
through `CHROME_DEVEL_SANDBOX=/opt/google/chrome/chrome-sandbox`. The website CI
requires that installed helper to be a regular executable owned by root, rejects
a symbolic link, and sets its documented `4755` mode on the ephemeral Ubuntu
runner. It retains the locked renderer and requires actual browser startup.
It uses Chromium's older SUID sandbox,
which upstream distinguishes from the user-namespace sandbox and describes as
potentially weaker; this is not a claim that the two mechanisms are equivalent.
This does not install a helper, change AppArmor or enable unsandboxed execution.
Other hosts must provide a working sandbox through their separately authorized
setup.
The independently installed Chrome and Firefox used by integration
checks follow the existing `TABGRAD_BROWSER`, `TABGRAD_CHROME` and
`TABGRAD_FIREFOX` selection above.

| Command from the repository root | Purpose |
| --- | --- |
| `npm --prefix website run dev` | Generate admitted content/assets and watch at `http://127.0.0.1:4321/`; tracked Markdown edits and Git index changes refresh documentation |
| `npm --prefix website run check` | Generate content/assets, then check strict TypeScript and Astro templates |
| `npm --prefix website test` | Unit tests of admission, link/heading fidelity, diagrams, messages and actual HTTP serving |
| `npm --prefix website run build` | Generate Markdown/SVG/assets, static HTML and the local Pagefind index into `website/dist/` |
| `npm --prefix website run verify` | Inspect the built HTML links/fragments, SVG, source headings, output boundaries and exact copied runtime bytes |
| `npm --prefix website run preview` | Serve only that output on `http://127.0.0.1:4322/` with the candidate MIME, CSP and cache rules |
| `npm --prefix website run test:browser` | Run the built UI's eight CPU examples and lifecycle/error controls in installed Chrome and Firefox |
| `npm --prefix website run test:gpu` | Explicit physical WebGPU check of the built UI: eight JavaScript/Python programs, public resource feedback, cancellation and recovery; installed nonfallback Chrome by default (`TABGRAD_BROWSER`), secure isolated loopback hosting; unavailable hardware fails |
| `npm --prefix website run test:cdn` | Explicit live-network check of the documented JavaScript and Python HTML/CPU examples against jsDelivr in installed Chrome and Firefox |
| `node website/scripts/browser-check.mjs --serve` | Expose the CPU integration and static layout fixtures on an ephemeral loopback port for interactive browser inspection |

`test:cdn` reads the exact HTML block from the browser package guide and adds
only test reporting after its cleanup. A controlled module that throws on
import checks the same JavaScript source's visible failure message; the unit
control also faults setup, calculation and cleanup and checks original errors.
The Python case reads both named file
fences from the Python host guide and adds a page observer without changing
their application code. It checks two successive successful runs and explicitly
modified worker controls for program errors with partial output, startup errors
and native WebAssembly instantiation failures. The generated examples are `website/.generated/cdn-example.html` and
`website/.generated/python-cdn-example/`; observations are saved in
`website/.generated/cdn-check.json`. Only the test HTML and Python application
worker are local; runtime and interpreter assets use the selected versioned
CDN packages. This opt-in check needs public network access and is separate
from the ordinary website checks, which retain same-origin assets. It qualifies
the observed CPU examples, not CDN availability, all browsers or GPU delivery.

Documentation is generated from exact released Git objects selected by
`website/release-catalogue.json`. Run `npm --prefix website run prepare:docs`
explicitly before the first build or after adding a source admission. It fetches
only missing exact commits; rendering performs no network acquisition and never
executes historical scripts or dependencies. Release completion supplies the
selected package baseline while the clean reviewed checkout supplies the renderer.
The catalogue's single `candidate` entry is validation-only before completion;
when preparing the next version, pin its predecessor to that completed release's
public commit. Candidate preview output cannot be published.

Release support records own structured presentation and documentation-impact
metadata. An unchanged page needs no artificial edit. Historical editorial fixes
belong in a tracked `website/content/corrections/VERSION.json` record, bound to
the baseline revision, raw document digest and unique textual replacements.
They do not change the package or baseline. Add new records to Git's index before
previewing; untracked notes are excluded. Generated frontmatter, HTML and adapted
links are not another editable documentation tree. The
[website contract](architecture/static-website.md#version-documentation-by-released-behavior)
owns admission, stable aliases, search, corrections and archive retention.

Astro's development server is for authoring; search is available in the full
build/preview. Rebuild the static preview after edits. The production build
refreshes Astro's rendered-content cache so theme/code-renderer changes cannot
retain obsolete stylesheet URLs; the separate diagram cache is reused.
A local preview with
uncommitted inputs identifies itself as such; a clean build links source to its
exact Git revision. The package version executed by the playground remains
separately pinned. Without `TABGRAD_SITE_URL`, no public origin is inferred and
sitemap generation is skipped with an explicit warning. Supply an HTTPS origin
without credentials, path, query or fragment to generate canonical/share URLs
and the sitemap. `TABGRAD_SITE_URL=https://example.invalid npm --prefix website run build`
qualifies that path locally with a reserved test address; `npm --prefix website run verify`
checks the resulting routes, images and sitemap against the recorded build input.
Set the same input during verification to also require that build origin. CI
does this with the reserved test address; local mode without an origin remains
available. The static robots file announces a sitemap only when that origin is
supplied, and Blog structured data uses the same validated article metadata.
Keep real deployment inputs outside maintained files. The post-build share-card
renderer uses the already prepared Chrome, self-hosted font and shared design
sources; it does not download a browser or call an external image service.
A deployment must qualify its
origin, headers, rollback and asset retention separately; these commands neither
configure a host nor publish anything.

For native hosting preparation, use the separately locked tools and local
commands in [website publication](website-publication.md). That procedure also
owns real-origin admission, protected activation and recovery; previewing does
not authorize those external actions.

`check` covers `.astro` templates and maintained TypeScript under `website/src/`.
It does not statically check the `.mjs` build/test tools, browser fixture or
JavaScript worker. Those boundaries have documented inputs and focused tests;
the `.mjs` hosting scripts likewise have source contracts and native/unit checks,
not a claim of coverage by Astro's TypeScript checker.
the browser check exercises the actual emitted UI/worker and published artifacts.
The root runtime checks do not discover or certify this separate package.

## Configured commands

The repository provides these commands:

For a small Python/direct-JavaScript resource comparison, use
`npm run measure:python` with the separately built baseline configured in
[Python tensor boundary measurements](reference/python-boundary-measurements.md).
It uses the prepared dependencies and local browsers, not an installation or
a load test. Its raw reports remain ignored local output.

Python checks use `.venv/bin/python` explicitly on POSIX. On Windows use the
corresponding `.venv\Scripts` interpreter. CI creates the same isolated
environment with the selected interpreter before installing locked tools;
checks do not depend on shell activation or an unprepared global interpreter.

| Purpose | Command | Requirements |
| --- | --- | --- |
| Acquire exact historical documentation objects | `npm --prefix website run prepare:docs` | Prepared website Node/Git, tracked catalogue and optional admitted completion; explicit read-only source fetch, no historical code execution |
| Check versioned documentation in browsers | `npm --prefix website run test:docs` | Prepared Chrome/Firefox, built output; desktop/mobile navigation, selected-version search and archive checks, no publication |
| Select, receive or compose ordinary release inputs | `node scripts/prepare-release.mjs select ROOT`, `node scripts/prepare-release.mjs activate ROOT`, `node scripts/prepare-release.mjs compose ROOT` | Existing qualified controller profile, explicit admitted environment and originals; tag activation preserves the approved plan; no installation or publication |
| Format the approved annotated-tag message | `node scripts/tag-delivery.mjs message READY_DIRECTORY ARTIFACT_METADATA_JSON NEW_TAG_MESSAGE_JSON` | Retained inspected readiness and metadata; writes a new message only, no tag or service write |
| Request and coordinate tag delivery | `node scripts/tag-delivery.mjs request`, `node scripts/tag-delivery.mjs select ROOT`, `node scripts/tag-delivery.mjs dispatch ROOT` | Exact provider-bound contexts, enabled enrolled profile and separate operational authority; select is read-only, dispatch retains one intent/result and never retries unknown outcomes |
| Acquire a completed release for the website | `node scripts/release-website.mjs COMPLETION_JSON NEW_OUTPUT_DIRECTORY` | Explicit completion artifact/hash/provider inputs, root Node22.12.0 and npm11.1.0; verifies completed immutable release and exact isolated registry installation, no publish; website build uses its own profile afterward |

| Install locked development dependencies | `python -m pip install --only-binary=:all: --require-hashes -r requirements-dev.lock` | An active Python 3.11 virtual environment; writes only to that environment and the package manager's ordinary cache |
| Prepare isolated Python tooling in a clean CI checkout | `python -m venv .venv && .venv/bin/python -m pip install --only-binary=:all: --require-hashes -r requirements-dev.lock` | Selected Python 3.11 interpreter and a fresh checkout; creates `.venv` and downloads locked packages; setup only |
| Activate selected release transport | `node scripts/prepare-release.mjs activate "$RUNNER_TEMP/tabgrad-publication"` | Same qualified controller and selected originals; tag mode preserves approved input bytes and derives actual execution |
| Request tag delivery | `node scripts/tag-delivery.mjs request` | Read-only first-attempt tag workflow; no publication credential |
| Select approved tag readiness | `node scripts/tag-delivery.mjs select "$RUNNER_TEMP/tabgrad-tag-delivery"` | Qualified main controller and enrolled provider inputs; no service write |
| Dispatch approved tag delivery | `node scripts/tag-delivery.mjs dispatch "$RUNNER_TEMP/tabgrad-tag-delivery"` | Same original readiness; one intent/dispatch with unknown preserved, separate operational authority |
| Check native candidate marker output | `test -n "$CANDIDATE_SHA"` | Successful preparation role's bound hash, recorded in its native step name |
| Check native readiness selection output | `test -n "$READINESS_SHA"` | Selected provider-bound readiness; successful native step conservatively consumes that selection |
| Check native dispatch output | `test -n "$RELEASE_RUN"` | Actual successful dispatch response run ID; a missing response never invents an ID |
| Check native completion output | `test -n "$COMPLETION_SHA"` | Successful GitHub completion descriptor hash, recorded before website admission |
| Format maintained Python files | `.venv/bin/python -m ruff format scripts tests python` | The prepared repository tooling environment; rewrites files in place |
| Check maintained Python formatting | `.venv/bin/python -m ruff format --check scripts tests python` | The prepared repository tooling environment; read-only |
| Lint maintained Python files | `.venv/bin/python -m ruff check scripts tests python` | The prepared repository tooling environment; read-only |
| Check maintained Python types | `npm run check:python` | Prepared Node/npm environment and `.venv`; validates the isolated Python 3.11/PyYAML environment, exposes installed Pyodide type sources, then runs locked Pyright with `pyrightconfig.json`; does not execute browser Python modules or install packages |
| Verify tensor dtype registrations | `npm run build:javascript && node scripts/check-dtype-registrations.mjs` | Prepared Node/npm and TypeScript. Emits the JavaScript modules and compares canonical dtype names and the documented CPU and WebGPU arithmetic coverage. No Wasm build or browser is needed. |
| Expose installed Pyodide type sources | `.venv/bin/python -I scripts/prepare_pyodide_types.py` | Reads the locked Pyodide standard-library archive and writes only its upstream Python modules under ignored `node_modules/pyodide/python-types/`; no download, installation or import of browser modules; included in `check:python` |
| Validate repository policies and structure | `.venv/bin/python scripts/check_repository.py` | The prepared repository tooling environment |
| Prepare an inspected browser package candidate | `npm run package` | Clean identified source; prepared pinned Node/npm/TypeScript/Rust environment; rebuilds, stages selected files, writes an offline tarball and `candidate.json`; no install, lifecycle scripts, registry publication or account access |
| Qualify an external browser package | `npm run test:package:browser` | Prepared pinned Node/npm/TypeScript/Pyodide and Chrome/Firefox (or `TABGRAD_BROWSER`); paired `--tarball archive.tgz --expected candidate.json` consumes admitted retained bytes, or `--registry-plan private.json --expected candidate.json` qualifies explicitly authorized anonymous registry resolution/cached installation; both omit a build or checkout dist; no inputs requires clean identified source and full build setup to prepare a disposable candidate; scripts disabled, installed and relocated inventories verified, packaged README example and Python CPU/hosting rejection profiles executed; selected browser CI also runs the source route |
| Qualify managed GPU use of an external package | `npm run test:package:webgpu` | Same input choices, plus a real nonfallback WebGPU browser (Chrome by default); effective secure isolation, application-owned interpreter/physical workers, no JSPI; checks result/gradient, shared runtime identity, drain and cross-origin worker rejection; local hardware qualification, no interpreter download; registry input requires its separate read authority |
| Test the repository validator | `.venv/bin/python scripts/run_tests.py` | The prepared repository tooling environment |
| Select CI execution applicability | `node scripts/validation-scope.mjs` | Prepared Node.js and Git; reads `TABGRAD_VALIDATION_EVENT`, `TABGRAD_VALIDATION_BASE` and `TABGRAD_VALIDATION_HEAD`; compares the checked-out candidate for PRs, otherwise selects full coverage; prints categorical JSON and appends flags to `GITHUB_OUTPUT` only when set; no build or installation |
| Test CI applicability independently | `node --test --test-concurrency=2 js-tests/unit/tooling/validation-scope.test.mjs` | Prepared Node.js and Git; disposable local Git trees, no distribution or browser; always-on consistency evidence |
| Inspect release-record input | `node scripts/release-record.mjs inspect --input public-input.json` | Prepared Node; checks the exact canonical input and prints its identity, without authority or Git writes; see the [release record reference](reference/release-record.md) |
| Prepare or apply explicit release-record recovery | `node scripts/release-record-recovery.mjs prepare --profile PRIVATE_PROFILE --profile-sha256 PROFILE_SHA256 --config PRIVATE_CONFIG --decision DECISION --decision-sha256 DECISION_SHA256 --qualification PRIVATE_QUALIFICATION --output NEW_PRIVATE_PREPARATION` | Prepared admitted Node/Git, qualified writer/helper, separately admitted private profile/qualification and actual authenticated GitHub GETs; `apply` additionally requires the exact current maintainer comment. May append a versioned handoff only under separate operational authorization; no publication, settings or credential changes. See [fields, application and failures](reference/release-record.md#apply-an-explicit-administrative-recovery). Never run as a routine test |
| Test release-record recovery | `node --test --test-concurrency=2 js-tests/unit/tooling/release-record-recovery*.test.mjs` | Prepared Node/Git; owned local repositories and controlled GitHub transport responses, exact legacy→handoff→future publisher behavior, attribution/expiry/uncertain-readback failures. No credentials or real service mutation; included by full Node discovery; MJS tooling is dynamically tested, outside runtime TypeScript checking |
| Read or append an enrolled release record | `node scripts/release-record.mjs read --config private-config.json --expected-head KNOWN_HEAD` or the documented `enroll`/`append` forms | Prepared Node/Git; separately authorized private location, enrolled root/writer, exact head, inspected public input and retained originals; file transport or explicit HTTPS `GIT_ASKPASS` with optional `GITHUB_TOKEN`, no ambient credential selection; explicit ref writes and owned temporary cleanup; no npm/release client, signing, settings or publication admission |
| Test the local release-record protocol | `node --test --test-concurrency=2 js-tests/unit/tooling/release-record.test.mjs` | Prepared Node/Git; owned temporary local repositories, synthetic evidence and actual writes/failures, no service credentials or protection qualification; also discovered by the full Node suite |
| Verify retained producer proofs | `node scripts/package-provenance.mjs private-plan.json archive.tgz candidate.json static-dist archive-proof.json inventory-proof.json trusted-root.jsonl admitted-ci.json` | Prepared Node and separately prepared identified gh 2.102.0; explicit admitted plan, original bytes, offline roots and trusted CI corroboration; no credential/remote fallback, signing, consumer execution or release admission; see the [producer-proof reference](reference/package-provenance.md) |
| Test hosted producer composition locally | `node --test js-tests/unit/distribution/producer-trial.test.mjs` | Prepared Node/npm; synthetic packets, injected service responses and a controlled client adapter, no service access or signatures; also included in the full Node suite |
| Admit exact trial context before CI checkout | `test "$TABGRAD_TRIAL_ENABLED" = true && test "$TABGRAD_TRIAL_CONFIRMATION" = producer-trial && test "$GITHUB_EVENT_NAME" = workflow_dispatch && test "$GITHUB_REF" = refs/heads/main && test "$GITHUB_RUN_ATTEMPT" = 1 && test "$TABGRAD_TRIAL_SOURCE" = "$GITHUB_SHA"` | Separately authorized hosted trial; exact shell admission before executing checkout source; not an authorization or effective-protection proof |
| Select ordinary release inputs | `node scripts/prepare-release.mjs select "$RUNNER_TEMP/tabgrad-publication"` | Enabled, separately authorized CI context and independently enrolled profile; read-only exact-source/producer/history selection, no signing or publication |
| Compose exact release inputs | `node scripts/prepare-release.mjs compose "$RUNNER_TEMP/tabgrad-publication"` | Same context, original downloaded artifacts, attributed physical report and complete current history; generates the unapproved public plan/execution packet, never secrets |
| Collect physical archive qualification | `node scripts/release-qualification.mjs collect DATA_DIRECTORY NEW_OUTPUT_DIRECTORY` | Prepared physical-GPU machine and identified producer packet; no publishing identity reaches the consumer; inspect outgoing report |
| Collect physical registry qualification | `node scripts/release-qualification.mjs collect-registry ROOT NEW_OUTPUT_DIRECTORY` | After npm, identified admission and candidate; separate real registry installation, no publication |
| Transfer an inspected physical report | `node scripts/release-qualification.mjs publish OUTPUT_DIRECTORY ISSUE_NUMBER` | Explicit admitted GitHub issue-writing identity and inspected public report; one claim/POST, unknown is not retried |
| Prepare and qualify one hosted candidate | `node scripts/producer-trial.mjs prepare "$RUNNER_TEMP/tabgrad-producer-data" "$RUNNER_TEMP/tabgrad-producer-client"` | Separately authorized trial, exact admitted context, clean source and prepared build/browser dependencies; produces once and qualifies retained bytes; no signature or publication |
| Summarize the frozen handoff | `node scripts/producer-trial.mjs announce "$RUNNER_TEMP/tabgrad-producer-data"` | Same context, explicit read-only `GH_TOKEN` and this run's artifact ID/digest; checks actual metadata and appends hashes to the job summary for separate approval |
| Admit exact signing subjects | `node scripts/producer-trial.mjs subjects "$RUNNER_TEMP/tabgrad-producer-data"` | Same admitted context and explicit read token/metadata, retained candidate and qualification; emits subjects through `GITHUB_OUTPUT`, never signs |
| Recheck current trial authority | `node scripts/producer-trial.mjs admit` | Exact admitted context with unexpired deadline; no service request or mutation |
| Conserve original proof bytes | `node scripts/producer-trial.mjs retain "$ARCHIVE_PROOF" "$INVENTORY_PROOF" "$RUNNER_TEMP/tabgrad-producer-proofs"` | Existing action output paths, exact context and fresh owned output; preserves partial progress even after deadline, rejects missing/failed completeness; no signature retry |
| Prepare the optional fixed Linux verification client | `.venv/bin/python scripts/prepare_provenance_client.py "$RUNNER_TEMP/tabgrad-producer-client"` | Separate setup authority, prepared Python tooling, Linux x86-64 and new output; downloads only the fixed official gh archive, verifies exact compressed size/SHA-256 before selecting one regular executable; no global installation or authentication |
| Prepare the separate optional publishing clients | `.venv/bin/python scripts/prepare_publication_client.py NEW_OUTPUT_DIRECTORY` | Explicit isolated setup in the prepared Python environment on macOS arm64 or Linux x86-64; selects Node22.23.3 and npm12.2.0 from their fixed official archives with pinned integrity, copies into a new owned directory and records its complete client identity. No global tool change, authentication, package execution or publication; preparation does not qualify the client or enroll trust |
| Corroborate and verify the hosted trial | `node scripts/producer-trial.mjs verify "$RUNNER_TEMP/tabgrad-producer-data" "$RUNNER_TEMP/tabgrad-producer-proofs" "$RUNNER_TEMP/tabgrad-producer-client" "$RUNNER_TEMP/tabgrad-producer-verification"` | Authorized trial, exact expected source/run/artifact identities, explicit read-only `GH_TOKEN`, prepared identified client and independently admitted root hash; observes GitHub, acquires matching root bytes, then verifies original bundles offline; retains diagnostic originals, no signing or release admission; see the [trial reference](reference/producer-trial.md) |
| Qualify the actual provenance client offline | `node scripts/qualify-provenance-client.mjs /absolute/path/to/gh ADMITTED_BINARY_SHA256 prepared-fixture-directory` | Prepared identified gh 2.102.0 and the exact externally prepared public fixtures in the reference; no install/download/authentication; specialized client evidence, separate from default synthetic policy/adapter tests and live generator qualification |
| Record runtime CI applicability | `node scripts/validation-scope.mjs --report runtime` | Prepared Node.js; requires a validated `true` or `false` in `TABGRAD_VALIDATION_RUNTIME`; reports required/not-applicable, not test success |
| Record browser CI applicability | `node scripts/validation-scope.mjs --report browser` | Prepared Node.js; requires a validated `true` or `false` in `TABGRAD_VALIDATION_BROWSER`; reports required/not-applicable, not test success |
| Generate bounded native tensor expectations | `.venv/bin/python scripts/generate_tensor_oracle.py` | Authorized, prepared PyTorch oracle; writes the registered JSON fixture, with one intra-operation and one inter-operation thread |
| Generate binary16 construction and pointwise expectations | `.venv/bin/python scripts/generate_float16_oracle.py` | Prepared pinned PyTorch oracle; writes `js-tests/fixtures/float16-oracle.json`, compares stored half operations and original-precision conversion, with one intra-operation and one inter-operation thread |
| Check binary16 oracle reproducibility | `.venv/bin/python scripts/generate_float16_oracle.py --check` | Same pinned native oracle; compares exact fixture bytes without rewriting them |
| Verify native tensor fixture freshness | `.venv/bin/python scripts/generate_tensor_oracle.py --check` | The same prepared native oracle; compares exact fixture bytes without rewriting or installing anything |
| Inspect fixed-owner CPU SGD resources | `node scripts/measure-sgd.mjs` after `npm run build` | Prepared Node/Pyodide; scalar/SIMD and managed Python lifecycle checkpoints; [method and timing limits](reference/sgd.md#inspect-fixed-owner-resources); ignored `test-results/sgd-resources.json`, separate logical/Wasm/host fields |
| Install the pinned Rust toolchain | `rustup toolchain install 1.98.1 --profile minimal --component rustfmt --component clippy --target wasm32-unknown-unknown` | Network access and authorized writes to the configured rustup directories; does not modify the repository |
| Install the pinned Rust build toolchain | `rustup toolchain install 1.98.1 --profile minimal --target wasm32-unknown-unknown` | Network access and authorized writes to the configured rustup directories; omits check-only components for isolated build-and-browser jobs |
| Select the pinned npm release | `npm install --global npm@11.1.0 --ignore-scripts --no-audit --no-fund` | Node.js 22.12.0, network access, and authorized writes to that Node.js installation plus npm's cache; does not modify the repository |
| Install locked JavaScript development dependencies | `npm ci --ignore-scripts --no-audit --no-fund` | Node.js 22.12.0 and npm 11.1.0; downloads TypeScript, Pyodide, Pyright and locked transitives, and recreates `node_modules/` from `package-lock.json` |
| Install the compatibility oracle | `.venv/bin/python -m pip install --only-binary=:all: --require-hashes -r requirements-oracle.lock` | Prepared CPython 3.11 environment on macOS 14+ arm64; downloads exact wheels and writes `.venv` plus pip cache; development only |
| Resolve an authorized oracle update | `.venv/bin/python -m pip install --dry-run --ignore-installed --only-binary=:all: --report /tmp/tabgrad-oracle-resolution.json -r requirements-oracle.in` | pip 23.2.1 in the prepared oracle environment; registry access, wheel downloads/cache and a disposable report; no installation |
| Generate the oracle lock from a reviewed pip report | `node scripts/write-oracle-lock.mjs /tmp/tabgrad-oracle-resolution.json` | Node.js 22.12.0; reads the report and direct requirements, rewrites only `requirements-oracle.lock`; no network |
| Build the browser distribution | `npm run build` | Prepared Node.js and Rust environments; rewrites ignored `dist/` and updates Cargo's ignored `target/` cache |
| Copy and hash maintained Python assets | `node scripts/build-python.mjs` | Prepared Node.js environment; writes `dist/python/`; included in `npm run build` |
| Check TypeScript and Rust | `npm run check` | Prepared Node.js and Rust environments; reads TypeScript source and runs Rustfmt plus Clippy for scalar and SIMD targets |
| Run JavaScript and browser tests | `npm test` | Prepared build environment, Chrome, Firefox, permission to launch headless processes, and a free loopback port; rebuilds `dist/`, uses disposable browser profiles, and runs one browser at a time |
| Build and run Node.js tests | `npm run test:node` | Prepared Node.js and Rust environments; rebuilds `dist/` and runs the JavaScript integration and raw-ABI suite without launching a browser |
| Run JavaScript integration tests only | `npm run test:unit` | An existing `dist/` build and permission to listen on a loopback port; does not rebuild source |
| Run real-browser integration tests only | `npm run test:browser` | An existing `dist/` build, Chrome, Firefox, and a loopback port; launches one headless browser at a time. Each Python CPU worker profile runs three sessions covering protocol and numerics, gradients and backward cleanup, and the SGD lifecycle. Each session has a 30-second application deadline |
| Qualify direct JavaScript WebGPU execution | `npm run test:webgpu` | An existing `dist/` build, installed Chrome with an available WebGPU adapter, process-launch permission and a loopback port; `TABGRAD_BROWSER` can select another installed browser; unavailable GPU is a failure, not a silent skip |
| Build and qualify WebGPU from source | `npm run test:webgpu:from-source` | Prepared build environment plus the WebGPU qualification requirements above; rebuilds `dist/` before testing |
| Qualify managed Python WebGPU | `npm run test:python:webgpu` | Matching `dist/` and pinned Pyodide assets, an installed real-WebGPU browser, and process and loopback permissions. Isolated sessions cover ordinary observation without JSPI, numerical transport, attachment and revocation. Mixed-type comparisons run in sequential batches of up to 128 cases, with a 30-second application deadline per session |
| Build and qualify managed Python WebGPU from source | `npm run test:python:webgpu:from-source` | Prepared build environment plus managed GPU qualification requirements; rebuilds all matching artifacts before testing |
| Build and test one or both browsers from source | `npm run test:browser:from-source` | Prepared build environment, installed browsers, and a loopback port; rebuilds `dist/`, then honors `TABGRAD_BROWSER` or tests Chrome followed by Firefox when it is unset |
| Measure bounded runtime and artifact costs | `npm run measure` | Prepared build and browser environments; rebuilds `dist/` and writes an ignored report under `test-results/` |
| Calibrate or measure GPU resource growth | `npm run measure:webgpu -- pilot` or `npm run measure:webgpu -- measure` | A freshly built `dist/`, real WebGPU browser and loopback permission; the [measurement reference](reference/webgpu-measurements.md) defines adequacy, raw reports and resource caps |
| Calibrate or compare managed Python and direct GPU boundaries | `npm run measure:python:webgpu -- pilot`, `measure` or `diagnose` | Fresh matching distribution and local Pyodide, one real-WebGPU browser and isolated loopback hosting; the [specific measurement reference](reference/python-webgpu-measurements.md) separates the adequacy gate, uninstrumented matrix and inclusive diagnostic, with counters and safety caps |
| Compare Python and direct JavaScript boundary costs | `npm run measure:python` | Prepared build and browser environments plus an isolated baseline distribution; rebuilds current `dist/` and writes timestamped ignored reports under `test-results/`; workloads, baseline variables and limits are defined in [the command reference](reference/python-boundary-measurements.md) |
| Remove the browser distribution | `npm run clean` | Deletes only the ignored `dist/` directory |
| Update the JavaScript lock after an authorized dependency change | `npm install --package-lock-only --ignore-scripts --no-audit --no-fund` | Node.js 22.12.0, npm 11.1.0, and registry access; rewrites only `package-lock.json` plus npm cache state |
| Update the Rust lock after an authorized dependency change | `cargo generate-lockfile` | Rust and Cargo 1.98.1 plus registry access if a dependency is introduced; rewrites `Cargo.lock` |
| Format maintained Rust files | `cargo fmt --all` | Rustfmt from toolchain 1.98.1; rewrites maintained Rust source |
| Prepare the publication proof verifier | `.venv/bin/python scripts/prepare_provenance_client.py "$RUNNER_TEMP/tabgrad-provenance-client"` | Explicit isolated setup; same hash-pinned optional gh client as the producer, outside build/consumer inputs. |
| Prepare isolated publication tools or genuine fixtures | `.venv/bin/python scripts/prepare_publication_client.py "$RUNNER_TEMP/tabgrad-publication-client"` | Separate setup authority; exact hash-pinned official originals and owned new directory; no execution, account or publication. Fixtures use public reads only. |
| Prepare isolated publication tools or genuine fixtures | `.venv/bin/python scripts/prepare_publication_client.py --fixtures "$RUNNER_TEMP/tabgrad-publication-fixtures"` | Separate setup authority; exact hash-pinned official originals and owned new directory; no execution, account or publication. Fixtures use public reads only. |
| Qualify actual publication clients | `node scripts/qualify-publication-client.mjs "$RUNNER_TEMP/tabgrad-publication-client" "$TABGRAD_CLIENT_SHA256" "$RUNNER_TEMP/tabgrad-publication-fixtures"` | Identified prepared client and genuine pinned public originals; local disposable endpoints and fake credentials, plus explicit public TUF reads. No real provider identity, npm publication or signatures. |
| Run the separately admitted publication role | `node scripts/release-publication.mjs admit "$RUNNER_TEMP/tabgrad-publication"` | Reviewed source, explicit closed plan and enrolled private policy; protected approval and current API observations; permissions separated by role. No ordinary test or implicit publication authority; see [the procedure](reference/release-publication.md). |
| Run the separately admitted publication role | `node scripts/release-publication.mjs bootstrap "$RUNNER_TEMP/tabgrad-publication"` | Reviewed source, explicit closed plan and enrolled private policy; protected approval and current API observations; permissions separated by role. No ordinary test or implicit publication authority; see [the procedure](reference/release-publication.md). |
| Run the separately admitted publication role | `node scripts/release-publication.mjs complete "$RUNNER_TEMP/tabgrad-publication"` | Reviewed source, explicit closed plan and enrolled private policy; protected approval and current API observations; permissions separated by role. No ordinary test or implicit publication authority; see [the procedure](reference/release-publication.md). |
| Run the separately admitted publication role | `node scripts/release-publication.mjs consume "$RUNNER_TEMP/tabgrad-publication"` | Reviewed source, explicit closed plan and enrolled private policy; protected approval and current API observations; permissions separated by role. No ordinary test or implicit publication authority; see [the procedure](reference/release-publication.md). |
| Run the separately admitted publication role | `node scripts/release-publication.mjs npm "$RUNNER_TEMP/tabgrad-publication"` | Reviewed source, explicit closed plan and enrolled private policy; protected approval and current API observations; permissions separated by role. No ordinary test or implicit publication authority; see [the procedure](reference/release-publication.md). |
| Run the separately admitted publication role | `node scripts/release-publication.mjs observe "$RUNNER_TEMP/tabgrad-publication"` | Reviewed source, explicit closed plan and enrolled private policy; protected approval and current API observations; permissions separated by role. No ordinary test or implicit publication authority; see [the procedure](reference/release-publication.md). |
| Run the separately admitted publication role | `node scripts/release-publication.mjs precheck "$RUNNER_TEMP/tabgrad-publication"` | Reviewed source, explicit closed plan and enrolled private policy; protected approval and current API observations; permissions separated by role. No ordinary test or implicit publication authority; see [the procedure](reference/release-publication.md). |
| Prepare the admitted npm client | `node scripts/release-publication.mjs npm-prepare "$RUNNER_TEMP/tabgrad-publication"` | Qualified isolated client and original admitted inputs; registry reads and readiness before waiting, no publication. |
| Select prepared readiness | `node scripts/release-publication.mjs select-ready "$RUNNER_TEMP/tabgrad-publication"` | Exact run/attempt/job/step and artifact metadata; no candidate execution or npm identity. |
| Observe and permit the prepared call | `node scripts/release-publication.mjs permit "$RUNNER_TEMP/tabgrad-publication"` | Qualified GitHub writer view, transferred readiness, current authority/intent/destinations; bound permission only, no npm identity. |
| Select the completed observer permission | `node scripts/release-publication.mjs select-permission "$RUNNER_TEMP/tabgrad-publication"` | Prepared client waits for authenticated observer emission; separately verified transfer follows, no publication. |
| Relay live human readiness | `node scripts/release-publication.mjs bootstrap-ready "$RUNNER_TEMP/tabgrad-publication"` | Admitted maintainer's exact current-session readiness comment and admission; no npm identity or candidate execution. |
| Prepare initial history data offline | `node scripts/release-history.mjs prepare ABSOLUTE_ORIGINALS SOURCE_REVISION EXPIRES_AT ABSOLUTE_NEW_OUTPUT` | Prepared repository Node; reads only selected hash-named originals and writes a new owned packet/dispatch directory. Complete request must fit the platform input budget; no network, credentials, enrollment or publication. Inspect each original for its eventual readers under [the procedure](reference/release-publication.md#prepare-the-initial-history-handoff). |
| Admit initial history context before checkout | `test "$TABGRAD_HISTORY_ENABLED" = true && test "$TABGRAD_HISTORY_CONFIRMATION" = release-history && test "$GITHUB_EVENT_NAME" = workflow_dispatch && test "$GITHUB_REF" = refs/heads/main && test "$GITHUB_RUN_ATTEMPT" = 1 && test "$TABGRAD_HISTORY_SOURCE" = "$GITHUB_SHA"` | Separately authorized manual data transfer only; exact shell context before checkout, no signing/npm/write identity or implicit service authority. |
| Materialize inspected initial originals | `node scripts/release-history.mjs materialize "$RUNNER_TEMP/tabgrad-initial-history"` | Same exact admitted CI context and unexpired deadline; validates complete inputs/digest/canonical data before creating its new owned directory, never executes data. Failed writes clean only owned output; uncertain cleanup remains explicit. |
| Observe the initial artifact handoff | `node scripts/release-history.mjs observe` | Same original source/run/attempt, explicit read-only GH_TOKEN and upload ID/digest; API read checks actual artifact metadata and reports its six policy fields. Late observation does not authorize another transfer. |
| Test initial history transport locally | `node --test js-tests/unit/tooling/release-history.test.mjs` | Prepared Node; synthetic originals, actual disposable filesystem/CLI, controlled I/O failures and injected API metadata. No service, credentials, enrollment, signature or publication; included in the full Node suite. |

Ruff reads `ruff.toml`. The formatter and linter cover the maintained Python
files under `scripts/`, `tests/` and `python/`. The formatting command is the only command
in this group that rewrites source; verification and continuous integration use
the read-only check commands. Ruff's annotation rules check function signature
coverage; they do not check that annotations agree with the implementation.

Pyright runs on Node.js and analyzes Python statically. It is installed through
the npm lockfile, not pip, and is not part of the browser distribution.
`pyrightconfig.json` selects strict checking for maintained Python under
`scripts/`, `tests/` and `python/`, including the private bridge declaration.
Repository tools and their tests target Python 3.11 in the prepared `.venv`;
the compatibility source targets Python 3.14, as embedded by the selected
Pyodide build (CPython 3.14.2). The latter is a static-analysis target, not a
requirement to install a second native interpreter. Browser integration tests
execute that source inside the real pinned Pyodide interpreter.

Pyright's bundled declarations cover the standard library and PyYAML. For
Pyodide, the check exposes the already-installed upstream typed modules from
`python_stdlib.zip` using `scripts/prepare_pyodide_types.py`. Only `pyodide/`
and `_pyodide/` are copied into the dependency's ignored `python-types/`
directory; the native tooling never imports those browser modules. This keeps
the checker aligned with the selected upstream version without maintaining a
second imitation of its API. `npm ci` recreates the dependency directory on a
version change. A missing archive fails the command, without downloading one.

The private `_tabgrad_runtime_bridge.pyi` instead describes a module that
Tabgrad itself registers from JavaScript. It is not an upstream replacement
or executable Python. Its `session` is opaque where installation only retains
its identity; code that calls bridge operations must describe and verify those
consumed contracts. The import has one scoped `reportMissingModuleSource`
exception because JavaScript provides the implementation, not a `.py` file.
No missing-import or unknown-type diagnostic is disabled globally. Real
installation tests establish that the registered module exists and retains
the correct session across close and reattachment.

Upstream typing changes are reviewed with their respective locked packages.
The command's small launcher first probes the prepared interpreter in isolated
mode and checks that it can import PyYAML, then prepares the local Pyodide type
sources before invoking Pyright. Pyright alone can report success even
when its configured virtual environment is absent; the launcher turns missing
or incompatible setup into a nonzero exit without falling back or installing.
For an editor, select this same project configuration and interpreter; an
editor-only result does not replace `npm run check:python` in CI.

The repository-consistency job runs Pyright beside Ruff and the tooling suite.
`npm run check` remains the TypeScript/Rust entry point; it does not replace
the Python checks. Embedded Python fixture strings are exercised by their
own tests rather than analyzed as independent source files. Maintained `.mjs`
scripts and embedded browser JavaScript are exercised by the corresponding
Node/browser suites, not by `tsconfig.json`. These are command-coverage facts,
not a claim that passing one language's checker validates another boundary.

TypeScript reads `tsconfig.json`. Cargo reads `Cargo.toml`, `Cargo.lock`, and
`rust-toolchain.toml`. `npm run check` does not rewrite maintained source;
developers may run `cargo fmt --all` explicitly when they intend to format Rust
source. The browser Wasm build explicitly selects the checkout's `target/`
directory for both Cargo output and the module copied into `dist/wasm/`.
`CARGO_TARGET_DIR`, `CARGO_BUILD_TARGET_DIR` and Cargo's `build.target-dir`
configuration therefore do not redirect this build; direct Cargo commands
still follow their own configuration. Scalar and SIMD modules are copied
immediately after their respective successful compilations.

`npm test` builds the exact ignored distribution once, runs the Node.js
suite, and then tests that same distribution in both real browsers. The
from-source commands intentionally rebuild so isolated continuous-integration
jobs do not depend on an artifact produced elsewhere. No test installs or
updates a dependency.

`test:webgpu` is an additional real-device qualification command, not an
implicit part of the CPU/Pyodide browser matrix. That matrix does not guarantee
a usable hardware adapter. GPU changes need an explicit successful WebGPU
run with its browser, operating system, adapter, features, limits and fallback
status recorded. Node lifecycle doubles exercise controlled failures but do
not replace this physical qualification.

`test:python:webgpu` separately qualifies the interpreter-worker connection.
It uses the same installed real-WebGPU browser selection as `test:webgpu`,
serves locked local Pyodide under effective cross-origin isolation, and removes
JSPI capabilities before loading it. Profiles run one at a time: ordinary
Python output and the numerical corpus, revocation while a real producer
acknowledgement is held by a test-only gate, and rejected attachment placement
or retired connections. Additional profiles cover deliberate device destruction,
worker failure and host-reported interpreter termination. The gate follows
actual queue completion and delays acknowledgement, not real GPU arithmetic.
The tests distinguish wakeup, joined cleanup and unknown physical completion.
Small correctness cases and the bounded 65,536-element
repetition check establish contracts, not quantitative speed, heap or VRAM
growth. No interpreter, package or browser is downloaded by this command.

The direct JavaScript and managed Python runtime suites run independent
fixture groups in separate browser sessions with a 30-second application
deadline per session. The runner validates the requested group in each
result. Each SGD cohort keeps its optimizer, aliases and checkpoints in one
session. The Python repeated-observation check keeps all reads in one
managed entry, and dropped-effect checks retain their original following
cleanup entry in the same interpreter.

Delete `node_modules/`, `target/`, `dist/`, or `test-results/` only when their
corresponding disposable local state must be rebuilt. Each path is ignored.
Do not use a broad recursive deletion against the repository root. The
`npm run clean` command is the safe registered cleanup for the distribution;
package-manager caches and installed toolchains are shared user resources and
are not removed by repository commands.

Every configured command must appear in this registry. Add or change an entry
in the same repository change as its executable configuration and local
verification evidence.


The direct and managed Python GPU commands also exercise checked dispatch
grids and retained receiving windows. Their bounded large profiles validate
complete 4,194,305-element payloads; direct GPU also checks an 8,388,481-element
sum and a 4,194,304-weight matrix with a small output. Controlled smaller axis
profiles reach padded cooperative stages and grid arithmetic without requesting
optional device limits. These are physical qualification checks, not a promise
of full-model support. Python's large transport probe validates the full typed
payload in its interpreter worker, avoiding millions of Python output scalar
objects; ordinary Python observation is separately exercised.

## Add or change a command

`npm run package` defaults to ignored `build/browser-package/`. Supply another
new output directory with `npm run package -- path/to/new-output`. Preparation
never overwrites existing output. It rebuilds from the clean current commit,
preserves the source name/version/private flag, and writes the matched static
tree at `package/dist/`, one npm tarball and a SHA-256 file/archive inventory at
`candidate.json`. It removes its owned partial output on failure. Remove only
that candidate directory when finished. Use the
[package reference](reference/browser-package.md) for artifact installation;
choosing a public release version, publisher and destination remains governed
by [releases](releases.md), separately from candidate preparation.

Candidate browser checks use disposable directories outside the checkout.
Supply paired `--tarball` and `--expected` options to check an admitted retained
archive without rebuilding or repacking it; omit both for clean-source
preparation. Alternatively supply `--registry-plan` and `--expected` for explicitly
authorized anonymous registry reads and named installation from checked cached
bytes. Operational access is separate from local fixture controls. The
[qualification reference](reference/package-qualification.md) owns the input schema, admitted archive format, profiles and report fields.
They copy only their registered application fixtures and locally prepared
Pyodide files, consume the actual installed tarball, and serve every application
module from that external tree. The existing browser harness still owns process,
profile, loopback-server and diagnostic cleanup. Disposable Chrome on macOS
adds Chromium's `--use-mock-keychain` option to avoid depending on the real user
keychain during startup. The isolated Node/npm home and configuration, temporary
browser profile, GPU selection and browser sandbox remain unchanged. This does
not change the user's ordinary Chrome session. See the
[Chromium macOS instructions](https://chromium.googlesource.com/chromium/src/+/HEAD/docs/mac_build_instructions.md)
for the upstream option. Successful GPU output records
the actual adapter/features/limits and requires joined normal drain; it is not
a timing, memory-growth, model-scale or broader hardware claim. These commands
remove their disposable application/candidate directories even after failure.
The Node driver emits one JSON report that distinguishes requested coverage
from validated observations and preserves bounded failures without private
input paths. A source label or matching sidecar does not authenticate a
producer or authorize executing its code; admission remains with the
[release policy](releases.md).

Use one stable entry point for each purpose. Prefer package scripts or a small
repository script over instructions that require contributors to assemble a
long command manually. The entry point must return a nonzero status for a
failed check and must not rewrite source during verification unless its name
and documentation explicitly describe a formatting or generation action.

Document:

- the purpose and files or behavior covered;
- required tool and environment versions;
- setup and working directory;
- whether the command reads, rewrites, generates, downloads, starts a service,
  uses hardware, or accesses an external system;
- outputs, caches, ports, or processes it creates;
- how to clean disposable outputs without risking unrelated files; and
- the equivalent continuous-integration job when one exists.

Update [`quality.md`](quality.md), [`generated-files.md`](generated-files.md),
or [`performance.md`](performance.md) when the command establishes evidence for
those subjects.

## Diagnose environment failures

Record the exact command, tool versions, operating system, browser, hardware,
backend, configuration, exit status, and useful output. Determine whether the
same failure occurs at the base revision in a comparable environment.

Do not modify a project check to accommodate one undocumented machine. If an
environment is supported, correct the repository or its documented setup. If
it is not supported, make that boundary explicit rather than reporting the
check as passed.
