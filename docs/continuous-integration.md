# Continuous integration and protected branches

This document defines the checks that GitHub Actions runs and the repository
settings that protect shared branches. Workflow files configure checks.
Branch protection and rulesets are GitHub repository settings and are not
activated merely by describing them in this repository.

## Local commands come first

Every continuous-integration step must call a documented local command from
[`development.md`](development.md). Contributors must be able to reproduce the
check without reconstructing hidden commands from workflow YAML.

Add a workflow only after its local command exists and succeeds. Update the
workflow and local command together. Continuous integration must not contain a
weaker substitute for a local required check or introduce a dependency that is
absent from [`dependencies.md`](dependencies.md).

## Repository consistency workflow

`.github/workflows/repository-checks.yml` runs on pull requests, pushes to
`main`, and manual dispatch. It has read-only repository permission and four
job definitions. The browser matrix expands its definition into independent
Chrome and Firefox jobs.

The `repository-consistency` job prepares an isolated `.venv` with locked
Python tooling and the selected Node/npm environment with locked Pyright. It runs:

1. `.venv/bin/python -m ruff format --check scripts tests python`.
2. `.venv/bin/python -m ruff check scripts tests python`.
3. `npm run check:python` for strict Python type checking.
4. `npm run build:javascript && node scripts/check-dtype-registrations.mjs`
   for dtype identity and documented arithmetic registrations.
5. `.venv/bin/python scripts/check_repository.py`.
6. `.venv/bin/python scripts/run_tests.py`.

After Node setup it also selects execution applicability with
`node scripts/validation-scope.mjs` and always runs
`node --test --test-concurrency=2 js-tests/unit/tooling/validation-scope.test.mjs`.
Those tests need only Node and disposable local Git trees, not a distribution
build. The selector cannot decide to omit its own tests. Consistency remains
unconditional and publishes the validated runtime/browser decision to the
execution jobs only after its complete result succeeds.

Python type checking includes the maintained compatibility source with the
Pyodide interpreter target, separately from native tooling's Python target.
The check reads upstream type sources from the locked npm-installed Pyodide
archive; it does not install dependencies or import browser modules into
native Python. See [the command coverage](development.md#configured-commands).

The dtype check reads the [tensor operation table](compatibility.md#tensor-operations) and
the compiled TypeScript definitions. It runs on documentation-only changes
without preparing Wasm or a browser. Runtime and physical device qualification
remain separate checks.

When runtime execution applies, the `runtime` job uses Node.js 22.12.0 from `.node-version`, installs the Rust
1.98.1 minimal toolchain with `wasm32-unknown-unknown`, Rustfmt, and Clippy,
installs the npm lockfile without lifecycle scripts, and runs:

1. `npm run check` for strict TypeScript compilation and Rustfmt plus Clippy on
   both fixed WebAssembly feature variants.
2. `npm run test:node` to build the distribution and run the Node.js
   integration and raw-ABI tests.

The `browser` matrix creates one job with `TABGRAD_BROWSER=Chrome` and another
with `TABGRAD_BROWSER=Firefox`. Each isolated job prepares the same locked
Node.js, npm, and Rust environment and runs
`npm run test:browser:from-source` when browser execution applies. The command builds its own distribution and
executes scalar and SIMD additions only in the selected installed browser.
`fail-fast` is disabled, so one browser failure does not suppress evidence from
the other browser. This deliberately duplicates a small build and setup cost in
exchange for independent logs, results, and reruns without cross-job artifacts
or additional actions.

The repository-consistency job installs Python artifacts accepted by
`requirements-dev.lock` and the exact npm resolution from `package-lock.json`.
The runtime job installs the exact npm resolution,
selected Rust toolchain, and direct tools recorded in
[`dependencies.md`](dependencies.md). The repository validator rejects a
workflow until its path has been registered as reviewed. It checks every
workflow for its registered permission policy, unauthorized job-level overrides,
`pull_request_target`, and actions that are unregistered or are not pinned to a
full commit. It also rejects undocumented shell commands. Validation commands
may appear only once within the consistency workflow; exact, idempotent environment-setup commands may repeat
where isolated jobs require the same toolchain. The test runner fails when
discovery finds zero tests. An empty suite is not a successful check.

The repository-consistency workflow must match its complete reviewed
executable definition. Event filters, the concurrency group, checkout inputs,
job containers, environments, conditions, shells, error-tolerance settings,
step order, and other executable fields cannot change merely because the
required command strings remain present. Review and register the complete new
definition whenever one of those controls must change.

The stable check names are `Repository checks / repository-consistency`,
`Repository checks / runtime`, `Repository checks / browser-Chrome`, and
`Repository checks / browser-Firefox`. The first checks Python formatting and
lint, static types, repository structure, policy consistency, and the validator itself. The
second checks TypeScript and Rust source plus the generated distribution and
Node.js behavior. The last two independently exercise the generated runtime in
their named real browser. Coding-agent instruction review remains a separate
reasoned review under
[`agent-instruction-review.md`](agent-instruction-review.md). Continuous
integration does not invoke AI models.

The workflow pins third-party actions to reviewed commits, disables persisted
checkout credentials, uses an explicit runner and Python version, limits job
time, grants only `contents: read`, and cancels superseded runs for the same
reference. Treat every workflow as executable code with access to the
permissions stated in its file.

## Website workflow

`.github/workflows/website-checks.yml` owns the website independently of library
compilation and npm publication. PR/main changes to website, Markdown, brand
or its harness/workflow run the stable `Website checks / website` check.
Manual dispatch defaults to checks only. All GitHub permissions remain
`contents: read`; actions are commit-pinned and checkout credentials are not
persisted. Source integration does not configure or enroll a hosting service.

The source job selects Node 22.23.4, npm 11.1.0, and separate website/hosting
locks, installs without lifecycle scripts, disables telemetry and explicitly
prepares the locked diagram browser. The guarded installed Chrome sandbox
helper retains the setup described in [development](development.md#prepare-and-preview-the-static-website).
It runs source types/tests, build and output verification, prepares the native
payload, tests its HTTP policies/integrity/retention and inert publisher, then
runs the existing CPU/search/browser controls through native serving in Chrome
and Firefox. Test fixtures remain in the browser harness; actual app resources
retain the native server's observed bytes and headers. There is no weaker CI
substitute. Physical GPU and live-CDN qualification remain explicit checks.

The CPU integration checks runtime and representative interactions in one
browser session, then checks static geometry at three widths for every emitted
route in sequential batches of at most 128 routes. Each session has a 150-second
application deadline and a batch-specific fixture name. The driver validates
each batch against its assigned route and width inventory. The layout fixture
observes the iframe's actual viewport before reading geometry. Pages with a
runner still wait for rendering because the editor and chooser update on resize,
as do representative checks that exercise paint or resize effects.

Ordinary checks use the reserved origin `https://example.invalid/` without
hosting secrets or artifact publication. An explicitly enabled manual main run
can instead prepare a real-origin candidate and request the fixed protected
`website-publication` environment. That job depends on successful source
checks, consumes the same run's artifact and expected digest, and receives its
hosting secrets only on the final command step. It installs only hosting tools,
not the website's renderer/build chain. Re-runs and nonmain contexts are rejected.
The existing validator registers the complete parsed workflow and command set;
changing the pipeline requires complete renewed review.

Checks can cancel superseded checks; publication runs share a serialized group
with cancellation disabled. The source job has a 20-minute bound and publisher
10 minutes. The [publication procedure](website-publication.md) owns approval,
private configuration, first/update admission, retained assets, receipts and
unknown-result recovery. Candidate/result artifacts request 30 days of
retention and contain no private account configuration. Missing enablement,
configuration or effective operational admission cannot be treated as a hosted
success. Actual activation, credentials, DNS and destination qualification
retain their separate authority boundary.

The check's path-filtered absence is not a pass. Pull requests and pushes to
`main` use the same path list. It covers shared browser tooling, release and
package tooling used for released inputs, and the fixtures imported by the
hosting tests. When adding an input outside those paths, update the shared
list and reassess coverage. Library source changes alone do not update the
site's separately pinned published runtime.

## Experimental producer workflow

The manually dispatched `.github/workflows/producer-trial.yml` is a separately
registered experimental recipe, described in the
[hosted trial reference](reference/producer-trial.md). Its complete parsed
definition is pinned by a canonical JSON SHA-256 in the validator; changing a
gate, input, step, job, command or permission requires review and registration
of the whole definition. This does not weaken the consistency workflow's
existing definition or register arbitrary workflows/commands.

It is inert without the exact repository enable variable and admits only a
separately authorized main source and first attempt. Its default permissions
are `contents: read` and `actions: read`, needed for exact artifact downloads
and service corroboration. Only its `sign` job adds `id-token: write` and
`attestations: write`, after successful consumer qualification and a protected
environment approval. No other job may override permissions. It invokes no npm
publication, supplies no npm credentials and has no Contents-write token.
Actual isolation of OIDC identities from the publisher depends on separately
admitted provider bindings, not absence of a publish command. Its fixed commands
belong to this workflow only; reusing existing setup commands here is not duplicate execution
of the ordinary required checks.

The maintainer must admit the environment's actual protection and reviewers,
repository variables, intended outputs/readers, cost and trust inputs before
enabling or dispatching it. A source merge neither configures nor proves those
service settings, and an environment name alone does not enforce approval.
Trial jobs and artifacts are specialized qualification evidence, not required
PR checks or an authorization to publish. Tests of source and finite adapters
leave the real producer/service mechanism unqualified.

## Select CI execution by impact

CI selects execution families, not individual tests. The selection owner is
[`scripts/validation-scope.mjs`](../scripts/validation-scope.mjs); it does not
invoke agents, infer semantic correctness or replace the independent review's
contextual validation plan. Local specialized checks may still be required by
a changed contract even when a generic CI family cannot cover that environment.

For a pull request, compare `github.event.pull_request.base.sha` with the actual
checked-out candidate (`github.sha`, normally the PR merge commit). For a push,
compare `github.event.before` with `github.sha`: this covers the entire push,
including earlier commits, rather than guessing `HEAD^`. The
[GitHub push event](https://docs.github.com/en/webhooks/webhook-events-and-payloads#push)
defines that prior branch tip. Full history is fetched in the consistency job.
Both identifiers must be complete nonzero commit hashes, the candidate must
match checkout HEAD and the base must be its ancestor. Read the complete
NUL-separated Git diff with rename detection disabled so removed and added
homes both influence coverage. A new branch, non-fast-forward rewrite or
unavailable comparison cannot establish exclusions. Do not classify a guessed
head-only diff while testing a different merge result.

The conservative policy is:

| Complete change set | Execution coverage |
| --- | --- |
| Maintained Markdown documentation/root policy files, brand Markdown/SVG, issue forms/template, or native Python tests under `tests/` only | Repository consistency and the applicable independent content/instruction/tooling review. Wasm and the library runtime and browser suites are outside this group. |
| Website package or its own workflow, optionally with the previous group | Repository consistency plus the independently selected website workflow. The conditional library runtime and browser suites stay inapplicable. |
| Node unit `.mjs` cases under `js-tests/unit/`, optionally mixed with the previous group | Runtime checks and the complete Node suite; unchanged browser execution is not selected |
| Runtime, Python compatibility, Rust, browser fixtures, build/dependency inputs, selector/workflow code, mixed executable areas, or an unclassified path | Both runtime and browser families |
| Manual or unknown event, empty diff, zero/malformed identifiers, missing history, non-ancestor base, checkout mismatch or failed/incomplete Git comparison | Both runtime and browser families |

Only known exclusions narrow coverage. New maintained locations default to full
coverage until their ownership and consumers justify a reviewed policy update.
The path policy is an automation boundary, not proof that a document's runnable
example or changed contract needs no additional check. Review decides that from
the actual result under [quality rules](quality.md#select-checks-from-the-affected-risks).

The four existing check names remain. Runtime and browser jobs wait for the
successful consistency decision, set up Node, and always record applicability
using `node scripts/validation-scope.mjs --report runtime` or `--report browser`.
Only their costly Rust/npm installation, compilation and execution steps are
conditional. A validated `false` is explicit non-applicability, **not** evidence
that those tests ran or passed. Missing/invalid outputs fail the reporting
command. A failed consistency job blocks downstream jobs and merge; it is not
an unaffected result. This admission ordering avoids running expensive jobs on
a rejected consistency result; it is not a measured speed improvement for
execution-affecting changes.

The same impact policy applies to PRs and `main` pushes. Manual dispatch remains
the explicit full-validation route. There are no
workflow-level PR path filters in the library workflow, relaxed protections,
error-tolerance flags or new secrets. The website's separate reviewed path
filters and dependency lock do not weaken library selection. Review and register the complete workflow and
selection policy together. CI evidence must include the actual decision,
selected step results and explicit exclusions, not merely four green badges.

## Add checks by responsibility

Use separate jobs when failures have distinct owners, environments, or retry
needs. Formatting, static analysis, unit tests, CPU integration, browser and
Pyodide integration, WebGPU capability tests, package builds, compatibility,
generated-file consistency, and release checks require their own jobs when
they apply to repository behavior and cannot be covered responsibly by an
existing job.

Give every required job a stable descriptive name. The default permission
policy is `contents: read` at workflow level without job-level overrides. A
workflow that needs another permission must document the reason and register
its exact least-privilege policy in the repository validator before the
workflow is added. Pin actions to full commits and identify their release in a
comment. Avoid `pull_request_target` for code execution from pull requests.
Never expose write tokens or secrets to untrusted code.

Use concurrency only when canceling an earlier run cannot leave an external
mutation or shared environment incomplete. Set timeouts proportional to the
job. Preserve logs needed to diagnose failures without publishing credentials,
private data, vulnerability details, or excessive user input.

Do not make a check required until it is reliable enough that a genuine pass
is reproducible and an owner can address its failures. Do not remove a required
check, make it optional, or relax a threshold to merge one change.

## Required `main` ruleset

Configure a GitHub ruleset for `main` with these settings:

- Require changes through a pull request.
- Set the required approving-review count from the number of maintainers with
  repository review permission: zero while there is only one such maintainer,
  and one when there are at least two.
- Dismiss approvals when the pull request head changes.
- Require all review conversations to be resolved.
- Require the `Repository checks / repository-consistency` status check.
- Require the branch to be current with `main` before merge when GitHub can
  evaluate the required checks on the updated state.
- Permit only squash merges under the policy in
  [`version-control.md`](version-control.md).
- Block force pushes and deletion of `main`.
- Apply the rules to administrators and disallow routine bypass.

Configure the repository to allow squash merges only and to delete head
branches automatically after their pull requests merge. The branch-lifecycle
and safety rules in [`version-control.md`](version-control.md) determine which
branches may be used as pull request heads: a branch that must survive a merge
must not be used as a disposable pull request branch.

The ruleset count is static, but the review requirement for an individual pull
request also depends on its author. When a maintainer with review permission
who is independent of the work and is not the author exists, that maintainer
must approve the current pull request head before merge, even when the ruleset
count is zero. When the author is the repository's only maintainer with review
permission, GitHub cannot record a self-approval. In that case, the pull request
may merge without a formal GitHub approval only after the independent technical
review required by [`agent-workflow.md`](agent-workflow.md) is current, all
other merge conditions pass, and the maintainer explicitly authorizes the
merge. A formal approval does not replace that technical review.

Reevaluate the ruleset count whenever the set of maintainers with review
permission changes. Do not use an administrator bypass to substitute for the
applicable count, review, checks, or merge authorization.

Add a runtime, build, browser, WebGPU, compatibility, or release check to the
ruleset only when its workflow and local command satisfy this document. A
required specialized check may use path selection only when the ruleset always
receives a conclusive success for unaffected changes.

The ruleset must be inspected through GitHub after creation, modification, or
a change in maintainer eligibility. Record its identifier, target, enforcement
state, approving-review count, eligible maintainers, required checks, bypass
actors, allowed merge methods, automatic head-branch deletion setting, and
verification date in the issue or pull request that configures it. A
repository specification never proves that a remote ruleset or repository
setting is active or correct for the current maintainers; remote enforcement
requires direct inspection of GitHub.

## Interpret CI results

A green status applies only to the commit and environment named by the run.
Inspect that expected jobs ran and selected tests were discovered and executed.
For explicitly unaffected families, verify the reviewed selection decision and
successful applicability report; describe conditional execution steps as not
applicable, never as passed tests. An unintended skip or missing applicability
record is not valid coverage. A canceled, neutral, skipped, timed-out, or
missing required result is not a pass.

When a workflow fails, classify the failure under `CONTRIBUTING.md`. Compare
with the base when necessary, preserve every failed attempt, and correct the
source or workflow through ordinary review. Do not rerun repeatedly until one
attempt happens to pass.

After changing CI or a ruleset, test pull-request and default-branch behavior.
Confirm that untrusted pull requests receive no secrets or write permission and
that the intended required-check names match GitHub's actual branch settings.

## Controlled publication workflow

The separate manually dispatched `.github/workflows/release-history.yml`
delivers the initial public-safe original evidence needed before publication
admission. It is inert without its exact enable/confirmation and main/source/
attempt checks. Its complete definition and commands are registered; the one
15-minute job has only Contents/Actions-read and existing pinned actions.
It validates data and the full dispatch budget before writing owned files,
uploads one identified nonoverwriting artifact with 90 days requested, then
observes actual metadata. It has no Git-write, npm, OIDC or signing identity
and executes no package/data. The
[initial-handoff procedure](reference/release-publication.md#prepare-the-initial-history-handoff)
owns preparation, public-original inspection, separately authorized activation,
metadata readback, custody and failure recovery. This source recipe does not
qualify the service or authorize a transfer.

The manually dispatched `.github/workflows/release-publication.yml` is inert
without separately admitted configuration and the exact enable/confirmation.
Its complete parsed definition is registered by canonical SHA-256, alongside
its exact commands and per-role permission policy. The maintained
[publication reference](reference/release-publication.md) owns its role inputs,
public human procedure and recovery. Source registration neither enrolls service
settings nor authorizes dispatch or actual publication.

Private publication configuration is delivered from repository secrets only to
the maintained role command steps. Its transport, output limits and provider
qualification belong to the
[publication reference](reference/release-publication.md); source registration
does not demonstrate log confidentiality.

Default permissions are Contents/Actions/Issues-read. Only `admit`, `gate`,
`observe` and `complete` have Contents-write; only `npm` has OIDC-write, retaining
Contents-read. No job has Attestations-write. Build/signing code and npm identity
are absent from the trusted record/GitHub writers. The producer is a separately
reviewed workflow. Its three exact identified artifacts are downloaded with
fatal digest mismatch. A read-only precheck verifies the actual environment
before the protected admission job can name it. One fixed noncanceling group
spans the whole publication window; the separate durable record still guards
unknown/competing effects.

After admission, the prepared npm client or human-readiness relay runs alongside
`gate`, the separate qualified GitHub observer. The observer receives only the
admission and selected readiness; it does not execute candidate payloads or use
npm identity. Its completed permission is authenticated before the npm call.
The [publication reference](reference/release-publication.md#readiness-and-permission-handoff)
defines the exact job/step/artifact and raw-packet association. This source graph
does not establish the provider's real handoff behavior.

The consistency workflow also has a `publication-client` job, selected for
runtime-affecting PRs and pushes, or full-validation fallback/manual runs. It explicitly prepares
hash-pinned isolated publishing tools and genuine public fixture originals,
then runs the documented actual-client qualification with disposable local
endpoints and fake credentials. Public TUF reads are explicit; it has no real
npm identity, write permission or signature operation. A skipped job on a
reviewed unaffected change is not evidence of client execution. Its stable name is
`Repository checks / publication-client`; it is not made a required ruleset
check by this document. The four existing stable checks retain their meaning.

## Coordinate release tags

The read-only `tag-request.yml` runs on ordinary version tags. Its completed
request wakes `tag-delivery.yml` on default `main`; tagged source receives no
publishing identity. The controller serializes selections, corroborates original
pre-tag approval and provider identities, and makes at most one bounded dispatch
to `release-publication.yml`. Its Actions-write permission is dispatch authority,
not npm OIDC or hosting access. All definitions and commands remain registered
for complete review in the repository checker.

The existing publication workflow supports protected `prepare_only` with no
operation/intent, automatic delivery of that frozen candidate, and legacy manual
paths. Only successful GitHub completion calls the existing website workflow at
the same recipe commit, with declared inputs and two explicit secret aliases.
The called workflow retains the caller's event/ref/SHA; source checkout does not
change recipe identity. Its read-only build receives the released runtime and
Markdown, while only its final environment job receives hosting credentials.
See the [tag procedure](reference/release-publication.md#deliver-an-approved-candidate-from-its-tag)
for enrollment, phase-specific GPU evidence, partial outcomes and site-only
recovery. New source and offline tests do not establish live qualification.
