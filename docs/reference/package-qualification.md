# Qualifying a browser package

This contributor command checks a Tabgrad archive or an exact registry version in a disposable
application outside the checkout. It checks the bytes installed by npm and
the relocated static files, then runs the public entry, type, asset and
application profiles. It does not rebuild or repack a supplied or downloaded archive.

Use the [installation reference](browser-package.md) to integrate a package.
Use the [release policy](../releases.md) to admit its producer, expected evidence
and execution authority. This verifier consumes those admitted expectations;
a matching sidecar, checksum or source label does not authenticate a producer
or authorize running its code. This is not a sandbox for untrusted packages.

## Inputs and prepared environment

Prepare the pinned Node/npm, TypeScript and Pyodide dependencies and installed
browsers under [development setup](../development.md). The retained-input route
needs the verifier's tooling and application fixtures, but no checkout `dist/`,
Rust toolchain or source build. Package identity comes from the admitted input,
not the verifier checkout's `package.json`.

On Windows, run package qualification through the prepared `npm run` commands.
The verifier uses the active Node executable to start npm's JavaScript entry
directly. It recognizes the Node installation and npm's default user prefix
under `APPDATA`. This preserves argument boundaries for archive paths with
spaces and avoids dependence on a command-shell wrapper. When you invoke the
driver directly with Node, it uses npm in the default user prefix if installed
there, then falls back to the npm bundled with Node.

Supply both paths, quoted if they contain spaces:

```console
npm run test:package:browser -- --tarball path/to/approved-package.tgz --expected path/to/candidate.json
```

This selects Chrome and Firefox unless `TABGRAD_BROWSER` selects one. It runs
the installed README's JavaScript example, application-owned Python in a worker
without JSPI, and explicit rejection when GPU hosting prerequisites are absent.
For managed physical GPU qualification:

```console
npm run test:package:webgpu -- --tarball path/to/approved-package.tgz --expected path/to/candidate.json
```

That route selects Chrome by default and requires a real nonfallback adapter,
effective secure isolation and the prepared browser. Its profiles check the
managed Python/physical-worker result, gradients, shared identity and joined
normal drain, plus rejection of a worker from another origin. It does not
establish timing, memory growth or broader hardware support. The installed
WebGPU checks give forward masks, compact mask gradients and bounded
comparison batches separate sessions in each language and dispatch mode.
The comparison batches retain each language’s reference rows. The
unrestricted JavaScript check also gives long float16 reductions its own
session. Each session checks its results, physical GPU execution and
cleanup within the standard application deadline.

Omit both input options to retain source-candidate qualification. That route
requires clean, identified source and the full prepared build environment;
it builds a disposable candidate before using the same verifier. Supplying
only one option, repeating an option or using an unknown option fails.

## Extend dtype coverage

Start with the intended input dtypes, result dtype and operation variants.
Record which backends implement them and how rounding, broadcasting and
gradient eligibility work. The
[typed tensor architecture](../architecture/typed-tensors.md) explains the
separation between a storage format, a computation signature and a kernel.

- **Enable an existing dtype in an operation.** Reuse the registered format
  and codec. Define the concrete input and result types in the
  [semantic catalogue](../../src/execution/operation-contracts.ts) and check
  that the operation admits that signature. Fixed pointwise signatures index
  their declared operand pairs. A promoting operation also includes the
  resolved computation dtype when the storage pair can select different
  conversions. Total sum indexes the declared input dtype and shares scalar
  output validation across signatures. Qualify the numerical and backend
  behavior of each added signature.
- **Add a compact floating dtype.** Define the canonical name, encoding,
  width, capture and observation codec, and Python buffer format in the
  [shared dtype registry](../../src/shared/tensor-dtype.ts). Keep format-specific
  conversion in its own codec, as in [binary16](../../src/shared/binary16.ts).
  Runtime Python names come from the registry. A public Python type also needs
  its static annotation and export in [the Python module](../../python/torch/__init__.py).

For either route, place the numerical implementation with its backend:

- **CPU.** Add or extend the typed kernel in the
  [Rust crate](../../crates/tabgrad-wasm-kernels/src). The compact pointwise
  kernels use the crate's shared traversal. Register its raw symbols, layout
  and capability in the [CPU catalogue](../../src/backends/cpu/kernel-catalogue.ts).
  Update the CPU module version when the required export profile changes, and
  agree on the capability with the Rust kernel group. The raw ABI and Python
  worker protocol have separate version boundaries.
- **WebGPU.** Keep arithmetic with the
  [shader sources](../../src/backends/webgpu/kernels). Register its physical
  layout and device eligibility in the
  [WebGPU catalogue](../../src/backends/webgpu/kernel-catalogue.ts). Reuse
  packed pointwise dispatch when the signature fits its storage and geometry.

Qualify the affected operation against an independent oracle. For operations
that promote, identify the pinned reference and keep the operand categories in
the fixtures. Cover dimensional tensors, rank-zero tensors and Python numbers
where admitted. Preserve large integer inputs as exact strings or words if the
fixture crosses JSON into JavaScript. Include cases that distinguish the
operation's conversions from common-type resolution, such as a rounding
boundary, a narrow cast or a rejected scalar. Record the verified combinations
in the operation reference and in the inventory in
[the compatibility reference](../compatibility.md#tensor-dtypes-by-operation).
Include input and result types, device coverage and gradients. Run
`node scripts/operation-compatibility.mjs --sync-tables` to update the readable
Markdown summaries. The versioned website uses the inventory to group PyTorch
calls and project their qualified dtype coverage.
Run `npm run build:javascript` followed by
`node scripts/check-dtype-registrations.mjs` to compare canonical dtype names
and documented arithmetic support with the compiled catalogues. For an
arithmetic operation that is unavailable on one backend, use `Unavailable`
in that backend's table cell. The repository consistency job runs this check
for documentation and code changes. Continue to verify runtime admission,
actual device limits, numerical results and exact package support separately.

## Qualify an added compact floating dtype

The shared installed harness covers the packed 16-bit floating pointwise
family: creation, views, homogeneous addition and multiplication. Use
operation-specific conformance for other arithmetic or representation families.

Build an identified candidate from a clean experimental commit. Keep a private
trial in its own checkout and retain the diff against the comparable base:

```console
npm run package -- path/to/new-candidate-directory
node scripts/qualify-dtype-extension.mjs path/to/archive.tgz path/to/candidate.json path/to/oracle.json
```

Generate the independent oracle from a pinned reference implementation. Record
its version, build and generator with the evidence. The JSON contains:

- `dtype` and `fractionBits` for the packed format. The verifier expects a
  sign bit, a biased exponent and 7–11 fraction bits, with numeric readings
  representable as float32 and enough exponent range for the shared cases.
- `construction.inputs` as a nonempty even-length list of JSON numbers or
  the strings `nan`, `inf`, `-inf` and `-0`, and `construction.words` as the
  expected encodings. Use the string `-0` to preserve the sign in transport.
- `pointwise.left`, `right`, `add`, `mul` and `mulThenAdd` as equally sized
  nonempty lists of unsigned 16-bit words. Compute the last result from the
  stored rounded product plus the first operand.

The verifier uses the same offline npm installer and conformance fixtures as
the package checks. It checks full observed outputs, views, broadcast and odd
packed tails via JavaScript and Pyodide. Chrome runs both actual Wasm variants
by controlling the scalar feature probe and runs the normal and restricted
grid dispatch on a physical GPU. The report identifies the exact installed
archive and corpus hashes and records dispatch, drainage and resource counters.
The ordinary source and installed float16 checks keep their pinned corpus.

Keep any further format or capability probes and comparative cost evidence
with the qualification. Use the same build and tooling on each side under the
[measurement protocol](../performance.md). A passing private trial applies
only to its exact archive, tested operation signatures and environments.
Public support follows the [compatibility record](../compatibility.md).

## Admitted evidence and archive format

The expected JSON uses the producer's `candidate.json` schema version 1:

| Field | Meaning checked |
| --- | --- |
| `schemaVersion` | Exactly `1` |
| `name`, `version`, optional `private` | Exact agreement with archived module-package metadata; an omitted private flag remains distinct from `false` |
| `sourceRevision` | Forty lowercase hexadecimal characters, also present in the archived README source header; this is a label consistency check |
| `staticDirectory` | Exactly `package/dist` |
| `tarball.byteLength`, `tarball.sha256`, `tarball.integrity` | Size, SHA-256 and SHA-512 integrity of the exact compressed archive consumed |
| `files` | Complete unique inventory of paths, byte lengths and SHA-256 digests; includes `package.json`, `README.md`, `LICENSE` and selected `dist/` content |

The sidecar's tarball filename is descriptive: `--tarball` chooses the input.
Every admitted file must match, and missing or unlisted installed/static files
fail. The archive must contain only portable ustar regular files rooted at
`package/`, using canonical ASCII paths within that inventory. Links, special
files, directory entries, extension records, duplicate paths, traversal,
ambiguous headers, invalid gzip and truncated framing reject before npm sees
the archive. This is the producer's bounded format, not a general tar reader.
Nonempty installed-dependency declarations reject in this offline profile.
The archive is read and decompressed in memory; there is no hostile-input
resource bound or quantitative memory claim.

The verifier snapshots the expected data, reads the archive once, checks its
identity and content, and places a verified exact copy in owned storage. npm
receives that copy, with lifecycle scripts and binary links disabled, offline
resolution, empty owned npm configuration files and an isolated cache. The
installed complete tree is checked again, followed by the relocated `dist/`
tree. The original archive and sidecar are never verifier cleanup targets.

## Exact registry installation

Use this route only for an explicitly authorized anonymous read of the selected
registry and archive origins. It has no authentication option or publishing
identity. A local fixture is not evidence about a real registry, package owner,
TLS chain, trusted publisher or producer signature.

```console
npm run test:package:browser -- --registry-plan path/to/private-registry.json --expected path/to/candidate.json
```

Use the same options with `test:package:webgpu` for explicitly selected hardware.
`--registry-plan` excludes `--tarball` and requires `--expected`. It never invokes
the source builder. The private plan is schema version 1 with exactly these
fields; these are placeholders, not live destinations:

```json
{
  "schemaVersion": 1,
  "registry": "https://registry.example.invalid/",
  "allowedOrigins": ["https://registry.example.invalid", "https://archive.example.invalid"],
  "channel": "latest",
  "clientTimeoutMs": 120000,
  "maxClientOutputBytes": 1048576
}
```

The registry base ends with a slash. Origins identify complete scheme/host/port
combinations, without paths; aliases that normalize to the same origin cannot
be repeated. Endpoints exclude user information, query strings and fragments.
The metadata client uses its ordinary certificate verification; raw archive
requests explicitly use the prepared Node runtime's bundled certificate roots
and require certificate validation, without inherited proxy or CA configuration.
Only
`http://127.0.0.1` is accepted for disposable loopback fixtures; arbitrary HTTP
or a silent registry default is rejected. The selected channel must begin with
a lowercase letter and contain only lowercase letters, digits, dots, underscores
or hyphens. The candidate version must be an exact semantic version, including
an optional valid prerelease/build suffix, rather than a range or tag.

The timeout is a positive integer in milliseconds, at most `2147483647` (Node's
timer limit), per npm invocation. The positive integer output limit counts both
client output streams. The example bounds are operational choices, not measured
performance promises; choose and authorize bounds for the actual run. Exceeding
either bound fails and terminates the owned client. This is not a sandbox for
arbitrary executables, hostile-input resource bounds, or proof of termination
of unrelated descendants after an abrupt host/process failure.

The route creates a fresh application, cache, HOME and empty configuration. npm
receives an explicit environment without inherited npm/GitHub tokens, npm
configuration, Node injection, proxies or SSH identity. The prepared PATH is a
trusted tool input. The selected repository Node/npm versions are checked;
these verification tools are distinct from any separately qualified publishing
client. Installed dependencies, lifecycle scripts and binary links are excluded.
No interpreter or dependency is downloaded by the consumer profiles.

An owned proxy admits only configured origins. Plain HTTP accepts only GET
without authorization headers; HTTPS uses CONNECT tunnels to admitted origins,
with the actual sanitized npm client responsible for the encrypted requests and
certificate checks. The proxy cannot inspect encrypted paths, methods or headers
and does not isolate arbitrary programs or privileged host changes. Redirects
to another origin require that origin's explicit admission; any denied request
makes the qualification fail, even if npm later succeeds. The proxy and its
connections are closed with owned cleanup. Actual npm controls use loopback
HTTP; real HTTPS/registry operation requires separate qualification.

Acquisition uses the real npm client's `view name@version` through that origin
guard. It checks name/version, SHA-512 integrity, channel, admitted archive origin
and the absence of an installed dependency graph. The downloader then requests
that exact admitted archive URL, checking every redirect before following it and
bounding raw body bytes by the admitted archive length. Only identity HTTP
content encoding is supported; archive gzip is part of the payload, not a
separate HTTP decoding step. Its entire redirect/body
sequence has one acquisition deadline. It does not let another npm metadata
representation select a new source. The archive receives the same structure,
complete inventory, metadata and README source checks as a supplied archive
before npm parses or extracts it. A channel result is a dated observation, not a
lock on future registry state or publication permission.

The admitted copy is added offline to the fresh npm cache. Installation uses the
real `npm install name@version` with a newly written lock binding the observed
registry URL and admitted SHA-512 integrity, scripts/links disabled and offline
resolution. It does not install a local tarball pathname. This deliberately
qualifies a registry-resolved cached installation, not an independent second
live resolution during install. The resulting lock, complete installed tree
and actual content-addressed cache archive before/after installation must agree.
The SRI-checked install and its pinned lock bind the consumed archive; hashing
another pathname alone would not establish that fact.

The cache witness is qualified specifically for npm 11.1.0, pacote 21.0.0 and
cacache 19.0.1's `content-v2/sha512` layout: the client reads content by its lock's
SHA-512 digest. The tool locates that owned object without importing global
private packages. It checks its exact size, SHA-256 and SHA-512; actual-client
controls reject corruption even when another owned archive copy remains valid.
Another client/layout requires interoperability qualification rather than a
fallback path or an assumption that a version string proves behavior.

The driver also installs the downloaded exact archive through the supplied-file
route and compares its complete installed tree. Public entry/type/asset and
browser assertions then execute on the registry application's same verified
content; they are shared evidence, not a claim to have run the browser profiles
twice. Browser and GPU availability remain separate explicit requirements.

The maintained `createRegistryPackageApplication` API returns an owned fixture
with `close()`, a public-safe `registry` observation, its checked `tarball` and
`privateRegistryEvidence` containing the original selected metadata output,
normalized private plan, resolved URL and actual admitted download URLs. An
integration coordinator must retain required exact originals/copies before `close()` and
inspect them before any publication. API errors retain private causes and any
available private evidence; never serialize the whole fixture or error into
public output. The CLI keeps the original plan/evidence inputs, emits the safe
report and removes its temporary downloaded archive/cache/application. Its
report alone is not a retained release evidence set or publication admission.

## Read the report

The underlying Node driver emits one JSON report on stdout and returns a
nonzero status on failure. npm itself prints its usual command banner when
using `npm run`; consumers needing a JSON-only stream can invoke the same
driver directly:

```console
node scripts/run-package-browser-tests.mjs --tarball path/to/approved-package.tgz --expected path/to/candidate.json
```

Use `--gpu` with that driver for the GPU route. Optional `--browsers Chrome,Firefox`
selects an explicit ordered list of unique canonical browser names, overriding
`TABGRAD_BROWSER`. Empty, repeated or unknown names reject before preparation.
Without the flag, the existing single-browser environment selection and CPU/all
or GPU/Chrome defaults remain. The release consumer passes its declared list
through this flag rather than assigning a list to the single-browser environment
variable.

On a failed release consumer child, the publication diagnostic may retain only
the recognized bounded `failure.phase` and `failure.code` from this report.
Arbitrary child output, error messages and private paths are excluded; these
diagnostics grant no authority or successful qualification.

The report has `schemaVersion: 1`:

- `input` distinguishes `supplied-archive`, `source-candidate` and `registry-version`; `candidate`
  records admitted and observed identity after successful installation.
  `archive` retains actual compressed identity when admission or install fails
  after the archive was read. Unread or malformed evidence cannot establish it.
- `expectedEvidenceSha256` identifies the exact expected JSON bytes read.
  It is not a producer signature or approval.
- `environment` records Node, OS/kernel, architecture and observed npm and
  TypeScript versions. Successful profiles record browser/version and Python
  environment; GPU profiles add actual adapter/features/limits.
- `requested` states selected browsers and profiles. `checks` and `profiles`
  contain only completed validated observations; requested coverage is not a
  pass. Earlier successes remain visible after a later failure.
- Profile `notes` preserve harness diagnostics such as stderr capture ending
  without EOF. That note does not prove termination of browser descendants.
- `failure` records the failed phase, a bounded diagnostic code/message and an
  available child exit code. Raw process errors, stacks and input paths are
  excluded. Browser failures retain the harness failure kind, exit/signal,
  stderr-cutoff and cleanup/termination flags. Dtype-conformance failures also
  identify the language, device, dtype, restricted-grid state and any comparison,
  mask or gradient selector in `failure.browser.conformance`. Its `lastPhase`
  is the last phase accepted by the harness. For a timeout it comes from the
  snapshot taken at the deadline. Separately reported cleanup failures prevent
  a passed result.

For registry input, `registryPlanInputSha256` identifies the exact private input
bytes. The nested `registry` observation separately identifies the normalized
plan, selected metadata output and resolved URL by SHA-256, without printing
those private values. It records actual npm, initial metadata observation time,
channel, completed registry checks, guarded metadata request and raw archive acquisition counts, origin digests and requested-URL digests.
On failure it retains its last phase and earlier checks. `producerAuthentication`
and `releaseAdmission` remain `unqualified`, including on content success.
Retain the private originals when these identifiers are needed as evidence.

Success is reported only after owned application/candidate state is removed.
The existing browser harness owns its process, profile and loopback-server
cleanup; its [diagnostic limits](browser-diagnostics.md) still apply. Inputs
and completed observations remain distinct from that cleanup. Neither route authenticates producer signatures, admits a release, creates
control records, signs, publishes, deploys or changes account settings.
