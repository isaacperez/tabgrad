# Python integration with the shared runtime

A Python interpreter can execute a function named `torch.add` without knowing
anything about a Tabgrad tensor or its backend. Making that function useful
requires a connection between two systems: Pyodide runs the Python program,
while Tabgrad owns the meaning and execution of tensor operations. That
connection must also account for resources that outlive a function call, such
as a pending result or a Python reference kept by user code.

This chapter explains the accepted integration contract for contributors who
understand Python and JavaScript but are unfamiliar with their interaction in
a browser. It develops the [frontend boundary](frontends-runtime-backends.md),
not a second tensor engine. It records design constraints rather than release
support; [compatibility records](../compatibility.md) establish the supported
API and tested environments of a release.

If Pyodide itself is unfamiliar, start with
[Python in the browser](../concepts/python-in-the-browser.md). That chapter
distinguishes the Python language, its interpreter, and the numerical engine.
Here the question becomes how to connect them without duplicating tensor
semantics or losing track of resources. The
[managed-session flow](../flows/managed-python-session.md) then follows the
contract through one application interaction. The
[observation decision](python-observation.md) explains why ordinary Python
methods can wait without native JSPI, and the resulting worker and hosting
requirements.

[WebGPU integration](webgpu-integration.md) connects these boundaries to the
host: it defines explicit device selection and the library-owned GPU worker
controller whose single-use connection is consumed by attachment. It also
distinguishes graceful binding close from external revocation of GPU service.
Those setup and failure contracts do not transfer ownership of Pyodide to
Tabgrad or create a second semantic runtime.

## Separate three questions before choosing an owner

First, who runs the Python program? Pyodide provides the interpreter that
evaluates ordinary Python code and makes JavaScript objects accessible to it.
The application that loads that interpreter is the **host**. The host may use
Python for tasks unrelated to Tabgrad, so the interpreter cannot be treated as
an exclusively owned tensor resource.

Second, who knows what a tensor operation means? Tabgrad's shared semantic
runtime owns that knowledge. A **runtime session** groups tensor work and its
resources under one lifetime. The Python compatibility layer translates Python
calls into that runtime's operations; it does not define another graph or
repeat numerical work in Python. The selected backend performs the arithmetic.

Third, who coordinates the relationship? A **binding** connects the host's
interpreter to one session and manages entry and shutdown. It needs a separate
lifetime because neither a Python function returning nor the host retaining a
variable says when tensor work is safe to release. The following sections
define that relationship precisely. These are ownership boundaries within an
integration, not a requirement for three processes or network services.

## Attach an interpreter without taking ownership of it

The application host loads a supported, pinned Pyodide build in an interpreter
worker and supplies its local interpreter instance to Tabgrad's attachment
entry, `attachPython`. The returned **binding** associates that interpreter
with one runtime session. The binding
owns the session it creates, but borrows the interpreter. This distinction
means closing Tabgrad releases tensor resources without destroying the host's
Python environment or unrelated Python objects.

Python integration has a separate browser entry module. Importing the direct
JavaScript tensor API must not import or initialize Pyodide. The application
can serve both integrations as static assets; people opening the application
do not install Python, Rust, a package manager, or a native tensor engine.

```mermaid
flowchart TB
    Host[Application host] -->|owns| Interpreter[Pyodide interpreter]
    Host -->|holds and closes| Binding[Python binding]
    Binding -->|borrows| Interpreter
    Binding -->|creates and owns| Session[Runtime session]
    Interpreter -->|runs| Frontend[Python compatibility layer]
    Frontend -->|opaque handles and metadata| Session
    Session --> Backend[Explicitly selected numerical backend]
```

The arrows describe ownership or calls, not a physical thread map. The Python
frontend and semantic runtime share the interpreter worker's JavaScript realm,
so their connection does not require serialization. The CPU numerical path is
local; GPU physical execution belongs to an independently progressing backend
worker. The [deployment boundary](frontends-runtime-backends.md#logical-ownership-is-not-physical-deployment)
shows that placement. The host must create the interpreter in the worker:
attachment cannot migrate a page-owned interpreter, preserve its objects by
copying them, or silently replace it. A composed worker bootstrap does not
change the fact that the interpreter is borrowed rather than session-owned.

Only one attachment may be pending or active for an interpreter. A competing
attachment fails before it can install a second session. Accepting a borrowed
tensor session with ambiguous shutdown responsibility is outside this
contract. An all-in-one convenience loader could compose this attachment
boundary, but does not justify coupling Python startup to the JavaScript API.

## Observe the session where it is owned

An embedding application can read the runtime counters already maintained by
its local attachment. `LocalPythonBinding` extends the common script/close
interface with a synchronous reader of that same owned session. The application
does not acquire a second session, inspect private Python objects or transfer
execution ownership to an observer. The [host reference](../reference/python-host.md#read-local-runtime-observations)
defines the interface and fields.

Reuse the existing runtime reader and its scheduled semantic collection,
including cleanup errors. A passive CPU-backend-only reader would need another
runtime boundary/type and omit semantic-owner information. A separate observer
delegating the same reader would retain collection behavior while adding a
capability lifetime; callbacks or a sample cache would add error, freshness and
retention obligations unnecessary for explicit application reads. No new
per-operation instrumentation, sampling or reader history is required. Reads
allocate detached frozen data and can traverse scheduled ownership graphs;
they do not demand tensor values or promise negligible time or zero memory.

The reader is local because the session and interpreter share one JavaScript
realm. A remote request cannot serve a parked interpreter. The common
`PythonBinding` and worker protocol therefore retain script/close only; CPU-only
attachment acquires no GPU or shared-memory prerequisite. GPU observations
outside the interpreter continue to belong to its independent physical
controller. A local observation can include GPU fields without becoming an
atomic or independently progressing physical-service measurement.

The caller owns any retained observation and samples before closure when it
needs CPU peaks or capacity. Closing releases that context and resets those
fields; a hidden terminal cache would introduce a different lifetime contract.
Snapshots own no tensors, interpreter or execution resources. They cannot
certify script success or cleanup, and a lost worker cannot publish a fabricated
final snapshot. The [accepted investigation](https://github.com/isaacperez/tabgrad/issues/405)
records the alternatives, bounded controls and unresolved timing/RSS limits.

## Run scripts under an explicit lifetime contract

The binding's `runPythonAsync(source)` entry executes a script and resolves
without exporting an arbitrary Python result to JavaScript. This keeps a
script result from silently becoming another resource the application must
release. Any temporary Python proxy returned by the underlying execution API
is destroyed before the managed entry settles. Host code that obtains Python
objects through other Pyodide APIs owns those objects and their proxies.

One managed entry may run at a time. Overlap is rejected rather than queued.
An independently progressing host endpoint reserves that entry before any
asynchronous CPU-module preparation and rejects busy or closed calls before
dispatching them to Python. It owns one active-entry record and a closing
flag/Promise, not a second tensor runtime. Before the first accepted script
enters the interpreter, the selected CPU module is prepared once for reuse.
Preparation failure settles the accepted host call explicitly. The
[preparation rationale](python-observation.md#prepare-cpu-execution-before-entering-python)
explains why this is readiness work rather than eager tensor evaluation.

The [worker connection](../components/python-worker-connection.md) makes this
lifecycle boundary concrete. A failed or terminated connection is not an
acknowledgment that local binding cleanup or runtime drain succeeded. The host
retains worker lifetime and known-failure reporting; transport does not add
automatic interpreter recovery or cancellation of numerical work.

The host must not concurrently drive the borrowed interpreter through raw
Pyodide calls during a managed run. This is a cooperation contract, not a
security sandbox or a mechanism for detecting every possible interpreter call.

Repeated entries use the interpreter's existing global namespace: a variable
assigned in one script can remain available to another. Attachment helpers must
not pollute or overwrite those user globals. Closing the binding preserves
user variables; a retained tensor, module, or function still refers to the old
closed binding and cannot silently acquire the session of a later attachment.

Scripts must await or join tasks they start before their managed entry returns.
An escaped background task is outside this contract. Serializing entry calls
does not prove that arbitrary Python tasks or JavaScript callbacks have stopped,
and it does not introduce a hidden task scheduler or cancellation of host work.

Closing the binding is idempotent and cooperative. It rejects new managed
entries, joins accepted preparation and script execution, drains the owned
session, and cleans up owned integration resources. It cannot forcibly
interrupt an infinite Python
loop or promise to finish while user code waits forever for an external event.

```mermaid
sequenceDiagram
    participant Host as Application host
    participant Binding as Python binding
    participant Entry as Accepted managed entry
    participant Runtime as Runtime session
    Host->>Binding: request close
    Binding->>Binding: reject new managed entries
    Entry-->>Binding: preparation, script and joined tasks settle
    Binding->>Runtime: close owned session
    Runtime-->>Binding: accepted work drained
    Binding->>Binding: remove owned integration resources
    Binding-->>Host: close settles#59; interpreter remains host-owned
```

The settlement step applies when a managed entry is active, even if preparation
has not yet entered Python. A failed entry still settles: failure does not
remove the binding's cleanup obligation.
The runtime's detailed completion and drain distinction is defined in
[Requests, completion, and failure](execution-lifecycle.md).

## Keep Python tensors thin, but genuinely Python-facing

A Python tensor wrapper owns a public handle to runtime state. In this
same-realm integration, that handle is the existing opaque JavaScript tensor
object. Pyodide can present it to Python and return the original object to
JavaScript, where the runtime validates its identity and session association.
No independent numeric-identifier table is needed simply to make that trip.

The wrapper does not contain a second graph, operation registry, or numerical
implementation. Python spellings such as `torch.add`, `Tensor.add`, and tensor
`+` normalize into the same canonical runtime operation. The frontend owns
Python argument binding and exception presentation; the runtime owns shared
shape, dtype, device, and operation semantics.

Being thin does not mean exposing JavaScript strings as a compatible Python
API. Metadata must use appropriately bounded Python `torch.Size`, dtype, and
device objects, with behavior established against the named PyTorch reference.
Their content comes from runtime state, not an independently inferred shape or
device. The [metadata freshness rule](frontends-runtime-backends.md#handles-instead-of-repeated-payload-copies)
also applies when public metadata can change.

Unsupported inputs and overloads fail explicitly. A restricted float32 path
must not silently convert inferred integer tensors into float32, emulate an
unsupported mutating overload, or choose another backend. Exact operation
coverage and intentional PyTorch differences belong in the compatibility
record rather than being inferred from this architectural boundary.

## Give wrappers, proxies, and requests different owners

Cross-language resources are not interchangeable. A **proxy** makes an object
from one language accessible to the other. It can keep that object alive, but
it is not the tensor's numerical allocation. Likewise, a **buffer view** exposes
a bounded part of memory without granting ownership of the whole interpreter
heap. Keeping these distinctions explicit prevents both leaks and premature
release.

| Resource | Owner and release obligation |
| --- | --- |
| Python tensor wrapper | Owns one public runtime handle; a one-shot `weakref.finalize` callback releases it without retaining the wrapper itself. |
| Values needed by a pending result | Retained by the runtime's logical dependencies, independently of the input wrapper's lifetime. |
| Accepted observation or execution | Retains runtime leases until settlement and drain, even if its public waiter disappears. |
| Borrowed Python argument proxy | Used only within its borrowing scope; not retained as a long-lived JavaScript owner. |
| Acquired Python buffer view | Released in `finally` before returning or awaiting across the bridge. |
| Explicitly owned host Python proxy | Destroyed on every success and failure path by the code that acquired ownership. |
| Runtime session | Closed and drained by the binding even when Python references survive. |

An expression must not require the user to close every temporary tensor by
hand. Wrapper finalization releases the public handle; the runtime continues
to retain any exact values still needed by other results or requests. Closing
the binding provides the deterministic session-resource boundary. Finalizers
that run afterward must be harmless and idempotent.

Python collects cycles at unpredictable times. Saving an exception, its cause
or its traceback can keep a tensor in a Python frame alive. A discarded
exception must not acquire that same lifetime through the binding's own
handler. The [Python wrapper](../components/python-tensor-wrappers.md#keep-python-errors-and-runtime-failures-distinguishable)
releases temporary exception references when delivering the failure. It
preserves user tracebacks and leaves the runtime responsible for completing
accepted work. Check ordinary release before cyclic collection, then check
that a saved traceback still retains its receiver across collection.

## Move bulk data only where the user imports or observes it

Passing a tensor to an operation is different from importing its numbers.
Operations exchange handles and small arguments. They must not convert each
intermediate result into a Python container merely because the next call is
written in Python.

For flat float32 list or tuple input, conversion builds a Python `array('f')`,
borrows its validated contiguous float32 view synchronously, and lets the
runtime create an owned host array. Only the bounded view is read, never the
entire backing Pyodide heap. Argument conversion is frontend work; addition
and other numerical computation remain backend work.

The corresponding CPU data path has distinct costs:

| Boundary | Data movement |
| --- | --- |
| Python import | Convert the input container to a float buffer and copy its bounded view into runtime-owned host data. |
| Backend demand | Upload required imported values into CPU linear memory. |
| Chained operations | Pass handles; keep intermediate numerical results in backend memory. |
| Explicit observation | Read back into a copied JavaScript array, copy into a Python float buffer, and produce the Python list locally. |

This is not a zero-copy claim. Container allocation, input normalization,
runtime import, backend upload, readback, and Python output conversion are
different costs. Their counts and retained memory must be measured separately
under the [performance policy](../performance.md); the absence of a numeric
handle table does not establish a speed advantage.

## Observe results without blocking browser progress

Producing a Python list requires actual numbers, so `tolist()` is an
observation, not a metadata lookup. Python uses ordinary observation methods,
without a parallel awaitable tensor API. These methods and JavaScript's
asynchronous observation share one runtime request lifecycle and logical
result. Neither selects another engine or recomputes the answer in Python.
The [observation contract](python-observation.md) also governs scalar and
control-flow observations without requiring model authors to rewrite their
ordinary methods as awaitable calls.

For pending GPU output, ordinary observation parks the interpreter worker while
the independent backend commits shared completion state and requested bytes.
The runtime explicitly advances request and publication state rather than
depending solely on a local Promise callback. Ready host values and prepared
CPU numerical execution remain local. Native JSPI and Pyodide's experimental
`can_run_sync` are not prerequisites of this selected mechanism.

The host's asynchronous script entry is different from an await point inside
Python. An ordinary tensor observation does not yield to local Python tasks;
shared waiting parks those tasks too. Unrelated Python code can still use
explicit await points, and scripts must join the tasks they create. Required
GPU completion must not depend on a callback queued on the parked interpreter.
Nested internal callbacks stay within the current invocation and propagate
context explicitly. Arbitrary raw Pyodide entry and
escaped task management are not implied by the ordinary-method contract.

The host establishes the interpreter-worker placement and independent entry
endpoint. Local attachment is not a check of that complete deployment: it
borrows an interpreter in its existing realm rather than detecting or repairing
the application's thread topology. The CPU profile needs no shared-memory
isolation. Its worker placement remains a hosting requirement, not a capability
error that attachment promises to detect.

Managed-entry context and selected-backend prerequisites are checked before
admitting unsupported work. In particular, the shared-wait GPU profile must
reject a context that cannot wait or lacks shared-memory isolation. A failed
prerequisite produces an explicit integration/capability error, not a switch
to JSPI or another numerical backend. Tested Pyodide versions and browser
support remain versioned evidence, not promises inferred from a browser name.

Ordinary observation does not expose a separately cancellable Python waiter.
Where another runtime consumer has a supported cancellation interface,
detachment does not cancel already accepted producer work. Its resource leases
remain until the producer settles and drains, including during close. Input
errors preserve their synchronous admission timing and appropriate Python exception class.
Asynchronous backend errors preserve code, phase, operation provenance, and
cause through the Python error presentation. Lifecycle and browser-capability
errors must remain distinguishable from PyTorch semantic errors.

## Load static Python assets transactionally

Tabgrad maintains its compatibility layer as ordinary Python source and
distributes it as versioned static assets. Attachment loads those assets through
Pyodide's filesystem and import facilities, and registers a private JavaScript
bridge module. This route needs neither a wheel installer nor NumPy, and does
not publish a package called `torch` to a registry. The controlled `torch`
namespace belongs to Tabgrad's independent compatibility layer.

Loading can fail after some resources have been acquired. Attachment therefore
acts as a transaction: reject conflicting installed or imported `torch` and
private bridge names before mutation, check artifact integrity and version,
and track the exact files, import-path changes, and module entries it owns.
Failure unwinds owned changes instead of leaving half an attachment installed.

Cleanup removes or restores resources only while their identities remain owned
by the binding. It must not delete a replacement installed by the host.
Unregistering a JavaScript module alone is insufficient because Python's
`sys.modules` import cache can retain it. Successful close also removes owned
registration state without altering user globals. References the user retains
remain tied to the old closed binding, not rebound to a new session.

## Keep package composition distinct from verified-source transport

The [package-source decision](https://github.com/isaacperez/tabgrad/issues/186#issuecomment-6052966373)
separates artifact admission, installation composition and public module
presentation. The bounded package-source handoff preserves these
responsibilities rather than making the manifest a general module loader.
The [installation component](../components/python-package-installation.md)
describes the implemented transport and transaction.

Artifact admission remains a closed contract in the delivered source loader.
All expected paths, protocol versions, byte lengths, hashes and UTF-8 must
validate before creating a runtime session or executing Python. Source
correspondence follows the verified descriptor's path, not a semantic position
in an array. Bootstrap source is separate from package source.

The handoff carries a bounded path-to-source collection. The
verified bootstrap owns the fixed, ordered file/import pairs for the package
root, autograd and optim. It validates the exact keys and string values before
creating files, derives writes and ordinary imports from those pairs, and
retains the different conflict checks for children and discoverable root/bridge
names. Import targets are not supplied by the manifest or inferred from
arbitrary paths. This contract adds neither nested-package support nor new
public imports or operation coverage.

The installer transfers that collection using a temporary native Python
dictionary through the existing literal-dictionary, `set` and `destroy`
interface. Its JavaScript proxy is independently owned and released after the
private namespace acquires the Python dictionary. Population, namespace
assignment, installation and cleanup failures must retain their primary and
independent cleanup causes. Successful installation drops temporary source and
bridge references; retirement still clears the private globals before
releasing their proxy. The borrowed interpreter and host-owned proxies survive.

The transaction's ordering and identity rules remain binding: bridge
registration before ordinary package imports, acquisition recorded before
module execution, no acquisition on reload, partial-write ownership, restored
bytecode settings, and cleanup restricted to exact owned modules, registrations,
files, paths and finders. Host replacements survive; retained old modules stay
tied to their old closed session.

The private bridge uses protocol 10 with matching builder, loader and
documentation. It carries the [resident forward adapter](reusable-programs.md#private-managed-resident-forward)
within a managed script entry. Schema 1 and Pyodide 314.0.6 remain independent compatibility
dimensions. Artifacts with different bridge protocols reject one another
before Python executes. Migration and rollback
operate on matching distributions, without a mixed-protocol fallback.
The package-source map stays fixed. At import, `torch` reads dtype names,
properties and input formats from the bridge and constructs its canonical
Python constants. Creation uses the selected format to normalize data before
borrowing a buffer. The runtime captures that buffer into owned storage with
the shared codec before releasing the borrow. Numeric observation uses the
same codec as JavaScript. The private view entry normalizes transported
built-in integers before the runtime's lifecycle and shape checks. Python owns dictionary
access immediately before each group's reset; the runtime owns current-gradient
selection, admission and reset transitions. Python retains its own callback
exceptions until runtime retirement finishes, preserving primary and cleanup causes without
transporting a Python traceback through a JavaScript `PythonError`. Runtime
capture ownership and expiry follow the [SGD contract](cpu-sgd.md#capture-ownership-across-python-reentry).

Keeping the positional contract avoids migration and an extra proxy, but
retains manual source associations. A single cross-language profile with
adapters can centralize every declaration, but requires generation ordering and
freshness checks across build, delivered admission and Python. A collection
alone removes transport repetition but leaves separate file/import associations;
descriptors alone leave positional transport. Combining a bounded collection
with bootstrap-owned descriptors avoids those repetitions while retaining
explicit copying, admission and public API edits. It deliberately does not
provide one global declaration of every allowed path.

The [decision evidence](https://github.com/isaacperez/tabgrad/issues/186#issuecomment-6052953731)
compares both actual submodule additions and preserves the
bounded real-Pyodide experiment, including its failed fixture and corrected
results. That experiment establishes feasibility in the pinned Node/Pyodide
environment, not browser equivalence, quantitative improvement or a verified
production migration. Production verification must exercise the actual typed
loader, protocol rejection, additional proxy failure paths and existing
installation/cleanup and browser lifecycle consumers. Reconsider a shared
profile if multiple compositions or repeated adapter maintenance justify its
additional build ownership; neither the experiment nor this decision permits
arbitrary module loading.

## Decision, alternatives, and limits of the evidence

The [attachment research record](https://github.com/isaacperez/tabgrad/issues/43#issuecomment-5600702674)
compares its alternatives and describes the method, reported observations,
failed pilots, and independent challenge. Its original source and raw-result
packages were withdrawn, as recorded in the
[first](https://github.com/isaacperez/tabgrad/issues/43#issuecomment-5600700683)
and [second archive notices](https://github.com/isaacperez/tabgrad/issues/43#issuecomment-5600701544).
The surviving report is not a publicly reconstructible copy of those packages.
This limits independent inspection of every package-dependent empirical claim,
including functional and lifecycle results, not only performance. Withdrawal
does not establish that the reported results were false or revalidate them;
independent reasoning and later production evidence must be evaluated within
their own scope.

The
[approval record](https://github.com/isaacperez/tabgrad/issues/43#issuecomment-5600895653)
accepted that attachment contract. The
[observation decision under #52](python-observation.md) supersedes its waiting
and deployment choices while retaining the ownership boundaries below:

| Choice | Reason and cost |
| --- | --- |
| Host-owned interpreter attachment rather than an all-in-one initializer | Fits existing Pyodide applications and keeps JavaScript independent; the host is responsible for interpreter loading and cooperation. |
| Fixed session binding rather than global active-session switching | Makes ownership and stale references explicit; overlapping attachment or managed execution is rejected. |
| Existing opaque objects rather than a numeric handle table | Avoids a second mapping and its release rules in one realm; a serialized transport would need a separate representation. |
| Static Python source rather than a wheel installation path | Avoids an installer dependency; artifact consistency and transactional import cleanup still require an explicit owner. |
| Wrapper finalization plus session close rather than closing every expression temporary | Preserves ordinary Python use and escaping live values; cycle collection is not deterministic. |
| One request lifecycle for ordinary Python and asynchronous JavaScript observation | Preserves shared semantics without mandatory JSPI or a second Python calling convention; the managed Python GPU profile requires independent backend progress, worker placement and isolation. |

The report describes a probe of both object and numeric routes through real Tabgrad
JavaScript and WebAssembly artifacts, using Pyodide 314.0.6 in Chrome
153.0.8010.36 and Firefox 155.0. The intended compatibility oracle was PyTorch
2.14.0, but the probe did not execute official PyTorch. The reported successful
cases address the interoperation mechanisms, not production API parity or
performance superiority, and retain the evidence-availability limit above.
Forced collection in repetition tests does not establish normal
collection cadence; interpreter heap size is not total browser memory. No
absent-JSPI browser or general LLM workload was established by that evidence.

Reconsider the private transport when measured object/proxy costs or a required
serialization boundary justify another representation. Reconsider the managed
execution contract if concurrent sessions or escaped background tasks become
required behavior; adding a scheduler silently would change ownership. Changes
to Pyodide's proxy, import, or task facilities require renewed versioned
evidence. None of these conditions justifies duplicating tensor semantics in
Python or introducing an implicit numerical fallback.
