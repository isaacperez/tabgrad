# Derivative history ownership

Contributors changing differentiation or storage need to distinguish an
execution dependency from a derivative dependency. A forward multiplication
needs both input values to compute its result. After that result is stored,
execution can release its producer inputs. Its derivative may still need one
of those input values, however, even if the public handle has disappeared.
Keeping the whole forward graph would preserve too much; keeping only its
result would preserve too little.

`DerivativeHistory` in
[`src/runtime/autograd/derivative-history.ts`](../../src/runtime/autograd/derivative-history.ts) owns the separate
dynamic history required by the
[autograd architecture](../architecture/autograd-and-training.md). Canonical
operation definitions bind their local recipes from
[`src/runtime/autograd/derivative-recipes.ts`](../../src/runtime/autograd/derivative-recipes.ts). History owns
traversal and saved logical pins; it does not interpret operation names or own
numerical memory. The runtime supplies ordinary operations and handle cleanup.

## Edges and saved values have different lifetimes

An ordinary nonleaf semantic identity owns one history node. Public exposures
own that identity independently. A true leaf's dormant entry is non-owning;
each live leaf endpoint strongly owns its accumulator identity. A tracked operation's node owns
one edge for each tracked input occurrence. An edge preserves that input's
derivative identity and shape, even after its public handle closes. It does
not preserve the numerical input. Repeated operands own repeated references;
release decrements every occurrence through an iterative worklist.

A numeric SGD reset can disable a leaf while older graphs still reference
its accumulator. New inputs, including rebased views, use only active history.
If a recorded copy promotes the tensor, its identity owns the copy recipe.
The former accumulator releases its strong link and shares only the state
needed to distinguish a moved leaf from a disabled one. A strong link here
could form a cycle through the copy's own source without any gradient slot
to detach. Default backward visits the endpoints bound by its graph and
checks this state when the endpoint runs, preserving earlier contributions.
A rebased view with no active input still ends a valid path. Backward must
run its upstream saved-value checks and retention hooks even when no leaf
receives a gradient. Explicit inputs continue to select their current entries.

Advertised tracking and a derivative entry are distinct. A no-grad-created
tracked view has no normal entry; runtime admission reports that view as an
invalid derivative output or unused input. An active operation involving it
can own a real recipe with all-null input edges. Such a node is a valid
derivative cutoff, not a fabricated leaf accumulator. Admission decides when
to record; `DerivativeHistory.record` preserves the admitted recipe even when
no input edge exists. The [recording reference](../reference/gradient-recording.md)
owns the observable scope/view contract.

A saved operand is a separate logical value pin on either supported device.
On WebGPU the session protects the required allocations through the ordinary
backend ownership boundary. History never owns physical buffers itself.
For `x * y`, differentiating with respect to `x` needs `y`. Differentiating with
respect to `y` needs `x`.
If only `x` tracks, the node saves only `y`, including when `y` is nontracking.
Addition, sum and views save no numerical operands. Thus an edge can survive
forward completion while its old payload is correctly reclaimed.

The session counts saved occurrences separately within those logical pins.
For a [replayable WebGPU square](semantic-value-lifetimes.md#recomputing-a-saved-webgpu-square)
it can preserve the captured input allocation instead of the square's output.
History keeps the same descriptors, version checks and consumption order.

The following relationships are ownership references, not numerical copies:

```mermaid
flowchart LR
    Handle[Tracked handle] --> Node[History node]
    Node --> Input[Input history node and shape]
    Node --> Pin[Required saved logical value]
    Pin --> Storage[Shared storage references]
    Storage --> Materialization[Opaque materialization association]
    Materialization --> CPU[CPU-owned allocation]
```

The runtime adds a saved pin to the same value and shared-storage reference
counts used by execution owners. During CPU invocation admission, that pin
therefore prevents scratch reuse of a still-needed saved value. The CPU
allocator remains the sole owner of physical storage. Forward materialization
can detach its ordinary producers because the independent pin has already
protected the saved payload.

History references belong to handles and history edges, separately from
numerical value references. Saving a value does not recursively retain that
value's history. This avoids ownership cycles and prevents a numerical consumer
from accidentally extending an unrelated derivative lifetime. Whole-storage
aliases continue to use the ordinary
[semantic lifetime rules](semantic-value-lifetimes.md).

## Validate, traverse and transfer ownership

Functional differentiation follows the
[Per-node contract](../architecture/cpu-gradient-state.md#progress-and-failure-belong-to-executing-nodes).
The [versioned evidence](../compatibility.md#functional-failure-progress) bounds
its correspondence with native scheduling and failure progress.

The runtime first validates handles, session, tracking, argument forms and seed
shape. History then builds an iterative input-before-output order and marks
nodes that can lead to requested inputs. It checks connectivity before any
derivative admission; saved-state checks wait until the owning recipe executes.
An intermediate can be a requested result and still forward contributions to
another requested ancestor. Merely reaching a requested node does not imply
that every ancestor must execute.

Selected incoming edge occurrences establish readiness counts. A private
maximum heap prioritizes ready leaf endpoints, then the newest created ready recipe, matching the pinned native
sequence priority without executing a shared predecessor too early. Node
sequence is session-local metadata, not a numerical or storage owner.
Traversal asks each bound recipe to produce one contribution for each
needed input edge. Contributions meet through ordinary pure addition. Every
temporary and returned tensor is nontracking. Temporary handles retire when
their traversal use ends; admitted numerical producers keep the values needed
for later execution. Requested inputs receive independently owned
result occurrences, so closing one cannot invalidate another. Matching-shape
passes retain incoming equivalence and view provenance; shape restoration
creates a real view. Whole-view copy's source contribution owns a dense
version-zero clone in its source shape. Resolving a modified ordinary view
creates a version-one base contribution: nonempty results are no-grad views,
empty results are plain. These choices are governed by the
[gradient result identity contract](../architecture/functional-gradient-identity.md);
the runtime supplies the clone/rebase operations through ordinary value owners.

After its successful construction, each traversed multiplication releases all its
saved pins and marks its saved state consumed. The new pending derivative
operations now own their numerical operands. Payload-free pure/direct-copy history remains usable; traversed view-copy
history is consumable without saved payload. Every save of an executed node is
version validated before its recipe admits work, including pruned input positions.
Cutoffs do not execute their ancestors. Node controls capture relevant writers
and every returned gradient also retains root/history/seed controls, separately
from numeric saves. A construction failure closes newly created handles while
preserving consumption by earlier successful recipes. The failing recipe keeps
its saved state. A later backend failure belongs to ordinary observation: retained
results keep retry dependencies, and closing results releases them. Session
close also releases handles and history before draining accepted numerical
requests, whose own pins preserve work already admitted.

Saved-pin retirement first removes each pin from history accounting, then
attempts its ordinary value release. A release failure does not abandon other
saved pins or history edges. When one recipe succeeds, all of its saved owners
are logically retired and the recipe is marked consumed even if physical
release fails. Independent work and cleanup still receive their attempts.
Already retired pins must not
be reused as though construction had failed before consumption began. The
cleanup failure is reported, and newly constructed result handles are closed
instead of being returned. When a later semantic error also occurs, that error
precedes collected cleanup failures in the aggregate. Temporary and result
handles are retired per occurrence, including repeated operands and requests.

## Compact gradient precision and ownership

The logical receiver's dtype sets the precision of an incoming contribution
after the operation's recipe restores the receiver shape. A wider temporary
can remain wide during a recipe's reduction. The edge then converts on the
same device if the contribution dtype differs from the receiver's. Shape-only
views and equal-dtype reception avoid a numerical conversion. The seed must
match the output dtype before traversal. Accumulation rounds each stored
compact contribution and shares the existing gradient identity, version and
writer machinery. Public copy and SGD have independent type admission.

The [reference study](https://github.com/isaacperez/tabgrad/issues/563#issuecomment-7435418256)
used PyTorch 2.14.0 on Apple Silicon CPU (one thread,
`08187d9e0fba026dc8217405802ab5381dc88d90`). A single final float32
conversion changed fan-in results: compact rounding returned zero for
three cancelling contributions where global float32 accumulation returned
one. Rounding after each step in wider storage preserved those values.
In a prototype with 2,097,152 elements and eight existing contributions,
compact backing required 40 MiB versus 52 MiB for rounded wider backing,
including shared inputs. Those measurements exclude runtime scheduling,
browser memory and driver memory. They establish the storage tradeoff for
that fragment. Timing depends on the kernel and device.

Reception applies a recipe's own numerical rule. A compact input broadcast
across a varying axis can need a reduction in PyTorch's order. Cancellation
tests distinguished that order from Tabgrad's existing exact WebGPU sum.
Even rank-only broadcasting can differ from a view: a singleton receiving
sum turned negative zero into positive zero while a true view preserved the
sign. Compact addition requires an exact shape for each tracked operand.
New [selection](../reference/python-tensors.md#select-with-a-boolean-mask)
signatures give receiving the output dtype and the pinned PyTorch CPU
order. The common edge casts the received contribution to the branch dtype.
Compact [index selection](../reference/python-tensors.md#select-values-along-an-axis)
also keeps its operation-specific rounding boundary for repeated indices.
Optimizer writes have independent type admission.
See the [public compact gradient contract](../reference/backward-gradients.md#compact-floating-point-gradients).

## Costs and extension boundary

Differentiation reserves owners, backing bytes and pending effects before
creating its seed or consuming history. Each frozen recipe binds a validated
`DerivativeResources` declaration: input arity, local owner/container slots
per contribution, and local backing copies per contribution. These are
reviewed conservative bounds, not an operation count or a runtime proof of an
arbitrary callback. History validates the passive own-data binding before it
acquires edges or saves, including calls whose later functional quota check is
intentionally omitted. An accessor, mutable or missing binding is rejected.

The local domain is the receiver shape for ordinary recipes and the complete
output shape for pointwise local recipes. The pointwise adapter composes its
receiving payload and ordinary capture/restoration costs. Static declarations
and already-captured immutable shapes suffice; no per-edge resource record,
numerical copy or executable cost callback is required. A construction with
an intermediate outside that domain needs an explicit proved extension.

The session owns actual selected edge occurrences `L`, combines
`C = L - M + 1`, and receiver effects `E`, for `M` selected nodes. It sums
declared local slots into `A` and family receiving/restoration slots into `G`.
It ordinarily reserves `S * (controls + 1)` owners, where
`S = max(20M, A + 4C + 8E) + G + requestedAllowance + 10`.
The requested allowance is four per functional result or ten per backward
input. These are conservative reference occurrences, not payload bytes.

The fixed transient allowance includes room for the first undelivered
publication failure. A checked call protects its admitted bound through
seed construction, traversal and synchronous cleanup. Both functional
results with controls or effects and persistent gradients use the same
[session ownership rule](../architecture/cpu-tensor-updates.md#protect-mandatory-ownership-until-publication).
Optional expansion pins spend only the surplus, even when a numerical
dependency is absent from the selected history. No additional walk over
saved numerical producers or completed writers is required.

The recipe authorizes one synchronous contribution per selected call.
Queue advancement alone cannot identify it. A replacement tensor method
can run arbitrary operations, so its control captures require independent
surplus even if it simply forwards to the original method. A repeated or
deferred invocation of a recording-mode callback also pays independently.
These checks preserve dispatch and can refuse an extra capture at a boundary
where an unmodified recipe fits.

Current recipes have at most four local slots per selected contribution;
pass/view, expansion, binary numerical capture and rebase fit the established
primitive proof, including its shared transient borrow allowance. Their binary
topology has `L <= 2(M-1)`, `C <= M-1` and `E <= M`, so `A+4C+8E <= 20M`.
The floor therefore covers the current local slot demand. For a
compound or higher-arity recipe the independently proved local declaration
and actual topology must cover demand; the twenty-slot floor is a preserved
policy, never a fallback for an unproved construction.

Backing bytes remain separate. Let `P` be the sum of selected node payload
sizes, `W` the sum of selected edge receiver payload sizes, and `R` the
output payload size, using each dtype's storage width and rounding each
payload up to a four-byte boundary. Reserve `max(5P, 2W + R)`, plus a
generated seed when required. For each selected edge, local construction and
family reception declare backing demand `B`. Charge the excess above one
receiver-sized backing outside that maximum. A cast reserves its destination
while keeping the source alive. For float32, this is the same bound as
`max(20P, 8W + 4nout)` expressed in element counts.
The base pays for one receiver-sized contribution, combines and prior gradients.
Current exact multiplication adds no excess; nonexact pointwise multiplication
adds exactly its output-domain product. A two-product local construction
charges both backings rather than assuming a single product. Restoration
views add owners, not another backing. Unsafe accounting rejects before
consumption; it is not saturated into an accepted estimate.

An owner rejection can instead use `S * (controls - E + 1) + 4E`, where `E`
is the planned receiver-effect count. Old pending or failed controls still
multiply the temporary-container bound. The four references per new effect
include retain-before-release overlap. Each device requires its own isolation
proof after ordinary argument normalization. Both require an empty request
queue, no active advancement, no formation or publication hooks, and original
runtime and writer-ledger dispatch. Descriptor checks avoid calling replaced
methods and getters.

On CPU the backend dispatch must also be original and all selected nodes
must be float32. The selected recipes must be the exact source-proven canonical recipes
or immutable pointwise bindings of those recipes. The adapter's private
provenance and frozen shared methods establish that binding; copied metadata
or resource numbers cannot qualify a different callback. The CPU must already
be prepared, or the selected plan must preserve host
aliases: a host seed, only current pass/identity/copy recipes, no contribution
combines and no prior receiver gradients. Qualification never prepares the
backend or drains requests.

WebGPU uses the smaller bound only for backward with an implicit seed and
no enclosing derivative reservation. A deferred scalar qualifies on the
same terms as a resident scalar. Materialization of its numerical dependencies
can start during acquisition, with optional pins limited to the surplus
described above. All tracked inputs of each selected node must participate.
Matrix multiplication, total sum and canonical pointwise recipes that compute
new contributions (multiplication and mask selection) qualify. This excludes
pass-through, view and copy histories. The same test applies across supported
dtypes. Receiver reductions and casts still pay their declared owner and
backing costs. Each destination must be a live true leaf with an empty slot,
its own current entry and a single incoming edge. Every reachable leaf has
at least one such edge, so equality of leaf-edge and destination counts
excludes repeated leaf inputs. Intermediate contributions may still combine.

Pending copies disqualify the call through physical retirement. A failed
write already bars backward, and the control bound must contain only the
planned effects. References to published successes still count in the live
baseline. Fresh captures omit those successes, so a completed optimizer
step can leave references on parameters without multiplying the next bound.

Each new acquisition first captures its numerical source and prerequisites.
Only then does it install
the writer on a separate gradient identity. Neither sharing immutable storage
nor closing the incoming handle propagates that identity. Leaves have no
outgoing derivative work, no intermediate is a receiver and backward returns
no handles. Thus each writer has one identity capture even if all effects
suspend. The existing four-reference allowance covers it. The ordinary slot
bound already includes the association, source pin, request lease and failure
responsibility per effect. A failed prefix can publish fewer acquisitions,
and later observations and updates have their own admissions.

The runtime checks the original history, tensor, executable program,
request, ticket and backend methods and accessors. This includes class
dispatch during eligibility itself, since a custom `Symbol.hasInstance`
could change a previously checked receiver. Active retirement and readback
hooks disqualify a call. Local device, queue and command encoding
must keep their original dispatch, including warm pipelines that can run
before the first suspension. A published local observation can still hold counted pins until
its asynchronous drain releases them. Connected availability checks can
advance shared completions synchronously, so the request leases and transport
ledger must both be empty. Completion, port and progress dispatch must be
original, since even the first request can fail before it drains. The
runtime also checks that error construction and propagation cannot invoke
overrides of `TabgradError`'s inherited `name` or optional `cause`.
These checks assume the ordinary browser and JavaScript intrinsics. No wait,
queue reordering or change to mandatory failure delivery follows admission.

The smaller bound is considered only when the original owner estimate rejects
and the new owner and unchanged byte estimates fit. Already-admitted calls do
not inspect eligibility; uncertain dispatch or plans retain the original
reservation and execution path. Potential rescues add a selected-plan
recipe-isolation scan; cold host plans also need their existing host-alias
scan. Neither runs on already-admitted calls. This refinement establishes
neither universal linear ownership nor a timing or process-memory guarantee.

For `V` history nodes and `E` edges reachable from the output, planning uses
`O(V + E)` work and metadata. It traverses history metadata to establish
connectivity but admits numerical work only on paths to requested inputs.
Traversal admits a bounded number of operations per selected edge. Readiness
counts use `O(V + E)` metadata; selecting ready nodes costs `O(V log R)` for
at most `R` simultaneously ready nodes. No global sequence sort replaces
dependency readiness, and the worklists do not survive the request.
Saved payload scales with the operands required by live multiplication recipes,
not with every historical tensor. Aliased saved operands may share storage;
pin counts are not byte counts. Release uses constant host call-stack depth.

`liveDerivativeNodes` counts owned history nodes, including live leaf endpoints;
a dormant leaf entry without history-edge owners is excluded.
`liveSavedValues` counts saved operand pins, including repeated occurrences.
Neither counter is a cumulative log. `liveTensorValues`, materialization and
allocation diagnostics continue to measure their respective runtime and CPU
owners. Closing all relevant handles and requests must return live counts to
zero; reserved allocator capacity and WebAssembly memory can remain pooled.

A further derivative recipe belongs to its canonical operation definition.
It identifies required saved operands, binds its proved passive construction
declaration, and emits operations through the existing runtime interface.
Two products and two borrowed saved exposures can, for example, conservatively
declare twelve local slots and two backing copies per contribution without
retirement credit. This internal representation example does not add a public
operation or establish its numerical compatibility. Every new declaration
needs source and conformance evidence, including failure prefixes; it does not
grant the control-isolation refinement on either device. History traversal,
storage pinning and backend ownership do not depend on the operation's name.
A rule requiring another numerical
primitive would additionally extend the ordinary admitted vocabulary and its
backend capability profile; mutation versions use the independent shared counter under the
[persistent update contract](../reference/tensor-copy.md). The supported specialization is described in the
[functional API reference](../reference/functional-gradients.md).

Persistent gradient state belongs to the semantic tensor/effect owners under
the [gradient-state contract](../architecture/cpu-gradient-state.md).
Traversal delivers each ready incoming contribution before validating its
recipe. Backward validates selected nonleaf recipes even when ancestor numerical
contributions are pruned; functional cutoffs do not. Retention hooks weakly refer
to nonleaf identities and move only when the identity's derivative entry moves.
The runtime owns native incoming identity/layout provenance, conditional
acquisition, leaf mutation, nonleaf replacement and mandatory writer effects.
Their public boundary is the [backward reference](../reference/backward-gradients.md).
