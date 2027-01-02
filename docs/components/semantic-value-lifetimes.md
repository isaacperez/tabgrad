# Semantic value lifetimes

A tensor can remain useful after the calculation that produced it has finished.
Keeping its numbers does not require keeping every earlier calculation alive.
Conversely, closing an input handle cannot discard numbers that a pending
calculation still needs. This chapter explains how the semantic lifetime owner
in [`src/runtime/runtime.ts`](../../src/runtime/runtime.ts) preserves both requirements. It is
for contributors changing execution or frontend ownership, rather than a guide
to calling the public tensor API.

The [semantic architecture](../architecture/semantic-state.md) distinguishes a
public tensor identity, a logical value and its physical storage. Here those
roles are represented by a public exposure's `TensorState`, its independently
owned `TensorIdentity`, a mutable numerical `TensorFamily`,
captured `TensorValue` metadata and a shared `StorageState`. The private
`tensor-family.ts` and `tensor-value.ts` separate semantic identity from captured
numbers. Numeric descriptors retain only a shared version counter, not a family
or its newer current value. The session's `MaterializationTable` keys
host or resident data by storage identity. Its backend allocation has a separate
release obligation.

## Who keeps a value alive?

The session accounts for one current numeric pin per live alias family (F),
each pure input occurrence or saved operand (R), and each accepted observation
or mandatory effect capture (Q). Multiple views share F; they do not add
independent numeric current pins. Captured values independently retain storage.
Payload-free writer outcomes (C) are separate control owners. A [history pin](derivative-history.md) protects the same logical value
and storage while owning no physical allocation. An
operation may consume the same input more than once; each input position owns
its corresponding reference. Releasing a handle ends only that handle's
ownership. The result of a lazy operation can therefore outlive its input
handles without losing the inputs it needs to compute.

A numerical descriptor gaining its first owner captures only pending or failed
writer outcomes. Successful publication is terminal and does not need a new
control reference. An already-owned descriptor keeps its acquired snapshot
until release, even if a writer completes meanwhile; retention and release
must traverse the same snapshot. Pending-only snapshots retain their reuse.
A delivered failure still belongs to subsequent captures: delivering its error
responsibility does not turn the captured failure into success.

Identity control replacement filters and deduplicates raw controls before
acquiring their references. An attachment or gradient acquisition that has
just made that capture installs it directly, without rebuilding it between
capture and installation. Installation retains the new snapshot before
releasing the old one. This immediate handoff does not authorize reusing a
snapshot across callbacks, history resolution or asynchronous boundaries.

An `OperationRecord` is an immutable description of admitted numerical work,
including its input values and definition. Shared storage's link to that producer is an owning
edge, not a permanent historical archive. The session removes the link when the
producer is no longer needed for execution. Neither removing that edge nor
releasing a handle changes the logical value's metadata or numerical meaning.

For example, consider a chain with no saved operands. Its intermediate
handles are closed while the final result is still pending. Before execution,
producer edges keep the chain usable. After successful execution has installed
the resident materializations, those edges are released. An intermediate with
another open handle retains its own stored result.
An intermediate with no remaining owner releases any
materialization it has; execution can also reclaim private scratch before
publishing survivors, as described in [CPU invocation storage](cpu-invocation-storage.md).
The final result does not retain the completed upstream chain.

## Recomputing a saved WebGPU square

A saved logical operand must remain available to its derivative. Its forward
allocation need not survive when the runtime can reconstruct the exact value
from an independently saved allocation. This choice belongs to the individual
invocation, after asynchronous preparation and before execution. Cached programs
and worker registrations contain no replay decision or captured allocation.

The runtime counts each [saved operand](derivative-history.md#edges-and-saved-values-have-different-lifetimes)
on its captured value. It considers a computed, contiguous WebGPU float32
multiplication with the same input slot twice. The output must be an
intermediate with at least one forward use and one save. Its value and storage
reference counts must both equal the sum of forward storage uses and saved
occurrences. An exposed result, view, additional request or other consumer
prevents this proof. The input must be its own storage origin, independently
saved, and retained by the invocation. Both captures must be current and
free of writer controls. Scalar projections keep their own lifetime policy.

The selection visits computations once in dependency order. Clearing an
output's retention bit also excludes it as the source for another replay.
The backend counts every storage use and can reuse the allocation only after
encoding the last one. Any other operation, dtype, device or failed ownership
proof keeps the ordinary retention decision. If backward has already consumed
the saves before admission, the resulting numerical owners count normally.

On successful execution the session keeps the square's immutable producer
and one physical pin on its captured input. Both forward operand references
retire normally. A pin keeps the original resident allocation available after
the last logical input reference retires, even if a derivative request is
still queued. Several squares can share that allocation. There is at most
one recipe and one pin per omitted storage. Neither increases the logical
owner allowance or changes the charged backing size.

A derivative that needs the value uses ordinary program formation and the
same float32 multiplication kernel. Saved-version errors still belong to
the derivative that executes. A pruned branch can therefore use a previously
captured operand after its family has moved to a newer version. Successful
replay or final release detaches the producer and drops its physical pin,
without releasing either forward operand a second time. A failed submission
does not install a new recipe or automatically retry an effect. The ordinary
request retains its dependencies through failure delivery and drain.

## Scalar-derived gradient projections

The runtime's incoming expansion owner creates a logical `TensorIdentity`
projection sharing the scalar `TensorFamily`; one-element results use ordinary
views. Empty/larger identities resolve their current numerical value through
`RuntimeSession` into an immutable dense expansion origin. Incoming zero-stride
and acquisition metadata remain independent of that physical value.

The family holds weak reusable eligibility metadata and at most one optional
ordinary value pin. Captures hold only weak family/source references and the
shared version counter, so an old captured expansion cannot retain the family's
latest mutable graph. The runtime activates the producer's input references
when the previously unowned origin gains numerical ownership. Backend
materialization admits/replaces the optional pin using the normal owner budget.
Final retained projection retirement clears metadata and releases that pin;
view bases and gradient associations count as retained semantic identities.

Invocation admission retains an eligible expansion output for a possible later
capture while execution is pending, even when the optional pin is omitted.
Cache eviction belongs to materialization/retirement and their cleanup handlers;
merely taking a numerical capture cannot perform fallible backend eviction.
The [primary scalar-alias contract](../architecture/sum-gradient-aliases.md)
explains the observable relationships and accepted last-size retention cost.

## Releasing an owner must release its references

Ordinary dependency release detaches the producer before releasing each input
reference. A [replayable square](#recomputing-a-saved-webgpu-square) keeps
its immutable record for later execution but retires the same input references
at forward completion. Detaching that record later releases only its physical
pin. Operation-record accounting tracks the records still attached.

The session removes a value from its live set when its final logical reference
disappears. A resident allocation can be released once both the shared-storage
reference count and the physical replay pin count reach zero.

This ordering matters even if an application retains a closed tensor handle.
The handle can still reach its value object, but that object must not keep a
released producer chain alive. Removing entries from a live-value table alone
would not remove references held by other JavaScript objects.

A pending graph can be much deeper than the JavaScript call stack. The session
therefore follows final-owner release with an explicit worklist rather than
recursive calls. Each entry means "release one owning reference", not "visit
this value once". When another owner remains, traversal stops at that value.
When the shared count reaches zero, the session releases any unpinned
allocation, detaches its producer and schedules any remaining owning inputs.
Inputs are inserted in reverse order so that processing remains
depth-first and left-to-right.

This distinction is essential for shared graphs. Two input positions may refer
to the same value, and both references must end. A set of already visited values
would incorrectly suppress the second decrement. Conversely, an independently
retained ancestor must remain usable: releasing a dependant is not permission
to detach that ancestor's producer while its other owners still need it.

Successful materialization preserves the computed value's remaining owners.
All returned resident materializations are installed before completed input
edges are released.
Final-handle release, session close and observation retirement use final-owner
release; none needs a separate traversal policy or a graph-depth limit.

Physical release is fallible, but an exception must not abandon independent
logical responsibilities. Each retirement walk records release failures while
finishing the remaining input occurrences. A handle also retires its ordinary
value even if releasing its derivative history fails. Completed-program cleanup
attempts every completed input release before reporting failures. An earlier
allocation release failure cannot skip later edges. Saved history pins follow the
same rule in their [own owner](derivative-history.md).

The association is removed before its backend release attempt. Logical
bookkeeping therefore cannot be used to retry that same allocation or claim
that physical release succeeded. Errors remain observable under the
[public close contract](../javascript-api.md#create-compute-observe-and-release);
the backend still owns physical accounting and its terminal close. This rule
does not authorize continuing numerical execution through invalid backend state
or suppressing a reference-count invariant violation.

The `liveOperationRecords` diagnostic counts producer records still owned by
storage records, not all operations ever performed or all materialized result handles.
Successful materialization can reduce that count while result handles remain
open. Diagnostics describe logical ownership; checking actual graph references
is a separate requirement when verifying retention.

## Failures do not all end the same lifetime

An execution failure leaves an unmaterialized, still-owned result dependent on
its inputs. The session retains those producer edges so another observation
still has the computation it needs. Closing the final owner releases them.
A readback failure occurs after materialization, so it does not restore the
already released producer history. A later observation can copy the resident
result without rerunning the producer.

A cleanup error after successful materialization is different from a failed
kernel: the published resident associations remain, and completed producers
stay detached. That observation reports the cleanup error with its invocation
context rather than pretending numerical execution never completed. It does
not rebuild already retired edges or automatically retry physical cleanup.

Causal provenance is stored separately from owning edges. An observation error
can retain its immutable executable program and operation information without
retaining the occurrence-specific tensor graph. The
[runtime observation component](runtime-observation.md) explains request pins,
queue retirement and session drain; those pins protect accepted work even if
its public handle closes before completion.

## Costs and extension boundary

Every family current, numerical input occurrence and accepted request owns a
value reference and contributes one shared-storage reference. A shape-only alias
adds a semantic identity with a strong base-identity occurrence and optional
derivative entry; it has no additional F pin or numerical producer. Closing a
base exposure therefore cannot destroy a sibling. Semantic base identities can
remain owned even after their public exposures close.
Each identity also records its structural root, derived once from its immediate
parent's root or itself. Copy and current-history rebasing consult that root
without walking the chain again. This adds one reference slot per identity;
the root is already reachable through the unchanged base chain. It adds no
semantic owning occurrence. Retention, retirement and cycle collection still
follow their existing immediate-parent relationships.

Tracking checks preserve own tracking, root and clean-history fast paths. A
dirty view with negative tracking initially walks its immediate ancestry. Only
a complete negative walk records that the existing nonroot ancestors are plain:
their parent links are immutable, copy can promote only the structural root,
and gradient reset can only deactivate tracking. Later dirty checks reuse that
fact and read the current structural root's tracking. The root read remains
necessary even without a numerical version advance, because tracking metadata
can change before a write commits or a reset fails. A false root alone proves
nothing about a tracked intermediate. Queries do not resolve or consume history.

This adds one boolean initialized per identity, a dirty-path check, one write
after the first negative traversal and constant own/root reads on later hits.
It adds no references, semantic owners or cache registry; a single dirty query
still pays the full walk. The fact survives numerical writes without an
invalidation scan. These are structural-work bounds, without a total latency or
physical-memory claim. Unproven positive ancestry and derivative-history work retain
their existing costs. Any future promotion of an existing nonroot identity or
reparenting must revisit this proof before reusing the fact.

Storage retains its original value descriptor to preserve the producing
operation's shape and provenance during formation, even when that original
value has no owners. This is one descriptor per live storage, not a retained
history. The live-value diagnostic counts values with semantic owners.

Shared producer input references retire once after successful publication, even
when several aliases remain. No alias scan is needed to publish materialization
or determine whether the last storage owner has disappeared. Saved derivative
operands add references at these same semantic owners; physical allocation and
completion remain backend responsibilities. Same-device copy moves the family current/version once at admission while older R/Q
pins retain immutable backing. Publication releases no second F pin. The
[copy reference](../reference/tensor-copy.md) defines the finite capture budgets.

For a release that reaches `V` newly unowned values and `E` input references,
semantic bookkeeping takes `O(V + E)` work. Each producer detaches once, and
each owning input position is processed once when its reference retires.
The temporary worklist takes at most `O(E + 1)` reference slots and the host
call stack is constant with graph depth. A retained owner forms a boundary:
the traversal does not descend into its still-owned producer. The worklist is
local to the release call and is discarded when that call ends; it is not a
session history or a numerical allocation cache.

Numerical reference release does not scan unrelated session values, move numerical data or
dispatch a kernel. These bounds describe semantic traversal, not the backend's
physical deallocation cost or the time the JavaScript garbage collector takes
to reclaim unreachable objects. Materialization release is
still delegated to the backend; this lifetime rule does not implement
within-program allocation reuse or make a claim about total process memory.

Gradient associations add owning identity occurrences and can form cycles
through views, history or other associations. The runtime coalesces collection
after exposure/association retirement only while associations exist, and flushes
scheduled work at diagnostics and shutdown. It marks public exposure roots,
strong base/gradient occurrences, nonleaf history owners, history input edges
and strong leaf endpoints; weak nonleaf hooks and canonical lookups are excluded.
It then scans identities and breaks unreachable associations before ordinary
iterative retirement. A full trace costs `O(I + H + E)` for the identity
registry, reachable history and owning edges. Plain inference without
associations schedules no collection. Request and effect pins remain
independent until physical drain.

A queued collection keeps its place even when the first loss is harmless.
Further losses can join it before the next observation. The runtime skips
marking only when it can rule out a newly unreachable gradient owner.
An exposed identity and its current gradient remain reachable. Each target
counts the gradient slots pointing to it from directly exposed identities.
Opening the first handle adds one, closing the last removes one, and replacing
the slot transfers its contribution. Support never propagates through a
second slot, so a hidden cycle cannot count itself as a public root.

At zero references the runtime checks the children it already releases.
It can inspect the inputs of a uniquely owned recipe once on retirement.
For shared recipes it records uncertainty without scanning inputs on each
loss. If history survives an unresolved loss, the runtime traces. Publishing
a gradient on a hidden owner or losing support for a hidden gradient owner
or view base can also require a full trace. Scheduled collections during
retirement or differentiation always trace, as does shutdown. A trace during
differentiation also requires the next scheduled collection to trace, since
the calculation can lose its temporary roots during cleanup.

Direct support needs constant space per identity and per session, and
constant work per changed slot or exposure. Repeated losses behind a hidden
intermediary can still cause repeated global traces. The internal semantic
diagnostic reconciles identity references with owning occurrences and counts
consumed notifications, including those that skip marking. Visited identities,
recipes and edges measure marking work separately. These counters do not
change public diagnostics.

The rule follows ownership rather than an operation name or input shape. Other
semantic owners, such as derivative history, must retain the values and facts
they actually need under the [architectural lifetime contract](../architecture/memory-and-performance.md).
Forward completion is not permission to discard an independently owned saved
value. That distinction permits reclaimable execution records without treating
every historical operation as a permanent owner.
