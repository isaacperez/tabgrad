# Forming an executable program

This chapter is for contributors who need to understand how a demand for one
tensor becomes finite backend work. Recording operations establishes a graph:
each pending value refers to the inputs needed to compute it. A backend does
not need the whole session's graph, public tensor handles, or the history of
unrelated calculations. It needs a description of the work selected by this
demand and the data bound to that particular invocation.

[`formExecutableProgram`](../../src/runtime/program-formation.ts) owns this
transformation. The session calls it from the
[observation path](runtime-observation.md), before backend preparation and
execution. The [representation architecture](../architecture/internal-representations.md)
explains why semantic values, executable structure and physical execution are
separate descriptions. This chapter explains the concrete formation boundary,
not a second scheduler or a public tensor API.

## Inputs and the two parts of the result

Formation borrows a demanded value and a materialization lookup. A
materialization associates shared logical storage with host data or an opaque resident
backend allocation. The session owns those associations and the value graph;
formation neither releases them nor copies tensor payloads. Operation admission
has already validated the graph. It is acyclic and stable throughout this
synchronous call; formation is not a parser for arbitrary external graphs.

The result separates reusable description from invocation-specific references:

| Result | Meaning and consumer |
| --- | --- |
| `program` | An immutable `ExecutableProgram` containing numbered logical slots, metadata, dependency-ordered computations and diagnostic provenance. The backend consumes this structure. |
| `bindings` | Host arrays or resident allocations associated with input slots for this invocation. These payload references do not enter the program. |
| `valuesBySlot` | The original semantic value associated with each slot, allowing the session to publish returned allocations to the right owner. |
| `newlyComputed` | Selected computed values in dependency order, allowing the session to release producer dependencies after successful materialization. |

A **slot** is a local integer identifying one value in this program, not a
memory address. Program metadata and provenance are frozen copies. Keeping the
program therefore does not keep the invocation's arrays, allocations or
semantic graph. The accompanying maps do reference invocation state and must
not become a persistent program cache.

Each logical slot also names a canonical `storageSlot`. An alias retains its
own shape and view provenance but points to the originating storage slot.
Formation visits that origin once and emits any pending numerical producer
once, regardless of the number of selected aliases. Alias slots have source
`alias`, no payload binding and no numerical computation. The origin preserves
the producer's original shape and provenance; reshaping its result does not
rewrite the meaning of that producing call. The program declares its selected
execution domain; device buffers and backend instances remain outside it.

Each slot preserves the complete admitted shape, including scalar rank and
dimensions after a zero. Formation does not infer dimensions from a payload or
collapse a shape to its first dimension. The semantic helpers in
[`tensor-shape.ts`](../../src/runtime/tensor-shape.ts) own dimension validation, element
counting and exact shape comparison. Runtime admission validates and copies
external dimensions once; formation and the backend consume admitted metadata.
The [shape concept](../concepts/tensor-shape.md) explains why equal payload sizes
do not imply interchangeable shapes.

The executable format is version 12. Reconstructing pointwise addition or
multiplication applies the same registered family shape policy as admission,
checks the complete inferred output shape, and retains distinct output storage.
Internal `reduce-f32` computations express a same-rank keep-dimension receiving
result. Argmax instead captures a normalized axis or a whole-input marker,
plus a dimension-retention flag. Index selection captures a normalized axis and
two ordered inputs. Reconstruction checks the axis, index rank, result shape
and distinct storage. Its derivative takes the incoming gradient and saved
indices. Reconstruction checks that the incoming gradient has the shape the
selection would produce from the declared result shape. Both computations
validate index values when the backend executes them. Logical shapes determine
the relation, while backend preparation derives private coalesced packets.
No physical strides, tensor payload or arbitrary frontend callback enter the
serialized program. Views restore a reduced result's original rank separately.

`ExecutableProgram` also derives frozen `inputUseCounts` from its selected
computations. Each input position contributes one use, including repeated
positions referring to the same slot. The runtime and backend share these
structural facts; they do not include current owners. The
[CPU storage contract](cpu-invocation-storage.md) explains how fresh runtime
retention and actual kernel completion combine with those counts.

The program separately aggregates numerical input occurrences into
`storageUseCounts`. Logical uses still identify which shaped operand the
computation consumes; storage uses identify the shared bytes that must survive
those physical accesses. A metadata alias itself contributes no physical use.
Each backend consumes the aggregate counts rather than retiring aliases
independently. For whole contiguous views every alias covers its storage's full
extent, so contiguous kernels can use these associations directly.
Non-contiguous execution would need access/layout facts on logical operands
and backend support for them; it would not erase logical shapes or make the
shared storage owner depend on an operation's axes.

## Type relations and physical eligibility

[`operation-types.ts`](../../src/execution/operation-types.ts) binds each finite
numerical kind to an immutable tensor type policy and its coefficient contract.
A fixed policy describes the ordered input types and result type. Operations
with the same relation share that policy; a different result or coefficient
keeps its own explicit binding. This is independent of shape laws, payload
encoding and allocation. The [typed-tensor architecture](../architecture/typed-tensors.md)
explains those distinctions and the accepted extension boundary.

Semantic admission resolves this relation before creating history or retaining
operands. Internal coefficient addition, receiving reduction and expansion use
the same facts. Reconstruction validates all values, including binding-only
programs and aliases, then checks every computation's input/result relation.
Slot projection reads the existing value table without making operand copies.
Neither a registered dtype nor a valid shape alone admits a numerical kind.

CPU and direct/connected GPU preparation and execution check the declared
signature against backend capabilities before compilation, uploads or tensor
allocation. The connected worker reconstructs a full definition at its
transport boundary and can resolve a registered reference to that validated
definition in the same generation. These checks do not move computation,
acquire another backend or change submission and drain ownership.

Numerical kinds identify the dtype-specific signatures. When operand category
affects promotion, admission resolves the computation dtype as part of the
specialization. The executable identity retains that choice and reconstruction
validates it against the numerical signature. Scalar comparisons carry two
checked words in the selected comparison format, outside the tensor value
table. GPU preparation adds the dispatch
layout, while each backend instance owns its device generation and feature
domain. Tensor shape remains invocation geometry and cannot grow the pipeline
cache. A new numerical specialization requires an admitted kind and a physical
implementation in addition to the registered storage format.

Gradient state, default gradient assignment and persistent copy have explicit
float32 policy bindings at their existing runtime admission owners. Assignment
is not a universal rule for a future configurable gradient dtype. Implicit
seeds, zeros, derivative reservations and update proofs retain their float32
domain; protocol words and private accumulators keep their independent widths.
The float16 pointwise domain uses those shared contracts without introducing
mixed-type derivative traversal or changing the float32 state policies.

## Rebind a managed WebGPU definition

A managed session looks for an existing definition when the demanded root
owns its storage, has a pending producer and is not resident. The final
operation kind only selects candidates. Starting at the result slot, the
guard walks the current graph backwards through the candidate's ordered
inputs. It checks every slot's dtype, device, layout, shape, provenance and
storage relation. It also checks the producer kind, provenance and captured
parameters, including coefficient bits, matrix orientation, reduction and
selection axes, dimension retention and both scalar comparison words.

Repeated uses of a slot must reach the same current value. Conversely, two
distinct slots cannot bind one current value. A resident input ends traversal
even if its producer is still reachable. A mismatch discards the tentative
correspondence before backend work begins. If no candidate matches, the
ordinary traversal below creates and validates a new definition.

On a hit, formation rebuilds the maps and computed-value list in the original
dependency order. The current invocation supplies host data or resident
allocations and captures retention just before execution. For example, an
SGD update can change every weight while leaving the definition reusable.
Changing a captured coefficient requires a different definition.

Only immutable definitions enter the session's recency-ordered table. It
uses the [same metadata limits](webgpu-worker-connection.md#register-a-recurring-definition)
as the connection tables with independent accounting. Closing the session
releases the table. The bound limits how many candidate walks a miss can
require. Each walk can visit the whole candidate and needs temporary slot
associations proportional to its size.

## Form an independent prefix of pending writes

A producer can identify a synchronous run of admitted writes with the same
boundary token. It flushes the queue before returning or propagating an
admission error. Only the FIFO head can select work. The
[selection rule](../../src/runtime/independent-writes.ts) looks at up to
eight adjacent requests with that token. An intervening observation, another
producer or an ordinary request ends the run. There is no timer or wait for
future calls.

Each source must be a fresh result with all operands resident on this
backend and its prerequisites successfully published. Check both captured
whole-storage identity and version counter. Different families can share
one allocation, and repeated writes to one family can replace its storage.
Multiple reads may share a value. A write conflicting with another member's
reads or writes ends the prefix.

Formation visits these roots in order using one slot map. Each computation
has its own output. The first root remains the primary result and the other
outputs have independent owners. Grouped definitions bypass single-root
rebinding. Ordinary immutable program and transport limits still apply.

The [physical planner](../../src/backends/webgpu/kernel-dispatch.ts)
charges each aligned output and its dispatch packet. Only dense and pointwise
plans with known costs qualify. Plans with scratch or separate validation
stay individual. The sum of costs less the largest member must fit both
1 MiB and the remaining update backing allowance. The largest operation
would have to run even in isolation. For eight 64 KiB outputs with 16-byte
packets, overlap costs at most 458,864 additional bytes. This budget limits
additional allocations in one invocation. It does not measure total device
memory. Pending submissions or uncertain completion prevent grouping.

The count bound limits the cost of checking hazards and rebuilding a
shortened prefix. With bounded operation metadata, planning a run takes
linear work and bounded temporary space. A singleton uses ordinary formation.
See [write publication](../architecture/cpu-tensor-updates.md#shared-physical-completion)
for the lifetime of the resulting allocations.

## Follow dependencies without using the call stack

Formation walks inputs before emitting their consumer. This dependency-first
order is called postorder. Each unfinished value has a frame on an explicit
array stack. The frame remembers the next input to inspect. Once all its inputs
have slots, the value receives its own slot and its frame is removed.

The slot map records completed values. If another input refers to an already
completed value, formation uses that slot rather than walking its ancestry
again. Inputs are considered in their recorded order, so branching and repeated
arguments preserve their meaning. The traversal policy is shared; operation
lowering still expresses the supported computation's own inputs and kind.

For a conceptual example, let a shared value feed two branches and let their
outputs feed a demanded result. The arrows below represent value dependencies,
not physical dispatches or resource ownership.

```mermaid
flowchart LR
    Input[Input value] --> Shared[Shared calculation]
    Shared --> Left[First branch]
    Shared --> Right[Second branch]
    Left --> Root[Demanded result]
    Right --> Root
```

Formation emits the input and shared calculation before the first branch. When
it reaches the second branch, the shared slot already exists. The demanded
result comes after both branches. A calculation elsewhere in the session is
not visited just because it exists. No global graph scan or sort is needed.

Using an explicit stack makes traversal independent of the host engine's
recursive-call limit. It does not make graphs free: frames, slots and output
records still require memory proportional to the selected work.

## Resident values are boundaries

A value already resident in the selected backend is an input binding, even if
its producer reference is still attached. Formation stops at that value rather
than recomputing its ancestry. If the demanded root itself is resident, its
program contains one binding and no computations. Its original provenance
still identifies the operation that produced it.

This distinction matters when values have independent owners. Selecting one
result must not imply selecting every calculation that once contributed to it.
The session's [semantic lifetime owner](semantic-value-lifetimes.md) decides
when producer edges can be released; formation only reads the boundary it sees.

Copy snapshots and multiple family currents can bind the same immutable
backing. Canonicalization still selects one storage slot. Current family F,
input/save R and request Q pins are numeric retention obligations; C controls
are checked outside formation and do not change numerical slot/use counts.

## Bind a resident forward

The private [managed forward](../architecture/reusable-programs.md#private-managed-resident-forward)
has an independent session table with the same 16-entry and 2 MiB logical
limits as ordinary reuse. Charge the definition in full plus six fixed words
and one slot word per input role. A hit moves the entry to the newest end.
An oversized discovery leaves the working set intact. Session close and
observed connection retirement drop the tables. An in-flight request keeps
its own references until drain.

Only distinct whole-storage, untracked, contiguous WebGPU values with current
resident allocations on this session qualify. Views, unresolved or failed
writers, pending requests and an unavailable connection leave demand with
ordinary execution. The session checks declaration identity and recording
mode, then compares each role with its slot's shape, dtype, device, layout and
provenance. The connection fixes capabilities. A miss runs the whole ordinary
sequence. The runtime can install the role-to-slot mapping only after successful
execution with exactly those resident bindings. A failed discovery installs
no direct variant.

A hit makes one frozen `ProgramCallRecord` with the terminal operation's
provenance and one dependency per role. Its fresh association contains only
the current inputs and the fresh output. The immutable program still describes
every intermediate and numerical use, including repeated uses of one role.
The runtime pins the result and runs the same ordered preparation and execution
request used by observation. Only successful materialization releases producer
edges. Failure closes the unpublished output and preserves the original
program context and drain ownership. Execution errors cannot trigger replay.

## Execution, failure and lifetime remain with their owners

Formation does not load a backend, execute kernels, read back data or advance a
request. This makes its transformation testable without numerical execution.
The session installs returned materializations before releasing the dependencies
of `newlyComputed` values. Failure must not imitate successful materialization
or detach inputs still needed for execution. Request retirement and causal
failure context remain in the observation owner.

On ordinary construction, each selected value is emitted once and each input edge
is considered once. Maps, frames and invocation associations grow linearly;
metadata snapshotting adds the cost of the selected compact metadata. There is
no traversal of unrelated session history or repeated scan of shared ancestry.
These are formation bounds, not claims about numerical allocations, tensor
release, end-to-end observation latency or total browser memory. Quantitative
evidence follows the [performance policy](../performance.md).
