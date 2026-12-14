# Automatic differentiation and training

Inference evaluates a model from inputs to outputs. Training adds a loss,
calculates how model parameters influenced that loss, accumulates those
gradients, and updates the parameters. These extra steps need saved values,
mutation order, and longer lifetimes, but they do not need another numerical
engine.

Tabgrad's architecture expresses forward computation, derivative computation,
gradient accumulation, and optimizer updates through the same operation-
admission, executable-program, backend, request, and ticket path.

## The training cycle

```mermaid
flowchart LR
    Forward[Forward operations<br/>produce activations]
    Loss[Loss operation<br/>measures error]
    Derive[Automatic differentiation<br/>emits derivative operations]
    Accumulate[Gradient accumulation<br/>ordered effects]
    Optimizer[Optimizer operations<br/>update parameter versions]

    Forward --> Loss --> Derive --> Accumulate --> Optimizer
    Optimizer -. next step uses the same<br/>stable parameters .-> Forward
```

An **activation** is an intermediate tensor value produced by the forward
calculation. Some activations must remain logically available because a
derivative recipe will need them. A **gradient** describes how a chosen output
changes with respect to another tensor. An **optimizer** uses gradients and its
own state to produce new parameter values.

Every box in the diagram becomes ordinary semantic operations and effects. The
selected backend eventually executes all required arithmetic.

## Dynamic derivative history

Automatic differentiation is dynamic: only operations that the host program
actually executed contribute derivative history. During admission, a tracked
operation records its derivative recipe and the logical values or metadata that
recipe needs.

`DerivativeHistory` owns those dynamic edges, saved logical values, expected
storage versions, random-number reservations, callbacks, and use counts. It is
independent of public tensor handles and physical buffers. A hidden saved
activation can have zero public handles while history keeps it alive for one
backward computation.

```mermaid
flowchart TD
    ForwardRecord[Forward OperationRecord]
    History[DerivativeHistory<br/>recipe and saved logical versions]
    Saved[Saved TensorValue]
    Request[Backward request]
    DerivativeOps[Fresh derivative operations]
    Program[ExecutableProgram]

    ForwardRecord --> History
    Saved --> History
    Request --> History --> DerivativeOps --> Program
```

History does not execute numerical loops. When a derivative is requested, its
recipes admit fresh operations through the ordinary runtime path.

The concrete [history owner](../components/derivative-history.md) explains
independent edges and saved pins. The [functional derivative flow](../flows/functional-gradients.md)
shows how they transfer to fresh ordinary execution, while the
[API reference](../reference/functional-gradients.md) bounds supported calls.

## Vector-Jacobian and Jacobian-vector products

The derivative of a tensor function can be described by a Jacobian matrix, but
forming that complete matrix is usually wasteful.

A **vector-Jacobian product (VJP)** propagates an incoming gradient backward
from outputs toward inputs. Reverse-mode training and a typical `backward()`
operation use this direction.

A **Jacobian-vector product (JVP)** propagates a chosen input direction forward
through the derivative. Both forms are derivative programs expressed in the
same backend-neutral operation vocabulary as ordinary computation.

For a reusable compiled forward, one `ProgramCallRecord` attaches a fresh
history recipe for that invocation. Traversing it can admit a fresh VJP
`ProgramCallRecord` with the incoming gradient, saved versions, and matching
random-number reservation. The runtime does not pretend that old occurrence
records are new, nor does it replay internal kernels as unrelated public
operations.

## Local resource declarations and session admission

A canonical derivative binds a passive immutable description of its proved
local construction demand. The family adapter composes that demand with its
captured shape transformation; the session remains responsible for selected
topology, contribution combines, persistent gradient receivers, controls,
pending effects, limits and the final check before consumption. A numerical
recipe does not execute a separate callback to estimate its cost or publish
work to discover how much it needs.

This boundary is the accepted response to [resource-admission research
#453](https://github.com/isaacperez/tabgrad/issues/453), supported by its
[source investigation](https://github.com/isaacperez/tabgrad/issues/453#issuecomment-6901113646)
and [independent challenge](https://github.com/isaacperez/tabgrad/issues/453#issuecomment-6901113945).
Keeping the closed binary proof entirely in the session was a valid simpler
alternative, but required local recipe changes and central estimates to be
coordinated repeatedly. Inferring resources from a new derivative-program
description could share more information, but would require another
representation/planning boundary not justified by these callback recipes.

The declaration is a reviewed conservative bound, not a verifier for arbitrary
JavaScript. Missing, invalid or unsupported construction demand must reject
before consuming history; an old binary estimate cannot stand in for proof of
a new recipe. Current reservation floors and limits remain intact. Local
resource data alone cannot establish writer isolation. The session separately
checks the [conditions for each device](../components/derivative-history.md#costs-and-extension-boundary)
before reducing a reservation. Successful admission establishes capacity for
the selected work only. It adds no public operation or model-size guarantee.

Static counts and already-owned immutable shapes avoid tensor-sized metadata,
per-element cost callbacks and a second executor. Current canonical recipes
share small declarations; pointwise bindings share frozen methods and retain
their existing local recipe and geometry. Admission adds constant binding
validation and scalar work in the existing selected-plan pass. Potential CPU
rescues also inspect the qualified recipe identities. These are explicit host
metadata costs, not a claim of zero overhead or physical-memory equivalence.
The [derivative-history component](../components/derivative-history.md#costs-and-extension-boundary)
owns the exact units, composition, current proof and extension restrictions.
Reconsider the representation when an actual derivative needs another
intermediate domain or construction class; do not pretend a copy count
describes an unproved shape, branch or suspended computation.

## Saved values, mutation, and aliases

Backward must observe the logical version that its forward recipe saved. If an
alias mutates shared storage in between, the expected version detects the
change. It is incorrect to read whatever bytes happen to occupy the current
physical allocation.

History owns the semantic pin and release obligation for a saved value. For a
resident save, the `MaterializationTable` associates that logical version with
an opaque backend reference. The backend can reuse its bytes once all pins
are released and the last physical request drains. For a
[replayable WebGPU square](../components/semantic-value-lifetimes.md#recomputing-a-saved-webgpu-square),
the session pins the captured input allocation instead. The backend may then
reuse the square's temporary storage after its last forward use.

This separation allows a completed forward to release ordinary records while
retaining exactly the saved logical state that backward still needs.

The [persistent tensor update contract](cpu-tensor-updates.md) specializes these
rules for active and no-grad copies, current versus bound derivative entries,
consumable state and causal outcomes carried by payload-free derivatives.

## Branching and accumulation

A tensor may contribute to several later paths. Its gradient is ready only
after all required incoming contributions have arrived. Gradient accumulation
is an ordered effect because changing contribution order or losing an update can
change observable values.

Stable differentiable-leaf identity belongs to `TensorState`. An optimizer may
replace a parameter's current `TensorValue`, while gradient and optimizer state
continue to attach to that stable parameter. Mutation advances logical storage
versions and participates in the same effect order as other in-place work.

Functional and stateful first-order GPU derivatives reuse these common history and operation
owners. Their selected backend supplies scalar expansion and ordinary numerical
execution; no separate GPU derivative engine is needed. Persistent associations
and backward use these same owners. Optimizer updates also follow their selected
device's ordinary computation contract.

The [gradient-state contract](cpu-gradient-state.md) distinguishes leaf
accumulation from retained nonleaf replacement. It separates semantic tensor
identity and gradient association from public exposure and numerical aliases,
and defines native per-node progress, partial effects and cycle responsibility.
These obligations reuse the common path; they do not establish release support.

## Optimizers use the ordinary path

The [ordinary basic SGD contract](cpu-sgd.md) defines the accepted basic call
domain, native reset/update ordering and optimizer ownership requirements.
Its [WebGPU specialization](webgpu-sgd.md) owns coefficient arithmetic and
immutable per-computation data without replacing those shared owners.
Its numerical and lifecycle qualification requirements do not establish
released support; the compatibility record remains the evidence authority.

Optimizer operations remain ordinary by default. This keeps dynamic training
code composable and avoids a special training engine. A user can explicitly
place an entire stable training step inside a guarded compiled callable when its
variant contract covers forward, loss, VJP, accumulation, optimizer mutation,
and gradient reset.

That whole-step form still uses the same `ExecutableProgram`, request, ticket,
and backend mechanisms. It is an optional reuse boundary, not the default and
not a promise that whole-step reuse is profitable for every backend or workload.

## Retained and higher-order derivatives

Retaining history for repeated backward calls and differentiating derivative
operations require explicit lifetimes and capability contracts. The common
architecture does not forbid them: derivative operations remain inside the same
differentiable language. A compiled variant that has not implemented an
equivalent retained or higher-order recipe must miss or reject before partially
admitting its VJP.

Derivative traversal and callback bookkeeping must permit reentrant backward. A
backward callback may start another backward computation without corrupting or
globally locking the outer traversal. Each invocation retains its own traversal,
error, and lifetime state while shared saved values continue to obey their
ordinary pin and storage-version rules. This is an architectural constraint, not
a claim that every release supports every retained or higher-order derivative
mode.

Unsupported derivative modes fail explicitly. They do not silently detach
gradients, reuse stale history, or switch to a second implementation.

## Bounded repeated training

After warm-up, completed steps must not leave one semantic graph behind per
iteration. Forward records and histories remain only while reachable, demanded,
in flight, effect- or error-owned, or saved for a live derivative. Gradient and
optimizer state scale with live parameters and the optimizer, not the number of
completed steps.

Checkpointing or recomputation can trade arithmetic for saved-activation memory
only through an explicit policy that preserves random-number, mutation, and
error semantics. It changes which legal executable programs are formed; it does
not transfer memory ownership from a backend to automatic differentiation.
