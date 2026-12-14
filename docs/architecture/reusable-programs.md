# Reusable programs and compiled callables

Lazy program formation removes unnecessary work and exposes fusion, but a stable
decoder or training region may execute many times. Re-admitting and rebuilding
the same structure for every token or iteration can become a material host cost
even when kernels and pipelines are cached.

Tabgrad addresses this with two levels of reuse. The ordinary path reuses
bounded structural, lowering, and prepared caches. A narrower direct invocation
seam can invoke an existing `ExecutableProgram` without reconstructing every
operation. An optional frontend `CompiledCallable` applies guards and chooses
between that seam and the complete ordinary callable.

## Ordinary structural reuse

The default PyTorch-like path remains suitable for dynamic control flow:

1. Execute the actual Python or JavaScript function.
2. Admit fresh operation occurrences.
3. Select a bounded demand closure.
4. Identify candidate definitions and verify all structural assumptions.
5. Reuse an eligible definition or backend preparation within its own lifetime.

Fresh semantic occurrences still cost work proportional to the executed calls,
but backend compilation and stable program transformations need not repeat.

### Ordinary managed WebGPU execution

In a managed Python session, the runtime can reuse an immutable definition
after operation admission. The current demand still determines where resident
inputs cut the graph. The [formation guard](../components/program-formation.md#rebind-a-managed-webgpu-definition)
checks the full correspondence and creates new associations with this step's
values. Training keeps its ordinary derivative history, saved versions, gradient
updates and effect ordering.

A separate [connection registry](../components/webgpu-worker-connection.md#register-a-recurring-definition)
can then replace the definition in a worker message with a local identifier.
It saves transfer and reconstruction work. Current bindings, retention and
physical planning remain per invocation. Both costs can vary independently.
A single-use definition still crosses the port in full, and continually
changing graphs can pay for guards without achieving a hit.

Direct JavaScript uses the physical backend without this registry. CPU
execution and the public frontend interfaces are unchanged. Neither path
needs a compiled callable to run ordinary code.

## Direct invocation of an existing program

The runtime also exposes an internal seam that binds live values to an existing
`ExecutableProgram`. A **binding recipe** maps ordinary call inputs by role and
argument position. It can also name parameters or buffers that the callable
explicitly captures.

Only explicitly captured persistent state refers to stable `TensorState` or
`StorageState` owners. A recipe never captures:

- WebGPU buffers or WebAssembly pointers;
- a backend/device generation;
- ordinary input values from the call that created the program;
- a particular current `TensorValue` for mutable state; or
- old outputs, histories, errors, or tickets.

Each invocation binds current arguments, resolves current-generation
materializations for captured state exactly once, and creates fresh occurrence,
output, derivative-history, random-number, error, and ticket identities. A
missing current materialization fails before submission instead of using a
stale physical reference.

The semantic occurrence is represented by the tagged `ProgramCallRecord`
specialization of `OperationRecord`. It uses the ordinary semantic tables and
lifetimes; it is not a separate graph node hierarchy or execution manager.

## The guarded callable adapter

`CompiledCallable` is an optional frontend adapter over direct invocation. A
**guard** is a condition that proves a reusable variant still has the same
semantic and generated-work assumptions. Guards cover every relevant fact,
including shape, data type, device, layout, gradient requirement, alias
relations, training mode, capabilities, and specialization values.

```mermaid
flowchart TD
    Call[Call with live arguments]
    Lookup[Look up a bounded compiled variant]
    Guard{Do all guards match?}
    Bind[Bind current inputs and captured state]
    Direct[Directly invoke existing ExecutableProgram]
    Ordinary[Invoke the complete ordinary callable]

    Call --> Lookup --> Guard
    Guard -->|yes| Bind --> Direct
    Guard -->|no| Ordinary
```

On a guard miss, the adapter performs zero partial direct execution and invokes
the complete ordinary callable with the original live arguments. It does not
mix half of one variant with half of the fallback, suppress an effect, or leave
a random-number reservation behind.

Current sequence length or token position can be a guarded dynamic value when
the program supports it. It must not create a new compiled variant for every
token merely because the number changes.

### Private managed resident forward

The managed Python package can select a fixed chain of pure tensor methods
through its private `_resident_forward` adapter. Each call starts with argument
zero. Each method consumes the preceding result and one declared input role.
The declaration snapshots unbound `Tensor.add`, `Tensor.mul` or `Tensor.matmul`
methods and integer positions. A fresh opaque identity fixes that order,
including repeated roles. The caller owns this immutable Python sequence.
The runtime retains only an identity and the
[typed variant](../components/program-formation.md#bind-a-resident-forward).
There is no tracing of Python callbacks, module state or arbitrary control flow.

An eligible first call runs the ordinary Python sequence and materializes
its output on the connected GPU. Later hits return a new resident tensor.
The boundary carries no host readback. The ordinary program after it may
save the result for a trainable layer, record its own derivatives and apply
SGD. A tracked input always takes the ordinary path, even inside a no-grad
scope. Direct JavaScript and ordinary Python expressions retain their original
demand boundaries. The private adapter adds no public compilation API.

Moving demand earlier can add a submission and shift transient memory peaks.
It is appropriate only for deliberately selected repeated regions where the
completed-step saving amortizes that cost. Backend validation, registration,
physical planning, retention masks and kernel execution still apply on hits.

## Grad-enabled reuse

A direct or compiled forward can participate in ordinary dynamic automatic
differentiation only when its variant installs fresh, semantically equivalent
`DerivativeHistory`, saved logical state and version ownership, and a reusable
VJP recipe. A variant can instead declare itself inference-only; a call that
requires gradients or training must then miss or reject before partial
execution.

Mixed selected work is not passed to a backend as opaque nested calls. On the
first structural combination, program formation flattens ordinary operations
and reusable program calls into one common-schema `ExecutableProgram`, with
remapped values, virtual storage, dependencies, effects, guards, capabilities,
and mutation transitions. A bounded flat-composition cache keys that result by
existing child-program fingerprints, boundary remaps, new exterior structure,
and target profile. A repeated hit reuses the flat program without walking or
copying every internal child computation.

This cache is an ordinary executable-program cache, not a new composite IR.
Every invocation still creates fresh bindings and semantic/lifecycle state. An
already materialized and drained program boundary can instead remain as a
backend-resident input without host readback when preserving that boundary is
the selected legal plan.

An explicitly compiled whole training step is legal only as another fully
guarded variant of this same mechanism. It does not create a special optimizer
or training intermediate representation.

## Bounded state and diagnostics

Variant and diagnostic tables have independent count-and-byte budgets, pinning
rules, and deterministic eviction behavior. Reuse never justifies retaining
unbounded shapes, token positions, source traces, failure objects, programs, or
prepared executables.

A reusable hit path is proportional to live inputs, outputs, guards, saved
slots, captured-state resolutions, program-call boundaries, and new ordinary
records. It must not rebuild internal forward and backward operations or copy
every computation in an unchanged child program under a different name.

Inspection respects this same boundary: retain a separately budgeted structural
description and correlate fresh calls through compact invocation bindings.
Expanding that description for a viewer is an explicit consumer cost, not
mandatory work on each reusable hit. If the description is unavailable after
eviction, inspection reports that limitation. A structural cache fingerprint
does not bind the weights, inputs or output of a particular call and is not
correctness evidence; see [Computation inspection](computation-inspection.md).

## Reuse is a capability, profitability is policy

Direct program invocation is a semantic runtime capability on both backends.
Whether a particular compiled variant saves enough time to use is a backend-
and-workload policy. Cold compilation, guard cost, host work removed, backend
work, cache memory, and miss frequency all matter.

The architecture makes no universal claim that compiled execution is faster,
and it does not make a public capture mode the ordinary contract. A backend can
decline a compiled variant on profitability grounds while the complete ordinary
path remains correct. Performance decisions follow the measurement rules in
[Memory and performance](memory-and-performance.md).
