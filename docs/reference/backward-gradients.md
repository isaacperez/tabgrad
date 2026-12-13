# Backward and persistent gradients

This reference defines first-order backward and gradient associations for
contiguous CPU or WebGPU float32 addition, multiplication, [2D matrix products](tensor-matmul.md),
total sum, shape-only views, [index selection](python-tensors.md#select-values-along-an-axis),
the selected branches of [`where`](python-tensors.md#select-with-a-boolean-mask)
and supported copy history. The boolean mask has no gradient. The
[gradient-state architecture](../architecture/cpu-gradient-state.md)
owns identity, retention, progress and cycle responsibilities; the
[compatibility record](../compatibility.md#cpu-backward-evidence) bounds native correspondence.

## Compact floating-point gradients

Float16 and bfloat16 track first-order gradients on CPU and WebGPU for leaves,
whole-storage views, same-dtype addition when each tracked input already
matches the output shape, [selection](python-tensors.md#select-with-a-boolean-mask)
with broadcasted branches, and [index selection](python-tensors.md#select-values-along-an-axis).
A whole-storage view restores the original shape
without reducing values. An implicit seed uses the output dtype. An
explicit seed for a compact output may use float32, float16, bfloat16, bool,
int32 or int64. Tabgrad converts it once on the selected device before
traversal. An explicit seed for a float32 output must be float32.

A leaf gradient and an assigned `.grad` must have the leaf or slot owner's
dtype. Each contribution reaches its receiver's shape before conversion to
the receiver dtype. Contributions round at compact accumulation boundaries.
Repeated backward calls preserve the existing leaf gradient identity.
In-place copy and SGD keep their float32 domains.

## Python calls

```python
import torch
x = torch.tensor([2., 3.], dtype=torch.float32, requires_grad=True)
(x * x).sum().backward()
assert x.grad.tolist() == [4., 6.]
gradient = x.grad
(x * x).sum().backward()
assert x.grad is gradient
assert gradient.tolist() == [8., 12.]
x.grad = None
assert gradient.tolist() == [8., 12.]
```

`Tensor.backward(gradient=None, retain_graph=None, create_graph=False, inputs=None)`
returns `None`. Omitted inputs select used true leaves. Explicit inputs accept
a tensor, a nonempty iterable or an exact dictionary's values. Repeated targets
are deduplicated, disconnected tracked targets are ignored, and untracked
targets reject. A selected nonleaf installs persistent retention during metadata
setup, including when a later target fails validation.

Global seed-shape or invalid-output-history rejection happens before retention
setup; a later malformed/untracked input can leave earlier nonleaves retained.

An omitted seed supplies one only when the output contains exactly one element,
at any rank. Explicit seeds accept a tensor or a one-element sequence containing
a tensor or `None`; tensor shapes must match exactly, including empty dimensions.
Tracked seeds are valid. False boolean and integer mode forms are accepted;
`retain_graph=None` is also accepted. Enabled retained or higher-order modes
are explicitly unsupported. Invalid Python bindings retain their native error
class; exact native wording is not promised.

The output and an explicit seed must use the same device. Shape validation
precedes this unsupported-transfer boundary. Disconnected tracked inputs on
another enabled device remain ignored; selection does not create a transfer.
An implicit seed and all generated derivative values use the output's device.

Every tensor has an initially absent `.grad`. Assignment accepts `None` or a
same-session tensor with matching metadata. It preserves the exact assigned
object, tracking and history. Assignment to the identical owner rejects;
assignment to a distinct view of its storage is valid. Assignment alone does
not install nonleaf retention. Reading an absent unretained nonleaf gradient
emits `UserWarning`; reading a retained or assigned slot does not.
Device matching is checked before shape matching; a rejected assignment leaves
the previous association intact. Python reports metadata rejection as
`RuntimeError`; JavaScript distinguishes dtype, device and shape errors.

## JavaScript calls

```typescript
tensor.backward(gradient?: Tensor, options?: {
  inputs?: readonly Tensor[];
  retainGraph?: boolean;
  createGraph?: boolean;
}): void
tensor.grad: Tensor | null
```

Options are an actual object, inputs an actual nonempty array, and modes actual
booleans. Unknown options and malformed handles reject; enabled modes report
`UNSUPPORTED_GRADIENT`. Shape, connectivity and state transitions use the same
runtime as Python. Repeated reads return the same open handle. Closing an
exposure retires that lease; a later slot read can reacquire an independently
closeable exposure. Weak canonical lookup does not keep unused tensors alive.
Python conversion of a property read owns a fresh lease, independently of a
JavaScript caller's canonical handle. Reusing an equivalent Python object
retires only that fresh lease. Any otherwise-lost causal obligations are
completed before reuse, with conditional waiting/earlier failure and no gradient
payload readback under the
[identity contract](../architecture/functional-gradient-identity.md).

Leaf accumulation updates the existing gradient identity and numerical alias
family without recording new history. Clearing leaves old exposures and aliases
valid. Numerical zero through `noGrad` and `copy_` keeps the gradient identity.
Nonleaf retention instead replaces a populated slot with `old + incoming`,
leaving the old gradient unchanged. Already retained nonleaves also receive
contributions during [functional differentiation](functional-gradients.md),
including an input cutoff; functional calls do not automatically populate leaves.

## Acquisition, failures and lifetime

Initial leaf acquisition conditionally shares or clones the incoming gradient.
The condition depends on incoming tensor identity ownership and dense layout,
not merely numerical storage or operation name. View-derived seeds can share
the caller's numerical family; direct caller-held seeds, expanded sum seeds and
contributions with other incoming consumers can require independent clones.
For total-sum incoming gradients, a scalar, an expanded singleton and an empty
reshape can have different receiving classes. Rank-zero views can restore a
dense class; qualifying empty reshapes can allow acquisition of a scalar-derived
alias. These distinctions remain semantic even after dense execution. The
[sum-gradient contract](../architecture/sum-gradient-aliases.md) owns their
examined conditions; they do not expose general strides.
Cloning preserves captured bits, including signed zero and exceptional
values. Ordinary first-order gradients are untracked; assigned tracked gradients
retain their existing history.

Each ready node receives its gradient before recipe validation. Backward also
executes and validates an explicitly selected nonleaf recipe when numerical
ancestor contributions are pruned. Functional input cutoffs keep their narrower
traversal behavior. Successful earlier recipes remain consumed and committed
gradients survive later semantic errors. Retrying can accumulate again or
encounter consumed history. Leaf endpoints have ready priority over recipes;
recipes use creation priority subject to dependency readiness.

Acquisition, replacement and accumulation are mandatory ordered effects.
Clearing or closing does not cancel accepted effects. Affected observations,
managed Python completion and session close join relevant work. Captured
controls preserve root, seed, traversed history and previous writer failures
independently of numerical aliasing. Physical write failure terminally prevents
new writes. Finite capacity is checked before backward consumes history or
partially admits planned effects; exhaustion reports `RESOURCE_EXHAUSTED`.
Owner admission can use a smaller reservation for closed CPU execution and
for some WebGPU backward calls. The GPU case requires an implicit seed,
a fully selected graph of eligible operations and fresh, distinct leaf
destinations. You can leave the loss unread. References to successful
updates still count toward the limit and do not by themselves prevent
the smaller reservation. Existing gradients, retained nonleaf destinations,
pending writes, queued work or uncertain dispatch keep the full reservation.
The [history component](../components/derivative-history.md#costs-and-extension-boundary)
specifies the exact conditions. Both devices protect the admitted
owner budget from optional cache pins until construction finishes. Replacing
a tensor method can require extra capacity for control captures even if the
replacement forwards to the original method. Checked
acquisitions also account for [pending publication](memory-capacity.md#logical-reservation-remains-independent).
Byte and pending-effect limits remain independent.

On GPU, the association is installed when its mandatory effect is admitted;
`.grad` access does not wait for numerical completion. Ordinary managed Python
can immediately observe that slot through shared completion, without JSPI.
Clearing it cannot cancel accepted work or allow a late completion to reinstall
it. Observation may finish before physical drain; completion and close join
the separately retained pins. Preparing the CPU backend has no effect on
WebGPU admission.

Live history strongly owns leaf accumulator identities and weakly refers to
retained nonleaf destinations. Views strongly own base identities. Unreachable
association cycles are collected by the runtime. Explicit JavaScript close and
actual Python wrapper collection release exposures; physical work retains
independent numerical/control pins until it drains. Session close attempts
independent cleanup even when a release fails.

The collector coalesces scheduled passes. Each pass traces the live root graph
and scans the identity registry. Persistent associations can cause repeated
scans; plain inference without them schedules no traversal. Live ownership
depends on identities, edge occurrences, payload backings, retained aliases and
pending work, rather than completed call count. Internal tests count these
occurrences; public diagnostics retain their established shape. Logical counters
establish no timing or total process-memory guarantee.

Basic [SGD](sgd.md) consumes these gradients on CPU or enabled WebGPU.
For pointwise addition and multiplication, [broadcast receiving](../architecture/broadcasting.md)
restores each contribution to its captured input shape before the existing
accumulator sees it. Persistent slot identity, repeated targets, version
checks and already committed progress retain the rules above; broadcasting
does not permit mismatched seeds or gradient assignments.
Broader optimizers and modes, public retention hooks, higher-order graphs, JVP,
broader dtypes/layouts, cross-device transfers and broadcasting for other families
remain outside this boundary.
