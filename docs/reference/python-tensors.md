# Python tensor creation, metadata, addition and observation

This reference defines the bounded tensor-admission interface provided by
Tabgrad's installed Python `torch` package. It is intended for programmers who
know Python but need to distinguish familiar PyTorch spellings from the precise
behavior Tabgrad accepts. The package runs inside a host-supplied Pyodide
interpreter attached through the [script binding](../components/python-script-binding.md).
It is not the official PyTorch runtime.

CPU first-order `Tensor.backward()` and read/write `Tensor.grad` are specified
in the [backward reference](backward-gradients.md), including calling forms,
warning categories, identity, reset and lifetime.

`torch.optim.SGD` is described in the [SGD reference](sgd.md), including basic
CPU and enabled GPU groups, closures, numeric reset and the explicit optimizer exclusions.

For `torch.matmul`, `Tensor.matmul`, `@`, matrix geometry, both first-order
gradients and numerical differences, use the [matrix product reference](tensor-matmul.md).

The [wrapper component](../components/python-tensor-wrappers.md) explains the
owners behind these calls. This page covers creation, metadata, addition
admission and ordinary observation, not general PyTorch support. GPU use
requires the explicit [managed connection](python-host.md#acquire-a-managed-gpu-connection).
See [tensor dtypes by operation](../compatibility.md#tensor-dtypes-by-operation)
for the supported types and devices.

Shape-only `Tensor.view` has its own [operation reference](tensor-view.md),
covering syntax, inference, errors and storage sharing.
Total reduction has its own [sum reference](tensor-sum.md), covering
`Tensor.sum()` and `torch.sum(input)`, scalar results and numerical limits.
Elementwise products use `*`, `Tensor.mul(other)` or `torch.mul(input, other)`;
the [multiplication reference](tensor-multiplication.md) owns their signatures,
broadcast-compatible domain and numerical limits.
The [functional gradient reference](functional-gradients.md) defines
`torch.autograd.grad`, tracked creation and first-order result ownership.

`Tensor.copy_(other, non_blocking=False)` has its own
[persistent copy reference](tensor-copy.md), covering identity, alias updates,
recording, saved-version guards and deferred execution.

## Create a tensor

```python
import torch

left = torch.tensor([1.0, 2.0], dtype=torch.float32, device="cpu")
right = torch.tensor((3, 4), dtype=torch.float32)
```

The accepted form is
`torch.tensor(data, *, dtype, device='cpu', requires_grad=False, pin_memory=False)`.
Pass the dtype explicitly.

- `data` must be a built-in `int`, `float` or `bool`, or a rectangular nested
  structure of built-in lists/tuples containing those types. A numeric scalar
  produces shape `()`. Empty input produces shape `(0,)`; `[[], []]` produces
  `(2, 0)`. Nesting cannot imply dimensions after an empty sequence.
- Select the canonical `torch.float32`, `torch.float16`, `torch.bfloat16`, `torch.bool`,
  `torch.int32` or `torch.int64` object. The [dtype table](../compatibility.md#tensor-dtypes-by-operation)
  lists the supported operations.
- The device may be the string `'cpu'` or `'webgpu'`, or the corresponding
  `torch.device` descriptor. CPU is the default even with GPU attached.
  `webgpu` is a Tabgrad extension, not an upstream PyTorch device name.
- Gradient and pinned-memory flags must be booleans. `requires_grad=True`
  enables tracking for float32, float16 or bfloat16. `pin_memory` must remain false.
  CPU and WebGPU support tracking for [functional gradients](functional-gradients.md)
  and [backward accumulation](backward-gradients.md).
- Creation converts to the selected dtype and owns a copy. Later input mutations cannot
  change the tensor. Integer overflow during floating conversion raises `OverflowError`.
  [Boolean creation](#create-and-read-boolean-tensors) keeps the
  original integer's truth value.
- Ragged inputs, mixed numerical/container depth and cycles are rejected.
  Reusing an acyclic child container is allowed and copies its values at each
  occurrence. No partially admitted tensor survives an invalid input.
- Custom numeric/container classes, other dtypes,
  indexed/other devices and additional keywords are outside this contract.

Use `torch.tensor`, not `torch.Tensor(...)`. The latter constructor is rejected;
an opaque handle cannot be manufactured by a public constructor.

## Bfloat16 tensors

Use `torch.bfloat16` when you need the exponent range of float32 with a
two-byte tensor format. Values are converted through float32 and then rounded
to bfloat16, with ties to even. For example, `torch.tensor([1.0, 2.0], dtype=torch.bfloat16)`
creates a CPU tensor and `tensor.tolist()` returns the stored values as Python numbers.
In JavaScript, the corresponding option is `{ dtype: "bfloat16" }`; numeric
observation returns decoded values in a `Float32Array`.

CPU and WebGPU support whole-storage views, same-dtype addition and
multiplication with broadcasting, [total sum](tensor-sum.md#bfloat16-on-cpu-and-webgpu)
and [2D matrix products](tensor-matmul.md#numerical-and-resource-boundaries).
Pointwise operations round to float32 before storing each bfloat16 result.
[First-order gradients](backward-gradients.md#compact-floating-point-gradients)
cover leaves, whole-storage views and addition without a broadcast reduction
for a tracked operand. In-place copy and optimizers require float32.

## Create and read boolean tensors

Python accepts explicit `dtype=torch.bool` in [tensor creation](#create-a-tensor).
JavaScript accepts `{ dtype: "bool" }` with flat primitive booleans and
numbers. Numeric zero becomes false. Nonzero values, infinities and NaN
become true. Python `tolist()` returns Python booleans and preserves the
ordinary scalar, empty and list shape rules. JavaScript `toArray()` returns
numeric zeros and ones. Use `await mask.toArray({ format: "typed" })` for an
independently owned `Uint8Array` containing zeros and ones.

Masks support [shape-only views](tensor-view.md). Boolean gradient tracking
and in-place updates are outside this interface. See the [operation table](../compatibility.md#tensor-dtypes-by-operation)
for qualified signatures.

## Greater-than comparison

```python
import torch

scores = torch.tensor([[1.0], [4.0]], dtype=torch.float32)
thresholds = torch.tensor([0.0, 2.0, 5.0], dtype=torch.float32)
mask = torch.gt(scores, thresholds)
print(mask.tolist())  # [[True, False, False], [True, True, False]]
```

`torch.gt(input, other, *, out=None)` and `input.gt(other)` compare
contiguous tensors of dtype bool, int32, int64, float16, bfloat16 or
float32 on the same device and in the same session. `torch.greater` and
`input.greater` are aliases. Two tensors follow the [broadcast rules](../architecture/broadcasting.md#operation-policies-and-a-common-engine),
including rank-zero and empty inputs. The result is a new boolean tensor
on the input's device. Tracked float32 operands can produce a mask and
the mask has no gradient history.

Python also accepts a bool, int or float as `other`. Both `input > number`
and `number < input` select the greater-than comparison in that order.
`number > input` and `input < number` compare in the reverse order.
The free functions require a tensor as the first argument and accept only
`out=None`. Complex comparisons raise `NotImplementedError`. Integers
outside the signed/unsigned 64-bit scalar range raise `OverflowError`. A
boolean tensor rejects integer scalars from `2**63` through `2**64 - 1`.

The [promotion rules](../architecture/typed-tensors.md#resolve-type-rules-before-numerical-loops)
account for dtype, tensor rank and wrapped numbers. That common type
governs comparison even though the result is always bool. Signed zeros
compare equal and a comparison with either NaN returns false. Integer
comparisons retain all bits, and floating comparisons include subnormals.
JavaScript exposes tensor-to-tensor comparison as `scores.gt(thresholds)`
and uses its ordinary asynchronous observation path.

## Select with a boolean mask

```python
import torch

scores = torch.tensor([[1.0], [4.0]], dtype=torch.float32)
thresholds = torch.tensor([0.0, 2.0, 5.0], dtype=torch.float32)
mask = torch.gt(scores, thresholds)
values = torch.where(mask, scores, 0.0)
print(values.tolist())  # [[1.0, 0.0, 0.0], [4.0, 4.0, 0.0]]
```

`torch.where(condition, input, other)` broadcasts the three shapes together.
A true condition selects from `input` and a false condition selects from
`other`. The condition must be a contiguous bool tensor. Either branch can
be a tensor of any of the six supported dtypes or a Python `bool`, `int` or
`float`. All tensors must use the same session and device. Tabgrad promotes
the branch dtypes according to their tensor rank or Python scalar category.
An integer scalar that overflows the result dtype raises even when the mask
would select the other branch. Results can be scalars or have empty axes.

Tracked floating-point branches receive first-order gradients. Each branch
gets the incoming gradient at positions where it was selected and positive
zero elsewhere. Tabgrad sums any expanded axes and converts the received
gradient to the branch dtype. A selected negative zero is preserved when the
shapes match. The existing two-float32-tensor form sums expanded axes using
the device's standard reduction. The other forms follow the fixed
single-thread PyTorch CPU order described in the
[boolean selection contract](../architecture/typed-tensors.md#boolean-masks-and-selection).

Use `session.where(mask, input, other)` with three tensors in JavaScript. A mask made by
`gt` can feed selection directly on either device before observation.

## Find coordinates in a tensor

```python
import torch

values = torch.tensor([[0, 3], [5, 0]], dtype=torch.int32)
rows, columns = torch.where(values)
print(rows.tolist(), columns.tolist())  # [0, 1] [1, 0]
```

`torch.where(condition)` and `torch.where(condition=condition)` return a tuple
of contiguous `int64` vectors on the condition's device. Each match contributes
one coordinate per axis, in row-major order. A scalar gives one vector with
`0` or an empty vector. An empty axis gives one empty vector per axis.

The condition can use any supported dtype on CPU or WebGPU. Both signs of
zero are false. Nonzero values, including stored subnormals, infinities and
NaNs, are true. This follows the PyTorch CPU reference. In the native Metal
comparison, PyTorch omitted the smallest `float32` and `bfloat16` subnormals
even though their stored bits survived transfer.

Coordinates have no gradient history. You can pass any vector to
[`torch.index_select`](#select-values-along-an-axis) directly on its device.
Vectors have independent lifetimes under the current `int64` read and
selection contract. GPU execution reads back the match count to resolve
the result shapes and keeps the condition and coordinates on the device.

## Find the index of a maximum

```python
import torch

scores = torch.tensor([[2, 5, 5], [8, 7, 9]], dtype=torch.float32)
print(torch.argmax(scores, dim=1).tolist())  # [1, 2]
```

`torch.argmax(input, dim=None, keepdim=False)` and `input.argmax(dim, keepdim)`
accept contiguous float32, float16, bfloat16, int32 and int64 on CPU and
WebGPU. The result is a new int64 tensor on the input's device. It has no
gradient history.
Omit `dim` to search the whole tensor in row-major order. A negative axis
counts from the end. `keepdim=True` retains singleton dimensions. A scalar
returns a scalar zero, and a reduction over an empty axis raises `IndexError`.
If another axis is empty and the reduced axis has values, the result is empty.

Equal maxima use the first index, as do multiple NaN values. A NaN takes
precedence over a numerical value. The free function also accepts `out=None`.
Use a Python `int` or a scalar int32 or int64 tensor for `dim`. Python
reads a tensor axis during the call, so the call needs an active managed
entry. If the axis comes from a computation, Python waits for that scalar
before determining the output shape. The reduction itself still runs when
its result is needed.

## Select values along an axis

```python
rows = torch.tensor([[10, 11], [20, 21]], dtype=torch.float32)
positions = torch.tensor([1, 0, 1], dtype=torch.int64)
print(torch.index_select(rows, 0, positions).tolist())
# [[20.0, 21.0], [10.0, 11.0], [20.0, 21.0]]
```

Use `torch.index_select(input, dim, index)` or `input.index_select(dim, index)`.
The source can be any of the six supported contiguous tensor dtypes. The index
is a contiguous int32 or int64 scalar or vector in the same session and on the
same device.
The result has its own storage and retains the source dtype. Along the selected
axis, it contains one position per index, in the order supplied. Repeated indices
repeat the corresponding slices. A scalar source accepts one zero index and
returns a scalar. The free function accepts `out=None`.

The dimension can be a Python integer or a rank-zero int32 or int64 tensor.
Negative dimensions count from the last axis. Tabgrad observes only the axis
value when a scalar tensor supplies it, using the active managed Python
entry. Every index value must be nonnegative and less than the length of the
selected axis. Bad arguments fail at the call, including a nonempty index into
an empty selected axis.

Tabgrad checks index values when a read such as `tolist()` or an effect such as
`copy_` needs the result. Use `tolist()` before `copy_` if you need to catch
the error before submitting the write. A submitted write can advance the
destination's version and later fail without publishing the result. Reads
through affected aliases or completion of the managed Python entry can report
that failure.

PyTorch CPU checks index values during the `index_select` call. Tabgrad uses
the corresponding CPU exception category for an out-of-range value
(`IndexError` or `RuntimeError`). It checks nonempty indices even if another
axis makes the output empty, and compares `int32` and `int64` indices with
the full logical axis length. For example, in shape `(0, 4294967298)`, index
`2` on axis `1` is valid for both index types. The pinned PyTorch CPU path
rejects this example with `int32` indices. See the
[backend comparison](../architecture/typed-tensors.md#implementation-boundaries-and-realistic-alternatives)
for the observed Metal differences.

Floating-point sources support first-order gradients on CPU and GPU. If you select
the same position more than once, its gradient adds each contribution in the
order the indices were supplied. Positions you did not select receive zero.
Compact gradients use float32 accumulation followed by one rounding when
int64 indices select the first or last axis of a tensor with at least two
dimensions. For other compact cases, each addition rounds to the input dtype.
This follows the pinned contiguous PyTorch CPU profile on both devices.
Boolean and integer sources and the indices have no gradients. An int64 result from
[`argmax`](#find-the-index-of-a-maximum) can feed selection on the same device.

```python
values = torch.tensor([10.0, 20.0, 30.0], dtype=torch.float32, requires_grad=True)
positions = torch.tensor([2, 0, 2], dtype=torch.int64)
values.index_select(0, positions).sum().backward()
assert values.grad.tolist() == [1.0, 0.0, 2.0]
```

The gradient also checks index values. An out-of-range index can therefore
raise when you read the gradient, even if you never read the selection.

## Create and read signed integer tensors

Use `dtype=torch.int32` or `dtype=torch.int64` for exact signed integers.
`torch.int` and `torch.long` are aliases. An int64 tensor holds values from
`-2**63` through `2**63 - 1`, including consecutive integers above `2**53`.
`tolist()` returns Python integers, including a single integer for a scalar.
Integer tensors support whole contiguous views and reject `requires_grad=True`.
For construction from finite floats, Tabgrad checks the signed range before
truncating toward zero. See the
[signed integer contract](../architecture/typed-tensors.md#signed-integer-tensors-and-indexing)
for overflow categories and representation.

## Read metadata

`tensor.shape`, `tensor.dtype`, `tensor.device` and `tensor.requires_grad` are read-only properties.
Their content comes from the runtime on each access; a closed handle cannot
serve cached metadata.

| Property | Python presentation | Bounded behavior |
| --- | --- | --- |
| `shape` | `torch.Size`, an immutable integer tuple | Iteration, indexing, tuple equality/hash, representation, slicing, concatenation, repetition and `numel()` |
| `dtype` | The selected canonical `torch.dtype` constant | Identity, representation, read-only `is_floating_point`, `is_complex` and `is_signed`. Bool has all three properties false. |
| `device` | A `torch.device` object for the runtime's device | Equality with the same device name, hashing, representation, string form, read-only `type` and `index=None`; supported names are `cpu` and `webgpu` |
| `requires_grad` | Python `bool` | Advertised tracking; propagation follows the [recording mode and view rules](gradient-recording.md), and functional gradients return untracked tensors |

`torch.Size(iterable)` uses integer-index conversion, including Python booleans;
`numel()` is the product of its dimensions, with the empty product equal to one.
Constructing a `Size` does not create a tensor or validate a storage layout.
`torch.dtype()` is not constructible. The device constructor accepts the two
unindexed names above, not other device types, indices, context management or
transfer requests. Constructing a descriptor does not acquire a backend.

## Admit addition

The following spellings reach the same canonical runtime operation:

```python
functional = torch.add(left, right)
method = left.add(right)
operator = left + right
```

`torch.add(input, other, *, alpha=1, out=None)` and
`Tensor.add(other, *, alpha=1)` require two broadcast-compatible tensors in
one session on the same device. Both operands must use the same dtype: `float32`,
[`float16`](float16.md) or [`bfloat16`](#bfloat16-tensors). The result keeps that dtype.
GPU admission also requires an attached, ready backend that supports the
selected dtype for addition.
Align dimensions from the right: each pair must be equal or include a
singleton; missing leading axes act as singletons. Thus `[2, 1]` plus `[3]`
produces `[2, 3]`, and a scalar tensor can pair with a vector or matrix.
Zero with one produces zero; all other axes must still be compatible.
There is no Python-number operand, promotion or in-place result. The inferred
output has its own device-capacity check. [Broadcasting](../architecture/broadcasting.md)
also defines how float32 gradients reduce to the complete original input shape.
With float16 or bfloat16, each tracked operand must already match the output
shape. Untracked inputs can broadcast normally.
The numeric `alpha` value must equal one and cannot be a boolean. Only the
functional spelling accepts `out`, and only its `None` value is accepted.

Addition validates synchronously and records deferred work. It does not demand
numerical execution. Python wrappers pass handles, not numerical arrays, to
the runtime. A result retains the input values it needs even when their Python
wrappers become ordinary expression temporaries.

Tensor `+` returns `NotImplemented` for an unrecognized right-hand operand so
Python can try that operand's reflected method. This is dispatch behavior, not
support for host-number operands. An unresolved operator raises Python's normal
`TypeError`.

## Observe numerical values

`Tensor.tolist()` takes no arguments. A scalar tensor returns a Python scalar.
A vector returns a flat list, and higher-rank tensors return nested lists.
Each value is a Python `float` for a floating-point dtype, an `int` for
`int32` or `int64`, or a `bool` for `torch.bool`.
The recursive return type is `TensorList = float | int | bool | list[TensorList]`.

Integer results keep their exact values, including `int64` values beyond
JavaScript's safe integer range.

```python
import torch

count = torch.tensor(7, dtype=torch.int32)
ids = torch.tensor([[2**53, 2**53 + 1]], dtype=torch.int64)
print(count.tolist())  # 7
print(ids.tolist())    # [[9007199254740992, 9007199254740993]]
```

Empty dimensions preserve the outer structure. A tensor with shape `(2, 0)`
returns `[[], []]`, and one with shape `(0, 3)` returns `[]`. Use the tensor's
`shape` to see trailing dimensions that the list cannot express.

The tensor must belong to this binding's session, and the call must occur inside
its managed `runPythonAsync` entry. Ordinary nested functions and branches can
use the returned list without an `await` or JSPI. There is no `tolist_async`
extension. This does not add scalar `item()` or other operations.

```python
values = (left + right).tolist()
if values == [4.0, 6.0]:
    assert left.tolist() == [1.0, 2.0]
```

Observation demands the recorded computation through the same request owner
used by JavaScript `Tensor.toArray()`. Repeated observation reuses a computed
materialization but creates independent returned containers; modifying a row
cannot change the tensor, another row or a later observation. Ready host values are copied directly by the
runtime, without uploading them to CPU memory solely to read them back.

The [runtime observation component](../components/runtime-observation.md)
explains preparation, progression and copying. During ordinary observation,
the interpreter does not yield to other Python tasks. The managed script may
use unrelated explicit await points but must join its tasks before returning.
The host must not drive raw interpreter calls concurrently with that entry.

## Errors and resource ownership

Invalid container/element forms, mixed nesting depth, non-boolean flags, non-tensor addition operands,
unexpected keywords and non-integer `Size` elements raise `TypeError`.
Unsupported dtype/device/pinned-memory/alpha/out choices raise
`RuntimeError`. A shape mismatch also raises `RuntimeError`, chained from the
runtime rejection; exact error wording is not a compatibility claim.
Inconsistent sibling lengths and cyclic input raise `ValueError`. Rectangular
input is an intentional Tabgrad requirement even where the pinned PyTorch
oracle accepts an irregular input beginning with an empty sequence. This is
not a promise to reproduce native treatment of every malformed container.

Closed tensors/sessions, foreign-session handles and invalid runtime handles
preserve `pyodide.ffi.JsException`. Its `js_error.code` distinguishes
`CLOSED_TENSOR`, `CLOSED_SESSION`, `DIFFERENT_SESSION` and `INVALID_TENSOR`.
These are Tabgrad lifecycle contracts, not native PyTorch error classes.
The private `_handle` and factory mechanics are not user-facing escape APIs.

Outside an active managed entry, ordinary observation rejects with
`PYTHON_SYNC_CONTEXT_REQUIRED` before demanding numerical work, including for
ready host data. The error remains a `JsException`; inspect `js_error.code`,
not a substring of its formatted traceback. Local CPU execution and readback
failures preserve the backend code, phase, cause and internal causal program
context. Remote physical failures use the bounded projection described below.
The internal runtime observer can reject
`SYNCHRONOUS_OBSERVATION_UNAVAILABLE` before admission when local readiness is
absent or an asynchronous predecessor still owns the queue. Managed CPU entry
establishes readiness before Python starts; that internal guard is not a JSPI
requirement or a second Python API.

Managed GPU observation consumes authoritative shared completion from the
independently progressing physical worker. It may park the interpreter, but
does not require a local Promise callback to advance the calculation. GPU
addition, [multiplication](tensor-multiplication.md), total sum, shape-only views
and functional gradients share the ordinary runtime path.
[Backward and persistent gradient slots](backward-gradients.md) use that same
path, including immediate ordinary Python observation. [Basic SGD](sgd.md)
supports enabled WebGPU parameters and same-device gradients within its
[qualified GPU environment](../compatibility.md#gpu-sgd-evidence). Dimensional
reduction and broader optimizer options and modes remain outside the declared domains.
Missing backend or unsupported computation is an explicit capability error,
not implicit CPU execution.

Physical GPU errors cross a bounded diagnostic boundary: code, message,
scalar backend/phase/program-slot locators and the immediate native cause's
name/message survive, with explicit truncation when needed. The cause is a
reconstructed diagnostic, not the original remote exception object, stack or
nested cause graph. The local runtime still attaches its causal invocation context.
This differs from a local CPU failure's directly retained cause; applications
must inspect available fields rather than assume remote object identity.

Ordinary Python temporary wrappers release their runtime handles without
manual per-expression close. Cycles and retained tracebacks follow their actual
Python owners. The host closes the script binding to drain session resources;
keeping old Python references does not allow them to rebind to a fresh session.

## Compatibility evidence boundary

[`python-tensor-oracle.json`](../../js-tests/fixtures/python-tensor-oracle.json)
names PyTorch 2.14.0's actual wheel revision and source tag, and Pyodide 314.0.6's
source revision. Its maintained generator records finite/empty/float32-edge
addition results, scalar and nested result structures, metadata and selected
native error classes. Other rejection
tests explicitly exercise Tabgrad-only limits; they must not be described as
matching PyTorch's much larger supported surface.

The CPU scalar/SIMD kernel contract, Python interpreter support and a release's
published API coverage are separate evidence dimensions. Agreement on these
fixtures alone is not a claim about all PyTorch operations or browsers.
