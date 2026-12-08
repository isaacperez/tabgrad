# JavaScript tensor API

This document is the user reference for calling the Tabgrad tensor runtime
directly from JavaScript. It describes a deliberately narrow but complete
execution path: contiguous `float32` tensors on CPU with
out-of-place elementwise addition and multiplication, 2D matrix products, total sum and shape-only
shared-storage views, persistent equal-shape copy, functional first-order gradients
and backward with persistent gradient associations. A narrow contract is useful here because it
lets a reader see the complete lifecycle—admission, lazy recording, WebAssembly
execution, observation, and release—without implying support for tensor
features that have not been established by tests. An explicitly acquired
[WebGPU session](reference/webgpu-runtime.md) also supports contiguous float32
creation, addition, multiplication, 2D matrix products, total sum, views, functional first-order
gradients and asynchronous observation through this same API.
Its operation domain and physical limits are separate from CPU support.

[`float16`](reference/float16.md) and [`bfloat16`](reference/python-tensors.md#bfloat16-tensors)
are explicit choices for creation, whole-storage
views, same-type add/mul with broadcasting, total sum and two-dimensional
matrix products on both backends. This compact
domain has its own numerical rules and excludes differentiation and mutation.

`session.sgd(parameters, options?)` provides [basic SGD](reference/sgd.md) on CPU
and an enabled WebGPU device,
including groups, closures, reset and independently owned optimizer lifetime.

Python does not sit between this API and the runtime. Any Python compatibility
layer uses the same TypeScript semantic runtime as this JavaScript interface;
Tabgrad does not define a separate numerical engine for each frontend.

`Tensor.sum()` is documented in the [total sum reference](reference/tensor-sum.md).
It takes no arguments and returns a deferred rank-zero tensor. That reference
also explains empty input, floating-point accumulation and unsupported options.

`Tensor.matmul(other)` is documented in the [2D matrix product reference](reference/tensor-matmul.md),
including contraction, numerical association, empty inputs and both gradients.

`Tensor.mul(right)` is documented in the
[multiplication reference](reference/tensor-multiplication.md). It takes one
broadcast-compatible tensor and returns a deferred elementwise product.

`RuntimeSession.grad(output, inputs, gradient?)` is documented in the
[functional gradient reference](reference/functional-gradients.md). It returns
lazy untracked gradient handles, with independently closeable entries in input
order. Creation accepts `requiresGrad: true`; read-only `Tensor.requiresGrad`
reports tracking. Ordinary creation defaults to nontracking.

`Tensor.backward(gradient?, options?)` and read/write `Tensor.grad` use the
[backward reference](reference/backward-gradients.md). Gradient slots preserve
semantic identity independently of numerical aliases and public exposure leases.
The bounded first-order domain covers both CPU and an enabled WebGPU device.

`RuntimeSession.noGrad(callback)` disables new derivative recording for a
synchronous or Promise-returning callback, preserving its result and restoring
the captured previous mode on completion or failure. It shares the Python
`torch.no_grad()` owner. The [recording reference](reference/gradient-recording.md)
defines overlap, factory exceptions and views whose advertised tracking has no
ordinary derivative accumulator.

`Tensor.copy_(source)` preserves handle identity and updates its CPU or WebGPU alias family.
The [copy reference](reference/tensor-copy.md) defines active/no-grad guards,
versions, captured reads, mandatory progress and failure.

## Browser delivery requires no developer toolchain

The [distribution design](architecture/browser-distribution.md) explains why
the module tree and matching assets stay together, how package and static
delivery relate, and which integration assumptions need separate qualification.

A web application serves the files emitted under `dist/` by the Tabgrad build.
The application imports `index.js`; Tabgrad resolves `manifest.json` beside that
module and loads one compatible WebAssembly module when observation first
demands CPU computation. Reading already available host data needs no module
load. Browser users do not install Node.js, npm, Rust, Cargo, TypeScript, a
native tensor library, or a browser extension.

The web server must serve `.wasm` files as `application/wasm` and preserve the
relative, same-origin artifact paths in the generated manifest. The runtime
uses Web Cryptography to verify each selected module's SHA-256 digest, so the
page must run in a secure context or a browser-trusted local context such as
loopback HTTP. Cross-origin hosting of the manifest itself also needs ordinary
Cross-Origin Resource Sharing permission. A content-security policy must permit
WebAssembly compilation. The development toolchain and build command are
documented in [Development environment and commands](development.md).

## Create, compute, observe, and release

The public module exports `createRuntimeSession`, `createWebGpuRuntimeSession`,
`RuntimeSession`, `Tensor`, `SGD`, and `TabgradError`. A session owns a WebAssembly CPU
context and its linear memory; the GPU factory additionally acquires a
session-owned GPU device. A tensor handle belongs to exactly one session.

Those exported classes expose only the methods described in this reference.
Backend dispatch, semantic-state access, and test instrumentation are kept in
module-private closures or non-public test entry points; an `@internal` type
annotation alone is not treated as JavaScript runtime encapsulation.
`Tensor` is exported so applications can use the class identity, but only a
runtime session can construct a valid tensor handle; calling `new Tensor()` from
JavaScript fails with `INVALID_TENSOR`.

```javascript
import { createRuntimeSession } from "./tabgrad/index.js";

const session = createRuntimeSession();
const left = session.tensor([1, 2, 3]);
const right = session.tensor([4, 5, 6]);
const sum = left.add(right);

console.log(sum.shape); // [3]
console.log(Array.from(await sum.toArray())); // [5, 7, 9]

left.close();
right.close();
sum.close();
await session.close();
```

`session.tensor(data, options?)` copies an iterable or array-like collection
into owned encoded storage. Its default and supported metadata are:

| Property | Supported value |
| --- | --- |
| Shape | Defaults to `[data.length]`; explicit scalar or multidimensional shape with the same element count |
| Data type | `float32` by default. Also accepts explicit `float16`, `bfloat16`, `bool`, `int32` or `int64` within the [operation support table](compatibility.md#tensor-dtypes-by-operation). |
| Device | `cpu` by default; explicit `webgpu` in a GPU-enabled session |
| Layout | `contiguous` |
| Gradient tracking | `requiresGrad` defaults to `false`; `true` enables float32 gradients on the selected supported device |

When supplied, `options.shape` must be an actual array of non-negative safe
integers. Their product must equal the copied data length. The empty shape `[]`
describes one scalar element, not an empty tensor. Any zero dimension makes the
count zero; all dimensions, including those after a zero, are still validated.
For a nonempty shape the product must also be a safe integer. Shape validation
does not promise that an arbitrarily large payload can be allocated.

The runtime freezes an owned copy of the dimensions. Subsequent mutations of
the caller's array cannot alter the tensor. `null`, non-array shapes, invalid
dimensions and mismatched element counts fail with `INVALID_SHAPE`. Runtime
validation remains necessary even with the static `readonly number[]` type.
Data is always flat; nested JavaScript arrays are not accepted as tensor data.

For example, `session.tensor([1, 2, 3, 4], { shape: [2, 2] })` describes two rows
of two values. `session.tensor([2], { shape: [] })` describes a scalar, while
`session.tensor([2])` describes a one-element vector. See
[tensor shape](concepts/tensor-shape.md) for the distinction between structure
and contiguous storage.

`left.add(right)` validates both operands synchronously and returns a new
tensor handle. It does not prepare or submit numerical backend work.
The operands must be open, belong to the same session and device, and have
broadcast-compatible shapes. Both tensors must use the same dtype
(`float32`, `float16`, or `bfloat16`). The result keeps that dtype. See
[tensor dtypes by operation](compatibility.md#tensor-dtypes-by-operation) for
the other operations. Align dimensions from the right. Each pair must
be equal or include a singleton, and missing leading axes act as singletons.
For example, `[2, 1]` and `[3]` produce `[2, 3]`, and a scalar `[]` can pair
with any supported shape. Zero with one produces zero, but empty payloads
still require compatibility at every axis. Equal element counts alone are
insufficient. The inferred output must fit the selected device independently
of its inputs. No expanded input tensor is required.
The same rule applies to `mul`; [broadcasting and receiving gradients](architecture/broadcasting.md)
defines numerical and identity distinctions when gradients reduce back to an
input shape. Seeds and persistent gradient assignments still require exact shapes.
The runtime checks handle identity in its module-private registry: inheriting
from `Tensor.prototype` or wrapping a tensor in a JavaScript `Proxy` does not
forge a valid handle. Invalid handles fail with `INVALID_TENSOR` before backend
loading. The result is out of place: it has independent logical storage.

`tensor.view(shape)` returns a new handle sharing the original numerical
storage, with independently owned shape metadata. The
[view reference](reference/tensor-view.md) defines inference, errors, lifetime
and the contiguous-only boundary.

`tensor.toArray()` returns a Promise for an independent flat `Float32Array` in
row-major order at every rank. Use `tensor.shape` to interpret its dimensions;
empty readback does not discard trailing shape metadata. Ready
CPU host data is copied directly; it is not uploaded to WebAssembly solely for
readback. When computation is required, the runtime forms an immutable finite
executable program for the demanded dependencies, prepares one WebAssembly
module, copies host inputs into its linear memory and invokes the coarse
numerical kernels. Intermediate results remain resident in WebAssembly memory;
observing one result does not execute an unrelated pure operation. Explicit
GPU values use the [GPU observation flow](flows/webgpu-observation.md), with
device residency and staging readback rather than WebAssembly storage.

`Tensor.gt(other)` compares same-device tensors of any supported dtype and
returns a bool tensor. The operand dtypes and ranks determine their common
comparison type. JavaScript takes tensor operands.
Observe boolean results as numeric zeros and ones with `toArray()`, or use
`toArray({ format: "typed" })` for the compact `Uint8Array` result.
Floating types use `Float32Array` with either form. See
[boolean tensors and comparison](reference/python-tensors.md#greater-than-comparison).

`session.where(condition, input, other)` takes a bool condition and two
tensors from the same device and session. It returns a tensor synchronously.
The three shapes broadcast, and the two branch types determine the result dtype.
See
[selection and branch gradients](reference/python-tensors.md#select-with-a-boolean-mask).

`await session.where(condition)` finds where a tensor is nonzero. On CPU and
WebGPU it accepts all six supported dtypes and returns one same-device
`int64` vector per input axis in row-major order. Each vector has one entry
per match. A scalar returns one vector, containing `0` for true or no entries
for false. Empty axes yield empty vectors. Pass them directly to
`indexSelect` or read them with `toArray({ format: "typed" })`. Each handle
can close independently. See
[finding coordinates](reference/python-tensors.md#find-coordinates-in-a-tensor).

`tensor.argmax(dim?, keepDim?)` returns an untracked int64 tensor for float32,
float16, bfloat16, int32 and int64 inputs. Omit the numeric axis or use `null`
for a whole-input reduction.
`session.tensor(values, { dtype: "int64" })` accepts in-range BigInts or safe
integer Numbers. Int32 creation also accepts safe in-range integers. Pass
`{ format: "typed" }` to observe signed values as `Int32Array` or `BigInt64Array`.
See [argmax and signed tensors](reference/python-tensors.md#find-the-index-of-a-maximum).

Local work with a ready backend may finish during `toArray()` itself, before
the returned Promise's callbacks run. Those callbacks retain ordinary
JavaScript scheduling. Failures of accepted execution still reject the Promise
rather than becoming synchronous throws. The same
[request progression](components/runtime-observation.md) serves ordinary Python
observation; no second engine is selected by the caller's waiting convention.

The executable program contains JavaScript metadata collections because the
backend needs an ordered list of logical values and computations. It never
contains tensor payloads in JavaScript arrays, backend memory offsets, pointers,
or WebAssembly objects. The numerical data stays in the materialization table
until backend preparation binds it to physical allocations. This distinction
keeps the program immutable and backend-facing without turning it into a second
numerical storage system.

An executable program belongs to the observation request that formed it. A
resident materialization stores its physical allocation and owning backend, not the complete
program that happened to produce or reuse it. Observing an already resident
tensor forms a fresh binding program for readback, with an alias slot when it
has a separate logical view identity. Consequently, a
small live tensor cannot retain an arbitrarily large completed downstream graph
or inherit that graph's diagnostic identity.

`tensor.close()` releases the public handle and is idempotent. A pending result
keeps the exact input values it needs alive even if their handles close first.
`session.close()` rejects new work, drains observations already accepted by the
session, releases resident allocations, and is also idempotent. Applications
should close long-lived tensors and sessions explicitly rather than depending
on JavaScript garbage-collection timing.

Closing invalidates public handles immediately, even if releasing a backend
resource fails. `tensor.close()` can throw that cleanup failure; repeating it
does not retry the release. `session.close()` always returns its shared Promise,
including during a reentrant cleanup callback. It attempts independent safe
cleanup and backend closure before settling that Promise. One cleanup failure
is preserved unchanged; several are retained in an `AggregateError` in attempt
order. An aggregate can contain another aggregate from a nested owner, preserving
its original causes rather than flattening or replacing them.

A failure while retiring an accepted request's pins is reported by session
close, not substituted for the request's result or execution error. Close does
not replay an execution failure already delivered to its caller, nor a cleanup
failure already thrown by an explicit tensor close. Logical ownership ending
does not prove physical reclamation: unacknowledged GPU cleanup remains a
failure with unknown physical completion, not a successful close.

Use `input.indexSelect(dim, indices)` to select slices along an axis. It accepts
all six contiguous source dtypes and a scalar or vector of int32 or
int64 indices. Inputs must share the runtime session and device. The result
retains the source dtype, order of selection and repeated entries. Read signed
integer results with `toArray({ format: "typed" })`. Floating-point sources support
first-order gradients on CPU and GPU. Repeated indices add their contributions
in index order. The rounding boundary for compact gradients depends on the
axis, input rank and index dtype. There is no gradient for the indices.

`indexSelect()` returns a tensor handle synchronously. Bad arguments fail at
the call, including a nonempty index into an empty selected axis. If an
admitted selection contains an out-of-range value, its asynchronous
observation, such as `await result.toArray({ format: "typed" })`, rejects with
`INDEX_OUT_OF_BOUNDS` on CPU or WebGPU. This also applies to an empty result
with nonempty indices and to an observation that depends on a failed
selection or its gradient. A dependent `copy_` can accept the write and later
fail without publishing the invalid result. See the
[shape and bounds reference](reference/python-tensors.md#select-values-along-an-axis).

## Select a manifest location

The [package installation reference](reference/browser-package.md) describes
public package entries and how an application serves the complete matching
static tree. Package aliases and browser module URLs have different roles.

By default, `createRuntimeSession()` resolves `manifest.json` relative to the
imported Tabgrad module. An application that hosts assets elsewhere can provide
an absolute or module-relative URL:

```javascript
const session = createRuntimeSession({
  manifestUrl: new URL("./assets/tabgrad/manifest.json", import.meta.url),
});
```

Module-variant forcing belongs only to Tabgrad's internal test entry point. The
ordinary API detects WebAssembly SIMD support and selects either `simd128` or
the scalar module. Variant selection changes the physical kernel, not tensor
meaning, and an incompatible or corrupt artifact fails rather than falling
back to JavaScript arithmetic.

## Set independent memory limits

`createRuntimeSession({ memoryLimits })` and the GPU-enabled factory accept
independent CPU linear-memory and logical update limits. The default for each
is 64 MiB; a session can explicitly request up to 256 MiB of CPU linear memory
without raising its logical update allowance. A context initially allocates
2 MiB, rather than its maximum. See the
[capacity reference](reference/memory-capacity.md) for exact fields, validation,
host-copy boundaries, diagnostics and errors.

## Errors are part of admission and execution

`TabgradError` has a stable `code`, a human-readable `message`, and immutable
`details`. Errors that can be determined from tensor metadata are thrown by
`tensor()`, `add()`, `mul()`, `sum()`, `view()` or `grad()` before any backend submission. Loading, ABI, memory, and
kernel errors reject the promise returned by `toArray()`.

An asynchronous backend error records its `webassembly-cpu` or `webgpu` domain and its
specific failure phase in `details`. It also retains, as internal diagnostic
context, the demanded immutable executable program, its declared domain, the
causal operation and stable source provenance, and the applicable backend
endpoint. A failure attributable to a particular kernel or encoding step also
identifies its causal output slot. An aggregate device/error-scope failure
without that information retains the demanded program and root context rather
than guessing which physical instruction failed. That program is not added to
the public tensor API. When the browser or WebAssembly engine supplies a native
error, `cause` preserves it. Repeated observations of one cached preparation
failure receive distinct error objects and therefore cannot acquire another
invocation's program or provenance.

| Code | Meaning |
| --- | --- |
| `CLOSED_SESSION`, `CLOSED_TENSOR` | An operation used an explicitly closed lifetime. |
| `DIFFERENT_SESSION`, `INVALID_TENSOR` | An operation mixed sessions or received something other than a Tabgrad tensor handle. |
| `INVALID_DATA`, `INVALID_SHAPE` | Input data or its contiguous shape is invalid. |
| `INDEX_OUT_OF_BOUNDS` | An index value is outside the selected axis. A dependent observation or effect may report the error. |
| `SHAPE_MISMATCH` | Binary operand shapes or a gradient seed and output shape differ. |
| `GRADIENT_NOT_TRACKED`, `UNUSED_INPUT`, `INVALID_GRADIENT`, `UNSUPPORTED_GRADIENT`, `CONSUMED_HISTORY` | A functional derivative request violates its [tracking, seed or history contract](reference/functional-gradients.md). |
| `UNSUPPORTED_DTYPE`, `UNSUPPORTED_DEVICE`, `UNSUPPORTED_LAYOUT` | Metadata is outside the table above. |
| `BACKEND_MANIFEST_INVALID`, `BACKEND_HASH_MISMATCH` | Distributed metadata or bytes fail validation. |
| `BACKEND_ABI_MISMATCH`, `BACKEND_CAPABILITY_MISMATCH` | A backend cannot satisfy the declared ABI or computation contract. |
| `BACKEND_LOAD_FAILED` | Fetch, parsing, compilation, or instantiation cannot initialize the context. |
| `BACKEND_STATUS_ERROR`, `BACKEND_TRAP` | A kernel rejects its call or traps; a trapped context is quarantined. |
| `RESOURCE_EXHAUSTED` | A request exceeds its backend's allocation or execution extent. |

Unsupported behavior is never silently moved to another device or evaluated with a
JavaScript numerical loop.

## Diagnostics and cost model

`session.diagnostics()` returns a snapshot intended for inspection and
performance evidence. It reports module-load count, selected module variant,
kernel-call count, host-to-WebAssembly and WebAssembly-to-host byte and copy
counts, live and high-water tensor payload and aligned allocation bytes, total
WebAssembly memory, and separated manifest-fetch, module-fetch, integrity,
compilation, and instantiation durations. It also reports the current number
of public tensor handles, semantic tensor values, recorded operations,
materialization records, accepted observation requests, owned derivative nodes
and saved logical operand pins. `liveDerivativeNodes` includes owned leaf endpoints,
excluding dormant leaf entries without history-edge owners;
`liveSavedValues` counts pins rather than distinct buffers or bytes. These semantic
counters make it possible to distinguish a retained computation from
WebAssembly memory growth and to check that explicit shutdown retires owned
semantic resources. Reading diagnostics can flush scheduled semantic cycle
retirement before taking the snapshot. It does not demand tensor computation,
but it is not passive timer instrumentation; see the
[semantic lifetime contract](components/semantic-value-lifetimes.md). The separate
`webgpu` snapshot reports GPU ownership, queue checkpoints and unknown
completion; see the [GPU diagnostics reference](reference/webgpu-runtime.md#inspect-the-gpu-resource-domain).
Top-level backend counters retain their CPU meaning.

Copy counters describe the named WebAssembly boundaries, not every host or
Python allocation. A ready-host observation creates an owned host copy without
incrementing upload or readback counters. An immediately completed local request
has already released its request lease even if its Promise callback has not run.

For a CPU addition of two distinct length-`n` host inputs, the first observation
uses one `4n`-byte import for each input, one `4n`-byte output allocation, one
kernel call independent of `n`, and one `4n`-byte result readback. This appears
as two host-to-WebAssembly copies and one WebAssembly-to-host copy. A later
observation of the same resident value performs another readback but no new
input upload or kernel call. Alignment and module-private memory are bounded
separately. Reusing resident inputs does not copy them from JavaScript again,
and released allocation ranges return to the session pool.

The JavaScript unit suite checks admission, lazy loading, scalar and SIMD
modules, finite chains, the raw ABI, structured failures, copy and call counts,
and allocation reuse. The browser integration suite runs the scalar and SIMD
paths in both Chrome and Firefox. Exact commands and environment requirements
are in [Development environment and commands](development.md); release-level
browser and PyTorch claims remain governed by the
[compatibility record](compatibility.md).
