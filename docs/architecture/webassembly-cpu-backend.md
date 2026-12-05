# WebAssembly CPU backend

This chapter explains how Tabgrad turns CPU kernel source into numerical work
that a browser can execute. It is written for contributors who know JavaScript
or systems programming but have not designed a WebAssembly tensor backend.

Saying that “the CPU backend uses WebAssembly” leaves several important
questions unanswered. WebAssembly is the executable format understood by the
browser; it is not the language in which people must author every kernel. It
also does not decide who owns linear memory, how TypeScript passes tensor
locations to compiled code, which vector instructions a browser supports, or
how a failure becomes a useful Tabgrad error. Those decisions determine whether
the backend can remain simple, fast, and usable without installing development
tools on the end user's computer.

Tabgrad therefore separates three roles inside the CPU path:

- Rust is the source language for CPU numerical kernels.
- The build produces WebAssembly modules before the library is distributed.
- A TypeScript adapter inside the CPU backend loads one compatible module,
  owns its memory and instances, and connects it to Tabgrad's ordinary backend
  execution contract.

The browser receives prebuilt JavaScript, WebAssembly, and WebGPU Shading
Language assets. Rust and Cargo are build-time tools, not browser requirements
and not runtime dependencies downloaded or installed by an end user.

## What is compiled, and where

Zero-install browser use does not mean that no compilation occurs. It means
that the person running Tabgrad does not install a compiler or native tensor
library. The expensive and reproducible source build happens when Tabgrad is
produced; the browser performs only the platform compilation needed to execute
portable assets on the user's actual CPU and GPU.

```mermaid
flowchart LR
    subgraph Build[Tabgrad build and release]
        Rust[Rust kernel source] --> RustCompiler[Rust compiler]
        RustCompiler --> Wasm[Prebuilt WebAssembly modules]
        TypeScript[TypeScript source] --> JavaScript[Browser JavaScript package]
        WGSLSource[WGSL kernel source] --> WGSLAsset[Distributed WGSL assets]
    end

    subgraph Browser[User's browser]
        JavaScript --> JavaScriptEngine[JavaScript engine]
        Wasm --> WasmCompiler[WebAssembly validation and machine-code compilation]
        WGSLAsset --> PipelineCompiler[WebGPU and graphics-driver pipeline compilation]
        WasmCompiler --> CPUExecution[CPU execution]
        PipelineCompiler --> GPUExecution[GPU execution]
    end
```

WebAssembly is a portable instruction format, not the final machine code for
every processor. A browser can compile and instantiate it while the response is
being streamed, then reuse the resulting stateless module for multiple
instances or workers. WGSL remains portable shader source because the browser
and graphics driver must translate it for the selected GPU. Pipeline creation
is therefore a visible asynchronous preparation cost that the WebGPU backend
can cache but cannot pretend does not exist.

## Browser reach and capability checks

Baseline WebAssembly is widely available in modern browsers, but neither
Tabgrad nor a standard can guarantee execution in every browser configuration.
A content-security policy can prohibit WebAssembly compilation, an older engine
can lack a required instruction feature, memory limits vary, and embedded web
views can expose a narrower platform. The scalar module minimizes the required
CPU feature set; the fixed-vector module is selected only after its exact
WebAssembly SIMD requirements have been validated.

WebGPU has a narrower compatibility surface. It requires a secure browser
context, a browser implementation, a usable graphics adapter, and sufficient
device features and limits. Tabgrad checks those facts rather than inferring
them from a browser name. If an explicitly selected backend is unavailable or
cannot admit a program, the request fails with that reason; unavailability does
not silently move numerical work to the other backend.

The standards and browser APIs provide the mechanism. A Tabgrad release's
supported browsers, devices, features, and data types remain bounded claims in
the [compatibility record](../compatibility.md), backed by tests in those exact
environments.

## How the CPU path fits into Tabgrad

The TypeScript semantic runtime remains the only owner of tensor meaning,
automatic differentiation, demand selection, and executable-program formation.
The CPU backend does not repeat those responsibilities in Rust. It receives a
finite [`ExecutableProgram`](internal-representations.md), prepares CPU work for
that program, and invokes compiled kernels over backend-resident data.

```mermaid
flowchart LR
    Frontend[Python or JavaScript frontend]
    Runtime[TypeScript semantic runtime]
    Program[Finite ExecutableProgram]

    subgraph CPU[WebAssembly CPU backend]
        Adapter[TypeScript CPU adapter<br/>capabilities, preparation, memory, errors]
        Boundary{{Versioned raw WebAssembly ABI}}
        Module[Prebuilt WebAssembly module<br/>Rust-authored numerical kernels]
        Memory[(Imported linear memory<br/>resident tensors and workspaces)]
        Adapter --> Boundary --> Module
        Adapter --> Memory
        Module --> Memory
    end

    Frontend --> Runtime --> Program --> Adapter

    subgraph GPU[Independent WebGPU backend]
        WGSL[WGSL kernels and GPU resources]
    end

    Program -. explicit alternative target .-> WGSL
```

The two backend branches share the program's semantics, not an implementation.
Choosing the CPU path does not route numerical loops through JavaScript.
Choosing WebGPU does not invoke the WebAssembly module. Moving data between the
two is an explicit transfer program, never a hidden fallback.

## Why Rust is a build language rather than a browser layer

A browser cannot execute Rust source directly. During development and release,
the Rust compiler translates the kernel library into WebAssembly bytecode. The
browser then validates, compiles, and instantiates that bytecode through its
standard WebAssembly API. This is ahead-of-time translation from Rust to a
portable browser artifact; it does not prescribe how a browser internally
turns WebAssembly into machine instructions.

Rust was selected after a bounded comparison with AssemblyScript, Zig, direct
TypeScript emission, handwritten WebAssembly text, and binding generators. Rust
and Zig produced the same relevant performance class in the experiment. Rust
was chosen because Tabgrad expects the language and toolchain to impose less
long-term maintenance churn while still providing explicit memory control and
portable scalar and vector kernels. The private application binary interface
described below deliberately prevents this source-language choice from leaking
into the semantic runtime or public API.

TypeScript is still required on the host side because browser WebAssembly and
WebGPU APIs are JavaScript APIs. Its job is orchestration and small metadata
work: it selects an artifact, owns memory and instances, binds offsets, invokes
kernels, and translates status into structured errors. Per-element arithmetic
and other large numerical loops belong in Rust-authored WebAssembly kernels.

## One portable scalar module and one fixed-vector module

The portable CPU distribution contains two baseline WebAssembly modules built
from the same kernel contract:

1. The **scalar module** uses the baseline WebAssembly instruction set and is
   the compatible choice when the required vector feature is unavailable.
2. The **fixed-vector module** uses WebAssembly single-instruction,
   multiple-data instructions, commonly called WebAssembly SIMD, to process a
   fixed number of values per instruction.

The CPU backend obtains its capability facts once and selects the compatible
variant. Direct JavaScript use may fetch, validate and compile it lazily on
first CPU demand because that caller can await preparation. Managed Python
prepares the selected module once before the first managed script enters the
interpreter, within the host's asynchronous run boundary. The host reserves
entry before preparation so overlap rejects immediately and cooperative close
joins accepted preparation. Failure settles that host call explicitly.

This difference prevents ordinary Python CPU observation from waiting on an
initialization Promise queued on its own parked worker. The compiled module
is reused; a context's memory and instance may be created synchronously from
it when needed. CPU numerical execution remains local. Module readiness does
not compute tensors, force graph evaluation or make preparation a per-operation
cost. The [observation decision](python-observation.md#prepare-cpu-execution-before-entering-python)
explains the startup tradeoff and host contract.

A context uses one selected baseline module; it does not instantiate both and
race them. Selection is visible in backend capabilities and diagnostics but
does not change tensor semantics. The two entry arrows below differ only in
when the same preparation is required.

```mermaid
flowchart TD
    Need[Direct JavaScript first CPU demand]
    Python[Managed Python before first script execution]
    Snapshot[CPU capability snapshot]
    Vector{Required WebAssembly SIMD available?}
    Scalar[Load scalar module]
    Simd[Load fixed-vector module]
    Context[CPU backend context<br/>one selected baseline variant]

    Need --> Snapshot --> Vector
    Python --> Snapshot
    Vector -->|No| Scalar --> Context
    Vector -->|Yes| Simd --> Context
```

Splitting the kernel library into more modules is not automatically an
optimization. It can reduce the bytes needed for one workload while increasing
requests, compilation work, metadata, and cache complexity. A different module
partition is valid only when comparable size and startup measurements justify
it and the partition preserves the memory contract described below.

## The private raw WebAssembly ABI

An **application binary interface**, or ABI, is the exact low-level agreement
between separately compiled code and its caller. Here it is the private
boundary between the TypeScript CPU adapter and a WebAssembly module. It is not
the frontend contract and it is not `ExecutableProgram` serialized into linear
memory.

Tabgrad owns and versions this ABI. Calls cross it using WebAssembly primitive
numbers and offsets into linear memory. A simple kernel can receive fixed
primitive arguments directly. A kernel with many shapes, strides, offsets, or
options can receive the offset of a versioned descriptor written into memory.
Rust objects, JavaScript arrays, strings, closures, WebAssembly SIMD values, and
allocator-owned pointers do not cross the boundary.

```mermaid
flowchart TB
    Program[ExecutableProgram<br/>semantic and backend-neutral]
    Preparation[CPU preparation<br/>select kernels and physical call plan]
    Descriptor[Optional versioned call descriptor<br/>offsets, lengths, shapes, strides, options]
    Export[Coarse named kernel export<br/>primitive arguments and memory offsets]
    Status[Numeric status and optional error record]

    Program --> Preparation
    Preparation --> Descriptor --> Export --> Status
```

The distinction keeps both sides small:

- `ExecutableProgram` describes legal finite computation for any backend.
- CPU preparation chooses a private sequence of coarse kernel calls.
- The ABI describes how one such call refers to bytes in one WebAssembly
  memory.

Named exports are the simplest default for coarse kernel families. Tabgrad does
not add an opcode interpreter or a second scheduler merely to reduce the export
count. The exact export grouping remains private and may change with the ABI
version; public frontends and semantic records cannot depend on it.

Every ordinary kernel call returns a numeric status. The TypeScript adapter
maps that status and, when needed, a caller-owned error record in linear memory
to a structured Tabgrad error. A trap, incompatible manifest, out-of-memory
condition, or corrupted contract quarantines the affected backend context when
continuing could reuse invalid state. It never triggers a JavaScript numerical
fallback.

Binding generators such as `wasm-bindgen` and packaging wrappers such as
`wasm-pack` are not part of this boundary. They solve useful high-level Rust to
JavaScript interoperability problems, but their generated object and memory
conventions would make the hot numerical contract less explicit. A generated
binding can be reconsidered only if it preserves the raw ABI, ownership, size,
and call-overhead requirements with simpler total maintenance.

## Version 1 raw ABI and module capabilities

The raw ABI profile gives the general boundary above an exact,
small instance. The generated JSON manifest has schema version 1 and takes its
module version from the CPU kernel catalogue. It declares ABI version 1, 32-bit addresses, non-shared memory, the
capabilities listed in the export table below, one `env.memory` import, an
initial 32-page memory, a
maximum 4096-page memory, and 16-byte host-arena alignment. The actual imported
memory uses the session's independently resolved maximum, 1024 pages by default.
Each scalar or
`simd128` variant records its relative path, byte length, required features, and
SHA-256 digest. The CPU kernel catalogue owns the supported module version
and required capability table. Both the manifest producer and the loader
consume that profile. The Rust kernel groups supply the corresponding raw
capability bits.

The adapter validates the manifest before using it, selects one variant from a
WebAssembly feature probe, fetches only that module, verifies its byte length
and digest, compiles it, and inspects the compiled module's actual imports. A
module must import exactly one non-shared memory as `env.memory`; an additional
or renamed import is an ABI mismatch. The adapter then creates the bounded
memory, instantiates the compiled module, and validates these exports:

| Export | Signature | Meaning |
| --- | --- | --- |
| `tabgrad_abi_version` | `() -> u32` | Returns `1` for this ABI profile. |
| `tabgrad_capabilities` | `() -> u32` | Returns the required capability bits in the CPU kernel catalogue, including `typed-gradient` and `typed-selection`. |
| `tabgrad_arena_base` | `() -> u32` | Returns the first byte available to the host allocator. |
| `tabgrad_argmax_f32` / `tabgrad_argmax_f16` / `tabgrad_argmax_bf16` / `tabgrad_argmax_i32` / `tabgrad_argmax_i64` | `(input_offset, output_offset, groups, terms, inner) -> u32` | Reduces contiguous or strided groups within a whole contiguous span. Writes the first maximum's original index as signed int64 for each group. |
| `tabgrad_index_select_{u8,u16,u32,u64}_{i32,i64}` | `(input_offset, index_offset, output_offset, bound_low, bound_high, count, inner, output_elements) -> u32` | Checks the full signed index range before copying contiguous slices. The high bit of an index failure status identifies it as a payload error. The remaining bits give the position. |
| `tabgrad_index_select_grad_i32` / `tabgrad_index_select_grad_i64` | `(seed_offset, index_offset, output_offset, bound_low, bound_high, count, inner, output_elements) -> u32` | Validates indices with the same status convention, clears the distinct float32 result and accumulates the seed in index order. Here `output_elements` describes the source-shaped gradient. |
| `tabgrad_index_select_grad_{f16,bf16}_{i32,i64}` | The gradient offsets and extents above followed by `scratch_offset`. | Writes compact gradients in index order. A nonzero scratch offset supplies one validated four-byte ordinal per index for once-rounded accumulation. Zero selects per-addition rounding. |
| `tabgrad_add_f32` | `(left_offset, right_offset, output_offset, length) -> u32` | Adds two contiguous `float32` input ranges into a distinct output range. |
| `tabgrad_sum_f32` / `tabgrad_sum_f16` / `tabgrad_sum_bf16` | `(input_offset, output_offset, input_length) -> u32` | Reduces the contiguous input to a distinct scalar of its dtype. |
| `tabgrad_mul_f32` | `(left_offset, right_offset, output_offset, length) -> u32` | Multiplies two contiguous `float32` input ranges into a distinct output range. |
| `tabgrad_expand_f32` | `(input_offset, output_offset, output_length) -> u32` | Repeats one stored scalar into a distinct contiguous output range. |
| `tabgrad_add_alpha_f32` | `(parameter_offset, gradient_offset, output_offset, length, alpha_bits) -> u32` | Writes coefficient-bearing float32 addition into a distinct output range. The coefficient is captured float32 bits, not a memory address. |
| `tabgrad_matmul_f32` / `tabgrad_matmul_f16` / `tabgrad_matmul_bf16` | `(left_offset, right_offset, output_offset, M, K, N, flags) -> u32` | Computes a matrix product with sequential binary32 accumulation and one terminal rounding to its result dtype. Flags 0–3 transpose the effective left (bit 0) or right (bit 1) indexing without copying storage. |
| `tabgrad_broadcast_add_f32` | `(left_offset, right_offset, output_offset, packet_offset, packet_words) -> u32` | Adds projected float32 pairs using a validated private geometry packet. |
| `tabgrad_broadcast_mul_f32` | `(left_offset, right_offset, output_offset, packet_offset, packet_words) -> u32` | Multiplies projected float32 pairs using the same traversal and packet format. |
| `tabgrad_gt_f32` | `(left_offset, right_offset, output_offset, length) -> u32` | Compares equal-length float32 spans and writes one boolean byte per result. |
| `tabgrad_broadcast_gt_f32` | `(left_offset, right_offset, output_offset, packet_offset, packet_words) -> u32` | Compares projected float32 pairs and validates the one-byte output extent independently. |
| `tabgrad_gt_typed` | `(left_offset, right_offset, output_offset, extent, packet_words, reader_key) -> u32` | Selects typed readers once. With zero packet words the extent is the dense element count. Otherwise the extent is a checked broadcast packet offset. |
| `tabgrad_gt_scalar` | `(input_offset, output_offset, length, low_bits, high_bits, reader_key) -> u32` | Compares a checked tensor span with captured words in the comparison type. The key identifies both the reader and operand order. |
| `tabgrad_where_f32` / `tabgrad_broadcast_where_f32` | `(mask_offset, left_offset, right_offset, output_offset, length) -> u32` or the same offsets followed by `packet_offset, packet_words` | Selects float32 words using an independently checked byte mask. The projected form uses a three-operand packet. |
| `tabgrad_where_typed` | `(mask_offset, left_offset, right_offset, output_offset, extent, packet_words, reader_key) -> u32` | Selects a typed branch and converts its value to the result dtype. With zero packet words the extent is the dense element count. Otherwise it is a checked three-operand packet offset. |
| `tabgrad_where_{then,else}_gradient_{f32,u16}` / `tabgrad_broadcast_where_{then,else}_gradient_{f32,u16}` | `(mask_offset, seed_offset, output_offset, length) -> u32` or the same offsets followed by `packet_offset, packet_words` | Selects a seed word or positive zero. The compact forms move raw 16-bit words for either compact dtype. |
| `tabgrad_receive_f32` | `(input_offset, output_offset, packet_offset, packet_words) -> u32` | Reduces each ordered receiving group with the ordinary CPU float32 sum tree. |
| `tabgrad_receive_ordered_{f32,f16,bf16}` | `(input_offset, output_offset, packet_offset, packet_words) -> u32` | Receives a masked contribution in the pinned PyTorch CPU order with the same input and output dtype. |
| `tabgrad_gradient_cast` | `(input_offset, output_offset, length, reader_key) -> u32` | Converts a checked gradient payload between the admitted source and target dtypes. |
| `tabgrad_add_f16` / `tabgrad_mul_f16` | `(left_offset, right_offset, output_offset, length) -> u32` | Computes one stored binary16 sum/product per element in disjoint two-byte ranges. |
| `tabgrad_broadcast_add_f16` / `tabgrad_broadcast_mul_f16` | `(left_offset, right_offset, output_offset, packet_offset, packet_words) -> u32` | Uses the shared checked geometry and typed ranges for the float16 pointwise domain. |
| `tabgrad_add_bf16` / `tabgrad_mul_bf16` | `(left_offset, right_offset, output_offset, length) -> u32` | Computes one stored bfloat16 sum/product per element in disjoint two-byte ranges. |
| `tabgrad_broadcast_add_bf16` / `tabgrad_broadcast_mul_bf16` | `(left_offset, right_offset, output_offset, packet_offset, packet_words) -> u32` | Uses the same checked traversal and two-byte ranges for bfloat16. |

Both `kernels-scalar.wasm` and `kernels-simd128.wasm` implement the complete
module capability profile. The module version identifies that profile; the
ABI version identifies the primitive calling convention. A stale module profile
or missing required capability/export is rejected during preparation.

Each CPU kernel declaration binds an executable signature to its raw symbols,
calling layout, and capability bits. The declarations supply the CPU dispatch
lookup, the ordered manifest capabilities, and the function types validated in
both compiled artifacts. Manifest generation and runtime preparation check
the memory import, arena boundary, and required exports before any numerical
call. These checks verify integer parameter and result types by linking an
import-only WebAssembly module.

Operation-specific numerical, empty-range and cost contracts belong in the
[sum](../reference/tensor-sum.md) and
[multiplication](../reference/tensor-multiplication.md) and
[matrix product](../reference/tensor-matmul.md) references; internal
scalar expansion belongs to the [functional gradient reference](../reference/functional-gradients.md#numerical-and-execution-boundary).

All offsets and lengths are WebAssembly `i32` values interpreted as unsigned
32-bit integers. Each kernel checks its payload alignment (four bytes for
float32 and two for float16 or bfloat16), four-byte packet alignment, and the byte ranges
defined by its signature within the imported memory, and non-overlap between
the output and nonempty inputs. Input-to-input aliasing is legal. Status 0 means success; status 1 means
misalignment, status 2 means an out-of-bounds range, and status 3 means output
overlap. Status 4 means invalid geometry, including invalid matrix orientation flags; MK, KN and MN have
independently checked products and ranges, including empty calls. A nonzero status becomes a structured adapter error. A trap quarantines
the context because its physical state can no longer be assumed valid.

For nonempty broadcast forward, the `u32` packet contains rank, arity, output
count, each input count, then each coalesced axis's dimension and operand
strides, followed by private counters. The raw boundary checks exact packet
length, products, contiguous projections and spans before using those counters.
The packet is disjoint from all payloads. Singleton axes are removed and
adjacent axes coalesce only when all projections permit it. Empty forward uses
the existing zero-length dense call, without narrowing unused logical axes.
For admitted contiguous operands with a nonempty result, the adapter uses the
dense kernel when all operand element counts equal the result element count.
Smaller counts select the broadcast kernel and its packet. Encoded byte widths
do not enter this choice.

Receiving packets contain source count, group count, terms per group, group
rank and term rank, followed by `(dimension, stride)` pairs for each group and
term axis. Ordered axes must partition the contiguous source exactly; each
receiver visits only its own subsequence. A zero source can produce a nonempty
positive-zero output. Empty spans occupy no bytes. Packets and temporary
payloads remain invocation-owned, including rollback on status or trap.
The [broadcasting contract](broadcasting.md) owns logical projections,
receiving identity and numerical limitations rather than the raw packet format.

The adapter labels preparation failures by the phase that owns them: manifest
fetch, parsing, or validation; capability selection; module fetch; integrity
validation; compilation; instantiation; or ABI validation. Execution and
readback have distinct phase labels. Before an asynchronous error crosses the
observation boundary, the runtime associates it with the exact immutable
program for that invocation, its execution domain, the causal operation and
stable source provenance, and the CPU endpoint. A kernel status or trap carries
the computation's output slot, which identifies the exact failing occurrence
even when several operations share the same name and source. The association is
internal, request-scoped diagnostic state rather than a public
`ExecutableProgram` export, and a native browser or WebAssembly error remains
available as the error cause.

The version 1 adapter prepares and retains the complete validated context,
including its initial 32-page memory, through one cached preparation path.
Managed Python requests this preparation before entering its first script;
direct JavaScript reaches it on first CPU demand. Reusing the same path checks
the actual instance's ABI in both cases without duplicating the loader.
No tensor payload or numerical kernel is required to establish readiness.
The runtime includes explicit frontend preparation in session drain ownership,
so close cannot release the backend before accepted preparation settles.
Unlike a preparation failure caused by an existing execution request, a
pre-script setup failure has no operation or program provenance to attach.
The [script binding component](../components/python-script-binding.md#prepare-cpu-before-handing-control-to-python)
explains admission, cached failure and the visible startup cost.

The scalar and SIMD modules are compiled from the same Rust source with
opposite fixed `simd128` target-feature settings. SIMD elementwise kernels perform
four-lane arithmetic and handle their remaining zero to three elements with the
scalar tail. Coefficient addition uses promoted float64 pairs and ordered
residual/midpoint correction to preserve its single float32 rounding; its
scalar tail has the same contract. See the [SGD numerical decision](cpu-sgd.md#ordinary-arithmetic-and-qualification-requirements).
Neither module allocates, owns tensor metadata, interprets an
operation stream, or calls JavaScript per element.

## Memory belongs to the CPU backend context

WebAssembly kernels read and write a contiguous byte array called **linear
memory**. The TypeScript CPU adapter creates and imports that memory into the
selected module. The CPU backend context therefore owns the memory, arena,
module instance, reusable workspaces, allocation pools, and request leases as
one coherent physical lifetime.

An allocation's physical identity belongs to the allocator that created it.
The adapter checks that identity before reading or binding a live allocation;
the allocator checks it before release changes counters or free ranges.
Generation numbers distinguish context generations but cannot establish this
ownership, because independent contexts can have equal generation numbers.
Each allocation carries a private owner token shared with its allocator. The
token does not retain the allocator, memory or context, and validation needs no
allocation registry. Releasing an already released allocation remains a no-op.

The distributed module manifest records enough information to reject an
incompatible artifact before execution: module and ABI versions, content hash,
address width, shared-memory mode, import requirements, minimum and maximum
memory bounds, and required alignments. The module exports
`tabgrad_arena_base()`, which returns the first byte the host may use for tensor
storage and workspaces. Bytes below that boundary remain private to compiled
module state such as static data, stack, or thread-local storage.

```mermaid
flowchart TB
    Manifest[Module manifest<br/>identity and memory requirements]
    Adapter[TypeScript CPU adapter]
    Imported[Imported WebAssembly.Memory]

    subgraph Layout[One instance's linear address space]
        Private[Private prefix<br/>module static data, stack, optional thread-local state]
        Arena[Host arena from tabgrad_arena_base<br/>tensors, descriptors, workspaces, staging]
    end

    Manifest --> Adapter
    Adapter --> Imported --> Layout
    Private --> Arena
```

Growing a non-shared `WebAssembly.Memory` can detach the JavaScript views that
pointed at its earlier buffer. Shared memory growth can leave earlier views with
their old length. The CPU adapter renews every cached typed-array view after a
growth operation; callers cannot retain raw views as stable tensor identity.
Opaque physical references and backend-generation checks keep this mechanism
behind the backend contract.

An invocation using 32-bit WebAssembly addresses must place its complete
working set in the memory imported by that module instance. Giving the call a
“shard identifier” cannot allow it to dereference a second instance's memory.
Work that does not fit has only three honest outcomes:

- co-locate the required tensors and workspace in one compatible memory;
- use an explicitly planned and measured tiling or staging route whose copies
  and lifetimes are visible to the backend; or
- reject the request with a resource or capability error.

### Separate artifact, session and logical capacity

The artifact ceiling describes the largest supported imported memory, while
the session selects its actual growth limit. The initial allocation remains
2 MiB and the default session maximum remains 64 MiB; an application can
explicitly request a larger arena within the 256 MiB artifact ceiling. The
loader, allocator and packet checks use the resolved session bound together.
Changing a maximum does not guarantee that the host can allocate it, and the
module's private prefix reduces the maximum numerical arena span.

Logical update admission remains a separate semantic-runtime responsibility.
Live captures, repeated edges and saved or prior gradients can retain logical
resources even when numerical storage is shared. Physical buffer peaks cannot
justify replacing those reservations. Host tensor copies, Pyodide and process
RSS are separate domains as well. The
[capacity reference](../reference/memory-capacity.md) owns the exact options,
limits, diagnostic fields and error phases.

This separation retains the allocator's reuse and rollback rather than
introducing compaction, automatic RAM-based resizing or a larger default.
An immutable explicit limit makes application resource policy visible without
adding per-element callbacks or another allocation owner. The 256 MiB ceiling
is a supported policy bound, not a measured optimum; a different ceiling or
memory model requires artifact/import conformance and qualification of its
actual consumers. The [capacity investigation](https://github.com/isaacperez/tabgrad/issues/462)
and [accepted contract](https://github.com/isaacperez/tabgrad/issues/462#issuecomment-6920578646)
record the evidence, alternatives and maintainer decision.

Memory64 or multiple memories can change this constraint only after the
required browsers, toolchains, ABI, and measurements support them. They are not
part of the portable CPU baseline.

## Requests, reuse, and concurrency

Prepared CPU work can retain a module, resolved exports, layout decisions, and
a physical call plan. Each invocation still receives fresh bindings,
generation identity, cancellation state, and leases through the ordinary
`ExecutionRequest`. Tensor data and reusable workspaces remain resident in the
context's linear memory across compatible calls, which avoids repeated
JavaScript-to-WebAssembly payload copies.

Residency does not extend the lifetime of an invocation's executable program.
A resident materialization records its allocation and backend generation, while
the request owns the program used for execution or readback. Existing resident
inputs are not rewritten with a downstream request's diagnostic context. This
keeps program-metadata retention proportional to active requests, explicit
prepared-program caches, and retained failures rather than to unrelated live
tensors.

The baseline path can serialize access to a mutable instance or lease an
independent instance and memory to a request. In either case, one invocation
cannot race another through unowned mutable memory. A logical result may become
available before all physical use ends; externally leased resources remain
protected by semantic pins and their outstanding physical uses through
[`ExecutionTicket.drained`](execution-lifecycle.md). Inside an invocation, the
backend can reuse its private scratch earlier when it proves that the last
physical access has finished and runtime retention obligations permit reuse.
The distinction, including borrowed-input and failure preservation, is explained
in [CPU intermediate memory reuse](cpu-intermediate-reuse.md).

Web Workers, shared memory, and atomic instructions for parallel CPU arithmetic
are an optional acceleration profile, not a requirement of the portable scalar
and vector modules. The interpreter worker and shared GPU-observation protocol
do not turn these CPU modules into threaded or shared-memory modules. A
threaded CPU profile is valid only when the browser is cross-origin
isolated where required, capability admission is explicit, TypeScript retains
worker lifecycle and scheduling ownership, and each instance's private stack,
static data, and thread-local storage regions are proven disjoint. Demonstrating
that an atomic instruction executes is not sufficient evidence for safe
production concurrency, cancellation, or memory reuse.

## Performance consequences for inference and training

The design exposes the costs that matter without making a benchmark promise.
A finite executable program can become a small number of coarse WebAssembly
calls over resident inputs, outputs, weights, activations, gradients, and
workspace. Backward computation and optimizer updates use the same preparation,
memory, invocation, and error path as inference rather than copying data into a
separate training engine.

The following invariants protect that path:

- tensor payloads do not cross the ABI as JavaScript arrays;
- calls are not made once per tensor element;
- intermediates remain in linear memory unless an explicit observation or
  transfer requires movement;
- preparation and module compilation are reusable under bounded cache and
  generation rules;
- workspace and allocation reuse obey semantic pins and physical drain; and
- scalar, vector, module-partition, worker, tiling, and fusion decisions remain
  separately measurable.

These properties make efficient transformer inference and training possible;
they do not establish complete large-language-model throughput, production
memory scaling, a supported parameter count, quantization, fused
attention, automatic
differentiation at scale, complete Safari coverage, or production threading.
Those claims require representative measurements under
[the performance policy](../performance.md) and explicit entries in
[the compatibility record](../compatibility.md).

WebAssembly and WebGPU remove important ceilings, but neither makes an
untuned tensor library fast automatically. WebAssembly can execute compact
compiled loops without JavaScript arithmetic and can use fixed-width vectors,
yet it does not automatically provide a browser equivalent of every
hardware-specific native math library. WebGPU exposes massive parallelism and
modern compute pipelines, yet a small operation can lose more time to pipeline
preparation, dispatch, synchronization, or transfer than it saves in
arithmetic. Kernel quality, fusion, layout, residency, bounded reuse, workload
size, and the actual device determine the result.

The architecture is designed so those costs can be optimized and measured:
coarse calls avoid per-element boundary overhead, resident buffers avoid
avoidable copies, backend-private lowering permits target-specific kernels, and
the common semantic runtime prevents those optimizations from changing tensor
meaning. It deliberately makes no promise that CPU execution equals a mature
native Basic Linear Algebra Subprograms library or that WebGPU wins for every
operation.

## Evidence and alternatives

The accepted decision comes from
[research issue #31](https://github.com/isaacperez/tabgrad/issues/31). Its
[complete report](https://github.com/isaacperez/tabgrad/issues/31#issuecomment-5579515513)
records the method, browser and toolchain environments, correctness probes,
artifact inspection, timing and memory observations, limitations, and the
comparison among Rust, AssemblyScript, Zig, direct TypeScript emission,
handwritten WebAssembly text, and generated bindings. The
[reproduction bundle](https://gist.github.com/isaacperez/482c010e1f98f1575776812c134bbdeb)
preserves the bounded experiment, and the
[approval record](https://github.com/isaacperez/tabgrad/issues/31#issuecomment-5579658179)
identifies the exact accepted architecture.

The experiment established the feasibility and relative maintenance shape of
the boundary; it was not a complete large-language-model benchmark. In
particular, the close Rust and Zig kernel results do not justify a claim that
one source language inherently produces faster WebAssembly. The choice of Rust
is a maintenance decision between candidates in the same observed performance
class, protected by an ABI that keeps the source language replaceable.

The platform behavior summarized above follows the
[WebAssembly documentation](https://developer.mozilla.org/en-US/docs/WebAssembly),
the optimized
[`WebAssembly.instantiateStreaming()` loading contract](https://developer.mozilla.org/en-US/docs/WebAssembly/Reference/JavaScript_interface/instantiateStreaming_static),
and the
[WebGPU specification](https://www.w3.org/TR/webgpu/). These sources describe
the platform mechanisms; the issue report remains the evidence for Tabgrad's
toolchain and boundary decision.

## Consequences and conditions for reconsideration

This decision adds one build language while keeping one browser runtime and two
numerical backend families. Any repository revision that contains Rust kernels
must pin the compiler, target, build flags, direct build dependencies, licenses,
integrity information, and reproducible commands in the project's ordinary
dependency and development records. Only the resulting JavaScript,
WebAssembly, WebGPU Shading Language, and metadata assets belong in the browser
distribution.

Reconsider the source language, module layout, or ABI only when reproducible
evidence shows that the accepted boundary causes a material correctness,
portability, artifact-size, startup, steady-state, memory, security, or
maintenance problem. A local kernel implementation preference is not enough.
Memory64, multiple memories, dynamic WebAssembly generation, or production
threading require their own browser support and bounded performance and
lifecycle evidence before they can alter the portable contract.

This chapter refines the CPU branch of the
[central architecture decision](central-decision.md). The shared backend
contract remains in [Backend execution](backend-execution.md), logical and
physical lifetimes remain in
[Memory and performance](memory-and-performance.md), and the public
zero-install browser identity remains in the [project README](../../README.md).
