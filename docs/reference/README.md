# Reference

This perspective provides exact contracts for lookup. It is for readers who
already know which interface, record, command, or term they need and want its
accepted form and scope without following a complete design narrative.

## Questions this perspective answers

### Application interfaces and supported behavior

Use [JavaScript tensor API](../javascript-api.md) for the direct session and
tensor interface, observation and explicit resource cleanup.

Use [CPU memory and update capacity](memory-capacity.md) for independent byte
limits, artifact/session/arena distinctions, host-copy exclusions and capacity
diagnostics and errors.

Use [Float16 tensors](float16.md) for explicit compact creation, views,
pointwise arithmetic, numerical conversion, memory accounting and exclusions.
Use [Tensor dtypes by operation](../compatibility.md#tensor-dtypes-by-operation)
to compare supported types in Python and JavaScript on CPU and WebGPU.

Use [Basic SGD](sgd.md) for Python and JavaScript optimizer calls, parameter
groups, numerical reset, ordered updates and host ownership.

Use [Compatibility and public API support](../compatibility.md) for the meaning
and scope of support records, the evidence they require and explicit
differences from the reference behavior.

For a reminder of a term already introduced in the design guide, use the
[Architecture glossary](../architecture/glossary.md). It complements the
explanations in each architecture chapter rather than replacing them.

Use [Direct JavaScript WebGPU runtime](webgpu-runtime.md) for ready-session
acquisition, device selection, operation limits, lifecycle and GPU diagnostics.

Use [Python host attachment and worker connection](python-host.md) for the
application's loading, entry, connection and cleanup contracts.

Use [Browser package installation](browser-package.md) for inspected tarballs,
public entries, matched static files and the executable JavaScript example.

Use [Python tensor creation, metadata, addition and observation](python-tensors.md) for the
bounded Python call forms, metadata objects, errors and ownership obligations.

Use [Contiguous tensor views](tensor-view.md) for Python and JavaScript shape
syntax, inference, shared-storage lifetime, errors and operation limits.

Use [Total tensor sum](tensor-sum.md) for reduction signatures, scalar results,
floating-point accumulation, empty inputs, numerical comparison and CPU limits.

Use [Elementwise tensor multiplication](tensor-multiplication.md) for tensor
product signatures, broadcast-compatible inputs, numerical behavior and device limits.

Use [Boolean tensors and comparison](python-tensors.md#create-and-read-boolean-tensors) for mask creation,
greater-than comparisons and compact observation.

Use [Two-dimensional matrix products](tensor-matmul.md) for contraction geometry,
sequential FMA, CPU/GPU calls, both first-order derivatives and exclusions.

Use [Functional first-order gradients](functional-gradients.md) for tracked
creation, seed and input forms, saved-history consumption, errors and limits.

Use [Backward and persistent gradients](backward-gradients.md) for backward
calls, gradient identity, accumulation, retention, reset and lifetime.

Use [Persistent tensor copy](tensor-copy.md) for identity-preserving updates,
recording, alias versions, derivative guards and deferred failure.

Use [Gradient recording scopes](gradient-recording.md) for Python `no_grad`,
JavaScript callbacks, shared mode restoration and special-view tracking.

Use the [0.9.0 source and support record](release-0.9.0.md) for masked
selection, coordinate results and compact floating-point selection gradients.

Use the [0.8.0 source and support record](release-0.8.0.md) for mixed tensor
comparisons, compact `argmax` inputs and `index_select` gradients.

Use the [0.7.0 source and support record](release-0.7.0.md) for boolean
masks, exact signed integers, argmax and index selection.

Use the [0.6.0 source and support record](release-0.6.0.md) for float16
and bfloat16 reductions and matrix products, and the compatibility matrix.

Use the [0.5.0 source and support record](release-0.5.0.md) for float16,
CPU capacity, GPU dispatch and their release-specific limits.

Use the [0.4.0 source and support record](release-0.4.0.md) for broadcasting
with first-order gradients and its qualification boundaries.

Use the [0.3.0 source and support record](release-0.3.0.md) for local managed
Python runtime observations, migration and qualification boundaries.

Use the [0.2.0 source and support record](release-0.2.0.md) for the managed GPU
observation API, migration and qualification boundaries.

Use the [0.1.3 source and support record](release-0.1.3.md) for maintainer
corrections and the preserved application support and qualification boundary.

Use the [0.1.0 source and support record](release-0.1.0.md) for that version's
API groups, numerical/API limits, environments and qualification boundaries.

Use the [0.1.1 source and support record](release-0.1.1.md) for the
build correction and its preserved API, numerical and qualification boundaries.

### Package qualification and release maintenance

Use [Qualifying a browser package](package-qualification.md) for admitted local
archives or exact registry installations, shared consumers and JSON reports.
The [dtype extension procedure](package-qualification.md#extend-dtype-coverage)
identifies source owners and the checks for new specializations.

Use [Verifying retained producer proofs](package-provenance.md) for offline
signature, identity, claim and original-candidate verification under admitted trust.

Use [Experimental hosted producer trial](producer-trial.md) for the inert manual
recipe that separates candidate qualification, protected signing and retained
proof verification using ordinary hosted jobs.

Use [Release record tooling](release-record.md) for enrolled Git history,
bounded event data, exact intent/observation relationships and recorder commands.

Use [Controlled release publication](release-publication.md) for the maintained
manual workflow, role interfaces, public-clone maintainer procedure, first npm
bootstrap and failure-preserving continuation.

For contributor measurements, use
[WebAssembly addition measurements](webassembly-addition-measurements.md) for
the direct JavaScript path and resident CPU kernel, or
[Python tensor boundary measurements](python-boundary-measurements.md) for
baseline configuration and equivalent JavaScript/Python workloads. These are
complemented by [WebGPU resource measurements](webgpu-measurements.md), which
separate setup, upload, resident execution, readback and retention. They are
command references; the shared [performance policy](../performance.md) owns
the rules for interpreting and preserving evidence.

[Managed Python and direct JavaScript GPU boundary measurements](python-webgpu-measurements.md)
adds the shared-connection comparison, with representative payload/depth
variation and explicit limits on what its wall clocks and owned counters mean.

For contributor browser checks, use
[Browser qualification diagnostics](browser-diagnostics.md) to interpret
incoming traffic, registered progress, failure-time process/profile observations
and final cleanup without overclaiming what a timeout proves.

Reference documentation answers questions such as:

- What exact name, signature, value, layout, or command applies?
- Which inputs, outputs, errors, and capability conditions form the contract?
- Is the contract public, contributor-facing, or internal?
- Which version or evidence bounds a support statement?

It records what a reader may rely on. It does not own design rationale,
implementation progress, or an unverified example.

## What belongs here

Reference material may describe a supported public interface, a maintained
internal boundary, a compatibility record, a reproducible contributor
command, a registered artifact contract, or defined terminology. Every entry
identifies its audience and the source that governs it.

A public reference describes behavior applications may rely on. An internal
reference describes a maintained boundary between owners and changes together
with its governing architecture and consumers. Neither kind turns an intended
capability into supported behavior without the required evidence.

## Relationship to the other perspectives

- [Architecture](../architecture/README.md) provides design rationale.
- [Concepts](../concepts/README.md) explains meaning and semantic
  relationships.
- [Components](../components/README.md) explains ownership and lifecycle.
- [Flows](../flows/README.md) explains how exact contracts participate in a
  larger interaction.

The project-wide [source registry](../README.md#sources-of-truth) identifies
the primary source for each established contract.

## Adding reference documentation

Use stable names and state the complete contract, scope, errors, version or
capability conditions, and evidence appropriate to its audience. Verify every
example and avoid implying broader support than the authoritative
compatibility record. Add reference material only when there is an exact,
maintained fact to record.
