# Tabgrad 0.8.0 source and support record

<!-- tabgrad-release
{
  "schemaVersion": 1,
  "version": "0.8.0",
  "title": "Compare tensors and work with indices",
  "documentationImpact": "The compatibility table records the comparison signatures, compact argmax inputs and float32 index selection gradients on CPU and WebGPU. The Python and JavaScript references explain comparison promotion, tensor-valued axes and deferred index errors. Browser examples use the matching 0.8.0 package. Each earlier version keeps its own documentation source.",
  "inherits": "0.7.0",
  "support": {
    "summary": "Compare tensors, reduce values to indices and differentiate float32 slice selection in your browser. The compatibility table shows which dtypes each operation accepts on CPU and WebGPU.",
    "capabilities": [
      {
        "title": "Tensors and views",
        "description": "Create and read contiguous float32, float16, bfloat16, bool, int32 and int64 tensors. Views reshape their full storage without copying.",
        "source": "docs/reference/python-tensors.md"
      },
      {
        "title": "Comparisons and boolean masks",
        "description": "Compare the six resident dtypes with gt, including mixed types and broadcasting. Python also accepts numbers. The boolean result can feed where on the same device.",
        "source": "docs/reference/python-tensors.md"
      },
      {
        "title": "Exact indices",
        "description": "Find a maximum's int64 index with argmax, including float16 and bfloat16 inputs. Python also accepts a scalar int32 or int64 tensor as the axis.",
        "source": "docs/reference/python-tensors.md"
      },
      {
        "title": "Selection and gradients",
        "description": "Select slices with int32 or int64 indices. Differentiate float32 selection on CPU or WebGPU. Repeated indices contribute in index order.",
        "source": "docs/reference/python-tensors.md"
      },
      {
        "title": "Floating-point arithmetic",
        "description": "Add or multiply same-dtype tensors with broadcasting, sum a whole tensor, or multiply two dense 2D matrices in float32, float16 or bfloat16.",
        "source": "docs/reference/tensor-matmul.md"
      },
      {
        "title": "Execution diagnostics",
        "description": "See measured operations, transfers and buffer memory tracked by Tabgrad on CPU or WebGPU.",
        "source": "docs/reference/python-host.md"
      }
    ],
    "limits": [
      {
        "title": "Comparisons",
        "description": "The listed gt forms produce a new bool mask with no gradient history. Destination-writing and in-place comparisons are outside these signatures. Other operations retain their own dtype rules."
      },
      {
        "title": "Index selection",
        "description": "First-order gradients apply to float32 data. Signed integer selection is forward-only. Invalid indices can be reported when an observation or effect needs the result."
      },
      {
        "title": "Floating-point scope",
        "description": "Float16 and bfloat16 support forward execution. Gradients, tensor mutation and SGD require float32 within their documented operation scope. Floating-point sum reduces the whole tensor, and matmul accepts dense 2D operands."
      },
      {
        "title": "Memory capacity",
        "description": "CPU linear memory defaults to 64 MiB with an explicit maximum of 256 MiB. Update reservations are separate. GPU work depends on the device limits and live buffers."
      },
      {
        "title": "Gradients and training",
        "description": "First-order float32 gradients and basic SGD. Higher-order gradients, momentum and weight decay are unavailable."
      },
      {
        "title": "Python API",
        "description": "The compatibility table lists the supported torch, Tensor, autograd and optim calls. Loading pretrained models and fine-tuning are outside this release's scope."
      }
    ]
  }
}
-->

This record identifies `@tabgrad/tabgrad@0.8.0`, npm channel `latest` and tag
`v0.8.0` under the [release policy](../releases.md). The release evidence
establishes package identity and availability.

## Compare tensors and use the mask

Use [`gt`](python-tensors.md#greater-than-comparison) to compare broadcastable
tensors. The operands determine the comparison dtype, while the result is
always a bool tensor. Python also supports `torch.greater` and comparisons with
ordinary numbers. Pass the mask to [`where`](python-tensors.md#select-with-a-boolean-mask)
to select between supported values on the same device.

## Find and use an index

[`argmax`](python-tensors.md#find-the-index-of-a-maximum) returns the first
maximum's index as int64, including for float16 and bfloat16 inputs. Python
reads a tensor-valued axis during the call. The reduction still runs when the
result is needed. Its index can feed [`index_select`](python-tensors.md#select-values-along-an-axis)
on the same device. The result retains the order of the requested slices.

When `index_select` reads float32 data, first-order gradients accumulate
repeated indices in index order on CPU and WebGPU. See the [compatibility
matrix](../compatibility.md#tensor-dtypes-by-operation) for the full input,
result and gradient boundary.

## Update the browser files together

Replace the package, workers, WebAssembly and Python assets together. The
[browser package](browser-package.md) and [Python setup](python-host.md) guides
use matching files for this version. The [0.7.0 record](release-0.7.0.md)
describes the earlier support boundary.
