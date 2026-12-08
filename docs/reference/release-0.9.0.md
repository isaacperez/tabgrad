# Tabgrad 0.9.0 source and support record

<!-- tabgrad-release
{
  "schemaVersion": 1,
  "version": "0.9.0",
  "title": "Select values and find coordinates",
  "documentationImpact": "The compatibility table records both forms of where and the expanded dtype and gradient coverage of index_select. The Python and JavaScript references explain coordinate order, device residency, scalar branches and deferred index errors. Browser examples use the matching 0.9.0 package. Each earlier version keeps its own reference and compatibility record.",
  "inherits": "0.8.0",
  "support": {
    "summary": "Choose values with a mask, find matching coordinates or select slices by index in the browser. The compatibility table shows which dtypes each form accepts on CPU and GPU.",
    "capabilities": [
      {
        "title": "Tensors and views",
        "description": "Create and read contiguous float32, float16, bfloat16, bool, int32 and int64 tensors. Views reshape their full storage without copying.",
        "source": "docs/reference/python-tensors.md"
      },
      {
        "title": "Comparisons and masks",
        "description": "Compare broadcastable operands with gt and pass the bool result directly to where. Selection covers all six tensor dtypes, and Python also accepts scalar branches.",
        "source": "docs/reference/python-tensors.md"
      },
      {
        "title": "Coordinates and indices",
        "description": "Find nonzero coordinates with where, find the first maximum with argmax, and use the resulting int64 indices to select slices on the same device.",
        "source": "docs/reference/python-tensors.md"
      },
      {
        "title": "Selection gradients",
        "description": "Differentiate floating-point branches of where, including broadcast branches. Index selection supports first-order float32, float16 and bfloat16 gradients, including repeated indices.",
        "source": "docs/reference/functional-gradients.md"
      },
      {
        "title": "Floating-point arithmetic",
        "description": "Add or multiply same-dtype tensors with broadcasting, sum a whole tensor, or multiply two dense 2D matrices in float32, float16 or bfloat16.",
        "source": "docs/reference/tensor-matmul.md"
      },
      {
        "title": "Execution diagnostics",
        "description": "See measured operations, transfers and buffer memory tracked by Tabgrad on CPU or GPU.",
        "source": "docs/reference/python-host.md"
      }
    ],
    "limits": [
      {
        "title": "Coordinates",
        "description": "The one-argument form returns one int64 vector per axis in row-major order, with no gradients. GPU execution reads back the match count and keeps the coordinate vectors on the device."
      },
      {
        "title": "Index selection",
        "description": "First-order gradients apply to float32, float16 and bfloat16 sources. Boolean and integer selection is forward-only. Reads or effects can report an out-of-range index after the selection call."
      },
      {
        "title": "Compact dtype scope",
        "description": "Float16 and bfloat16 gradients apply to the call forms listed in the compatibility table. Mutation and SGD retain their documented float32 scope. Sum reduces the whole tensor, and matmul accepts dense 2D operands."
      },
      {
        "title": "Memory capacity",
        "description": "CPU linear memory defaults to 64 MiB with an explicit maximum of 256 MiB. Update reservations are separate. GPU work depends on the device limits and live buffers."
      },
      {
        "title": "Gradients and training",
        "description": "First-order gradients and basic SGD. The compatibility table identifies gradient dtypes by operation. SGD uses float32, with no momentum or weight decay."
      },
      {
        "title": "Python API",
        "description": "The compatibility table covers the documented subset of torch, Tensor, autograd and optim calls. Loading pretrained models and fine-tuning are not supported."
      }
    ]
  }
}
-->

This record identifies `@tabgrad/tabgrad@0.9.0`, npm channel `latest` and tag
`v0.9.0` under the [release policy](../releases.md). The release evidence
establishes package identity and availability.

## Select values with a mask

Compare broadcastable tensors with [`gt`](python-tensors.md#greater-than-comparison)
and use the bool result in [`where`](python-tensors.md#select-with-a-boolean-mask).
The two branches can use any of the six supported tensor dtypes. Python also
accepts scalar branches. First-order gradients accumulate along broadcast
axes for tracked floating-point branches. See the [selection contract](../architecture/typed-tensors.md#boolean-masks-and-selection)
for the reduction order and its numerical limits.

## Find coordinates and select slices

```python
import torch

values = torch.tensor([[0, 3], [5, 0]], dtype=torch.int32)
rows, columns = torch.where(values)
print(rows.tolist(), columns.tolist())  # [0, 1] [1, 0]
```

[`torch.where(condition)`](python-tensors.md#find-coordinates-in-a-tensor)
returns a tuple ordered by axis. JavaScript uses `await session.where(condition)`.
Both accept all six condition dtypes, including bool. A scalar produces one
vector. The result stays on the device and each vector can feed
[`index_select`](python-tensors.md#select-values-along-an-axis) directly.
The [coordinate reference](python-tensors.md#find-coordinates-in-a-tensor)
explains the PyTorch CPU predicate and the observed native Metal subnormal difference.

Use int32 or int64 indices to select slices from any of the six contiguous
source dtypes. An [`argmax`](python-tensors.md#find-the-index-of-a-maximum)
result can supply the index. Floating-point sources support first-order
selection gradients. Repeated indices contribute in the supplied order.
Tabgrad checks the values of indices when a read or effect needs the result.
The [index selection reference](python-tensors.md#select-values-along-an-axis)
explains error timing and compact accumulation.

## Update the browser files together

Replace the package, workers, WebAssembly and Python assets together. Use the
matching [browser package](browser-package.md) and [Python setup](python-host.md)
guides, and check the [compatibility table](../compatibility.md#tensor-dtypes-by-operation)
for dtype and device coverage. The [0.8.0 record](release-0.8.0.md) describes the
earlier support boundary.
