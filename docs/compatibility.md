# Compatibility and public API support

This document defines how Tabgrad records compatibility with PyTorch and the
support boundaries of its public Python and JavaScript interfaces. A
compatibility record describes a named release and evidence, not implementation
progress or a product roadmap.

## Tensor dtypes by operation

The tables summarize the finite set of PyTorch call forms Tabgrad supports.
The linked references describe exact signatures, shapes and gradients.
Python tensor creation requires an explicit dtype. Use `torch.float32`,
`torch.float16`, `torch.bfloat16`, `torch.bool`, `torch.int32` or `torch.int64`.
The [JavaScript API](javascript-api.md) accepts the corresponding names and
defaults to `"float32"`. The table lists admitted operand and result types for
each device.

### Tensor operations

| Operation | CPU | WebGPU |
| --- | --- | --- |
| [`add`](reference/python-tensors.md#admit-addition) | `float32`, `float16`, `bfloat16` | `float32`, `float16`, `bfloat16` |
| [`mul`](reference/tensor-multiplication.md#call-forms-and-result) | `float32`, `float16`, `bfloat16` | `float32`, `float16`, `bfloat16` |
| [`sum`](reference/tensor-sum.md#call-forms-and-result) | `float32`, `float16`, `bfloat16` | `float32`, `float16`, `bfloat16` |
| [`matmul`](reference/tensor-matmul.md#calls-and-differentiation) | `float32`, `float16`, `bfloat16` | `float32`, `float16`, `bfloat16` |
| [`gt`](reference/python-tensors.md#greater-than-comparison) | `float32`, `bool`, `float16`, `bfloat16`, `int32`, `int64` | `float32`, `bool`, `float16`, `bfloat16`, `int32`, `int64` |
| [`where`](reference/python-tensors.md#select-with-a-boolean-mask) | `bool`, `int64`, `float32`, `float16`, `bfloat16`, `int32` | `bool`, `int64`, `float32`, `float16`, `bfloat16`, `int32` |
| [`argmax`](reference/python-tensors.md#find-the-index-of-a-maximum) | `float32`, `int64`, `float16`, `bfloat16`, `int32` | `float32`, `int64`, `float16`, `bfloat16`, `int32` |
| [`index_select`](reference/python-tensors.md#select-values-along-an-axis) | `float32`, `int32`, `int64`, `bool`, `float16`, `bfloat16` | `float32`, `int32`, `int64`, `bool`, `float16`, `bfloat16` |

### Storage and state

| Operation | CPU | WebGPU |
| --- | --- | --- |
| [`torch.tensor`](reference/python-tensors.md#create-a-tensor) | `float32`, `float16`, `bfloat16`, `bool`, `int32`, `int64` | `float32`, `float16`, `bfloat16`, `bool`, `int32`, `int64` |
| [`Tensor.tolist`](reference/python-tensors.md#observe-numerical-values) | `float32`, `float16`, `bfloat16`, `bool`, `int32`, `int64` | `float32`, `float16`, `bfloat16`, `bool`, `int32`, `int64` |
| [`Tensor.view`](reference/tensor-view.md#call-forms-and-shape-rules) | `float32`, `float16`, `bfloat16`, `bool`, `int32`, `int64` | `float32`, `float16`, `bfloat16`, `bool`, `int32`, `int64` |
| [`Tensor.copy_`](reference/tensor-copy.md#calling-forms-and-values) | `float32` | `float32` |
| [`Tensor.backward`](reference/backward-gradients.md#python-calls) | `float32`, `float16`, `bfloat16` | `float32`, `float16`, `bfloat16` |
| [`torch.no_grad`](reference/gradient-recording.md#python-context) | Supported | Supported |
| [`torch.autograd.grad`](reference/functional-gradients.md#python-call-and-example) | `float32`, `float16`, `bfloat16` | `float32`, `float16`, `bfloat16` |
| [`torch.optim.SGD`](reference/sgd.md#python-calls) | `float32` | `float32` |

WebGPU arithmetic also depends on the [acquired device's limits](reference/webgpu-runtime.md#device-and-operation-domain).
A device can admit compact tensor storage while its limits exclude some
arithmetic kernels. The individual references define shapes, gradient
coverage and numerical behavior. Use the named release's support record for
qualified environments and release-specific claims.

<!-- tabgrad-operations
{
  "schemaVersion": 1,
  "operations": [
    {
      "id": "tensor",
      "name": "torch.tensor",
      "module": "torch",
      "aliases": [],
      "arithmetic": false,
      "source": "docs/reference/python-tensors.md",
      "fragment": "create-a-tensor",
      "limits": "Creates a contiguous tensor with the dtype specified by the caller.",
      "variants": [
        {"inputs": [], "result": "float32", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": [], "result": "float16", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": [], "result": "bfloat16", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": [], "result": "bool", "cpu": {"status": "supported", "gradients": "none"}, "webgpu": {"status": "supported", "gradients": "none"}},
        {"inputs": [], "result": "int32", "cpu": {"status": "supported", "gradients": "none"}, "webgpu": {"status": "supported", "gradients": "none"}},
        {"inputs": [], "result": "int64", "cpu": {"status": "supported", "gradients": "none"}, "webgpu": {"status": "supported", "gradients": "none"}}
      ]
    },
    {
      "id": "add",
      "name": "torch.add",
      "module": "torch",
      "aliases": ["Tensor.add", "+"],
      "arithmetic": true,
      "source": "docs/reference/python-tensors.md",
      "fragment": "admit-addition",
      "limits": "Elementwise addition with broadcasting for tensors of the same dtype. The public coefficient is one. For float16 and bfloat16 gradients, each tracked input must match the output shape.",
      "variants": [
        {"inputs": ["float32", "float32"], "result": "float32", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": ["float16", "float16"], "result": "float16", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": ["bfloat16", "bfloat16"], "result": "bfloat16", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}}
      ]
    },
    {
      "id": "mul",
      "name": "torch.mul",
      "module": "torch",
      "aliases": ["Tensor.mul", "*"],
      "arithmetic": true,
      "source": "docs/reference/tensor-multiplication.md",
      "fragment": "call-forms-and-result",
      "limits": "Elementwise multiplication with broadcasting for tensors of the same dtype.",
      "variants": [
        {"inputs": ["float32", "float32"], "result": "float32", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": ["float16", "float16"], "result": "float16", "cpu": {"status": "supported", "gradients": "none"}, "webgpu": {"status": "supported", "gradients": "none"}},
        {"inputs": ["bfloat16", "bfloat16"], "result": "bfloat16", "cpu": {"status": "supported", "gradients": "none"}, "webgpu": {"status": "supported", "gradients": "none"}}
      ]
    },
    {
      "id": "sum",
      "name": "torch.sum",
      "module": "torch",
      "aliases": ["Tensor.sum"],
      "arithmetic": true,
      "source": "docs/reference/tensor-sum.md",
      "fragment": "call-forms-and-result",
      "limits": "Adds all elements and returns a scalar of the input dtype. Float16 and bfloat16 support forward execution. The call has no axis or dtype option.",
      "variants": [
        {"inputs": ["float32"], "result": "float32", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": ["float16"], "result": "float16", "cpu": {"status": "supported", "gradients": "none"}, "webgpu": {"status": "supported", "gradients": "none"}},
        {"inputs": ["bfloat16"], "result": "bfloat16", "cpu": {"status": "supported", "gradients": "none"}, "webgpu": {"status": "supported", "gradients": "none"}}
      ]
    },
    {
      "id": "matmul",
      "name": "torch.matmul",
      "module": "torch",
      "aliases": ["Tensor.matmul", "@"],
      "arithmetic": true,
      "source": "docs/reference/tensor-matmul.md",
      "fragment": "calls-and-differentiation",
      "limits": "Multiplies two dense, contiguous matrices of the same dtype on the same device. Float16 and bfloat16 support forward execution.",
      "variants": [
        {"inputs": ["float32", "float32"], "result": "float32", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": ["float16", "float16"], "result": "float16", "cpu": {"status": "supported", "gradients": "none"}, "webgpu": {"status": "supported", "gradients": "none"}},
        {"inputs": ["bfloat16", "bfloat16"], "result": "bfloat16", "cpu": {"status": "supported", "gradients": "none"}, "webgpu": {"status": "supported", "gradients": "none"}}
      ]
    },
    {
      "id": "gt",
      "name": "torch.gt",
      "module": "torch",
      "aliases": ["torch.greater", "Tensor.gt", "Tensor.greater", ">", "<"],
      "arithmetic": true,
      "source": "docs/reference/python-tensors.md",
      "fragment": "greater-than-comparison",
      "limits": "Compares six resident dtypes with promotion and broadcasting. Single-input variants describe Python wrapped bool, int or float operands. Returns an untracked boolean mask.",
      "variants": [
        {"inputs": ["float32", "float32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float32", "float16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float32", "bfloat16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float32", "bool"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float32", "int32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float32", "int64"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float16", "float32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float16", "float16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float16", "bfloat16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float16", "bool"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float16", "int32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float16", "int64"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bfloat16", "float32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bfloat16", "float16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bfloat16", "bfloat16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bfloat16", "bool"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bfloat16", "int32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bfloat16", "int64"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bool", "float32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bool", "float16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bool", "bfloat16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bool", "bool"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bool", "int32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bool", "int64"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int32", "float32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int32", "float16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int32", "bfloat16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int32", "bool"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int32", "int32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int32", "int64"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int64", "float32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int64", "float16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int64", "bfloat16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int64", "bool"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int64", "int32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int64", "int64"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bfloat16"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bool"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int32"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int64"], "result": "bool", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}}
      ]
    },
    {
      "id": "where",
      "name": "torch.where",
      "module": "torch",
      "aliases": [],
      "arithmetic": true,
      "source": "docs/reference/python-tensors.md",
      "fragment": "select-with-a-boolean-mask",
      "limits": "One condition returns a tuple of int64 coordinate vectors without gradients. With two branches, broadcasts a bool condition and both branches, with promotion by rank and scalar category. Floating branches support first-order gradients.",
      "variants": [
        {"inputs":["bool"],"result":"int64","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["float32"],"result":"int64","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["float16"],"result":"int64","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["bfloat16"],"result":"int64","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["int32"],"result":"int64","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["int64"],"result":"int64","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["bool","float32","float32"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float32","float16"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float32","float16"],"result":"float16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float32","bfloat16"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float32","bfloat16"],"result":"bfloat16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float32","bool"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float32","int32"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float32","int64"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float16","float32"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float16","float32"],"result":"float16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float16","float16"],"result":"float16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float16","bfloat16"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float16","bfloat16"],"result":"bfloat16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float16","bfloat16"],"result":"float16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float16","bool"],"result":"float16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float16","int32"],"result":"float16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","float16","int64"],"result":"float16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","bfloat16","float32"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","bfloat16","float32"],"result":"bfloat16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","bfloat16","float16"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","bfloat16","float16"],"result":"float16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","bfloat16","float16"],"result":"bfloat16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","bfloat16","bfloat16"],"result":"bfloat16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","bfloat16","bool"],"result":"bfloat16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","bfloat16","int32"],"result":"bfloat16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","bfloat16","int64"],"result":"bfloat16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","bool","float32"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","bool","float16"],"result":"float16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","bool","bfloat16"],"result":"bfloat16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","bool","bool"],"result":"bool","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["bool","bool","int32"],"result":"int32","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["bool","bool","int64"],"result":"int64","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["bool","int32","float32"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","int32","float16"],"result":"float16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","int32","bfloat16"],"result":"bfloat16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","int32","bool"],"result":"int32","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["bool","int32","int32"],"result":"int32","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["bool","int32","int64"],"result":"int64","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["bool","int32","int64"],"result":"int32","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["bool","int64","float32"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","int64","float16"],"result":"float16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","int64","bfloat16"],"result":"bfloat16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bool","int64","bool"],"result":"int64","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["bool","int64","int32"],"result":"int64","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["bool","int64","int32"],"result":"int32","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}},
        {"inputs":["bool","int64","int64"],"result":"int64","cpu":{"status":"supported","gradients":"not-applicable"},"webgpu":{"status":"supported","gradients":"not-applicable"}}
      ]
    },
    {
      "id": "argmax",
      "name": "torch.argmax",
      "module": "torch",
      "aliases": ["Tensor.argmax"],
      "arithmetic": true,
      "source": "docs/reference/python-tensors.md",
      "fragment": "find-the-index-of-a-maximum",
      "limits": "Finds the first maximum on a specified axis or over one contiguous tensor. Returns int64. Python accepts an int32 or int64 scalar tensor as the axis.",
      "variants": [
        {"inputs": ["float32"], "result": "int64", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float16"], "result": "int64", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bfloat16"], "result": "int64", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int32"], "result": "int64", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int64"], "result": "int64", "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}}
      ]
    },
    {
      "id": "index_select",
      "name": "torch.index_select",
      "module": "torch",
      "aliases": ["Tensor.index_select"],
      "arithmetic": true,
      "source": "docs/reference/python-tensors.md",
      "fragment": "select-values-along-an-axis",
      "limits": "Selects slices in index order for all six source dtypes. Indices are int32 or int64. Floating sources support first-order gradients. Tabgrad checks index values at execution, including for empty results with nonempty indices. PyTorch CPU checks values during the call.",
      "variants": [
        {"inputs":["float32","int32"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["float32","int64"],"result":"float32","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["int32","int32"],"result":"int32","cpu":{"status":"supported","gradients":"none"},"webgpu":{"status":"supported","gradients":"none"}},
        {"inputs":["int32","int64"],"result":"int32","cpu":{"status":"supported","gradients":"none"},"webgpu":{"status":"supported","gradients":"none"}},
        {"inputs":["int64","int32"],"result":"int64","cpu":{"status":"supported","gradients":"none"},"webgpu":{"status":"supported","gradients":"none"}},
        {"inputs":["int64","int64"],"result":"int64","cpu":{"status":"supported","gradients":"none"},"webgpu":{"status":"supported","gradients":"none"}},
        {"inputs":["bool","int32"],"result":"bool","cpu":{"status":"supported","gradients":"none"},"webgpu":{"status":"supported","gradients":"none"}},
        {"inputs":["bool","int64"],"result":"bool","cpu":{"status":"supported","gradients":"none"},"webgpu":{"status":"supported","gradients":"none"}},
        {"inputs":["float16","int32"],"result":"float16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["float16","int64"],"result":"float16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bfloat16","int32"],"result":"bfloat16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}},
        {"inputs":["bfloat16","int64"],"result":"bfloat16","cpu":{"status":"supported","gradients":"first-order"},"webgpu":{"status":"supported","gradients":"first-order"}}
      ]
    },
    {
      "id": "tolist",
      "name": "Tensor.tolist",
      "module": "torch.Tensor",
      "aliases": [],
      "arithmetic": false,
      "source": "docs/reference/python-tensors.md",
      "fragment": "observe-numerical-values",
      "limits": "Reads Python floats, integers or booleans, in lists for non-scalar shapes.",
      "variants": [
        {"inputs": ["float32"], "result": null, "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["float16"], "result": null, "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bfloat16"], "result": null, "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["bool"], "result": null, "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int32"], "result": null, "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}},
        {"inputs": ["int64"], "result": null, "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}}
      ]
    },
    {
      "id": "view",
      "name": "Tensor.view",
      "module": "torch.Tensor",
      "aliases": [],
      "arithmetic": false,
      "source": "docs/reference/tensor-view.md",
      "fragment": "call-forms-and-shape-rules",
      "limits": "Creates a shape-only view over the whole contiguous storage.",
      "variants": [
        {"inputs": ["float32"], "result": "float32", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": ["float16"], "result": "float16", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": ["bfloat16"], "result": "bfloat16", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": ["bool"], "result": "bool", "cpu": {"status": "supported", "gradients": "none"}, "webgpu": {"status": "supported", "gradients": "none"}},
        {"inputs": ["int32"], "result": "int32", "cpu": {"status": "supported", "gradients": "none"}, "webgpu": {"status": "supported", "gradients": "none"}},
        {"inputs": ["int64"], "result": "int64", "cpu": {"status": "supported", "gradients": "none"}, "webgpu": {"status": "supported", "gradients": "none"}}
      ]
    },
    {
      "id": "copy_",
      "name": "Tensor.copy_",
      "module": "torch.Tensor",
      "aliases": [],
      "arithmetic": false,
      "source": "docs/reference/tensor-copy.md",
      "fragment": "calling-forms-and-values",
      "limits": "Copies values in place between equal-shape float32 tensors on the same device. Alias and recording rules apply.",
      "variants": [
        {"inputs": ["float32", "float32"], "result": "float32", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}}
      ]
    },
    {
      "id": "backward",
      "name": "Tensor.backward",
      "module": "torch.Tensor",
      "aliases": [],
      "arithmetic": false,
      "source": "docs/reference/backward-gradients.md",
      "fragment": "python-calls",
      "limits": "Accumulates first-order gradients for the supported tracked operations.",
      "variants": [
        {"inputs": ["float32"], "result": null, "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": ["float16"], "result": null, "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": ["bfloat16"], "result": null, "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}}
      ]
    },
    {
      "id": "no_grad",
      "name": "torch.no_grad",
      "module": "torch",
      "aliases": [],
      "arithmetic": false,
      "source": "docs/reference/gradient-recording.md",
      "fragment": "python-context",
      "limits": "Temporarily disables recording for operations within the Python context.",
      "variants": [
        {"inputs": [], "result": null, "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}}
      ]
    },
    {
      "id": "grad",
      "name": "torch.autograd.grad",
      "module": "torch.autograd",
      "aliases": [],
      "arithmetic": false,
      "source": "docs/reference/functional-gradients.md",
      "fragment": "python-call-and-example",
      "limits": "Returns first-order gradients for supported tracked operations. The returned gradients are untracked.",
      "variants": [
        {"inputs": ["float32"], "result": "float32", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": ["float16"], "result": "float16", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}},
        {"inputs": ["bfloat16"], "result": "bfloat16", "cpu": {"status": "supported", "gradients": "first-order"}, "webgpu": {"status": "supported", "gradients": "first-order"}}
      ]
    },
    {
      "id": "sgd",
      "name": "torch.optim.SGD",
      "module": "torch.optim",
      "aliases": [],
      "arithmetic": false,
      "source": "docs/reference/sgd.md",
      "fragment": "python-calls",
      "limits": "Updates float32 parameters with the documented basic options and gradient reset behavior.",
      "variants": [
        {"inputs": ["float32"], "result": null, "cpu": {"status": "supported", "gradients": "not-applicable"}, "webgpu": {"status": "supported", "gradients": "not-applicable"}}
      ]
    }
  ]
}
-->

## Meaning of compatibility

Tabgrad is an independent implementation. A compatible operation must match
the referenced PyTorch behavior for every dimension claimed in its entry,
including the applicable signature, values, shapes, data types, broadcasting,
views and aliasing, gradients, devices, errors, and state changes.

Compatibility is bounded by a named PyTorch version or documentation revision,
specified inputs, and tested environments. Passing a few examples does not
establish general compatibility. Differences must be explicit and must not be
hidden behind silent fallback behavior.

### Preserve observable PyTorch behavior throughout the work

For a PyTorch-facing operation, establish the reference behavior before choosing
its design or implementation. The internal representation, execution strategy
and backend may differ; the covered user-visible behavior may not be replaced
with a simpler or more convenient contract.

Record the relevant signatures, defaults and calling forms; return types and
identity; numerical comparison rules; shapes, dtypes and devices; aliasing and
mutation; gradient recording and connectivity; state transitions; and error
categories and observable validation boundaries. Include composition and mode
interactions when they can change those facts. Use versioned official sources
and the prepared native oracle for unresolved behavior. Missing evidence is an
unresolved question, not permission to invent semantics.

Define the intended subset before evaluating alternatives. A new exclusion or
Tabgrad-specific requirement that rejects a valid reference call needs an
explicit scope decision under [CONTRIBUTING.md](../CONTRIBUTING.md) and
[project management](project-management.md), with its consequence explained;
implementation convenience or documenting the difference afterward does not
establish that decision. Existing documented exclusions remain bounded
exclusions, not evidence that PyTorch rejects the call. This rule does not claim
the entire PyTorch surface or turn Tabgrad integration/lifecycle extensions
into native PyTorch behavior.

Carry that observable contract and its contrary cases through research,
implementation and independent verification. Compare the same covered calls
against the pinned reference, with declared numerical tolerances and explicit
environment limits. A discrepancy requires correction or an unresolved scope
decision; do not change a reference-backed expected result to accommodate the
implementation, silently narrow the domain or declare compatibility merely
because Tabgrad's own tests agree. An internal architectural alternative that
changes covered observable semantics does not qualify as a compatible
alternative.

Use these statuses:

| Status | Meaning |
| --- | --- |
| `Supported` | The documented scope is implemented and verified on every environment and dimension listed in the entry. |
| `Partially supported` | A precisely stated subset is implemented and verified; the missing or different behavior is listed. |
| `Unsupported` | Tabgrad deliberately does not provide the behavior and rejects it clearly. |
| `Unavailable` | The named release does not provide the behavior and makes no compatibility claim for it. |
| `Not evaluated` | An implementation may exist, but the evidence is insufficient to make a compatibility claim. |

Do not use `Supported` for proposed behavior, an unmerged change, a backend
that was not tested, or an implementation that silently uses another backend.

An accepted numerical design is a requirement, not release-support evidence.
The [WebGPU float32 addition decision](architecture/webgpu-float32-addition.md)
defines a bounded operation's rounding and exceptional-value contract. It does
not establish an implemented WebGPU interface, qualify every browser or extend
that numerical rule to unrelated operations. A release record must separately
identify the implementation, environment and conformance evidence it claims.

## Direct JavaScript behavior without a PyTorch claim

Tabgrad can establish its own browser integration behavior without claiming
that the behavior implements a PyTorch interface. The direct contract in the
[JavaScript tensor API](javascript-api.md)—session and tensor creation,
broadcast-compatible contiguous CPU `float32` addition and multiplication, total sum, functional gradients,
asynchronous observation, diagnostics,
and explicit close—is such an interface. Its tests establish Tabgrad's
JavaScript and WebAssembly behavior only. The names are not `torch` names, and
the bounded example does not establish PyTorch signatures, promotion,
broadcasting, errors, gradients, or Python behavior.

Do not add that interface to a release's PyTorch support matrix as `Supported`
or `Partially supported` unless an independently tested Python compatibility
surface gives it a real PyTorch counterpart. Its precise support and browser
limits belong in the JavaScript API reference; this document records why those
facts are not a disguised compatibility claim.

The [direct JavaScript WebGPU interface](reference/webgpu-runtime.md) likewise
has its own device and operation domain. Its exact-integer numerical oracle,
packaged real-device browser checks and controlled lifecycle tests answer
different questions: numerical cases, physical integration and failure
ownership respectively. A controlled device double does not qualify real GPU
execution. Neither that interface nor a successful GPU browser run establishes
Python GPU support. Release evidence must name the browser, operating system,
adapter, enabled features and limits, and whether the adapter is a fallback.

The [host memory-capacity options](reference/memory-capacity.md) are likewise
Tabgrad integration controls, not PyTorch allocator settings or a new tensor
operation. Their configuration, physical/logical exhaustion and lifecycle
tests do not establish a wider PyTorch numerical or model-support claim.

## Required operation record

The [managed GPU controller reader](reference/python-host.md#read-managed-gpu-observations)
is another Tabgrad host extension, with no PyTorch tensor-call counterpart.
Its detached resource observations and lifetime limits do not expand numerical
compatibility, qualify additional hardware, or change Python tensor behavior.

### Python tensor evidence

The [float16 reference](reference/float16.md) defines explicit binary16 creation,
whole-storage views and same-type pointwise add/mul. Its pinned PyTorch 2.14 CPU
corpus records 992 construction cases and 8,976 operand pairs, including
exceptional classes, signed zeros, subnormals and separately stored multiply/add
rounding. Full-output browser checks cover direct JavaScript and ordinary
Pyodide observation on CPU and a nonfallback GPU, with JSPI disabled for Python.
Raw CPU scalar/SIMD tests and controlled GPU tests cover typed spans, odd packed
tails, broadcasts, transfer alignment and rejected requests. Those test purposes
are distinct: host models do not qualify shaders, and native CPU results do not
establish support on every GPU. A named release's own record must admit this
scope before that release claims it. This corpus covers forward pointwise
calculations. The [sum](reference/tensor-sum.md), [matrix product](reference/tensor-matmul.md)
and [backward](reference/backward-gradients.md#compact-floating-point-gradients)
references define their separate compact signatures.

The [compact gradient study](https://github.com/isaacperez/tabgrad/issues/563#issuecomment-7435418256)
pins PyTorch 2.14 CPU behavior for seed conversion, rounding and gradient slots.
Tabgrad checks shared gradient behavior in both Wasm variants, ordinary Python
and direct JavaScript, and in Chrome on a physical WebGPU adapter. The
first-order signatures include tracked leaves, whole-storage views and
same-dtype addition with exact shapes for tracked inputs.
Conversion within the device, an odd packed tail and repeated accumulation
are verified separately. The [gradient references](reference/backward-gradients.md)
describe the admitted seed and state behavior.

The [managed GPU connection reference](reference/python-host.md) defines the
host helper, single-use attachment, independent physical worker and ordinary
Python observation. `webgpu` is a Tabgrad device extension, not a native
PyTorch device identifier. The packaged Python GPU fixtures combine the
exact float32 addition, multiplication and total-sum corpora with scalar, nested, empty, chained,
branched and contiguous-view cases; they explicitly remove JSPI before loading
the pinned interpreter. CPU remains independently available in that binding.

Separate lifecycle profiles use a real GPU and a controlled acknowledgment
gate after actual queue completion. They distinguish revocation, deliberate
device destruction, an injected physical-worker error and host-reported
interpreter termination. These controls establish boundary behavior, not the
frequency of real hardware failures or automatic detection of a silent hang.
Unacknowledged worker loss preserves last-known owned/pending counters and
unknown-completion accounting rather than reporting successful drain or zero
physical VRAM. Exact qualified browser, operating-system, adapter and artifact
identities belong in the verification evidence. This evidence does not expand
GPU support to dimensional reductions, gradients or untested environments,
and does not itself establish a release's support status.

The [multiplication reference](reference/tensor-multiplication.md) defines the
tensor-only broadcast-compatible product. Native `mulCases` and `mulOperations` record
operand/result float32 bits, metadata and positional/keyword forms. Exact bit
comparison excludes NaN payload identity; signed zero, subnormal/underflow,
overflow, non-finite products and separate multiply-add rounding have dedicated
cases. Raw scalar/SIMD and real Pyodide tests consume this evidence. Direct
runtime and Chrome/Firefox tests exercise composition, aliases, cleanup and
ordinary Python observation, including both CPU variants in interpreter workers
with JSPI disabled. Host-number operands, mutation, promotion and
higher-order gradients remain explicit subset exclusions rather than claimed PyTorch errors.
Physical GPU product qualification additionally compares an independent exact
BigInt oracle across independently varied input exponents and repeated
operations, with explicit underflow, exceptional values, workgroup tails and
multiply/add rounding boundaries. Controlled failures protect preparation,
provenance, drain and device-loss ownership; managed observation removes JSPI.
These tests cover the declared product domain without qualifying GPU gradients
or whole-model performance.

The [total sum reference](reference/tensor-sum.md) defines unary total reduction
and its numerical domain. Native `sumCases` record scalar metadata, input bits,
ordinary finite results and explicit cancellation/overflow cases. CPU variants
and Pyodide consume those fixtures with the stated comparison method; permitted
overflow-order differences are recorded separately from ordinary error bounds.
Lifecycle, mixed-graph and browser checks complement numerical comparisons.
This sum-specific evidence does not cover dimensional reductions or promotion.
Functional derivative evidence is recorded separately below.

The [Python tensor reference](reference/python-tensors.md) defines the bounded
creation, metadata, addition and ordinary observation contract. Its native expectations are generated
from the pinned oracle by `scripts/generate_tensor_oracle.py` and consumed by
real-interpreter tests. The fixture records exact build/source revisions,
inputs, comparison rules and selected error classes. Tabgrad-only restrictions
have separate assertions rather than being attributed to PyTorch.

The [contiguous view reference](reference/tensor-view.md) defines the shape-only
Python and JavaScript overloads. Native `viewCases` cover positional, tuple and
list syntax, scalar and empty results, singleton dimensions and unambiguous
inference. Selected invalid calls record native error categories. Real Pyodide
tests compare metadata and nested values, exercise addition and wrapper cleanup,
and reject excluded overloads. Direct runtime tests establish shared allocation,
materialization, alias retention, reuse and rollback; numerical equality alone
does not prove storage sharing. Browser fixtures exercise views through both
the managed Python and direct JavaScript paths. These bounded cases exclude
dtype reinterpretation and non-contiguous access;
Tabgrad's large-empty-shape representability policy is not attributed to PyTorch.
The separate native `emptyViewMetadataCases` cover 24 empty metadata controls:
2^31, 2^32, 2^53−2 and the inclusive safe-integer endpoint 2^53−1, each with both
zero-dimension orders and positional/tuple/list calls. Packaged Python and managed
worker consumers compare exact shape/device metadata and zero element count;
they check admission without numerical work and release the original wrapper
before observing a flat empty view. They never construct the enormous nested
outer list. Separate rejection controls preserve frontend types, runtime
lifecycle-before-shape errors, unsafe/arbitrarily large integers, inference
failures and owner counters. Values outside the safe-integer domain remain a
Tabgrad exclusion even when the native oracle admits them.

The [functional gradient reference](reference/functional-gradients.md) defines
creation-time tracking and one-output first-order `torch.autograd.grad` through
addition, multiplication, total sum and contiguous views. Native PyTorch 2.14.0
`gradientCases` record exact small-number values, shapes, result tracking and
within-call identity matrices for branches, repeated inputs, leaves/intermediates,
nonunit seeds, interior sums,
empty dimensions, hidden computed operands and reusable payload-free history.
`gradientErrors` record selected nontracking, disconnected-input, seed-shape,
implicit-seed and consumed-history error categories. Real Pyodide consumes that
same source and expected result data. The generator uses one intra-operation
and one inter-operation thread; no NumPy or native runtime is distributed.

The maintained `gradientIdentityCases` additionally record 135 identity,
shape, initial-value and tracking observations across scalar, empty, vector
and matrix shapes, distinct/repeated targets, seeds, ordinary views, retained
slots, copy/branched paths, equal products and separate calls, including no-grad
seed-view guards. Recorded subsequent mutation observations compare with the
pinned oracle, including total-sum
aliases. The additional 170 `sumGradientAliasCases` independently vary scalar,
singleton, empty and larger shapes; functional/backward reception; seed, result,
self and same-family writes; active guards; immutable captures and saved versions;
rank-zero/empty view paths; incoming-seed acquisition; tracked backward seeds
and acquired-empty promotion. Numeric-reset cases additionally compare assigned
gradients, receiving views, tracked backward seeds, repeated shared associations,
immutable prior calculations and progress before a later guarded failure. Empty
reset preserves the seed payload while advancing its shared version; larger
reset fills the shared scalar without weakening ordinary copy overlap rejection.
Sampled private versions use host test instrumentation.
Direct scalar/SIMD tests additionally cover explicit trailing empty axes,
optional cache omission, late captures, final projection/association/view
retirement and cleanup failures before/after physical release. This qualifies
the bounded [sum-gradient alias domain](architecture/sum-gradient-aliases.md),
not arbitrary strides, higher-order gradients or universal native errors.
The 24 `gradientProvenanceCases` record whole-view copy source/base
contributions and modified/unchanged view result classes, including shapes,
sampled versions, mutation groups, acquisition and active-copy guards.
Their unchanged source is shared by actual Python CPU and managed GPU tests.
Structural tests separately protect JavaScript slots/leases, Python own
property leases, canonical liveness, compact capacity and cleanup, and
additional writer completion without gradient readback. These observations
qualify the stated first-order domain; they are not general native object or
layout equivalence. Packaged physical GPU fixtures reuse all fifteen
functional value cases through direct JavaScript adaptations and managed
Python's unchanged native source with
explicit device selection. Managed Python also reuses the five error cases and
the recording/special-view corpus, with JSPI absent. Separate GPU controls
qualify stored-bit scalar expansion, capability/state exclusions, causal
failures and physical drain. These bounded cases establish the functional
device domain, not persistent GPU training, every floating-point graph, other
adapters, physical VRAM or a speed guarantee. Run versions and resource/timing
observations belong in issue and verification evidence.

The [recording scope reference](reference/gradient-recording.md) defines
`torch.no_grad()` contexts and the direct JavaScript callback integration.
`noGradCases` freeze native context returns, binding error classes, sequential
reuse, same-object reentry, captured overlap, factory exceptions, explicit
gradients and joined asyncio mode sharing. `noGradViewCases` record scalar,
empty and matrix values/shapes/tracking, derivative connectivity and error
classes for immutable plain/leaf/nonleaf/ordinary-view bases, special views,
children and active absent-edge nodes. Both real Pyodide and direct CPU
scalar/SIMD consumers use the pinned expectations. Callback result/throw,
Promise settlement, cross-entry state, stale binding contexts and explicit-GC
retention have separate Tabgrad integration tests. Browser fixtures exercise
ordinary CPU Python and direct calls with controlled-absent JSPI. These cases
do not independently qualify mutation, decorators, inference mode or GPU gradients, and do
not establish a speed or total-memory claim. The official reference is
[PyTorch 2.14 no-grad](https://docs.pytorch.org/docs/2.14/generated/torch.no_grad.html).

Direct scalar/SIMD runtime and raw expansion tests additionally cover current
Tabgrad admission atomicity, saved pins, iterative deep traversal/release, dropped results, backend
failure and shutdown. Browser fixtures exercise direct scalar/SIMD derivatives
and managed Python observation with native and controlled-absent JSPI. Exact
tested browser versions belong in verification evidence. Tracking seeds,
retained/higher-order modes and unused-input modes in the functional API are
intentional subset exclusions tested as Tabgrad restrictions, not attributed
to native rejection. Official references are
[PyTorch 2.14 functional gradients](https://docs.pytorch.org/docs/2.14/generated/torch.autograd.grad.html)
and [autograd mechanics](https://docs.pytorch.org/docs/2.14/notes/autograd.html).

Real Pyodide tests also consume those numerical fixtures through `tolist()` and
check independent lists of Python floats, nested control flow, common demand
with JavaScript, entry-context rejection and failure ownership. Browser
fixtures exercise ordinary CPU observation with unmodified capabilities and a
controlled absence of JSPI established before Pyodide loads. That control is
reported as such, not as evidence from an older native browser build.

The worker fixture additionally exercises application-owned interpreter
placement, off-worker entry and close, borrowed globals and stale wrappers.
Normal CPU cases run without isolation; a separate shared test gate verifies
host responsiveness while Python is parked. The gate is not a runtime CPU
requirement. Endpoint tests separately cover loss and diagnostic transport.

This evidence group does not establish a release support status, general
PyTorch compatibility or coverage of every CPU variant in every Python/browser combination. A release
record must still identify its exact environment and interface dimensions
under the rules below.

The [persistent copy reference](reference/tensor-copy.md) defines the
same-session, same-device equal-shape CPU and WebGPU tensor subset. Native `copyCases` preserve effective
`other` binding, boolean options, return identity, scalar/empty/matrix values,
active/no-grad connectivity, saved invalidation, consumable view history and
inherited special-view provenance. Packaged Node and browser Pyodide consume
these same cases. Reset/view cases independently vary payload 1/8, source
tracking, active/no-grad mode and tracked-base promotion. They preserve native
rejection, independent alias tracking and accepted-copy identity/values;
direct scalar/SIMD controls additionally check rejected version/history/ownership
atomicity and guard-before-shape precedence. Direct CPU tests establish float32
bits, snapshots, failure responsibility, real owner/lease release and finite
admission. This scope excludes native broadcasting, number sources, conversion,
cross-device transfer and broader gradients. Deferred backend failure is a Tabgrad
integration contract.

Packaged physical GPU tests consume the 34 applicable copy cases and all 13
per-recipe progress cases with explicit device selection and unchanged native
expectations. The 16 reset-view cases first require persistent gradient slots
and SGD, so they retain CPU qualification only. A native nonfinite-seed case
checks exact positive destination-zero bits and the passed source contribution.
Direct GPU probes additionally cover stored bits, scalar/empty/tail geometry,
resident sharing with old reads, source-family independence and fixed-owner
functional-gradient/noGrad update cycles. Controlled shared-ticket and backend
tests cover dropped effects, synchronous observation, causal failure, generation
loss, late drain, pending close and unknown completion. Managed Python includes
an observation-free dropped-copy entry without JSPI. This copy corpus alone does
not qualify GPU backward state or SGD and does not claim a temporal/RSS/VRAM
advantage or portability across adapters. Exact run environments remain in
verification evidence.

### Functional failure progress

At integrated revision `7177488b66db00629e3737cee8b36495534d4d89`, functional
CPU differentiation prevalidates every selected save and consumes history only
after complete derivative construction. This is a known observable discrepancy
from native PyTorch 2.14.0, not a native argument restriction or a compatible
atomicity guarantee. With a newer good multiplication before an older branch
whose saved operand was mutated, native executes and consumes the good recipe
before the later saved-version error. Retrying or separately requesting the
good branch then fails with consumed history. That Tabgrad scalar/SIMD revision
instead reports saved-version failure again and can still return the separate
good gradient (`[10, 14]` in the pinned control).

The [native matrix](https://github.com/isaacperez/tabgrad/issues/167#issuecomment-5996427284)
and [production reproduction](https://github.com/isaacperez/tabgrad/issues/167#issuecomment-5996430687)
record environments, frozen sources and complete failure/retry observations.
The functional implementation now validates saved state at the executing node,
respects selected dependency readiness, prioritizes newer ready recipes and
consumes each successful recipe before continuing. The `gradientProgressCases`
matrix generated by `scripts/generate_tensor_oracle.py` freezes 13 native
PyTorch 2.14.0 cases: actual construction reversal, operand reversal, shared
ready nodes, repeated edges, payload-free history, all-save validation with a
pruned position, direct/view copy, and scalar, singleton, matrix and empty
shapes. Calls include the original failure, retry, separate good/bad branches
and a cutoff. Scalar/SIMD Node, real Pyodide, direct browser and managed Python
browser consumers compare values, shapes, tracking and error categories with
these fixtures. Existing successful gradient fixtures remain unchanged.

This evidence corrects the historical discrepancy for those supported
functional cases; it does not establish universal scheduling or floating-point
equivalence across arbitrary graphs. The
[per-node design](architecture/cpu-gradient-state.md#progress-and-failure-belong-to-executing-nodes)
also governs accumulating differentiation, but this evidence qualifies no
`backward`, `.grad` or training support. Cleanup-fault and fixed-owner cycle
tests separately establish Tabgrad's logical owner retirement and mandatory
copy failure contracts; they are not native backend fault evidence.

### Contents of a release record

Each public operation or coherent API group in a release must record:

- its public Python and JavaScript names and supported signatures;
- the reference PyTorch version, documentation, and observed oracle behavior;
- the overall status and exact supported subset;
- supported CPU and WebGPU behavior, including any explicit backend limits;
- supported data types, shapes, layouts, devices, and view or aliasing rules;
- autograd support, differentiability limits, and higher-order behavior;
- errors and unsupported inputs;
- intentional differences and the reason they exist;
- tests and environments that establish the claim; and
- the release in which the support became public or changed.

Use separate rows when overloads or backends have meaningfully different
support. A generated matrix may replace hand-maintained rows only after its
source and generation procedure are registered in
[`generated-files.md`](generated-files.md).

## Establish a compatibility claim

Use official PyTorch documentation and reproducible behavior from a named
official PyTorch release. Documentation establishes the public contract;
oracle tests help clarify behavior that the documentation leaves incomplete.
Do not copy PyTorch source code into Tabgrad merely because it was inspected.

Define representative valid inputs, boundaries, invalid inputs, data types,
devices, gradients, and tolerances before interpreting results. Run the
Tabgrad and PyTorch sides in controlled environments and preserve versions,
commands, inputs, and raw differences. Explain every exclusion.

The CPU backend may serve as Tabgrad's reference for WebGPU after CPU behavior
has independent compatibility evidence. Agreement between two Tabgrad
backends is not by itself evidence of agreement with PyTorch.

## Change or remove supported behavior

A change to a supported public signature, result, error, data type, gradient,
device, serialization form, or backend guarantee is a compatibility change.
Classify whether it corrects an erroneous claim, adds compatible behavior, or
breaks supported user code.

Breaking changes require `concern: breaking-change`, an explicit decision,
migration guidance, release notes, and the version change defined in
[`releases.md`](releases.md). Deprecation must state the replacement, first
deprecated release, planned removal boundary, warning behavior, and migration
path. Do not silently remove a compatibility claim by deleting its row.

A correction that brings Tabgrad into agreement with the already documented
reference can still affect users who relied on the defect. Record that effect
and provide migration guidance when it is material.

Update implementation, tests, API documentation, examples, the applicable
release record, and release information together. Use the narrowest status
supported by the recorded evidence.

### CPU backward evidence

The `backwardCases` field in the registered tensor oracle freezes native
PyTorch 2.14.0 wheel revision `08187d9e0fba026dc8217405802ab5381dc88d90`
with both thread pools fixed to one. Its maintained sources are
`scripts/backward_oracle.py`; prior fixture fields remain unchanged. The corpus
covers Python defaults, positional/keyword/container/error forms, assignment,
leaf accumulation/reset, nonleaf replacement, retained functional reception,
selected recipe failure, partial commits/retries, retained entry rebase, shapes,
tracked seeds and conditional incoming acquisition across shared/repeated/view
and sum paths. Special no-grad views distinguish advertised tracking from a
true accumulator. Setup controls distinguish global seed/root rejection from
incremental input retention before a later malformed target.

The [numeric reset and copy controls](../js-tests/browser/helpers/backward-lifetime.mjs)
also check the transition from a disabled leaf to a nonleaf. The new history
retains the copy source through collection. An older accumulator reached by
default backward raises at execution, so reversing the operand order can
change which contributions have already been applied. See the
[reset contract](reference/sgd.md).

Direct scalar/SIMD and browser consumers explicitly select semantically
applicable rows; Python-only normalization rows run through real Pyodide and
managed browser Python. Consumers compare public values, shape, tracking,
identity observations and error classes. Internal version controls are
separate from the public API: native leaf clone acquisition starts at version one,
view-derived shared acquisition and retained nonleaf cloning at zero, and later leaf accumulation increments
the existing gradient's shared counter. Native explanatory tagged sources have
a different revision from the actual wheel and do not prove identical source.
The [backward reference](reference/backward-gradients.md) defines support and
explicit exclusions; the functional API keeps its narrower seed/input modes.

Separate Tabgrad lifetime and controlled-fault tests exercise strong leaf
endpoints, weak retained hooks, canonical wrappers, rooted/unreachable cycles,
fixed live owning occurrences, cleared/replaced/dropped gradient effects,
terminal write failure, independent cleanup errors and accepted read pins.
These establish runtime ownership and error obligations, not native backend
fault correspondence. Logical counters, pooled/reserved storage, Wasm memory
and process RSS are different measurements. Passing numerical and lifecycle
checks establish neither a speed comparison nor bounded total process memory.
Exact distribution identities, browser versions, command outcomes and material
cost measurements belong to the change's verification evidence.

### GPU backward evidence

Packaged direct and managed GPU fixtures reuse the registered native backward
corpus with unchanged expected results, selecting the device only at tensor
creation. The direct path selects the JavaScript-applicable cases and private
version controls; Python consumes all native calling forms, warning and
identity observations. Ordinary same-entry `.grad` access and `tolist()` run
with JSPI absent. Native CPU expectations establish these covered semantic
traces, not native CUDA scheduling or arbitrary floating-point graph identity.

Additional device-boundary checks preserve rejected gradient associations and
device-before-shape assignment validation. Disconnected tracked targets on
another enabled backend remain ignored. Unsupported seed transfer is explicit;
it is not described as a native-invalid call. Separate controls cover mandatory
cleared/dropped acquisition, authoritative failure delivery, capacity admission,
retained nonleaf replacement and source pins through drain.

Actual wrapper collection, own-view/mutual cycles and repeated gradient reset
exercise the same semantic owners on GPU. Fixed-owner accumulation cohorts vary
payload, aliases, root count, depth and repetitions independently, retain the
acquisition and first-accumulation checkpoints, and check steady owning counts
after physical drain. A retained calculation separately preserves an old
gradient snapshot. These are logical/resource invariants in the named prepared
Chrome/Apple environment; they establish neither universal RSS/VRAM bounds nor
a temporal advantage. Basic GPU SGD has its own evidence below; transfers,
broader modes/types/layouts and other device qualification remain separate.

### CPU SGD evidence

The `sgdCases` field in the registered tensor oracle comes from
`scripts/sgd_oracle.py`, executed by the pinned PyTorch 2.14.0 build
`08187d9e0fba026dc8217405802ab5381dc88d90` with one thread in each pool.
It covers repeated scalar/singleton/matrix/empty training, groups and repeats,
crossed aliases, absent/present/empty gradients, zero/nonfinite/group-negative
rates, integer midpoint neighbors, binding/validation phases, native false
forms, closure identity/errors and reset/detachment/view/history interactions.
The constructor-dictionary family compares 14 cases for ordered getters,
setters, default callbacks, previous-group reads, containment and warning
effects, substituted parameter lists, original exceptions and partial progress.
It includes nonaliasing colliding metadata and a default callback whose return
differs from storage. The metadata control compares explicitly inside its
containment callback, isolating constructor requests from hash-table probe
variation; it does not qualify probe multiplicities across Python runtimes.
These observations use the accepted
[group-key domain](reference/sgd.md#python-calls); custom reserved-key aliases
remain outside that guarantee.
The constructor-guard family adds seven fallback controls: later iterables
adding/removing names or throwing, early invalid members leaving later iterators
untouched, warning-induced names, and outer iteration replacing the current
differentiable value or defaults dictionary. Expectations precede optimization
and remain native-backed. Separate structural counters qualify named statement
and classifier visits on scalar ordinary inputs, without a timing, hash-probe
or whole-constructor growth claim.
The dictionary-reentry trace compares 22 selected cases with the same native
sources: occurrence-interleaved selection, changed/cleared current and later
associations, repeated parameters, numerical aliases, recursive calls,
params/closure ordering, single rate access, post-update errors and earlier-group
progress. It compares the native access trace together with values, associations,
versions, original exception identity and recording restoration.
Saved detachment after numeric reset is checked through both `backward()` and
`torch.autograd.grad`, including the preserved gradient association and alias.
Float32 bits, shape, tracking, mutation counters and Python exception classes
compare exactly; NaN payloads remain excluded. Internal version inspection is
test instrumentation, not a new public tensor property.

The [SGD reference](reference/sgd.md) states the included domain and exclusions.
Direct scalar/SIMD consumers select applicable numerical/state rows; the real
Python presentation executes all sources. Production Chrome/Firefox profiles
exercise direct auto/scalar/SIMD and managed Python lifecycle/worker entry,
native/disabled JSPI and explicit scalar/SIMD worker selection. These tests
qualify CPU behavior, not momentum, GPU SGD, general modules or compiled training.

Separate host tests cover close priority, original closure throws, accepted
captures, dropped mandatory writes, terminal barriers, independent release
errors and Python finalization. Fixed-owner windows retain aliases and old
saves while checking actual drain and retirement. Logical counts, Wasm
allocated/reserved capacity and host heap/RSS remain separate measurements;
they establish no universal speed or total-process-memory bound. Exact source,
browser versions and raw cost observations belong to verification evidence.

#### Group-dictionary capture evidence

Dictionary subclasses returning built-in basic options are covered. Clearing
the association during momentum access after capture still updates a parameter
at 2 with captured gradient 3 and rate 0.5 to 0.5, leaving the association absent.
Identity capture follows native occurrence phases; numerical values remain
sequential. The maintained corpus covers this class rather than freezing only
one numerical reproduction. The [research and native observations](https://github.com/isaacperez/tabgrad/issues/202)
record the bounded source/build evidence; tests qualify the implemented owner
and actual Python/browser consumers separately. These selected observations do
not cover custom scalars, broader modes or arbitrary structural tampering.

The reset corpus independently observes each group's `params` getter directly
before that group's reset. It covers clearing, replacing and installing a
gradient, original exception identity and earlier-group progress for numeric
and truthy resets. Association identity, float32 bits, tracked metadata, aliases,
versions, scalar/empty shapes and absent/present-zero controls come from the
pinned native build. The same Python sources execute in Node Pyodide and the
managed Chrome/Firefox profiles; host close checks qualify Tabgrad admission
separately. This preserves the existing dictionary-subclass domain and does
not qualify structural tampering or custom reset values.

### GPU SGD evidence

The packaged managed Python GPU fixture executes all 86 unchanged native SGD
sources and the host callback/close-priority checks. Direct JavaScript selects
the same 30 applicable numerical/state cases. Both use the ordinary optimizer,
program and copy owners with CPU defaults and same-device gradients; mixed
enabled CPU/GPU groups are checked separately. The named physical environment
is Chrome 154.0.8037.98 on macOS 26.6.2 with the nonfallback Apple metal-3 adapter,
and the managed profiles run without JSPI. The native reference remains the
pinned CPU PyTorch build; it does not establish native CUDA execution.

An independent exact integer reference compares 33,403 production triples in
57 uniform-coefficient groups through actual SGD, plus empty and launch-boundary
controls. The corpus covers independently derived sentinels, native cancellation,
the full selected exceptional grid, fixed random operands/coefficients,
alignment distances, midpoint residuals and overflow cancellation. CPU and GPU
consume the same preserved single-rounding sentinels. Shared multiplication
arithmetic retains its exact rendered source and physical product qualification.
NaN category is compared; payload and sign remain excluded.

Controlled tests inspect immutable packets, kind-bounded preparation, invalid
transported words before empty execution, queued-write/pre-submit failure,
mutation barriers, once-delivered responsibility and confirmed/unknown drain.
Physical direct and managed cohorts vary payload, parameter/group count,
duplicates, aliases, depth, pending windows and repetitions independently.
Held saves retain their obligations; completed work and collected optimizer
cycles retire transient history, captures, controls and counted buffers.
Results are separate from physical drain and from private device memory.
These bounded observations do not qualify every GPU/compiler, private VRAM/RSS,
isolated kernel timing, broader optimizers or full model training.

## Pointwise broadcasting evidence

[Broadcasting and receiving gradients](architecture/broadcasting.md) defines
out-of-place tensor addition and multiplication on CPU and explicit WebGPU.
Native `broadcastCases` preserve source, complete output/input-gradient shapes,
tracking, stored words and Python incoming-object identity for 46 controls
(5,468 stored words per backend run). They vary scalars, unequal ranks,
singleton placement, separated reused axes, empty dimensions, negative-zero
seeds and inner tails independently. `broadcastCompositions` additionally records
matrix-plus-bias training, repeated targets, captured seed/operand mutation and
bias progress before a later saved-version failure. Six receiving-provenance
controls compare tracked-source copy guards: leading-axis removal yields a
no-grad view, while aligned keep-dimension and scalar results remain plain.
They observe public behavior without adding a Python base-inspection API.

Exactly representable controls use exact words; they do not imply universal
native or cross-device equality. The accepted numerical contract retains
the contrary cancellation and overflow results of each backend's sum. CPU
raw controls compare projected receiving subsequences with the existing dense
sum, including the 128-term split. Physical GPU controls cover staged groups
and a `[2, 65536]` to `[65536]` receiver across dispatch windows.

Malformed program/raw packets and independent extents, capacity before capture,
failure rollback and owned temporary retirement have separate controls.
Synthetic ternary/channel tests exercise common geometry, real CPU traversal
and the receiving adapter without exposing another public operation. They do
not qualify arbitrary family bindings or general batched matrices. Structural
counts establish the stated traversal and ownership boundaries, not latency,
RSS or physical VRAM. The research timings remain bounded resident prototype
comparisons; they are not production Python or full-model guarantees.

## Two-dimensional matrix-product evidence

The [matrix reference](reference/tensor-matmul.md) defines dense contiguous
same-device 2D float32 calls and first-order derivatives. The 80 native
`matmulCases` from the pinned PyTorch 2.14 oracle record functional/method/direct
and reflected operator forms, metadata and identity, rank/contraction failures,
empty geometry, implicit seed rejection without consumption, saved versions,
special no-grad views, repeated operands/targets, persistent accumulation/reset,
partial progress/retry and repeated linear-model SGD steps. Packaged Pyodide
consumes their source and categorical expectations, with an explicit device
extension for the same-device GPU consumers.

A separate BigInt arithmetic oracle checks the accepted sequential-FMA meaning,
including underflow, signed zero, overflow, NaN classification and contrary
native associations. Raw scalar/SIMD and physical direct GPU controls cover
376 packets, all four internal orientations, contraction/column/workgroup tails
and complete result lengths. Ordinary public forward and both VJPs additionally
compare 35,342 stored words across 97 cases, including a dense `65×129×65` product and zero-contraction
nonempty gradients. Managed Python runs those same exact numerical controls.
This is bounded sampled conformance, not exhaustive binary32 arithmetic.
Native fixtures with exactly comparable values do not replace the declared
conditional finite bound or exceptional differences in
[the numerical decision](architecture/float32-matrix-product.md).

Runtime/worker controls protect single capture, private packet rejection,
independent output geometry and raw ranges, capability/profile negotiation,
producer provenance, status/trap rollback, preparation/encoding failures,
queued writes, physical drain and unpublished derivative cleanup. Resident
training and pending-demand cohorts vary M/K/N, repetitions, retained aliases
and concurrent demands independently; fixed-owner drain checkpoints and final
retirement distinguish retained user values from completed execution growth.
They do not measure RSS, physical VRAM, model throughput or other hardware.

The recorded GPU observations concern Chrome 155 and Apple metal-3 nonfallback;
CPU scalar/SIMD and browser Python have their own consumer checks. They do not
qualify arbitrary adapters or a release's complete PyTorch support matrix.
The matrix-capacity control used independently admitted dimensions and did not
qualify the extreme Python `view(MAX_SAFE_INTEGER, 0)`. Its empty-view metadata
qualification is recorded separately above; that correction does not establish
extreme matrix composition or replace the matrix-capacity evidence.
