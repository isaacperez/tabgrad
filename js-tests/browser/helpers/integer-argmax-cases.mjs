export async function checkJavaScriptArgmax(session, device) {
  const outer = 19, terms = 257, inner = 2;
  const scores = new Float32Array(outer * terms * inner).fill(-4);
  for (let group = 0; group < outer; group++) {
    const start = group * terms * inner;
    scores[start + 256 * inner] = 3;
    if (group % 2 === 0) scores[start + 3 * inner] = 3;
    scores[start + 254 * inner + 1] = NaN;
    scores[start + 256 * inner + 1] = NaN;
  }
  for (const dtype of ["float32", "float16", "bfloat16"]) {
    const input = session.tensor(scores, { shape: [outer, terms, inner], device, dtype, requiresGrad: dtype === "float32" });
    const result = input.argmax(1);
    input.close();
    try {
      const before = session.diagnostics(), values = await result.toArray({ format: "typed" }), after = session.diagnostics();
      if (result.dtype !== "int64" || result.requiresGrad || String(result.shape) !== "19,2" ||
        !(values instanceof BigInt64Array) || values.length !== 38) throw Error("Incorrect argmax metadata");
      for (let group = 0; group < outer; group++) {
        if (values[group * 2] !== (group % 2 ? 256n : 3n) || values[group * 2 + 1] !== 254n) {
          throw Error("Partial argmax changed a tie, NaN or original position");
        }
      }
      if (device === "webgpu" && (after.webgpu.uploadBytes - before.webgpu.uploadBytes !== scores.length * (dtype === "float32" ? 4 : 2) ||
        after.webgpu.readbackBytes - before.webgpu.readbackBytes !== values.byteLength ||
        after.webgpu.kernelCalls - before.webgpu.kernelCalls < 2)) throw Error("Unexpected argmax GPU composition");
    } finally { result.close(); }
  }

  const choices = session.tensor([2n ** 53n, 2n ** 53n + 1n, 2n ** 53n + 2n], { device, dtype: "int64" });
  try {
    for (const dtype of ["float16", "bfloat16"]) {
      const input = session.tensor([1, 10, 4], { device, dtype });
      const index = input.argmax();
      const selected = choices.indexSelect(0, index);
      try {
        const before = session.diagnostics().webgpu;
        const values = await selected.toArray({ format: "typed" });
        const after = session.diagnostics().webgpu;
        if (values[0] !== 2n ** 53n + 1n) throw Error("A packed argmax selected the wrong int64 value");
        if (device === "webgpu" && (after.readbackBytes - before.readbackBytes !== 8 ||
          after.kernelCalls - before.kernelCalls !== 2)) throw Error("The argmax index did not stay resident");
      } finally { for (const value of [selected, index, input]) value.close(); }
    }
  } finally { choices.close(); }

  const wide = session.tensor([2n ** 53n, 2n ** 53n + 1n, 2n ** 53n + 1n, -(2n ** 63n), -4294967297n, -4294967296n],
    { dtype: "int64", shape: [2, 3], device });
  const signed = session.tensor(Int32Array.of(-2147483648, 2147483647, 2147483647), { dtype: "int32", device });
  const empty = session.tensor([], { shape: [0, 2 ** 32 + 2], device });
  const a = wide.argmax(-1), b = signed.argmax(), c = empty.argmax(1, true);
  try {
    if (String(await a.toArray({ format: "typed" })) !== "1,2" || (await b.toArray({ format: "typed" }))[0] !== 1n
      || String(c.shape) !== "0,1" || (await c.toArray({ format: "typed" })).length !== 0) {
      throw Error("Invalid signed or empty argmax");
    }
  } finally { for (const value of [a, b, c, empty, signed, wide]) value.close(); }
}

export function pythonArgmaxSource(device) {
  return `
import torch
from math import inf, nan
def check_integer_argmax():
    options = dict(device=${JSON.stringify(device)})
    assert torch.long is torch.int64 and torch.int is torch.int32
    count = torch.tensor(7, dtype=torch.int32, **options)
    ids = torch.tensor([[2**53, 2**53 + 1]], dtype=torch.int64, **options)
    scalar_value = count.tolist()
    assert type(scalar_value) is int and scalar_value == 7
    expected_ids = [[2**53, 2**53 + 1]]
    assert ids.tolist() == expected_ids

    # Observe computed values as well, so the selected device must execute.
    zero = torch.tensor(0, dtype=torch.int64, **options)
    selected_count = count.index_select(0, zero).tolist()
    selected_ids = ids.index_select(0, zero).tolist()
    assert type(selected_count) is int and selected_count == 7
    assert selected_ids == expected_ids and all(type(value) is int for value in selected_ids[0])

    signed = [-2**63, 2**53, 2**53 + 1, 2**63 - 1]
    tensor = torch.tensor(signed, dtype=torch.int64, **options)
    assert tensor.tolist() == signed and all(type(x) is int for x in tensor.tolist())
    scalar = tensor.argmax()
    assert scalar.dtype is torch.int64 and scalar.shape == () and type(scalar.tolist()) is int and scalar.tolist() == 3
    assert torch.tensor(2**53 + 1, dtype=torch.long, **options).tolist() == 2**53 + 1
    assert torch.tensor([True, 1.875, -1.875, 2**31 - 0.125], dtype=torch.int32, **options).tolist() == [1, 1, -1, 2**31 - 1]
    for dtype, value, expected in [(torch.int64, 2**63, ValueError), (torch.int32, 2**63, ValueError),
                                  (torch.int32, 2**31, RuntimeError), (torch.int32, -2**31 - 0.125, RuntimeError),
                                  (torch.int64, float(2**63), RuntimeError), (torch.int64, nan, RuntimeError)]:
        try:
            torch.tensor(value, dtype=dtype, **options)
        except expected:
            pass
        else:
            raise AssertionError("Invalid signed construction was admitted")
    rows = [[(-4.0, -4.0) for j in range(257)] for i in range(19)]
    for i, row in enumerate(rows):
        row[256] = (3.0, nan)
        if i % 2 == 0:
            row[3] = (3.0, -4.0)
        row[254] = (-4.0, nan)
    x = torch.tensor(rows, dtype=torch.float32, requires_grad=True, **options)
    result = torch.argmax(x, dim=-2, keepdim=True, out=None)
    assert result.shape == (19, 1, 2) and result.dtype is torch.int64 and not result.requires_grad
    assert result.tolist() == [[[3 if i % 2 == 0 else 256, 254]] for i in range(19)]
    values = torch.tensor([[inf, nan, nan], [-0.0, 0.0, -0.0]], dtype=torch.float32, **options)
    assert values.argmax(1).tolist() == [1, 0]
    assert torch.argmax(values, dim=torch.tensor(-1, dtype=torch.int32, **options), out=None).tolist() == [1, 0]
    assert values.argmax(dim=torch.tensor(0, dtype=torch.int64, **options), keepdim=True).tolist() == [[0, 0, 0]]
    failing_axis = torch.tensor(0, dtype=torch.int64, **options).index_select(
        0, torch.tensor(1, dtype=torch.int64, **options))
    for axis, keepdim, expected in [
        (failing_axis, 1, TypeError),
        (failing_axis, False, IndexError),
        (torch.tensor([-1], dtype=torch.int32, **options), False, TypeError),
        (torch.tensor(True, dtype=torch.bool, **options), False, TypeError),
        (torch.tensor(1.0, dtype=torch.float32, **options), False, TypeError),
        (torch.tensor(2**63 - 1, dtype=torch.int64, **options), False, IndexError),
        (torch.tensor(-2**63, dtype=torch.int64, **options), False, IndexError),
    ]:
        try:
            values.argmax(axis, keepdim)
        except expected:
            pass
        else:
            raise AssertionError("Invalid tensor dimension was admitted")
    assert torch.tensor(4., dtype=torch.float32, **options).argmax(
        torch.tensor(-1, dtype=torch.int64, **options), True).tolist() == 0
    mask = torch.tensor([True, False], dtype=torch.bool, **options)
    try:
        mask.argmax(torch.tensor(8, dtype=torch.int64, **options))
    except RuntimeError:
        pass
    else:
        raise AssertionError("Argmax admitted boolean input")
    for dtype, smallest in [(torch.float16, 2**-24), (torch.bfloat16, 2**-133)]:
        packed = torch.tensor([inf, -0., -smallest, nan, 0., 0., nan, 0., smallest],
                              dtype=dtype, **options).view(3, 3)
        assert packed.argmax(0).tolist() == [1, 0, 2]
        assert packed.argmax(None, True).tolist() == [[3]]
        empty_packed = torch.tensor([], dtype=dtype, **options).view(0, 3)
        assert empty_packed.argmax(torch.tensor(1, dtype=torch.int32, **options), True).shape == (0, 1)

    long = torch.tensor([2**53, 2**53+1], dtype=torch.int64, **options)
    assert torch.argmax(long).tolist() == 1
    assert torch.tensor([-2**31, 2**31-1, 2**31-1], dtype=torch.int32, **options).argmax().tolist() == 1
    wide_empty = torch.tensor([], dtype=torch.float32, **options).view(0, 2**32 + 2)
    assert wide_empty.argmax(1, True).shape == (0, 1)
    assert wide_empty.argmax(1).tolist() == []
    for dim, exc in [(None, IndexError), (0, IndexError), (2, IndexError), (2**53+1, IndexError), (2**63, ValueError), (True, TypeError)]:
        try:
            torch.argmax(wide_empty, dim=dim)
        except exc:
            pass
        else:
            raise AssertionError("Invalid argmax dimension was admitted")
check_integer_argmax()
del check_integer_argmax
`;
}

export const residentArgmaxDimension = Object.freeze({
  setup: `
from torch import tensor, float16, float32, int64
axis = tensor([0.0, 3.0], dtype=float32, device="webgpu").argmax()
scores = tensor([[2., 5., 4.], [8., 7., 9.]], dtype=float16, device="webgpu")
`,
  admit: `
selected = scores.argmax(dim=axis)
assert selected.shape == (2,) and selected.device.type == "webgpu"
del axis, scores
`,
  observe: `
assert selected.tolist() == [1, 2]
del selected
`,
  mixedDevices: `
cpu_axis = tensor(1, dtype=int64, device="cpu")
gpu_data = tensor([[2., 5., 4.], [8., 7., 9.]], dtype=float16, device="webgpu")
assert gpu_data.argmax(cpu_axis).tolist() == [1, 2]
gpu_axis = tensor(1, dtype=int64, device="webgpu")
cpu_data = tensor([[2., 5., 4.], [8., 7., 9.]], dtype=float16, device="cpu")
assert cpu_data.argmax(gpu_axis).shape == (2,)
del cpu_axis, gpu_data, gpu_axis, cpu_data
`,
});

export function checkResidentArgmaxDimension(before, after, observed) {
  const axis = after.webgpu, result = observed.webgpu, start = before.webgpu;
  if (axis.kernelCalls - start.kernelCalls !== 1 || axis.readbackBytes - start.readbackBytes !== 8 ||
      axis.uploadBytes - start.uploadBytes !== 8) {
    throw Error("Argmax admission must compute and read only its int64 GPU axis");
  }
  if (result.kernelCalls - axis.kernelCalls !== 1 || result.readbackBytes - axis.readbackBytes !== 16 ||
      result.uploadBytes - axis.uploadBytes !== 12) {
    throw Error("Argmax result must remain deferred and upload only packed input bytes");
  }
}
