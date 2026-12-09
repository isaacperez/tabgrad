export async function checkJavaScriptBooleanMask(session, device, grid) {
  const width = grid ? 4361 : 5;
  const values = new Float32Array(width);
  values.set([NaN, -0, 2 ** -149, -(2 ** -149), Infinity]);
  const left = session.tensor(values, { shape: [1, width], device, requiresGrad: true });
  const right = session.tensor([0, -(2 ** -148)], { shape: [2, 1], device });
  const mask = left.gt(right);
  try {
    if (mask.dtype !== "bool" || mask.requiresGrad || String(mask.shape) !== `2,${width}`) throw Error("Invalid mask metadata");
    const before = session.diagnostics();
    const bytes = await mask.toArray({ format: "typed" });
    const after = session.diagnostics();
    if (!(bytes instanceof Uint8Array) || bytes.length !== 2 * width) throw Error("Expected compact mask");
    for (let i = 0; i < bytes.length; i++) {
      const expected = Number(values[i % width] > (i < width ? 0 : -(2 ** -148)));
      if (bytes[i] !== expected) throw Error(`Incorrect boolean mask element ${i}`);
    }
    if (device === "webgpu" && (after.webgpu.uploadBytes - before.webgpu.uploadBytes !== values.byteLength + 8
      || after.webgpu.readbackBytes - before.webgpu.readbackBytes !== bytes.length)) throw Error("Unexpected GPU mask transfers");
  } finally {
    mask.close();
    right.close();
    left.close();
  }

  const scalar = session.tensor([3], { shape: [], device });
  const zero = session.tensor([0], { shape: [], device });
  const empty = session.tensor([], { shape: [2, 0, 3], device });
  const rankZero = scalar.gt(zero), emptyMask = empty.gt(scalar);
  try {
    if (rankZero.shape.length !== 0 || (await rankZero.toArray({ format: "typed" }))[0] !== 1) {
      throw Error("Invalid rank-zero comparison");
    }
    if (String(emptyMask.shape) !== "2,0,3" || (await emptyMask.toArray({ format: "typed" })).length !== 0) {
      throw Error("Invalid empty comparison");
    }
  } finally {
    for (const tensor of [emptyMask, rankZero, empty, zero, scalar]) tensor.close();
  }
  await checkJavaScriptSelection(session, device, grid);
}

export async function checkJavaScriptLongMaskGradient(session, device) {
  // Pinned PyTorch CPU outputs. Sparse values straddle complete cascade
  // blocks, block carries and the scalar tail at 65,539 terms.
  const terms = 65539, tiny = 2 ** -24, dtype = "float16", high = 65504;
  const positive = [0, 15, 31, 64, 256, 32767];
  const negative = [7, 16, 63, 128, 1024, 65535];
  const residual = [1, 8, 17, 32, 127, 255, 1023, 32768, 65536, 65538];
  for (const [trailing, groups] of [[true, 3], [false, 17]]) {
    const shape = trailing ? [groups, terms] : [terms, groups];
    const receiver = trailing ? [groups, 1] : [1, groups];
    const size = groups * terms;
    const data = new Float32Array(size);
    for (const [offsets, value] of [[positive, high], [negative, -high], [residual, tiny]]) {
      for (const offset of offsets) for (let group = 0; group < groups; group++) {
        data[trailing ? group * terms + offset : offset * groups + group] = value;
      }
    }
    const expected = trailing ? Array(groups).fill(4 * tiny) : [...Array(16).fill(2 * tiny), 5 * tiny];
    await assertLongReceiving(session, device, dtype, shape, receiver, data, expected);
  }
  // Keep the middle dimension. The two profiles exercise full components
  // and block splitting within each component, with different scalar tails.
  for (const [outer, inner, expected] of [[17, 2049, 34 * tiny], [2, 32771, 4 * tiny]]) {
    const data = new Float32Array(2 * outer * inner);
    for (let base = 0; base < data.length; base += inner) {
      for (const [index, value] of [[0, high], [1, tiny], [4, -high], [inner - 1, tiny]]) data[base + index] = value;
    }
    await assertLongReceiving(session, device, dtype, [outer, 2, inner], [1, 2, 1], data, [expected, expected]);
  }
}

async function assertLongReceiving(session, device, dtype, shape, receiver, data, expected) {
  const subject = session.tensor(new Float32Array(expected.length), { shape: receiver, dtype, device, requiresGrad: true });
  const seed = session.tensor(data, { shape, dtype, device });
  const mask = session.tensor([true], { shape: [], dtype: "bool", device });
  const fallback = session.tensor(new Uint8Array(data.length), { shape, dtype: "bool", device });
  const result = session.where(mask, subject, fallback);
  const [grad] = session.grad(result, [subject], seed);
  try {
    const before = session.diagnostics();
    const observed = await grad.toArray();
    if (observed.length !== expected.length || !expected.every((value, i) => observed[i] === value)) {
      throw Error("Long receiving changed the PyTorch association");
    }
    if (device === "webgpu" && session.diagnostics().webgpu.kernelCalls - before.webgpu.kernelCalls !== 3) {
      throw Error("Long receiving did not use both GPU passes");
    }
  } finally { for (const tensor of [grad, result, fallback, mask, seed, subject]) tensor.close(); }
}

async function checkJavaScriptSelection(session, device, grid) {
  // Four broadcast rows force the projected shader into a grid on the bounded device.
  const columns = grid ? 275 : 3;
  const score = session.tensor([1], { shape: [], device });
  const limits = session.tensor([0, 2], { shape: [1, 2, 1], device });
  const mask = score.gt(limits);
  const choices = Float32Array.from({ length: columns }, (_, i) => 5 + i);
  const yes = session.tensor(choices, { shape: [1, 1, columns], device });
  const no = session.tensor([-0, NaN], { shape: [2, 1, 1], device });
  const selected = session.where(mask, yes, no);
  try {
    const before = session.diagnostics();
    const observed = await selected.toArray();
    const after = session.diagnostics();
    const expected = [...choices, ...new Float32Array(columns).fill(-0), ...choices, ...new Float32Array(columns).fill(NaN)];
    if (String(selected.shape) !== `2,2,${columns}` || !expected.every((value, i) => Object.is(value, observed[i]))) {
      throw Error("Three-way selection changed a selected value");
    }
    if (device === "webgpu" && (after.webgpu.uploadBytes - before.webgpu.uploadBytes !== 20 + choices.byteLength
      || after.webgpu.readbackBytes - before.webgpu.readbackBytes !== 4 * choices.byteLength
      || after.webgpu.kernelCalls - before.webgpu.kernelCalls !== 2)) throw Error("Unexpected selection transfers or dispatch");
  } finally {
    for (const tensor of [selected, mask, score, limits, yes, no]) tensor.close();
  }

  const condition = session.tensor([true, true, true, true], { dtype: "bool", device });
  const left = session.tensor([2], { device, requiresGrad: true });
  const right = session.tensor([3], { device, requiresGrad: true });
  const result = session.where(condition, left, right);
  condition.close();
  const seed = session.tensor([1e20, 1, -1e20, 1], { device });
  const [a, b] = session.grad(result, [left, right], seed);
  try {
    if ((await a.toArray())[0] !== (device === "webgpu" ? 2 : 0) || (await b.toArray())[0] !== 0) {
      throw Error("Selection gradients departed from the approved receiving arithmetic");
    }
  } finally {
    for (const tensor of [a, b, result, seed, left, right]) tensor.close();
  }

  // Above 17 workgroups on the real device's deliberately bounded grid.
  const width = grid ? 1093 : 5;
  const keep = session.tensor(Uint8Array.from({ length: width }, (_, i) => i % 2), { dtype: "bool", device });
  const options = { device, requiresGrad: true };
  const x = session.tensor(new Float32Array(width).fill(1), options);
  const y = session.tensor(new Float32Array(width).fill(2), options);
  const output = session.where(keep, x, y);
  const incoming = session.tensor(Float32Array.from({ length: width }, (_, i) => i % 2 ? -0 : NaN), { device });
  const [dx, dy] = session.grad(output, [x, y], incoming);
  try {
    const [values, leftGradient, rightGradient] = await Promise.all([output.toArray(), dx.toArray(), dy.toArray()]);
    for (let i = 0; i < width; i++) {
      const selectedLeft = i % 2 !== 0;
      if (values[i] !== (selectedLeft ? 1 : 2)
        || !Object.is(leftGradient[i], selectedLeft ? -0 : 0)
        || !Object.is(rightGradient[i], selectedLeft ? 0 : NaN)) throw Error("Selection failed to preserve the chosen branch and seed bits");
    }
  } finally {
    for (const tensor of [dx, dy, incoming, output, x, y, keep]) tensor.close();
  }

  const mask3 = session.tensor([true, false, true], { dtype: "bool", device });
  const int = session.tensor([2n ** 62n + 1n, -5n, -6n], { dtype: "int64", device });
  const small = session.tensor([-7], { dtype: "int32", shape: [], device });
  const exact = session.where(mask3, int, small);
  try {
    const data = await exact.toArray({ format: "typed" });
    if (exact.dtype !== "int64" || data[0] !== 2n ** 62n + 1n || data[1] !== -7n || data[2] !== -6n) {
      throw Error("Typed where lost exact int64 bits");
    }
  } finally {
    for (const tensor of [exact, mask3, int, small]) tensor.close();
  }
}

// Pinned single-thread PyTorch CPU on Apple Silicon. Both packed formats
// give d in the residual column and zero in each complete 16-column group.
export async function checkJavaScriptCompactMaskGradient(session, device, grid, dtype) {
  const high = compactMaskGradientHigh(dtype);
  const tiny = 2 ** -24, columns = grid ? 1101 : 17;
  const mask = session.tensor(Uint8Array.from({ length: 5 }, () => 1), { dtype: "bool", shape: [5, 1], device });
  const input = session.tensor(new Float32Array(columns), { dtype, shape: [1, columns], device, requiresGrad: true });
  const fallback = session.tensor([1], { dtype: "int32", shape: [], device });
  const output = session.where(mask, input, fallback);
  const seed = session.tensor(Float32Array.from({ length: 5 * columns },
    (_, index) => [high, tiny, 0, 0, -high][Math.floor(index / columns)]), { dtype, shape: [5, columns], device });
  const [grad] = session.grad(output, [input], seed);
  try {
    if (output.dtype !== dtype || grad.dtype !== dtype) throw Error("Selection lost its compact dtype");
    const actual = await grad.toArray();
    if (actual.length !== columns || !actual.every((value, i) => Object.is(value, i >= columns - columns % 16 ? tiny : 0))) {
      throw Error(`Invalid PyTorch gradient order for ${dtype}`);
    }
  } finally { for (const tensor of [grad, seed, output, fallback, input, mask]) tensor.close(); }

  const condition = session.tensor([true, false, false, true, true], { dtype: "bool", device });
  const x = session.tensor([1, 1, 1, 1, 1], { dtype, device, requiresGrad: true });
  const y = session.tensor([2, 2, 2, 2, 2], { dtype, device, requiresGrad: true });
  const selected = session.where(condition, x, y);
  const shared = session.where(condition, x, x);
  condition.close();
  const selectedSeed = session.tensor([-0, NaN, -Infinity, Infinity, 4], { dtype, device });
  const finite = session.tensor([1, 2, 3, 4, 5], { dtype, device });
  const [dx, dy] = session.grad(selected, [x, y], selectedSeed);
  const [combined] = session.grad(shared, [x], finite);
  try {
    const actual = await Promise.all([dx.toArray(), dy.toArray(), combined.toArray()]);
    const native = [[-0, 0, 0, Infinity, 4], [0, NaN, -Infinity, 0, 0], [1, 2, 3, 4, 5]];
    if (!native.every((gradient, i) => gradient.every((value, j) => Object.is(value, actual[i][j])))) {
      throw Error(`Invalid selected bits or shared branch gradient for ${dtype}`);
    }
  } finally { for (const tensor of [dx, dy, combined, selectedSeed, finite, shared, selected, x, y]) tensor.close(); }
}

export function pythonBooleanMaskSource(device, grid) {
  return `
import torch
from math import copysign, inf, isnan, nan
def check_boolean_mask():
    options = dict(device=${JSON.stringify(device)})
    values = torch.tensor([True, -0.0, 2**-1074, 2**2048, nan, inf],
                          dtype=torch.bool, **options).view(2, 3)
    assert values.dtype is torch.bool and not values.requires_grad
    assert values.tolist() == [[True, False, True], [True, True, True]]
    assert type(values.tolist()[0][0]) is bool
    scalar = torch.tensor(False, dtype=torch.bool, **options)
    assert scalar.tolist() is False
    scores = torch.tensor([[1.0], [4.0]], dtype=torch.float32, **options)
    thresholds = torch.tensor([0.0, 2.0, 5.0], dtype=torch.float32, **options)
    comparison = torch.gt(scores, thresholds)
    assert comparison.tolist() == [[True, False, False], [True, True, False]]
    selected_scores = torch.where(comparison, scores, torch.tensor(0.0, dtype=torch.float32, **options))
    assert selected_scores.tolist() == [[1.0, 0.0, 0.0], [4.0, 4.0, 0.0]]
    width = ${grid ? 4361 : 5}
    tiny = 2**-149
    x = torch.tensor([[nan, -0.0, tiny, -tiny, inf] + [0.0] * (width - 5)],
                     dtype=torch.float32, requires_grad=True, **options)
    y = torch.tensor([[0.0], [-2 * tiny]], dtype=torch.float32, **options)
    mask = torch.gt(x, y)
    assert mask.shape == (2, width) and mask.dtype is torch.bool and not mask.requires_grad
    row0 = [False, False, True, False, True] + [False] * (width - 5)
    row1 = [False, True, True, True, True] + [True] * (width - 5)
    for result in [mask, x.gt(y), x > y]:
        assert result.tolist() == [row0, row1]
    rank_zero = torch.tensor(3, dtype=torch.float32, **options)
    zero = torch.tensor(0, dtype=torch.float32, **options)
    assert torch.gt(rank_zero, zero).tolist() is True
    signed = torch.tensor([0, 1, 2], dtype=torch.int32, **options)
    assert torch.greater(signed, 2**32 + 1, out=None).tolist() == [False, False, True]
    assert signed.greater(2**32 + 1).tolist() == [False, False, True]
    assert (2**32 + 1 < signed).tolist() == [False, False, True]
    assert (2**32 + 1 > signed).tolist() == [True, False, False]
    try:
        torch.gt(0, signed)
    except TypeError:
        pass
    else:
        raise AssertionError("gt accepted a scalar as its first free-function argument")
    empty = torch.tensor([], dtype=torch.float32, **options).view(2, 0, 3)
    empty_mask = empty > rank_zero
    assert empty_mask.shape == (2, 0, 3) and empty_mask.tolist() == [[], []]
    selection = torch.where(empty_mask, empty, rank_zero)
    assert selection.shape == (2, 0, 3) and selection.tolist() == [[], []]
    assert torch.where(torch.gt(rank_zero, zero), rank_zero, zero).tolist() == 3.0
    threshold = torch.tensor([[[0.0], [2.0]]], dtype=torch.float32, **options)
    one = torch.tensor(1.0, dtype=torch.float32, **options)
    choices = list(range(5, ${grid ? 280 : 8}))
    yes = torch.tensor([[choices]], dtype=torch.float32, **options)
    no = torch.tensor([[[-0.0]], [[nan]]], dtype=torch.float32, **options)
    selected = torch.where(one > threshold, yes, no)
    assert selected.shape == (2, 2, len(choices))
    values = selected.tolist()
    assert values[0][0] == values[1][0] == choices
    assert all(value == 0.0 and copysign(1.0, value) < 0 for value in values[0][1])
    assert all(isnan(value) for value in values[1][1])
    a = torch.tensor([[1.0], [3.0]], dtype=torch.float32, requires_grad=True, **options)
    b = torch.tensor([[2.0, 0.0, 4.0]], dtype=torch.float32, requires_grad=True, **options)
    mask = a > b
    selected = torch.where(mask, a, b)
    del mask
    da, db = torch.autograd.grad(selected.sum(), (a, b))
    assert selected.tolist() == [[2.0, 1.0, 4.0], [3.0, 3.0, 4.0]]
    assert da.tolist() == [[1.0], [2.0]]
    assert db.tolist() == [[1.0, 0.0, 2.0]]
    try:
        torch.where(a, a, b)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Selection admitted a float condition")
    select = torch.tensor([True, False], dtype=torch.bool, **options)
    exact = torch.where(select, torch.tensor([2**62 + 1, -8], dtype=torch.int64, **options), 2**62 + 3)
    assert exact.dtype is torch.int64 and exact.tolist() == [2**62 + 1, 2**62 + 3]
    control = torch.where(select, True, 2**31)
    assert control.dtype is torch.int64 and control.tolist() == [1, 2**31]
    try:
        torch.where(select, torch.tensor([1, 2], dtype=torch.int32, **options), 2**31)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Selection admitted an out-of-range int32 scalar")
    try:
        torch.where(select, a, 1e40)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Selection admitted an out-of-range float32 scalar")
    rounded = torch.where(select, torch.tensor([0.0, 0.0], dtype=torch.float16, **options), 1.0 + 2.0**-11 + 2.0**-30)
    assert rounded.tolist() == [0.0, 1.0 + 2.0**-10]
    # This scalar overload uses the pinned order even though both materialized
    # branches are float32. The previously published tensor overload is above.
    tracked = torch.tensor(2.0, dtype=torch.float32, requires_grad=True, **options)
    mask = torch.tensor([True] * 4, dtype=torch.bool, **options)
    seed = torch.tensor([2.0**30, 1.0, -(2.0**30), 1.0], dtype=torch.float32, **options)
    assert torch.autograd.grad(torch.where(mask, tracked, 0.0), (tracked,), seed)[0].tolist() == 1.0
check_boolean_mask()
del check_boolean_mask
`;
}

const compactMaskGradientHighValues = Object.freeze({ float16: 65504, bfloat16: 512 });
export const compactMaskGradientDTypes = Object.freeze(Object.keys(compactMaskGradientHighValues));
export const longMaskGradient = "float16-long";

function compactMaskGradientHigh(dtype) {
  if (!Object.hasOwn(compactMaskGradientHighValues, dtype)) throw Error(`Invalid compact mask gradient dtype: ${dtype}`);
  return compactMaskGradientHighValues[dtype];
}

export function pythonCompactMaskGradientSource(device, dtype) {
  const high = compactMaskGradientHigh(dtype);
  return `
import torch
from math import copysign, inf, isnan, nan
def check_compact_mask_gradient():
    options = dict(device=${JSON.stringify(device)})
    dtype, high = torch.${dtype}, ${high}.0
    alternating = torch.tensor([True, False, False, True, True], dtype=torch.bool, **options)
    x = torch.tensor([1.0] * 5, dtype=dtype, requires_grad=True, **options)
    y = torch.tensor([2.0] * 5, dtype=dtype, requires_grad=True, **options)
    selected = torch.where(alternating, x, y)
    shared = torch.where(alternating, x, x)
    del alternating
    seed = torch.tensor([-0.0, nan, -inf, inf, 4.0], dtype=dtype, **options)
    dx, dy = torch.autograd.grad(selected, (x, y), seed)
    assert dx.tolist() == [0.0, 0.0, 0.0, inf, 4.0] and copysign(1.0, dx.tolist()[0]) < 0
    assert isnan(dy.tolist()[1]) and dy.tolist()[2:] == [-inf, 0.0, 0.0]
    finite = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=dtype, **options)
    assert torch.autograd.grad(shared, (x,), finite)[0].tolist() == finite.tolist()
    branch = torch.tensor([[[0.0] * 16], [[0.0] * 16]], dtype=dtype,
                          requires_grad=True, **options).view(1, 2, 1, 16)
    mask = torch.tensor([[[[True]]]] * 4, dtype=torch.bool, **options)
    row = [[value] * 16 for value in [high, 2.0**-24, 0.0, 0.0, -high, 0.0]]
    seed = torch.tensor([[row, row]] * 4, dtype=dtype, **options)
    # A second branch fixes the full output geometry before seed admission.
    fallback = torch.tensor([[row, row]], dtype=dtype, **options)
    selected = torch.where(mask, branch, fallback)
    gradient = torch.autograd.grad(selected, (branch,), seed)[0]
    assert gradient.dtype is dtype and gradient.tolist() == [[[[4 * 2.0**-24] * 16]] * 2]
check_compact_mask_gradient()
del check_compact_mask_gradient
`;
}
