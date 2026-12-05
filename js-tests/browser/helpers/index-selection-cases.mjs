export async function checkJavaScriptIndexSelection(session, device) {
  const options = { device };
  await checkIndexSelectionGradient(session, options);
  await checkPackedIndexSelection(session, device);
  const cells = Float32Array.from({ length: 1204 }, (_, index) => index);
  const data = session.tensor(cells, { ...options, shape: [602, 2] });
  const index = session.tensor(Int32Array.from({ length: 602 }, (_, index) => 601 - index), { ...options, dtype: "int32" });
  const selected = data.indexSelect(0, index);
  const observed = await selected.toArray();
  if (String(selected.shape) !== "602,2" || observed.length !== 1204) throw Error("Unexpected index selection shape");
  for (let pos = 0; pos < observed.length; pos++) {
    if (observed[pos] !== 2 * (601 - Math.floor(pos / 2)) + pos % 2) throw Error("Index selection order changed");
  }
  const scores = session.tensor([1, 10, 4], options);
  const signed = session.tensor([-(2n ** 63n), 2n ** 53n + 1n, 2n ** 63n - 1n], { ...options, dtype: "int64" });
  const argmax = scores.argmax();
  const picked = signed.indexSelect(0, argmax);
  const before = session.diagnostics();
  const result = await picked.toArray({ format: "typed" });
  const after = session.diagnostics();
  if (!(result instanceof BigInt64Array) || result[0] !== 2n ** 53n + 1n) throw Error("The signed value was rounded");
  if (device === "webgpu" && (after.webgpu.uploadBytes - before.webgpu.uploadBytes !== 36
    || after.webgpu.readbackBytes - before.webgpu.readbackBytes !== 8
    || after.webgpu.kernelCalls - before.webgpu.kernelCalls !== 2)) throw Error("Unexpected tensor traffic for argmax and selection");
  const rankZeroIndex = session.tensor([1], { ...options, dtype: "int32", shape: [] });
  const signedWithInt32 = signed.indexSelect(0, rankZeroIndex);
  const narrow = session.tensor([0, -2147483648], { ...options, dtype: "int32" });
  const narrowWithInt64 = narrow.indexSelect(0, argmax);
  const floatWithInt64 = data.indexSelect(0, argmax);
  if ((await signedWithInt32.toArray({ format: "typed" }))[0] !== 2n ** 53n + 1n ||
    (await narrowWithInt64.toArray({ format: "typed" }))[0] !== -2147483648 ||
    String(await floatWithInt64.toArray()) !== "2,3") {
    throw Error("Selection changed the stored signed representation");
  }
  const empty = session.tensor([], { ...options, shape: [0, 2 ** 32 + 2], dtype: "int64" });
  const fits = session.tensor([4294967297n], { ...options, dtype: "int64" });
  const invalid = session.tensor([4294967298n], { ...options, dtype: "int64" });
  const fitsResult = empty.indexSelect(1, fits), invalidResult = empty.indexSelect(1, invalid);
  if (String(fitsResult.shape) !== "0,1" || (await fitsResult.toArray({ format: "typed" })).length !== 0) {
    throw Error("Valid wide axis with empty output was rejected");
  }
  await requireBoundsError(invalidResult.toArray({ format: "typed" }));
  const bad = session.tensor([0n, 4294967297n], { ...options, dtype: "int64" });
  const neverValid = data.indexSelect(0, bad);
  const small = data.view([2, 602]);
  const anotherBad = small.indexSelect(1, bad);
  const dependent = neverValid.add(anotherBad);
  const failure = await requireBoundsError(dependent.toArray());
  if (failure.details.reason !== "index") throw Error("The failed selection lost its original error category");
  if ((await selected.toArray())[0] !== 1202) throw Error("Failed selection changed an independent result");
  const destination = session.tensor([4, 5, 6, 7], { ...options, shape: [2, 2] });
  const alias = destination.view([4]);
  destination.copy_(neverValid);
  await requireBoundsError(alias.toArray());
  if ((await data.toArray())[9] !== 9) throw Error("Failed copy modified its source");
  for (const tensor of [alias, destination, dependent, anotherBad, small, neverValid, bad, fitsResult, invalidResult, fits, invalid, empty,
    floatWithInt64, narrowWithInt64, narrow, signedWithInt32, rankZeroIndex, picked, argmax, signed, scores, selected, index, data]) tensor.close();
}

async function checkPackedIndexSelection(session, device) {
  const mask = session.tensor([true, false, false, false, true, true], { shape: [2, 3], dtype: "bool", device });
  const rows = session.tensor([1, 0, 1], { dtype: "int32", device });
  const selectedMask = mask.indexSelect(0, rows);
  try {
    const actual = await selectedMask.toArray({ format: "typed" });
    if (selectedMask.dtype !== "bool" || String(actual) !== "0,1,1,1,0,0,0,1,1") throw Error("Packed boolean lanes changed");
  } finally { for (const tensor of [selectedMask, rows, mask]) tensor.close(); }

  const empty = session.tensor([], { shape: [0, 2 ** 32 + 2], dtype: "bool", device });
  const invalid = session.tensor([0n, 1n, 2n, 3n, 4294967298n], { dtype: "int64", device });
  const rejected = empty.indexSelect(1, invalid);
  try { await requireBoundsError(rejected.toArray({ format: "typed" })); }
  finally { for (const tensor of [rejected, invalid, empty]) tensor.close(); }

  for (const [dtype, high, tiny] of [["float16", 2048, 2 ** -24], ["bfloat16", 256, 2 ** -133]]) {
    const values = session.tensor([-0, NaN, tiny, Infinity, -Infinity, 2], { dtype, shape: [2, 3], device, requiresGrad: true });
    const wide = session.tensor([0n, 0n, 0n], { dtype: "int64", device });
    const narrow = session.tensor([0, 0, 0], { dtype: "int32", device });
    const selected = values.indexSelect(-2, narrow);
    const other = values.indexSelect(0, wide);
    narrow.close();
    wide.close();
    const seed = session.tensor([high, high, -0, 1, 1, -0, -high, -high, -0], { dtype, shape: [3, 3], device });
    const [dx] = session.grad(other, [values], seed);
    const [dy] = session.grad(selected, [values], seed);
    try {
      const observed = await selected.toArray();
      const expected = [-0, NaN, tiny, -0, NaN, tiny, -0, NaN, tiny];
      if (selected.dtype !== dtype || !expected.every((value, i) => Object.is(value, observed[i]))) {
        throw Error(`Selection changed values in an odd ${dtype} slice`);
      }
      const [a, b] = [await dx.toArray(), await dy.toArray()];
      if (dx.dtype !== dtype || dy.dtype !== dtype || ![1, 1, 0, 0, 0, 0].every((value, i) => Object.is(value, a[i]))
        || b.some(value => !Object.is(value, 0))) throw Error(`Incorrect ${dtype} rounding for repeated indices`);
    } finally { for (const tensor of [dx, dy, seed, selected, other, values]) tensor.close(); }
  }
}

async function checkIndexSelectionGradient(session, options) {
  const count = 1117, width = 17;
  const source = session.tensor(new Float32Array(2 * width * 2), { ...options, shape: [2, width, 2], requiresGrad: true });
  const seed = new Float32Array(4 * count);
  const positions = Int32Array.from({ length: count }, (_, i) => (count - i) % (width - 1));
  const indices = session.tensor(positions, { ...options, dtype: "int32" });
  const selected = source.indexSelect(-2, indices);
  indices.close();
  const expected = new Float32Array(2 * width * 2);
  for (let block = 0; block < 2; block++) {
    for (let i = 0; i < count; i++) {
      for (let lane = 0; lane < 2; lane++) {
        const offset = (block * count + i) * 2 + lane;
        const dst = (block * width + positions[i]) * 2 + lane;
        seed[offset] = [1e20, 1, -1e20, 1, -0][(Math.floor(i / (width - 1)) + lane) % 5];
        expected[dst] = Math.fround(expected[dst] + seed[offset]);
      }
    }
  }
  const seedTensor = session.tensor(seed, { ...options, shape: [2, count, 2] });
  const before = session.diagnostics().webgpu;
  const [gradient] = session.grad(selected, [source], seedTensor);
  const result = await gradient.toArray();
  if (result.some((value, i) => !Object.is(value, expected[i]))) throw Error("Index gradient order or geometry differs");
  if (options.device === "webgpu") {
    const after = session.diagnostics().webgpu;
    if (after.uploadBytes - before.uploadBytes !== seed.byteLength + positions.byteLength
      || after.readbackBytes - before.readbackBytes !== expected.byteLength
      || after.kernelCalls - before.kernelCalls !== 13) throw Error("Unexpected index gradient transfer or forward dispatch");
  }
  const emptyIndex = session.tensor([], { ...options, dtype: "int32" });
  const empty = source.indexSelect(1, emptyIndex);
  const emptySeed = session.tensor([], { ...options, shape: [2, 0, 2] });
  const [zeros] = session.grad(empty, [source], emptySeed);
  if ((await zeros.toArray()).some(value => !Object.is(value, 0))) throw Error("Empty indices failed to clear the gradient");
  const invalidIndex = session.tensor([1n, -1n, 4294967297n], { ...options, dtype: "int64" });
  const invalid = source.indexSelect(1, invalidIndex);
  const invalidSeed = session.tensor(new Float32Array(12), { ...options, shape: [2, 3, 2] });
  const [rejected] = session.grad(invalid, [source], invalidSeed);
  if ((await requireBoundsError(rejected.toArray())).details.reason !== "runtime") {
    throw Error("Index gradient failure lost its source exception category");
  }
  if ((await gradient.toArray()).some((value, i) => !Object.is(value, expected[i]))) throw Error("Failed gradient changed a resident result");

  const scores = session.tensor([1, 2, 9], options);
  const formerMaximum = scores.argmax();
  const values = session.tensor([10, 20, 30], { ...options, requiresGrad: true });
  const first = values.indexSelect(0, formerMaximum);
  const newScores = session.tensor([9, 2, 1], options);
  scores.copy_(newScores);
  const latestMaximum = scores.argmax();
  const second = values.indexSelect(0, latestMaximum);
  const thirdIndices = session.tensor([2, 1, 1], { ...options, dtype: "int32" });
  const third = values.indexSelect(0, thirdIndices);
  const pair = first.add(second);
  const pairTotal = pair.sum(), thirdTotal = third.sum();
  const combined = pairTotal.add(thirdTotal);
  const [collected] = session.grad(combined, [values]);
  if (String(await collected.toArray()) !== "1,2,2") throw Error("Captured indices or shared gradient scratch differ");
  for (const tensor of [collected, combined, thirdTotal, pairTotal, pair, third, thirdIndices, second, latestMaximum, newScores, first, values, formerMaximum, scores]) tensor.close();
  for (const tensor of [rejected, invalidSeed, invalid, invalidIndex, zeros, emptySeed, empty, emptyIndex, gradient, seedTensor, selected, source]) tensor.close();
}

async function requireBoundsError(observation) {
  try { await observation; }
  catch (error) {
    if (error.code === "INDEX_OUT_OF_BOUNDS") return error;
    throw error;
  }
  throw Error("Invalid index payload was accepted");
}

export function pythonIndexSelectionSource(device) {
  return `
import torch

def check_index_selection():
    from math import copysign

    options = dict(device=${JSON.stringify(device)})
    data = torch.tensor([[10.0, -0.0], [20.0, 42.0]], dtype=torch.float32, **options)
    idx = torch.tensor([1, 0, 1], dtype=torch.int32, **options)
    chosen = torch.index_select(data, -2, idx, out=None)
    assert chosen.shape == (3, 2) and chosen.dtype is torch.float32
    assert chosen.tolist() == [[20.0, 42.0], [10.0, -0.0], [20.0, 42.0]]
    for axis_dtype in [torch.int32, torch.int64]:
        axis = torch.tensor([0, 1], dtype=axis_dtype, **options).argmax().index_select(0, torch.tensor(0, dtype=torch.int32, **options))
        assert data.index_select(axis, torch.tensor([1], dtype=torch.int32, **options)).tolist() == [[-0.0], [42.0]]
        assert torch.index_select(data, torch.tensor(-2, dtype=axis_dtype, **options), idx).tolist() == chosen.tolist()
    for bad_axis, exception in [
        (torch.tensor([0], dtype=torch.int64, **options), TypeError),
        (torch.tensor(False, dtype=torch.bool, **options), TypeError),
        (torch.tensor(0.0, dtype=torch.float16, **options), TypeError),
        (torch.tensor(2**62, dtype=torch.int64, **options), IndexError),
    ]:
        try:
            data.index_select(bad_axis, idx)
        except exception:
            pass
        else:
            raise AssertionError("Invalid scalar axis was accepted")
    for dtype, high in [(torch.float16, 2048.0), (torch.bfloat16, 256.0)]:
        compact = torch.tensor([[0.0] * 3] * 2, dtype=dtype, requires_grad=True, **options)
        seed = torch.tensor([[high] * 3, [1.0] * 3, [-high] * 3], dtype=dtype, **options)
        for index_dtype, expected in [(torch.int32, 0.0), (torch.int64, 1.0)]:
            duplicate = torch.tensor([0, 0, 0], dtype=index_dtype, **options)
            reduced = torch.autograd.grad(compact.index_select(0, duplicate), compact, seed)[0]
            assert reduced.dtype is dtype and reduced.tolist() == [[expected] * 3, [0.0] * 3]
    exact = torch.tensor([-2**63, 2**53 + 1, 2**63 - 1], dtype=torch.long, **options)
    scores = torch.tensor([1.0, 9.0, 2.0], dtype=torch.float32, **options)
    assert exact.index_select(0, scores.argmax()).tolist() == [2**53 + 1]
    scalar = torch.tensor(6, dtype=torch.int32, **options)
    zero = torch.tensor(0, dtype=torch.int32, **options)
    assert scalar.index_select(-1, zero).tolist() == 6
    two = torch.tensor(2, dtype=torch.int32, **options)
    assert exact.index_select(0, two).tolist() == [2**63 - 1]
    narrowed = torch.tensor([7, -2**31], dtype=torch.int32, **options)
    assert narrowed.index_select(0, scores.argmax()).tolist() == [-2**31]
    wide = torch.tensor([], dtype=torch.int64, **options).view(0, 2**32 + 2)
    good = torch.tensor([2**32 + 1], dtype=torch.int64, **options)
    bad = torch.tensor([2**32 + 2], dtype=torch.int64, **options)
    assert wide.index_select(1, good).shape == (0, 1)
    assert wide.index_select(1, good).tolist() == []
    one = torch.tensor([1], dtype=torch.int64, **options)
    for output, expected in [
        (wide.index_select(1, bad), RuntimeError),
        (data.index_select(1, bad), RuntimeError),
        (data.index_select(0, bad), IndexError),
        (exact.index_select(0, bad), IndexError),
        (scalar.index_select(0, one), IndexError),
    ]:
        assert not output.requires_grad
        try:
            output.tolist()
        except expected:
            pass
        else:
            raise AssertionError("Invalid device index did not raise the pinned exception category")
    tracked = torch.tensor([4.0, 3.0], dtype=torch.float32, requires_grad=True, **options)
    repeated = torch.tensor([1, 0, 1, 1, 1], dtype=torch.long, **options)
    picked = torch.index_select(tracked, 0, repeated)
    assert picked.requires_grad
    with torch.no_grad():
        tracked.copy_(torch.tensor([5.0, 6.0], dtype=torch.float32, **options))
        assert not tracked.index_select(0, one).requires_grad
    seed = torch.tensor([1e20, 5.0, 1.0, -1e20, 1.0], dtype=torch.float32, **options)
    assert torch.autograd.grad(picked, (tracked,), seed)[0].tolist() == [5.0, 1.0]
    tracked.index_select(0, scores.argmax()).sum().backward()
    assert tracked.grad.tolist() == [0.0, 1.0]
    scalar_source = torch.tensor(5.0, dtype=torch.float32, requires_grad=True, **options)
    negative_zero = torch.tensor(-0.0, dtype=torch.float32, **options)
    scalar_grad = torch.autograd.grad(scalar_source.index_select(-1, zero), (scalar_source,), negative_zero)[0]
    assert scalar_grad.shape == () and scalar_grad.tolist() == 0.0 and copysign(1, scalar_grad.tolist()) == 1

    wide_tracked = torch.tensor([], dtype=torch.float32, requires_grad=True, **options).view(0, 2**32 + 2)
    empty_seed = torch.tensor([], dtype=torch.float32, **options).view(0, 1)
    valid = torch.autograd.grad(wide_tracked.index_select(1, good), (wide_tracked,), empty_seed)[0]
    assert valid.shape == (0, 2**32 + 2) and valid.tolist() == []
    invalid = torch.autograd.grad(wide_tracked.index_select(1, bad), (wide_tracked,), empty_seed)[0]
    try:
        invalid.tolist()
    except RuntimeError:
        pass
    else:
        raise AssertionError("The VJP skipped bounds validation on an empty source")
    assert data.tolist() == [[10.0, -0.0], [20.0, 42.0]]
check_index_selection()
del check_index_selection
`;
}

export function pythonBadSelectionCopySource(device) {
  return `
def fail_index_selection_copy():
    import torch
    options = dict(dtype=torch.float32, device=${JSON.stringify(device)})
    dest = torch.tensor([0.0, 0.0], **options)
    source = torch.tensor([5.0, 6.0], **options)
    bad = torch.tensor([0, 2**32 + 1], dtype=torch.long, device=options["device"])
    dest.copy_(source.index_select(0, bad))
fail_index_selection_copy()
del fail_index_selection_copy
`;
}
