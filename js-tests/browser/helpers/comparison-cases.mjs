const VALUES = {
  bool: [false, true, false],
  int32: [2, -1, 0],
  int64: [2n ** 53n + 1n, -(2n ** 53n), 0n],
  float16: [1, -0, NaN],
  bfloat16: [1, -0, NaN],
  float32: [1, 0, NaN],
};

function operand(session, device, [dtype, form], left) {
  const values = VALUES[dtype];
  if (form === "scalar") return session.tensor(values.slice(0, 1), { device, dtype, shape: [] });
  if (form === "empty") return session.tensor([], { device, dtype, shape: [0, 1] });
  const shape = form === "broadcast" ? (left ? [3, 1] : [1, 3]) : [3];
  return session.tensor(values, { device, dtype, shape });
}

async function assertComparison(mask, expected, label) {
  try {
    if (mask.dtype !== "bool" || mask.requiresGrad || String(mask.shape) !== String(expected.shape)) {
      throw Error(`Invalid comparison metadata ${label}`);
    }
    const result = await mask.toArray({ format: "typed" });
    const wanted = [expected.values].flat(Infinity).map(Number);
    if (!(result instanceof Uint8Array) || result.length !== wanted.length ||
      !wanted.every((value, index) => value === result[index])) throw Error(`Incorrect comparison values ${label}`);
  } finally { mask.close(); }
}

export async function checkJavaScriptComparison(session, device, reference) {
  let checked = 0;
  for (const { left, right, gt } of reference.pairs) {
    const a = operand(session, device, left, true), b = operand(session, device, right, false);
    try {
      await assertComparison(a.gt(b), gt, `${left} > ${right}`);
      checked++;
    }
    finally { a.close(); b.close(); }
  }
  for (const { target, first, words, gt, lt } of reference.integer_rounding) {
    const a = session.tensor(words.map(BigInt), { dtype: "int64", device });
    const b = session.tensor([Number(first)], { dtype: target, device });
    try {
      await assertComparison(a.gt(b), gt, `int64 to ${target}`);
      await assertComparison(b.gt(a), lt, `${target} to int64`);
      checked += 2;
    } finally { a.close(); b.close(); }
  }

  return checked;
}

export async function checkJavaScriptComparisonTail(session, device, grid) {
  const width = grid ? 4361 : 7;
  const midpoint = 2n ** 62n + 2n ** 38n;
  const source = Array.from({ length: width }, (_, index) => midpoint + BigInt(index % 3 - 1));
  const indices = session.tensor(source, { shape: [1, width], dtype: "int64", device });
  const thresholds = session.tensor([2 ** 62, Infinity], { shape: [2, 1], device, requiresGrad: true });
  const score = session.tensor([5], { shape: [], device, requiresGrad: true });
  const fallback = session.tensor([-7], { shape: [], device, requiresGrad: true });
  const mask = indices.gt(thresholds);
  const selected = session.where(mask, score, fallback);
  try {
    const before = session.diagnostics();
    const result = await selected.toArray();
    const after = session.diagnostics();
    if (result.length !== width * 2 || !result.every((value, index) => value === (index < width && index % 3 === 2 ? 5 : -7))) {
      throw Error("Mixed comparison lost its resident selection result");
    }
    if (device === "webgpu" && (after.webgpu.uploadBytes - before.webgpu.uploadBytes !== width * 8 + 16 ||
      after.webgpu.readbackBytes - before.webgpu.readbackBytes !== width * 8 ||
      after.webgpu.kernelCalls - before.webgpu.kernelCalls !== 2)) {
      throw Error("Mixed gt to where transferred an intermediate tensor");
    }
    const loss = selected.sum();
    const [yes, no] = session.grad(loss, [score, fallback]);
    loss.close();
    try {
      if ((await yes.toArray())[0] !== Math.floor(width / 3) ||
          (await no.toArray())[0] !== width * 2 - Math.floor(width / 3) || thresholds.grad !== null) {
        throw Error("Mixed gt to where changed branch or comparison gradients");
      }
    } finally { yes.close(); no.close(); }
  } finally { for (const tensor of [indices, thresholds, mask, score, fallback, selected]) tensor.close(); }
}

export function pythonComparisonSource(device, reference, { includeFixedTail = true, expectedChecks } = {}) {
  return `
import torch
from json import loads
from math import nan, inf
import operator

def check_comparisons():
    options = dict(device=${JSON.stringify(device)})
    reference = loads(${JSON.stringify(JSON.stringify(reference))})
    values = {
        'bool': [False, True, False], 'int32': [2, -1, 0], 'int64': [2**53 + 1, -(2**53), 0],
        'float16': [1., -0., nan], 'bfloat16': [1., -0., nan], 'float32': [1., 0., nan],
    }
    numbers = {
        'true': True, 'negative': -1, 'int32_wrap': 2**32 + 1, 'int64_inexact': 2**53 + 1,
        'int64_min': -(2**63), 'uint64_min': 2**63, 'uint64_max': 2**64 - 1,
        'negative_overflow': -(2**63) - 1, 'positive_overflow': 2**64,
        'wrapped_half': 1 - 2**-13, 'wrapped_bfloat': 1 - 2**-10,
        'negative_zero': -0., 'nan': nan, 'inf': inf, 'complex': 2 + 0j, 'string': '1',
    }
    checked = 0

    def value(dtype, form, left):
        data = values[dtype][0] if form == 'scalar' else [] if form == 'empty' else values[dtype]
        result = torch.tensor(data, dtype=getattr(torch, dtype), **options)
        if form == 'empty':
            return result.view(0, 1)
        if form == 'broadcast':
            return result.view(3, 1) if left else result.view(1, 3)
        return result

    def check(expected, compare, *args):
        nonlocal checked
        try:
            actual = compare(*args)
        except (TypeError, RuntimeError, OverflowError, ValueError, NotImplementedError) as error:
            assert type(error).__name__ == expected.get('error'), (args, expected, type(error).__name__)
        else:
            assert 'error' not in expected, (args, expected)
            assert actual.dtype is torch.bool and not actual.requires_grad
            assert list(actual.shape) == expected['shape']
            assert actual.tolist() == expected['values'], (args, expected, actual.tolist())
        checked += 1

    for row in reference['pairs']:
        a = value(*row['left'], True)
        b = value(*row['right'], False)
        check(row['gt'], torch.gt, a, b)
    for row in reference['scalars']:
        tensor = value(*row['tensor'], True)
        scalar = numbers[row['number']]
        check(row['free'], torch.gt, tensor, scalar)
        check(row['reverse_gt'], operator.gt, scalar, tensor)
    for row in reference['integer_rounding']:
        a = torch.tensor([int(word) for word in row['words']], dtype=torch.int64, **options)
        b = torch.tensor([int(row['first'])], dtype=getattr(torch, row['target']), **options)
        check(row['gt'], torch.gt, a, b)
        check(row['lt'], torch.gt, b, a)
${expectedChecks === undefined ? "" : `    assert checked == ${JSON.stringify(expectedChecks)}, checked\n`}
${includeFixedTail ? pythonFixedComparisons : ""}

check_comparisons()
del check_comparisons
`;
}

const pythonFixedComparisons = `
    class Integer(int):
        def __int__(self):
            raise AssertionError('int override ran')
        def __index__(self):
            raise AssertionError('index override ran')

    class Floating(float):
        def __float__(self):
            raise AssertionError('float override ran')

    class Fallback:
        def __lt__(self, tensor):
            return 'fallback'

    signed = torch.tensor([0, 1, 2], dtype=torch.int32, **options)
    assert (signed > Integer(2**32 + 1)).tolist() == [False, False, True]
    assert (signed > Floating(.5)).tolist() == [False, True, True]
    assert (signed > Fallback()) == 'fallback'
    for dtype, gap, expected in [(torch.float16, 10, False), (torch.bfloat16, 7, True)]:
        near = 1 + 2**-(gap + 1) + 2**-30
        upper = torch.tensor([1 + 2**-gap], dtype=dtype, **options)
        rounded = torch.tensor(near, dtype=torch.float32, **options)
        assert upper.gt(near).tolist() == [expected]
        assert upper.gt(rounded).tolist() == [True]
`;

export const wrappedComparison = Object.freeze({
  setup: `
from torch import tensor, int64
comparison_input = tensor([2**53, 2**53+1, 2**53+2], dtype=int64, device="webgpu")
assert comparison_input.tolist() == [2**53, 2**53+1, 2**53+2]
`,
  observe: `
assert (comparison_input > 2**53+1).tolist() == [False, False, True]
del comparison_input
`,
});
