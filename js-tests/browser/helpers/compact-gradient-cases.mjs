function check(condition, message) { if (!condition) throw new Error(message); }

async function values(handle, dtype, expected) {
  check(handle.dtype === dtype, `Expected ${dtype}, got ${handle.dtype}`);
  const actual = await handle.toArray();
  check(actual.length === expected.length && actual.every((value, i) => Object.is(value, expected[i])),
    `Expected [${expected}], got [${actual}]`);
}

/** Fixed PyTorch 2.14 CPU witnesses from the approved #563 contract. */
export async function checkCompactGradients(session, device, versionOf) {
  for (const [dtype, high] of [["float16", 4096], ["bfloat16", 512]]) {
    const owned = new Set();
    function own(handle) { owned.add(handle); return handle; }
    const tensor = (data, shape, requiresGrad = false, type = dtype) =>
      own(session.tensor(data, { shape, requiresGrad, dtype: type, device }));
    try {
      const leaf = tensor([1], [], true);
      const view = own(leaf.view([1]));
      const branch = own(view.add(view));
      const [implicit] = session.grad(branch, [leaf]);
      await values(own(implicit), dtype, [2]);
      check(leaf.grad === null, "Functional gradients changed a leaf slot");
      const odd = tensor([1, 2, 3], [3], true);
      const oddView = own(odd.view([1, 3]));
      const seed = tensor([1.25, 2.5, 3.75], [1, 3], false, "float32");
      const before = device === "webgpu" ? session.diagnostics().webgpu : undefined;
      await values(own(session.grad(oddView, [odd], seed)[0]), dtype, [1.25, 2.5, 3.75]);
      if (before !== undefined) {
        const after = session.diagnostics().webgpu;
        check(after.uploadBytes - before.uploadBytes === 12 && after.readbackBytes - before.readbackBytes === 6,
          "A resident cast read back or uploaded an intermediate");
        check(after.kernelCalls - before.kernelCalls === 1, "A resident seed conversion requires one dispatch");
      }
      for (const [seedType, data] of [["bool", new Uint8Array([0, 1, 1])], ["int32", new Int32Array([0, 1, 1])],
        ["int64", new BigInt64Array([0n, 1n, 1n])], [dtype === "float16" ? "bfloat16" : "float16", [0, 1, 1]]]) {
        const explicit = tensor(data, [1, 3], false, seedType);
        await values(own(session.grad(oddView, [odd], explicit)[0]), dtype, [0, 1, 1]);
      }
      const exactSeed = tensor([5, 6, 7], [1, 3]);
      const calls = device === "webgpu" ? session.diagnostics().webgpu.kernelCalls : session.diagnostics().kernelCalls;
      await values(own(session.grad(oddView, [odd], exactSeed)[0]), dtype, [5, 6, 7]);
      const finalCalls = device === "webgpu" ? session.diagnostics().webgpu.kernelCalls : session.diagnostics().kernelCalls;
      check(finalCalls === calls, "A same-dtype view gradient dispatched a kernel");
      const ranked = tensor([0, 0, 0], [1, 3]);
      const scalar = tensor([0], [], true);
      for (const receiver of [odd, scalar]) {
        let unsupported = false;
        try { own(receiver.add(ranked)); }
        catch (error) { unsupported = error.code === "UNSUPPORTED_GRADIENT"; }
        check(unsupported, "Compact gradient reduction needs its own qualified numerical rule");
      }
      const output = own(odd.add(tensor([0], [])));
      const addSeed = tensor([1, 2, 3], [3]);
      output.backward(addSeed);
      const addGradient = own(odd.grad);
      check(versionOf(addGradient) === 1, "Exact addition with a caller seed must clone on acquisition");
      output.backward(addSeed);
      check(odd.grad === addGradient && versionOf(addGradient) === 2, "Addition lost its gradient identity or version");
      await values(addGradient, dtype, [2, 4, 6]);
      await values(addSeed, dtype, [1, 2, 3]);
      check(versionOf(addSeed) === 0, "Addition must preserve the caller's seed version");

      const implicitLeaf = tensor([2], [], true);
      implicitLeaf.backward();
      const implicitGradient = own(implicitLeaf.grad);
      check(versionOf(implicitGradient) === 1, "Implicit backward must clone a direct leaf seed");
      await values(implicitGradient, dtype, [1]);

      const direct = tensor([2], [], true);
      const wideSeed = tensor([3], [], false, "float32");
      direct.backward(wideSeed);
      const directGradient = own(direct.grad);
      check(versionOf(directGradient) === 1, "Direct backward must clone a converted explicit seed");
      direct.backward(wideSeed);
      check(versionOf(directGradient) === 2, "Direct converted gradient did not advance its version");
      await values(directGradient, dtype, [6]);
      const viewed = tensor([2], [1], true);
      const trueView = own(viewed.view([]));
      trueView.backward(wideSeed);
      const viewedGradient = own(viewed.grad);
      check(versionOf(viewedGradient) === 0, "A true view must share the converted backing");
      await values(viewedGradient, dtype, [3]);
      await values(wideSeed, "float32", [3]);

      const retained = own(leaf.view([1]));
      const retainSeed = tensor([4], [1]);
      retained.backward(retainSeed, { inputs: [retained] });
      const old = own(retained.grad);
      const replacementSeed = tensor([2], [1]);
      await values(own(session.grad(retained, [retained], replacementSeed)[0]), dtype, [2]);
      check(retained.grad !== old, "A retained nonleaf must replace its slot");
      await values(own(retained.grad), dtype, [6]);
      await values(old, dtype, [4]);

      const slot = tensor([2], [], true);
      slot.backward(tensor([high], []));
      const gradient = own(slot.grad);
      slot.backward(tensor([1], []));
      slot.backward(tensor([-high], []));
      check(gradient === slot.grad, "Compact gradient slot lost identity");
      await values(gradient, dtype, [0]);
      slot.grad = null;
      await values(gradient, dtype, [0]);
      check(slot.grad === null, "Clearing a compact slot left a gradient");
    } finally { for (const handle of owned) handle.close(); }
  }
  return 2;
}

export function pythonCompactGradientChecks(device) {
  return `
def check_compact_gradient(dtype, high):
    p = torch.tensor([2], dtype=dtype, device='${device}', requires_grad=True)
    view = p.view(1, 1)
    for seed_dtype in (torch.float32, torch.int64, torch.bool):
        seed = torch.tensor([[1]], dtype=seed_dtype, device='${device}')
        grad, = torch.autograd.grad(view + view, p, seed)
        assert grad.dtype == dtype and grad.tolist() == [2]
        assert p.grad is None
    bias = torch.tensor(0, dtype=dtype, device='${device}')
    weights = torch.tensor([high], dtype=dtype, device='${device}')
    grad, = torch.autograd.grad(p + bias, p, weights)
    assert grad.dtype == dtype and grad.tolist() == [high]
    p.backward(torch.tensor([high], dtype=dtype, device='${device}'))
    first = p.grad
    for term in (1, -high):
        p.backward(torch.tensor([term], dtype=dtype, device='${device}'))
    assert p.grad is first and first.tolist() == [0]
    p.grad = None
    assert p.grad is None and first.tolist() == [0]

check_compact_gradient(torch.float16, 4096)
check_compact_gradient(torch.bfloat16, 512)
  `;
}
