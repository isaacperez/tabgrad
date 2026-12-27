import assert from "node:assert/strict";
import { after, before, mock, test } from "node:test";
import { readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { loadPyodide } from "pyodide";
import { RuntimeSession, Tensor } from "../../../dist/index.js";
import { PythonRuntimeBridge } from "../../../dist/frontends/python/python-runtime-bridge.js";
import { WebAssemblyCpuBackend } from "../../../dist/backends/cpu/cpu-backend.js";
import { selectCpuProfile } from "../../browser/helpers/cpu-profile.mjs";
import { getTestExecutionFailureContext } from "../../../dist/testing.js";
import { assertSumFixture } from "../../fixtures/sum-oracle.mjs";
import { float32FromBits } from "../../fixtures/sum-oracle.mjs";
import { pythonGradientProgressChecks } from "../../browser/helpers/gradient-progress-cases.mjs";
import { pythonBackwardChecks } from "../../browser/helpers/backward-cases.mjs";
import { pythonBackwardLifetimeChecks } from "../../browser/helpers/backward-lifetime.mjs";
import { pythonMatrixChecks, pythonMatrixNumericalChecks } from "../../browser/helpers/python-matrix-cases.mjs";
import { pythonViewMetadataChecks, pythonViewBoundaryChecks } from "../../browser/helpers/python-view-cases.mjs";

import { pythonSumGradientAliasChecks, pythonGradientProvenanceChecks, pythonSharedGradientIdentityChecks, pythonFunctionalIdentityChecks } from "../../browser/helpers/functional-gradient-cases.mjs";

let interpreterPromise;

before(() => {
  mock.method(globalThis, "fetch", async (url) => {
    try {
      return new Response(await readFile(url));
    } catch {
      return new Response(null, { status: 404 });
    }
  });
});
after(() => mock.restoreAll());

function getInterpreter() {
  interpreterPromise ??= loadPyodide();
  return interpreterPromise;
}

// Explicit collections remain available to isolate a case. Automatic collection
// would let an exception cycle disappear before the weak reference is checked.
async function runWithoutAutomaticGc(interpreter, binding, source) {
  const enabled = interpreter.runPython("__import__('gc').isenabled()");
  interpreter.runPython("__import__('gc').disable()");
  try {
    await binding.runPythonAsync(source);
  } finally {
    if (enabled) interpreter.runPython("__import__('gc').enable()");
  }
}

for (const variant of ["scalar", "simd128"]) {
  test(`local Python diagnostics observe CPU work without demanding pending values (${variant})`, { timeout: 20_000 }, async () => {
    const { attachPython } = await import("../../../dist/python.js");
    const interpreter = await getInterpreter();
    const validate = WebAssembly.validate;
    selectCpuProfile(variant);
    let binding;
    try {
      binding = await attachPython(interpreter);
      const initial = binding.diagnostics();
      assert.equal(initial.backendLoads, 0);
      assert.equal(initial.kernelCalls, 0);
      assert.equal(initial.wasmMemoryBytes, 0);
      assert.equal(initial.webgpu, null);
      await binding.runPythonAsync(`
import torch
observed_x = torch.tensor([1, 2, 3], dtype=torch.float32)
observed_y = observed_x + observed_x
observed_unused = observed_x * observed_x
`);
      const pending = binding.diagnostics();
      assert.equal(pending.selectedVariant, variant);
      assert.equal(pending.backendLoads, 1);
      assert.equal(pending.kernelCalls, 0);
      assert.equal(pending.hostToWasmCopies, 0);
      assert.equal(pending.liveAllocationBytes, 0);
      assert.ok(pending.wasmMemoryBytes > 0);
      for (let read = 0; read < 32; read++) assert.deepEqual(binding.diagnostics(), pending);
      await binding.runPythonAsync("assert observed_y.sum().tolist() == 12");
      const completed = binding.diagnostics();
      assert.equal(completed.kernelCalls, 2);
      assert.equal(completed.hostToWasmCopies, 1);
      assert.equal(completed.hostToWasmBytes, 12);
      assert.equal(completed.wasmToHostCopies, 1);
      assert.equal(completed.wasmToHostBytes, 4);
      assert.equal(completed.highWaterAllocationBytes, 28);
      assert(Object.isFrozen(completed));
      assert(Object.isFrozen(completed.timings));
      const next = binding.diagnostics();
      assert.notEqual(next, completed);
      assert.notEqual(next.timings, completed.timings);
      assert.throws(() => { completed.kernelCalls = 0; }, TypeError);
      assert.throws(() => { completed.timings.compilationMilliseconds = -1; }, TypeError);
      assert.equal(initial.kernelCalls, 0);
      assert.equal(pending.highWaterAllocationBytes, 0);
      assert.deepEqual(next, completed);
      await binding.close();
      const closed = binding.diagnostics();
      assert.equal(closed.liveAllocationBytes, 0);
      assert.equal(closed.highWaterAllocationBytes, 0);
      assert.equal(closed.wasmMemoryBytes, 0);
      assert.equal(closed.kernelCalls, completed.kernelCalls);
      assert.equal(completed.highWaterAllocationBytes, 28);
    } finally {
      await binding?.close();
      WebAssembly.validate = validate;
      interpreter.runPython("[globals().pop(name, None) for name in ('torch', 'observed_x', 'observed_y', 'observed_unused')]; None");
    }
    const fresh = await attachPython(interpreter);
    try { assert.equal(fresh.diagnostics().backendLoads, 0); }
    finally { await fresh.close(); }
  });
}

test("local Python diagnostics propagate a real scheduled cycle retirement failure", { timeout: 20_000 }, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  const session = interpreter.runPython("__import__('torch')._runtime_session");
  const fault = new Error("controlled local diagnostics retirement");
  const release = WebAssemblyCpuBackend.prototype.release;
  let releases = 0;
  try {
    const left = session.tensor([2]);
    const right = session.tensor([3]);
    const result = left.add(right);
    assert.deepEqual([...await result.toArray()], [5]);
    left.close(); right.close();
    const view = result.view([1]);
    result.grad = view;
    const replacement = context.mock.method(WebAssemblyCpuBackend.prototype, "release", function (allocation) {
      release.call(this, allocation);
      releases += 1;
      if (releases === 1) throw fault;
    });
    try {
      view.close(); result.close();
      assert.equal(releases, 0, "the view cycle keeps the actual backing until collection");
      assert.throws(() => binding.diagnostics(), error => error === fault);
      assert.equal(releases, 1, "the explicit reader performed the failing retirement");
    } finally { replacement.mock.restore(); }
    assert.equal(binding.diagnostics().liveAllocationBytes, 0);
    assert.equal(binding.diagnostics().liveTensorHandles, 0);
  } finally { await binding.close(); }
});

test("local Python diagnostics preserve observed gradients and partial script failure", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await assert.rejects(binding.runPythonAsync(`
import torch
observed_x = torch.tensor([2.0, -3.0], dtype=torch.float32, requires_grad=True)
(observed_x * observed_x).sum().backward()
assert observed_x.grad.tolist() == [4.0, -6.0]
raise RuntimeError('observed partial failure')
`), /observed partial failure/);
    const partial = binding.diagnostics();
    assert.equal(partial.kernelCalls, 4);
    assert.equal(partial.highWaterAllocationBytes, 36);
    await binding.close();
    assert.equal(binding.diagnostics().kernelCalls, 4);
    assert.equal(partial.highWaterAllocationBytes, 36);
  } finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch', 'observed_x')]; None");
  }
});

test("local Python diagnostics detach nested GPU metadata supplied by the session", { timeout: 20_000 }, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  const session = interpreter.runPython("__import__('torch')._runtime_session");
  // Controlled metadata tests the local snapshot boundary, not GPU execution.
  const gpu = {
    state: "ready", adapter: { vendor: "test", architecture: "", device: "", description: "", isFallbackAdapter: false },
    features: ["test-feature"], limits: { maxBufferSize: 8192, maxStorageBufferBindingSize: 4096, maxComputeWorkgroupsPerDimension: 256 },
    ownedBufferBytes: 0, peakOwnedBufferBytes: 0, pendingSubmissions: 0, unknownCompletionBytes: 0,
    uploadBytes: 0, readbackBytes: 0, kernelCalls: 0,
  };
  const observed = { ...session.diagnostics(), webgpu: gpu };
  const replacement = context.mock.method(session, "diagnostics", () => observed);
  try {
    const snapshot = binding.diagnostics();
    for (const record of [snapshot, snapshot.webgpu, snapshot.webgpu.adapter, snapshot.webgpu.features, snapshot.webgpu.limits]) assert(Object.isFrozen(record));
    assert.notEqual(snapshot.webgpu.adapter, gpu.adapter);
    assert.notEqual(snapshot.webgpu.features, gpu.features);
    assert.notEqual(snapshot.webgpu.limits, gpu.limits);
    assert.throws(() => { snapshot.webgpu.adapter.vendor = "changed"; }, TypeError);
    assert.throws(() => snapshot.webgpu.features.push("changed"), TypeError);
    gpu.adapter.vendor = "updated";
    gpu.features.push("later-feature");
    gpu.limits.maxBufferSize = 16384;
    assert.equal(snapshot.webgpu.adapter.vendor, "test");
    assert.deepEqual(snapshot.webgpu.features, ["test-feature"]);
    assert.equal(snapshot.webgpu.limits.maxBufferSize, 8192);
    assert.equal(binding.diagnostics().webgpu.adapter.vendor, "updated");
  } finally {
    replacement.mock.restore();
    await binding.close();
  }
});

test("local Python diagnostics preserve busy admission and joined close during a yielded entry", { timeout: 20_000 }, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  const entered = Promise.withResolvers();
  const resume = Promise.withResolvers();
  const execute = interpreter.runPythonAsync.bind(interpreter);
  const replacement = context.mock.method(interpreter, "runPythonAsync", async source => {
    entered.resolve();
    await resume.promise;
    return execute(source);
  });
  try {
    const running = binding.runPythonAsync("pass");
    await entered.promise;
    const during = binding.diagnostics();
    assert.equal(during.backendLoads, 1);
    assert.equal(during.kernelCalls, 0);
    await assert.rejects(binding.runPythonAsync("pass"), { code: "PYTHON_ENTRY_BUSY" });
    const closing = binding.close();
    assert.equal(binding.close(), closing);
    await assert.rejects(binding.runPythonAsync("pass"), { code: "CLOSED_PYTHON_BINDING" });
    assert.equal(binding.diagnostics().wasmMemoryBytes, during.wasmMemoryBytes);
    resume.resolve();
    await running;
    await closing;
    assert.equal(binding.diagnostics().wasmMemoryBytes, 0);
  } finally {
    resume.resolve();
    await binding.close();
    replacement.mock.restore();
  }
});

test("local Python diagnostics remain available after failed CPU preparation", { timeout: 20_000 }, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  const fileFetch = globalThis.fetch;
  const replacement = context.mock.method(globalThis, "fetch", url => new URL(url).pathname.endsWith(".wasm")
    ? new Response(null, { status: 404 }) : fileFetch(url));
  try {
    await assert.rejects(binding.runPythonAsync("pass"), { code: "BACKEND_LOAD_FAILED" });
    const failed = binding.diagnostics();
    assert.equal(failed.kernelCalls, 0);
    assert.equal(failed.liveAllocationBytes, 0);
    assert.equal(failed.wasmMemoryBytes, 0);
    assert.equal(failed.cpuMemoryCapacity, null);
    assert.deepEqual(failed.memoryLimits, { cpuLinearMemoryBytes: 64 * 1024 * 1024, updateBackingBytes: 64 * 1024 * 1024 });
    assert.equal(binding.diagnostics().backendLoads, failed.backendLoads);
  } finally {
    replacement.mock.restore();
    await binding.close();
  }
});

test("packaged Python matrix calls and histories match the native maintained cases", { timeout: 20_000 }, async () => {
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
  try { await binding.runPythonAsync(pythonMatrixChecks(oracle)); }
  finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch','json','gc','check_matrix_fixture')]; None");
  }
});

test("packaged Python matrix forward and both VJPs preserve exact stored words", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
  try { await binding.runPythonAsync(pythonMatrixNumericalChecks()); }
  finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch','struct','json','gc','check_python_matrix_words')]; None");
  }
});

for (const custom of [false, true]) {
  test(`attachment resolves ${custom ? "custom" : "default"} Python manifest and relative sources`, async (context) => {
    const { attachPython } = await import("../../../dist/python.js");
    const interpreter = await getInterpreter();
    const artifactBase = new URL("../../../dist/python/", import.meta.url);
    const manifestUrl = custom
      ? new URL("https://assets.example.invalid/custom/python.json?release=matching")
      : new URL("manifest.json", artifactBase);
    const resources = new Map([
      [manifestUrl.href, new URL("manifest.json", artifactBase)],
      ...["bootstrap.py", "torch/__init__.py", "torch/autograd.py", "torch/optim.py"].map((path) =>
        [new URL(path, manifestUrl).href, new URL(path, artifactBase)]),
    ]);
    const requests = [];
    const replacement = context.mock.method(globalThis, "fetch", async (url) => {
      requests.push(url.href);
      const resource = resources.get(url.href);
      assert.notEqual(resource, undefined, "Unexpected artifact request or default fallback.");
      return new Response(await readFile(resource));
    });
    let binding;
    try {
      binding = await attachPython(interpreter, custom ? { manifestUrl } : {});
      assert.deepEqual(requests.toSorted(), [...resources.keys()].toSorted());
    } finally {
      await binding?.close();
      replacement.mock.restore();
    }
  });
}

test("Python no_grad contexts and special views match pinned native behavior", { timeout: 20_000 }, async () => {
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    for (const fixture of [...oracle.noGradCases, ...oracle.noGradViewCases]) {
      await binding.runPythonAsync(`
import torch, json, gc
async def check_native_no_grad():
    restorer = torch.no_grad()
    restorer.__enter__()
    restorer.__exit__(None, None, None)
    try:
${fixture.source.trimEnd().split("\n").map((line) => `        ${line}`).join("\n")}
        assert report == json.loads(${JSON.stringify(JSON.stringify(fixture.expected))}), ${JSON.stringify(fixture.name)}
    finally:
        restorer.__exit__(None, None, None)
await check_native_no_grad()
gc.collect()
assert torch._runtime_session.diagnostics().liveDerivativeNodes == 0
assert torch._runtime_session.diagnostics().liveSavedValues == 0
assert torch._runtime_session.diagnostics().liveTensorHandles == 0
`);
    }
  } finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch', 'json', 'gc', 'check_native_no_grad')]; None");
  }
});

test("private forward freezes only pure positional methods and leaves CPU graphs ordinary", async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch
def check_private_forward():
    assert "_resident_forward" not in torch.__all__
    for invalid in [[], [(torch.Tensor.add, 0)], [(torch.Tensor.add, True)],
                    [(torch.Tensor.mul, 2)], [(lambda x, y: x.add(y), 1)]]:
        try:
            torch._resident_forward(invalid)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("invalid forward declaration")
    step = [torch.Tensor.add, 1]
    region = torch._resident_forward([step, (torch.Tensor.mul, 1)])
    step[0] = torch.Tensor.mul
    x = torch.tensor([2.], dtype=torch.float32, requires_grad=True)
    y = torch.tensor([3.], dtype=torch.float32)
    assert region(x, y).tolist() == [15.]
    region(y, x).sum().backward()
    assert x.grad.tolist() == [7.]
    for args in [(x,), (x, y, x), (x, 1)]:
        try:
            region(*args)
        except TypeError:
            pass
        else:
            raise AssertionError("invalid forward arguments")
check_private_forward()
`);
  } finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch', 'check_private_forward')]; None");
  }
});


test("Python no_grad shares mode with joined asyncio and JavaScript across entries and closure", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  let session, oldManager;
  try {
    await binding.runPythonAsync(`
import torch, asyncio, gc
async def check_tasks():
    x = torch.tensor(2., dtype=torch.float32, requires_grad=True)
    first_entered, second_entered, exit_first = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def first():
        with torch.no_grad():
            first_entered.set()
            await second_entered.wait()
        exit_first.set()
    async def second():
        await first_entered.wait()
        assert not (x + x).requires_grad
        with torch.no_grad():
            second_entered.set()
            await exit_first.wait()
            assert (x + x).requires_grad
        assert not (x + x).requires_grad
    restorer = torch.no_grad()
    restorer.__enter__(); restorer.__exit__(None, None, None)
    try:
        await asyncio.gather(first(), second())
    finally:
        restorer.__exit__(None, None, None)
    assert (x + x).requires_grad
await check_tasks()
manager = torch.no_grad()
manager.__enter__()
`);
    session = interpreter.runPython("torch._runtime_session");
    const x = session.tensor([2], { requiresGrad: true });
    let result = x.add(x); assert.equal(result.requiresGrad, false); result.close();
    await assert.rejects(binding.runPythonAsync("assert not torch.tensor(2., dtype=torch.float32, requires_grad=True).sum().requires_grad\nraise ValueError('entry failure')"), /entry failure/);
    await binding.runPythonAsync("manager.__exit__(None, None, None)");
    result = x.add(x); assert.equal(result.requiresGrad, true); result.close();
    await session.noGrad(() => binding.runPythonAsync("assert not torch.tensor(2., dtype=torch.float32, requires_grad=True).sum().requires_grad"));
    result = x.add(x); assert.equal(result.requiresGrad, true); result.close(); x.close();
    oldManager = interpreter.runPython("manager");
    await binding.close();
    assert.throws(() => oldManager.__enter__(), /runtime session is closed/);
    oldManager.__exit__(null, null, null);
    const fresh = await attachPython(interpreter);
    try {
      await fresh.runPythonAsync("import torch\nassert torch.tensor(2., dtype=torch.float32, requires_grad=True).sum().requires_grad");
      assert.throws(() => oldManager.__enter__(), /runtime session is closed/);
    } finally { await fresh.close(); }
    assert.equal(session.diagnostics().liveTensorHandles, 0);
    assert.equal(session.diagnostics().liveDerivativeNodes, 0);
  } finally {
    oldManager?.destroy();
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch', 'asyncio', 'gc', 'check_tasks', 'manager')]; None");
  }
});

test("Python functional gradients normalize calls and preserve ordinary observation", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch, torch.autograd, gc
def check_grad():
    x = torch.tensor([2., 3.], dtype=torch.float32, requires_grad=True)
    y = torch.tensor([5., 7.], dtype=torch.float32, requires_grad=True)
    assert x.requires_grad and not torch.tensor(1., dtype=torch.float32).requires_grad
    loss = (x * y + x * x).sum()
    assert loss.requires_grad and loss.tolist() == 44.
    before = torch._runtime_session.diagnostics().wasmToHostCopies
    dx, dy, repeated = torch.autograd.grad((loss,), [x, y, x], (None,))
    assert torch._runtime_session.diagnostics().wasmToHostCopies == before
    assert isinstance((dx, dy), tuple)
    assert dx.tolist() == [9., 13.] and dy.tolist() == [2., 3.]
    assert repeated.tolist() == dx.tolist() and not dx.requires_grad
    assert x.grad is None and callable(x.backward)
    seed = torch.tensor([2., 3.], dtype=torch.float32)
    v = x.view(2)
    assert torch.autograd.grad(v, x, seed)[0].tolist() == [2., 3.]
    assert torch.autograd.grad(outputs=v, inputs=x, grad_outputs=[seed],
        retain_graph=False, create_graph=False, only_inputs=True, allow_unused=False,
        is_grads_batched=False, materialize_grads=False)[0].tolist() == [2., 3.]
    bad_calls = ["torch.autograd.grad(v, x)", "torch.autograd.grad(loss, x)",
        "torch.autograd.grad(v, x, x)",
        "torch.autograd.grad(v, x, torch.tensor(1., dtype=torch.float32))",
        "torch.autograd.grad(v, x, seed, retain_graph=True)",
        "torch.autograd.grad(v, x, seed, create_graph=True)",
        "torch.autograd.grad(v, x, seed, allow_unused=True)",
        "torch.autograd.grad(v, x, seed, only_inputs=False)",
        "torch.autograd.grad(v, x, seed, is_grads_batched=True)",
        "torch.autograd.grad(v, x, seed, materialize_grads=True)"]
    for expression in bad_calls:
        try: eval(expression)
        except RuntimeError: pass
        else: raise AssertionError(expression)
    for expression in ["torch.autograd.grad(v, [])", "torch.autograd.grad([], x)",
        "torch.autograd.grad([v, v], x)", "torch.autograd.grad(v, [x, None], seed)",
        "torch.autograd.grad(v, x, [seed, seed])", "torch.autograd.grad(v, x, seed, create_graph=1)"]:
        try: eval(expression)
        except TypeError: pass
        else: raise AssertionError(expression)
    assert torch.autograd.grad(v, x, seed)[0].tolist() == [2., 3.]
check_grad()
gc.collect()
assert torch._runtime_session.diagnostics().liveDerivativeNodes == 0
assert torch._runtime_session.diagnostics().liveSavedValues == 0
assert torch._runtime_session.diagnostics().liveTensorHandles == 0
`);
  } finally {
    await binding.close();
    assert.equal(interpreter.runPython("'torch.autograd' in __import__('sys').modules"), false);
    interpreter.runPython("[globals().pop(name, None) for name in ('torch', 'gc', 'check_grad')]; None");
  }
});

test("Python functional failure progress matches pinned native calls and retries", { timeout: 20_000 }, async () => {
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  assert.equal(oracle.gradientProgressCases.length, 13);
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try { await binding.runPythonAsync(pythonGradientProgressChecks(oracle)); }
  finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch', 'json', 'gc', 'check_gradient_progress_fixture')]; None");
  }
});

test("Python functional gradients match pinned native values, shapes, tracking and errors", { timeout: 20_000 }, async () => {
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    for (const fixture of oracle.gradientCases) {
      await binding.runPythonAsync(`
import torch, json, gc
def check_native_gradient():
${fixture.source.split("\n").map((line) => `    ${line}`).join("\n")}
    actual = [[list(value.shape), value.tolist(), value.requires_grad] for value in results]
    assert actual == json.loads(${JSON.stringify(JSON.stringify(fixture.expected))}), ${JSON.stringify(fixture.name)}
check_native_gradient()
gc.collect()
assert torch._runtime_session.diagnostics().liveDerivativeNodes == 0
assert torch._runtime_session.diagnostics().liveSavedValues == 0
`);
    }
    for (const fixture of oracle.gradientErrors) {
      await binding.runPythonAsync(`
def check_native_gradient_error():
${fixture.source.trimEnd().split("\n").map((line) => `    ${line}`).join("\n")}
    try:
        ${fixture.expression}
    except ${fixture.type}:
        pass
    else:
        raise AssertionError('native gradient error was not raised')
check_native_gradient_error()
gc.collect()
assert torch._runtime_session.diagnostics().liveDerivativeNodes == 0
`);
    }
  } finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch', 'json', 'gc', 'check_native_gradient', 'check_native_gradient_error')]; None");
  }
});

test("Python attachment preserves an existing autograd module", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  interpreter.runPython("import sys, types; host_autograd = types.ModuleType('torch.autograd'); sys.modules['torch.autograd'] = host_autograd");
  let binding;
  try {
    await assert.rejects(async () => { binding = await attachPython(interpreter); }, { code: "PYTHON_INSTALL_FAILED" });
    assert.equal(interpreter.runPython("sys.modules.get('torch.autograd') is host_autograd"), true);
  } finally {
    await binding?.close();
    interpreter.runPython("sys.modules.pop('torch.autograd', None); del host_autograd");
  }
});

test("Python multiplication admits tensor call forms and rejects unsupported operands", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch, gc
def check_mul():
    session = torch._runtime_session
    x = torch.tensor([[2., -3.], [0., 4.]], dtype=torch.float32)
    y = torch.tensor([[5., 2.], [7., -1.]], dtype=torch.float32)
    before = session.diagnostics().kernelCalls
    results = [x * y, x.mul(y), x.mul(other=y), torch.mul(x, y),
               torch.mul(x, other=y), torch.mul(input=x, other=y, out=None)]
    assert session.diagnostics().kernelCalls == before
    for result in results:
        assert result.shape == torch.Size([2, 2])
        assert result.dtype is torch.float32 and result.device == x.device
        assert result.tolist() == [[10., -6.], [0., -4.]]
        assert result.tolist() == [[10., -6.], [0., -4.]]
    assert x.mul(y).sum().tolist() == 0.
    assert (x.view(4).mul(x.view(4)) + y.view(4)).sum().tolist() == 42.
    assert x.mul(torch.tensor([2.], dtype=torch.float32)).tolist() == [[4., -6.], [0., 8.]]
    assert x.mul(torch.tensor([2., 3.], dtype=torch.float32)).tolist() == [[4., -9.], [0., 12.]]
    assert torch.Tensor.__mul__(x, object()) is NotImplemented
    malformed = ["torch.mul()", "torch.mul(x)", "torch.mul(x, y, x)",
        "torch.mul(x, other=y, input=x)", "torch.mul(x, y, alpha=1)",
        "x.mul()", "x.mul(y, out=None)", "x.mul(y, other=y)",
        "torch.Tensor.mul(None, x)", "torch.Tensor.__mul__(None, x)",
        "torch.Tensor.mul(object.__new__(torch.Tensor), x)",
        "torch.mul(x, object.__new__(torch.Tensor))", "x.mul(2)",
        "torch.mul(2, x)", "torch.mul(x, 2)", "x * 2", "2 * x"]
    gc.collect()
    before = session.diagnostics()
    for expression in malformed:
        try:
            eval(expression)
        except TypeError:
            pass
        else:
            raise AssertionError(expression)
    for expression in ["torch.mul(x, y, out=x)", "x.mul(y.view(4))",
                       "x.mul(torch.tensor([2., 3., 4.], dtype=torch.float32))"]:
        try:
            eval(expression)
        except RuntimeError:
            pass
        else:
            raise AssertionError(expression)
    gc.collect()
    assert session.diagnostics().kernelCalls == before.kernelCalls
    assert session.diagnostics().liveOperationRecords == before.liveOperationRecords
    assert session.diagnostics().liveTensorHandles == before.liveTensorHandles
    from pyodide.ffi import JsException
    y._handle.close()
    try:
        x.mul(y)
    except JsException as error:
        assert error.js_error.code == 'CLOSED_TENSOR'
    else:
        raise AssertionError('closed operand accepted')
check_mul()
gc.collect()
assert torch._runtime_session.diagnostics().liveTensorHandles == 0
assert torch._runtime_session.diagnostics().liveTensorValues == 0
assert torch._runtime_session.diagnostics().liveOperationRecords == 0
assert torch._runtime_session.diagnostics().liveAllocationBytes == 0
`);
  } finally {
    await binding.close();
    for (const name of ["torch", "gc", "check_mul"]) interpreter.globals.delete(name);
  }
});

test("Python multiplication matches native bit fixtures and preserves separate multiply-add", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const binding = await attachPython(interpreter);
  try {
    for (const fixture of oracle.mulCases) {
      for (const expression of oracle.mulOperations) {
        await binding.runPythonAsync(`import torch\n${fixture.source}\nresult = ${expression}\nobserved_mul = result.view(-1).tolist()`);
        const observed = interpreter.globals.get("observed_mul");
        const metadata = interpreter.runPython(oracle.metadataExpression);
        try {
          assert.deepEqual(observed.toJs(), fixture.bits.map(float32FromBits), fixture.name);
          assert.deepEqual(JSON.parse(JSON.stringify(metadata.toJs())), fixture.metadata, fixture.name);
        } finally { observed.destroy(); metadata.destroy(); }
      }
      if (fixture.multiplyAddBits !== undefined) {
        await binding.runPythonAsync("observed_mul = (left * right + torch.tensor([-1.] * 5, dtype=torch.float32)).tolist()");
        const observed = interpreter.globals.get("observed_mul");
        try { assert.deepEqual(observed.toJs(), fixture.multiplyAddBits.map(float32FromBits)); }
        finally { observed.destroy(); }
      }
    }
  } finally {
    await binding.close();
    for (const name of ["torch", "left", "right", "result", "observed_mul"]) interpreter.globals.delete(name);
  }
});

test("Python total sum matches bounded native numerical fixtures through tolist", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const binding = await attachPython(interpreter);
  try {
    for (const fixture of oracle.sumCases) {
      for (const expression of ["source.sum()", "torch.sum(source)", "torch.sum(input=source)"]) {
        await binding.runPythonAsync(`import torch\n${fixture.source}\nresult = ${expression}\nobserved_sum = result.tolist()`);
        assertSumFixture(interpreter.globals.get("observed_sum"), fixture);
        const metadata = interpreter.runPython(oracle.metadataExpression);
        try { assert.deepEqual(JSON.parse(JSON.stringify(metadata.toJs())), fixture.metadata, fixture.name); }
        finally { metadata.destroy(); }
      }
    }
  } finally {
    await binding.close();
    for (const name of ["torch", "source", "result", "observed_sum"]) interpreter.globals.delete(name);
  }
});

test("Python total sum returns a lazy scalar tensor through ordinary observation", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch
def check_sum():
    session = torch._runtime_session
    for data, expected in [(3, 3.), ([5], 5.), ([[1, -2], [3, 4]], 6.), ([[], []], 0.)]:
        source = torch.tensor(data, dtype=torch.float32)
        before = session.diagnostics().kernelCalls
        method = source.sum()
        positional = torch.sum(source)
        keyword = torch.sum(input=source)
        assert session.diagnostics().kernelCalls == before
        assert method.shape == torch.Size([])
        assert method.dtype is torch.float32 and method.device == source.device
        del source
        assert method.tolist() == expected
        assert method.tolist() == expected
        assert positional.tolist() == expected and keyword.tolist() == expected
        assert session.diagnostics().kernelCalls == before + 3
        del method, positional, keyword
    assert (torch.tensor([1, 2, 3, 4], dtype=torch.float32).view(2, 2).sum()
            + torch.tensor(5, dtype=torch.float32)).sum().tolist() == 15.
    assert session.diagnostics().liveTensorHandles == 0
    assert session.diagnostics().liveTensorValues == 0
    assert session.diagnostics().liveOperationRecords == 0
    assert session.diagnostics().liveAllocationBytes == 0
check_sum()
`);
  } finally {
    await binding.close();
    for (const name of ["torch", "check_sum"]) interpreter.globals.delete(name);
  }
});

test("Python total sum rejects malformed calls and excluded options before dispatch", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch
def check_sum_errors():
    source = torch.tensor([1, 2], dtype=torch.float32)
    expressions = ['torch.sum()', 'torch.sum(1)', 'torch.sum([1])',
        'torch.Tensor.sum(None)', 'source.sum(0)', 'source.sum(dim=None)',
        'source.sum(keepdim=False)', 'source.sum(dtype=None)', 'torch.sum(source, out=None)',
        'torch.sum(source, dim=0)', 'torch.sum(source, dtype=torch.float32)',
        'torch.sum(source, input=source)', 'torch.sum(source, unknown=True)']
    before = torch._runtime_session.diagnostics()
    for expression in expressions:
        try:
            eval(expression)
        except TypeError:
            pass
        else:
            raise AssertionError(expression)
    after = torch._runtime_session.diagnostics()
    assert after.kernelCalls == before.kernelCalls == 0
    assert after.liveTensorHandles == before.liveTensorHandles == 1
    assert after.liveOperationRecords == 0
    source._handle.close()
    from pyodide.ffi import JsException
    try:
        source.sum()
    except JsException as error:
        assert error.js_error.code == 'CLOSED_TENSOR'
    else:
        raise AssertionError('closed source accepted')
check_sum_errors()
`);
  } finally {
    await binding.close();
    for (const name of ["torch", "check_sum_errors"]) interpreter.globals.delete(name);
  }
});

async function countCpuCompilations(compile) {
  const modules = await Promise.all(compile.mock.calls.map((call) => call.result));
  return modules.filter((module) => WebAssembly.Module.exports(module)
    .some((entry) => entry.name === "tabgrad_add_f32")).length;
}

function assertObservationContextRejected(interpreter, expression) {
  interpreter.runPython(`
from pyodide.ffi import JsException
try:
    ${expression}
except JsException as error:
    assert error.js_error.code == 'PYTHON_SYNC_CONTEXT_REQUIRED'
else:
    raise AssertionError('unmanaged observation was accepted')
`);
}

test("managed Python prepares CPU once before the first statement without demanding tensors", {
  timeout: 20_000,
}, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const compile = context.mock.method(WebAssembly, "compile");
  const binding = await attachPython(interpreter);
  const session = interpreter.runPython("__import__('torch')._runtime_session");
  const originalRun = interpreter.runPythonAsync.bind(interpreter);
  context.mock.method(interpreter, "runPythonAsync", (source) => {
    const diagnostics = session.diagnostics();
    assert.equal(diagnostics.backendLoads, 1);
    assert.ok(diagnostics.selectedVariant !== null);
    assert.equal(diagnostics.wasmMemoryBytes, 32 * 65_536);
    assert.equal(diagnostics.liveRequestLeases, 0);
    return originalRun(source);
  });
  try {
    assert.equal(session.diagnostics().backendLoads, 0);
    await binding.runPythonAsync("pass");
    await binding.runPythonAsync(`
import torch
prepared_result = torch.tensor([1], dtype=torch.float32) + torch.tensor([2], dtype=torch.float32)
`);
    assert.equal(await countCpuCompilations(compile), 1);
    assert.equal(session.diagnostics().kernelCalls, 0);
    assert.equal(session.diagnostics().hostToWasmCopies, 0);
    assert.equal(session.diagnostics().liveAllocationBytes, 0);
    const handle = interpreter.runPython("prepared_result._handle");
    assert.deepEqual(Array.from(await handle.toArray()), [3]);
    assert.equal(await countCpuCompilations(compile), 1);
    assert.equal(session.diagnostics().kernelCalls, 1);
  } finally {
    await binding.close();
    if (interpreter.globals.has("prepared_result")) interpreter.globals.delete("prepared_result");
  }
  assert.equal(session.diagnostics().wasmMemoryBytes, 0);
});

for (const failPreparation of [false, true]) {
  test(`CPU preparation ${failPreparation ? "failure" : "success"} owns admission and close ordering`, {
    timeout: 20_000,
  }, async (context) => {
    const { attachPython } = await import("../../../dist/python.js");
    const interpreter = await getInterpreter();
    const binding = await attachPython(interpreter);
    const session = interpreter.runPython("__import__('torch')._runtime_session");
    const entered = Promise.withResolvers();
    const gate = Promise.withResolvers();
    const preparationFailure = new Error("controlled CPU preparation failure");
    const originalFetch = globalThis.fetch;
    const manifestUrl = new URL("../../../dist/manifest.json", import.meta.url).href;
    context.mock.method(globalThis, "fetch", async (url) => {
      if (String(url) === manifestUrl) {
        entered.resolve();
        await gate.promise;
        if (failPreparation) throw preparationFailure;
      }
      return originalFetch(url);
    });
    const runPython = context.mock.method(interpreter, "runPythonAsync");
    const sessionClose = context.mock.method(RuntimeSession.prototype, "close");
    const running = binding.runPythonAsync("pass");
    const outcome = running.then(() => undefined, (error) => error);
    try {
      await Promise.race([
        entered.promise,
        outcome.then(() => { throw new Error("Python entered before CPU preparation"); }),
      ]);
      await assert.rejects(binding.runPythonAsync("pass"), { code: "PYTHON_ENTRY_BUSY" });
      const closing = binding.close();
      assert.equal(binding.close(), closing);
      await assert.rejects(binding.runPythonAsync("pass"), { code: "CLOSED_PYTHON_BINDING" });
      assert.equal(runPython.mock.callCount(), 0);
      assert.equal(sessionClose.mock.callCount(), 0);
      gate.resolve();
      const error = await outcome;
      if (failPreparation) {
        assert.equal(error.code, "BACKEND_LOAD_FAILED");
        assert.equal(error.details.phase, "manifest-fetch");
        assert.equal(error.cause, preparationFailure);
        assert.equal(error.details.operation, undefined);
        assert.equal(runPython.mock.callCount(), 0);
      } else {
        assert.equal(error, undefined);
        assert.equal(runPython.mock.callCount(), 1);
      }
      await closing;
      assert.equal(sessionClose.mock.callCount(), 1);
      assert.equal(session.diagnostics().backendLoads, 1);
      assert.equal(session.diagnostics().wasmMemoryBytes, 0);
      assert.equal(session.diagnostics().liveRequestLeases, 0);
      assert.equal(interpreter.runPython("1 + 1"), 2);
    } finally {
      gate.resolve();
      await outcome;
      await binding.close();
    }
  });
}

test("Python contiguous ranks preserve scalar, nested and empty values through managed observation", {
  timeout: 20_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch
cases = [(2, (), 4.0), ([[1, 2], [3, 4]], (2, 2), [[2., 4.], [6., 8.]]),
         ((([1, 2],), ([3, 4],)), (2, 1, 2), [[[2., 4.]], [[6., 8.]]]),
         ([[], []], (2, 0), [[], []]), ([[[]]], (1, 1, 0), [[[]]])]
for data, shape, expected in cases:
    left = torch.tensor(data, dtype=torch.float32)
    assert left.shape == shape
    result = left + left
    assert result.shape == shape
    assert result.tolist() == expected
    assert result.tolist() == expected
    if shape:
        assert result.tolist() is not result.tolist()
    else:
        assert type(result.tolist()) is float
source = [[1., 2.], [3., 4.]]
copied = torch.tensor(source, dtype=torch.float32)
source[0][0] = 99
assert copied.tolist() == [[1., 2.], [3., 4.]]
returned = copied.tolist()
returned[0][0] = 99
assert copied.tolist() == [[1., 2.], [3., 4.]]
assert (copied + copied).tolist() == [[2., 4.], [6., 8.]]
`);
  } finally {
    await binding.close();
    for (const name of ["torch", "cases", "data", "shape", "expected", "left", "result", "source", "copied", "returned"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("Python ordinary observation returns independent oracle-backed lists without JSPI", {
  timeout: 20_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  assert.equal(WebAssembly.Suspending, undefined, "This Node test must establish native JSPI absence.");
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const binding = await attachPython(interpreter);
  try {
    for (const fixture of oracle.cases) {
      await binding.runPythonAsync(`import torch\n${fixture.source}\nvalues = result.tolist()`);
      const list = interpreter.globals.get("values");
      try {
        const values = Float32Array.from(list.toJs());
        const bits = new Uint32Array(values.buffer);
        assert.deepEqual(Array.from(bits, (value, i) => Number.isNaN(values[i]) ? "nan" : value), fixture.bits);
      } finally {
        list.destroy();
      }
      await binding.runPythonAsync(`
again = result.tolist()
assert all(type(value) is float for value in again)
assert again is not values
if values:
    values[0] = 99
    assert again[0] != 99
assert torch._runtime_session.diagnostics().liveRequestLeases == 0
`);
    }
  } finally {
    await binding.close();
    for (const name of ["torch", "left", "right", "result", "values", "again"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("ordinary Python observation shares completed requests with JavaScript and nested control flow", {
  timeout: 20_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  const observations = [];
  interpreter.registerJsModule("_observation_test", {
    observe(handle) { observations.push(handle.toArray()); },
    invoke(callback, value) { return callback(value); },
  });
  try {
    await binding.runPythonAsync(`
import torch
from _observation_test import observe, invoke
def nested(value):
    return value.tolist()
left = torch.tensor([1, 2], dtype=torch.float32)
right = torch.tensor([3, 4], dtype=torch.float32)
result = left + right
observe(result._handle)
if nested(result) == [4, 6]:
    assert (result + left).tolist() == [5, 8]
else:
    raise AssertionError('wrong data-dependent branch')
assert invoke(lambda value: value.tolist() == [5, 8], result + left)
assert left.tolist() == [1, 2]
assert torch.tensor([], dtype=torch.float32).tolist() == []
assert torch._runtime_session.diagnostics().kernelCalls == 3
assert torch._runtime_session.diagnostics().liveRequestLeases == 0
assert not hasattr(result, 'tolist_async')
`);
    assert.deepEqual(Array.from(await observations[0]), [4, 6]);
    await assert.rejects(binding.runPythonAsync("raise ValueError('context cleanup')"), /context cleanup/);
    assertObservationContextRejected(interpreter, "result.tolist()");
    await binding.runPythonAsync("assert result.tolist() == [4, 6]");
  } finally {
    await Promise.allSettled(observations);
    await binding.close();
    interpreter.unregisterJsModule("_observation_test");
    interpreter.runPython("import sys; sys.modules.pop('_observation_test', None); None");
    for (const name of ["nested", "observe", "invoke", "left", "right", "result"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("Python synchronous observation rejects an unsupported entry before demand even for host data", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch
value = torch.tensor([1], dtype=torch.float32)
deferred_value = value + value
`);
    assertObservationContextRejected(interpreter, "value.tolist()");
    assertObservationContextRejected(interpreter, "deferred_value.tolist()");
    const session = interpreter.runPython("torch._runtime_session");
    assert.equal(session.diagnostics().backendLoads, 1);
    assert.equal(session.diagnostics().liveRequestLeases, 0);
    assert.equal(session.diagnostics().kernelCalls, 0);
  } finally {
    await binding.close();
    for (const name of ["torch", "value", "deferred_value"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("ordinary observation preserves native kernel failure and invocation provenance", {
  timeout: 20_000,
}, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const originalInstantiate = WebAssembly.instantiate.bind(WebAssembly);
  const cause = new WebAssembly.RuntimeError("controlled kernel trap");
  context.mock.method(WebAssembly, "instantiate", async (...args) => {
    const result = await originalInstantiate(...args);
    if (result instanceof WebAssembly.Instance && result.exports.tabgrad_add_f32 !== undefined) {
      return { exports: {
        ...result.exports,
        tabgrad_add_f32() { throw cause; },
      } };
    }
    return result;
  });
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch
from pyodide.ffi import JsException
trap_result = torch.tensor([1], dtype=torch.float32) + torch.tensor([2], dtype=torch.float32)
try:
    trap_result.tolist()
except JsException as error:
    observation_failure = error.js_error
else:
    raise AssertionError('kernel failure was hidden')
assert torch._runtime_session.diagnostics().liveRequestLeases == 0
assert torch._runtime_session.diagnostics().liveAllocationBytes == 0
`);
    const error = interpreter.globals.get("observation_failure");
    assert.equal(error.code, "BACKEND_TRAP");
    assert.equal(error.cause, cause);
    const failure = getTestExecutionFailureContext(error);
    assert.equal(failure.phase, "execution");
    assert.equal(failure.operation, "add");
    assert.equal(failure.program.computations.length, 1);
  } finally {
    await binding.close();
    for (const name of ["trap_result", "observation_failure"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("script-result cleanup keeps ordinary observation inside its managed entry", {
  timeout: 20_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch
cleanup_tensor = torch.tensor([5], dtype=torch.float32)
cleanup_values = None
class ObservationOnCleanup:
    def __del__(self):
        global cleanup_values
        try:
            cleanup_values = cleanup_tensor.tolist()
        except Exception:
            cleanup_values = 'observation failed during result cleanup'
ObservationOnCleanup()
`);
    assert.equal(interpreter.runPython("cleanup_values == [5.0]"), true);
    assertObservationContextRejected(interpreter, "cleanup_tensor.tolist()");
  } finally {
    await binding.close();
    for (const name of ["cleanup_tensor", "cleanup_values", "ObservationOnCleanup"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("ordinary observation validates foreign, forged and closed runtime handles", {
  timeout: 20_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const foreignSession = new RuntimeSession();
  const foreign = foreignSession.tensor([7]);
  interpreter.globals.set("observation_foreign", foreign);
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch
import _tabgrad_runtime_bridge as observation_bridge
from pyodide.ffi import JsException
closed = torch.tensor([1], dtype=torch.float32)
closed._handle.close()
for handle, expected in ((observation_foreign, 'DIFFERENT_SESSION'),
                         (closed._handle, 'CLOSED_TENSOR'),
                         ({}, 'INVALID_TENSOR')):
    try:
        observation_bridge.observe(handle)
    except JsException as error:
        assert error.js_error.code == expected
    else:
        raise AssertionError('invalid observation handle was accepted')
assert observation_bridge.session.diagnostics().liveRequestLeases == 0
assert observation_bridge.session.diagnostics().kernelCalls == 0
`);
  } finally {
    await binding.close();
    await foreignSession.close();
    for (const name of ["observation_foreign", "observation_bridge", "closed", "handle", "expected"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("Python tensor creation, metadata and three lazy addition spellings match the pinned oracle", {
  timeout: 20_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  for (const fixture of [...oracle.cases, ...oracle.rankCases]) {
    const binding = await attachPython(interpreter);
    try {
      await binding.runPythonAsync(`import torch\n${fixture.source}`);
      const session = interpreter.runPython("torch._runtime_session");
      assert.equal(session.diagnostics().kernelCalls, 0, fixture.name);
      assert.equal(session.diagnostics().liveOperationRecords, 1, fixture.name);
      const metadata = interpreter.runPython(oracle.metadataExpression);
      try {
        // Python None becomes JS undefined; JSON arrays encode both as null.
        assert.deepEqual(JSON.parse(JSON.stringify(metadata.toJs())), fixture.metadata, fixture.name);
      } finally {
        metadata.destroy();
      }
      // Internal observation isolates this checkpoint from the separate public
      // Python observation contract; the numbers still use real CPU kernels.
      const handle = interpreter.runPython("result._handle");
      const values = await handle.toArray();
      const bits = new Uint32Array(values.buffer, values.byteOffset, values.length);
      assert.deepEqual(Array.from(bits, (value, index) => Number.isNaN(values[index]) ? "nan" : value),
        fixture.bits, fixture.name);
      if ("values" in fixture) {
        await binding.runPythonAsync(`import json\nobserved_json = json.dumps(result.tolist())`);
        assert.deepEqual(JSON.parse(interpreter.globals.get("observed_json")), fixture.values);
        interpreter.globals.delete("observed_json");
      }
      for (const name of ["left", "right", "result"]) interpreter.globals.delete(name);
      assert.equal(session.diagnostics().liveTensorHandles, 0, fixture.name);
      assert.equal(session.diagnostics().liveTensorValues, 0, fixture.name);
    } finally {
      await binding.close();
      for (const name of ["left", "right", "result", "torch"]) {
        if (interpreter.globals.has(name)) interpreter.globals.delete(name);
      }
    }
  }
});

test("Python metadata behavior and semantic error classes match bounded native fixtures", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`import torch\n${oracle.cases[0].source}`);
    for (const fixture of oracle.errors) {
      interpreter.globals.set("expression", fixture.expression);
      await binding.runPythonAsync(`
try:
    eval(expression)
except Exception as error:
    exception_type = type(error).__name__
    exception_text = str(error)
else:
    exception_type = None
    exception_text = 'no exception'
`);
      assert.equal(interpreter.globals.get("exception_type"), fixture.type,
        `${fixture.expression}: ${interpreter.globals.get("exception_text")}`);
    }
    for (const fixture of oracle.metadataCases) {
      const result = interpreter.runPython(fixture.expression);
      try {
        assert.deepEqual(result.toJs(), fixture.value, fixture.expression);
      } finally {
        result.destroy();
      }
    }
    await binding.runPythonAsync(`
for name, value in [('shape', (4,)), ('dtype', torch.float32), ('device', 'cpu')]:
    try:
        setattr(left, name, value)
    except AttributeError:
        pass
    else:
        raise AssertionError('metadata was writable')
`);
    assert.equal(interpreter.runPython("torch._runtime_session.diagnostics().kernelCalls"), 0);
  } finally {
    await binding.close();
    for (const name of ["torch", "left", "right", "result", "expression", "exception_type", "exception_text", "name", "value"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("packaged Python empty views preserve every safe integer boundary", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const binding = await attachPython(interpreter);
  try { await binding.runPythonAsync(pythonViewMetadataChecks(oracle)); }
  finally { await binding.close(); }
});

test("packaged Python view rejection preserves types, range, order and owners", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try { await binding.runPythonAsync(pythonViewBoundaryChecks()); }
  finally { await binding.close(); }
});

test("Python view syntax, shape inference and observation match the pinned oracle", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const binding = await attachPython(interpreter);
  try {
    for (const fixture of oracle.viewCases) {
      await binding.runPythonAsync(`import torch\n${fixture.source}\nobserved = result.tolist()`);
      const metadata = interpreter.runPython(oracle.metadataExpression);
      const observed = interpreter.globals.get("observed");
      try {
        // Python None crosses as undefined; normalize the fixture's JSON null.
        assert.deepEqual(JSON.parse(JSON.stringify(metadata.toJs())), fixture.metadata, fixture.name);
        assert.deepEqual(observed?.toJs ? observed.toJs() : observed, fixture.values, fixture.name);
      } finally { metadata.destroy(); observed?.destroy?.(); }
    }
    await binding.runPythonAsync(`
import gc
base = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.float32)
matrix = base.view(2, 3)
del base
gc.collect()
result = matrix + matrix
flat = result.view(-1)
del result, matrix
gc.collect()
assert flat.tolist() == [2., 4., 6., 8., 10., 12.]
assert not hasattr(flat, 'tolist_async')
for expression in ['flat.view(torch.float32)', 'flat.view(range(6))', 'flat.view(shape=(6,))']:
    try:
        eval(expression)
    except TypeError:
        pass
    else:
        raise AssertionError(expression)
del flat
gc.collect()
`);
  } finally {
    await binding.close();
    for (const name of ["torch", "base", "result", "observed", "gc", "expression"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("Python nested admission rejects malformed trees without importing partial tensors", {
  timeout: 20_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch
cycle = []
cycle.append(cycle)
indirect = [cycle]
class NumericSubclass(int):
    pass
bad_inputs = [cycle, indirect, [[1], [2, 3]], [1, [2]], [[1], 2],
              [[], [1]], [[], [[]]], [1, []], [[], 1],
              {'x': 1}, [None], [[complex(1)]], [[NumericSubclass(1)]],
              iter([1]), [[object()]]]
for data in bad_inputs:
    before = torch._runtime_session.diagnostics()
    try:
        torch.tensor(data, dtype=torch.float32)
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError('accepted malformed input')
    after = torch._runtime_session.diagnostics()
    assert after.liveTensorHandles == before.liveTensorHandles
    assert after.liveTensorValues == before.liveTensorValues
    assert after.liveOperationRecords == before.liveOperationRecords
    assert after.hostToWasmCopies == before.hostToWasmCopies
shared = [1, 2]
tensor = torch.tensor([shared, shared], dtype=torch.float32)
assert tensor.shape == (2, 2)
assert tensor.tolist() == [[1., 2.], [1., 2.]]
for left_data, right_data, expected_shape in [(1, [1], (1,)), ([[1, 2]], [1, 2], (1, 2)), ([], [[]], (1, 0))]:
    left = torch.tensor(left_data, dtype=torch.float32)
    right = torch.tensor(right_data, dtype=torch.float32)
    for operation in (lambda: left + right, lambda: left.add(right), lambda: torch.add(left, right)):
        assert operation().shape == expected_shape
for left_data, right_data in [([1, 2, 3], [1, 2]), ([[1, 2]], [[1, 2, 3]]), ([[], []], [[], [], []])]:
    left = torch.tensor(left_data, dtype=torch.float32)
    right = torch.tensor(right_data, dtype=torch.float32)
    for operation in (lambda: left + right, lambda: left.add(right), lambda: torch.add(left, right)):
        try:
            operation()
        except RuntimeError:
            pass
        else:
            raise AssertionError('accepted incompatible broadcast shapes')
assert torch._runtime_session.diagnostics().kernelCalls == 0
# Traverse deeper than Python's recursion limit, using only one numeric element.
deep = 3
for _ in range(1200):
    deep = [deep]
deep_tensor = torch.tensor(deep, dtype=torch.float32)
assert deep_tensor.shape == (1,) * 1200
observed = (deep_tensor + deep_tensor).tolist()
for _ in range(1200):
    assert type(observed) is list and len(observed) == 1
    observed = observed[0]
assert observed == 6.0
`);
  } finally {
    await binding.close();
    for (const name of ["torch", "cycle", "indirect", "NumericSubclass", "bad_inputs", "data",
      "before", "after", "shared", "tensor", "left_data", "right_data", "left", "right",
      "operation", "expected_shape", "deep", "deep_tensor", "observed", "_"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("Python tensor restrictions, reflected dispatch and input copying fail before invalid work", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch
source = [1.0, 2.0]
left = torch.tensor(source, dtype=torch.float32)
source[0] = 99
right = torch.tensor((3, 4), dtype=torch.float32, device=torch.device('cpu'))
class EqualToAnything:
    def __eq__(self, other):
        return True
class Reflected:
    def __radd__(self, other):
        return 'reflected'
assert left + Reflected() == 'reflected'
assert left.__add__(1) is NotImplemented
for expression in [
    'torch.tensor([1])',
    'torch.tensor(object(), dtype=torch.float32)',
    'torch.tensor([[object()]], dtype=torch.float32)',
    "torch.tensor([1], dtype='float32')",
    "torch.tensor([1], dtype=torch.float32, device='cuda')",
    'torch.tensor([1], dtype=torch.float32, device=EqualToAnything())',
    'torch.device(EqualToAnything())',
    'torch.tensor([1], dtype=torch.float32, requires_grad="yes")',
    'torch.tensor([1], dtype=torch.float32, pin_memory=True)',
    'torch.add(left, 1)',
    'torch.add(left, right, alpha=2)',
    'torch.add(left, right, out=left)',
    '1 + left',
]:
    try:
        eval(expression)
    except (TypeError, RuntimeError):
        pass
    else:
        raise AssertionError('accepted unsupported input: ' + expression)
assert torch._runtime_session.diagnostics().liveTensorHandles == 2
assert torch._runtime_session.diagnostics().liveOperationRecords == 0
assert torch._runtime_session.diagnostics().kernelCalls == 0
`);
    assert.deepEqual(await interpreter.runPython("left._handle").toArray(), new Float32Array([1, 2]));
  } finally {
    await binding.close();
    for (const name of ["torch", "source", "left", "right", "EqualToAnything", "Reflected", "expression"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("translated tensor and gradient failures release their receivers before cyclic GC", async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await runWithoutAutomaticGc(interpreter, binding, `
import torch, weakref
from pyodide.ffi import JsException
def rejected(operation, expected):
    x = torch.tensor([[1., 2.]], dtype=torch.float32, requires_grad=True)
    y = torch.tensor([[3., 4., 5.]], dtype=torch.float32, requires_grad=True)
    try:
        operation(x, y)
    except RuntimeError as error:
        assert isinstance(error.__cause__, JsException)
        assert error.__cause__ is error.__context__
        assert error.__cause__.js_error.code == expected
        return weakref.ref(x)
    raise AssertionError('invalid call accepted')

def check_rejections():
    cases = {
        'add': (torch.add, 'SHAPE_MISMATCH'),
        'mul': (torch.mul, 'SHAPE_MISMATCH'),
        'matmul': (torch.matmul, 'SHAPE_MISMATCH'),
        'compare': (lambda x, y: x > y, 'SHAPE_MISMATCH'),
        'where': (lambda x, y: torch.where(x > 0, x, y), 'SHAPE_MISMATCH'),
        'argmax': (lambda x, y: (x > 0).argmax(0), 'UNSUPPORTED_DTYPE'),
        'index': (lambda x, y: x.index_select(0, y), 'UNSUPPORTED_DTYPE'),
        'inputs': (lambda x, y: x.sum().backward(inputs=(object(),)), 'INVALID_TENSOR'),
        'unused': (lambda x, y: torch.autograd.grad(x.sum(), y), 'UNUSED_INPUT'),
    }
    for name, args in cases.items():
        ref = rejected(*args)
        assert ref() is None, name
check_rejections()
del check_rejections, rejected
`);
    assert.equal(binding.diagnostics().liveTensorHandles, 0);
    assert.equal(binding.diagnostics().liveTensorValues, 0);
  } finally { await binding.close(); }
});

test("untranslated gradient failures preserve traceback frames and release discarded receivers", async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await runWithoutAutomaticGc(interpreter, binding, `
import torch, weakref
from pyodide.ffi import JsException
def closed_gradient(operation):
    x = torch.tensor([2.], dtype=torch.float32, requires_grad=True)
    x._handle.close()
    try:
        raise LookupError('outer')
    except LookupError as outer:
        try:
            operation(x)
        except JsException as error:
            assert error.js_error.code == 'CLOSED_TENSOR'
            assert error.__cause__ is None and error.__context__ is outer
            trace = error.__traceback__
            names = []
            while trace is not None:
                names.append(trace.tb_frame.f_code.co_name)
                trace = trace.tb_next
            assert '_raise_gradient_failure' in names, names
            return weakref.ref(x)
    raise AssertionError('closed tensor accepted')

def check_gradient_rethrows():
    for operation in (lambda x: setattr(x, 'grad', None), lambda x: x.backward(),
                      lambda x: torch.autograd.grad(x, x)):
        ref = closed_gradient(operation)
        assert ref() is None, 'rethrow retained receiver'
check_gradient_rethrows()
del closed_gradient, check_gradient_rethrows
`);
  } finally { await binding.close(); }
});

test("Python wrappers release temporaries, cycles, failed construction and retained tracebacks", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch
import gc
for iteration in range(20):
    result = torch.tensor([1], dtype=torch.float32) + torch.tensor([2], dtype=torch.float32)
    assert torch._runtime_session.diagnostics().liveTensorHandles == 1
    assert torch._runtime_session.diagnostics().liveTensorValues == 3
    del result
    assert torch._runtime_session.diagnostics().liveTensorValues == 0
cycle = [torch.tensor([1], dtype=torch.float32)]
cycle.append(cycle)
del cycle
gc.collect()
assert torch._runtime_session.diagnostics().liveTensorHandles == 0
def fail_with_tensor():
    retained = torch.tensor([1], dtype=torch.float32)
    raise ValueError('retained by traceback')
try:
    fail_with_tensor()
except ValueError as error:
    traceback_owner = error
assert torch._runtime_session.diagnostics().liveTensorHandles == 1
del traceback_owner
assert torch._runtime_session.diagnostics().liveTensorHandles == 0
original_finalizer = torch.finalize
def reject_finalizer(*args):
    raise MemoryError('finalizer registration failed')
torch.finalize = reject_finalizer
try:
    torch.tensor([1], dtype=torch.float32)
except MemoryError:
    pass
else:
    raise AssertionError('failure not propagated')
finally:
    torch.finalize = original_finalizer
assert torch._runtime_session.diagnostics().liveTensorHandles == 0
`);
  } finally {
    await binding.close();
    for (const name of ["torch", "gc", "iteration", "result", "cycle", "fail_with_tensor", "traceback_owner", "original_finalizer", "reject_finalizer"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("Python wrappers keep runtime handle validation and old-session identity", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const external = new RuntimeSession();
  const foreignHandle = external.tensor([1]);
  interpreter.globals.set("foreign_handle", foreignHandle);
  const binding = await attachPython(interpreter);
  let replacement;
  try {
    await binding.runPythonAsync(`
import torch
from pyodide.ffi import JsException
left = torch.tensor([1], dtype=torch.float32)
foreign = torch.Tensor._from_handle(foreign_handle)
try:
    left.add(foreign)
except JsException as error:
    assert error.js_error.code == 'DIFFERENT_SESSION'
else:
    raise AssertionError('foreign handle accepted')
fake = object.__new__(torch.Tensor)
fake._handle = {}
try:
    left.add(fake)
except JsException as error:
    assert error.js_error.code == 'INVALID_TENSOR'
else:
    raise AssertionError('forged handle accepted')
left._handle.close()
for expression in ('left.shape', 'left.dtype', 'left.device', 'left.add(left)'):
    try:
        eval(expression)
    except JsException as error:
        assert error.js_error.code == 'CLOSED_TENSOR'
    else:
        raise AssertionError('closed handle accepted')
old_torch = torch
old_factory = torch.tensor
`);
    await binding.close();
    replacement = await attachPython(interpreter);
    await replacement.runPythonAsync(`
import torch
assert torch is not old_torch
assert torch.float32 is not old_torch.float32 and torch.float16 is not old_torch.float16
assert torch.bfloat16 is not old_torch.bfloat16
assert torch.bool is not old_torch.bool
assert torch.int32 is not old_torch.int32 and torch.int64 is not old_torch.int64
public_symbols = {}
exec("from torch import *", public_symbols)
assert {name: value for name, value in public_symbols.items() if isinstance(value, torch.dtype)} == {
    "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16, "bool": torch.bool,
    "int32": torch.int32, "int64": torch.int64, "int": torch.int32, "long": torch.int64,
}
del public_symbols
class ForeignDType:
    def __hash__(self):
        raise AssertionError("dtype must not be hashed")
    def __eq__(self, _):
        raise AssertionError("dtype must not be compared")
for invalid_dtype in (old_torch.float32, object.__new__(torch.dtype), ForeignDType()):
    try:
        torch.tensor([1], dtype=invalid_dtype)
    except RuntimeError as error:
        assert str(error) == (
            "Tabgrad requires explicit dtype=torch.float32 or torch.float16 or torch.bfloat16 or torch.bool"
            " or torch.int32 or torch.int64."
        )
    else:
        raise AssertionError("noncanonical dtype accepted")
del ForeignDType, invalid_dtype
try:
    old_factory([1], dtype=old_torch.float32)
except JsException as error:
    assert error.js_error.code == 'CLOSED_SESSION'
else:
    raise AssertionError('old factory rebound')
new_tensor = torch.tensor([1], dtype=torch.float32)
assert new_tensor.dtype is torch.float32
assert torch._runtime_session.diagnostics().liveTensorHandles == 1
del left, foreign, fake, old_factory, old_torch
`);
  } finally {
    await replacement?.close();
    await binding.close();
    await external.close();
    for (const name of ["torch", "left", "foreign", "fake", "foreign_handle", "expression", "old_torch", "old_factory", "new_tensor"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("Python buffer import owns only the bounded float32 input and releases its loan", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  let tensor;
  try {
    await binding.runPythonAsync(`
from array import array
import _tabgrad_runtime_bridge as bridge
source = array('f', [99, 1.25, -2.5, 88])
window = memoryview(source)[1:3]
handle = bridge.tensorFromBuffer(window)
window.release()
source[1] = 500
source.append(77)  # A retained buffer export would forbid resizing.
`);
    tensor = interpreter.globals.get("handle");
    assert.ok(tensor instanceof (await import("../../../dist/index.js")).Tensor);
    assert.deepEqual(tensor.shape, [2]);
    assert.deepEqual(await tensor.toArray(), new Float32Array([1.25, -2.5]));
    await binding.runPythonAsync(`
empty = array('f')
empty_handle = bridge.tensorFromBuffer(empty)
empty.append(1)
`);
    const emptyTensor = interpreter.globals.get("empty_handle");
    try {
      assert.deepEqual(await emptyTensor.toArray(), new Float32Array());
    } finally {
      emptyTensor.close();
    }
  } finally {
    tensor?.close();
    await binding.close();
    for (const name of ["source", "window", "handle", "empty", "empty_handle", "bridge"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("Python buffer import rejects unsupported views and closed sessions without retaining exports", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
from array import array
from pyodide.ffi import JsException
import _tabgrad_runtime_bridge as bridge
for format_code in ('i', 'd'):
    source = array(format_code, [1, 2])
    try:
        bridge.tensorFromBuffer(source)
    except JsException as error:
        assert error.js_error.code == 'INVALID_DATA'
    else:
        raise AssertionError('non-float32 buffer accepted')
    source.append(3)
source = array('f', [1, 2, 3, 4])
for window in (memoryview(source)[::2], memoryview(source)[::-1],
               memoryview(source).cast('B').cast('f', (2, 2))):
    try:
        bridge.tensorFromBuffer(window)
    except JsException as error:
        assert error.js_error.code == 'INVALID_DATA'
    else:
        raise AssertionError('unsupported layout accepted')
    finally:
        window.release()
source.append(5)
assert bridge.session.diagnostics().liveTensorHandles == 0
assert bridge.session.diagnostics().backendLoads == 1
assert bridge.session.diagnostics().kernelCalls == 0
`);
    await binding.close();
    interpreter.runPython(`
try:
    bridge.tensorFromBuffer(source)
except JsException as error:
    assert error.js_error.code == 'CLOSED_SESSION'
else:
    raise AssertionError('closed session accepted an import')
source.append(6)
`);
  } finally {
    await binding.close();
    for (const name of ["source", "window", "bridge", "format_code"]) {
      if (interpreter.globals.has(name)) interpreter.globals.delete(name);
    }
  }
});

test("attachment imports built static Python source without polluting host globals", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const globalsBefore = interpreter.runPython("tuple(globals())");
  const binding = await attachPython(interpreter);
  try {
    const globalsAfter = interpreter.runPython("tuple(globals())");
    try {
      assert.deepEqual(globalsAfter.toJs(), globalsBefore.toJs());
    } finally {
      globalsAfter.destroy();
    }
    await binding.runPythonAsync(`
import torch
assert torch.__file__.endswith('/torch/__init__.py')
assert torch._runtime_session is not None
`);
  } finally {
    globalsBefore.destroy();
    await binding.close();
  }
  assert.equal(interpreter.runPython("__import__('importlib.util').util.find_spec('torch') is None"), true);
});

test("attachment rejects unavailable, incompatible and corrupt artifacts before interpreter mutation", {
  timeout: 15_000,
}, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const originalFetch = globalThis.fetch;
  for (const failure of ["missing", "version", "hash", "path"]) {
    const replacement = context.mock.method(globalThis, "fetch", async (url) => {
      if (failure === "missing") return new Response(null, { status: 404 });
      const response = await originalFetch(url);
      if (!String(url).endsWith("manifest.json")) return response;
      const manifest = await response.json();
      if (failure === "version") manifest.bridgeVersion += 1;
      if (failure === "hash") manifest.files[0].sha256 = "0".repeat(64);
      if (failure === "path") manifest.files[0].path = "../escape.py";
      return Response.json(manifest);
    });
    try {
      await assert.rejects(attachPython(interpreter).then(async (unexpected) => {
        await unexpected.close();
      }), { code: "PYTHON_ASSET_INVALID" });
    } finally {
      replacement.mock.restore();
    }
    const binding = await attachPython(interpreter);
    await binding.close();
  }
});

test("attachment refuses cached modules and unimported JavaScript registrations", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  for (const name of ["torch", "_tabgrad_runtime_bridge"]) {
    interpreter.registerJsModule(name, { hostOwned: true });
    try {
      await assert.rejects(attachPython(interpreter).then(async (unexpected) => {
        await unexpected.close();
      }), { code: "PYTHON_INSTALL_FAILED" });
      assert.equal(interpreter.runPython(`__import__('${name}').hostOwned`), true);
    } finally {
      interpreter.unregisterJsModule(name);
      interpreter.runPython(`__import__('sys').modules.pop('${name}', None); None`);
    }
    interpreter.runPython(`__import__('sys').modules['${name}'] = None`);
    try {
      await assert.rejects(attachPython(interpreter).then(async (unexpected) => {
        await unexpected.close();
      }), { code: "PYTHON_INSTALL_FAILED" });
      assert.equal(interpreter.runPython(`'${name}' in __import__('sys').modules`), true);
    } finally {
      interpreter.runPython(`__import__('sys').modules.pop('${name}', None); None`);
    }
  }
});

test("close preserves host replacements and retained modules keep the old closed session", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  await binding.runPythonAsync(`
import torch, sys, types
old_torch = torch
host_module = types.ModuleType('torch')
host_child = types.ModuleType('torch.autograd')
sys.modules['torch.autograd'] = host_child
import importlib
importlib.reload(host_child)
sys.modules['torch'] = host_module
`);
  interpreter.registerJsModule("_tabgrad_runtime_bridge", { hostOwned: true });
  await binding.close();
  try {
    assert.equal(interpreter.runPython("sys.modules['torch'] is host_module"), true);
    assert.equal(interpreter.runPython("sys.modules['torch.autograd'] is host_child"), true);
    interpreter.runPython("sys.modules.pop('_tabgrad_runtime_bridge', None); None");
    assert.equal(interpreter.runPython("__import__('_tabgrad_runtime_bridge').hostOwned"), true);
    assert.throws(() => interpreter.runPython("old_torch._runtime_session.tensor([])"), /closed/i);
  } finally {
    interpreter.unregisterJsModule("_tabgrad_runtime_bridge");
    interpreter.runPython("sys.modules.pop('_tabgrad_runtime_bridge', None); sys.modules.pop('torch'); sys.modules.pop('torch.autograd', None); None");
  }
  const replacement = await attachPython(interpreter);
  try {
    assert.throws(() => interpreter.runPython("old_torch._runtime_session.tensor([])"), /closed/i);
  } finally {
    await replacement.close();
  }
});

test("failed Python import rolls back files, paths, modules and the owned session", {
  timeout: 15_000,
}, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  interpreter.runPython("import os, sys; before_tmp = set(os.listdir('/tmp')); before_path = tuple(sys.path)");
  const source = "from _tabgrad_runtime_bridge import session\nraise RuntimeError('injected import failure')\n";
  const bytes = Buffer.from(source);
  const originalFetch = globalThis.fetch;
  const replacement = context.mock.method(globalThis, "fetch", async (url) => {
    if (String(url).endsWith("torch/__init__.py")) return new Response(bytes);
    const response = await originalFetch(url);
    if (!String(url).endsWith("manifest.json")) return response;
    const manifest = await response.json();
    const file = manifest.files.find((entry) => entry.path === "torch/__init__.py");
    file.byteLength = bytes.length;
    file.sha256 = createHash("sha256").update(bytes).digest("hex");
    return Response.json(manifest);
  });
  const sessionClose = context.mock.method(RuntimeSession.prototype, "close");
  try {
    await assert.rejects(attachPython(interpreter), (error) => {
      assert.equal(error.code, "PYTHON_INSTALL_FAILED");
      assert.match(String(error.cause), /injected import failure/);
      return true;
    });
  } finally {
    replacement.mock.restore();
  }
  assert.equal(sessionClose.mock.callCount(), 1);
  assert.equal(interpreter.runPython("set(os.listdir('/tmp')) == before_tmp and tuple(sys.path) == before_path"), true);
  assert.equal(interpreter.runPython("'torch' not in sys.modules and '_tabgrad_runtime_bridge' not in sys.modules"), true);
  const binding = await attachPython(interpreter);
  await binding.close();
});

for (const replaceChild of [false, true]) {
  test(`failed parent import rolls back acquired children and preserves host state (replacement=${replaceChild})`, {
    timeout: 15_000,
  }, async (context) => {
    const { attachPython } = await import("../../../dist/python.js");
    const interpreter = await getInterpreter();
    interpreter.runPython(`
import os, sys, types
before_tmp = set(os.listdir('/tmp'))
before_path = tuple(sys.path)
host_unrelated = types.ModuleType('host_unrelated')
host_child = types.ModuleType('torch.autograd')
host_added = types.ModuleType('torch.host_added')
host_finder = object()
sys.modules['host_unrelated'] = host_unrelated
`);
    const originalSource = await readFile(new URL("../../../dist/python/torch/__init__.py", import.meta.url), "utf8");
    const source = `${originalSource}
import sys, __main__
assert 'torch.autograd' in sys.modules
__main__.acquired_child = sys.modules['torch.autograd']
# A matching name and even matching origin cannot prove acquisition.
__main__.host_added.__file__ = autograd.__file__
__main__.host_added.__spec__ = autograd.__spec__
sys.modules['torch.host_added'] = __main__.host_added
if ${replaceChild ? "True" : "False"}:
    __main__.host_child.__file__ = autograd.__file__
    __main__.host_child.__spec__ = autograd.__spec__
    sys.modules['torch.autograd'] = __main__.host_child
    import importlib
    importlib.reload(__main__.host_child)
    from pathlib import Path
    __main__.replaced_import_paths = (str(Path(__file__).parent.parent), str(Path(__file__).parent))
    for path in __main__.replaced_import_paths:
        sys.path_importer_cache[path] = __main__.host_finder
raise RuntimeError('injected failure after child import')
`;
    const bytes = Buffer.from(source);
    const originalFetch = globalThis.fetch;
    const replacement = context.mock.method(globalThis, "fetch", async (url) => {
      if (String(url).endsWith("torch/__init__.py")) return new Response(bytes);
      const response = await originalFetch(url);
      if (!String(url).endsWith("manifest.json")) return response;
      const manifest = await response.json();
      const file = manifest.files.find((entry) => entry.path === "torch/__init__.py");
      file.byteLength = bytes.length;
      file.sha256 = createHash("sha256").update(bytes).digest("hex");
      return Response.json(manifest);
    });
    const sessionClose = context.mock.method(RuntimeSession.prototype, "close");
    try {
      await assert.rejects(attachPython(interpreter), (error) => {
        assert.equal(error.code, "PYTHON_INSTALL_FAILED");
        assert.match(String(error.cause), /RuntimeError: injected failure after child import/);
        return true;
      });
      replacement.mock.restore();
      assert.equal(sessionClose.mock.callCount(), 1);
      assert.equal(interpreter.runPython("sys.modules.get('torch.autograd') is not acquired_child"), true);
      assert.equal(interpreter.runPython(replaceChild
        ? "sys.modules.get('torch.autograd') is host_child"
        : "'torch.autograd' not in sys.modules"), true);
      assert.equal(interpreter.runPython("sys.modules.get('host_unrelated') is host_unrelated and sys.modules.get('torch.host_added') is host_added"), true);
      assert.equal(interpreter.runPython("'torch' not in sys.modules and '_tabgrad_runtime_bridge' not in sys.modules"), true);
      assert.equal(interpreter.runPython("set(os.listdir('/tmp')) == before_tmp and tuple(sys.path) == before_path"), true);
      if (replaceChild) {
        assert.equal(interpreter.runPython("all(sys.path_importer_cache.get(path) is host_finder for path in replaced_import_paths)"), true);
      }
      interpreter.runPython("sys.modules.pop('torch.autograd', None); None");
      const binding = await attachPython(interpreter);
      try {
        await binding.runPythonAsync("import torch; assert callable(torch.autograd.grad)");
      } finally {
        await binding.close();
      }
      assert.equal(interpreter.runPython("'torch.autograd' not in sys.modules and 'torch' not in sys.modules"), true);
    } finally {
      replacement.mock.restore();
      interpreter.runPython(`
for name in ('torch.autograd', 'torch.host_added', 'host_unrelated'):
    sys.modules.pop(name, None)
del host_unrelated, host_child, host_added, acquired_child
`);
      if (replaceChild) {
        interpreter.runPython("[sys.path_importer_cache.pop(path, None) for path in replaced_import_paths]; del replaced_import_paths");
      }
      interpreter.runPython("del host_finder");
    }
  });
}

test("cleanup preserves replaced files, equal host paths and importer-cache identities", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  await binding.runPythonAsync(`
import torch, sys
from pathlib import Path
owned_file = Path(torch.__file__)
owned_root = owned_file.parent.parent
host_path = str(owned_root)
sys.path.insert(0, host_path)
host_finder = object()
sys.path_importer_cache[host_path] = host_finder
owned_file.write_text('# host replacement')
`);
  await binding.close();
  try {
    assert.equal(interpreter.runPython("any(entry is host_path for entry in sys.path)"), true);
    assert.equal(interpreter.runPython("owned_file.read_text() == '# host replacement'"), true);
    assert.equal(interpreter.runPython("sys.path_importer_cache.get(host_path) is host_finder"), true);
  } finally {
    interpreter.runPython(`
sys.path[:] = [entry for entry in sys.path if entry is not host_path]
sys.path_importer_cache.pop(host_path, None)
owned_file.unlink()
owned_file.parent.rmdir()
owned_root.rmdir()
`);
  }
});

test("rollback also owns a file when writing fails after creating it", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  interpreter.runPython(`
import os
from pathlib import Path
before_tmp = set(os.listdir('/tmp'))
original_write = Path.write_bytes
def failing_write(self, data):
    original_write(self, data[:4])
    raise OSError('injected partial write')
Path.write_bytes = failing_write
`);
  try {
    await assert.rejects(attachPython(interpreter), { code: "PYTHON_INSTALL_FAILED" });
  } finally {
    interpreter.runPython("Path.write_bytes = original_write");
  }
  assert.equal(interpreter.runPython("set(os.listdir('/tmp')) == before_tmp"), true);
});

test("installed Python packages conflict before any Tabgrad filesystem mutation", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  interpreter.runPython(`
import tempfile, sys, os
from pathlib import Path
host_root = Path(tempfile.mkdtemp(prefix='host-package-'))
(host_root / 'torch.py').write_text('host_owned = True')
sys.path.insert(0, str(host_root))
before_tmp = set(os.listdir('/tmp'))
`);
  try {
    await assert.rejects(attachPython(interpreter), { code: "PYTHON_INSTALL_FAILED" });
    assert.equal(interpreter.runPython("set(os.listdir('/tmp')) == before_tmp"), true);
    assert.equal(interpreter.runPython("'torch' not in sys.modules"), true);
  } finally {
    interpreter.runPython(`
sys.path.remove(str(host_root))
sys.path_importer_cache.pop(str(host_root), None)
(host_root / 'torch.py').unlink()
host_root.rmdir()
`);
  }
});

test("Python rollback preserves both the primary failure and its cleanup failure", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  for (const primaryType of ["ValueError", "KeyboardInterrupt"]) {
    interpreter.runPython(`
import os, sys
from pathlib import Path
before_tmp = set(os.listdir('/tmp'))
before_path = tuple(sys.path)
original_write = Path.write_bytes
original_unlink = Path.unlink
def failing_write(self: Path, data: bytes) -> int:
    original_write(self, data)
    raise ${primaryType}('primary write failure')
def failing_unlink(self: Path, missing_ok: bool = False) -> None:
    original_unlink(self, missing_ok=missing_ok)
    raise OSError('rollback unlink failure')
Path.write_bytes = failing_write
Path.unlink = failing_unlink
`);
    try {
      await assert.rejects(attachPython(interpreter), (error) => {
        assert.equal(error.code, "PYTHON_INSTALL_FAILED");
        const detail = String(error.cause);
        assert.match(detail, /Python installation and rollback failed/);
        assert.match(detail, new RegExp(`${primaryType}: primary write failure`));
        assert.match(detail, /Python installation cleanup failed/);
        assert.match(detail, /OSError: rollback unlink failure/);
        return true;
      });
    } finally {
      interpreter.runPython("Path.write_bytes = original_write; Path.unlink = original_unlink");
    }
    assert.equal(interpreter.runPython("set(os.listdir('/tmp')) == before_tmp and tuple(sys.path) == before_path"), true);
    assert.equal(interpreter.runPython("'torch' not in sys.modules and '_tabgrad_runtime_bridge' not in sys.modules"), true);
    const binding = await attachPython(interpreter);
    await binding.close();
  }
});

test("Python cleanup aggregates filesystem failures and continues releasing owned entries", {
  timeout: 15_000,
}, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const run = interpreter.runPython;
  let namespace;
  context.mock.method(interpreter, "runPython", (source, options) => {
    const result = run(source, options);
    if (source === "{}" && namespace === undefined) namespace = result;
    return result;
  });
  interpreter.runPython("import os, sys; before_tmp = set(os.listdir('/tmp')); before_path = tuple(sys.path)");
  const binding = await attachPython(interpreter);
  try {
    interpreter.runPython(`
original_unlink = Path.unlink
original_rmdir = Path.rmdir
def failing_unlink(self: Path, missing_ok: bool = False) -> None:
    original_unlink(self, missing_ok=missing_ok)
    raise OSError('unlink completed with failure')
def failing_rmdir(self: Path) -> None:
    original_rmdir(self)
    raise OSError('rmdir completed with failure')
Path.unlink = failing_unlink
Path.rmdir = failing_rmdir
try:
    try:
        _installation.close()
    except ExceptionGroup as error:
        assert error.message == 'Python installation cleanup failed'
        assert [str(item) for item in error.exceptions] == [
            'unlink completed with failure',
            'unlink completed with failure',
            'unlink completed with failure',
            'rmdir completed with failure',
            'rmdir completed with failure',
        ]
    else:
        raise AssertionError('cleanup failures were lost')
finally:
    Path.unlink = original_unlink
    Path.rmdir = original_rmdir
assert _installation.files == [] and _installation.directories == []
assert _installation.modules == {} and _installation.registration is None
assert _installation.import_path is None
_installation.close()
`, { globals: namespace });
  } finally {
    await binding.close();
  }
  assert.equal(interpreter.runPython("set(os.listdir('/tmp')) == before_tmp and tuple(sys.path) == before_path"), true);
  assert.equal(interpreter.runPython("'torch' not in sys.modules and '_tabgrad_runtime_bridge' not in sys.modules"), true);
});

test("failed source transfer releases real proxies and permits reattachment", { timeout: 15_000 }, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const run = interpreter.runPython;
  for (const phase of ["population", "assignment"]) {
    const primary = new Error(`injected source ${phase}`);
    const cleanup = new Error("injected source destroy");
    const proxies = [];
    const replacement = context.mock.method(interpreter, "runPython", (source, options) => {
      const result = run(source, options);
      if (source !== "{}") return result;
      const destroy = result.destroy.bind(result);
      const owned = { proxy: result, releases: 0 };
      proxies.push(owned);
      context.mock.method(result, "destroy", () => {
        owned.releases += 1;
        destroy();
        if (proxies.indexOf(owned) === 1) throw cleanup;
      });
      if (proxies.length === 1 && phase === "assignment") {
        const set = result.set.bind(result);
        context.mock.method(result, "set", (key, value) => {
          if (key === "_package_sources") throw primary;
          set(key, value);
        });
      }
      if (proxies.length === 2 && phase === "population") {
        context.mock.method(result, "set", () => { throw primary; });
      }
      return result;
    });
    try {
      await assert.rejects(attachPython(interpreter), (error) => {
        assert.equal(error.code, "PYTHON_INSTALL_FAILED");
        assert.deepEqual(error.cause.errors, [primary, cleanup]);
        return true;
      });
      assert.equal(proxies.length, 2);
      assert.ok(proxies.every((owned) => owned.releases === 1));
    } finally {
      replacement.mock.restore();
    }
    const binding = await attachPython(interpreter);
    try {
      await binding.runPythonAsync("import torch; assert torch.tensor([2.], dtype=torch.float32).shape == (1,)");
    } finally {
      await binding.close();
      if (interpreter.globals.has("torch")) interpreter.globals.delete("torch");
    }
  }
});

for (const afterDeletion of [false, true]) {
  for (const hostChanges of [false, true]) {
    test(`failed attachment finalization retires completed installation (deleted=${afterDeletion}, host=${hostChanges})`, {
      timeout: 15_000,
    }, async (context) => {
      const { attachPython } = await import("../../../dist/python.js");
      const interpreter = await loadPyodide();
      const run = interpreter.runPython;
      const control = await attachPython(interpreter);
      await control.close();
      run(`
import os, sys, types
from pathlib import Path
from _pyodide._importhook import jsfinder
host_sentinel = object()
before_tmp = set(os.listdir('/tmp'))
before_path = tuple(sys.path)
before_cache = set(sys.path_importer_cache)
before_modules = tuple(sys.modules.get(name) for name in ('torch', 'torch.autograd', 'torch.optim', '_tabgrad_runtime_bridge'))
`);
      const primary = new Error("injected finalization failure");
      let injected = false;
      let retirements = 0;
      let oldSession;
      const replacement = context.mock.method(interpreter, "runPython", (source, options) => {
        if (source === "_installation.close()") retirements += 1;
        if (source !== "del _package_sources, _runtime_bridge" || injected) return run(source, options);
        injected = true;
        oldSession = run("__import__('sys').modules['torch']._runtime_session");
        run("old_torch = sys.modules['torch']; original_sentinel = host_sentinel");
        if (hostChanges) {
          run(`
host_module = types.ModuleType('torch.autograd')
sys.modules['torch.autograd'] = host_module
host_file = Path(old_torch.__file__)
host_root = host_file.parent.parent
host_file.write_text('# host replacement')
host_path = str(host_root)
sys.path.insert(0, host_path)
host_finder = __import__('importlib').machinery.FileFinder(str(host_root))
sys.path_importer_cache[host_path] = host_finder
`);
          interpreter.registerJsModule("_tabgrad_runtime_bridge", { hostOwned: true });
        }
        if (afterDeletion) run(source, options);
        throw primary;
      });
      const sessionClose = context.mock.method(RuntimeSession.prototype, "close");
      let binding;
      try {
        await assert.rejects(attachPython(interpreter), (error) => {
          assert.equal(error.code, "PYTHON_INSTALL_FAILED");
          assert.equal(error.cause, primary);
          return true;
        });
        replacement.mock.restore();
        assert.equal(injected, true);
        assert.equal(run("'torch' not in sys.modules and 'torch.optim' not in sys.modules"), true);
        assert.equal(run("'_tabgrad_runtime_bridge' not in jsfinder.jsproxies"), !hostChanges);
        assert.equal(retirements, 1);
        assert.equal(sessionClose.mock.callCount(), 1);
        assert.equal(run("host_sentinel is original_sentinel"), true);
        assert.throws(() => oldSession.tensor([]), (error) => error.code === "CLOSED_SESSION");
        assert.throws(() => run("old_torch._runtime_session.tensor([])"), /closed/i);
        if (hostChanges) {
          assert.equal(run(`(
sys.modules['torch.autograd'] is host_module and
host_file.read_text() == '# host replacement' and
any(entry is host_path for entry in sys.path) and
sys.path_importer_cache[host_path] is host_finder
)`), true);
          run("sys.modules.pop('_tabgrad_runtime_bridge', None); None");
          assert.equal(run("__import__('_tabgrad_runtime_bridge').hostOwned"), true);
          interpreter.unregisterJsModule("_tabgrad_runtime_bridge");
          run(`
sys.modules.pop('_tabgrad_runtime_bridge', None)
sys.modules.pop('torch.autograd')
sys.path[:] = [entry for entry in sys.path if entry is not host_path]
sys.path_importer_cache.pop(host_path)
host_file.unlink()
host_file.parent.rmdir()
host_root.rmdir()
`);
        }
        assert.equal(run(`(
tuple(sys.modules.get(name) for name in ('torch', 'torch.autograd', 'torch.optim', '_tabgrad_runtime_bridge')) == before_modules and
'_tabgrad_runtime_bridge' not in jsfinder.jsproxies and
set(os.listdir('/tmp')) == before_tmp and tuple(sys.path) == before_path and
set(sys.path_importer_cache) == before_cache
)`), true);
        binding = await attachPython(interpreter);
        await binding.runPythonAsync("import torch; assert torch._runtime_session is not old_torch._runtime_session; assert torch.tensor([2.], dtype=torch.float32).shape == (1,)");
        await binding.close();
        assert.equal(sessionClose.mock.callCount(), 2);
        assert.throws(() => oldSession.tensor([]), (error) => error.code === "CLOSED_SESSION");
      } finally {
        replacement.mock.restore();
        await binding?.close();
      }
    });
  }
}

test("failed attachment finalization retains every independent cleanup cause", { timeout: 15_000 }, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await loadPyodide();
  const run = interpreter.runPython;
  const failures = ["finalization", "retirement", "clear", "destroy", "session"].map((phase) => new Error(phase));
  const events = [];
  let dictionaries = 0;
  let injected = false;
  const replacement = context.mock.method(interpreter, "runPython", (source, options) => {
    if (source === "del _package_sources, _runtime_bridge" && !injected) {
      injected = true;
      events.push("finalization");
      throw failures[0];
    }
    const result = run(source, options);
    if (source === "{}" && dictionaries++ === 0) {
      const destroy = result.destroy.bind(result);
      context.mock.method(result, "destroy", () => {
        events.push("destroy");
        destroy();
        throw failures[3];
      });
    }
    if (source === "_installation.close()" || source === "globals().clear()") {
      const retiring = source === "_installation.close()";
      events.push(retiring ? "retirement" : "clear");
      throw failures[retiring ? 1 : 2];
    }
    return result;
  });
  const close = RuntimeSession.prototype.close;
  context.mock.method(RuntimeSession.prototype, "close", async function () {
    events.push("session");
    await close.call(this);
    throw failures[4];
  });
  await assert.rejects(attachPython(interpreter), (error) => {
    assert.ok(error instanceof AggregateError);
    const [installation, session] = error.errors;
    assert.equal(session, failures[4]);
    assert.equal(installation.code, "PYTHON_INSTALL_FAILED");
    assert.ok(installation.cause instanceof AggregateError);
    const [primary, cleanup] = installation.cause.errors;
    assert.equal(primary, failures[0]);
    const [retirement, namespace] = cleanup.errors;
    assert.equal(retirement, failures[1]);
    assert.deepEqual(namespace.errors, failures.slice(2, 4));
    return true;
  });
  replacement.mock.restore();
  assert.deepEqual(events, ["finalization", "retirement", "clear", "destroy", "session"]);
  assert.equal(run("'torch' not in __import__('sys').modules and '_tabgrad_runtime_bridge' not in __import__('_pyodide._importhook', fromlist=['jsfinder']).jsfinder.jsproxies"), true);
});

test("repeated attachments release bootstrap proxies and filesystem/import bookkeeping", {
  timeout: 15_000,
}, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const originalRun = interpreter.runPython;
  const destructions = [];
  context.mock.method(interpreter, "runPython", (source, options) => {
    const result = originalRun(source, options);
    if (source === "{}") destructions.push({ proxy: result, destroy: context.mock.method(result, "destroy") });
    return result;
  });
  interpreter.runPython("import os, sys; before_tmp = set(os.listdir('/tmp')); before_path = tuple(sys.path); before_cache = set(sys.path_importer_cache)");
  for (let iteration = 0; iteration < 20; iteration += 1) {
    const binding = await attachPython(interpreter);
    const [namespace, payload] = destructions.slice(iteration * 2);
    assert.notEqual(namespace.proxy, payload.proxy);
    assert.equal(namespace.destroy.mock.callCount(), 0);
    assert.equal(payload.destroy.mock.callCount(), 1);
    assert.equal(namespace.proxy.has("_package_sources"), false);
    assert.equal(namespace.proxy.has("_runtime_bridge"), false);
    await binding.close();
    assert.equal(namespace.destroy.mock.callCount(), 1);
    assert.equal(payload.destroy.mock.callCount(), 1);
  }
  assert.equal(destructions.length, 40);
  assert.ok(destructions.every(({ destroy }) => destroy.mock.callCount() === 1));
  assert.equal(interpreter.runPython("set(os.listdir('/tmp')) == before_tmp and tuple(sys.path) == before_path"), true);
  assert.equal(interpreter.runPython("set(sys.path_importer_cache) == before_cache"), true);
});

test("close releases the installation object without waiting for cyclic garbage collection", {
  timeout: 15_000,
}, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const run = interpreter.runPython;
  let namespace;
  context.mock.method(interpreter, "runPython", (source, options) => {
    const result = run(source, options);
    if (source === "{}" && namespace === undefined) namespace = result;
    return result;
  });
  const binding = await attachPython(interpreter);
  const reference = interpreter.runPython("__import__('weakref').ref(_installation)", { globals: namespace });
  interpreter.globals.set("installation_reference", reference);
  reference.destroy();
  try {
    await binding.close();
    assert.equal(interpreter.runPython("installation_reference() is None"), true);
  } finally {
    interpreter.runPython("del installation_reference");
    await binding.close();
  }
});

test("close reports session and installation failures without losing either error", {
  timeout: 15_000,
}, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  const sessionFailure = new Error("injected session close failure");
  const close = RuntimeSession.prototype.close;
  context.mock.method(RuntimeSession.prototype, "close", async function () {
    await close.call(this);
    throw sessionFailure;
  });
  const run = interpreter.runPython;
  context.mock.method(interpreter, "runPython", (source, options) => {
    const result = run(source, options);
    if (source === "_installation.close()") throw new Error("injected installation close failure");
    return result;
  });
  await assert.rejects(binding.close(), (error) => {
    assert.ok(error instanceof AggregateError);
    assert.equal(error.errors[0], sessionFailure);
    assert.match(String(error.errors[1]), /injected installation close failure/);
    return true;
  });
});

for (const shadow of ["0", "lambda: shadowed_host_namespace"]) {
  test(`attachment owns its namespace when host dict is ${shadow}`, {
    timeout: 15_000,
  }, async () => {
    const { attachPython } = await import("../../../dist/python.js");
    const interpreter = await getInterpreter();
    interpreter.runPython(`
shadowed_host_namespace = {'sentinel': 42}
dict = ${shadow}
shadowed_dict = dict
`);
    let binding;
    try {
      binding = await attachPython(interpreter);
      assert.equal(interpreter.runPython(
        "dict is shadowed_dict and shadowed_host_namespace == {'sentinel': 42}",
      ), true);
      await binding.close();
      assert.equal(interpreter.runPython(
        "dict is shadowed_dict and shadowed_host_namespace == {'sentinel': 42}",
      ), true);
    } finally {
      await binding?.close();
      interpreter.runPython("del dict, shadowed_dict, shadowed_host_namespace");
    }
  });
}

test("managed Python scripts preserve host globals and close leaves the interpreter usable", {
  timeout: 15_000,
}, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const sessionClose = context.mock.method(RuntimeSession.prototype, "close");
  interpreter.runPython("host_value = 40");
  const binding = await attachPython(interpreter);
  try {
    assert.equal(await binding.runPythonAsync("answer = host_value + 2; answer"), undefined);
    await binding.runPythonAsync("assert answer == 42");
  } finally {
    await binding.close();
  }
  assert.equal(interpreter.runPython("answer + 1"), 43);
  await binding.close();
  assert.equal(sessionClose.mock.callCount(), 1);
  await assert.rejects(binding.runPythonAsync("host_value = -1"), {
    code: "CLOSED_PYTHON_BINDING",
  });
  assert.equal(interpreter.runPython("host_value"), 40);
});

test("a managed script releases the owned proxy of an unexported Python result", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import weakref
class ScriptResult:
    pass
script_result = ScriptResult()
script_result_ref = weakref.ref(script_result)
script_result
`);
    assert.equal(interpreter.runPython("del script_result; script_result_ref() is None"), true);
  } finally {
    await binding.close();
  }
});

test("close waits for the accepted Python script before closing its session", {
  timeout: 15_000,
}, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const entered = Promise.withResolvers();
  const gate = Promise.withResolvers();
  interpreter.registerJsModule("_binding_test_gate", {
    entered: () => entered.resolve(),
    gate: gate.promise,
  });
  const sessionClose = context.mock.method(RuntimeSession.prototype, "close");
  const binding = await attachPython(interpreter);
  const running = binding.runPythonAsync(`
from _binding_test_gate import entered, gate
entered()
await gate
finished_before_close = True
`);
  try {
    await entered.promise;
    const closing = binding.close();
    assert.equal(binding.close(), closing);
    assert.equal(sessionClose.mock.callCount(), 0);
    await assert.rejects(binding.runPythonAsync("raise AssertionError('late entry')"), {
      code: "CLOSED_PYTHON_BINDING",
    });
  } finally {
    gate.resolve();
    await running;
    await binding.close();
    interpreter.unregisterJsModule("_binding_test_gate");
    interpreter.runPython("import sys; sys.modules.pop('_binding_test_gate', None); None");
  }
  assert.equal(sessionClose.mock.callCount(), 1);
  assert.equal(interpreter.runPython("finished_before_close"), true);
});

test("managed entry rejects overlap and recovers after a Python exception", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  interpreter.runPython("overlap_entered = False");
  const binding = await attachPython(interpreter);
  const first = binding.runPythonAsync("pass");
  try {
    await assert.rejects(binding.runPythonAsync("overlap_entered = True"), {
      code: "PYTHON_ENTRY_BUSY",
    });
    await first;
    assert.equal(interpreter.runPython("overlap_entered"), false);
    await assert.rejects(binding.runPythonAsync("raise ValueError('script failure')"), /ValueError: script failure/);
    await binding.runPythonAsync("assert not overlap_entered");
  } finally {
    await first;
    await binding.close();
  }
});

test("attachment is exclusive until close and old bindings never become active again", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const pending = attachPython(interpreter);
  try {
    await assert.rejects(attachPython(interpreter).then(async (unexpected) => {
      await unexpected.close();
    }), { code: "PYTHON_ALREADY_ATTACHED" });
    const binding = await pending;
    await assert.rejects(attachPython(interpreter).then(async (unexpected) => {
      await unexpected.close();
    }), { code: "PYTHON_ALREADY_ATTACHED" });
    await binding.close();
    const replacement = await attachPython(interpreter);
    try {
      await replacement.runPythonAsync("reattachment_value = 7");
      await assert.rejects(binding.runPythonAsync("reattachment_value = -1"), {
        code: "CLOSED_PYTHON_BINDING",
      });
      assert.equal(interpreter.runPython("reattachment_value"), 7);
    } finally {
      await replacement.close();
    }
  } finally {
    await (await pending).close();
  }
});

test("attachment rejects unsupported Pyodide before creating a runtime session", async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const sessionClose = context.mock.method(RuntimeSession.prototype, "close");
  for (const invalid of [null, undefined, 42, { version: "0.0.0" }, { version: "314.0.6" }]) {
    await assert.rejects(attachPython(invalid).then(async (unexpected) => {
      await unexpected.close();
    }), { code: "UNSUPPORTED_PYODIDE" });
  }
  assert.equal(sessionClose.mock.callCount(), 0);
});

test("close drains a failing accepted script without taking its error from the caller", {
  timeout: 15_000,
}, async (context) => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const sessionClose = context.mock.method(RuntimeSession.prototype, "close");
  const binding = await attachPython(interpreter);
  const running = binding.runPythonAsync("raise ValueError('accepted failure')");
  const rejected = assert.rejects(running, /ValueError: accepted failure/);
  const closing = binding.close();
  await rejected;
  await closing;
  assert.equal(sessionClose.mock.callCount(), 1);
  const replacement = await attachPython(interpreter);
  await replacement.close();
});

test("managed results do not destroy a host-owned JavaScript object", {
  timeout: 15_000,
}, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  let destructions = 0;
  const value = { destroy() { destructions += 1; } };
  interpreter.registerJsModule("_binding_test_result", { value });
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync("from _binding_test_result import value; value");
    assert.equal(destructions, 0);
  } finally {
    await binding.close();
    interpreter.unregisterJsModule("_binding_test_result");
    interpreter.runPython("import sys; sys.modules.pop('_binding_test_result', None); None");
  }
});

test("Python managed copy completes after previous view-history retirement fails", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const { WebAssemblyCpuBackend } = await import("../../../dist/backends/cpu/cpu-backend.js");
  const interpreter = await getInterpreter();
  const release = WebAssemblyCpuBackend.prototype.release;
  const fault = new Error("controlled previous view-history retirement failure");
  let armed = false, faults = 0;
  interpreter.registerJsModule("_copy_retirement_test", { arm() { armed = true; } });
  const binding = await attachPython(interpreter);
  WebAssemblyCpuBackend.prototype.release = function (allocation) {
    release.call(this, allocation);
    if (armed) { armed = false; faults += 1; throw fault; }
  };
  try {
    await binding.runPythonAsync(`
import torch, gc
from _copy_retirement_test import arm
def check_copy_retirement():
    p = torch.tensor([2.], dtype=torch.float32, requires_grad=True)
    x = torch.tensor([3.], dtype=torch.float32, requires_grad=True)
    base = x*x
    destination = base.view(1)
    assert base.tolist() == [9.]
    del x
    gc.collect()
    p.grad = base
    optimizer = torch.optim.SGD([p], lr=0.1)
    optimizer.zero_grad(set_to_none=False)
    p.grad = None
    promotion = torch.tensor([4.], dtype=torch.float32, requires_grad=True)
    assert base.copy_(promotion) is base
    assert base.tolist() == [4.]
    source = torch.tensor([5.], dtype=torch.float32, requires_grad=True)
    arm()
    try:
        destination.copy_(source)
    except RuntimeError as error:
        assert "controlled previous view-history retirement failure" in str(error)
        assert error.__cause__ is not None
    else:
        raise AssertionError("The injected cleanup failure must reach Python")
    assert destination.tolist() == [5.]
    del source, destination
    gc.collect()
    assert base.tolist() == [5.]
check_copy_retirement()
gc.collect()
assert torch._runtime_session.diagnostics().liveTensorHandles == 0
`);
    assert.equal(faults, 1);
    const session = interpreter.runPython("torch._runtime_session");
    await binding.close();
    assert.equal(session.diagnostics().liveTensorValues, 0);
    assert.equal(session.diagnostics().liveRequestLeases, 0);
    assert.equal(session.diagnostics().liveAllocationBytes, 0);
  } finally {
    armed = false;
    WebAssemblyCpuBackend.prototype.release = release;
    await binding.close();
    interpreter.unregisterJsModule("_copy_retirement_test");
    interpreter.runPython("[globals().pop(name, None) for name in ('check_copy_retirement', 'torch', 'gc', 'arm')]; import sys; sys.modules.pop('_copy_retirement_test', None); None");
  }
});

test("Python reset-view copy rejection preserves translated error cause", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch, gc
def check_reset_view_rejection():
    p = torch.tensor([2.], dtype=torch.float32, requires_grad=True)
    x = torch.tensor([3.], dtype=torch.float32, requires_grad=True)
    base = x*x
    destination = base.view(1)
    p.grad = base
    optimizer = torch.optim.SGD([p], lr=0.01)
    optimizer.zero_grad(set_to_none=False)
    assert not base.requires_grad and destination.requires_grad
    source = torch.tensor([5.], dtype=torch.float32, requires_grad=True)
    try:
        destination.copy_(source)
    except RuntimeError as error:
        assert error.__cause__.js_error.code == 'INPLACE_GRADIENT'
    else:
        raise AssertionError('Active reset-view copy must be rejected')
    assert base.tolist() == destination.tolist() == [0.]
check_reset_view_rejection()
gc.collect()
assert torch._runtime_session.diagnostics().liveTensorHandles == 0
`);
  } finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('check_reset_view_rejection', 'torch', 'gc')]; None");
  }
});

test("Python persistent CPU copies match pinned native workflows and binding", { timeout: 20_000 }, async (context) => {
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    for (const fixture of oracle.copyCases) {
      await context.test(fixture.name, async () => {
        await binding.runPythonAsync(`
import torch, json, gc
def check_copy_fixture():
${fixture.source.trimEnd().split("\n").map((line) => `    ${line}`).join("\n")}
    assert report == json.loads(${JSON.stringify(JSON.stringify(fixture.expected))}), ${JSON.stringify(fixture.name)}
check_copy_fixture()
gc.collect()
`);
      });
    }
  } finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('check_copy_fixture', 'torch', 'json', 'gc')]; None");
  }
});

test("Python backward slots preserve canonical live wrappers and native valid calling forms", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch, gc
async def check_backward_identity():
    x = torch.tensor([2., 3.], dtype=torch.float32, requires_grad=True)
    assert x.grad is None
    assert (x*x).sum().backward() is None
    g = x.grad
    assert x.grad is g
    assert g.tolist() == [4., 6.]
    (x*x).sum().backward(None, 0, 0, {'x': x})
    assert x.grad is g and g.tolist() == [8., 12.]
    assigned = torch.tensor([10., 20.], dtype=torch.float32, requires_grad=True)
    x.grad = assigned
    assert x.grad is assigned
    (x+x).sum().backward(inputs=(value for value in [x, x]))
    assert x.grad is assigned and assigned.requires_grad
    assert assigned.tolist() == [12., 22.]
    x.grad = None
    assert x.grad is None and assigned.tolist() == [12., 22.]
await check_backward_identity()
gc.collect()
assert torch._runtime_session.diagnostics().liveTensorHandles == 0
`);
  } finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('check_backward_identity', 'torch', 'gc')]; None");
  }
});

test("Python unretained nonleaf grad reads preserve native warning category", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch, warnings
def check_gradient_warnings():
    x=torch.tensor([2.],dtype=torch.float32,requires_grad=True)
    mid=x+x
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        assert mid.grad is None
        assert [type(w.message).__name__ for w in captured] == ['UserWarning']
    mid.sum().backward(inputs=[mid])
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        assert mid.grad.tolist() == [1.]
        assert len(captured) == 0
check_gradient_warnings()
`);
  } finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('check_gradient_warnings', 'torch', 'warnings')]; None");
  }
});

test("Python backward matches all frozen native call and state transitions", { timeout: 20_000 }, async () => {
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const binding = await attachPython(interpreter);
  try {
    for (const fixture of oracle.backwardCases) await binding.runPythonAsync(pythonBackwardChecks({ backwardCases: [fixture] }));
  } finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('check_backward_fixture', 'torch', 'json', 'gc')]; None");
  }
});

test('real Python wrapper drop, strong endpoints, rooted cycles and repeated reset', { timeout: 20_000 }, async () => {
  const { attachPython } = await import('../../../dist/python.js');
  const interpreter = await getInterpreter(); const binding = await attachPython(interpreter);
  try { await binding.runPythonAsync(pythonBackwardLifetimeChecks); }
  finally { await binding.close(); }
});

test('real Python managed completion delivers dropped backward failure once', { timeout: 20_000 }, async () => {
  const { attachPython } = await import('../../../dist/python.js');
  const { WebAssemblyCpuBackend } = await import('../../../dist/backends/cpu/cpu-backend.js');
  const { checkPythonBackwardFaults } = await import('../../browser/helpers/backward-lifetime.mjs');
  const interpreter = await getInterpreter(); const binding = await attachPython(interpreter);
  try { await checkPythonBackwardFaults(binding, WebAssemblyCpuBackend); }
  finally { await binding.close(); }
});

test('real Python public gradient views retain failed acquisition qualification', { timeout: 20_000 }, async () => {
  const { attachPython } = await import('../../../dist/python.js');
  const { WebAssemblyCpuBackend } = await import('../../../dist/backends/cpu/cpu-backend.js');
  const { checkPythonBackwardAliasFault } = await import('../../browser/helpers/backward-lifetime.mjs');
  const binding = await attachPython(await getInterpreter());
  try { await checkPythonBackwardAliasFault(binding, WebAssemblyCpuBackend); }
  catch (error) {
    throw new Error([String(error), ...(error.errors ?? []).map(String)].join('\n'), { cause: error });
  }
  finally { await binding.close(); }
});

test('Python backward invalid target installs earlier retention, while seed-shape rejection does not', { timeout: 20_000 }, async () => {
  const { attachPython } = await import('../../../dist/python.js');
  const interpreter = await getInterpreter(); const binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch, gc, warnings
def setup_order_controls():
    for kind in ('invalid-target', 'seed-shape', 'create-none'):
        x=torch.tensor([2.,3.],dtype=torch.float32,requires_grad=True)
        mid=x+x;out=mid.sum()
        try:
            if kind=='invalid-target':out.backward(inputs=[mid,1])
            elif kind=='seed-shape':out.backward(torch.tensor([1.,1.],dtype=torch.float32),inputs=[mid])
            else:out.backward(create_graph=None,inputs=[mid])
        except (RuntimeError,TypeError):pass
        else:raise AssertionError('invalid setup accepted')
        out.backward()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert (None if mid.grad is None else mid.grad.tolist()) == ([1.,1.] if kind=='invalid-target' else None),kind
setup_order_controls()
gc.collect()
`);
  } finally { await binding.close(); }
});

test('actual Python finalization routes fallible release to session cleanup', { timeout: 20_000 }, async () => {
  const { attachPython } = await import('../../../dist/python.js');
  const { WebAssemblyCpuBackend } = await import('../../../dist/backends/cpu/cpu-backend.js');
  const { checkPythonFinalizationFault } = await import('../../browser/helpers/backward-lifetime.mjs');
  const interpreter = await getInterpreter(); const binding = await attachPython(interpreter);
  await checkPythonFinalizationFault(binding, WebAssemblyCpuBackend);
});


test("Python functional result identity matches native repeated targets", { timeout: 20_000 }, async () => {
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
  try { await binding.runPythonAsync(pythonFunctionalIdentityChecks(oracle)); }
  finally { await binding.close(); interpreter.runPython("[globals().pop(name, None) for name in ('torch','json','gc','check_functional_identity')]; None"); }
});


test("Python repeated gradient conversion retires every occurrence after independent close failures", { timeout: 20_000 }, async context => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
  let enabled = false, closes = 0;
  const original = Tensor.prototype.close;
  const admit = PythonRuntimeBridge.prototype.grad;
  context.mock.method(PythonRuntimeBridge.prototype, "grad", function (...args) {
    const handles = admit.apply(this, args); enabled = true; return handles;
  });
  context.mock.method(Tensor.prototype, "close", function () {
    const result = original.call(this);
    if (enabled && ++closes <= 2) throw new Error("controlled occurrence close failure " + closes);
    return result;
  });
  interpreter.registerJsModule("_identity_failure", { deactivate: () => { enabled = false; }, count: () => closes });
  try {
    await runWithoutAutomaticGc(interpreter, binding, `
import torch, gc, weakref, _identity_failure
def check_occurrence_cleanup():
    x = torch.tensor([2.,3.], dtype=torch.float32, requires_grad=True)
    loss = (x*x).sum()
    failed = False
    try:
        result = torch.autograd.grad(loss, (x,x,x))
    except BaseExceptionGroup as error:
        failed = True
        assert len(error.exceptions) >= 2
        assert error.args[1] == list(error.exceptions)
        assert 'controlled occurrence close failure 1' in str(error.exceptions[0])
        assert 'controlled occurrence close failure 2' in str(error.exceptions[1])
    finally:
        _identity_failure.deactivate()
    assert failed, 'unused repeated handles were not retired during conversion'
    assert _identity_failure.count() >= 4, 'later handles were not independently retired'
    return weakref.ref(loss)
ref = check_occurrence_cleanup()
assert ref() is None, 'grouped close errors retained the loss'
del ref
gc.collect()
d = torch._runtime_session.diagnostics()
assert d.liveTensorHandles == 0 and d.liveTensorValues == 0 and d.liveSavedValues == 0
`);
  } finally { enabled = false; await binding.close(); interpreter.unregisterJsModule("_identity_failure");
    interpreter.runPython("[globals().pop(name, None) for name in ('torch','gc','_identity_failure','check_occurrence_cleanup','d')]; None"); }
});


test("Python repeated gradient wrapper construction failure closes converted and remaining handles", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
  try { await runWithoutAutomaticGc(interpreter, binding, `
import torch, gc, weakref
from pyodide.ffi import JsException
def check_identity_constructor(position):
    x = torch.tensor([2.,3.], dtype=torch.float32, requires_grad=True)
    y = torch.tensor([5.,7.], dtype=torch.float32, requires_grad=True)
    loss = (x*y).sum()
    previous = torch.finalize
    converted = []
    def failing_finalizer(value, *args, **kwargs):
        converted.append(value)
        if len(converted) == position: raise LookupError('wrapper constructor sentinel')
        return previous(value, *args, **kwargs)
    torch.finalize = failing_finalizer
    try:
        try: torch.autograd.grad(loss, (x,x,y))
        except LookupError as error: assert str(error) == 'wrapper constructor sentinel'
        else: raise AssertionError('construction failure was hidden')
    finally: torch.finalize = previous
    for value in converted:
        try: value.shape
        except JsException as error: assert error.js_error.code == 'CLOSED_TENSOR'
        else: raise AssertionError('partially converted handle remains open')
    return weakref.ref(loss)
for position in (1,2):
    ref = check_identity_constructor(position)
    assert ref() is None, 'conversion retained the loss'
    del ref
    gc.collect()
    d = torch._runtime_session.diagnostics()
    assert d.liveTensorHandles == 0 and d.liveTensorValues == 0 and d.liveSavedValues == 0
`); } finally { await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch','gc','JsException','check_identity_constructor','position','d')]; None"); }
});


test("Python where retires the whole coordinate group if tuple conversion fails", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
  try { await runWithoutAutomaticGc(interpreter, binding, `
import torch, gc, weakref
def check_coordinate_group(position):
    condition = torch.tensor([[[True, False], [False, True]]], dtype=torch.bool)
    expected = ((0, 0), (0, 1), (0, 1))
    result = torch.where(condition=condition)
    assert isinstance(result, tuple) and tuple(tuple(axis.tolist()) for axis in result) == expected
    del result
    gc.collect()
    before = torch._runtime_session.diagnostics()
    previous = torch.finalize
    converted = 0
    def failing_finalizer(value, *args, **kwargs):
        nonlocal converted
        converted += 1
        if converted == position:
            raise LookupError('coordinate wrapper sentinel')
        return previous(value, *args, **kwargs)
    torch.finalize = failing_finalizer
    try:
        try: torch.where(condition)
        except LookupError as error: assert str(error) == 'coordinate wrapper sentinel'
        else: raise AssertionError('coordinate wrapping failure was hidden')
    finally: torch.finalize = previous
    # Check while the input is live, before any session close could hide a leak.
    after = torch._runtime_session.diagnostics()
    assert after.liveTensorHandles == before.liveTensorHandles
    assert after.liveAllocationBytes == before.liveAllocationBytes
    return weakref.ref(condition)
for fault in (1, 2, 3):
    ref = check_coordinate_group(fault)
    assert ref() is None, 'conversion retained the condition'
    del ref
`); } finally { await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch','gc','check_coordinate_group','fault')]; None"); }
});

test("Python shared gradient identity preserves native distinct targets, seeds and mutation groups", { timeout: 20_000 }, async () => {
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
  try { await binding.runPythonAsync(pythonSharedGradientIdentityChecks(oracle)); }
  finally { await binding.close(); interpreter.runPython("[globals().pop(name, None) for name in ('torch','json','gc','check_shared_gradient_identity','identity_report','filled')]; None"); }
});

test("Python cold grad conversion owns a lease and cannot retire a caller exposure", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
  const host = [];
  try {
    await binding.runPythonAsync("import torch, gc\np = torch.tensor([2.,3.], dtype=torch.float32, requires_grad=True)");
    const session = interpreter.runPython("torch._runtime_session"), p = interpreter.runPython("p._handle");
    const output = p.mul(p), seed = session.tensor([1,2]); host.push(output, seed);
    const results = session.grad(output, [p,p], seed); host.push(...results);
    p.grad = results[0];
    await binding.runPythonAsync(`
previous_finalizer = torch.finalize
def failing_finalizer(*args, **kwargs):
    raise LookupError('cold grad constructor sentinel')
torch.finalize = failing_finalizer
try:
    try: p.grad
    except LookupError as error: assert str(error) == 'cold grad constructor sentinel'
    else: raise AssertionError('constructor failure was lost')
finally:
    torch.finalize = previous_finalizer
`);
    assert.deepEqual(results[0].shape, [2], "conversion did not own the caller's canonical handle");
    assert.deepEqual(results[1].shape, [2]); assert.deepEqual(seed.shape, [2]);
    assert.equal(p.grad, results[0], "JavaScript property canonical exposure is preserved");
    await binding.runPythonAsync("p.grad = None\ndel p\ngc.collect()");
  } finally {
    for (const handle of host.reverse()) handle.close();
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch','gc','p','previous_finalizer','failing_finalizer')]; None");
  }
});

for (const outcome of ["failure", "close-canonical"]) {
  test(`Python gradient reuse resolves additional writers and rechecks exposure (${outcome})`, { timeout: 20_000 }, async context => {
    const { attachPython } = await import("../../../dist/python.js");
    const { WebAssemblyCpuBackend } = await import("../../../dist/backends/cpu/cpu-backend.js");
    const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
    const fault = new Error("gradient writer sentinel"); let executions = 0;
    const execute = WebAssemblyCpuBackend.prototype.execute;
    const { ExecutionTicket } = await import("../../../dist/execution/execution-ticket.js");
    interpreter.registerJsModule("_gradient_writer", { isFault: error => {
      const pending = [error], seen = new Set();
      while (pending.length !== 0) {
        const current = pending.pop();
        if (current === fault) return true;
        if (current == null || seen.has(current)) continue;
        seen.add(current);
        if (current.cause !== undefined) pending.push(current.cause);
        if (Array.isArray(current.errors)) pending.push(...current.errors);
      }
      return false;
    } });
    try {
      await binding.runPythonAsync(`
import torch, gc
from _gradient_writer import isFault
x = torch.tensor([2.,3.], dtype=torch.float32, requires_grad=True)
y = torch.tensor([4.,5.], dtype=torch.float32, requires_grad=True)
seed = torch.tensor([7.,9.], dtype=torch.float32)
root = x+y
input = torch.tensor([10.,20.], dtype=torch.float32)
source = input+input
`);
      const session = interpreter.runPython("torch._runtime_session"), seed = interpreter.runPython("seed._handle");
      const before = session.diagnostics().wasmToHostCopies;
      const replacement = context.mock.method(WebAssemblyCpuBackend.prototype, "execute", function (...args) {
        executions += 1;
        if (outcome === "failure") throw fault;
        const result = execute.apply(this, args);
        return new ExecutionTicket(() => Promise.resolve(result).then(value => { seed.close(); return value; }),
          Promise.resolve(), { read() { seed.close(); return result; }, isDrained: () => true });
      });
      await binding.runPythonAsync(`
with torch.no_grad(): root.copy_(source)
try:
    gradients = torch.autograd.grad(root, (x,y), seed)
except Exception as error:
    assert ${outcome === "failure" ? "True" : "False"}
    assert isFault(error.js_error)
    assert seed.tolist() == [7.,9.]
else:
    assert ${outcome === "close-canonical" ? "True" : "False"}, 'writer failure was lost by returning seed'
    assert gradients[0] is gradients[1]
    assert gradients[0] is not seed
    assert gradients[0].shape == (2,)
`);
      replacement.mock.restore();
      assert.equal(executions, 1, "only the prerequisite numerical source executes");
      assert.equal(session.diagnostics().wasmToHostCopies, before, "coalescing completion did not read gradient payload");
      await binding.runPythonAsync("del x,y,seed,root,input,source\nglobals().pop('gradients',None)\ngc.collect()");
      assert.equal(session.diagnostics().liveTensorHandles, 0);
    } finally {
      context.mock.restoreAll(); await binding.close(); interpreter.unregisterJsModule("_gradient_writer");
      interpreter.runPython("[globals().pop(name, None) for name in ('torch','gc','isFault','gradients','x','y','seed','root','input','source')]; None");
    }
  });
}


test("Python gradient copy/view provenance matches pinned native values, versions and acquisition", { timeout: 20_000 }, async () => {
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const { attachPython } = await import("../../../dist/python.js");
  const { getTestTensorVersion } = await import("../../../dist/testing.js");
  const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
  interpreter.globals.set("inspect_sgd_version", getTestTensorVersion);
  try { await binding.runPythonAsync(pythonGradientProvenanceChecks(oracle)); }
  finally {
    await binding.close(); interpreter.globals.delete("inspect_sgd_version");
    interpreter.runPython("[globals().pop(name, None) for name in ('torch','json','gc','probe_version','filled','copy_owner_case','view_result_case','check_gradient_provenance')]; None");
  }
});

test("Python canonical completion cannot publish a wrapper closed by session progress", { timeout: 20_000 }, async context => {
  const { attachPython } = await import("../../../dist/python.js");
  const { WebAssemblyCpuBackend } = await import("../../../dist/backends/cpu/cpu-backend.js");
  const { ExecutionTicket } = await import("../../../dist/execution/execution-ticket.js");
  const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
  let closing;
  try {
    await binding.runPythonAsync(`
import torch
x = torch.tensor([2.,3.], dtype=torch.float32, requires_grad=True)
y = torch.tensor([4.,5.], dtype=torch.float32, requires_grad=True)
seed = torch.tensor([7.,9.], dtype=torch.float32)
root = x+y
input = torch.tensor([10.,20.], dtype=torch.float32)
source = input+input
`);
    const session = interpreter.runPython("torch._runtime_session");
    const execute = WebAssemblyCpuBackend.prototype.execute;
    context.mock.method(WebAssemblyCpuBackend.prototype, "execute", function (...args) {
      const result = execute.apply(this, args);
      const finish = () => { closing ??= session.close(); return result; };
      return new ExecutionTicket(() => Promise.resolve().then(finish), Promise.resolve(),
        { read: finish, isDrained: () => true });
    });
    await binding.runPythonAsync(`
with torch.no_grad(): root.copy_(source)
try:
    torch.autograd.grad(root, (x,), seed)
except Exception as error:
    assert error.js_error.code == 'CLOSED_TENSOR'
else:
    raise AssertionError('closed occurrence was published as a Python wrapper')
`);
    await closing;
  } finally {
    context.mock.restoreAll(); await closing; await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch','x','y','seed','root','input','source')]; None");
  }
});

test("Python callback replacement preserves a no-grad seed view's mutation guard", { timeout: 20_000 }, async context => {
  const { attachPython } = await import("../../../dist/python.js");
  const { WebAssemblyCpuBackend } = await import("../../../dist/backends/cpu/cpu-backend.js");
  const { ExecutionTicket } = await import("../../../dist/execution/execution-ticket.js");
  const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch, gc
x = torch.tensor([2.,3.], dtype=torch.float32, requires_grad=True)
y = torch.tensor([4.,5.], dtype=torch.float32, requires_grad=True)
original = torch.tensor([7.,9.], dtype=torch.float32)
with torch.no_grad(): seed = original.view((2,))
source = torch.tensor([1.,2.], dtype=torch.float32, requires_grad=True)
root = x+y
producer = torch.tensor([10.,20.], dtype=torch.float32)
payload = producer+producer
`);
    const session = interpreter.runPython("torch._runtime_session"), seed = interpreter.runPython("seed._handle");
    const execute = WebAssemblyCpuBackend.prototype.execute;
    const replacement = context.mock.method(WebAssemblyCpuBackend.prototype, "execute", function (...args) {
      const result = execute.apply(this, args);
      return new ExecutionTicket(() => Promise.resolve(result).then(value => { seed.close(); return value; }),
        Promise.resolve(), { read() { seed.close(); return result; }, isDrained: () => true });
    });
    await binding.runPythonAsync(`
with torch.no_grad(): root.copy_(payload)
a,b = torch.autograd.grad(root, (x,y), seed)
assert a is b and a is not seed
try:
    a.copy_(source)
except RuntimeError:
    pass
else:
    raise AssertionError('replacement lost the no-grad seed view copy guard')
`);
    replacement.mock.restore();
    await binding.runPythonAsync("del x,y,original,seed,source,root,producer,payload,a,b\ngc.collect()");
    assert.equal(session.diagnostics().liveTensorHandles, 0);
  } finally {
    context.mock.restoreAll(); await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch','gc','x','y','original','seed','source','root','producer','payload','a','b')]; None");
  }
});


test("Python matrix output exhaustion has a RuntimeError presentation", async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
  try {
    await binding.runPythonAsync(`
import torch, gc
def check_matrix_capacity():
    for rows, columns in ((65536, 65536), (2147483647, 2147483647)):
        empty = torch.tensor([], dtype=torch.float32)
        a, b = empty.view(rows, 0), empty.view(0, columns)
        try:
            a @ b
        except RuntimeError as error:
            assert 'tensor limit' in str(error)
        else:
            raise AssertionError('Matrix output capacity was not rejected')
        assert torch._runtime_session.diagnostics().kernelCalls == 0
check_matrix_capacity()
gc.collect()
`);
  } finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch','gc','check_matrix_capacity')]; None");
  }
});

test("Python sum gradients preserve pinned aliases, views and incoming acquisition", { timeout: 20_000 }, async () => {
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url), "utf8"));
  const { attachPython } = await import("../../../dist/python.js");
  const { getTestTensorVersion } = await import("../../../dist/testing.js");
  const interpreter = await getInterpreter(), binding = await attachPython(interpreter);
  interpreter.globals.set("inspect_sgd_version", getTestTensorVersion);
  try { await binding.runPythonAsync(pythonSumGradientAliasChecks(oracle)); }
  finally {
    await binding.close();
    interpreter.runPython("[globals().pop(name, None) for name in ('torch','json','gc','sum_filled','sum_make','sum_sample','sum_error','sum_alias_report','sum_seed_report','sum_empty_promotion','sum_reset_report','sum_reset_partial','probe_version','check_sum_gradient_aliases','inspect_sgd_version')]; None");
  }
});

test("Python attachment captures shared memory limits before loading source assets", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const interpreter = await getInterpreter();
  const memoryLimits = { cpuLinearMemoryBytes: 128 * 1024 * 1024, updateBackingBytes: 4096 };
  const pending = attachPython(interpreter, { memoryLimits,
    manifestUrl: new URL("../../../dist/python/manifest.json", import.meta.url) });
  memoryLimits.cpuLinearMemoryBytes = 2 * 1024 * 1024;
  memoryLimits.updateBackingBytes = 0;
  const binding = await pending;
  try {
    assert.deepEqual(binding.diagnostics().memoryLimits, {
      cpuLinearMemoryBytes: 128 * 1024 * 1024, updateBackingBytes: 4096,
    });
    assert.equal(binding.diagnostics().cpuMemoryCapacity, null);
    await binding.runPythonAsync("import torch\ncapacity_input = torch.tensor([2.0], dtype=torch.float32)\nassert (capacity_input + capacity_input).tolist() == [4.0]");
    const ready = binding.diagnostics();
    assert.equal(ready.cpuMemoryCapacity.artifactMaximumBytes, 256 * 1024 * 1024);
    assert.equal(ready.cpuMemoryCapacity.linearMemoryLimitBytes, 128 * 1024 * 1024);
    assert.ok(Object.isFrozen(ready.cpuMemoryCapacity));
  } finally { await binding.close(); }
  assert.equal(binding.diagnostics().cpuMemoryCapacity, null);
  assert.equal(binding.diagnostics().memoryLimits.cpuLinearMemoryBytes, 128 * 1024 * 1024);
});

test("connected Python keeps CPU capacity and validates limits before claiming a GPU connection", { timeout: 20_000 }, async () => {
  const { attachPython } = await import("../../../dist/python.js");
  const { WEBGPU_PAYLOAD_PROTOCOL_VERSION, GPU_ACCOUNTED, GPU_CONSUMED, GPU_CONTROL_LENGTH, GPU_METRIC_LENGTH } = await import("../../../dist/backends/webgpu/webgpu-connection.js");
  const interpreter = await getInterpreter();
  const physical = new MessageChannel(), supervision = new MessageChannel();
  const control = new Int32Array(new SharedArrayBuffer(GPU_CONTROL_LENGTH * 4));
  // Transport is idle: this test executes actual CPU kernels in a GPU-connected
  // attachment, not simulated GPU numerics or remote completion.
  const connection = {
    connectionType: "tabgrad-webgpu", protocolVersion: WEBGPU_PAYLOAD_PROTOCOL_VERSION,
    port: physical.port1, supervision: supervision.port1, control: control.buffer,
    metrics: new SharedArrayBuffer(GPU_METRIC_LENGTH * 8),
    capabilities: { device: "webgpu", storageEncodings: ["ieee754-binary32-native"], computations: ["add-f32"], gradients: false, maximumTensorBytes: 1048576 },
    diagnostics: { state: "ready", adapter: {}, features: [], limits: {} },
  };
  let binding;
  try {
    await assert.rejects(attachPython(interpreter, { webgpu: connection, memoryLimits: { updateBackingBytes: -1 } }), TypeError);
    assert.equal(Atomics.load(control, GPU_CONSUMED), 0);
    const memoryLimits = { cpuLinearMemoryBytes: 128 * 1024 * 1024, updateBackingBytes: 4096 };
    const pending = attachPython(interpreter, { webgpu: connection, memoryLimits });
    memoryLimits.cpuLinearMemoryBytes = 2 * 1024 * 1024;
    binding = await pending;
    assert.equal(Atomics.load(control, GPU_CONSUMED), 1);
    assert.equal(binding.diagnostics().cpuMemoryCapacity, null);
    await binding.runPythonAsync("import torch; assert (torch.tensor([3], dtype=torch.float32) + torch.tensor([4], dtype=torch.float32)).tolist() == [7]");
    const ready = binding.diagnostics();
    assert.equal(ready.memoryLimits.updateBackingBytes, 4096);
    assert.equal(ready.cpuMemoryCapacity.linearMemoryLimitBytes, 128 * 1024 * 1024);
    assert.equal(ready.webgpu.kernelCalls, 0);
  } finally {
    Atomics.store(control, GPU_ACCOUNTED, 1);
    await binding?.close();
    for (const port of [physical.port1, physical.port2, supervision.port1, supervision.port2]) port.close();
    interpreter.runPython("globals().pop('torch', None); None");
  }
  assert.equal(binding.diagnostics().cpuMemoryCapacity, null);
});
