import assert from "node:assert/strict";
import { test } from "node:test";
import { deferred, executionDevice } from "./helpers/webgpu-device.mjs";

// Model browser prototype dispatch over the ordinary controlled device. These
// tests cover admission and ownership. Only physical WebGPU checks arithmetic.
class Device {
  constructor(driver) { this.driver = driver; }
}
class Queue extends Device {}
class Limits extends Device {}
for (const [type, source] of [[Device, executionDevice()], [Queue, executionDevice().queue], [Limits, executionDevice().limits]]) {
  for (const key of Object.keys(source)) {
    Object.defineProperty(type.prototype, key, typeof source[key] === "function"
      ? { value(...args) { return this.driver[key](...args); } }
      : { get() { return this.driver[key]; } });
  }
}
// Host types reached when an already prepared kernel encodes its work.
globalThis.GPUCommandEncoder = class { beginComputePass() {} finish() {} };
globalThis.GPUComputePassEncoder = class { setPipeline() {} setBindGroup() {} dispatchWorkgroups() {} end() {} };
globalThis.GPUComputePipeline = class { getBindGroupLayout() {} };
globalThis.GPUBuffer = class { destroy() {} };
globalThis.GPUDevice = Device;
globalThis.GPUQueue = Queue;
globalThis.GPUSupportedLimits = Limits;
const { createConnectedRuntimeSession, completeRuntimeSession, Tensor } = await import("../../../dist/runtime/runtime.js");
const { WebGpuBackend } = await import("../../../dist/backends/webgpu/webgpu-backend.js");
const { ExecutableProgram } = await import("../../../dist/execution/executable-program.js");
const { pointwiseGeometry } = await import("../../../dist/execution/broadcast-geometry.js");
const { pointwiseDerivative } = await import("../../../dist/runtime/autograd/pointwise-derivative.js");
const { IndexSelectionDerivative, MUL_DERIVATIVE } = await import("../../../dist/runtime/autograd/derivative-recipes.js");
const { DerivativeHistory } = await import("../../../dist/runtime/autograd/derivative-history.js");
const { TensorValue } = await import("../../../dist/runtime/tensor-value.js");
const { TensorFamily } = await import("../../../dist/runtime/tensor-family.js");
const { ExecutionRequest } = await import("../../../dist/runtime/execution-request.js");
const { ExecutionTicket } = await import("../../../dist/execution/execution-ticket.js");
const { TabgradError } = await import("../../../dist/shared/errors.js");
const { getTestRuntimeOwnership, getTestRuntimeSemanticOwnership, getTestTensorVersion } = await import("../../../dist/testing.js");

function fixture(options, limits) {
  const driver = executionDevice(options);
  driver.queue = new Queue(driver.queue);
  driver.limits = new Limits(driver.limits);
  const device = new Device(driver);
  const backend = new WebGpuBackend(device);
  return { session: createConnectedRuntimeSession(backend, limits), driver, device, backend };
}

function parameters(session, count) {
  return Array.from({ length: count }, () =>
    session.tensor([1], { shape: [], device: "webgpu", requiresGrad: true }));
}

function product(session, count = 40, shared = false) {
  const leaves = parameters(session, count);
  return { root: multiply(leaves, shared), leaves };
}

function multiply(leaves, shared = false) {
  let root = leaves[0];
  for (const leaf of leaves.slice(1)) {
    const next = root.mul(leaf);
    if (root !== leaves[0]) root.close();
    root = next;
  }
  if (shared) {
    const next = root.mul(leaves[0]);
    root.close();
    root = next;
  }
  return root;
}

function refuse(session, root, domain = "update-owners") {
  const before = getTestRuntimeOwnership(session);
  assert.throws(() => root.backward(), error =>
    error.code === "RESOURCE_EXHAUSTED" && error.details.capacityDomain === domain);
  assert.deepEqual(getTestRuntimeOwnership(session), before);
}

for (const count of [40, 64]) {
  test(`fresh WebGPU backward admits ${count} leaves and keeps suspended acquisitions mandatory`, async () => {
    const gate = deferred();
    let hold = false;
    const { session } = fixture({ completion: () => hold ? gate.promise : Promise.resolve() });
    try {
      const { root, leaves } = product(session, count);
      const other = product(session);
      await other.root.toArray();
      await root.toArray();
      hold = true;
      root.backward();
      const last = leaves.at(-1), gradient = last.grad;
      assert.equal(last.grad, gradient);
      assert.equal(getTestTensorVersion(gradient), 0);
      assert.equal(getTestRuntimeOwnership(session).pendingCopies, count);
      refuse(session, other.root);
      last.grad = null;
      assert.equal(getTestRuntimeOwnership(session).pendingCopies, count);
      gate.resolve();
      await completeRuntimeSession(session);
      assert.equal(last.grad, null);
      assert.equal(gradient.device, "webgpu");
      assert.equal(getTestRuntimeOwnership(session).pendingCopies, 0);
      assert.ok(other.leaves.every(leaf => leaf.grad === null));
    } finally { gate.resolve(); await session.close(); }
    assert.ok(Object.values(getTestRuntimeOwnership(session)).every(n => n === 0));
    assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
  });
}

test("deferred backward and immediate SGD repeat without reading the loss", async () => {
  const { session } = fixture();
  try {
    const leaves = parameters(session, 40);
    const optimizer = session.sgd(leaves, { lr: 0.1 });
    const before = session.diagnostics().webgpu.readbackBytes;
    for (let step = 1; step <= 3; step++) {
      optimizer.zeroGrad(true);
      assert.ok(leaves.every(leaf => leaf.grad === null));
      if (step > 1) assert.ok(getTestRuntimeOwnership(session).controlReferences > 0);
      const loss = multiply(leaves);
      loss.backward();
      loss.close();
      optimizer.step();
      await completeRuntimeSession(session);
      assert.ok(leaves.every(leaf => getTestTensorVersion(leaf) === step && getTestTensorVersion(leaf.grad) === 0));
      assert.equal(session.diagnostics().webgpu.readbackBytes, before);
      assert.equal(getTestRuntimeOwnership(session).pendingCopies, 0);
    }
    optimizer.close();
  } finally { await session.close(); }
  assert.ok(Object.values(getTestRuntimeOwnership(session)).every(n => n === 0));
  assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
});

test("nested backward cannot refine a refusal inside another derivative reservation", async () => {
  const { session } = fixture();
  try {
    const outer = product(session, 2), inner = product(session);
    await inner.root.toArray();
    const noGrad = session.noGrad.bind(session);
    session.noGrad = callback => {
      delete session.noGrad;
      refuse(session, inner.root);
      return noGrad(callback);
    };
    outer.root.backward();
    assert.ok(!Object.hasOwn(session, "noGrad"));
    await completeRuntimeSession(session);
    assert.ok(outer.leaves.every(leaf => leaf.grad !== null));
    inner.root.backward();
    await completeRuntimeSession(session);
    assert.ok(inner.leaves.every(leaf => leaf.grad !== null));
  } finally { await session.close(); }
});

for (const written of [false, true]) {
  test(`owner refusal preserves history for an exact-fit retry (completed writer ${written})`, async context => {
    const { session } = fixture();
    try {
      const leaves = parameters(session, 40);
      if (written) {
        const source = session.tensor([1], { shape: [], device: "webgpu" });
        session.noGrad(() => leaves[0].copy_(source));
        await completeRuntimeSession(session);
        source.close();
      }
      const root = multiply(leaves);
      await root.toArray();
      await new Promise(resolve => setImmediate(resolve));
      const { identityReferences } = getTestRuntimeSemanticOwnership(session);
      const { valueReferences, derivativeReferences, controlReferences } = getTestRuntimeOwnership(session);
      assert.equal(controlReferences > 0, written);
      assert.equal(session.diagnostics().liveRequestLeases, 0);
      const slots = 20 * (2 * leaves.length - 1) + 10 * leaves.length + 10;
      const live = identityReferences + valueReferences + derivativeReferences + controlReferences;
      const available = 65536 - live - slots - 4 * leaves.length;
      // Each repeated parameter is one real owner, plus one registration.
      context.mock.method(console, "warn", () => {});
      const extra = session.sgd(Array(available).fill(leaves[0]), { lr: 0.1 });
      refuse(session, root);
      extra.close();
      const fit = session.sgd(Array(available - 1).fill(leaves[0]), { lr: 0.1 });
      root.backward();
      await completeRuntimeSession(session);
      assert.ok(leaves.every(leaf => leaf.grad !== null));
      fit.close();
    } finally { await session.close(); }
  });
}

test("backing bytes and pending effects reject independently of owner refinement", async () => {
  const { session } = fixture(undefined, { updateBackingBytes: 1024 });
  try {
    const { root, leaves } = product(session);
    await root.toArray();
    refuse(session, root, "update-backing");
    assert.ok(leaves.every(leaf => leaf.grad === null));
  } finally { await session.close(); }
  const other = fixture().session;
  try {
    const { root, leaves } = product(other, 1025);
    const before = getTestRuntimeOwnership(other);
    assert.throws(() => root.backward(), { code: "RESOURCE_EXHAUSTED", message: /pending-effect/ });
    assert.deepEqual(getTestRuntimeOwnership(other), before);
    assert.ok(leaves.every(leaf => leaf.grad === null));
  } finally { await other.close(); }
});

test("shared, retained, seeded and previously assigned receivers stay conservative", async () => {
  const { session } = fixture();
  try {
    const shared = product(session, 40, true);
    await shared.root.toArray();
    refuse(session, shared.root);
    const { root, leaves } = product(session);
    await root.toArray();
    leaves[0].grad = leaves[1];
    refuse(session, root);
    assert.equal(leaves[0].grad, leaves[1]);
    leaves[0].grad = null;
    assert.throws(() => root.backward(leaves[0]), { code: "RESOURCE_EXHAUSTED" });
    assert.throws(() => root.backward(undefined, { inputs: [root, ...leaves] }), { code: "RESOURCE_EXHAUSTED" });
    refuse(session, root);
    assert.ok([...leaves, ...shared.leaves, root].every(leaf => leaf.grad === null));
  } finally { await session.close(); }
});

test("queued observations block rescue until published, with no preflight drain", async () => {
  const gate = deferred();
  let hold = false;
  const { session } = fixture({ mapping: () => hold ? gate.promise : Promise.resolve() });
  try {
    const { root } = product(session);
    await root.toArray();
    hold = true;
    const read = root.toArray();
    refuse(session, root);
    gate.resolve();
    await read;
    root.backward();
    await completeRuntimeSession(session);
  } finally { gate.resolve(); await session.close(); }
});

test("a stale save after an admitted leaf preserves exactly the successful prefix", async () => {
  const { session } = fixture();
  try {
    const { root, leaves } = product(session);
    const operand = session.tensor([1], { shape: [], device: "webgpu" });
    const stale = root.mul(operand);
    const last = session.tensor([2], { shape: [], device: "webgpu", requiresGrad: true });
    const loss = stale.mul(last);
    await loss.toArray();
    session.noGrad(() => operand.copy_(last));
    await completeRuntimeSession(session);
    operand.close();
    assert.equal(getTestRuntimeOwnership(session).controlReferences, 0);
    assert.throws(() => loss.backward(), { code: "SAVED_VERSION_MISMATCH" });
    assert.ok(leaves.every(leaf => leaf.grad === null));
    const gradient = last.grad;
    assert.equal(gradient.device, "webgpu");
    assert.equal(getTestRuntimeOwnership(session).pendingCopies, 1);
    await completeRuntimeSession(session);
    last.grad = null;
    assert.ok(getTestRuntimeOwnership(session).controlReferences > 0);
    assert.throws(() => loss.backward(), { code: "CONSUMED_HISTORY" });
    assert.equal(getTestRuntimeOwnership(session).pendingCopies, 0);
    gradient.close();
    assert.throws(() => loss.backward(), { code: "CONSUMED_HISTORY" });
  } finally { await session.close(); }
});

for (const loss of [false, true]) {
  test(`failed WebGPU backward delivers once and bars new writes (device loss ${loss})`, async () => {
    let fail = false;
    const { session, driver } = fixture({ scopeError: () => fail ? { message: "injected failure" } : null });
    try {
      const { root, leaves } = product(session);
      await root.toArray();
      fail = !loss;
      root.backward();
      if (loss) driver.lose();
      const last = leaves.at(-1), gradient = last.grad;
      await assert.rejects(completeRuntimeSession(session), { code: "BACKEND_STATUS_ERROR" });
      await completeRuntimeSession(session);
      assert.equal(getTestRuntimeOwnership(session).undeliveredEffects, 0);
      assert.equal(last.grad, gradient);
      if (!loss) assert.throws(() => root.backward(), { code: "MUTATION_FAILED" });
      await assert.rejects(gradient.toArray(), { code: "BACKEND_STATUS_ERROR" });
    } finally { await session.close(); }
    assert.ok(Object.values(getTestRuntimeOwnership(session)).every(n => n === 0));
  });
}

for (const type of [IndexSelectionDerivative, ExecutionTicket, TensorValue]) {
  test(`replaced ${type.name} instance checks cannot install a gradient during admission`, async () => {
    const { session } = fixture();
    try {
      const { root, leaves } = product(session);
      const assigned = session.tensor([9], { shape: [], device: "webgpu" });
      await root.toArray();
      const original = type[Symbol.hasInstance];
      let reads = 0;
      Object.defineProperty(type, Symbol.hasInstance, { configurable: true, get() {
        if (reads++ === 0) leaves[0].grad = assigned;
        return original;
      } });
      try { assert.throws(() => root.backward(), { code: "RESOURCE_EXHAUSTED" }); }
      finally { delete type[Symbol.hasInstance]; }
      assert.equal(reads, 0);
      assert.equal(getTestTensorVersion(assigned), 0);
      assert.ok(leaves.every(leaf => leaf.grad === null));
      root.backward();
      await completeRuntimeSession(session);
    } finally { await session.close(); }
  });
}

for (const name of ["name", "cause"]) {
  test(`a replaced error ${name} cannot reenter an isolated backward`, async () => {
    const { session } = fixture();
    try {
      const { root, leaves } = product(session);
      const writes = [];
      let reads = 0;
      Object.defineProperty(TabgradError.prototype, name, {
        configurable: true,
        get() { reads++; return undefined; },
        set(value) {
          writes.push(this);
          Object.defineProperty(this, name, { value, configurable: true, writable: true });
        },
      });
      try { refuse(session, root); }
      finally { delete TabgradError.prototype[name]; }
      assert.equal(reads, 0);
      assert.deepEqual(writes.map(error => error.code), name === "name" ? ["RESOURCE_EXHAUSTED"] : []);
      assert.ok(leaves.every(leaf => leaf.grad === null));
      root.backward();
      await completeRuntimeSession(session);
    } finally { await session.close(); }
  });
}

test("dispatch guards reject replacements without invoking their getters", async () => {
  const { session, device, backend } = fixture();
  try {
    const { root } = product(session);
    await root.toArray();
    const binding = pointwiseDerivative(MUL_DERIVATIVE, pointwiseGeometry([[], []]));
    for (const [object, key] of [[binding.constructor, "hasCanonicalControls"], [Tensor.prototype, "mul"], [session, "noGrad"], [backend, "prepare"],
      [WebGpuBackend.prototype, "execute"], [device, "createBuffer"], [device.queue, "submit"],
      [ExecutionRequest.prototype, "advance"], [ExecutionTicket.prototype, "result"],
      [device.limits, "maxStorageBuffersPerShaderStage"], [ExecutableProgram.prototype, "elementCount"],
      [DerivativeHistory.prototype, "execute"], [TensorValue.prototype, "storageValue"], [TensorFamily.prototype, "version"],
      [GPUCommandEncoder.prototype, "beginComputePass"], [GPUComputePassEncoder.prototype, "dispatchWorkgroups"],
      [GPUComputePipeline.prototype, "getBindGroupLayout"], [GPUBuffer.prototype, "destroy"]]) {
      const old = Object.getOwnPropertyDescriptor(object, key);
      let reads = 0;
      Object.defineProperty(object, key, { configurable: true, get() { reads++; throw Error(key); } });
      try { refuse(session, root); assert.equal(reads, 0, key); }
      catch (error) { throw new Error(key, { cause: error }); }
      finally {
        if (old) Object.defineProperty(object, key, old);
        else delete object[key];
      }
    }
    root.backward();
    await completeRuntimeSession(session);
  } finally { await session.close(); }
});

function selection(session) {
  const dtypes = ["float16", "bfloat16", "float32"];
  const mask = session.tensor([true], { shape: [], device: "webgpu", dtype: "bool" });
  const leaves = Array.from({ length: 40 }, (_, i) =>
    session.tensor([1], { shape: [], device: "webgpu", requiresGrad: true, dtype: dtypes[i % dtypes.length] }));
  return { leaves, root: leaves.reduce((left, right) => session.where(mask, left, right)) };
}

test("synchronous GPU preparation failure stops publication at the first acquisition", async () => {
  const { session, driver } = fixture();
  try {
    const { root, leaves } = selection(session);
    await root.toArray();
    driver.limits.driver.maxStorageBuffersPerShaderStage = 0;
    assert.throws(() => root.backward(), error =>
      error.code === "MUTATION_FAILED" && error.cause?.code === "BACKEND_CAPABILITY_MISMATCH");
    assert.ok(leaves.slice(0, -1).every(leaf => leaf.grad === null));
    assert.equal(leaves.at(-1).grad.device, "webgpu");
    const owners = getTestRuntimeOwnership(session);
    assert.equal(owners.pendingCopies, 0);
    assert.equal(owners.undeliveredEffects, 1);
    await assert.rejects(completeRuntimeSession(session), { code: "BACKEND_CAPABILITY_MISMATCH" });
    await completeRuntimeSession(session);
  } finally { await session.close(); }
});

test("compact leaves keep their own gradient dtypes in one selected plan", async () => {
  const { session } = fixture();
  try {
    const { root, leaves } = selection(session);
    await root.toArray();
    root.backward();
    await completeRuntimeSession(session);
    for (const leaf of leaves) assert.equal(leaf.grad.dtype, leaf.dtype);
  } finally { await session.close(); }
});

function squareLoss(session, keep, input = parameters(session, 1)[0]) {
  const [weight] = parameters(session, 1);
  const square = input.mul(input);
  const operand = keep === "view" ? square.view([]) : square;
  const root = operand.mul(weight);
  if (keep !== "handle") square.close();
  if (operand !== square) operand.close();
  return { input, weight, root, square };
}

test("a saved square retires after its final forward use and replays from the pinned input", async () => {
  const { session, driver } = fixture();
  try {
    const [x, w] = parameters(session, 2);
    const square = x.mul(x);
    const twice = square.add(square);
    const product = square.mul(w);
    const root = twice.add(product);
    square.close();
    await root.toArray();
    const [initial, repeated, last, output] = driver.bindingGroups;
    const original = initial[0].resource.buffer, scratch = initial[2].resource.buffer;
    assert.equal(repeated[0].resource.buffer, scratch);
    assert.equal(repeated[1].resource.buffer, scratch);
    assert.equal(last[0].resource.buffer, scratch);
    assert.equal(output[2].resource.buffer, scratch);
    assert.equal(session.diagnostics().liveOperationRecords, 1);
    root.backward();
    await completeRuntimeSession(session);
    const replays = driver.bindingGroups.slice(4).filter(group =>
      group[0].resource.buffer === original && group[1].resource.buffer === original);
    assert.equal(replays.length, 1);
    assert.equal(session.diagnostics().liveOperationRecords, 0);
  } finally { await session.close(); }
  assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
});

for (const keep of ["closed", "handle", "view", "untracked"]) {
  test(`square retention accounts for the complete current owner set (${keep})`, async () => {
    const { session, driver } = fixture();
    try {
      const plain = keep === "untracked" ? session.tensor([1], { shape: [], device: "webgpu" }) : undefined;
      const { root, square } = squareLoss(session, keep, plain);
      await root.toArray();
      const [initial] = driver.bindingGroups;
      assert.equal(initial[2].resource.buffer.destroyed, keep === "closed");
      if (keep === "handle") {
        const calls = driver.dispatches.length;
        await square.toArray();
        assert.equal(driver.dispatches.length, calls);
      }
      root.backward();
      await completeRuntimeSession(session);
      const original = initial[0].resource.buffer;
      assert.equal(driver.bindingGroups.slice(2).filter(group =>
        group[0].resource.buffer === original && group[1].resource.buffer === original).length, Number(keep === "closed"));
    } finally { await session.close(); }
    assert.ok(Object.values(getTestRuntimeOwnership(session)).every(n => n === 0));
    assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
  });
}

test("replay preserves the ordinary exact-fit backward admission", async context => {
  const { session } = fixture();
  try {
    const { root, input } = squareLoss(session, "closed");
    await root.toArray();
    await new Promise(resolve => setImmediate(resolve));
    const { identityReferences } = getTestRuntimeSemanticOwnership(session);
    const { valueReferences, derivativeReferences } = getTestRuntimeOwnership(session);
    // Three live families, two square input saves and two product saves.
    assert.equal(valueReferences, 7);
    const live = identityReferences + valueReferences + derivativeReferences;
    // Two leaves, square, product. A repeated leaf stays on conservative admission.
    const slots = 20 * 4 + 10 * 2 + 10;
    const available = 65536 - live - slots * 3;
    context.mock.method(console, "warn", () => {});
    const extra = session.sgd(Array(available).fill(input), { lr: 0.1 });
    refuse(session, root);
    extra.close();
    const fit = session.sgd(Array(available - 1).fill(input), { lr: 0.1 });
    root.backward();
    await completeRuntimeSession(session);
    assert.equal(input.grad.device, "webgpu");
    fit.close();
  } finally { await session.close(); }
});

test("a stale square input stays ordinary until its version check runs", async () => {
  const { session, driver } = fixture();
  try {
    const { input, weight, root } = squareLoss(session, "closed");
    session.noGrad(() => input.copy_(weight));
    await completeRuntimeSession(session);
    await root.toArray();
    assert.equal(driver.bindingGroups[0][2].resource.buffer.destroyed, false);
    assert.throws(() => root.backward(), { code: "SAVED_VERSION_MISMATCH" });
    await completeRuntimeSession(session);
    assert.equal(input.grad, null);
    assert.equal(weight.grad.device, "webgpu");
  } finally { await session.close(); }
});

test("pruned backward reads the original square input after a later mutation", async () => {
  const { session, driver } = fixture();
  try {
    const { input, weight, root } = squareLoss(session, "closed");
    await root.toArray();
    const captured = driver.bindingGroups[0][0].resource.buffer;
    assert.equal(session.diagnostics().liveOperationRecords, 1);
    session.noGrad(() => input.copy_(weight));
    await completeRuntimeSession(session);
    root.backward(undefined, { inputs: [weight] });
    root.close();
    await completeRuntimeSession(session);
    assert.equal(driver.bindingGroups[2][0].resource.buffer, captured);
    assert.equal(driver.bindingGroups[2][1].resource.buffer, captured);
    assert.equal(captured.destroyed, true);
    assert.equal(input.grad, null);
    assert.equal(getTestTensorVersion(input), 1);
  } finally { await session.close(); }
});

test("two deferred squares share one captured input through separate requests and final release", async () => {
  const gate = deferred();
  let hold = false;
  const { session, driver } = fixture({ completion: () => hold ? gate.promise : Promise.resolve() });
  try {
    const first = squareLoss(session, "closed");
    const second = squareLoss(session, "closed", first.input);
    await Promise.all([first.root.toArray(), second.root.toArray()]);
    const captured = driver.bindingGroups[0][0].resource.buffer;
    assert.equal(session.diagnostics().liveOperationRecords, 2);
    first.input.close();
    hold = true;
    first.root.backward(undefined, { inputs: [first.weight] });
    second.root.backward(undefined, { inputs: [second.weight] });
    first.root.close();
    second.root.close();
    assert.equal(captured.destroyed, false);
    assert.equal(getTestRuntimeOwnership(session).pendingCopies, 2);
    gate.resolve();
    await completeRuntimeSession(session);
    assert.equal(captured.destroyed, true);
    assert.equal(session.diagnostics().liveOperationRecords, 0);
    assert.equal(driver.bindingGroups.filter(group =>
      group[0].resource.buffer === captured && group[1].resource.buffer === captured).length, 4);
  } finally { gate.resolve(); await session.close(); }
  assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
});

test("a failed square replay drains its dependencies without retrying the effect", async () => {
  let fail = false;
  const { session, driver } = fixture({ scopeError: () => fail ? { message: "replay failure" } : null });
  try {
    const { root, weight } = squareLoss(session, "closed");
    await root.toArray();
    assert.equal(session.diagnostics().liveOperationRecords, 1);
    fail = true;
    root.backward(undefined, { inputs: [weight] });
    await assert.rejects(completeRuntimeSession(session), { code: "BACKEND_STATUS_ERROR" });
    const dispatches = driver.dispatches.length;
    await completeRuntimeSession(session);
    assert.equal(driver.dispatches.length, dispatches);
    assert.equal(getTestRuntimeOwnership(session).pendingCopies, 0);
  } finally { await session.close(); }
  assert.ok(Object.values(getTestRuntimeOwnership(session)).every(n => n === 0));
  assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
});

test("adjacent squares stop at an independently resident operand and release unused recipes", async () => {
  const { session, driver } = fixture();
  try {
    const [input, weight] = parameters(session, 2);
    const first = input.mul(input);
    const second = first.mul(first);
    const root = second.mul(weight);
    first.close();
    second.close();
    await root.toArray();
    assert.equal(driver.bindingGroups[0][2].resource.buffer, driver.bindingGroups[2][2].resource.buffer);
    assert.equal(driver.bindingGroups[1][2].resource.buffer.destroyed, false);
    assert.equal(session.diagnostics().liveOperationRecords, 1);
    root.close();
    input.close();
    weight.close();
    await completeRuntimeSession(session);
    assert.equal(session.diagnostics().liveOperationRecords, 0);
    assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
    assert.equal(driver.dispatches.length, 3);
  } finally { await session.close(); }
});

test("queued backward that consumes the saves before execution keeps the ordinary residency proof", async () => {
  const { session, driver } = fixture();
  try {
    const { root } = squareLoss(session, "closed");
    const observed = root.toArray();
    root.backward();
    await observed;
    await completeRuntimeSession(session);
    const input = driver.bindingGroups[0][0].resource.buffer;
    assert.equal(driver.bindingGroups.filter(group =>
      group[0].resource.buffer === input && group[1].resource.buffer === input).length, 1);
  } finally { await session.close(); }
  assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
});
