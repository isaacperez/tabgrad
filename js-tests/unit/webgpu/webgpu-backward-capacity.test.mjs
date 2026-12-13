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
