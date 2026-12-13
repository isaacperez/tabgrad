import assert from "node:assert/strict";
import { test } from "node:test";
import { createConnectedRuntimeSession, completeRuntimeSession } from "../../../dist/runtime/runtime.js";
import { getTestRuntimeOwnership, getTestRuntimeSemanticOwnership, getTestTensorVersion } from "../../../dist/testing.js";
import { WebGpuBackend } from "../../../dist/backends/webgpu/webgpu-backend.js";
import { executionDevice, deferred } from "./helpers/webgpu-device.mjs";
import { createWebGpuRuntimeSession, prepareRuntimeSession } from "../../../dist/runtime/runtime.js";
import { RuntimeFixtureServer } from "../../fixtures/runtime-fixture-server.mjs";
import { fileURLToPath } from "node:url";

const gpu = (session, data, options = {}) => session.tensor(data, { device: "webgpu", ...options });

function liveOwners(session) {
  const semantic = getTestRuntimeSemanticOwnership(session), numerical = getTestRuntimeOwnership(session);
  return semantic.identityReferences + numerical.valueReferences + numerical.derivativeReferences
    + numerical.controlReferences + session.diagnostics().liveRequestLeases + numerical.undeliveredEffects
    + semantic.optimizerRegistrations + semantic.optimizerCaptureScopes;
}

function projectionSum(session, count, projections) {
  let sum;
  for (let i = 0; i < count; i++) {
    const input = gpu(session, [1, 1], { requiresGrad: true }), root = input.sum();
    const [projection] = session.grad(root, [input]);
    projections.push(projection);
    input.close(); root.close();
    const next = sum === undefined ? projection : sum.add(projection);
    if (i > 1) sum.close();
    sum = next;
  }
  const result = sum.sum();
  sum.close();
  return result;
}

test("a control capture during derivative dispatch cannot spend planned GPU owners", async context => {
  const gate = deferred();
  const session = createConnectedRuntimeSession(new WebGpuBackend(executionDevice({ completion: () => gate.promise })));
  try {
    const scalar = (requiresGrad = false) => gpu(session, [1], { shape: [], requiresGrad });
    const input = scalar(), pending = scalar();
    pending.copy_(input.add(input));
    const leaves = Array.from({ length: 8 }, () => scalar(true));
    const loss = leaves.reduce((left, right) => left.mul(right));
    // Fifteen selected nodes and eight effects. The pending copy is unrelated.
    const reservation = (15 * 20 + 8 * 10 + 10) * 9;
    context.mock.method(console, "warn", () => {});
    const padding = session.sgd(Array(65536 - liveOwners(session) - reservation - 1).fill(leaves[0]));
    const noGrad = session.noGrad.bind(session);
    let rejection;
    context.mock.method(session, "noGrad", callback => {
      try { pending.sum(); } catch (error) { rejection = error; }
      return noGrad(callback);
    }, { times: 1 });
    loss.backward();
    assert.equal(rejection?.code, "RESOURCE_EXHAUSTED");
    assert.equal(getTestRuntimeOwnership(session).pendingCopies, 9);
    gate.resolve();
    await completeRuntimeSession(session);
    padding.close();
  } finally { gate.resolve(); await session.close(); }
  assert.equal(liveOwners(session), 0);
});

test("warm GPU backward protects remaining acquisitions from deferred projection pins", async context => {
  const gate = deferred();
  let hold = false;
  const session = createConnectedRuntimeSession(new WebGpuBackend(executionDevice({
    completion: () => hold ? gate.promise : Promise.resolve(),
  })));
  try {
    const projections = [], one = gpu(session, [1], { shape: [] });
    const warm = projectionSum(session, 3, projections), product = warm.mul(one);
    await product.toArray();
    product.close(); warm.close();
    for (const p of projections.splice(0)) p.close();
    const leaves = Array.from({ length: 4 }, () => gpu(session, [1], { shape: [], requiresGrad: true }));
    const factor = projectionSum(session, 1500, projections);
    let root = leaves[0];
    for (const input of [...leaves.slice(1), factor, one]) {
      const next = root.mul(input);
      if (root !== leaves[0]) root.close();
      root = next;
    }
    factor.close();
    // Nine tracked nodes, four receivers. Thousands of untracked producers
    // can enter materialization as soon as the first leaf is acquired.
    const reservation = 1150;
    const free = 65536 - liveOwners(session) - reservation;
    context.mock.method(console, "warn", () => {});
    const extra = session.sgd(Array(free).fill(leaves[0]), { lr: 0.1 });
    assert.throws(() => root.backward(), { code: "RESOURCE_EXHAUSTED" });
    assert.ok(leaves.every(leaf => leaf.grad === null));
    extra.close();
    const fit = session.sgd(Array(free - 1).fill(leaves[0]), { lr: 0.1 });
    assert.equal(liveOwners(session), 65536 - reservation);
    hold = true;
    root.backward();
    assert.equal(getTestRuntimeOwnership(session).pendingCopies, 4);
    assert.ok(liveOwners(session) <= 65536, "optional pins spent the remaining backward reservation");
    gate.resolve();
    await completeRuntimeSession(session);
    fit.close();
    assert.ok(leaves.every(leaf => leaf.grad !== null));
  } finally { gate.resolve(); await session.close(); }
  assert.equal(liveOwners(session), 0);
  assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
});

// The device double copies stored bytes and controls completion; it executes no shaders.
test("GPU leaf acquisition preserves stored seed bits and an independent canonical slot", async () => {
  const session = createConnectedRuntimeSession(new WebGpuBackend(executionDevice()));
  try {
    const words = new Uint32Array([0x80000000, 1, 0x7f7fffff, 0x7f800000]);
    const p = gpu(session, [0, 0, 0, 0], { requiresGrad: true });
    const seed = gpu(session, new Float32Array(words.buffer));
    assert.equal(p.backward(seed), undefined);
    const gradient = p.grad;
    assert.equal(gradient, p.grad);
    assert.notEqual(gradient, seed);
    assert.equal(gradient.device, "webgpu");
    assert.equal(gradient.requiresGrad, false);
    assert.equal(getTestTensorVersion(gradient), 1);
    const next = gpu(session, [3, 4, 5, 6]); seed.copy_(next);
    assert.deepEqual([...new Uint32Array((await gradient.toArray()).buffer)], [...words]);
    const alias = gradient.view([2, 2]); p.grad = null;
    assert.equal(p.grad, null);
    assert.deepEqual([...new Uint32Array((await alias.toArray()).buffer)], [...words]);
    for (const handle of [p, seed, next, gradient, alias]) handle.close();
  } finally { await session.close(); }
});

test("GPU implicit backward seed and assigned tracked gradient stay on their device", async () => {
  const session = createConnectedRuntimeSession(new WebGpuBackend(executionDevice()));
  try {
    const p = gpu(session, [2], { shape: [], requiresGrad: true }); p.backward();
    assert.equal(p.grad.device, "webgpu");
    assert.deepEqual([...await p.grad.toArray()], [1]);
    const assigned = gpu(session, [7], { shape: [], requiresGrad: true });
    p.grad = assigned;
    assert.equal(p.grad, assigned);
    assert.equal(p.grad.requiresGrad, true);
    const ownView = p.view([]); p.grad = ownView;
    assert.equal(p.grad, ownView);
    assert.throws(() => { p.grad = p; }, { code: "INVALID_GRADIENT" });
    assert.equal(p.grad, ownView);
    const optimizer = session.sgd([p], { lr: 0.1 });
    assert.equal(optimizer.paramGroups[0].params[0], p);
    optimizer.close();
  } finally { await session.close(); }
});

test("GPU gradient metadata rejects mixed devices before assignment shape and preserves state", async () => {
  const session = createConnectedRuntimeSession(new WebGpuBackend(executionDevice()));
  try {
    const p = gpu(session, [2, 3], { requiresGrad: true }), old = gpu(session, [10, 20]);
    p.grad = old;
    for (const shape of [[2], [1]]) {
      const other = session.tensor(new Float32Array(shape[0]));
      const before = getTestRuntimeOwnership(session);
      assert.throws(() => { p.grad = other; }, { code: "UNSUPPORTED_DEVICE" });
      assert.equal(p.grad, old);
      assert.deepEqual(getTestRuntimeOwnership(session), before);
      other.close();
    }
    const wrongShape = session.tensor([1], { shape: [] });
    assert.throws(() => p.backward(wrongShape), { code: "SHAPE_MISMATCH" });
    const wrongDevice = session.tensor([1, 1]);
    assert.throws(() => p.backward(wrongDevice), { code: "UNSUPPORTED_DEVICE" });
    assert.equal(p.grad, old);
  } finally { await session.close(); }
});

test("disconnected backward inputs on another enabled device remain ignored", async () => {
  const session = createConnectedRuntimeSession(new WebGpuBackend(executionDevice()));
  try {
    const p = gpu(session, [2], { shape: [], requiresGrad: true });
    const disconnected = session.tensor([3], { requiresGrad: true });
    p.backward(undefined, { inputs: [disconnected, p, p] });
    assert.equal(disconnected.grad, null);
    assert.equal(p.grad.device, "webgpu");
    assert.deepEqual([...await p.grad.toArray()], [1]);
  } finally { await session.close(); }
});

test("clearing and dropping a computed GPU gradient cannot cancel its mandatory effect", async () => {
  const completion = deferred(), submitted = deferred();
  const acquired = executionDevice({ completion: () => completion.promise });
  const submit = acquired.queue.submit;
  acquired.queue.submit = commands => { submit(commands); submitted.resolve(); };
  const session = createConnectedRuntimeSession(new WebGpuBackend(acquired));
  const p = gpu(session, [2], { requiresGrad: true }), product = p.mul(p), loss = product.sum();
  loss.backward(); const gradient = p.grad;
  assert.equal(gradient.device, "webgpu");
  p.grad = null;
  for (const handle of [gradient, p, product, loss]) handle.close();
  await submitted.promise;
  assert.equal(getTestRuntimeOwnership(session).pendingCopies, 1);
  let completed = false;
  const finish = completeRuntimeSession(session).then(() => { completed = true; });
  assert.equal(completed, false);
  completion.resolve(); await finish;
  assert.ok(Object.values(getTestRuntimeOwnership(session)).every(value => value === 0));
  await session.close();
  assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
});

test("failed GPU gradient acquisition delivers its causal responsibility once", async () => {
  const acquired = executionDevice({ scopeError: () => ({ message: "controlled gradient execution failure" }) });
  const session = createConnectedRuntimeSession(new WebGpuBackend(acquired));
  const p = gpu(session, [2], { requiresGrad: true }), product = p.mul(p), loss = product.sum();
  loss.backward(); const gradient = p.grad;
  await assert.rejects(gradient.toArray(), { code: "BACKEND_STATUS_ERROR" });
  assert.equal(getTestRuntimeOwnership(session).undeliveredEffects, 0);
  const source = gpu(session, [3]);
  assert.throws(() => session.noGrad(() => p.copy_(source)), { code: "MUTATION_FAILED" });
  await completeRuntimeSession(session);
  await session.close();
  assert.equal(session.diagnostics().webgpu.unknownCompletionBytes, 0);
});

test("a prepared CPU backend cannot rescue conservative GPU gradient owner admission", async context => {
  const server = new RuntimeFixtureServer(fileURLToPath(new URL("../../../dist", import.meta.url)));
  const origin = await server.start(), acquired = executionDevice();
  context.mock.getter(globalThis, "navigator", () => ({
    gpu: { requestAdapter: async () => ({ requestDevice: async () => acquired }) },
  }));
  const session = await createWebGpuRuntimeSession({ manifestUrl: new URL("manifest.json", origin) });
  try {
    await prepareRuntimeSession(session);
    const leaves = Array.from({ length: 64 }, () => gpu(session, [2], { shape: [], requiresGrad: true }));
    let root = leaves[0];
    for (const leaf of leaves.slice(1)) {
      const next = root.add(leaf);
      if (root !== leaves[0]) root.close();
      root = next;
    }
    const before = getTestRuntimeOwnership(session), diagnostics = session.diagnostics();
    assert.throws(() => root.backward(), { code: "RESOURCE_EXHAUSTED" });
    assert.deepEqual(getTestRuntimeOwnership(session), before);
    assert.deepEqual(session.diagnostics(), diagnostics);
    assert.ok(leaves.every(leaf => leaf.grad === null));
    root.backward(undefined, { inputs: [leaves[0]] });
    assert.equal(leaves[0].grad.device, "webgpu");
  } finally { await session.close(); await server.close(); }
});
