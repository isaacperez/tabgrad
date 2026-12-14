import assert from "node:assert/strict";
import { test } from "node:test";
import { float32TensorPayload } from "../../../dist/execution/tensor-payload.js";
import { WebGpuBackend } from "../../../dist/backends/webgpu/webgpu-backend.js";
import { ExecutableProgram } from "../../../dist/execution/executable-program.js";
import { executionDevice, deferred } from "./helpers/webgpu-device.mjs";
import { createConnectedRuntimeSession, completeRuntimeSession } from "../../../dist/runtime/runtime.js";
import { getTestTensorVersion } from "../../../dist/testing.js";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { createWebGpuRuntimeSession } from "../../../dist/runtime/runtime.js";
import { RuntimeFixtureServer } from "../../fixtures/runtime-fixture-server.mjs";
import { inspectExecutionFailureContext } from "../../../dist/shared/errors.js";

function coefficientProgram(length = 65, alphas = [0xbdcccccd, 0x3f000000]) {
  const provenance = { operation: "add-alpha", source: "SGD.step" };
  const values = Array.from({ length: alphas.length + 2 }, (_, slot) => ({ slot, storageSlot: slot,
    dtype: "float32", device: "webgpu", layout: "contiguous", shape: [length],
    source: slot < 2 ? "binding" : "computed", provenance }));
  const computations = alphas.map((alphaBits, index) => ({ kind: "add-alpha-f32", alphaBits,
    inputs: [index === 0 ? 0 : index + 1, 1], output: index + 2, provenance }));
  return new ExecutableProgram(values, computations, values.length - 1);
}

function hostBindings(length) {
  return new Map([[0, { hostData: float32TensorPayload(new Float32Array(length).fill(2)) }],
    [1, { hostData: float32TensorPayload(new Float32Array(length).fill(3)) }]]);
}

test("actual JavaScript collection retires unrooted GPU optimizer/parameter/gradient cycles", () => {
  const result = execFileSync(process.execPath, ["--expose-gc", "--max-old-space-size=512",
    fileURLToPath(new URL("../../fixtures/sgd-gpu-finalization-child.mjs", import.meta.url))],
  { encoding: "utf8", timeout: 30_000 });
  const rows = JSON.parse(result);
  assert.equal(rows.length, 5);
  for (const row of rows) assert.ok(Object.values(row.owners).every(value => value === 0));
});

test("ordinary GPU SGD preserves capture, gradient identity and dropped mandatory updates", async () => {
  const acquired = executionDevice(), session = createConnectedRuntimeSession(new WebGpuBackend(acquired));
  try {
    const p = session.tensor([2], { device: "webgpu", requiresGrad: true });
    const g = session.tensor([3], { device: "webgpu" }); p.grad = g;
    const group = { params: [p], lr: 0.1 };
    const optimizer = session.sgd([group]);
    assert.equal(optimizer.paramGroups[0], group);
    assert.equal(group.params[0], p);
    assert.equal(optimizer.step(), undefined);
    assert.equal(p.grad, g);
    assert.equal(getTestTensorVersion(p), 1);
    group.lr = 2;
    optimizer.zeroGrad();
    assert.equal(p.grad, null);
    p.close(); g.close(); optimizer.close();
    await completeRuntimeSession(session);
    assert.equal(acquired.bindingGroups.length, 1);
    assert.deepEqual([...new Uint32Array(acquired.bindingGroups[0][3].resource.buffer.data)], [0xbdcccccd, 0, 0, 0]);
    assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
  } finally { await session.close(); }
});

test("numeric GPU reset preserves canonical gradient and alias versions on its device", async () => {
  for (const length of [0, 1, 65]) {
    const session = createConnectedRuntimeSession(new WebGpuBackend(executionDevice()));
    try {
      const p = session.tensor(new Float32Array(length), { device: "webgpu" });
      const g = session.tensor(new Float32Array(length).fill(7), { device: "webgpu", requiresGrad: true });
      const alias = g.view([length]); p.grad = g;
      const optimizer = session.sgd([p]);
      optimizer.zeroGrad(false);
      assert.equal(p.grad, g);
      assert.equal(g.device, "webgpu");
      assert.equal(g.requiresGrad, false);
      assert.equal(getTestTensorVersion(g), 1);
      assert.equal(getTestTensorVersion(alias), 1);
      await completeRuntimeSession(session);
      optimizer.close(); p.close(); g.close(); alias.close();
    } finally { await session.close(); }
    assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
  }
});

test("mixed SGD groups execute per occurrence without transferring GPU values to CPU", async (context) => {
  const fixtures = new RuntimeFixtureServer(fileURLToPath(new URL("../../../dist", import.meta.url)));
  const distributionUrl = await fixtures.start(), acquired = executionDevice();
  context.mock.getter(globalThis, "navigator", () => ({ gpu: {
    requestAdapter: async () => ({ requestDevice: async () => acquired }),
  } }));
  const session = await createWebGpuRuntimeSession({ manifestUrl: new URL("manifest.json", distributionUrl) });
  try {
    const p = session.tensor([2], { device: "webgpu" }), q = session.tensor([4]);
    const r = session.tensor([6], { device: "webgpu" }), s = session.tensor([8]);
    const pg = session.tensor([3], { device: "webgpu" }), qg = session.tensor([6]);
    const rg = session.tensor([4], { device: "webgpu" }), sg = session.tensor([2]);
    p.grad = pg; q.grad = qg; r.grad = rg; s.grad = sg;
    const optimizer = session.sgd([{ params: [p, q], lr: 0.5 }, { params: [s, r], lr: 0.25 }]);
    optimizer.step();
    assert.deepEqual([...await q.toArray()], [1]);
    assert.deepEqual([...await s.toArray()], [7.5]);
    await completeRuntimeSession(session);
    assert.equal(session.diagnostics().webgpu.readbackBytes, 0);
    assert.equal(session.diagnostics().webgpu.uploadBytes, 16);
    assert.deepEqual(acquired.bindingGroups.map(entries => new Uint32Array(entries[3].resource.buffer.data)[0]),
      [0xbf000000, 0xbe800000]);
    for (const [parameter, gradient] of [[p, pg], [q, qg], [r, rg], [s, sg]]) {
      assert.equal(parameter.grad, gradient);
      assert.equal(getTestTensorVersion(parameter), 1);
    }
    optimizer.zeroGrad(false);
    await completeRuntimeSession(session);
    assert.equal(pg.device, "webgpu"); assert.equal(qg.device, "cpu");
    optimizer.close();
    for (const handle of [p, q, r, s, pg, qg, rg, sg]) handle.close();
  } finally { await session.close(); await fixtures.close(); }
});

test("failed SGD preparation retains source/slot provenance and a once-delivered mutation barrier", async () => {
  const original = new Error("coefficient pipeline failed"), acquired = executionDevice();
  acquired.createComputePipelineAsync = async () => { throw original; };
  const session = createConnectedRuntimeSession(new WebGpuBackend(acquired));
  try {
    const p = session.tensor([2], { device: "webgpu" }), g = session.tensor([3], { device: "webgpu" });
    p.grad = g; const optimizer = session.sgd([p]); optimizer.step();
    await assert.rejects(p.toArray(), error => {
      const failure = inspectExecutionFailureContext(error);
      assert.equal(error.cause, original);
      assert.equal(failure.provenance.source, "SGD.step");
      assert.equal(failure.programValueSlot, failure.program.computations.find(step => step.kind === "add-alpha-f32").output);
      return true;
    });
    assert.throws(() => optimizer.step(), { code: "MUTATION_FAILED" });
    await completeRuntimeSession(session);
    assert.equal(acquired.shaderSources.length, 1);
    assert.equal(acquired.buffers.length, 0);
    optimizer.close(); p.close(); g.close();
  } finally { await session.close(); }
});

for (const unknown of [false, true]) {
  test(`dropped GPU SGD close preserves ${unknown ? "unknown" : "confirmed"} packet completion`, async () => {
    const gate = deferred(), submitted = deferred(), acquired = executionDevice({ completion: () => gate.promise });
    const submit = acquired.queue.submit;
    acquired.queue.submit = commands => { submit(commands); submitted.resolve(); };
    const session = createConnectedRuntimeSession(new WebGpuBackend(acquired));
    const p = session.tensor([2], { device: "webgpu" }), g = session.tensor([3], { device: "webgpu" });
    p.grad = g; const optimizer = session.sgd([p]); optimizer.step();
    optimizer.zeroGrad(); optimizer.close(); p.close(); g.close();
    await submitted.promise;
    const before = session.diagnostics().webgpu.ownedBufferBytes;
    assert.equal(before, 28); // Three scalar buffers plus this dispatch's immutable packet.
    let finished = false; const closing = session.close().then(() => { finished = true; });
    const outcome = unknown ? assert.rejects(closing, { code: "BACKEND_STATUS_ERROR" }) : closing;
    await new Promise(resolve => setImmediate(resolve)); assert.equal(finished, false);
    if (unknown) gate.reject(new Error("unknown coefficient completion")); else gate.resolve();
    await outcome;
    assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
    assert.equal(session.diagnostics().webgpu.unknownCompletionBytes, unknown ? before : 0);
    assert.equal(session.diagnostics().liveRequestLeases, 0);
  });
}

// This device controls storage and completion; it does not execute numerical shaders.
test("coefficient computations retain distinct immutable packets and share one kind pipeline", async () => {
  const acquired = executionDevice(), backend = new WebGpuBackend(acquired);
  try {
    assert.ok(backend.capabilities.computations.includes("add-alpha-f32"));
    const program = coefficientProgram();
    await backend.prepare(program);
    const ticket = backend.execute(program, hostBindings(65), program.values.map(() => false));
    const retained = await ticket.result; await ticket.drained;
    assert.equal(acquired.shaderSources.length, 1);
    assert.deepEqual(acquired.dispatches, [2, 2]);
    const first = acquired.bindingGroups[0][3].resource.buffer;
    const second = acquired.bindingGroups[1][3].resource.buffer;
    assert.notEqual(first, second);
    assert.deepEqual([...new Uint32Array(first.data)], [0xbdcccccd, 0, 0, 0]);
    assert.deepEqual([...new Uint32Array(second.data)], [0x3f000000, 0, 0, 0]);
    assert.ok(first.destroyed && second.destroyed);
    assert.equal(backend.diagnostics().ownedBufferBytes, 65 * 4);
    for (const allocation of retained.values()) backend.release(allocation);
    await backend.prepare(coefficientProgram(1, [0x7fc00000, 0x80000000]));
    assert.equal(acquired.shaderSources.length, 1);
    assert.equal(backend.diagnostics().ownedBufferBytes, 0);
  } finally { await backend.close(); }
});

test("coefficient launch handles empty and partial workgroups without metadata for skipped arithmetic", async () => {
  for (const length of [0, 1, 63, 64, 65, 127, 128, 129]) {
    const acquired = executionDevice(), backend = new WebGpuBackend(acquired);
    try {
      const program = coefficientProgram(length, [0xbdcccccd]);
      await backend.prepare(program);
      const ticket = backend.execute(program, hostBindings(length), program.values.map(() => false));
      const retained = await ticket.result; await ticket.drained;
      assert.deepEqual(acquired.dispatches, length ? [Math.ceil(length / 64)] : []);
      assert.equal(acquired.bindingGroups.length, length ? 1 : 0);
      assert.equal(backend.diagnostics().ownedBufferBytes, Math.max(4, length * 4));
      for (const allocation of retained.values()) backend.release(allocation);
      assert.equal(backend.diagnostics().ownedBufferBytes, 0);
      assert.ok(acquired.buffers.every(buffer => buffer.destroyed));
    } finally { await backend.close(); }
  }
});

test("coefficient capability requires its 16-byte immutable packet even for empty programs", async () => {
  const acquired = executionDevice(); acquired.limits.maxBufferSize = 8;
  const backend = new WebGpuBackend(acquired);
  try {
    assert.equal(backend.capabilities.computations.includes("add-alpha-f32"), false);
    assert.throws(() => backend.prepare(coefficientProgram(0, [0])), { code: "BACKEND_CAPABILITY_MISMATCH" });
    assert.equal(acquired.shaderSources.length, 0);
    assert.equal(acquired.buffers.length, 0);
  } finally { await backend.close(); }
});

test("resident packet write failure preserves its queued obligation before submit", async () => {
  const acquired = executionDevice(), backend = new WebGpuBackend(acquired), gate = deferred();
  const initial = coefficientProgram(1, []);
  const uploaded = backend.execute(initial, hostBindings(1), [true, true]);
  const residents = await uploaded.result; await uploaded.drained;
  const before = backend.diagnostics().ownedBufferBytes;
  const original = new Error("queued coefficient write failed");
  const write = acquired.queue.writeBuffer;
  acquired.queue.writeBuffer = (...args) => { write(...args); throw original; };
  acquired.queue.onSubmittedWorkDone = () => gate.promise;
  const program = coefficientProgram(1, [0x3f000000]);
  await backend.prepare(program);
  const ticket = backend.execute(program, new Map([[0, { resident: residents.get(0) }],
    [1, { resident: residents.get(1) }]]), [true, true, false]);
  await assert.rejects(ticket.result, error => error.cause === original);
  let drained = false; const drainage = ticket.drained.then(() => { drained = true; });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(drained, false);
  assert.equal(backend.diagnostics().ownedBufferBytes, before + 20);
  assert.equal(acquired.bindingGroups.length, 0);
  gate.resolve(); await drainage;
  assert.equal(backend.diagnostics().ownedBufferBytes, before);
  for (const allocation of residents.values()) backend.release(allocation);
  await backend.close();
});

test("resident coefficient packet writes require independent drain after encoding fails before submit", async () => {
  const gate = deferred(), acquired = executionDevice();
  const backend = new WebGpuBackend(acquired);
  const initial = coefficientProgram(1, []);
  const initialTicket = backend.execute(initial, hostBindings(1), [true, true]);
  const residents = await initialTicket.result; await initialTicket.drained;
  const before = backend.diagnostics().ownedBufferBytes;
  const original = new Error("coefficient bind failure");
  acquired.createBindGroup = () => { throw original; };
  acquired.queue.onSubmittedWorkDone = () => gate.promise;
  const program = coefficientProgram(1, [0xbdcccccd]);
  await backend.prepare(program);
  const ticket = backend.execute(program, new Map([[0, { resident: residents.get(0) }],
    [1, { resident: residents.get(1) }]]), [true, true, false]);
  await assert.rejects(ticket.result, error => error.cause === original && error.details.programValueSlot === 2);
  let drained = false; const drainage = ticket.drained.then(() => { drained = true; });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(drained, false);
  assert.equal(backend.diagnostics().ownedBufferBytes, before + 4 + 16);
  assert.equal(backend.diagnostics().pendingSubmissions, 1);
  assert.ok(acquired.buffers.every(buffer => !buffer.destroyed));
  gate.resolve(); await drainage;
  assert.equal(backend.diagnostics().ownedBufferBytes, before);
  for (const allocation of residents.values()) backend.release(allocation);
  await backend.close();
  assert.ok(acquired.buffers.every(buffer => buffer.destroyed));
});

async function residentUpdates(acquired, sizes, limits) {
  const backend = new WebGpuBackend(acquired);
  const session = createConnectedRuntimeSession(backend, limits);
  const parameters = [];
  for (const size of sizes) {
    const p = session.tensor(new Float32Array(size).fill(2), { device: "webgpu" });
    const g = session.tensor(new Float32Array(size).fill(3), { device: "webgpu" });
    p.grad = g;
    await p.toArray(); await g.toArray();
    parameters.push(p);
  }
  const submissions = [];
  const submit = acquired.queue.submit;
  let previous = acquired.dispatches.length;
  acquired.queue.submit = commands => {
    submissions.push(acquired.dispatches.length - previous);
    previous = acquired.dispatches.length;
    submit(commands);
  };
  return { session, parameters, submissions, backend };
}

test("resident updates share bounded submissions and keep every result and version", async () => {
  const acquired = executionDevice();
  const { session, parameters, submissions } = await residentUpdates(acquired, Array(19).fill(1));
  try {
    const optimizer = session.sgd(parameters);
    for (let step = 1; step <= 3; step++) {
      optimizer.step();
      await completeRuntimeSession(session);
      assert.deepEqual(submissions.splice(0), [8, 8, 3]);
      assert.ok(parameters.every(p => getTestTensorVersion(p) === step));
      assert.equal(session.diagnostics().liveRequestLeases, 0);
      assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 19 * 8);
    }
    assert.equal(new Set(acquired.bindingGroups.map(group => group[2].resource.buffer)).size, 57);
    optimizer.close();
  } finally { await session.close(); }
  assert.ok(acquired.buffers.every(buffer => buffer.destroyed));
});

test("a later encoding failure keeps every submitted member pinned through queued packet drain", async () => {
  const acquired = executionDevice(), gate = deferred();
  const { session, parameters, submissions } = await residentUpdates(acquired, [1, 1, 1]);
  const failure = new Error("second binding");
  const bind = acquired.createBindGroup;
  acquired.createBindGroup = descriptor => {
    if (acquired.bindingGroups.length === 1) throw failure;
    return bind(descriptor);
  };
  acquired.queue.onSubmittedWorkDone = () => gate.promise;
  const optimizer = session.sgd(parameters);
  optimizer.step();
  const completion = completeRuntimeSession(session);
  const rejected = assert.rejects(completion, error => error.cause === failure && error.details.programValueSlot === 5);
  try {
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(submissions, []);
    assert.equal(session.diagnostics().liveRequestLeases, 3);
    assert.equal(session.diagnostics().webgpu.pendingSubmissions, 1);
    assert.throws(() => optimizer.step(), { code: "MUTATION_FAILED" });
  } finally {
    gate.resolve();
    await rejected;
    await completeRuntimeSession(session);
    optimizer.close();
    await session.close();
  }
  assert.ok(acquired.buffers.every(buffer => buffer.destroyed));
});

test("the physical prefix charges packed words and per-dispatch metadata against available headroom", async () => {
  const { independentSubmissionLength } = await import("../../../dist/backends/webgpu/kernel-dispatch.js");
  const values = [], computations = [];
  const provenance = { operation: "add", source: "Tensor.add" };
  for (const [dtype, kind, size] of [["float32", "add-f32", 10], ["float16", "add-f16", 1], ["bfloat16", "mul-bf16", 3]]) {
    const start = values.length;
    for (const source of ["binding", "binding", "computed"]) {
      values.push({ slot: values.length, storageSlot: values.length, shape: [size], dtype, device: "webgpu",
        layout: "contiguous", source, provenance });
    }
    computations.push({ kind, inputs: [start, start + 1], output: start + 2, provenance });
  }
  const program = new ExecutableProgram(values, computations, 2), { limits } = executionDevice();
  // Largest dispatch needs 40 bytes. Packed outputs use 4 and 8, each with a three-word packet.
  assert.equal(independentSubmissionLength(program, limits, 36), 3);
  assert.equal(independentSubmissionLength(program, limits, 35), 2);
  assert.equal(independentSubmissionLength(program, limits, 15), 1);
});

test("byte pressure splits resident writes before submission without changing admission", async () => {
  for (const [spare, expected] of [[19, [1, 1]], [20, [2]]]) {
    const { session, parameters, submissions } = await residentUpdates(executionDevice(), [1, 1],
      { updateBackingBytes: 24 + spare });
    try {
      const optimizer = session.sgd(parameters);
      optimizer.step();
      await completeRuntimeSession(session);
      assert.deepEqual(submissions, expected);
      optimizer.close();
    } finally { await session.close(); }
  }
});

test("packet cleanup failure preserves the execution error and drains the other members", async () => {
  const acquired = executionDevice(), backend = new WebGpuBackend(acquired);
  const original = new Error("failed submit"), cleanup = new Error("first packet cleanup");
  acquired.queue.submit = () => { throw original; };
  const write = acquired.queue.writeBuffer;
  let first = true;
  acquired.queue.writeBuffer = (buffer, offset, data) => {
    write(buffer, offset, data);
    if (data.byteLength === 16 && first) {
      first = false;
      buffer.destroy = () => { buffer.destroyed = true; throw cleanup; };
    }
  };
  const program = coefficientProgram(1);
  await backend.prepare(program);
  const ticket = backend.execute(program, hostBindings(1), [true, true, true, true]);
  await assert.rejects(ticket.result, error => error.cause === original);
  await ticket.drained;
  assert.ok(acquired.buffers.every(buffer => buffer.destroyed));
  await assert.rejects(backend.close(), error => error === cleanup);
  assert.equal(backend.diagnostics().ownedBufferBytes, 0);
  assert.equal(acquired.destroyed, 1);
});

test("a second writer retirement error preserves its predecessor and fails successors in order", async () => {
  const acquired = executionDevice();
  const { session, parameters, submissions } = await residentUpdates(acquired, [1, 1, 1]);
  const failure = new Error("second previous allocation");
  // Each pair is primed with one data and one readback buffer per tensor.
  const second = acquired.buffers[4], destroy = second.destroy;
  second.destroy = () => { destroy.call(second); throw failure; };
  const optimizer = session.sgd(parameters);
  try {
    optimizer.step();
    await assert.rejects(completeRuntimeSession(session), error =>
      error.cause === failure && inspectExecutionFailureContext(error).programValueSlot === 5);
    assert.deepEqual(submissions, [3]);
    assert.deepEqual(parameters.map(getTestTensorVersion), [1, 1, 1]);
    await parameters[0].toArray();
    for (const p of parameters.slice(1)) await assert.rejects(p.toArray(), error => {
      const context = inspectExecutionFailureContext(error);
      return error.cause === failure && context.programValueSlot === 5 && context.provenance.source === "SGD.step";
    });
    assert.throws(() => optimizer.step(), { code: "MUTATION_FAILED" });
    optimizer.close();
  } finally { await session.close(); }
});

test("group and dependency boundaries keep every occurrence in FIFO order", async () => {
  const { session, parameters: [p, q, r, s], submissions } = await residentUpdates(executionDevice(), [1, 1, 1, 1]);
  try {
    const groups = session.sgd([{ params: [p, q] }, { params: [r, s] }]);
    groups.step();
    await completeRuntimeSession(session);
    assert.deepEqual(submissions.splice(0), [2, 2]);
    groups.close();
    p.grad = q; q.grad = p;
    const crossed = session.sgd([p, q, r, s]);
    crossed.step();
    await completeRuntimeSession(session);
    assert.deepEqual(submissions.splice(0), [1, 3]);
    crossed.close();
    p.grad = null;
    const alias = q.view([1]);
    r.grad = alias;
    const views = session.sgd([p, q, r, s]);
    views.step();
    await completeRuntimeSession(session);
    assert.deepEqual(submissions.splice(0), [1, 1, 1]);
    assert.deepEqual([p, q, r, s].map(getTestTensorVersion), [2, 3, 3, 3]);
    views.close(); alias.close();
  } finally { await session.close(); }
});

test("admission failure flushes the accepted prefix under the original backing limit", async () => {
  const { session, parameters, submissions } = await residentUpdates(executionDevice(), [1, 1, 1], { updateBackingBytes: 32 });
  try {
    const optimizer = session.sgd(parameters);
    assert.throws(() => optimizer.step(), { code: "RESOURCE_EXHAUSTED" });
    await completeRuntimeSession(session);
    assert.deepEqual(parameters.map(getTestTensorVersion), [1, 1, 0]);
    assert.deepEqual(submissions, [1, 1]);
    assert.equal(session.diagnostics().liveRequestLeases, 0);
    optimizer.close();
  } finally { await session.close(); }
});

test("a dropped grouped submission keeps all pins until completion or terminal loss", async () => {
  for (const lose of [false, true]) {
    const acquired = executionDevice();
    const { session, parameters, submissions } = await residentUpdates(acquired, [1, 1, 1]);
    const gate = deferred(), submitted = deferred();
    acquired.queue.onSubmittedWorkDone = () => { submitted.resolve(); return gate.promise; };
    const optimizer = session.sgd(parameters);
    optimizer.step();
    optimizer.zeroGrad(); optimizer.close();
    for (const p of parameters) p.close();
    await submitted.promise;
    assert.deepEqual(submissions, [3]);
    assert.equal(session.diagnostics().liveRequestLeases, 3);
    const closing = session.close();
    if (lose) {
      acquired.lose();
      await assert.rejects(closing, { code: "BACKEND_STATUS_ERROR" });
      assert.ok(session.diagnostics().webgpu.unknownCompletionBytes > 0);
      gate.resolve();
    } else {
      gate.resolve();
      await closing;
    }
    assert.equal(session.diagnostics().liveRequestLeases, 0);
    assert.equal(session.diagnostics().webgpu.ownedBufferBytes, 0);
  }
});

test("failed output allocation retains the responsible member and earlier packet drain", async () => {
  const acquired = executionDevice(), gate = deferred();
  const { session, parameters, submissions } = await residentUpdates(acquired, [1, 2, 3]);
  const failure = new Error("second output allocation");
  const allocate = acquired.createBuffer;
  acquired.createBuffer = descriptor => {
    if (descriptor.size === 8) throw failure;
    return allocate(descriptor);
  };
  acquired.queue.onSubmittedWorkDone = () => gate.promise;
  const optimizer = session.sgd(parameters);
  optimizer.step();
  try {
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(submissions, []);
    assert.equal(session.diagnostics().liveRequestLeases, 3);
    assert.equal(session.diagnostics().webgpu.pendingSubmissions, 1);
    gate.resolve();
    await assert.rejects(completeRuntimeSession(session), error =>
      error.cause === failure && inspectExecutionFailureContext(error).programValueSlot === 5);
    await completeRuntimeSession(session);
    optimizer.close();
  } finally { gate.resolve(); await session.close(); }
  assert.ok(acquired.buffers.every(buffer => buffer.destroyed));
});

test("immediate follower observation reports the shared program and the original failing slot", async () => {
  for (const phase of ["preparation", "encoding", "submission"]) {
    const acquired = executionDevice();
    const { session, parameters, submissions } = await residentUpdates(acquired, [1, 1, 1]);
    const original = new Error(phase);
    if (phase === "preparation") acquired.createComputePipelineAsync = async () => { throw original; };
    if (phase === "submission") acquired.queue.submit = () => { throw original; };
    if (phase === "encoding") {
      const bind = acquired.createBindGroup;
      acquired.createBindGroup = descriptor => {
        if (acquired.bindingGroups.length === 1) throw original;
        return bind(descriptor);
      };
    }
    const optimizer = session.sgd(parameters);
    optimizer.step();
    try {
      for (const p of [parameters[2], parameters[0]]) {
        await assert.rejects(p.toArray(), error => {
          const context = inspectExecutionFailureContext(error);
          assert.equal(error.cause, original);
          assert.equal(context.provenance.source, "SGD.step");
          assert.equal(context.program.computations.length, 3);
          assert.equal(context.programValueSlot, phase === "encoding" ? 5 : 2);
          return true;
        });
      }
      await completeRuntimeSession(session);
      assert.equal(session.diagnostics().liveRequestLeases, 0);
      assert.deepEqual(submissions, []);
      optimizer.close();
    } finally { await session.close(); }
  }
});
