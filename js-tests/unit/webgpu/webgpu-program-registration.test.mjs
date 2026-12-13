import assert from "node:assert/strict";
import { test } from "node:test";
import { Worker } from "node:worker_threads";
import { ConnectedWebGpuBackend } from "../../../dist/backends/webgpu/webgpu-connected-backend.js";
import { GPU_CONTROL_LENGTH, GPU_METRIC_LENGTH, WEBGPU_PAYLOAD_PROTOCOL_VERSION, retireGpuConnection }
  from "../../../dist/backends/webgpu/webgpu-connection.js";
import { ExecutableProgram } from "../../../dist/execution/executable-program.js";
import { captureTensorData } from "../../../dist/execution/tensor-payload.js";
import { createConnectedRuntimeSession } from "../../../dist/runtime/runtime.js";
import { getTestRuntimeSemanticOwnership } from "../../../dist/testing.js";
import { captureForwardVariant } from "../../../dist/runtime/program-formation.js";
import { programDefinitionBytes, PROGRAM_BYTE_LIMIT } from "../../../dist/execution/program-retention.js";
import { PythonRuntimeBridge } from "../../../dist/frontends/python/python-runtime-bridge.js";
import { inspectExecutionFailureContext } from "../../../dist/shared/errors.js";

function addition(dtype = "float32", source = "Tensor.add") {
  const provenance = { source, operation: "add" };
  const kind = { float32: "add-f32", float16: "add-f16", bfloat16: "add-bf16" }[dtype];
  const values = [0, 1].map(slot => ({ slot, storageSlot: slot, dtype, device: "webgpu", shape: [1],
    layout: "contiguous", source: slot ? "computed" : "binding", provenance }));
  return new ExecutableProgram(values, [{ kind, inputs: [0, 0], output: 1, provenance }], 1);
}

async function connection(t) {
  const gate = new Int32Array(new SharedArrayBuffer(4));
  function resume() {
    Atomics.store(gate, 0, 0x7fffffff);
    Atomics.notify(gate, 0);
  }
  resume();
  const worker = new Worker(new URL("./helpers/physical-worker.mjs", import.meta.url),
    { workerData: { gate: gate.buffer, mode: "controlled" } });
  const physical = new MessageChannel(), supervision = new MessageChannel();
  const control = new Int32Array(new SharedArrayBuffer(GPU_CONTROL_LENGTH * 4));
  const metrics = new SharedArrayBuffer(GPU_METRIC_LENGTH * 8);
  const ready = Promise.withResolvers();
  worker.on("message", message => { if (message.kind === "ready") ready.resolve(message); });
  worker.on("error", ready.reject);
  const transport = { packets: [], alter: undefined };
  const post = physical.port1.postMessage.bind(physical.port1);
  physical.port1.postMessage = (message, transfer) => {
    if (message.kind === "execute") {
      transport.alter?.(message);
      transport.alter = undefined;
      transport.packets.push(message);
    }
    post(message, transfer);
  };
  worker.postMessage({ kind: "initialize", protocolVersion: WEBGPU_PAYLOAD_PROTOCOL_VERSION, port: physical.port2,
    control: control.buffer, metrics }, [physical.port2]);
  const { capabilities, diagnostics } = await ready.promise;
  const backend = new ConnectedWebGpuBackend({ connectionType: "tabgrad-webgpu", protocolVersion: WEBGPU_PAYLOAD_PROTOCOL_VERSION,
    port: physical.port1, supervision: supervision.port1, control: control.buffer, metrics, capabilities, diagnostics });
  t.after(async () => {
    resume();
    try { await backend.close(); }
    finally { await worker.terminate(); supervision.port2.close(); }
  });
  // The shared physical fixture always drains its first two submissions.
  // This primer and the first ordinary call precede any gated installation.
  await finish(backend, submit(backend, addition()));
  transport.packets.length = 0;
  return { backend, control, transport, hold: () => Atomics.store(gate, 0, 0), resume };
}

function submit(backend, program, value = 1, retain = false) {
  const hostData = captureTensorData([value], program.values[0].dtype);
  return backend.execute(program, new Map([[0, { hostData }]]), [retain, true]);
}

async function finish(backend, ticket) {
  const allocations = await ticket.result;
  await ticket.drained;
  for (const allocation of allocations.values()) backend.release(allocation);
  return allocations;
}

test("only acknowledged recurring definitions cross as references, with distinct live requests", async t => {
  const { backend, transport, control, hold, resume } = await connection(t);
  for (const dtype of ["float32", "float16", "bfloat16"]) {
    const program = addition(dtype);
    await finish(backend, submit(backend, program));
    const first = transport.packets.at(-1);
    assert.equal(first.program, program);
    assert.equal(first.programId, undefined);
    hold();
    const install = submit(backend, program);
    const second = transport.packets.at(-1);
    assert.equal(second.program, program);
    assert.ok(Number.isSafeInteger(second.programId));
    const overlap = submit(backend, program, 2);
    assert.equal(transport.packets.at(-1).program, program, "pending installation cannot be referenced");
    resume();
    await finish(backend, install);
    await finish(backend, overlap);
    const x = submit(backend, program, 3), y = submit(backend, program, 4, true);
    const [a, b] = transport.packets.slice(-2);
    assert.equal(a.programId, second.programId);
    assert.equal(b.programId, second.programId);
    assert.equal(a.program, undefined);
    assert.equal(b.program, undefined);
    assert.notEqual(a.completion, b.completion);
    assert.notEqual(a.requestId, b.requestId);
    assert.notDeepEqual(a.retainedSlots, b.retainedSlots);
    const ax = await finish(backend, x), ay = await finish(backend, y);
    assert.notEqual(ax.get(1), ay.get(1));
    assert.equal(ay.has(0), true);
    assert.equal(backend.diagnostics().ownedBufferBytes, 0);
  }
  retireGpuConnection(control);
  assert.throws(() => submit(backend, addition()), { code: "BACKEND_STATUS_ERROR" });
  assert.equal(transport.packets.length, 15);
});

test("failed installation, unknown and evicted references cannot execute or retry effects", async t => {
  const { backend, transport } = await connection(t);
  const program = addition();
  await finish(backend, submit(backend, program));
  transport.alter = message => { message.bindings[0].slot = 99; };
  const failed = submit(backend, program);
  await assert.rejects(failed.result, { code: "BACKEND_STATUS_ERROR" });
  await failed.drained;
  const bad = transport.packets.at(-1).programId;
  assert.ok(Number.isSafeInteger(bad));
  await finish(backend, submit(backend, program));
  assert.equal(transport.packets.at(-1).program, program);
  const id = transport.packets.at(-1).programId;
  assert.ok(id > bad);
  await finish(backend, submit(backend, program));
  assert.equal(transport.packets.at(-1).program, undefined);
  for (const stale of [bad, id + 1, -1, 0.5]) {
    const calls = backend.diagnostics().kernelCalls, sent = transport.packets.length;
    transport.alter = message => { delete message.program; message.programId = stale; };
    const request = submit(backend, addition());
    await assert.rejects(request.result, { code: "BACKEND_STATUS_ERROR" });
    await request.drained;
    assert.equal(backend.diagnostics().kernelCalls, calls);
    assert.equal(transport.packets.length, sent + 1);
  }
  for (let i = 0; i < 17; i++) {
    const fresh = addition();
    await finish(backend, submit(backend, fresh));
    await finish(backend, submit(backend, fresh));
  }
  transport.alter = message => { delete message.program; message.programId = id; };
  const evicted = submit(backend, addition());
  await assert.rejects(evicted.result, { code: "BACKEND_STATUS_ERROR" });
  await evicted.drained;
  await finish(backend, submit(backend, program));
  assert.equal(transport.packets.at(-1).program, program);
  assert.equal(backend.diagnostics().ownedBufferBytes, 0);
});

test("retained byte limits apply independently at both endpoints", async t => {
  const { backend, transport } = await connection(t);
  const before = backend.diagnostics().kernelCalls;
  const a = addition("float32", "a".repeat(300_000));
  const b = addition("float32", "b".repeat(300_000));
  const oversized = addition("float32", "z".repeat(2 ** 20));
  for (const program of [a, a, a, b, b, b, a, oversized, oversized, oversized]) {
    await finish(backend, submit(backend, program));
  }
  assert.deepEqual(transport.packets.map(p => p.program === undefined),
    [false, false, true, false, false, true, false, false, false, false]);
  assert.equal(transport.packets.at(-1).programId, undefined);
  transport.alter = message => { message.program = oversized; };
  const request = submit(backend, a);
  await assert.rejects(request.result, { code: "BACKEND_STATUS_ERROR" });
  await request.drained;
  assert.equal(backend.diagnostics().kernelCalls - before, 10);
});

test("the worker rejects unaccounted definition data and replays before submitting work", async t => {
  const { backend, transport } = await connection(t);
  const before = backend.diagnostics().kernelCalls;
  const a = addition();
  await finish(backend, submit(backend, a));
  await finish(backend, submit(backend, a));
  const installed = transport.packets.at(-1);
  const b = addition();
  await finish(backend, submit(backend, b));
  transport.alter = message => {
    message.program = structuredClone(message.program);
    message.program.values[0].provenance.payload = new Uint8Array(1024);
  };
  const altered = submit(backend, b);
  await assert.rejects(altered.result, { code: "BACKEND_STATUS_ERROR" });
  await altered.drained;
  transport.alter = message => {
    message.programId = installed.programId;
    message.keepProgramIds = [];
  };
  const replay = submit(backend, b);
  await assert.rejects(replay.result, { code: "BACKEND_STATUS_ERROR" });
  await replay.drained;
  await finish(backend, submit(backend, a));
  assert.equal(transport.packets.at(-1).program, undefined);
  assert.equal(backend.diagnostics().kernelCalls - before, 4);
});

test("late success cannot restore a registration evicted during physical drain", async t => {
  const { backend, transport, hold, resume } = await connection(t);
  const a = addition("float32", "a".repeat(300_000));
  const b = addition("float32", "b".repeat(300_000));
  await finish(backend, submit(backend, a));
  hold();
  const install = submit(backend, a);
  const old = transport.packets.at(-1).programId;
  const first = submit(backend, b);
  const replacement = submit(backend, b);
  assert.deepEqual(transport.packets.at(-1).keepProgramIds, []);
  // Rejection of the pending replacement on this ordered port proves the
  // worker has processed both installs while the queue is still held.
  const pending = transport.packets.at(-1).programId;
  assert.ok(pending > old);
  transport.alter = message => { delete message.program; message.programId = pending; };
  const barrier = submit(backend, addition());
  await assert.rejects(barrier.result, { code: "BACKEND_STATUS_ERROR" });
  await barrier.drained;
  resume();
  for (const ticket of [install, first, replacement]) await finish(backend, ticket);
  await finish(backend, submit(backend, b));
  assert.equal(transport.packets.at(-1).program, undefined);
  transport.alter = message => { delete message.program; message.programId = old; };
  const stale = submit(backend, addition());
  await assert.rejects(stale.result, { code: "BACKEND_STATUS_ERROR" });
  await stale.drained;
  await finish(backend, submit(backend, a));
  assert.equal(transport.packets.at(-1).program, a);
  assert.equal(transport.packets.at(-1).programId, undefined);
  assert.equal(backend.diagnostics().ownedBufferBytes, 0);
});

test("the worker independently checks aggregate metadata even for individually admissible installs", async t => {
  const { backend, transport } = await connection(t);
  const a = addition("float32", "a".repeat(300_000));
  const b = addition("float32", "b".repeat(300_000));
  await finish(backend, submit(backend, a));
  await finish(backend, submit(backend, a));
  const old = transport.packets.at(-1).programId;
  await finish(backend, submit(backend, b));
  const before = backend.diagnostics().kernelCalls;
  transport.alter = message => { message.keepProgramIds = [old]; };
  const failed = submit(backend, b);
  await assert.rejects(failed.result, { code: "BACKEND_STATUS_ERROR" });
  await failed.drained;
  assert.equal(backend.diagnostics().kernelCalls, before);
  await finish(backend, submit(backend, b));
  await finish(backend, submit(backend, b));
  assert.equal(transport.packets.at(-1).program, undefined);
  assert.equal(backend.diagnostics().ownedBufferBytes, 0);
});

test("a new connection needs its own acknowledgement even for an identical program object", async t => {
  const prior = await connection(t);
  const program = addition();
  for (let i = 0; i < 3; i++) await finish(prior.backend, submit(prior.backend, program));
  const reference = prior.transport.packets.at(-1);
  assert.equal(reference.program, undefined);
  assert.ok(Number.isSafeInteger(reference.programId));
  await prior.backend.close();
  assert.throws(() => submit(prior.backend, program), { code: "BACKEND_STATUS_ERROR" });
  const { backend, transport } = await connection(t);
  transport.alter = message => { delete message.program; message.programId = reference.programId; };
  const stale = submit(backend, addition());
  await assert.rejects(stale.result, { code: "BACKEND_STATUS_ERROR" });
  await stale.drained;
  await finish(backend, submit(backend, program));
  assert.equal(transport.packets.at(-1).program, program);
  assert.equal(transport.packets.at(-1).programId, undefined);
});

test("managed forward binds current resident roles and leaves misses completely ordinary", async t => {
  const { backend, transport, control } = await connection(t);
  const session = createConnectedRuntimeSession(backend);
  const bridge = new PythonRuntimeBridge(session);
  const region = bridge.forwardRegion();
  const tensor = (data = [1], options = {}) => session.tensor(data, { device: "webgpu", ...options });
  try {
    const x = tensor(), y = tensor(), z = tensor(), tracked = tensor([1], { requiresGrad: true });
    const half = tensor([2], { dtype: "float16" }), wide = tensor([1, 2]);
    assert.throws(() => region.tryInvoke(x, y), { code: "PYTHON_SYNC_CONTEXT_REQUIRED" });
    await bridge.runManaged(async () => {
      for (const handle of [x, y, z, tracked, half, wide]) bridge.observe(handle);
      assert.equal(region.tryInvoke(x, y), null);
      const output = x.mul(y);
      const reads = backend.diagnostics().readbackBytes;
      region.capture(output, x, y);
      const first = transport.packets.at(-1);
      assert.equal(getTestRuntimeSemanticOwnership(session).forwardVariantBytes,
        programDefinitionBytes(first.program) + 8 * (6 + 2));
      const a = region.tryInvoke(z, y), b = region.tryInvoke(y, x);
      const [install, hit] = transport.packets.slice(-2);
      assert.equal(first.program, install.program);
      assert.ok(Number.isSafeInteger(install.programId));
      assert.equal(hit.programId, install.programId);
      assert.equal(hit.program, undefined);
      assert.notEqual(install.bindings[0].resident, first.bindings[0].resident);
      assert.equal(hit.bindings[1].resident, first.bindings[0].resident);
      assert.notEqual(install.completion, hit.completion);
      assert.notEqual(a, b);
      assert.notEqual(a, output);
      assert.equal(backend.diagnostics().readbackBytes, reads);
      assert.equal(session.diagnostics().liveOperationRecords, 0);
      const count = transport.packets.length;
      for (const input of [tracked, half, wide, x, x.view([1]), tensor(), x.add(y)]) {
        assert.equal(region.tryInvoke(x, input), null);
      }
      assert.equal(bridge.forwardRegion().tryInvoke(x, y), null);
      session.noGrad(() => assert.equal(region.tryInvoke(x, y), null));
      assert.equal(transport.packets.length, count);
      const deferred = x.add(y);
      assert.ok(getTestRuntimeSemanticOwnership(session).retainedProgramBytes > 0);
      retireGpuConnection(control);
      assert.equal(region.tryInvoke(x, y), null);
      await assert.rejects(deferred.toArray(), { code: "BACKEND_STATUS_ERROR" });
      assert.equal(getTestRuntimeSemanticOwnership(session).retainedProgramBytes, 0);
      assert.equal(backend.retirement.aborted, true);
      assert.equal(getTestRuntimeSemanticOwnership(session).forwardVariantBytes, 0);
      assert.equal(transport.packets.length, count);
    });
  } finally { await session.close(); }
  assert.equal(session.diagnostics().liveRequestLeases, 0);
});

test("forward capture commits only on success and a failed hit never replays", async t => {
  const { backend, transport } = await connection(t);
  const session = createConnectedRuntimeSession(backend);
  const bridge = new PythonRuntimeBridge(session);
  try {
    await bridge.runManaged(async () => {
      const x = session.tensor([1], { device: "webgpu" }), y = session.tensor([2], { device: "webgpu" });
      bridge.observe(x);
      bridge.observe(y);
      const region = bridge.forwardRegion();
      const miss = x.add(y);
      const fail = run => {
        const before = transport.packets.length;
        transport.alter = message => { message.bindings[0].slot = 99; };
        assert.throws(run, error => {
          assert.equal(error.code, "BACKEND_STATUS_ERROR");
          assert.equal(inspectExecutionFailureContext(error).provenance.source, "Tensor.add");
          return true;
        });
        assert.equal(transport.packets.length, before + 1);
      };
      fail(() => region.capture(miss, x, y));
      assert.equal(getTestRuntimeSemanticOwnership(session).forwardVariantBytes, 0);
      assert.equal(region.tryInvoke(x, y), null);
      region.capture(miss, x, y);
      const live = session.diagnostics().liveTensorHandles;
      fail(() => region.tryInvoke(x, y));
      assert.equal(session.diagnostics().liveTensorHandles, live);
      region.tryInvoke(x, y).close();
      for (let i = 0; i < 16; ++i) {
        const output = x.mul(y);
        bridge.forwardRegion().capture(output, x, y);
        output.close();
      }
      assert.equal(region.tryInvoke(x, y), null);
    });
  } finally { await session.close(); }
  assert.equal(backend.diagnostics().ownedBufferBytes, 0);
});

test("a pending request forces ordinary demand and keeps its pins until close drains", async t => {
  const { backend, transport, hold, resume } = await connection(t);
  const session = createConnectedRuntimeSession(backend);
  const bridge = new PythonRuntimeBridge(session);
  const region = bridge.forwardRegion();
  try {
    await bridge.runManaged(async () => {
      const x = session.tensor([1], { device: "webgpu" }), y = session.tensor([2], { device: "webgpu" });
      bridge.observe(x);
      bridge.observe(y);
      region.capture(x.add(y), x, y);
      region.tryInvoke(x, y).close();
      hold();
      const pending = x.mul(y).toArray();
      const sent = transport.packets.length;
      assert.equal(region.tryInvoke(x, y), null);
      const ordinary = x.add(y);
      region.capture(ordinary, x, y);
      assert.equal(transport.packets.length, sent);
      assert.ok(session.diagnostics().liveRequestLeases > 0);
      const closing = session.close();
      assert.throws(() => region.tryInvoke(x, y), { code: "CLOSED_SESSION" });
      resume();
      await Promise.all([pending, closing]);
      assert.equal(getTestRuntimeSemanticOwnership(session).forwardVariantBytes, 0);
    });
  } finally { resume(); await session.close(); }
  assert.equal(session.diagnostics().liveRequestLeases, 0);
  assert.equal(backend.diagnostics().ownedBufferBytes, 0);
});

test("resident variants charge definition and role bytes before eviction", () => {
  const entries = [], input = {}, terminal = {};
  function capture(source) {
    const program = addition("float32", source);
    captureForwardVariant(entries, Symbol(), true, [input], terminal, {
      program, bindings: new Map([[0, { resident: {} }]]), valuesBySlot: new Map([[0, input]]),
    });
    return program;
  }
  const first = capture("x".repeat(200_000));
  assert.ok(entries[0].bytes > PROGRAM_BYTE_LIMIT / 2);
  assert.equal(entries[0].program, first);
  const next = capture("y".repeat(200_000));
  assert.deepEqual(entries.map(entry => entry.program), [next]);
  capture("z".repeat(400_000));
  assert.deepEqual(entries.map(entry => entry.program), [next]);
});
