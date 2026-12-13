import assert from "node:assert/strict";
import { test } from "node:test";
import { Worker } from "node:worker_threads";
import { ConnectedWebGpuBackend } from "../../../dist/backends/webgpu/webgpu-connected-backend.js";
import { GPU_CONTROL_LENGTH, GPU_METRIC_LENGTH, WEBGPU_PAYLOAD_PROTOCOL_VERSION, retireGpuConnection }
  from "../../../dist/backends/webgpu/webgpu-connection.js";
import { ExecutableProgram } from "../../../dist/execution/executable-program.js";
import { captureTensorData } from "../../../dist/execution/tensor-payload.js";

function addition(dtype = "float32", source = "Tensor.add") {
  const provenance = { source, operation: "add" };
  const kind = { float32: "add-f32", float16: "add-f16", bfloat16: "add-bf16" }[dtype];
  const values = [0, 1].map(slot => ({ slot, storageSlot: slot, dtype, device: "webgpu", shape: [1],
    layout: "contiguous", source: slot ? "computed" : "binding", provenance }));
  return new ExecutableProgram(values, [{ kind, inputs: [0, 0], output: 1, provenance }], 1);
}

async function connection(t) {
  const worker = new Worker(new URL("./helpers/physical-worker.mjs", import.meta.url),
    { workerData: { gate: new SharedArrayBuffer(4), mode: "success" } });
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
    try { await backend.close(); }
    finally { await worker.terminate(); supervision.port2.close(); }
  });
  return { backend, control, transport };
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
  const { backend, transport, control } = await connection(t);
  for (const dtype of ["float32", "float16", "bfloat16"]) {
    const program = addition(dtype);
    await finish(backend, submit(backend, program));
    const first = transport.packets.at(-1);
    assert.equal(first.program, program);
    assert.equal(first.programId, undefined);
    const install = submit(backend, program);
    const second = transport.packets.at(-1);
    assert.equal(second.program, program);
    assert.ok(Number.isSafeInteger(second.programId));
    const overlap = submit(backend, program, 2);
    assert.equal(transport.packets.at(-1).program, program, "pending installation cannot be referenced");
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
  assert.equal(backend.diagnostics().kernelCalls, 10);
});

test("the worker rejects unaccounted definition data and replays before submitting work", async t => {
  const { backend, transport } = await connection(t);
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
  assert.equal(backend.diagnostics().kernelCalls, 4);
});
