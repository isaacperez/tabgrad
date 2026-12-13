import assert from "node:assert/strict";
import { test } from "node:test";
import { Worker } from "node:worker_threads";
import { hasCanonicalWebGpuDispatch } from "../../../dist/backends/webgpu/webgpu-backend.js";
import { ConnectedWebGpuBackend } from "../../../dist/backends/webgpu/webgpu-connected-backend.js";
import { ActiveGpuAdmissions } from "../../../dist/backends/webgpu/webgpu-active-admissions.js";
import { GpuProgressNotifications } from "../../../dist/backends/webgpu/webgpu-progress-notification.js";
import { ExecutionRequest } from "../../../dist/runtime/execution-request.js";
import { TabgradError } from "../../../dist/shared/errors.js";
import { WEBGPU_PAYLOAD_PROTOCOL_VERSION, GPU_ACCOUNTED, GPU_CONTROL_LENGTH, GPU_METRIC_LENGTH, readGpuMetrics, retireGpuConnection, writeGpuMetrics } from "../../../dist/backends/webgpu/webgpu-connection.js";
import { publishSharedGpuFailure, publishSharedGpuDrain, publishSharedGpuSuccess } from "../../../dist/backends/webgpu/webgpu-shared-completion.js";
import { ExecutableProgram } from "../../../dist/execution/executable-program.js";
import { float32TensorPayload } from "../../../dist/execution/tensor-payload.js";

test("only an idle connected backend with original transport dispatch qualifies", async () => {
  const physical = new MessageChannel(), supervision = new MessageChannel();
  const control = new Int32Array(new SharedArrayBuffer(GPU_CONTROL_LENGTH * 4));
  const connection = {
    connectionType: "tabgrad-webgpu", protocolVersion: WEBGPU_PAYLOAD_PROTOCOL_VERSION,
    port: physical.port1, supervision: supervision.port1, control: control.buffer,
    metrics: new SharedArrayBuffer(GPU_METRIC_LENGTH * 8),
    capabilities: { device: "webgpu", storageEncodings: ["ieee754-binary32-native"], computations: ["add-f32"], gradients: true, maximumTensorBytes: 1048576 },
    diagnostics: { state: "ready" },
  };
  const backend = new ConnectedWebGpuBackend(connection);
  try {
    assert.equal(hasCanonicalWebGpuDispatch(backend), true);
    Object.defineProperty(physical.port1, "postMessage", { configurable: true, get() { throw Error("replacement"); } });
    assert.equal(hasCanonicalWebGpuDispatch(backend), false);
    delete physical.port1.postMessage;
    // An initially idle transport can publish a failure before its first drain.
    for (const [type, name] of [[ActiveGpuAdmissions, "add"], [GpuProgressNotifications, "add"],
      [GpuProgressNotifications, "size"]]) {
      const original = Object.getOwnPropertyDescriptor(type.prototype, name);
      let reads = 0;
      Object.defineProperty(type.prototype, name, { configurable: true, get() { reads++; throw Error(name); } });
      try {
        assert.equal(hasCanonicalWebGpuDispatch(backend), false, `${type.name}.${name}`);
        assert.equal(reads, 0);
      } finally { Object.defineProperty(type.prototype, name, original); }
      assert.equal(hasCanonicalWebGpuDispatch(backend), true);
    }
    const program = new ExecutableProgram([{ slot: 0, storageSlot: 0, shape: [1], dtype: "float32",
      device: "webgpu", layout: "contiguous", source: "binding", provenance: { operation: "tensor", source: "test" } }], [], 0);
    const packet = new Promise(resolve => physical.port2.once("message", resolve));
    const ticket = backend.execute(program, new Map([[0, { hostData: float32TensorPayload(new Float32Array(1)) }]]), [true]);
    assert.equal(hasCanonicalWebGpuDispatch(backend), false);
    const { completion } = await packet;
    publishSharedGpuSuccess(completion, control, new Uint8Array(Float64Array.from([0, 1]).buffer));
    ticket.synchronous.read();
    assert.equal(hasCanonicalWebGpuDispatch(backend), true);
  } finally {
    Atomics.store(control, GPU_ACCOUNTED, 1);
    await backend.close();
    physical.port2.close();
    supervision.port2.close();
  }
});

test("new synchronous backend activity retires previously drained caught failures without yielding", async () => {
  const physical = new MessageChannel();
  const supervision = new MessageChannel();
  const control = new Int32Array(new SharedArrayBuffer(GPU_CONTROL_LENGTH * 4));
  const connection = {
    connectionType: "tabgrad-webgpu", protocolVersion: WEBGPU_PAYLOAD_PROTOCOL_VERSION,
    port: physical.port1, supervision: supervision.port1, control: control.buffer,
    metrics: new SharedArrayBuffer(GPU_METRIC_LENGTH * 8),
    capabilities: { device: "webgpu", storageEncodings: ["ieee754-binary32-native"], computations: ["add-f32"], gradients: false, maximumTensorBytes: 1048576 },
    diagnostics: { state: "ready" },
  };
  let completion;
  physical.port1.postMessage = (packet) => {
    completion = packet.completion;
    publishSharedGpuFailure(completion, control, new TabgradError("BACKEND_STATUS_ERROR", "preparation failed"));
  };
  const backend = new ConnectedWebGpuBackend(connection);
  const provenance = { operation: "tensor", source: "test" };
  const program = new ExecutableProgram([{ slot: 0, storageSlot: 0, shape: [0], dtype: "float32",
    device: "webgpu", layout: "contiguous", source: "binding", provenance }], [], 0);
  let retired = 0;
  try {
    for (let index = 0; index < 32; index += 1) {
      const request = new ExecutionRequest((function* () {
        return yield backend.execute(program, new Map([[0, { hostData: float32TensorPayload(new Float32Array()) }]]), [true]);
      })(), () => request.advance(), () => undefined, () => { retired += 1; });
      request.advance();
      assert.throws(() => request.read(), { code: "BACKEND_STATUS_ERROR" });
      assert.equal(retired, index, "a not-yet-drained invocation still owns its pins");
      publishSharedGpuDrain(completion, control);
      backend.prepare();
      assert.equal(retired, index + 1, "the next synchronous checkpoint must account earlier physical drain");
    }
  } finally {
    Atomics.store(control, GPU_ACCOUNTED, 1);
    await backend.close();
    physical.port2.close();
    supervision.port2.close();
  }
});

test("unacknowledged worker loss preserves last owned counters as unknown completion", () => {
  const control = new Int32Array(new SharedArrayBuffer(GPU_CONTROL_LENGTH * 4));
  const metrics = new SharedArrayBuffer(GPU_METRIC_LENGTH * 8);
  const last = { state: "ready", ownedBufferBytes: 786432, peakOwnedBufferBytes: 786432,
    pendingSubmissions: 1, unknownCompletionBytes: 0, uploadBytes: 262144, readbackBytes: 0, kernelCalls: 1 };
  writeGpuMetrics(metrics, last);
  retireGpuConnection(control);
  const revoked = readGpuMetrics(metrics, last, control);
  assert.equal(revoked.unknownCompletionBytes, 0, "revocation alone is not physical loss accounting");
  Atomics.store(control, GPU_ACCOUNTED, 2);
  const lost = readGpuMetrics(metrics, last, control);
  assert.equal(lost.state, "lost");
  assert.equal(lost.ownedBufferBytes, 786432, "worker termination cannot manufacture zero ownership");
  assert.equal(lost.pendingSubmissions, 1);
  assert.equal(lost.unknownCompletionBytes, 786432);
});

for (const length of [undefined, -1, 25]) {
  test(`a corrupt coordinate completion retires the transport before adopting any axes (${length ?? "duplicate ID"})`, async () => {
    const physical = new MessageChannel();
    const supervision = new MessageChannel();
    const control = new Int32Array(new SharedArrayBuffer(GPU_CONTROL_LENGTH * 4));
    const connection = {
      connectionType: "tabgrad-webgpu", protocolVersion: WEBGPU_PAYLOAD_PROTOCOL_VERSION,
      port: physical.port1, supervision: supervision.port1, control: control.buffer,
      metrics: new SharedArrayBuffer(GPU_METRIC_LENGTH * 8),
      capabilities: { device: "webgpu", storageEncodings: ["ieee754-binary32-native"], computations: ["add-f32"], gradients: false, maximumTensorBytes: 1048576 },
      diagnostics: { state: "ready" },
    };
    const sent = [];
    physical.port1.postMessage = packet => {
      sent.push(packet.kind);
      if (packet.kind === "close") {
        Atomics.store(control, GPU_ACCOUNTED, 1);
        return;
      }
      const words = packet.kind === "execute" ? [0, 1] : [1, 2, length === undefined ? 2 : 3];
      publishSharedGpuSuccess(packet.completion, control, new Uint8Array(Float64Array.from(words).buffer));
      if (packet.kind === "where-coordinates" && length !== undefined) {
        // The success flag is valid, but the result-length word is corrupt.
        Atomics.store(new Int32Array(packet.completion, 0, 4), 2, length);
      }
    };
    const backend = new ConnectedWebGpuBackend(connection);
    try {
      const program = new ExecutableProgram([{ slot: 0, storageSlot: 0, shape: [1, 1], dtype: "float32",
        device: "webgpu", layout: "contiguous", source: "binding", provenance: { operation: "tensor", source: "test" } }], [], 0);
      const inputs = new Map([[0, { hostData: float32TensorPayload(Float32Array.of(1)) }]]);
      const bindings = backend.execute(program, inputs, [true]).synchronous.read();
      assert.throws(() => backend.whereCoordinates(bindings.get(0), "float32", [1, 1]).synchronous.read(),
        { code: "BACKEND_STATUS_ERROR" });
      assert.equal(backend.ready, false);
      assert.deepEqual(sent, ["execute", "where-coordinates", "close"]);
    } finally {
      await backend.close();
      physical.port2.close();
      supervision.port2.close();
    }
  });
}


test("the physical worker rejects a sparse coordinate shape without dispatching", async () => {
  const gate = new SharedArrayBuffer(4);
  const worker = new Worker(new URL("./helpers/physical-worker.mjs", import.meta.url),
    { workerData: { gate, mode: "success" } });
  const physical = new MessageChannel(), supervision = new MessageChannel();
  const control = new SharedArrayBuffer(GPU_CONTROL_LENGTH * 4);
  const metrics = new SharedArrayBuffer(GPU_METRIC_LENGTH * 8);
  const ready = Promise.withResolvers();
  worker.on("message", message => {
    if (message.kind === "ready") ready.resolve(message);
    if (message.kind === "failure") ready.reject(Error("Physical GPU setup failed"));
  });
  worker.on("error", ready.reject);
  const post = physical.port1.postMessage.bind(physical.port1);
  physical.port1.postMessage = (packet, transfer) => {
    post(packet.kind === "where-coordinates" ? { ...packet, shape: new Array(2) } : packet, transfer);
  };
  let backend;
  try {
    worker.postMessage({ kind: "initialize", protocolVersion: WEBGPU_PAYLOAD_PROTOCOL_VERSION, port: physical.port2,
      control, metrics }, [physical.port2]);
    const advertised = await ready.promise;
    backend = new ConnectedWebGpuBackend({ connectionType: "tabgrad-webgpu", protocolVersion: WEBGPU_PAYLOAD_PROTOCOL_VERSION,
      port: physical.port1, supervision: supervision.port1, control, metrics,
      capabilities: advertised.capabilities, diagnostics: advertised.diagnostics });
    const program = new ExecutableProgram([{ slot: 0, storageSlot: 0, shape: [1, 1], dtype: "float32",
      device: "webgpu", layout: "contiguous", source: "binding", provenance: { operation: "tensor", source: "test" } }], [], 0);
    const binding = backend.execute(program, new Map([[0, { hostData: float32TensorPayload(Float32Array.of(1)) }]]), [true]);
    const input = (await binding.result).get(0);
    const before = backend.diagnostics();
    const selection = backend.whereCoordinates(input, "float32", [1, 1]);
    await assert.rejects(selection.result, error => {
      assert.equal(error.code, "BACKEND_STATUS_ERROR");
      assert.equal(error.cause?.name, "TypeError");
      return true;
    });
    await selection.drained;
    assert.deepEqual(backend.diagnostics(), before);
    assert.equal(backend.ready, true, "a worker rejection keeps the connection usable");
    backend.release(input);
  } finally {
    try { await backend?.close(); }
    finally {
      await worker.terminate();
      physical.port1.close(); supervision.port1.close(); supervision.port2.close();
    }
  }
});
