import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { after, before, test } from "node:test";
import { RuntimeFixtureServer } from "../../fixtures/runtime-fixture-server.mjs";
import { createTestRuntimeSession } from "../../../dist/testing.js";

const fixtures = new RuntimeFixtureServer(fileURLToPath(new URL("../../../dist", import.meta.url)));
let manifestUrl;
before(async () => { manifestUrl = new URL("manifest.json", await fixtures.start()); });
after(async () => { await fixtures.close(); });
const typed = { format: "typed" };

for (const forceVariant of ["scalar", "simd128"]) {
  test(`one-argument where returns ordered resident coordinates (${forceVariant})`, async () => {
    const session = createTestRuntimeSession({ manifestUrl, forceVariant });
    try {
      const inputs = [
        ["bool", [false, true, true, false, false, true]],
        ["float16", [-0, 2 ** -24, NaN, 0, -0, -Infinity]],
        ["bfloat16", [-0, 2 ** -133, NaN, 0, -0, -Infinity]],
        ["float32", [-0, 2 ** -149, NaN, 0, -0, -Infinity]],
        ["int32", [0, -2147483648, -1, 0, 0, 2147483647]],
        ["int64", [0n, 1n << 48n, -(1n << 63n), 0n, 0n, (1n << 63n) - 1n]],
      ];
      for (const [dtype, data] of inputs) {
        const observedBytes = session.diagnostics().wasmToHostBytes;
        const condition = session.tensor(data, { dtype, shape: [2, 3] });
        const pending = session.where(condition);
        assert(pending instanceof Promise);
        condition.close();
        const [rows, columns] = await pending;
        const before = session.diagnostics();
        assert.equal(before.wasmToHostBytes, observedBytes);
        assert.equal(before.liveAllocationBytes, 48);
        for (const axis of [rows, columns]) {
          assert.deepEqual(axis.shape, [3]);
          assert.equal(axis.dtype, "int64");
          assert.equal(axis.requiresGrad, false);
        }
        const values = session.tensor([11, 12, 13]);
        const picked = values.indexSelect(0, columns);
        rows.close();
        columns.close();
        values.close();
        assert.deepEqual(await picked.toArray(), Float32Array.of(12, 13, 13));
        picked.close();
        assert.equal(session.diagnostics().liveAllocationBytes, 0);
      }
    } finally { await session.close(); }
  });
}

test("one-argument where returns scalar and empty shapes and captures the admitted version", async () => {
  const session = createTestRuntimeSession({ manifestUrl });
  try {
    for (const [data, shape, expected] of [
      [[1], [], [[0n]]],
      [[0], [], [[]]],
      [[], [2, 0, 2 ** 32 + 2], [[], [], []]],
      [[0, 0], [1, 2], [[], []]],
    ]) {
      const condition = session.tensor(data, { shape });
      const axes = await session.where(condition);
      assert.deepEqual(await Promise.all(axes.map(async axis => [...await axis.toArray(typed)])), expected);
      for (const axis of axes) axis.close();
      condition.close();
    }

    const condition = session.tensor([0, 1, 0, 2]);
    const later = session.tensor([1, 0, 2, 0]);
    const pending = session.where(condition);
    condition.copy_(later);
    condition.close();
    later.close();
    const [captured] = await pending;
    assert.deepEqual(await captured.toArray(typed), BigInt64Array.of(1n, 3n));
    captured.close();
  } finally { await session.close(); }
});

test("coordinates of an empty tensor still report its failed index producer and writer", async () => {
  const session = createTestRuntimeSession({ manifestUrl });
  try {
    const empty = session.tensor([], { shape: [0, 3] });
    const invalid = session.tensor([3], { dtype: "int64" });
    const condition = empty.indexSelect(1, invalid);
    await assert.rejects(session.where(condition), { code: "INDEX_OUT_OF_BOUNDS" });
    const destination = session.tensor([], { shape: [0, 1] });
    destination.copy_(condition);
    await assert.rejects(session.where(destination), { code: "INDEX_OUT_OF_BOUNDS" });
    for (const handle of [destination, condition, invalid, empty]) handle.close();
    assert.equal(session.diagnostics().liveTensorHandles, 0);
    assert.equal(session.diagnostics().liveAllocationBytes, 0);
  } finally { await session.close(); }
});

test("coordinate storage is reserved as a group under the configured Wasm limit", async () => {
  const session = createTestRuntimeSession({ manifestUrl, memoryLimits: { cpuLinearMemoryBytes: 2 * 1024 ** 2 } });
  try {
    const condition = session.tensor(new Uint8Array(65536).fill(1), { dtype: "bool", shape: [1, 1, 65536] });
    const index = session.tensor([0n], { dtype: "int64" });
    const sample = condition.indexSelect(2, index);
    await sample.toArray(typed);
    sample.close();
    index.close();
    const before = session.diagnostics();
    const resultBytes = 3 * 65536 * BigInt64Array.BYTES_PER_ELEMENT;
    assert(resultBytes < before.cpuMemoryCapacity.linearMemoryLimitBytes);
    assert(resultBytes > before.cpuMemoryCapacity.arenaCapacityBytes);
    await assert.rejects(session.where(condition), { code: "RESOURCE_EXHAUSTED" });
    const after = session.diagnostics();
    assert.equal(after.liveTensorHandles, 1);
    assert.equal(after.liveAllocationBytes, 65536);
    assert.equal(after.highWaterReservedAllocationBytes, before.highWaterReservedAllocationBytes,
      "an impossible coordinate group must not reserve even its first axis");
    condition.close();
    assert.equal(session.diagnostics().liveAllocationBytes, 0);
  } finally { await session.close(); }
});
