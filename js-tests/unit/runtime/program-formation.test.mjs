import assert from "node:assert/strict";
import { test } from "node:test";
import { float32TensorPayload } from "../../../dist/execution/tensor-payload.js";
import { formExecutableProgram } from "../../../dist/runtime/program-formation.js";

function input(length = 1) {
  return {
    get storageValue() { return this; },
    shape: [length], dtype: "float32", device: "cpu", layout: "contiguous",
    producer: null,
    provenance: { operation: "tensor", source: "RuntimeSession.tensor" },
  };
}

function add(left, right) {
  const provenance = { operation: "add", source: "Tensor.add" };
  return {
    ...input(left.shape[0]), provenance,
    get storageValue() { return this; },
    producer: { definition: { loweredKind: "add-f32" }, inputs: [left, right], provenance },
  };
}

function slots(program) {
  return program.computations.map(({ inputs, output }) => [...inputs, output]);
}

test("formation preserves branch order, repeated inputs and shared ancestry once", () => {
  const left = input();
  const right = input();
  const shared = add(right, left);
  const firstBranch = add(shared, left);
  const secondBranch = add(shared, shared);
  const root = add(firstBranch, secondBranch);
  const unrelated = add(input(), input());
  const leftData = float32TensorPayload(new Float32Array([2]));
  const rightData = float32TensorPayload(new Float32Array([3]));
  const entries = new Map([
    [left, leftData],
    [right, rightData],
    [unrelated, float32TensorPayload(new Float32Array([9]))],
  ]);
  const reads = [];
  const formed = formExecutableProgram(root, {
    get(value) { reads.push(value); return entries.get(value); },
  });
  assert.deepEqual([...formed.valuesBySlot.values()], [right, left, shared, firstBranch, secondBranch, root]);
  assert.deepEqual(slots(formed.program), [[0, 1, 2], [2, 1, 3], [2, 2, 4], [3, 4, 5]]);
  assert.deepEqual(formed.program.inputUseCounts, [1, 2, 3, 1, 1, 0]);
  assert.ok(Object.isFrozen(formed.program.inputUseCounts));
  assert.deepEqual(formed.newlyComputed, [shared, firstBranch, secondBranch, root]);
  assert.equal(reads.length, 6);
  assert.equal(new Set(reads).size, 6);
  assert.ok(!reads.includes(unrelated));
  assert.equal(formed.bindings.size, 2);
  assert.equal(formed.bindings.get(0).hostData, rightData);
  assert.equal(formed.bindings.get(1).hostData, leftData);
  assert.equal(formed.program.result, 5);
  assert.equal(root.producer.inputs[0], firstBranch);
  assert.equal(entries.size, 3);
});

test("resident values cut traversal even when producer ancestry remains attached", () => {
  const ancestor = input();
  const resident = add(ancestor, ancestor);
  const root = add(resident, resident);
  const allocation = Object.freeze({ opaqueTestAllocation: true });
  const reads = [];
  const formed = formExecutableProgram(root, {
    get(value) {
      reads.push(value);
      assert.notEqual(value, ancestor);
      return value === resident ? { kind: "resident", allocation } : undefined;
    },
  });
  assert.deepEqual(reads, [root, resident]);
  assert.deepEqual(slots(formed.program), [[0, 0, 1]]);
  assert.deepEqual(formed.newlyComputed, [root]);
  assert.equal(formed.bindings.get(0).resident, allocation);
  assert.equal(formed.program.values[0].source, "binding");
  assert.deepEqual(formed.program.values[0].provenance, resident.provenance);
  const boundRoot = formExecutableProgram(resident, new Map([[resident, { kind: "resident", allocation }]]));
  assert.equal(boundRoot.program.values.length, 1);
  assert.deepEqual(boundRoot.program.computations, []);
  assert.deepEqual(boundRoot.newlyComputed, []);
  assert.equal(boundRoot.program.result, 0);
});

test("formation snapshots immutable structure but leaves payloads and occurrences in bindings", () => {
  const source = input(0);
  const root = add(source, source);
  const data = float32TensorPayload(new Float32Array(0));
  const formed = formExecutableProgram(root, new Map([[source, data]]));
  source.shape[0] = 7;
  root.provenance.source = "changed after formation";
  assert.deepEqual(formed.program.values[0].shape, [0]);
  assert.equal(formed.program.computations[0].provenance.source, "Tensor.add");
  assert.equal(formed.bindings.get(0).hostData, data);
  assert.equal(formed.valuesBySlot.get(1), root);
  assert.ok(Object.isFrozen(formed.program));
  for (const value of formed.program.values) {
    assert.ok(Object.isFrozen(value));
    assert.ok(Object.isFrozen(value.shape));
    assert.ok(Object.isFrozen(value.provenance));
    assert.deepEqual(Object.keys(value).sort(), ["device", "dtype", "layout", "provenance", "shape", "slot", "source", "storageSlot"]);
  }
  assert.ok(Object.isFrozen(formed.program.computations[0]));
  assert.ok(Object.isFrozen(formed.program.computations[0].inputs));
  assert.ok(Object.isFrozen(formed.program.computations[0].provenance));
  assert.deepEqual(slots(formed.program), [[0, 0, 1]]);
});

test("host-only formation produces a binding without computations", () => {
  const root = input();
  const data = float32TensorPayload(new Float32Array([4]));
  const formed = formExecutableProgram(root, new Map([[root, data]]));
  assert.equal(formed.program.values.length, 1);
  assert.equal(formed.program.result, 0);
  assert.deepEqual(formed.program.computations, []);
  assert.deepEqual(formed.newlyComputed, []);
  assert.equal(formed.bindings.get(0).hostData, data);
});

test("alias slots preserve logical metadata and aggregate physical uses without computations", () => {
  const base = input(6);
  const alias = { ...base, shape: [2, 3], storageValue: base,
    provenance: { operation: "view", source: "Tensor.view" } };
  const sibling = { ...alias, shape: [3, 2] };
  const first = add(alias, alias);
  first.shape = [2, 3];
  const formed = formExecutableProgram(first, new Map([[base, float32TensorPayload(new Float32Array(6))]]));
  assert.deepEqual(formed.program.values.map(({ shape }) => shape), [[6], [2, 3], [2, 3]]);
  assert.deepEqual(formed.program.values.map(({ storageSlot }) => storageSlot), [0, 0, 2]);
  assert.deepEqual(formed.program.inputUseCounts, [0, 2, 0]);
  assert.deepEqual(formed.program.storageUseCounts, [2, 0, 0]);
  assert.equal(formed.bindings.size, 1);
  assert.equal(formed.program.computations.length, 1);
  assert.equal(formed.program.values[1].provenance.operation, "view");
  const resident = formExecutableProgram(sibling, new Map([[base, { kind: "resident", allocation: {} }]]));
  assert.deepEqual(resident.program.values.map(({ shape }) => shape), [[6], [3, 2]]);
  assert.equal(resident.program.computations.length, 0);
});

for (const topology of ["chain", "shared"]) {
  test(`deep ${topology} formation visits only the selected graph in linear work`, () => {
    const depth = 8192;
    const source = input();
    const other = input();
    let root = source;
    for (let index = 0; index < depth; index += 1) {
      root = add(root, topology === "chain" ? other : root);
    }
    let reads = 0;
    const formed = formExecutableProgram(root, {
      get(value) {
        reads += 1;
        return value.producer === null ? { kind: "host", data: new Float32Array([1]) } : undefined;
      },
    });
    const inputCount = topology === "chain" ? 2 : 1;
    assert.equal(reads, depth + inputCount);
    assert.equal(formed.valuesBySlot.size, depth + inputCount);
    assert.equal(formed.program.values.length, depth + inputCount);
    assert.equal(formed.program.computations.length, depth);
    assert.equal(formed.newlyComputed.length, depth);
    for (const computation of formed.program.computations) {
      for (const input of computation.inputs) assert.ok(input < computation.output);
      if (topology === "shared") assert.equal(computation.inputs[0], computation.inputs[1]);
    }
  });
}

function gpuBinary(length, data, kind = "add-f32") {
  const x = { ...input(length), device: "webgpu", get storageValue() { return this; } };
  const root = add(x, x);
  root.device = "webgpu";
  root.producer.definition.loweredKind = kind;
  return { root, x, entries: new Map([[x, data]]) };
}

test("recurrent managed formation reuses only immutable structure and binds current occurrences", () => {
  const cache = [];
  const first = gpuBinary(2, float32TensorPayload(Float32Array.of(1, 2)));
  const second = gpuBinary(2, float32TensorPayload(Float32Array.of(3, 4)));
  const a = formExecutableProgram(first.root, first.entries, cache);
  const b = formExecutableProgram(second.root, second.entries, cache);
  assert.equal(b.program, a.program);
  assert.notEqual(a.bindings, b.bindings);
  assert.equal(b.bindings.get(0).hostData, second.entries.get(second.x));
  assert.equal(b.valuesBySlot.get(0), second.x);
  assert.equal(b.newlyComputed[0], second.root);
  assert.notEqual(formExecutableProgram(second.root, second.entries).program, a.program);
  const resident = {};
  second.entries.set(second.x, { kind: "resident", allocation: resident });
  const hit = formExecutableProgram(second.root, second.entries, cache);
  assert.equal(hit.program, a.program);
  assert.equal(hit.bindings.get(0).resident, resident);
  second.entries.set(second.root, { kind: "resident", allocation: {} });
  assert.equal(formExecutableProgram(second.root, second.entries, cache).program.computations.length, 0);
  assert.equal(cache.length, 1);
});

test("definition guards distinguish input sharing, metadata, shape, dtype and captured coefficients", () => {
  const cache = [];
  function formed(length, alphaBits, mutate) {
    const { root, x, entries } = gpuBinary(length, undefined, "add-alpha-f32");
    root.producer.alphaBits = alphaBits;
    mutate?.(root, x);
    return formExecutableProgram(root, entries, cache).program;
  }
  const original = formed(2, 0);
  assert.equal(formed(2, 0), original);
  assert.notEqual(formed(3, 0), original);
  assert.notEqual(formed(2, 0x80000000), original);
  assert.notEqual(formed(2, 0, root => { root.provenance.source = "different"; }), original);
  const distinct = formed(2, 0, root => { root.producer.inputs[1] = gpuBinary(2).x; });
  assert.deepEqual(distinct.computations[0].inputs, [0, 1]);
  const alias = formed(2, 0, (root, x) => {
    root.producer.inputs[1] = { ...x, storageValue: x };
  });
  assert.equal(alias.values[1].storageSlot, 0);
  assert.notEqual(alias, distinct);
  assert.equal(formed(2, 0), original);
  assert.throws(() => formed(2, 0, root => { root.layout = "unsupported"; }), /contiguous/);
  assert.throws(() => formed(2, 0, root => { root.dtype = "float16"; }), /types/);
});

test("managed formation bounds both entry count and retained definition bytes", () => {
  const cache = [];
  function form(length, source) {
    const { root, entries } = gpuBinary(length);
    if (source !== undefined) root.provenance.source = source;
    return formExecutableProgram(root, entries, cache).program;
  }
  const first = form(1);
  for (let i = 2; i < 40; ++i) form(i);
  assert.ok(cache.length > 0 && cache.length < 39);
  assert.notEqual(form(1), first);
  const source = "x".repeat(300_000);
  const large = form(1, source);
  assert.equal(form(1, source), large);
  form(2, source);
  assert.notEqual(form(1, source), large);
  const oversized = "x".repeat(2 ** 20);
  assert.notEqual(form(1, oversized), form(1, oversized));
});

test("rebound host inputs preserve the original binding and upload order", () => {
  const left = gpuBinary(1).x, right = gpuBinary(1).x;
  const root = add(left, right);
  root.device = "webgpu";
  const entries = new Map([left, right].map(x => [x, float32TensorPayload(Float32Array.of(1))]));
  const cache = [];
  const first = formExecutableProgram(root, entries, cache);
  const second = formExecutableProgram(root, entries, cache);
  assert.equal(first.program, second.program);
  assert.deepEqual([...second.bindings.keys()], [0, 1]);
});

test("square operands keep captured matrix orientation in the reuse guard", () => {
  const cache = [];
  function matrix(flags) {
    const { root, x, entries } = gpuBinary(4, undefined, "matmul-f32");
    x.shape = [2, 2];
    root.shape = [2, 2];
    root.producer.matrixFlags = flags;
    return formExecutableProgram(root, entries, cache).program;
  }
  const ordinary = matrix(0);
  for (const flags of [1, 2, 3]) {
    const transposed = matrix(flags);
    assert.notEqual(transposed, ordinary);
    assert.equal(transposed.computations[0].matrixFlags, flags);
    assert.equal(matrix(flags), transposed);
  }
  assert.equal(matrix(0), ordinary);
});

test("independent selection bounds traversal across mixed resident operations and stops at barriers", async () => {
  const { TensorValue, OperationRecord } = await import("../../../dist/runtime/tensor-value.js");
  const { formIndependentWrites } = await import("../../../dist/runtime/independent-writes.js");
  const limits = { maxBufferSize: 2 ** 28, maxStorageBufferBindingSize: 2 ** 27, maxComputeWorkgroupsPerDimension: 65535 };
  const state = { state: "ready", limits, pendingSubmissions: 0, unknownCompletionBytes: 0 };
  const backend = { diagnostics: () => state };
  const resident = new Map(), boundary = Symbol(), requests = [];
  const variants = [["float32", "add-f32", 10], ["float16", "add-f16", 1], ["bfloat16", "mul-bf16", 3]];
  const shared = [];
  for (let i = 0; i < 4096; i++) {
    const [dtype, loweredKind, length] = variants[i % variants.length];
    const meta = { dtype, shape: [length], device: "webgpu", layout: "contiguous" };
    const previous = new TensorValue(meta, null);
    previous.versionCounter = { value: 1 };
    const rhs = shared[i % variants.length] ??= new TensorValue(meta, null);
    for (const value of [previous, rhs]) resident.set(value, { kind: "resident", backend, allocation: {} });
    const definition = loweredKind === "mul-bf16"
      ? { loweredKind, name: "mul", provenanceSource: "Tensor.mul", pure: true }
      : { loweredKind, name: "add", provenanceSource: "Tensor.add", pure: true };
    const source = new TensorValue(meta, new OperationRecord(definition, [previous, rhs]));
    const request = { write: { boundary, source, previous, prerequisites: [] } };
    if (i > 0) requests[i - 1].next = request;
    requests.push(request);
  }
  let reads = 0;
  const lookup = { get(value) { reads++; return resident.get(value); } };
  const head = requests[0];
  const pending = { state: { kind: "pending" } };
  requests[1].write.prerequisites = [pending];
  assert.equal(formIndependentWrites(head, lookup, backend, 1024), undefined);
  pending.state = { kind: "success" };
  state.pendingSubmissions = 1;
  assert.equal(formIndependentWrites(head, lookup, backend, 1024), undefined);
  state.pendingSubmissions = 0;
  const second = requests[1].write.previous;
  const original = second.versionCounter;
  second.versionCounter = head.write.previous.versionCounter;
  assert.equal(formIndependentWrites(head, lookup, backend, 1024), undefined);
  second.versionCounter = original;
  reads = 0;
  for (let i = 0; i < requests.length; i += 8) {
    const before = reads;
    const run = formIndependentWrites(requests[i], lookup, backend, 1024);
    assert.deepEqual(run.newlyComputed, requests.slice(i, i + 8).map(request => request.write.source));
    assert.deepEqual(run.program.computations.map(c => c.kind), Array.from({ length: 8 }, (_, j) => variants[(i + j) % 3][1]));
    assert.ok(reads - before <= 8 * 8);
    assert.equal(requests[i + 8]?.write.shared, undefined);
  }
});
