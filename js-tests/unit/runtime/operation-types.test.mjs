import assert from "node:assert/strict";
import { test } from "node:test";
import { createRuntimeSession } from "../../../dist/index.js";
import { ExecutableProgram } from "../../../dist/execution/executable-program.js";
import { WebAssemblyCpuBackend } from "../../../dist/backends/cpu/cpu-backend.js";
import { CpuArtifactLoader } from "../../../dist/backends/cpu/artifact-loader.js";
import { assertBackendProgram, supportsBackendComputation } from "../../../dist/execution/backend.js";
import { COMPUTATION_SIGNATURES, computationSignature } from "../../../dist/execution/operation-contracts.js";
import { SCALAR_COMPARISONS, TENSOR_COMPARISONS, tensorComparison, tensorComparisonKind } from "../../../dist/execution/comparison.js";
import { selectionKind, typedSelection } from "../../../dist/execution/selection.js";
import { promotePair } from "../../../dist/execution/dtype-promotion.js";
import { fixedTensorTypePolicy, resolveTensorType,
  SGD_PARAMETER_TYPES, PERSISTENT_COPY_TYPES } from "../../../dist/execution/operation-types.js";

const provenance = { operation: "type-boundary", source: "test" };

test("tracking eligibility does not reread an already admitted creation dtype", async () => {
  const session = createRuntimeSession();
  let reads = 0;
  try {
    const tensor = session.tensor([1], { requiresGrad: true, get dtype() {
      reads += 1;
      if (reads > 2) throw new Error("Creation dtype was read again");
      return "float32";
    } });
    assert.equal(reads, 2);
    assert.equal(tensor.requiresGrad, true);
    tensor.close();
  } finally { await session.close(); }
});

test("fixed type policies preserve distinct input/result rules and immutable configuration", () => {
  // Private relation labels test the mechanism without registering a public dtype.
  const inputs = ["compact", "wide"];
  const policy = fixedTensorTypePolicy(inputs, "predicate");
  inputs[0] = "changed";
  const values = [{ dtype: "wide" }, { dtype: "compact" }];
  assert.equal(resolveTensorType(policy, values, [1, 0]), "predicate");
  assert.equal(resolveTensorType(policy, values), undefined);
  assert.equal(resolveTensorType(policy, values, [1]), undefined);
  assert.equal(resolveTensorType(policy, values, [1, -1]), undefined);
  assert.equal(resolveTensorType(policy, values, [1, 0.5]), undefined);
  assert.deepEqual(inputs, ["changed", "wide"]);
  assert.ok(Object.isFrozen(policy));
  assert.ok(Object.isFrozen(policy.inputs));
});

test("family bindings share actual type rules while coefficient and state domains stay explicit", () => {
  assert.equal(computationSignature("add-f32").types, computationSignature("mul-f32").types);
  assert.equal(computationSignature("add-alpha-f32").types, computationSignature("add-f32").types);
  assert.equal(computationSignature("add-alpha-f32").family.parameters, "coefficient");
  assert.equal(computationSignature("add-f32").family.parameters, "none");
  for (const policy of [SGD_PARAMETER_TYPES, PERSISTENT_COPY_TYPES]) {
    assert.equal(resolveTensorType(policy, policy.inputs.map(dtype => ({ dtype }))), "float32");
    assert.equal(resolveTensorType(policy, policy.inputs.map(() => ({ dtype: "float16" }))), undefined);
  }
});

function promotedShapes(kind, { left: leftDType, right: rightDType }, resolveKind) {
  const shape = [2, 2];
  return [[shape, shape], [[], shape], [shape, []]].find(([left, right]) =>
    resolveKind({ dtype: leftDType, shape: left }, { dtype: rightDType, shape: right }) === kind);
}

function capturedProgram(kind) {
  const { family, types } = computationSignature(kind) ?? computationSignature("add-f32");
  const comparison = tensorComparison(kind);
  const selection = typedSelection(kind);
  const shapes = comparison !== undefined ? [...promotedShapes(kind, comparison, tensorComparisonKind), [2, 2]]
    : selection !== undefined ? [[2, 2], ...promotedShapes(kind, selection, selectionKind), [2, 2]]
    : family.geometry === "scalar" ? [[3], []]
    : family.geometry === "axis-reduction" ? [[2, 2], [2]]
      : family.geometry === "index-selection" ? [[2, 2], [3], [2, 3]]
      : family.geometry === "index-selection-gradient" ? [[2, 3], [3], [2, 2]]
      : kind === "expand-f32" ? [[], [3]]
      : family.geometry === "receiving" ? [[2, 3], [1, 3]]
        : Array.from({ length: family.arity + 1 }, () => [2, 2]);
  const output = shapes.length - 1;
  return {
    values: shapes.map((shape, slot) => ({ slot, storageSlot: slot, shape,
      dtype: slot === output ? types.result : types.inputs[slot], device: "cpu", layout: "contiguous",
      source: slot === output ? "computed" : "binding", provenance })),
    computations: [{ kind, inputs: shapes.slice(0, -1).map((_, slot) => slot), output, provenance,
      ...(kind === "add-alpha-f32" ? { alphaBits: 0x3f800000 } : {}),
      ...(family.geometry === "matrix" ? { matrixFlags: 0 } : {}),
      ...(family.geometry === "axis-reduction" ? { reduction: { axis: 1, keepDim: false } } : {}),
      ...(family.parameters === "selection-axis" ? { selectionAxis: 1 } : {}),
      ...(family.parameters === "comparison-scalar" ? { comparisonScalar: [0, 0] } : {}) }],
    result: output,
  };
}

test("promotion preserves the nine-type policy and the bounded comparison catalogue", () => {
  const operand = (dtype, category = "dimensional") => ({ dtype, category });
  assert.equal(promotePair(operand("uint8"), operand("int8")), "int16");
  assert.equal(promotePair(operand("int8"), operand("uint8")), "int16");
  assert.equal(promotePair(operand("float16"), operand("bfloat16")), "float32");
  assert.equal(promotePair(operand("float16"), operand("float32", "rank-zero")), "float16");
  assert.equal(promotePair(operand("int64"), operand("float32", "wrapped")), "float32");
  assert.equal(TENSOR_COMPARISONS.length, 46);
  assert.equal(SCALAR_COMPARISONS.length, 20);
  assert.equal(computationSignature("gt-typed-uint8-int8-int16"), undefined);
});

test("comparison reconstruction owns wrapped words and rejects category mismatches", () => {
  const scalar = capturedProgram("gt-scalar-int32-int32-right");
  const rebuild = ({ values, computations, result }) => new ExecutableProgram(values, computations, result);
  const valid = rebuild(scalar);
  scalar.computations[0].comparisonScalar[0] = 1;
  assert.equal(valid.computations[0].comparisonScalar[0], 0);
  assert.ok(Object.isFrozen(valid.computations[0].comparisonScalar));
  for (const words of [undefined, [1, 1], [1, 2**32], [1, 0, 0], [1.5, 0]]) {
    scalar.computations[0].comparisonScalar = words;
    assert.throws(() => rebuild(scalar), /Scalar/);
  }
  const mixed = capturedProgram("gt-typed-float16-float32-float16");
  rebuild(mixed);
  mixed.values[1].shape = [2,2];
  assert.throws(() => rebuild(mixed), /operand categories/);
});

test("selection reconstruction checks the ranks used to resolve mixed operands", () => {
  const { values, computations, result } = capturedProgram("where-typed-float16-float32-float16");
  new ExecutableProgram(values, computations, result);
  values[2].shape = [2, 2];
  assert.throws(() => new ExecutableProgram(values, computations, result), /operand categories/);
});

test("axis reduction reconstructs and owns its parameters and rejects an inconsistent shape", () => {
  const { values, computations, result } = capturedProgram("argmax-i64");
  const program = new ExecutableProgram(values, computations, result);
  computations[0].reduction.axis = 0;
  assert.equal(program.computations[0].reduction.axis, 1);
  assert.ok(Object.isFrozen(program.computations[0].reduction));
  computations[0].reduction.keepDim = true;
  assert.throws(() => new ExecutableProgram(values, computations, result), /Axis reduction output/);
});

test("index selection reconstructs its source, index rank and distinct result shape", () => {
  const original = capturedProgram("index-select-i64-i32");
  const reconstruct = ({ values, computations, result }) => new ExecutableProgram(values, computations, result);
  assert.equal(reconstruct(original).computations[0].selectionAxis, 1);
  for (const axis of [-1, 2, 1.25, undefined]) {
    const capture = structuredClone(original);
    capture.computations[0].selectionAxis = axis;
    assert.throws(() => reconstruct(capture), /axis|Dimension/);
  }
  const shape = structuredClone(original);
  shape.values[shape.result].shape = [3, 2];
  assert.throws(() => reconstruct(shape), /Index selection output/);
  const gradient = capturedProgram("index-select-gradient-i64");
  assert.deepEqual(reconstruct(gradient).values[gradient.result].shape, [2, 2]);
  gradient.values[0].shape = [3, 2];
  assert.throws(() => reconstruct(gradient), /Index selection/);
  const indices = structuredClone(original);
  indices.values[1].shape = [1, 3];
  assert.throws(() => reconstruct(indices), /one-dimensional index/);
});

for (const kind of Object.keys(COMPUTATION_SIGNATURES)) {
  test(`${kind} reconstruction rejects every invalid input/result type before publication`, () => {
    const original = capturedProgram(kind);
    const valid = new ExecutableProgram(original.values, original.computations, original.result);
    assert.equal(valid.values[valid.result].dtype, original.values[original.result].dtype);
    for (let slot = 0; slot < original.values.length; slot++) {
      const captured = structuredClone(original);
      captured.values[slot].dtype = original.values[slot].dtype === "float16" ? "float32" : "float16";
      assert.throws(() => new ExecutableProgram(captured.values, captured.computations, captured.result), TypeError);
    }
  });
}

test("total sum reconstruction requires a distinct computed rank-zero tensor", () => {
  for (const kind of ["sum-f32", "sum-f16", "sum-bf16"]) {
    const original = capturedProgram(kind);
    for (const patch of [{ shape: [1] }, { source: "binding" }]) {
      const { values, computations, result } = structuredClone(original);
      Object.assign(values[result], patch);
      assert.throws(() => new ExecutableProgram(values, computations, result), /Shaped output/);
    }
    const { values, computations, result } = structuredClone(original);
    values[0].shape = [];
    Object.assign(values[result], { source: "alias", storageSlot: 0 });
    assert.throws(() => new ExecutableProgram(values, computations, result), /Shaped output/);
  }
});

test("binding-only reconstruction validates canonical dtype and complete alias metadata", () => {
  const value = { slot: 0, storageSlot: 0, shape: [0], dtype: "float32", device: "cpu",
    layout: "contiguous", source: "binding", provenance };
  for (const dtype of ["float64", "toString", undefined]) {
    assert.throws(() => new ExecutableProgram([{ ...value, dtype }], [], 0), TypeError);
  }
  assert.equal(new ExecutableProgram([{ ...value, dtype: "float16" }], [], 0).values[0].dtype, "float16");
  assert.throws(() => new ExecutableProgram([value, { ...value, slot: 1, source: "alias", dtype: "float16" }], [], 1), TypeError);
  assert.equal(new ExecutableProgram([value], [], 0).values[0].dtype, "float32");
});

test("unknown captured numerical kinds cannot bypass the finite type vocabulary", () => {
  const kinds = ["unregistered-f32", "toString", "__proto__", { toString() { throw new Error("Kind was coerced"); } }];
  for (const kind of kinds) {
    const captured = capturedProgram(kind);
    assert.throws(() => new ExecutableProgram(captured.values, captured.computations, captured.result), {
      name: "TypeError", message: "Unsupported numerical computation.",
    });
  }
});

test("capability admission indexes a frozen advertisement once as catalogue and graph sizes vary independently", () => {
  for (const kindCount of [4, 1024]) {
    for (const nodeCount of [1, 256]) {
      let kindReads = 0;
      const kinds = new Array(kindCount);
      for (let index = 0; index < kindCount; index++) {
        const kind = index === kindCount - 1 ? "add-f32" : `future-${index}`;
        Object.defineProperty(kinds, index, { get() { kindReads++; return kind; } });
      }
      const capabilities = { device: "cpu", storageEncodings: ["ieee754-binary32-native"], computations: Object.freeze(kinds) };
      const captured = capturedProgram("add-f32");
      for (let output = 3; output < nodeCount + 2; output++) {
        captured.values.push({ ...captured.values[2], slot: output, storageSlot: output });
        captured.computations.push({ ...captured.computations[0], inputs: [output - 1, 1], output });
      }
      const program = new ExecutableProgram(captured.values, captured.computations, nodeCount + 1);
      assertBackendProgram(capabilities, program);
      assert.equal(supportsBackendComputation(capabilities, "add-f32"), true);
      assertBackendProgram(capabilities, program);
      assert.equal(kindReads, kindCount);
    }
  }
});

test("mutable capability advertisements are revalidated and cannot admit unregistered kinds", () => {
  const capabilities = { device: "cpu", storageEncodings: ["ieee754-binary32-native"], computations: ["add-f32", "future-kind"] };
  assertBackendProgram(capabilities, capturedProgram("add-f32"));
  for (const kind of ["future-kind", "add-f32"]) {
    capabilities.computations.shift();
    assert.throws(() => assertBackendProgram(capabilities, capturedProgram(kind)), { code: "BACKEND_CAPABILITY_MISMATCH" });
  }
});

test("CPU preparation rejects an unsupported captured kind before artifact loading", async () => {
  const original = CpuArtifactLoader.prototype.load;
  let loads = 0;
  CpuArtifactLoader.prototype.load = function () { loads += 1; throw new Error("Unexpected artifact loading"); };
  const backend = new WebAssemblyCpuBackend(new URL("https://unused.invalid/manifest.json"));
  try {
    await assert.rejects(async () => backend.prepare(capturedProgram("unregistered-f32")), { code: "BACKEND_CAPABILITY_MISMATCH" });
    assert.equal(loads, 0);
    assert.equal(backend.diagnostics().backendLoads, 0);
    assert.equal(backend.diagnostics().hostToWasmCopies, 0);
  } finally { CpuArtifactLoader.prototype.load = original; await backend.close(); }
});

test("CPU type admission cannot mistake absent operands and output for a resolved signature", async () => {
  const original = CpuArtifactLoader.prototype.load;
  let loads = 0;
  CpuArtifactLoader.prototype.load = function () { loads += 1; throw new Error("Unexpected artifact loading"); };
  const backend = new WebAssemblyCpuBackend(new URL("https://unused.invalid/manifest.json"));
  const captured = capturedProgram("add-f32");
  captured.computations[0].inputs = [0, 99];
  captured.computations[0].output = 99;
  try {
    await assert.rejects(async () => backend.prepare(captured), { code: "BACKEND_CAPABILITY_MISMATCH" });
    assert.equal(loads, 0);
  } finally { CpuArtifactLoader.prototype.load = original; await backend.close(); }
});

test("unary reconstruction rejects mixed-device input and result captures", () => {
  for (const kind of ["sum-f32", "expand-f32"]) {
    const captured = capturedProgram(kind);
    captured.values[captured.result].device = "webgpu";
    assert.throws(() => new ExecutableProgram(captured.values, captured.computations, captured.result), TypeError);
  }
});

test("CPU eligibility rejects a GPU program before loading a CPU artifact", async () => {
  const original = CpuArtifactLoader.prototype.load;
  let loads = 0;
  CpuArtifactLoader.prototype.load = function () { loads += 1; throw new Error("Unexpected artifact loading"); };
  const backend = new WebAssemblyCpuBackend(new URL("https://unused.invalid/manifest.json"));
  const captured = capturedProgram("sum-f32");
  for (const value of captured.values) value.device = "webgpu";
  const program = new ExecutableProgram(captured.values, captured.computations, captured.result);
  try {
    await assert.rejects(async () => backend.prepare(program), { code: "BACKEND_CAPABILITY_MISMATCH" });
    assert.equal(loads, 0);
  } finally { CpuArtifactLoader.prototype.load = original; await backend.close(); }
});
