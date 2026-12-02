import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { sep } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import ts from "typescript";

import * as tabgrad from "../../../dist/index.js";

const { RuntimeSession, Tensor, SGD } = tabgrad;

test("capacity and boolean types typecheck through public JavaScript and local Python entries", () => {
  const program = ts.createProgram({
    rootNames: ["memory-capacity-types.ts", "boolean-mask-types.ts"].map(name =>
      fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url))),
    options: { strict: true, noEmit: true, skipLibCheck: false, types: [],
      target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.NodeNext,
      moduleResolution: ts.ModuleResolutionKind.NodeNext, lib: ["lib.es2022.d.ts", "lib.dom.d.ts"] },
  });
  assert.deepEqual(ts.getPreEmitDiagnostics(program).map(diagnostic =>
    ts.flattenDiagnosticMessageText(diagnostic.messageText, "\n")), []);
});

test("the static Python entry selects only the supported runtime exports", async () => {
  const python = await import("../../../dist/python.js");
  assert.deepEqual(Object.keys(python).sort(), [
    "PythonWorkerError", "attachPython", "connectPythonWorker",
    "createWebGpuWorker", "servePythonWorker",
  ]);
});

test("Python binding declarations typecheck without stripped internal or Node-only types", () => {
  const program = ts.createProgram({
    rootNames: [fileURLToPath(new URL("../../../dist/python.d.ts", import.meta.url))],
    options: {
      strict: true,
      noEmit: true,
      skipLibCheck: false,
      types: [],
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.NodeNext,
      moduleResolution: ts.ModuleResolutionKind.NodeNext,
      lib: ["lib.es2022.d.ts", "lib.dom.d.ts"],
    },
  });
  const diagnostics = ts.getPreEmitDiagnostics(program);
  assert.deepEqual(diagnostics.map((diagnostic) =>
    ts.flattenDiagnosticMessageText(diagnostic.messageText, "\n")), []);
});

test("the JavaScript package entry point exposes only the supported runtime surface", () => {
  assert.deepEqual(
    {
      exports: Object.keys(tabgrad).sort(),
      runtimeSessionConstructor: Object.getOwnPropertyNames(RuntimeSession).sort(),
      runtimeSessionPrototype: Object.getOwnPropertyNames(
        RuntimeSession.prototype,
      ).sort(),
      tensorConstructor: Object.getOwnPropertyNames(Tensor).sort(),
      tensorPrototype: Object.getOwnPropertyNames(Tensor.prototype).sort(),
      optimizerPrototype: Object.getOwnPropertyNames(SGD.prototype).sort(),
    },
    {
      exports: ["RuntimeSession", "SGD", "TabgradError", "Tensor", "createRuntimeSession", "createWebGpuRuntimeSession"],
      runtimeSessionConstructor: ["length", "name", "prototype"],
      runtimeSessionPrototype: ["close", "constructor", "diagnostics", "grad", "noGrad", "sgd", "tensor", "where"],
      tensorConstructor: ["length", "name", "prototype"],
      optimizerPrototype: ["close", "constructor", "step", "zeroGrad"],
      tensorPrototype: [
        "add",
        "argmax",
        "backward",
        "close",
        "constructor",
        "copy_",
        "device",
        "dtype",
        "grad",
        "gt",
        "indexSelect",
        "matmul",
        "mul",
        "requiresGrad",
        "shape",
        "sum",
        "toArray",
        "view",
      ],
    },
  );
});

test("JavaScript cannot forge an optimizer registration", () => {
  assert.throws(() => Reflect.construct(SGD, []), TypeError);
  assert.throws(() => Reflect.construct(SGD, [Symbol("SGDConstructionToken"), {}, [], {}]), TypeError);
});

test("JavaScript cannot construct a tensor handle outside a runtime session", () => {
  assert.throws(
    () => Reflect.construct(Tensor, []),
    (error) => error instanceof tabgrad.TabgradError
      && error.code === "INVALID_TENSOR",
  );
});

test("the public declarations do not expose runtime-to-backend plumbing", async () => {
  const declarations = await readFile(
    new URL("../../../dist/runtime/runtime.d.ts", import.meta.url),
    "utf8",
  );
  assert.match(declarations, /get shape\(\): readonly number\[\]/);
  assert.match(declarations, /view\(shape: readonly number\[\]\): Tensor/);
  assert.match(declarations, /sum\(\): Tensor/);
  assert.match(declarations, /indexSelect\(dim: number, index: Tensor\): Tensor/);
  assert.match(declarations, /mul\(right: Tensor\): Tensor/);
  assert.match(declarations, /matmul\(right: Tensor\): Tensor/);
  assert.match(declarations, /get requiresGrad\(\): boolean/);
  assert.match(declarations, /copy_\(source: Tensor\): this/);
  assert.match(declarations, /backward\(gradient\?: Tensor, options\?: BackwardOptions\): void/);
  assert.match(declarations, /get grad\(\): Tensor \| null/);
  assert.match(declarations, /set grad\(value: Tensor \| null\)/);
  assert.match(declarations, /grad\(output: Tensor, inputs: readonly Tensor\[\], gradient\?: Tensor\): Tensor\[\]/);

  for (const internalName of [
    "BackendDiagnostics",
    "TensorState",
    "add(left",
    "assertOpen",
    "cpu-backend",
    "createRuntimeSessionForTesting",
    "inspectTensorAncestryForTesting",
    "observe(state",
    "releaseHandle",
    "enterNoGradScope",
    "getRecordingMode",
    "restoreRecordingMode",
    "finalizeTensorExposure",
    "TensorIdentity",
    "RuntimeSemanticOwnership",
    "matrixFlags",
    "MATMUL_OPERATION",
  ]) {
    assert.doesNotMatch(declarations, new RegExp(internalName.replace("(", "\\(")));
  }
});

test("the package entry point does not export executable or failure internals", async () => {
  const declarations = await readFile(
    new URL("../../../dist/index.d.ts", import.meta.url),
    "utf8",
  );

  for (const internalName of [
    "ExecutableProgram",
    "InternalExecutionFailureContext",
    "inspectExecutionFailureContext",
    "retainExecutionFailureContext",
    "getTestResidentProgramReferenceCount",
    "getTestTensorAncestry",
  ]) {
    assert.doesNotMatch(declarations, new RegExp(internalName));
  }
});

test("emitted declarations preserve scope, backward, matrix and GPU host contracts", () => {
  const filename = fileURLToPath(new URL("no-grad-consumer.ts", import.meta.url));
  const source = `
import { RuntimeSession, Tensor, type BackwardOptions } from '../../../dist/index.js';
import { attachPython, connectPythonWorker, type PythonInterpreter, type LocalPythonBinding, type RuntimeDiagnostics, type WebGpuWorkerController, type WebGpuDiagnostics, type PythonBinding } from '../../../dist/python.js';
declare const gpu: WebGpuWorkerController, python: PythonBinding;
declare const interpreter: PythonInterpreter, local: LocalPythonBinding, port: MessagePort;
const attached: Promise<LocalPythonBinding> = attachPython(interpreter);
const common: PythonBinding = local;
const localSnapshot: RuntimeDiagnostics = local.diagnostics();
const cpuBytes: number = localSnapshot.highWaterAllocationBytes;
// @ts-expect-error Local snapshots remain readonly.
localSnapshot.timings.compilationMilliseconds = 0;
// @ts-expect-error A remote connection does not gain a synchronous RPC.
connectPythonWorker(port).diagnostics();
const snapshot: WebGpuDiagnostics = gpu.diagnostics();
const bytes: number = snapshot.ownedBufferBytes;
// @ts-expect-error Snapshot fields are readonly.
snapshot.kernelCalls = 0;
// @ts-expect-error Nested acquired metadata is readonly.
snapshot.adapter.vendor = 'changed';
// @ts-expect-error The remote binding does not gain a synchronous RPC.
python.diagnostics();
declare const left: Tensor, right: Tensor;
const matrix: Tensor = left.matmul(right);
// @ts-expect-error Matrix inputs are handles rather than host payloads.
left.matmul([1, 2]);
// @ts-expect-error There is no public matrix orientation argument.
left.matmul(right, 2);
const session = new RuntimeSession();
const sync: number = session.noGrad(() => 17);
const asynchronous: Promise<number> = session.noGrad(async () => 23);
const nested: Promise<string> = session.noGrad(() => session.noGrad(async () => 'ok'));
const empty: void = session.noGrad(() => {});
// @ts-expect-error A callback is required.
session.noGrad();
// @ts-expect-error The callback must be callable.
session.noGrad(17);
// @ts-expect-error A Promise callback does not synchronously return its value.
const incorrect: number = session.noGrad(async () => 1);
const x = session.tensor([2], { requiresGrad: true });
const y = session.tensor([3]);
const options: BackwardOptions = { inputs: [x], retainGraph: false, createGraph: false };
const returned: void = x.backward(y, options);
x.grad = y;
const slot: Tensor | null = x.grad;
x.grad = null;
// @ts-expect-error Gradient assignment requires a tensor or null.
x.grad = 3;
// @ts-expect-error Direct modes are actual booleans.
x.backward(undefined, { retainGraph: 0 });
// @ts-expect-error Direct inputs are arrays.
x.backward(undefined, { inputs: x });
// @ts-expect-error No public retention-hook option exists.
x.backward(undefined, { retain: false });
`;
  const options = { strict: true, noEmit: true, skipLibCheck: false, types: [],
    target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.NodeNext,
    moduleResolution: ts.ModuleResolutionKind.NodeNext, lib: ["lib.es2022.d.ts", "lib.dom.d.ts"] };
  const host = ts.createCompilerHost(options);
  const original = host.getSourceFile.bind(host);
  const sourceIdentity = path => host.getCanonicalFileName(path.replaceAll(sep, "/"));
  const virtualSource = sourceIdentity(filename);
  host.getSourceFile = (path, languageVersion, ...rest) => sourceIdentity(path) === virtualSource
    ? ts.createSourceFile(path, source, languageVersion) : original(path, languageVersion, ...rest);
  const program = ts.createProgram({ rootNames: [filename], options, host });
  assert.ok(program.getSourceFile(filename), "the compiler must read the in-memory consumer");
  assert.deepEqual(ts.getPreEmitDiagnostics(program).map((diagnostic) =>
    ts.flattenDiagnosticMessageText(diagnostic.messageText, "\n")), []);
});
