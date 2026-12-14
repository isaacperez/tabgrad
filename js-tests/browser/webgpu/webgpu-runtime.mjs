import { createWebGpuRuntimeSession } from "/index.js";
import { exactAddition, equivalentBits, numericalPairs } from "../helpers/float32-addition-oracle.mjs";

import { exactTotal, exactCases } from "../helpers/float32-sum-oracle.mjs";
import { exactMultiplication, multiplicationPairs } from "../helpers/float32-multiplication-oracle.mjs";
import { checkFunctionalGradients, checkGpuExpansion } from "../helpers/functional-gradient-cases.mjs";
import { checkGradientProgress } from "../helpers/gradient-progress-cases.mjs";
import { checkCompactGradients } from "../helpers/compact-gradient-cases.mjs";
import { checkGpuCopy } from "../helpers/gpu-copy-cases.mjs";
import { checkBackwardCase, isDirectBackwardCase } from "../helpers/backward-cases.mjs";
import { checkBackwardLifetime } from "../helpers/backward-lifetime.mjs";
import { getTestRuntimeSemanticOwnership, getTestTensorVersion } from "/testing.js";
import { completeRuntimeSession } from "/runtime/runtime.js";
import { checkGpuBackwardResources } from "../helpers/gpu-backward-cases.mjs";
import { checkGpuSGDArithmetic, checkGpuSGDResources, checkGpuSGDMixedDevices } from "../helpers/gpu-sgd-cases.mjs";
import { checkSGDCase, isDirectSGDCase } from "../helpers/sgd-cases.mjs";
import { checkSGDFixedOwners } from "../helpers/sgd-lifetime.mjs";
import { getTestRuntimeOwnership } from "/testing.js";
import { checkBroadcastCases } from "../helpers/broadcast-cases.mjs";
import { checkMatrixCases, checkMatrixTraining, checkMatrixPending, checkMatrixBackend } from "../helpers/matrix-cases.mjs";
import { WebGpuBackend } from "/backends/webgpu/webgpu-backend.js";
import { ExecutableProgram } from "/execution/executable-program.js";
import { gpuSgdResourceProfiles } from "../helpers/gpu-sgd-profiles.mjs";
import { gpuSGDCheckpoint } from "../helpers/gpu-sgd-cases.mjs";

const parameters = new URLSearchParams(location.search);
const token = parameters.get("token");
const scenario = parameters.get("scenario");
async function send(endpoint, body) {
  const response = await fetch(`/${endpoint}?token=${encodeURIComponent(token)}`, {
    method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(`Reporting ${endpoint} failed.`);
}

function check(condition, message) { if (!condition) throw new Error(message); }

async function exerciseMultiplication(session) {
  const pairs = multiplicationPairs();
  for (const depth of [1, 8]) {
    let expected = pairs.left;
    let current = session.tensor(new Float32Array(pairs.left.buffer), { device: "webgpu" });
    const right = session.tensor(new Float32Array(pairs.right.buffer), { device: "webgpu" });
    for (let step = 0; step < depth; step++) {
      const next = current.mul(right); current.close(); current = next;
      expected = expected.map((word, index) => exactMultiplication(word, pairs.right[index]));
    }
    const before = session.diagnostics().webgpu;
    const actual = new Uint32Array((await current.toArray()).buffer);
    check(actual.length === expected.length, "Truncated multiplication corpus");
    for (let index = 0; index < actual.length; index++) {
      check(equivalentBits(actual[index], expected[index]), `Product mismatch depth ${depth}, pair ${index}: ${actual[index].toString(16)} != ${expected[index].toString(16)}`);
    }
    check(session.diagnostics().webgpu.readbackBytes - before.readbackBytes === actual.byteLength,
      "Multiplication read an intermediate to host");
    current.close(); right.close();
  }
  for (const shape of [[], [1], [2, 3], [2, 1, 3], [0], [2, 0, 3], ...[63, 64, 65, 127, 128, 129].map((n) => [n])]) {
    const length = shape.reduce((n, dimension) => n * dimension, 1);
    const values = Float32Array.from({ length }, (_, index) => index % 2 ? -(index + 1) : index + 1);
    const input = session.tensor(values, { shape, device: "webgpu" });
    const alias = input.view(shape);
    const product = alias.mul(alias);
    check(JSON.stringify(product.shape) === JSON.stringify(shape), "Multiplication changed the input shape");
    check(product !== alias && product.device === "webgpu", "Multiplication result identity changed");
    input.close(); alias.close();
    const actual = await product.toArray();
    const completed = session.diagnostics().webgpu;
    const again = await product.toArray();
    check(again !== actual && actual.length === length && again.every((value, index) => value === values[index] ** 2), "Multiplication geometry/tail mismatch");
    check(session.diagnostics().webgpu.kernelCalls === completed.kernelCalls, "Resident multiplication was recomputed");
    product.close();
  }
  const input = session.tensor([1 + 2 ** -23], { shape: [], device: "webgpu" });
  const right = session.tensor([1 - 2 ** -23], { shape: [], device: "webgpu" });
  const offset = session.tensor([-1], { shape: [], device: "webgpu" });
  const product = input.mul(right);
  const productAlias = product.view([1]);
  const result = product.add(offset);
  input.close(); right.close(); offset.close(); product.close();
  const before = session.diagnostics().webgpu;
  const actual = new Uint32Array((await result.toArray()).buffer)[0];
  check(actual === 0, "Multiply/add fused across an observable rounding boundary");
  const after = session.diagnostics().webgpu;
  check(after.kernelCalls - before.kernelCalls === 2 && after.readbackBytes - before.readbackBytes === 4, "Mixed multiplication/addition stages did not stay resident");
  result.close();
  check((await productAlias.toArray())[0] === 1 && session.diagnostics().webgpu.kernelCalls === after.kernelCalls,
    "Retained product alias lost storage or recomputed");
  productAlias.close();
  // An unobserved result must not acquire physical buffers or retain inputs.
  for (let repetition = 0; repetition < 16; repetition++) {
    const tensor = session.tensor([2], { device: "webgpu" });
    const unused = tensor.mul(tensor);
    tensor.close(); unused.close();
  }
  // Session close below is the physical drain boundary; handle retirement can
  // still have asynchronous releases queued here.
}

async function exerciseTotalSum(session) {
  for (const [index, bits] of exactCases().entries()) {
    const input = session.tensor(new Float32Array(bits.buffer), { device: "webgpu" });
    const total = input.sum();
    check(total.shape.length === 0 && total.device === "webgpu" && total !== input, "Sum scalar metadata mismatch");
    const actual = new Uint32Array((await total.toArray()).buffer)[0];
    const expected = exactTotal(bits).bits;
    check(equivalentBits(actual, expected), `Exact total mismatch at case ${index}: ${actual.toString(16)} != ${expected.toString(16)}`);
    input.close(); total.close();
  }
  for (const shape of [[], [1], [2, 3], [2, 1, 3], [0], [2, 0, 3]]) {
    const length = shape.reduce((n, dimension) => n * dimension, 1);
    const input = session.tensor(new Float32Array(length).fill(2), { shape, device: "webgpu" });
    const view = input.view([-1]);
    const total = view.sum();
    input.close(); view.close();
    check(total.shape.length === 0 && (await total.toArray())[0] === 2 * length, "View/shape total mismatch");
    total.close();
  }
  // All work stays deferred until the final scalar; intermediate rounding must
  // be observable without reading a subtotal back to the host.
  const input = session.tensor([1, 2 ** -24], { device: "webgpu" });
  const increment = session.tensor([2 ** -24], { shape: [], device: "webgpu" });
  const first = input.sum();
  const added = first.add(increment);
  const result = added.sum();
  input.close(); increment.close(); first.close(); added.close();
  const before = session.diagnostics().webgpu;
  check((await result.toArray())[0] === 1, "Hidden exact subtotal crossed a logical boundary");
  const after = session.diagnostics().webgpu;
  check(after.readbackBytes - before.readbackBytes === 4, "Resident sum chain read an intermediate to host");
  check(after.kernelCalls - before.kernelCalls === 3, "Resident sum/add/sum chain missing a stage");
  const again = await result.toArray();
  check(again[0] === 1 && session.diagnostics().webgpu.kernelCalls === after.kernelCalls, "Resident total was recomputed");
  result.close();

  const left = session.tensor([1, 2 ** -24], { device: "webgpu" });
  const right = session.tensor([2 ** -24, 2 ** -149], { device: "webgpu" });
  const producer = left.add(right);
  const total = producer.sum();
  left.close(); right.close(); producer.close();
  check((await total.toArray())[0] === 1, "Producer rounding was bypassed by total sum");
  total.close();

  // A retired scalar producer provides a nonzero spare allocation for the
  // independent empty reduction in the same region; it must explicitly write +0.
  const scalar = session.tensor([23], { shape: [], device: "webgpu" });
  const nonzero = scalar.add(scalar);
  const nonzeroTotal = nonzero.sum();
  const empty = session.tensor([], { device: "webgpu" });
  const identity = empty.sum();
  const combined = nonzeroTotal.add(identity);
  scalar.close(); nonzero.close(); nonzeroTotal.close(); empty.close(); identity.close();
  check((await combined.toArray())[0] === 46, "Empty reduction did not overwrite reused scalar storage");
  combined.close();
}

async function readOracles() {
  const response = await fetch("/helpers/functional-gradient-oracle.json");
  check(response.ok, "Native functional oracle unavailable");
  return response.json();
}

async function checkSavedSquare(session) {
  const words = Uint32Array.of(0x3f800001, 0x3f7fffff, 0x3f801001, 0xbf800003, 0x3eaaaaab);
  const options = { device: "webgpu", requiresGrad: true };
  const x = session.tensor(new Float32Array(words.buffer), options);
  const w = session.tensor(new Float32Array(words.length).fill(1), options);
  const square = x.mul(x);
  const product = square.mul(w);
  const loss = product.sum();
  square.close();
  product.close();
  try {
    await loss.toArray();
    check(session.diagnostics().liveOperationRecords === 1, "Only the saved square should be replayable");
    session.noGrad(() => x.copy_(w));
    loss.backward(undefined, { inputs: [w] });
    const gradient = w.grad;
    try {
      const actual = new Uint32Array((await gradient.toArray()).buffer);
      check(actual.length === words.length && words.every((word, i) => actual[i] === exactMultiplication(word, word)),
        "Replay must square the captured float32 input with one rounding");
      check(x.grad === null && getTestTensorVersion(x) === 1, "Pruned replay changed the source");
      check(session.diagnostics().liveOperationRecords === 0, "Replay retained its producer");
    } finally { gradient.close(); }
  } finally { loss.close(); x.close(); w.close(); }
}

async function exerciseAutograd(session) {
  await checkSavedSquare(session);
  const oracle = await readOracles();
  const broadcast = await checkBroadcastCases(session, oracle.broadcastCases, "webgpu", oracle.broadcastCompositions);
  await checkFunctionalGradients(session, oracle, "webgpu");
  for (const fixture of oracle.gradientProgressCases) await checkGradientProgress(session, fixture, "webgpu");
  await checkGpuCopy(session);
  for (const fixture of oracle.backwardCases) {
    if (isDirectBackwardCase(fixture)) await checkBackwardCase(session, fixture, getTestTensorVersion, "webgpu");
  }
  await checkBackwardLifetime(session, getTestRuntimeSemanticOwnership, "webgpu", completeRuntimeSession);
  const backwardResources = await checkGpuBackwardResources(session);
  await checkGpuExpansion(session);
  return { broadcast, backwardResources };
}

async function checkRecurringInputs(session) {
  for (const [dtype, high] of [["float32", 2 ** 24], ["float16", 2048], ["bfloat16", 256]]) {
    for (const step of [1, 2, 3, 4]) {
      const left = session.tensor([step, high, high + 2], { dtype, device: "webgpu" });
      const right = session.tensor([0.5, 1, 1], { dtype, device: "webgpu" });
      const output = left.add(right);
      left.close();
      right.close();
      try {
        const actual = await output.toArray();
        check(output.dtype === dtype && actual[0] === step + 0.5 && actual[1] === high && actual[2] === high + 4,
          `Recurring ${dtype} addition lost its current input or midpoint rounding`);
      } finally { output.close(); }
    }
  }
}

async function exerciseArithmetic(session) {
  await checkRecurringInputs(session);
  const x = session.tensor([2, -3, 4], { device: "webgpu" });
  const weights = session.tensor([5, 2, -1], { device: "webgpu" });
  const product = x.mul(weights);
  const total = product.sum();
  x.close(); weights.close(); product.close();
  const beforeProduct = session.diagnostics().webgpu;
  check((await total.toArray())[0] === 0, "Weighted GPU product mismatch");
  check(session.diagnostics().webgpu.readbackBytes - beforeProduct.readbackBytes === 4,
    "Weighted product read an intermediate back to the host");
  total.close();
  await exerciseMultiplication(session);
  await exerciseTotalSum(session);
  const pairs = numericalPairs();
  for (const depth of [1, 8]) {
    let expected = pairs.left;
    let current = session.tensor(new Float32Array(pairs.left.buffer), { device: "webgpu" });
    const right = session.tensor(new Float32Array(pairs.right.buffer), { device: "webgpu" });
    for (let step = 0; step < depth; step += 1) {
      const next = current.add(right); current.close(); current = next;
      expected = expected.map((bits, index) => exactAddition(bits, pairs.right[index]));
    }
    const actual = new Uint32Array((await current.toArray()).buffer);
    check(actual.length === expected.length, `Truncated numerical readback at depth ${depth}`);
    for (let index = 0; index < actual.length; index += 1) {
      check(equivalentBits(actual[index], expected[index]), `Numerical mismatch at depth ${depth}, pair ${index}: ${actual[index].toString(16)} != ${expected[index].toString(16)}`);
    }
    current.close(); right.close();
  }
  for (const shape of [[], [1], [2, 3], [2, 1, 3], [0], [2, 0, 3]]) {
    const length = shape.reduce((count, dimension) => count * dimension, 1);
    const input = session.tensor(new Float32Array(length).fill(2), { shape, device: "webgpu" });
    const doubled = input.add(input);
    const flat = doubled.view([-1]);
    input.close(); doubled.close();
    const result = await flat.toArray();
    check(result.length === length && result.every((value) => value === 4), "GPU geometry/value mismatch");
    const again = await flat.toArray();
    check(again !== result && again.every((value) => value === 4), "Observation must return independent data");
    flat.close();
  }
  // Execute every lane around full and partial workgroup boundaries. Distinct
  // values make an omitted tail or an incorrectly indexed lane visible.
  for (const length of [63, 64, 65, 127, 128, 129]) {
    const leftData = Float32Array.from({ length }, (_, index) => index + 1);
    const rightData = Float32Array.from({ length }, (_, index) => -(index % 7));
    const left = session.tensor(leftData, { device: "webgpu" });
    const right = session.tensor(rightData, { device: "webgpu" });
    const output = left.add(right);
    left.close(); right.close();
    const actual = await output.toArray();
    check(actual.length === length, `Launch-boundary readback truncated at ${length}`);
    for (let index = 0; index < length; index += 1) {
      check(actual[index] === leftData[index] + rightData[index],
        `Launch-boundary mismatch at length ${length}, element ${index}`);
    }
    output.close();
  }
  const increment = session.tensor([1, 2, 3], { device: "webgpu" });
  let root = session.tensor([0, 0, 0], { device: "webgpu" });
  for (let index = 0; index < 32; index += 1) {
    const next = root.add(increment); root.close(); root = next;
  }
  increment.close();
  check(JSON.stringify([...await root.toArray()]) === "[32,64,96]", "GPU chain mismatch");
  root.close();
  const base = session.tensor([1, 2, 3, 4], { device: "webgpu" });
  const shared = base.add(base);
  const alias = shared.view([2, 2]);
  const left = shared.add(base);
  const right = shared.add(shared);
  const branch = left.add(right);
  base.close(); shared.close(); left.close(); right.close();
  const before = session.diagnostics().webgpu;
  check(JSON.stringify([...await branch.toArray()]) === "[7,14,21,28]", "GPU branching mismatch");
  const after = session.diagnostics().webgpu;
  check(after.kernelCalls - before.kernelCalls === 4, "Shared producer executed more than once");
  check(after.uploadBytes - before.uploadBytes === 16, "Shared input uploaded more than once");
  branch.close();
  check(JSON.stringify([...await alias.toArray()]) === "[2,4,6,8]", "Retained alias lost its shared storage");
  check(session.diagnostics().webgpu.kernelCalls === after.kernelCalls, "Resident alias recomputed");
  alias.close();
  const cpu = session.tensor([5]);
  check(cpu.device === "cpu" && (await cpu.toArray())[0] === 5, "CPU default changed");
  const cpuResult = cpu.mul(cpu);
  check((await cpuResult.toArray())[0] === 25, "CPU computation changed in GPU-enabled session");
  cpu.close(); cpuResult.close();
}

async function exerciseMatrix(session) {
  const matrixNumerics = await checkMatrixCases(session, "webgpu");
  const matrixTraining = await checkMatrixTraining(session, completeRuntimeSession, gpuSGDCheckpoint, "webgpu");
  const matrixPending = await checkMatrixPending(session, completeRuntimeSession, gpuSGDCheckpoint, "webgpu");
  return { matrixNumerics, matrixTraining, matrixPending };
}

async function exerciseOptimizer(session) {
  const oracle = await readOracles();
  const sgdArithmetic = await checkGpuSGDArithmetic(session);
  await checkGpuSGDMixedDevices(session);
  let sgdCases = 0;
  for (const fixture of oracle.sgdCases) {
    if (isDirectSGDCase(fixture)) { await checkSGDCase(session, fixture, getTestTensorVersion, "webgpu"); sgdCases++; }
  }
  return { sgdArithmetic, sgdCases };
}

async function exerciseSavedOwners(session) {
  const sgdSavedControl = await checkSGDFixedOwners(session, 65, getTestRuntimeOwnership, getTestRuntimeSemanticOwnership, "webgpu", completeRuntimeSession);
  return { sgdSavedControl };
}

const exercises = new Map([
  ["autograd", exerciseAutograd],
  ["arithmetic", exerciseArithmetic],
  ["matrix", exerciseMatrix],
  ["compact-gradient", async (session) => ({ compactGradients: await checkCompactGradients(session, "webgpu", getTestTensorVersion) })],
  ["optimizer", exerciseOptimizer],
  ["optimizer-saved-owners", exerciseSavedOwners],
]);

function checkDrained(diagnostics) {
  check(diagnostics.ownedBufferBytes === 0 && diagnostics.pendingSubmissions === 0
    && diagnostics.unknownCompletionBytes === 0, "GPU resources did not drain");
}

async function exerciseMatrixBackend() {
  const adapter = await navigator.gpu.requestAdapter();
  const backend = new WebGpuBackend(await adapter.requestDevice());
  let matrixBackend;
  try { matrixBackend = await checkMatrixBackend(backend, ExecutableProgram); }
  finally { await backend.close(); }
  const diagnostics = backend.diagnostics();
  checkDrained(diagnostics);
  return { matrixBackend, adapter: diagnostics.adapter };
}

let session;
try {
  const exercise = exercises.get(scenario);
  const resources = gpuSgdResourceProfiles.has(scenario);
  check(exercise || resources || scenario === "matrix-backend", "Unknown WebGPU runtime scenario");
  await send("__phase", { phase: "application-started" });
  await send("__phase", { phase: "assets-loaded" });
  let result;
  if (scenario === "matrix-backend") {
    await send("__phase", { phase: "runtime-started" });
    result = await exerciseMatrixBackend();
  } else {
    session = await createWebGpuRuntimeSession();
    await send("__phase", { phase: "runtime-started" });
    result = resources
      ? { sgdResources: await checkGpuSGDResources(session, scenario) }
      : await exercise(session);
    await completeRuntimeSession(session);
    await session.close();
    const diagnostics = session.diagnostics();
    checkDrained(diagnostics.webgpu);
    check(diagnostics.liveTensorHandles === 0 && diagnostics.liveTensorValues === 0
      && diagnostics.liveMaterializationRecords === 0 && diagnostics.liveRequestLeases === 0, "Semantic resources did not retire");
    result = { ...result, diagnostics, adapter: diagnostics.webgpu.adapter };
  }
  await send("__phase", { phase: "runtime-finished" });
  await send("__result", { ok: true, scenario, ...result });
} catch (error) {
  await session?.close();
  await send("__result", { ok: false, scenario, error: { message: error.message, code: error.code, details: error.details } });
}
