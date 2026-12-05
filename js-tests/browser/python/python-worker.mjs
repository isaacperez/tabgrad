// Application-owned worker bootstrap used by the real-artifact integration check.
import { attachPython, servePythonWorker } from "/python.js";
import { selectCpuProfile } from "/helpers/cpu-profile.mjs";
import { pythonSumGradientAliasChecks, pythonGradientProvenanceChecks, pythonFunctionalIdentityChecks } from "/helpers/functional-gradient-cases.mjs";
import { pythonBackwardChecks } from "/helpers/backward-cases.mjs";
import { pythonCompactGradientChecks } from "/helpers/compact-gradient-cases.mjs";
import { pythonSGDChecks } from "/helpers/sgd-cases.mjs";
import { pythonReadmeCheck } from "/helpers/python-readme-case.mjs";
import { pythonBroadcastChecks } from "/helpers/broadcast-cases.mjs";
import { pythonMatrixChecks, pythonMatrixNumericalChecks } from "/helpers/python-matrix-cases.mjs";
import { pythonViewMetadataChecks, pythonViewBoundaryChecks } from "/helpers/python-view-cases.mjs";
import { getTestTensorVersion, getTestRuntimeOwnership, getTestRuntimeSemanticOwnership } from "/testing.js";
import { pythonSGDHostChecks, checkPythonSGDFixedOwners, checkPythonSGDTeardown } from "/helpers/sgd-lifetime.mjs";
import { pythonBackwardLifetimeChecks, checkPythonBackwardFaults, checkPythonBackwardAliasFault, checkPythonFinalizationFault } from "/helpers/backward-lifetime.mjs";

async function checkNumerics({ binding, oracle }) {
  await binding.runPythonAsync(pythonViewMetadataChecks(oracle));
  await binding.runPythonAsync(pythonViewBoundaryChecks());
  await binding.runPythonAsync(pythonMatrixChecks(oracle));
  await binding.runPythonAsync(pythonMatrixNumericalChecks());
  await binding.runPythonAsync(pythonBroadcastChecks(oracle.broadcastCases, "cpu", oracle.broadcastCompositions));
  const readmeResponse = await fetch("/helpers/readme-example.py");
  if (!readmeResponse.ok) throw new Error("README Python example is unavailable");
  await binding.runPythonAsync(pythonReadmeCheck(await readmeResponse.text()));
}

async function checkGradients({ binding, oracle }) {
  await binding.runPythonAsync("import torch\n" + pythonCompactGradientChecks("cpu"));
  await binding.runPythonAsync(pythonFunctionalIdentityChecks(oracle));
  await binding.runPythonAsync(pythonGradientProvenanceChecks(oracle));
  await binding.runPythonAsync(pythonSumGradientAliasChecks(oracle));
  await binding.runPythonAsync(pythonBackwardChecks(oracle));
  await binding.runPythonAsync(pythonBackwardLifetimeChecks);
  const { WebAssemblyCpuBackend } = await import("/backends/cpu/cpu-backend.js");
  await checkPythonBackwardFaults(binding, WebAssemblyCpuBackend);
}

async function checkOptimizer({ binding, interpreter, oracle }) {
  await binding.runPythonAsync(pythonSGDChecks(oracle));
  await binding.runPythonAsync(pythonSGDHostChecks);
  for (const length of [32, 4096, 65536]) {
    await checkPythonSGDFixedOwners(binding, interpreter, length, getTestRuntimeOwnership, getTestRuntimeSemanticOwnership);
  }
}

async function checkBackwardTeardown(interpreter) {
  const { WebAssemblyCpuBackend } = await import("/backends/cpu/cpu-backend.js");
  const aliasBinding = await attachPython(interpreter);
  try { await checkPythonBackwardAliasFault(aliasBinding, WebAssemblyCpuBackend); }
  finally { await aliasBinding.close(); }
  const finalizationBinding = await attachPython(interpreter);
  await checkPythonFinalizationFault(finalizationBinding, WebAssemblyCpuBackend);
}

async function checkOptimizerTeardown(interpreter) {
  const { WebAssemblyCpuBackend } = await import("/backends/cpu/cpu-backend.js");
  await checkPythonSGDTeardown(attachPython, interpreter, WebAssemblyCpuBackend, getTestRuntimeSemanticOwnership);
}

const scenarios = new Map([
  ["protocol-and-numerics", { run: checkNumerics }],
  ["gradients-and-lifetime", { run: checkGradients, teardown: checkBackwardTeardown }],
  ["optimizer-lifecycle", { run: checkOptimizer, teardown: checkOptimizerTeardown }],
]);

async function start(event) {
  const { port, disableJspi, gate, variant, scenario } = event.data;
  const lifetime = new AbortController();
  try {
    const checks = scenarios.get(scenario);
    if (!checks) throw new Error(`Unknown Python worker scenario: ${scenario}`);
    if (disableJspi) {
      for (const name of ["Suspending", "promising", "Suspender"]) {
        if (!Reflect.deleteProperty(WebAssembly, name) || name in WebAssembly) {
          throw new Error(`Cannot disable worker JSPI: ${name}`);
        }
      }
    }
    const jspiAvailable = typeof WebAssembly.Suspending === "function"
      && typeof WebAssembly.promising === "function";
    const { loadPyodide } = await import("/pyodide/pyodide.mjs");
    const interpreter = await loadPyodide({
      indexURL: "/pyodide/",
      stdout(text) { postMessage({ kind: "stdout", text }); },
    });
    interpreter.globals.set("inspect_sgd_version", getTestTensorVersion);
    selectCpuProfile(variant);
    interpreter.runPython("host_value = 40");
    if (gate !== undefined) {
      interpreter.registerJsModule("_test_worker_gate", {
        park() {
          postMessage({ kind: "parked" });
          const status = Atomics.wait(new Int32Array(gate), 0, 0, 5000);
          if (status === "timed-out") throw new Error("Host did not release the test gate.");
        },
      });
    }
    const binding = await attachPython(interpreter);
    const session = interpreter.runPython("__import__('torch')._runtime_session");
    if (session.diagnostics().backendLoads !== 0) throw new Error("Attachment prepared CPU.");
    const serving = servePythonWorker(binding, port, lifetime.signal);
    postMessage({ kind: "ready", jspiAvailable, pyodide: interpreter.version,
      worker: typeof document === "undefined", isolated: crossOriginIsolated });
    await serving;
    const answer = interpreter.runPython("answer");
    interpreter.runPython(`
import sys
assert host_value == 40
assert 'torch' not in sys.modules
assert '_tabgrad_runtime_bridge' not in sys.modules
assert 'rejected_script' not in globals()
`);
    const diagnostics = session.diagnostics();
    if (diagnostics.liveRequestLeases !== 0 || diagnostics.liveTensorHandles !== 0
      || diagnostics.liveAllocationBytes !== 0) {
      throw new Error("Worker close left live runtime resources.");
    }
    const replacement = await attachPython(interpreter);
    try {
      await replacement.runPythonAsync(`
from pyodide.ffi import JsException
try:
    result.shape
except JsException as error:
    assert error.js_error.code == 'CLOSED_TENSOR'
else:
    raise AssertionError('A stale tensor was rebound')
try:
    result.tolist()
except JsException as error:
    assert error.js_error.code == 'PYTHON_SYNC_CONTEXT_REQUIRED'
else:
    raise AssertionError('A stale wrapper acquired the new managed context')
`);
      const oracle = await (await fetch("/helpers/python-copy-oracle.json")).json();
      await checks.run({ binding: replacement, interpreter, oracle });
    } finally { await replacement.close(); }
    await checks.teardown?.(interpreter);
    if (gate !== undefined) interpreter.unregisterJsModule("_test_worker_gate");
    postMessage({ kind: "finished", answer, diagnostics, scenario,
      selectedVariant: interpreter.runPython("selected_variant") });
  } catch (error) {
    lifetime.abort(error);
    postMessage({ kind: "failure", message: String(error), stack: error?.stack });
  }
}

addEventListener("message", start, { once: true });
