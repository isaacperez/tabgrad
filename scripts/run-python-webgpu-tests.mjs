import { runPublicDTypeConformance } from "./dtype-conformance.mjs";
import assert from "node:assert/strict";
import { gpuSgdResourceCases, gpuSgdResourceProfiles } from "../js-tests/browser/helpers/gpu-sgd-profiles.mjs";
import { functionalGradientOracleAsset, readSourceGpuBrowserAsset } from "./source-gpu-browser-assets.mjs";
import { browserDefinitions, browserVersion, resolveBrowser, runBrowserPage, selectBrowserDefinitions, startBrowserServer } from "./browser-harness.mjs";

const managedRuntimePage = "python-webgpu/python-webgpu.html";
const managedScenarios = ["functional-values", "functional-ownership", "matrix", "views-and-broadcast",
  "copy-and-backward", "compact-gradient", "device-and-branching", "multiplication", "sum-and-addition",
  "uninterrupted-observation", "optimizer", "effect-cleanup", ...gpuSgdResourceProfiles.keys(), "sgd-cycle"];
const profiles = [
  ...["controlled-axis", "large"].map(mode => ({ page: "python-webgpu/python-webgpu-dispatch.html", mode })),
  { page: "python-webgpu/python-webgpu-diagnostics.html" },
  ...["message", "error"].map((failure) => ({ page: "python-webgpu/python-webgpu-diagnostics.html", failure })),
  ...managedScenarios.map(scenario => ({ page: managedRuntimePage, scenario })),
  { page: "python-webgpu/python-webgpu-revocation.html" }, { page: "python-webgpu/python-webgpu-attachment.html" },
  { page: "python-webgpu/python-webgpu-revocation.html", operation: "sum" },
  { page: "python-webgpu/python-webgpu-revocation.html", operation: "mul" },
  { page: "python-webgpu/python-webgpu-revocation.html", operation: "matmul" },
  { page: "python-webgpu/python-webgpu-revocation.html", operation: "matmul-grad" },
  { page: "python-webgpu/python-webgpu-revocation.html", operation: "grad" },
  { page: "python-webgpu/python-webgpu-revocation.html", operation: "sgd-update" },
  { page: "python-webgpu/python-webgpu-revocation.html", operation: "sgd-reset" },
  ...["device-loss", "worker-loss", "interpreter-loss"].map((mode) => ({ page: "python-webgpu/python-webgpu-loss.html", mode })),
];
const server = await startBrowserServer(profiles.map(({ page }) => page), { crossOriginIsolation: true,
  assets: ["python-webgpu/python-webgpu-dispatch.mjs", "python-webgpu/python-webgpu-dispatch-device.mjs", "helpers/gpu-dispatch-cases.mjs", "python-webgpu/python-webgpu-diagnostics.mjs", "python-webgpu/python-webgpu.mjs", "python-webgpu/python-webgpu-revocation.mjs", "python-webgpu/python-webgpu-delayed.mjs", "python-webgpu/python-webgpu-attachment.mjs", "python-webgpu/python-webgpu-loss.mjs", "helpers/float32-addition-oracle.mjs", "helpers/float32-sum-oracle.mjs", "helpers/float32-multiplication-oracle.mjs", "helpers/functional-gradient-cases.mjs", "helpers/compact-gradient-cases.mjs", "helpers/python-copy-cases.mjs", "helpers/gradient-progress-cases.mjs", "helpers/backward-cases.mjs", "helpers/python-tensor-device.mjs", "helpers/backward-lifetime.mjs", "helpers/sgd-cases.mjs", "helpers/sgd-lifetime.mjs", "helpers/gpu-sgd-cases.mjs", "helpers/gpu-sgd-profiles.mjs", "helpers/float32-coefficient-oracle.mjs", "helpers/matrix-cases.mjs", "helpers/float32-matrix-oracle.mjs", "helpers/python-matrix-cases.mjs", "helpers/broadcast-cases.mjs", "helpers/python-view-cases.mjs", functionalGradientOracleAsset],
  readAsset: readSourceGpuBrowserAsset,
});
try {
  for (const browser of selectBrowserDefinitions(process.env.TABGRAD_BROWSER ?? "Chrome", browserDefinitions)) {
    const executable = await resolveBrowser(browser);
    const version = browserVersion(executable);
    await runPublicDTypeConformance({ browser, executable, version, language: "python", device: "webgpu" });
    process.stdout.write(`PASS ${browser.name} compact floats Python GPU\n`);
    for (const { page, ...parameters } of profiles) await runBrowserPage({
      server, browser, executable, version, page, parameters,
      validateResult(result) {
        const { mode, operation, failure, scenario } = parameters;
        assert.equal(result.ok, true, JSON.stringify(result.error));
        if (page === "python-webgpu/python-webgpu-dispatch.html") {
          assert.equal(result.worker, true);
          assert.equal(result.jspiAvailable, false);
          assert.equal(result.pyodide, "314.0.6");
          assert.equal(result.elements, mode === "large" ? 4194305 : 2305);
          assert.equal(result.diagnostics.liveRequestLeases, 0);
          assert.equal(result.gpuDiagnostics.ownedBufferBytes, 0);
          assert.equal(result.gpuDiagnostics.pendingSubmissions, 0);
          assert.equal(result.gpuDiagnostics.unknownCompletionBytes, 0);
          assert.ok(result.gpuDiagnostics.peakOwnedBufferBytes <= 128 * 1024 ** 2);
          process.stdout.write(`${browser.name} ${version}: ${JSON.stringify({ pythonDispatch: mode, gpu: result.gpuDiagnostics })}\n`);
          return;
        }
        if (failure !== undefined) {
          assert.equal(result.expectedBootstrapFailure, failure);
          assert.match(result.observedFailure, /controlled GPU diagnostic bootstrap failure/);
          assert.equal(result.gpuDiagnostics.state, "closed");
          assert.equal(result.gpuDiagnostics.ownedBufferBytes, 0);
          assert.equal(result.gpuDiagnostics.pendingSubmissions, 0);
          assert.equal(result.gpuDiagnostics.unknownCompletionBytes, 0);
          process.stdout.write(`${browser.name} ${version} ${page} ${failure}: expected bootstrap failure preserved and cleanup acknowledged\n`);
          return;
        }
        assert.equal(result.worker, page !== "python-webgpu/python-webgpu-attachment.html");
        assert.equal(result.jspiAvailable, false);
        assert.equal(result.pyodide, "314.0.6");
        if (page === managedRuntimePage) {
          assert.equal(result.scenario, scenario);
          const gpu = result.diagnostics.webgpu;
          assert.equal(gpu.adapter.isFallbackAdapter, false);
          assert.equal(gpu.state, "closed");
          assert.equal(gpu.ownedBufferBytes, 0);
          assert.equal(gpu.pendingSubmissions, 0);
          assert.equal(gpu.unknownCompletionBytes, 0);
          if (gpuSgdResourceProfiles.has(scenario)) {
            assert.deepEqual(result.sgdResources.map(({ dimension, value }) => ({ dimension, value })),
              gpuSgdResourceCases(scenario));
          } else if (scenario === "sgd-cycle") assert.equal(result.sgdCycle.physical.ownedBytes, 0);
        }
        if (result.diagnostics !== undefined) assert.equal(result.diagnostics.liveRequestLeases, 0);
        else if (result.gpuDiagnostics !== undefined) {
          assert.equal(result.cases.length, 12);
          assert.equal(result.gpuDiagnostics.state, "closed");
          assert.equal(result.gpuDiagnostics.pendingSubmissions, 0);
          process.stdout.write(`${JSON.stringify({ gpuDiagnostics: result.gpuDiagnostics })}\n`);
        } else if (mode !== "interpreter-loss") assert.equal(result.attachmentBoundaries, true);
        else assert.equal(result.pythonCleanupAcknowledged, false);
        process.stdout.write(`${browser.name} ${version} ${page} ${scenario ?? mode ?? operation ?? ""}: ${JSON.stringify(result.diagnostics ?? result.after ?? { attachmentBoundaries: true })}\n`);
        if (result.sgdResources !== undefined) process.stdout.write(`${JSON.stringify({ sgdResources: result.sgdResources })}\n`);
        if (result.sgdCycle !== undefined) process.stdout.write(`${JSON.stringify({ sgdCycle: result.sgdCycle })}\n`);
      },
    });
  }
} finally { await server.close(); }
