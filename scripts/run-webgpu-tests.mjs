import { runPublicDTypeConformance } from "./dtype-conformance.mjs";
import assert from "node:assert/strict";
import { gpuSgdResourceCases, gpuSgdResourceProfiles } from "../js-tests/browser/helpers/gpu-sgd-profiles.mjs";
import { functionalGradientOracleAsset, readSourceGpuBrowserAsset } from "./source-gpu-browser-assets.mjs";
import { browserDefinitions, browserVersion, resolveBrowser, runBrowserPage, selectBrowserDefinitions, startBrowserServer } from "./browser-harness.mjs";

const runtimeScenarios = ["autograd", "arithmetic", "matrix", "matrix-backend", "compact-gradient", "optimizer",
  "optimizer-saved-owners", ...gpuSgdResourceProfiles.keys()];

const server = await startBrowserServer(["webgpu/webgpu-runtime.html", "webgpu/webgpu-dispatch.html"], {
  // Keep the compact gradient fixture in a separately bounded scenario.
  assets: ["webgpu/webgpu-runtime.mjs", "helpers/gpu-dispatch-cases.mjs", "helpers/float32-addition-oracle.mjs", "helpers/float32-sum-oracle.mjs", "helpers/float32-multiplication-oracle.mjs", "helpers/float32-coefficient-oracle.mjs", "helpers/gpu-sgd-cases.mjs", "helpers/gpu-sgd-profiles.mjs", "helpers/functional-gradient-cases.mjs", "helpers/compact-gradient-cases.mjs", "helpers/gradient-progress-cases.mjs", "helpers/gpu-copy-cases.mjs", "helpers/backward-cases.mjs", "helpers/python-tensor-device.mjs", "helpers/backward-lifetime.mjs", "helpers/sgd-cases.mjs", "helpers/sgd-lifetime.mjs", "helpers/gpu-backward-cases.mjs", "helpers/matrix-cases.mjs", "helpers/float32-matrix-oracle.mjs", "helpers/python-matrix-cases.mjs", "helpers/broadcast-cases.mjs", functionalGradientOracleAsset],
  readAsset: readSourceGpuBrowserAsset,
});
try {
  for (const browser of selectBrowserDefinitions(process.env.TABGRAD_BROWSER ?? "Chrome", browserDefinitions)) {
    const executable = await resolveBrowser(browser);
    const version = browserVersion(executable);
    await runPublicDTypeConformance({ browser, executable, version, language: "javascript", device: "webgpu" });
    process.stdout.write(`PASS ${browser.name} compact floats JavaScript GPU\n`);
    for (const scenario of runtimeScenarios) {
      await runBrowserPage({
        server, browser, executable, version, page: "webgpu/webgpu-runtime.html", parameters: { scenario },
        validateResult(result) {
          assert.equal(result.ok, true, JSON.stringify(result.error));
          assert.equal(result.scenario, scenario);
          assert.equal(result.adapter.isFallbackAdapter, false);
          if (scenario === "autograd") assert.equal(result.broadcast.cases, 46);
          else if (scenario === "compact-gradient") assert.equal(result.compactGradients, 2);
          else if (scenario === "matrix") {
            assert.equal(result.matrixNumerics.cases, 97);
            assert.equal(result.matrixTraining.length, 10);
            assert.equal(result.matrixPending.length, 8);
          } else if (scenario === "matrix-backend") assert.equal(result.matrixBackend.cases, 376);
          else if (gpuSgdResourceProfiles.has(scenario)) {
            assert.deepEqual(result.sgdResources.map(({ dimension, value }) => ({ dimension, value })),
              gpuSgdResourceCases(scenario));
          }
          process.stdout.write(`${browser.name} ${version} ${scenario}: ${JSON.stringify(result)}\n`);
        },
      });
    }
    for (const mode of ["controlled-axis", "large"]) await runBrowserPage({
      server, browser, executable, version, page: "webgpu/webgpu-dispatch.html", parameters: { mode },
      validateResult(result) {
        assert.equal(result.ok, true, JSON.stringify(result.error));
        assert.equal(result.diagnostics.webgpu.ownedBufferBytes, 0);
        assert.equal(result.diagnostics.webgpu.pendingSubmissions, 0);
        assert.equal(result.diagnostics.webgpu.unknownCompletionBytes, 0);
        assert.equal(result.cases.gpu.adapter.isFallbackAdapter, false);
        assert.ok(result.cases.gpu.peakOwnedBufferBytes <= 128 * 1024 ** 2);
        if (mode === "large") {
          assert.equal(result.cases.elements, 4194305);
          assert.equal(result.cases.sumElements, 8388481);
        } else {
          assert.equal(result.matrix.cases, 376);
          assert.equal(result.matrixGrid.cases, 4);
          assert.equal(result.arithmetic.cases, 3);
        }
        process.stdout.write(`${browser.name} ${version}: ${JSON.stringify({ dispatch: mode, cases: result.cases })}\n`);
      },
    });
  }
} finally { await server.close(); }
