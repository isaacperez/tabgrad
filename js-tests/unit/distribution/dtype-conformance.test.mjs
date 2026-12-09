import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { runDTypeConformance, startDTypeConformanceServer, validateCompactFloatOracle } from "../../../scripts/dtype-conformance.mjs";
import { planPythonComparisonBatches, selectPythonComparisonBatch } from "../../browser/helpers/comparison-batches.mjs";
import { compactArithmeticCases } from "../../browser/helpers/compact-float-cases.mjs";

const expectedComparisonChecks = new Map([
  ["fixed", 0], ["pairs:0", 128], ["pairs:128", 88], ["scalars:0", 128], ["scalars:64", 128],
  ["scalars:128", 128], ["integer_rounding:0", 36],
]);
const reportFixtureResult = `
const url = new URL(process.argv[1]);
if (!(await fetch(url)).ok) throw Error("Fixture could not navigate");
const resultUrl = new URL("/__result", url);
resultUrl.searchParams.set("token", url.searchParams.get("token"));
const response = await fetch(resultUrl, { method: "POST",
  headers: { "content-type": "application/json" }, body: process.argv[2] });
if (!response.ok) throw Error("Fixture could not report its result");
setInterval(() => {}, 1000);
`;

function conformanceBrowser({ cases, omitResultFor, language = "python" }) {
  const resources = { liveTensorHandles: 0, liveTensorValues: 0, liveAllocationBytes: 0, liveRequestLeases: 0 };
  return {
    name: "fixture",
    argumentsFor(_profile, address) {
      const parameters = new URL(address).searchParams;
      const id = parameters.get("comparison");
      const maskGradient = parameters.get("maskGradient");
      const grid = parameters.get("grid") === "true";
      const fixed = id === "fixed" || (language === "javascript" && maskGradient === null);
      const result = {
        ok: true, language, device: "webgpu", dtype: "float16", grid,
        booleanMask: fixed, integerArgmax: fixed, indexSelection: fixed,
        pyodide: "314.0.6", worker: true, jspiAvailable: false,
        cases: fixed ? cases : null,
        maskGradient: maskGradient === omitResultFor ? undefined : maskGradient ?? undefined,
        comparison: id === null || id === omitResultFor ? undefined : { id, checks: expectedComparisonChecks.get(id) },
        beforeClose: { kernelCalls: 0, webgpu: { adapter: { isFallbackAdapter: false }, kernelCalls: 1,
          limits: { maxComputeWorkgroupsPerDimension: grid ? 17 : 65535 }, peakOwnedBufferBytes: 128 } },
        final: { ...resources, webgpu: { ownedBufferBytes: 0, pendingSubmissions: 0, unknownCompletionBytes: 0 } },
      };
      return ["--input-type=module", "--eval", reportFixtureResult, "--", address, JSON.stringify(result)];
    },
  };
}

test("the compact oracle admits another format and rejects invalid data before browser startup", () => {
  const profile = { dtype: "bfloat16", fractionBits: 7 };
  const oracle = {
    construction: { inputs: [1, "-0"], words: [0x3f80, 0x8000] },
    pointwise: { left: [0x3f80], right: [0x4000], add: [0x4040], mul: [0x4000], mulThenAdd: [0x4040] },
  };
  assert.equal(validateCompactFloatOracle(profile, oracle), oracle);
  for (const fractionBits of [6, 12]) {
    assert.throws(() => validateCompactFloatOracle({ ...profile, fractionBits }, oracle), /7–11 fraction bits/);
  }
  for (const invalid of ["Infinity", -0]) {
    assert.throws(() => validateCompactFloatOracle(profile, {
      ...oracle, construction: { ...oracle.construction, inputs: [1, invalid] },
    }), /explicit nonfinite or signed-zero tokens/);
  }
  assert.throws(() => validateCompactFloatOracle(profile, {
    ...oracle, pointwise: { ...oracle.pointwise, mulThenAdd: [] },
  }), /16-bit words/);
  assert.throws(() => validateCompactFloatOracle(profile, {
    ...oracle, pointwise: { ...oracle.pointwise, left: [0x10000] },
  }), /16-bit words/);
});

test("managed WebGPU comparison batches preserve every reference row in order", async () => {
  const oracle = JSON.parse(await readFile(new URL("../../fixtures/promotion-gt-oracle.json", import.meta.url), "utf8"));
  const batches = planPythonComparisonBatches(oracle);
  const selected = batches.map(({ id, checks }) => {
    const batch = selectPythonComparisonBatch(oracle, id);
    assert.equal(batch.checks, checks);
    return batch.rows;
  });
  assert.equal(new Set(batches.map(({ id }) => id)).size, batches.length);
  assert.deepEqual(batches.map(({ checks }) => checks), [128, 88, 128, 128, 128, 36]);
  for (const family of ["pairs", "scalars", "integer_rounding"]) {
    assert.deepEqual(selected.flatMap(rows => rows[family]), oracle[family]);
  }
  assert.throws(() => selectPythonComparisonBatch(oracle, "pairs:1"), /Unknown Python comparison batch/);
  assert.throws(() => planPythonComparisonBatches({ ...oracle, scalars: [] }), /Missing comparison rows for scalars/);
});

test("the WebGPU driver requires compact gradients and all comparisons in both dispatch modes", async () => {
  const { sums, matrices } = compactArithmeticCases("float16");
  const cases = { construction: 992, pointwise: 8976, broadcasts: 10, oddDense: 2, channelCompositions: 1,
    totalSums: sums.length, matrixProducts: matrices.length };
  const options = { executable: process.execPath, language: "python", device: "webgpu",
    booleanMask: true, integerArgmax: true, indexSelection: true, reportNote() {} };
  const results = await runDTypeConformance({ ...options, browser: conformanceBrowser({ cases }) });
  const [{ id: fixed, checks: fixedChecks }, ...comparisons] = [...expectedComparisonChecks].map(([id, checks]) => ({ id, checks }));
  assert.deepEqual(results.map(({ grid, comparison, maskGradient }) => [grid, comparison, maskGradient]),
    [false, true].flatMap(grid => [
      [grid, { id: fixed, checks: fixedChecks }, undefined],
      [grid, undefined, "float16"],
      [grid, undefined, "bfloat16"],
      ...comparisons.map(comparison => [grid, comparison, undefined]),
    ]));
  for (const omitted of ["float16", "pairs:0"]) {
    await assert.rejects(runDTypeConformance({ ...options, browser: conformanceBrowser({ cases, omitResultFor: omitted }) }),
      /failed during application-result/);
  }
});

test("direct WebGPU requires both compact mask gradients and the unrestricted long case", async () => {
  const { sums, matrices } = compactArithmeticCases("float16");
  const cases = { construction: 992, pointwise: 8976, broadcasts: 10, oddDense: 2, channelCompositions: 1,
    totalSums: sums.length, matrixProducts: matrices.length };
  const options = { executable: process.execPath, language: "javascript", device: "webgpu",
    booleanMask: true, integerArgmax: true, indexSelection: true, reportNote() {} };
  const results = await runDTypeConformance({ ...options, browser: conformanceBrowser({ cases, language: "javascript" }) });
  assert.deepEqual(results.map(({ grid, maskGradient }) => [grid, maskGradient]), [
    [false, undefined], [false, "float16"], [false, "bfloat16"], [false, "float16-long"],
    [true, undefined], [true, "float16"], [true, "bfloat16"],
  ]);
});

test("the conformance server substitutes only the registered oracle fixture paths", async t => {
  const distributionDirectory = await mkdtemp(join(tmpdir(), "tabgrad-conformance-test-"));
  t.after(() => rm(distributionDirectory, { recursive: true, force: true }));
  const compact = Buffer.from('{"construction":"active corpus"}');
  const promotion = await readFile(new URL("../../fixtures/promotion-gt-oracle.json", import.meta.url));
  const server = await startDTypeConformanceServer(compact, { distributionDirectory, reads: [] });
  t.after(() => server.close());

  for (const [asset, expected] of [["compact-float-oracle.json", compact], ["promotion-gt-oracle.json", promotion]]) {
    const response = await fetch(`${server.origin}/helpers/${asset}`);
    assert.equal(response.status, 200);
    assert.deepEqual(Buffer.from(await response.arrayBuffer()), expected);
    const unknown = await fetch(`${server.origin}/unknown/helpers/${asset}`);
    assert.equal(unknown.status, 404);
  }
});
