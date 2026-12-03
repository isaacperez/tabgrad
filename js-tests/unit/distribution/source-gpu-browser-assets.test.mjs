import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { startBrowserServer } from "../../../scripts/browser-harness.mjs";
import { functionalGradientOracleAsset, readSourceGpuBrowserAsset } from "../../../scripts/source-gpu-browser-assets.mjs";

test("the source GPU server serves only the exact functional-gradient oracle route", async t => {
  const distributionDirectory = await mkdtemp(join(tmpdir(), "tabgrad-source-gpu-assets-"));
  t.after(() => rm(distributionDirectory, { recursive: true, force: true }));
  const server = await startBrowserServer([], {
    assets: [functionalGradientOracleAsset], distributionDirectory, readAsset: readSourceGpuBrowserAsset,
  });
  t.after(() => server.close());

  const oracle = await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url));
  const response = await fetch(`${server.origin}/helpers/functional-gradient-oracle.json`);
  assert.equal(response.status, 200);
  assert.deepEqual(Buffer.from(await response.arrayBuffer()), oracle);
  const unknown = await fetch(`${server.origin}/unused/helpers/functional-gradient-oracle.json`);
  assert.equal(unknown.status, 404);
  await assert.rejects(readSourceGpuBrowserAsset(join(distributionDirectory, functionalGradientOracleAsset)),
    { code: "ENOENT" });
});
