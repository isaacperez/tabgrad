import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { startBrowserServer } from "../../../scripts/browser-harness.mjs";
import { readSourceCpuBrowserAsset, sourceCpuVirtualAssets } from "../../../scripts/source-cpu-browser-assets.mjs";

test("the source CPU server substitutes only the two registered Python fixture paths", async t => {
  const distributionDirectory = await mkdtemp(join(tmpdir(), "tabgrad-source-cpu-assets-"));
  t.after(() => rm(distributionDirectory, { recursive: true, force: true }));
  const readme = await readFile(new URL("../../../README.md", import.meta.url), "utf8");
  const python = readme.split("## Python experience\n")[1]?.split("```python\n")[1]?.split("\n```")[0];
  assert.ok(python, "the README must contain the Python example");
  const oracle = await readFile(new URL("../../fixtures/python-tensor-oracle.json", import.meta.url));
  const server = await startBrowserServer([], {
    assets: sourceCpuVirtualAssets, distributionDirectory, readAsset: readSourceCpuBrowserAsset,
  });
  t.after(() => server.close());

  for (const [asset, expected] of [["readme-example.py", Buffer.from(python)], ["python-copy-oracle.json", oracle]]) {
    const response = await fetch(`${server.origin}/helpers/${asset}`);
    assert.equal(response.status, 200);
    assert.deepEqual(Buffer.from(await response.arrayBuffer()), expected);
    const unknown = await fetch(`${server.origin}/unknown/helpers/${asset}`);
    assert.equal(unknown.status, 404);
  }
});
