import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const readmeExample = "helpers/readme-example.py";
const pythonCopyOracle = "helpers/python-copy-oracle.json";
export const sourceCpuVirtualAssets = [readmeExample, pythonCopyOracle];

const browserRoot = new URL("../js-tests/browser/", import.meta.url);
const readmeExamplePath = fileURLToPath(new URL(readmeExample, browserRoot));
const pythonCopyOraclePath = fileURLToPath(new URL(pythonCopyOracle, browserRoot));

async function readReadmePythonExample() {
  const readme = await readFile(new URL("../README.md", import.meta.url), "utf8");
  const source = readme.match(/## Python experience\n[\s\S]*?```python\n([\s\S]*?)\n```/)?.[1];
  assert.ok(source, "README Python example is missing");
  return source;
}

export function readSourceCpuBrowserAsset(path, ...options) {
  if (path === readmeExamplePath) return readReadmePythonExample();
  return path === pythonCopyOraclePath
    ? readFile(new URL("../js-tests/fixtures/python-tensor-oracle.json", import.meta.url), ...options)
    : readFile(path, ...options);
}
