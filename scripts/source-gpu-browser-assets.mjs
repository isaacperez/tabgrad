import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

export const functionalGradientOracleAsset = "helpers/functional-gradient-oracle.json";
const virtualOraclePath = fileURLToPath(new URL(`../js-tests/browser/${functionalGradientOracleAsset}`, import.meta.url));
const oracleSource = new URL("../js-tests/fixtures/python-tensor-oracle.json", import.meta.url);

export function readSourceGpuBrowserAsset(path) {
  return readFile(path === virtualOraclePath ? oracleSource : path);
}
