import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import { createTestRuntimeSession, getTestRuntimeOwnership, getTestTensorVersion } from "../../../../dist/testing.js";
import { RuntimeFixtureServer } from "../../../fixtures/runtime-fixture-server.mjs";
import { checkCompactGradients } from "../../../browser/helpers/compact-gradient-cases.mjs";

const server = new RuntimeFixtureServer(fileURLToPath(new URL("../../../../dist", import.meta.url)));
let url;
before(async () => { url = await server.start(); });
after(async () => { await server.close(); });
for (const forceVariant of ["scalar", "simd128"]) {
  test(`compact gradient reception and persistent state (${forceVariant})`, async () => {
    const session = createTestRuntimeSession({ manifestUrl: new URL("manifest.json", url), forceVariant });
    try { assert.equal(await checkCompactGradients(session, "cpu", getTestTensorVersion), 2); }
    finally { await session.close(); }
    assert.ok(Object.values(getTestRuntimeOwnership(session)).every(value => value === 0));
  });
}
