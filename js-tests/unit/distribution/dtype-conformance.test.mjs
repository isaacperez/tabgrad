import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { startDTypeConformanceServer, validateCompactFloatOracle } from "../../../scripts/dtype-conformance.mjs";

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
