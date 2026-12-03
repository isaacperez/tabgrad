import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { browserDefinitions } from "../../scripts/browser-harness.mjs";

const fixturePath = fileURLToPath(import.meta.url);
const fixtureMode = process.env.TABGRAD_TEST_BROWSER_MODE;
const privateMarker = "tabgrad-private-fixture-marker";

function report(url, endpoint, data) {
  const target = new URL(endpoint, url);
  target.searchParams.set("token", url.searchParams.get("token"));
  return fetch(target, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(data),
  });
}

async function runFixture(address) {
  if (fixtureMode === "exit") {
    process.stderr.write(privateMarker);
    process.exitCode = 17;
    return;
  }
  const url = new URL(address);
  assert.equal((await fetch(url)).status, 200);
  const candidate = url.pathname === "/distribution/candidate.html";
  if (candidate && fixtureMode === "dtype") {
    const response = await report(url, "/__result", { ok: true, logs: [[11], [3, 4]],
      diagnostics: { liveTensorHandles: 0, liveRequestLeases: 0, liveAllocationBytes: 0, webgpu: null } });
    assert.equal(response.status, 204);
  } else {
    assert.equal((await report(url, "/__phase", { phase: "application-started" })).status, 204);
    const route = candidate ? `/vendor/tabgrad/${privateMarker}.mjs` : `/helpers/${privateMarker}.json`;
    const missing = new URL(route, url);
    missing.searchParams.set("private", privateMarker);
    process.stderr.write(privateMarker);
    await fetch(missing);
  }
  setInterval(() => {}, 1_000);
}

if (process.argv[2] === "--package-browser-child") {
  await runFixture(process.argv[3]);
} else {
  assert(["exit", "candidate", "dtype"].includes(fixtureMode), "Expected an explicit package fixture mode");
  const browser = browserDefinitions.find(({ name }) => name === "Chrome");
  process.env.TABGRAD_CHROME = process.execPath;
  browser.argumentsFor = (_profile, url) => [fixturePath, "--package-browser-child", url];
}
