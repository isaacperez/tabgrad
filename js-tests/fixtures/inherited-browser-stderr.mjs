// A finite test-owned writer models inherited stderr without launching an updater.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { access, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";

import { runBrowserPage, startBrowserServer } from "../../scripts/browser-harness.mjs";

const fixture = fileURLToPath(import.meta.url);
const [mode, ...arguments_] = process.argv.slice(2);

function processExists(pid) {
  try { process.kill(pid, 0); return true; }
  catch (error) {
    if (error.code === "ESRCH") return false;
    throw error;
  }
}

async function joinWriter(pid) {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (!processExists(pid)) return;
    await delay(20);
  }
  throw new Error("Test-owned stderr writer did not exit after its gate closed.");
}

async function waitForRelease(path) {
  for (;;) {
    try { await access(path); return; }
    catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
    await delay(20);
  }
}

async function runWriter(directory) {
  // The failsafe also bounds this writer if the runner itself crashes.
  const deadline = setTimeout(() => process.exit(2), 10_000);
  try {
    await writeFile(join(directory, "writer.pid"), String(process.pid), { flag: "wx" });
    await new Promise((resolve, reject) => {
      process.send({ ready: true }, error => error ? reject(error) : resolve());
    });
    await waitForRelease(join(directory, "release"));
  } finally { clearTimeout(deadline); }
}

async function runBrowser(directory, pageUrl, scenario) {
  const writer = spawn(process.execPath, [fixture, "writer", directory], {
    // On Windows an ordinary child is killed when its parent's job closes.
    // The test requires this writer to outlive the browser with stderr open.
    detached: process.platform === "win32",
    stdio: ["ignore", "ignore", 2, "ipc"],
  });
  await new Promise((resolve, reject) => {
    writer.once("message", resolve);
    writer.once("error", reject);
  });
  writer.disconnect();
  await new Promise((resolve) => process.stderr.write("inherited stderr fixture\n", resolve));
  await fetch(pageUrl);
  const url = new URL("/__result", pageUrl);
  url.searchParams.set("token", new URL(pageUrl).searchParams.get("token"));
  await fetch(url, {
    method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify({ ok: scenario === "success" }),
  });
  setInterval(() => {}, 1_000);
}

async function observeCapture(server, directory, scenario) {
  const notes = [];
  let profile;
  let outcome;
  try {
    const result = await runBrowserPage({
      server, executable: process.execPath, page: "runtime/runtime.html", version: process.version,
      browser: {
        name: "InheritedStderrBrowser",
        argumentsFor(profileDirectory, url) {
          profile = profileDirectory;
          return [fixture, "browser", directory, url,
            scenario === "captured-success" ? "success" : scenario];
        },
      },
      validateResult(result) { assert.equal(result.ok, true, "controlled application failure"); },
      reportNote: scenario === "captured-success" ? message => notes.push(message) : undefined,
    });
    outcome = { result, notes };
  } catch (error) {
    outcome = { failureKind: error.diagnostics?.failureKind, diagnostics: error.diagnostics };
  }
  const writerPid = Number(await readFile(join(directory, "writer.pid"), "utf8"));
  assert(Number.isInteger(writerPid) && writerPid > 0);
  outcome.writerStillAlive = processExists(writerPid);
  await writeFile(join(directory, "release"), "", { flag: "wx" });
  await joinWriter(writerPid);
  outcome.writerJoined = true;
  try { await access(profile); outcome.profileRemoved = false; }
  catch (error) {
    if (error.code !== "ENOENT") throw error;
    outcome.profileRemoved = true;
  }
  return outcome;
}

async function runHarness(scenario) {
  const directory = await mkdtemp(join(tmpdir(), "tabgrad-stderr-writer-"));
  let outcome;
  try {
    const server = await startBrowserServer(["runtime/runtime.html"]);
    try { outcome = await observeCapture(server, directory, scenario); }
    finally { await server.close(); }
  } finally { await rm(directory, { recursive: true, force: true }); }

  // Do not emit ephemeral paths or the gate/run tokens in fixture output.
  if (outcome.diagnostics !== undefined) {
    const { failureKind, process: processState, terminationFailure, standardErrorClosedEarly,
      standardError, standardErrorTruncated } = outcome.diagnostics;
    outcome.diagnostics = { failureKind, process: processState, terminationFailure,
      standardErrorClosedEarly, standardError, standardErrorTruncated };
  }
  process.stdout.write(`OUTCOME ${JSON.stringify(outcome)}\n`);
}

if (mode === "writer") await runWriter(...arguments_);
else if (mode === "browser") await runBrowser(...arguments_);
else if (mode === "harness") await runHarness(...arguments_);
else throw new Error("Unknown inherited-stderr fixture mode.");
