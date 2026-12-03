/** Controlled external effects around the actual human child implementation. */
import assert from "node:assert/strict";
import fs, { appendFile, readFile, writeFile } from "node:fs/promises";
import { syncBuiltinESMExports } from "node:module";
import { join } from "node:path";
import { runHumanClient } from "../../scripts/publication-human.mjs";
import { identifyPublicationClient, runPublicationProcess } from "../../scripts/publication-client.mjs";
import { fileURLToPath } from "node:url";
import { inspectBootstrapNamespace, prepareNpmRole, publishNpmArchive } from "../../scripts/publication-npm.mjs";
import { npmCallReceipt } from "../../scripts/publication-effects.mjs";

const root = process.cwd();
const config = JSON.parse(await readFile(join(root, "fixture.json")));
const plan = JSON.parse(await readFile(join(root, "input/plan.json")));
const admission = JSON.parse(await readFile(join(root, "admission/admission.json")));
const trace = name => appendFile(join(root, "trace.txt"), `${name}\n`);
const result = () => ({ status: 0, signal: null, dispatched: true, stdout: null, stderr: null, outputMode: "inherited-terminal" });
const send = process.send.bind(process);
process.send = (message, callback) => {
  if (message.kind === "ready" && config.mode === "wrong-session") message = { ...message, session: "0".repeat(64) };
  const sent = send(message, callback);
  if (message.kind === "ready" && config.mode === "duplicate-ready") send(message, () => {});
  if (message.kind === "ready" && config.mode === "disconnect") process.disconnect();
  return sent;
};

function modelOwnedDirectoryMode(directory) {
  const lstat = fs.lstat;
  fs.lstat = async (path, ...options) => {
    const stats = await lstat(path, ...options);
    if (path === directory && options.length === 0 && stats.isDirectory() && !stats.isSymbolicLink()) {
      stats.mode = (stats.mode & ~0o777) | 0o700;
    }
    return stats;
  };
  syncBuiltinESMExports();
  return () => {
    fs.lstat = lstat;
    syncBuiltinESMExports();
  };
}

process.once("message", async message => {
  let restoreLstat;
  try {
    assert.equal(process.env.GH_TOKEN, undefined); assert.equal(process.env.GITHUB_TOKEN, undefined);
    assert.equal(process.env.ACTIONS_ID_TOKEN_REQUEST_TOKEN, undefined); assert.equal(process.env.NODE_OPTIONS, undefined);
    await trace("closed-environment");
    if (config.mode === "early-receipt") {
      const receipt = npmCallReceipt(plan, admission.handoff, { manifestSha256: plan.publisher.clientSha256 }, result(),
        undefined, "human-terminal-exit");
      receipt.status = "passed"; receipt.cleanup = "completed";
      send({ kind: "receipt", session: message.session, receipt }); process.disconnect(); return;
    }
    // This fake-only child exercises the downstream POSIX publication flow.
    // Preserve the actual Windows mode in the refusal control and terminal tests.
    if (process.platform === "win32" && typeof message?.directory === "string" &&
        !config.useHostDirectoryMode && !config.actual && !config.terminal && !config.webTerminal) {
      restoreLstat = modelOwnedDirectoryMode(message.directory);
    }
    await runHumanClient(message, {
      identifyClient: async (...args) => {
        await trace("identify");
        if (config.mode === "changed-client") {
          const changed = await readFile(join(root, "client-changed"), "utf8").catch(error => {
            if (error.code !== "ENOENT") throw error; return "";
          });
          if (changed) throw Object.assign(new Error("synthetic client changed while waiting"), { code: "PUBLICATION_CLIENT_CHANGED" });
        }
        return config.actual || config.terminal || config.webTerminal ? identifyPublicationClient(...args) : { manifestSha256: plan.publisher.clientSha256 };
      },
      prepareRole: options => prepareNpmRole({ ...options, registry: config.registry ?? "http://127.0.0.1:9/",
        authentication: { kind: "fixture" } }),
      inspectNamespace: async options => {
        await trace("namespace-start");
        if (config.mode === "hang") await new Promise(() => {});
        const value = config.actual ? await inspectBootstrapNamespace(options) : { status: "passed" };
        await trace("namespace-complete"); return value;
      },
      publish: async options => {
        assert.equal(options.signal.aborted, false);
        await trace("publish");
        if (config.captureBudget) await writeFile(join(root, "budget.json"), JSON.stringify({ timeoutMs: options.timeoutMs }));
        if (config.mode === "output-lost") throw Object.assign(new Error("synthetic response lost"),
          { code: "SYNTHETIC_RESPONSE_LOST", dispatched: true });
        if (config.terminal) return runPublicationProcess(options.client.executable,
          [fileURLToPath(new URL("./publication-terminal-npm.mjs", import.meta.url)), config.clientDirectory, join(root, "terminal-result.json")],
          { directory: options.role.directory, environment: options.role.environment, timeoutMs: options.timeoutMs,
            maxOutputBytes: 1024 * 1024, signal: options.signal, interactive: true });
        if (config.webTerminal) {
          const arguments_ = [...options.role.arguments];
          const observed = await publishNpmArchive({ ...options,
            client: { ...options.client, npmEntry: fileURLToPath(new URL("./publication-terminal-npm.mjs", import.meta.url)) },
            role: { ...options.role, authentication: "human", environment: { ...options.role.environment,
              TABGRAD_TEST_CLIENT: config.clientDirectory, TABGRAD_TEST_REPORT: join(root, "terminal-result.json") } } });
          assert.deepEqual(options.role.arguments, arguments_);
          return observed;
        }
        return result();
      },
    });
  } catch (error) {
    process.exitCode = 1;
    try {
      if (config.useHostDirectoryMode && error?.code === "PUBLICATION_HUMAN_DIRECTORY") {
        await trace("directory-mode-rejected");
      }
    } finally { if (process.connected) process.disconnect(); }
  } finally { restoreLstat?.(); }
});
