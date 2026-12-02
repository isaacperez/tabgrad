import assert from "node:assert/strict";
import { test } from "node:test";
import { packageNpmInvocation } from "../../../scripts/package-npm.mjs";

const windows = {
  platform: "win32",
  node: String.raw`C:\Program Files\nodejs\node.exe`,
  appData: String.raw`C:\Domain Users\Developer\AppData\Roaming`,
};
const bundledEntry = String.raw`C:\Program Files\nodejs\node_modules\npm\bin\npm-cli.js`;
const userEntry = String.raw`C:\Domain Users\Developer\AppData\Roaming\npm\node_modules\npm\bin\npm-cli.js`;

test("Windows package commands invoke the prepared npm entry through Node with literal arguments", () => {
  const args = ["install", String.raw`C:\Build & Review (100%)\a b.tgz`, "--offline"];
  for (const [launcherEntry, selected] of [
    [undefined, bundledEntry],
    [bundledEntry, bundledEntry],
    [userEntry.replaceAll("\\", "/").toLowerCase(), userEntry],
  ]) {
    assert.deepEqual(packageNpmInvocation(args, { ...windows, launcherEntry }), {
      command: windows.node, args: [selected, ...args],
    });
  }
});

test("Windows package commands reject launcher hints outside the two prepared npm locations", () => {
  for (const launcherEntry of [
    String.raw`C:\Untrusted checkout\node_modules\npm\bin\npm-cli.js`,
    String.raw`C:\Program Files\nodejs\npm.cmd`,
    String.raw`C:node_modules\npm\bin\npm-cli.js`,
    String.raw`\npm\node_modules\npm\bin\npm-cli.js`,
  ]) {
    assert.throws(() => packageNpmInvocation(["--version"], { ...windows, launcherEntry }), {
      code: "NPM_CLIENT_PATH",
    });
  }
  assert.throws(() => packageNpmInvocation(["--version"], {
    ...windows, appData: String.raw`\elsewhere`, launcherEntry: String.raw`\elsewhere\npm\node_modules\npm\bin\npm-cli.js`,
  }), { code: "NPM_CLIENT_PATH" });
});

test("POSIX package commands keep the prepared PATH invocation with or without an npm launcher hint", () => {
  const args = ["pack", "--offline"];
  for (const launcherEntry of [undefined, "/path/to/npm/bin/npm-cli.js"]) {
    assert.deepEqual(packageNpmInvocation(args, { platform: "linux", launcherEntry }), { command: "npm", args });
  }
});
