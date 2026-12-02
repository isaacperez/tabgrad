import { access, mkdir, writeFile } from "node:fs/promises";
import { delimiter, dirname, join, resolve } from "node:path";
import { packageNpmInvocation } from "../../scripts/package-npm.mjs";

/** Resolve the real command before installing any test-owned replacement. */
export async function preparedPackageNpm() {
  const invocation = packageNpmInvocation([]);
  if (process.platform === "win32") return invocation;
  for (const directory of process.env.PATH.split(delimiter)) {
    const command = resolve(directory, invocation.command);
    try { await access(command); return { ...invocation, command }; } catch { /* Next prepared path. */ }
  }
  throw new Error("Prepared npm is unavailable.");
}

/** Install a disposable child that the ordinary package launcher will select. */
export async function packageNpmFixture(directory, source) {
  if (process.platform === "win32") {
    const entry = join(directory, "npm", "node_modules", "npm", "bin", "npm-cli.js");
    await mkdir(dirname(entry), { recursive: true });
    await writeFile(entry, source);
    return { APPDATA: directory, npm_execpath: entry };
  }
  await mkdir(directory);
  await writeFile(join(directory, "npm"), source, { mode: 0o755 });
  return { PATH: `${directory}${delimiter}${process.env.PATH}` };
}
