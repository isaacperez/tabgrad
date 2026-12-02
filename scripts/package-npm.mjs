import { existsSync } from "node:fs";
import { win32 } from "node:path";
import { PackageArtifactError } from "./package-artifact.mjs";

/** Select an installer invocation while leaving process limits and environment to its caller. */
export function packageNpmInvocation(args, {
  platform = process.platform, node = process.execPath,
  env = process.env,
  fileExists = existsSync,
} = {}) {
  if (platform !== "win32") return { command: "npm", args };

  const { npm_execpath: launcherEntry, APPDATA: appData } = env;
  const entry = ["node_modules", "npm", "bin", "npm-cli.js"];
  const bundled = win32.join(win32.dirname(node), ...entry);
  const user = appData && win32.isAbsolute(appData) && win32.parse(appData).root.length > 1
    ? win32.join(appData, "npm", ...entry)
    : undefined;
  // npm.cmd/npm.ps1 may delegate to the stock user-prefix installation.
  // The launcher hint can choose an installed location, not supply a script path.
  const selected = launcherEntry === undefined
    ? (user !== undefined && fileExists(user) ? user : bundled)
    : [bundled, user].find(candidate =>
        candidate?.toLowerCase() === win32.normalize(launcherEntry).toLowerCase());
  if (selected === undefined) {
    throw new PackageArtifactError("NPM_CLIENT_PATH", "Run the package tools with npm from the prepared Windows Node installation or its default user prefix.");
  }
  return { command: node, args: [selected, ...args] };
}
