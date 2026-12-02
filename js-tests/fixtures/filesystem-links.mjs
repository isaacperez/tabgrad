import { symlink } from "node:fs/promises";

export const directoryAliasType = process.platform === "win32" ? "junction" : "dir";

export async function createFixtureLink(context, target, link, type) {
  try {
    await symlink(target, link, type);
    return true;
  } catch (error) {
    if (process.platform !== "win32" || error.code !== "EPERM") throw error;
    context.skip(`Windows denied creation of the ${type} link fixture`);
    return false;
  }
}
