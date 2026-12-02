import childProcess from "node:child_process";
import { appendFileSync } from "node:fs";
import { syncBuiltinESMExports } from "node:module";

const recorderArguments = ["-c", "core.hooksPath=/dev/null", "-c", "gc.auto=0", "--git-dir"];
const failed = status => ({ status, signal: null, stdout: "", stderr: "" });

// Only the fixture's selected local recorder calls participate. Intended Git
// effects still execute as native subprocesses with the recorder's options.
export function observeRecorderGit({ executable, mode, log, rival }) {
  const spawn = childProcess.spawnSync;
  let pushAttempted = false;
  childProcess.spawnSync = (command, args, options) => {
    if (command !== executable || options?.env?.GIT_ALLOW_PROTOCOL !== "file"
        || !recorderArguments.every((argument, index) => args?.[index] === argument)) {
      return spawn(command, args, options);
    }

    const operation = args[recorderArguments.length + 1];
    appendFileSync(log, JSON.stringify({ args, input: options.input?.toString() ?? "" }) + "\n");
    const push = operation === "push";
    if (mode === "forbid") return failed(77);
    if (mode === "before" && push) return failed(88);
    if (mode === "object-fail" && operation === "mktree") return failed(88);
    if (mode === "readback" && operation === "ls-remote" && pushAttempted) return failed(89);
    if (mode === "race" && push) {
      const update = spawn("git", ["--git-dir", rival.location, "update-ref", rival.ref, rival.commit, rival.old],
        { env: options.env, timeout: options.timeout });
      if (update.error || update.status !== 0) return failed(91);
    }

    const result = spawn("git", args, options);
    if (push) {
      pushAttempted = true;
      if (mode === "cancel" && !result.error && result.status === 0) process.kill(process.pid, "SIGTERM");
      if (mode === "after" && !result.error) return { ...result, status: 88 };
    }
    return result;
  };
  syncBuiltinESMExports();
  return () => {
    childProcess.spawnSync = spawn;
    syncBuiltinESMExports();
  };
}
