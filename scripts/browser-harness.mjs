import { spawn, spawnSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { access, mkdtemp, readFile, rm } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, isAbsolute, join, normalize, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";
import {
  BrowserIngressDiagnostics,
  captureBrowserTimeoutSnapshot,
  maximumRecordedBrowserRequests as maxRecordedRequests,
} from "./browser-run-diagnostics.mjs";

const repositoryRoot = normalize(fileURLToPath(new URL("..", import.meta.url)));
const distributionRoot = join(repositoryRoot, "dist");
const browserTestRoot = join(repositoryRoot, "js-tests", "browser");
const pyodideRoot = join(repositoryRoot, "node_modules", "pyodide");
const pyodideAssets = new Set([
  "pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm",
  "pyodide-lock.json", "python_stdlib.zip",
]);

const maxStandardErrorCharacters = 16_384;
const reportedPhaseOrder = Object.freeze([
  "application-started",
  "assets-loaded",
  "runtime-started",
  "runtime-finished",
]);
const requiredAssetExtensions = new Set([".html", ".js", ".mjs", ".json", ".wasm", ".zip", ".py"]);

export const defaultNavigationTimeoutMilliseconds = 60_000;
export const defaultApplicationTimeoutMilliseconds = 30_000;

export const browserDefinitions = Object.freeze([
  {
    name: "Chrome",
    environmentVariable: "TABGRAD_CHROME",
    candidates: process.platform === "darwin"
      ? ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
      : ["/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/usr/bin/chromium"],
    argumentsFor(profile, url) {
      return [
        "--headless=new",
        ...(process.platform === "darwin" ? ["--use-mock-keychain"] : []),
        "--no-first-run",
        "--disable-background-networking",
        "--disable-extensions",
        "--disable-component-extensions-with-background-pages",
        `--user-data-dir=${profile}`,
        url,
      ];
    },
  },
  {
    name: "Firefox",
    environmentVariable: "TABGRAD_FIREFOX",
    // Applying a pending update can hand off the process before the fixture runs.
    environment: { MOZ_DISABLE_UPDATE_PROCESSING: "1" },
    candidates: process.platform === "darwin"
      ? ["/Applications/Firefox.app/Contents/MacOS/firefox"]
      : ["/usr/bin/firefox"],
    argumentsFor(profile, url) {
      return ["--headless", "--no-remote", "--profile", profile, url];
    },
  },
]);

class ClassifiedBrowserFailure extends Error {
  constructor(kind, message, options = undefined) {
    super(message, options);
    this.name = "ClassifiedBrowserFailure";
    this.kind = kind;
    this.assetFailure = options?.assetFailure ?? null;
  }
}

export class BrowserRunError extends Error {
  constructor(message, diagnostics, options = undefined) {
    super(`${message}\nBrowser run diagnostics:\n${JSON.stringify(diagnostics, null, 2)}`, options);
    this.name = "BrowserRunError";
    this.diagnostics = diagnostics;
  }
}

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
}

function roundedElapsedMilliseconds(startedAt) {
  return Math.round(performance.now() - startedAt);
}

function isRequiredAsset(pathname) {
  return requiredAssetExtensions.has(extname(pathname));
}

function classifyFailure(error, fallbackKind) {
  if (error instanceof ClassifiedBrowserFailure) {
    return error;
  }
  const message = error instanceof Error ? error.message : String(error);
  return new ClassifiedBrowserFailure(fallbackKind, message, { cause: error });
}

function requestToken(requestUrl, activeToken, runs, allowActiveFallback) {
  const explicitToken = requestUrl.searchParams.get("token");
  if (explicitToken !== null) {
    return runs.has(explicitToken) ? explicitToken : undefined;
  }
  return allowActiveFallback ? activeToken : undefined;
}

function recordRequest(run, request, pathname, status) {
  if (run === undefined) {
    return;
  }
  if (run.requests.length >= maxRecordedRequests) {
    run.requestsTruncated = true;
    return;
  }
  run.requests.push({
    elapsedMilliseconds: roundedElapsedMilliseconds(run.startedAt),
    method: request.method,
    path: pathname,
    status,
  });
}

function markPhase(run, phase) {
  if (run === undefined) {
    return;
  }
  run.lastPhase = phase;
  run.phases.push({
    elapsedMilliseconds: roundedElapsedMilliseconds(run.startedAt),
    phase,
  });
}

function rejectRun(run, kind, message, options) {
  if (run === undefined) {
    return;
  }
  const failure = new ClassifiedBrowserFailure(kind, message, options);
  run.navigation.reject(failure);
  run.result.reject(failure);
}

function rejectRequiredAsset(run, status, source, resource, message) {
  if (run === undefined) return;
  const assetFailure = { status, source, resource, phase: run.lastPhase };
  rejectRun(run, "asset-loading", message, { assetFailure });
}

async function readRequestBody(request) {
  const chunks = [];
  for await (const chunk of request) {
    chunks.push(chunk);
  }
  return Buffer.concat(chunks).toString("utf8");
}

function contentTypeFor(path) {
  const extension = extname(path);
  if (extension === ".py") {
    return "text/plain; charset=utf-8";
  }
  if (extension === ".wasm") {
    return "application/wasm";
  }
  if (extension === ".zip") {
    return "application/octet-stream";
  }
  if (extension === ".json") {
    return "application/json";
  }
  if (extension === ".html") {
    return "text/html; charset=utf-8";
  }
  return "text/javascript; charset=utf-8";
}

export async function resolveBrowser(definition) {
  const configured = process.env[definition.environmentVariable];
  const candidates = configured === undefined ? definition.candidates : [configured];
  for (const candidate of candidates) {
    try {
      await access(candidate);
      return candidate;
    } catch {
      // Try the next documented candidate.
    }
  }
  throw new Error(
    `${definition.name} was not found. Set ${definition.environmentVariable} to its executable.`,
  );
}

export function selectBrowserDefinitions(requestedBrowser, definitions = browserDefinitions) {
  if (requestedBrowser === undefined || requestedBrowser === "") {
    return definitions;
  }
  const selected = definitions.filter(
    (definition) => definition.name.toLowerCase() === requestedBrowser.toLowerCase(),
  );
  if (selected.length !== 1) {
    const supported = definitions.map((definition) => definition.name).join(", ");
    throw new Error(
      `Unsupported TABGRAD_BROWSER value ${JSON.stringify(requestedBrowser)}. `
      + `Choose one of: ${supported}.`,
    );
  }
  return selected;
}

export function browserVersion(executable) {
  const result = spawnSync(executable, ["--version"], { encoding: "utf8" });
  if (result.error) {
    throw result.error;
  }
  if (result.status !== 0) {
    throw new Error(`Could not read browser version from ${executable}.`);
  }
  return `${result.stdout}${result.stderr}`.trim();
}

/**
 * Apply the registered server's control, asset and diagnostic request policy.
 *
 * The facade owns registration/cancellation/close and mutates this per-server
 * context's active token. Resolve the request's interval before asynchronous
 * body/file work so later registrations cannot become its admission owner.
 * Diagnostics remain passive; only the existing control and asset rules settle
 * navigation/results. Repository fixture and Pyodide roots are module-owned.
 */
async function handleBrowserRequest(request, response, requestPolicy) {
  const { runs, activeToken, allowedPages, allowedAssets, knownResources, isolationHeaders,
    distributionDirectory, readAsset, assetHeaders } = requestPolicy;
  const requestUrl = new URL(request.url, "http://localhost");
  const pathname = requestUrl.pathname;
  const observedRun = runs.get(activeToken);
  const ingress = observedRun?.ingress;
  const observation = ingress?.begin(request.method, pathname, response);
  const isControlRequest = pathname === "/__phase" || pathname === "/__result";
  const token = requestToken(requestUrl, activeToken, runs, !isControlRequest);
  const run = token === undefined ? undefined : runs.get(token);
  const association = requestUrl.searchParams.has("token")
    ? run === observedRun ? "matching-token" : "unmatched-token"
    : isControlRequest ? "missing-control-token" : "active-fallback";
  ingress?.associate(observation, association);

  if (pathname === "/__phase" && request.method === "POST") {
    if (run === undefined) {
      ingress?.progress(observation, "control-rejected");
      response.writeHead(404).end();
      return;
    }
    try {
      ingress?.progress(observation, "reading-body");
      const phase = JSON.parse(await readRequestBody(request)).phase;
      const previousIndex = reportedPhaseOrder.indexOf(run.lastPhase);
      const nextIndex = reportedPhaseOrder.indexOf(phase);
      if (nextIndex < 0 || nextIndex <= previousIndex) {
        throw new Error(`Invalid browser lifecycle phase ${JSON.stringify(phase)}.`);
      }
      markPhase(run, phase);
      ingress?.progress(observation, "control-accepted");
      recordRequest(run, request, pathname, 204);
      response.writeHead(204, isolationHeaders).end();
    } catch (error) {
      ingress?.progress(observation, "control-invalid");
      recordRequest(run, request, pathname, 400);
      rejectRun(
        run,
        "phase-reporting",
        error instanceof Error ? error.message : String(error),
      );
      response.writeHead(400, isolationHeaders).end();
    }
    return;
  }

  if (pathname === "/__result" && request.method === "POST") {
    if (run === undefined) {
      ingress?.progress(observation, "control-rejected");
      response.writeHead(404).end();
      return;
    }
    try {
      ingress?.progress(observation, "reading-body");
      const result = JSON.parse(await readRequestBody(request));
      markPhase(run, "result-received");
      ingress?.progress(observation, "control-accepted");
      recordRequest(run, request, pathname, 204);
      run.result.resolve(result);
      response.writeHead(204, isolationHeaders).end();
    } catch (error) {
      ingress?.progress(observation, "control-invalid");
      recordRequest(run, request, pathname, 400);
      rejectRun(
        run,
        "result-reporting",
        error instanceof Error ? error.message : String(error),
      );
      response.writeHead(400, isolationHeaders).end();
    }
    return;
  }

  const requestedPage = pathname.replace(/^\/+/, "");
  const isPage = allowedPages.has(requestedPage);
  const isFixtureAsset = allowedAssets.has(requestedPage);
  const isPyodide = pathname.startsWith("/pyodide/");
  const assetSource = isPage ? "page" : isFixtureAsset ? "fixture" : isPyodide ? "pyodide" : "distribution";
  const resource = knownResources.has(pathname) ? pathname : null;
  const sourceRoot = isPage || isFixtureAsset ? browserTestRoot : isPyodide ? pyodideRoot : distributionDirectory;
  const relativePath = isPyodide ? pathname.slice("/pyodide/".length) : requestedPage;
  if (isPyodide && !pyodideAssets.has(relativePath)) {
    ingress?.progress(observation, "asset-rejected");
    recordRequest(run, request, pathname, 404);
    rejectRequiredAsset(run, 404, assetSource, resource, `Unregistered Pyodide asset ${pathname}.`);
    response.writeHead(404).end();
    return;
  }
  const path = normalize(join(sourceRoot, relativePath));
  const pathFromRoot = relative(sourceRoot, path);
  if (
    pathFromRoot === ".."
    || pathFromRoot.startsWith(`..${sep}`)
    || isAbsolute(pathFromRoot)
  ) {
    ingress?.progress(observation, "asset-rejected");
    recordRequest(run, request, pathname, 403);
    rejectRequiredAsset(run, 403, assetSource, resource, `Browser request for ${pathname} was forbidden.`);
    response.writeHead(403).end();
    return;
  }

  try {
    ingress?.progress(observation, "reading-file");
    const body = await readAsset(path);
    ingress?.progress(observation, "file-served");
    recordRequest(run, request, pathname, 200);
    if (isPage && run !== undefined) {
      if (requestedPage !== run.page) {
        rejectRun(run, "navigation", `Browser requested unexpected page ${requestedPage}.`);
      } else {
        markPhase(run, "page-requested");
        run.navigation.resolve();
      }
    }
    response.writeHead(200, {
      "cache-control": "no-store",
      "content-type": contentTypeFor(path),
      ...assetHeaders(pathname, body),
      ...isolationHeaders,
    }).end(body);
  } catch {
    ingress?.progress(observation, "file-failed");
    recordRequest(run, request, pathname, 404);
    if (isPage || isRequiredAsset(pathname)) {
      rejectRequiredAsset(run, 404, assetSource, resource, `Required browser asset ${pathname} returned 404.`);
    }
    response.writeHead(404).end();
  }
}

export async function startBrowserServer(
  pageNames,
  { crossOriginIsolation = false, assets = [], distributionDirectory = distributionRoot, readAsset = readFile,
    assetHeaders = () => ({}) } = {},
) {
  const runs = new Map();
  const allowedPages = new Set(pageNames);
  const allowedAssets = new Set(assets);
  const knownResources = new Set([
    "/__phase", "/__result",
    ...[...allowedPages].map(page => `/${page}`), ...[...allowedAssets].map(asset => `/${asset}`),
    ...[...pyodideAssets].map(asset => `/pyodide/${asset}`),
  ]);
  const isolationHeaders = crossOriginIsolation
    ? {
        "cross-origin-embedder-policy": "require-corp",
        "cross-origin-opener-policy": "same-origin",
        "cross-origin-resource-policy": "same-origin",
      }
    : {};
  const requestPolicy = {
    runs, activeToken: undefined, allowedPages, allowedAssets, knownResources,
    isolationHeaders, distributionDirectory, readAsset, assetHeaders,
  };
  const server = createServer((request, response) =>
    handleBrowserRequest(request, response, requestPolicy));
  await new Promise((resolve, reject) => {
    const handleError = (error) => reject(error);
    server.once("error", handleError);
    server.listen(0, "127.0.0.1", () => {
      server.off("error", handleError);
      resolve();
    });
  });
  const address = server.address();
  return {
    origin: `http://127.0.0.1:${address.port}`,
    register(token, page) {
      if (requestPolicy.activeToken !== undefined) {
        throw new Error("The browser harness supports one active browser run at a time.");
      }
      const run = {
        lastPhase: "browser-process-requested",
        navigation: createDeferred(),
        page,
        phases: [{ elapsedMilliseconds: 0, phase: "browser-process-requested" }],
        requests: [],
        requestsTruncated: false,
        result: createDeferred(),
        startedAt: performance.now(),
      };
      run.ingress = new BrowserIngressDiagnostics(knownResources, run.startedAt);
      runs.set(token, run);
      requestPolicy.activeToken = token;
      return {
        navigation: run.navigation.promise,
        result: run.result.promise,
        markBrowserLaunched() {
          markPhase(run, "browser-launched");
        },
        snapshot() {
          return {
            elapsedMilliseconds: roundedElapsedMilliseconds(run.startedAt),
            lastPhase: run.lastPhase,
            phases: [...run.phases],
            requests: [...run.requests],
            requestsTruncated: run.requestsTruncated,
            ...run.ingress.snapshot(),
          };
        },
        cancel(reason = new Error("Browser run ended before receiving a result.")) {
          if (runs.get(token) !== run) {
            return;
          }
          runs.delete(token);
          run.ingress.close();
          requestPolicy.activeToken = undefined;
          run.navigation.reject(reason);
          run.result.reject(reason);
        },
      };
    },
    async close() {
      for (const [token, run] of runs) {
        run.ingress.close();
        const error = new Error("Browser server closed before receiving a result.");
        run.navigation.reject(error);
        run.result.reject(error);
        runs.delete(token);
      }
      requestPolicy.activeToken = undefined;
      await new Promise((resolve, reject) => {
        server.close((error) => error ? reject(error) : resolve());
      });
    },
  };
}

async function withTimeout(promise, milliseconds, description, kind) {
  let timeout;
  try {
    return await Promise.race([
      promise,
      new Promise((_, reject) => {
        timeout = setTimeout(
          () => reject(
            new ClassifiedBrowserFailure(
              kind,
              `${description} timed out after ${milliseconds} ms.`,
            ),
          ),
          milliseconds,
        );
      }),
    ]);
  } finally {
    clearTimeout(timeout);
  }
}

async function waitForBrowserExit(exited, milliseconds) {
  let timeout;
  try {
    return await Promise.race([
      exited.then(() => true),
      new Promise((resolve) => { timeout = setTimeout(() => resolve(false), milliseconds); }),
    ]);
  } finally { clearTimeout(timeout); }
}

/** Join the launched process, not its descendants or inherited stdio writers. */
export async function terminateBrowser(child) {
  if (child.pid === undefined || child.exitCode !== null || child.signalCode !== null) {
    return;
  }
  const exited = createDeferred();
  child.once("exit", exited.resolve);
  try {
    child.kill("SIGTERM");
    if (await waitForBrowserExit(exited.promise, 2_000)) return;
    child.kill("SIGKILL");
    await withTimeout(exited.promise, 2_000, "Browser process exit after SIGKILL", "browser-termination");
  } finally { child.removeListener("exit", exited.resolve); }
}

function failureDiagnostics({
  browser,
  executable,
  failure,
  page,
  processState,
  registration,
  standardError,
  standardErrorTruncated,
  standardErrorClosedEarly,
  version,
  cleanupFailure,
  diagnosticClosureFailure,
  processExitFailure,
  terminationFailure,
  timeoutSnapshot,
}) {
  return {
    assetFailure: failure.assetFailure,
    browser: browser.name,
    browserVersion: version,
    cleanupFailure,
    diagnosticClosureFailure,
    executable,
    failureKind: failure.kind,
    page,
    process: {
      error: processState.error,
      exitCode: processState.exitCode,
      signal: processState.signal,
    },
    processExitFailure,
    standardError,
    standardErrorTruncated,
    standardErrorClosedEarly,
    terminationFailure,
    timeoutSnapshot,
    ...registration.snapshot(),
  };
}

function cleanupErrorMessage(error) {
  if (error === undefined) return null;
  return error instanceof Error ? error.message : String(error);
}

function redactBrowserOutput(output, url, token, captureIncomplete) {
  const redactedUrl = `${url.origin}${url.pathname}?[redacted-query]`;
  const escapedPath = `${url.origin}${url.pathname}`.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  // Capture can end inside a URL or bare token; full-string replacement is insufficient.
  const redacted = output.replace(new RegExp(`${escapedPath}\\?[^\\s"'<>]*`, "g"), redactedUrl)
    .replaceAll(token, "[redacted-token]");
  if (captureIncomplete) {
    // Conservatively omit a cut suffix matching any prefix of this run's token.
    for (let length = Math.min(token.length - 1, redacted.length); length > 0; length -= 1) {
      if (redacted.endsWith(token.slice(0, length))) {
        const marker = "[redacted-token-prefix]";
        return redacted.slice(0, Math.min(redacted.length - length, maxStandardErrorCharacters - marker.length))
          + marker;
      }
    }
  }
  return redacted.slice(0, maxStandardErrorCharacters);
}

export async function removeBrowserProfile(profile, removeDirectory = rm) {
  await removeDirectory(profile, {
    force: true,
    maxRetries: 5,
    recursive: true,
    retryDelay: 100,
  });
}

export async function runBrowserPage({
  server,
  browser,
  executable,
  page,
  parameters = {},
  navigationTimeoutMilliseconds = defaultNavigationTimeoutMilliseconds,
  applicationTimeoutMilliseconds = defaultApplicationTimeoutMilliseconds,
  version = "unknown",
  validateResult,
  removeProfile = removeBrowserProfile,
  reportNote = (message) => process.stdout.write(message),
}) {
  const token = randomUUID();
  const profile = await mkdtemp(join(tmpdir(), "tabgrad-browser-profile-"));
  const url = new URL(page, `${server.origin}/`);
  url.searchParams.set("token", token);
  for (const [name, value] of Object.entries(parameters)) {
    url.searchParams.set(name, String(value));
  }
  const registration = server.register(token, page);
  registration.navigation.catch(() => {});
  registration.result.catch(() => {});

  const child = spawn(executable, browser.argumentsFor(profile, url.href), {
    env: { ...process.env, ...browser.environment },
    stdio: ["ignore", "ignore", "pipe"],
  });
  const processState = { error: null, exitCode: null, signal: null, spawnObserved: false };
  const prematureExit = new Promise((_, reject) => {
    child.once("spawn", () => {
      processState.spawnObserved = true;
      registration.markBrowserLaunched();
    });
    child.once("error", (error) => {
      processState.error = error.message;
      reject(new ClassifiedBrowserFailure("browser-process", error.message, { cause: error }));
    });
    child.once("exit", (code, signal) => {
      processState.exitCode = code;
      processState.signal = signal;
      reject(
        new ClassifiedBrowserFailure(
          "browser-process",
          `${browser.name} exited before reporting a result (code ${code}, signal ${signal}).`,
        ),
      );
    });
  });
  prematureExit.catch(() => {});

  let standardError = "";
  let standardErrorTruncated = false;
  let standardErrorError;
  const stderrClosed = createDeferred();
  const diagnosticFailure = createDeferred();
  diagnosticFailure.promise.catch(() => {});
  child.stderr.once("close", stderrClosed.resolve);
  child.stderr.setEncoding("utf8");
  child.stderr.on("error", (error) => {
    standardErrorError = error;
    diagnosticFailure.reject(new ClassifiedBrowserFailure(
      "browser-diagnostics", "Browser standard error could not be read.", { cause: error },
    ));
  });
  child.stderr.on("data", (chunk) => {
    const remaining = maxStandardErrorCharacters - standardError.length;
    if (remaining > 0) {
      standardError += chunk.slice(0, remaining);
    }
    if (chunk.length > remaining) {
      standardErrorTruncated = true;
    }
  });

  let result;
  let primaryFailure;
  try {
    await withTimeout(
      Promise.race([registration.navigation, prematureExit, diagnosticFailure.promise]),
      navigationTimeoutMilliseconds,
      `${browser.name} navigation to ${page}`,
      "navigation-timeout",
    );
    result = await withTimeout(
      Promise.race([registration.result, prematureExit, diagnosticFailure.promise]),
      applicationTimeoutMilliseconds,
      `${browser.name} application in ${page}`,
      "application-timeout",
    );
    if (validateResult !== undefined) {
      try {
        await validateResult(result);
      } catch (error) {
        throw new ClassifiedBrowserFailure(
          "application-result",
          error instanceof Error ? error.message : String(error),
          { cause: error },
        );
      }
    }
  } catch (error) {
    primaryFailure = classifyFailure(error, "browser-run");
  }

  const timeoutSnapshot = primaryFailure?.kind === "navigation-timeout" || primaryFailure?.kind === "application-timeout"
    ? await captureBrowserTimeoutSnapshot({ child, processState, registration, profile }) : undefined;
  registration.cancel();
  let processExitError;
  try {
    await terminateBrowser(child);
  } catch (error) {
    processExitError = error;
  }

  // EOF belongs to all writers, which may include installed-browser services.
  // Stop capture after the process join attempt and observe our receiver directly.
  const standardErrorClosedEarly = !child.stderr.readableEnded;
  child.stderr.destroy();
  let diagnosticClosureError;
  try {
    await withTimeout(
      stderrClosed.promise,
      2_000,
      `${browser.name} local diagnostic handle closure`,
      "browser-termination",
    );
  } catch (error) {
    diagnosticClosureError = error;
  } finally {
    child.stderr.removeListener("close", stderrClosed.resolve);
  }
  if (standardErrorError !== undefined) {
    primaryFailure ??= new ClassifiedBrowserFailure(
      "browser-diagnostics", "Browser standard error could not be read.", { cause: standardErrorError },
    );
  }
  let cleanupError;
  try {
    await removeProfile(profile);
  } catch (error) {
    cleanupError = error;
  }

  const processExitFailure = cleanupErrorMessage(processExitError);
  const diagnosticClosureFailure = cleanupErrorMessage(diagnosticClosureError);
  const terminationFailure = processExitFailure ?? diagnosticClosureFailure;
  const cleanupFailure = cleanupErrorMessage(cleanupError);
  if (primaryFailure !== undefined || terminationFailure !== null || cleanupFailure !== null) {
    const failure = primaryFailure ?? new ClassifiedBrowserFailure(
      cleanupFailure === null ? "browser-termination" : "profile-cleanup",
      cleanupFailure === null
        ? `Could not terminate ${browser.name}: ${terminationFailure}.`
        : `Could not remove the ${browser.name} browser profile: ${cleanupFailure}`,
    );
    const causes = [primaryFailure, processExitError, diagnosticClosureError, cleanupError]
      .filter((error) => error !== undefined);
    if (standardErrorError !== undefined && primaryFailure?.cause !== standardErrorError) {
      causes.push(standardErrorError);
    }
    const cause = causes.length > 1 ? new AggregateError(causes) : causes[0];
    const diagnostics = failureDiagnostics({
      browser,
      cleanupFailure,
      diagnosticClosureFailure,
      executable,
      failure,
      page,
      processExitFailure,
      processState,
      registration,
      standardError: redactBrowserOutput(standardError, url, token, standardErrorClosedEarly || standardErrorTruncated),
      standardErrorTruncated,
      standardErrorClosedEarly,
      terminationFailure,
      timeoutSnapshot,
      version,
    });
    throw new BrowserRunError(
      `${browser.name} ${page} failed during ${failure.kind}: ${failure.message}`,
      diagnostics,
      cause === undefined ? undefined : { cause },
    );
  }

  if (standardErrorClosedEarly) {
    reportNote(
      `NOTE ${browser.name} stderr capture ended without EOF; this does not establish descendant termination.\n`,
    );
  }

  return result;
}
