import assert from "node:assert/strict";
import { readFile, stat } from "node:fs/promises";
import { join, relative } from "node:path";
import { browserVersion, resolveBrowser, selectBrowserDefinitions, startBrowserServer, runBrowserPage } from "../../scripts/browser-harness.mjs";
import { websiteRoot, repositoryRoot, runtimeVersion, pyodideVersion, releaseInput, documentRoute } from "./config.mjs";
import { contentType, deliveryHeaders } from "./delivery.mjs";
import { writeChanged, sha256 } from "./files.mjs";
import { firstCodeBlock } from "./content.mjs";
import { outputFiles } from "./verify-output.mjs";
import { nativeAssets } from "./native-assets.mjs";
import { loadReleaseData } from "./release-data.mjs";
import { integrationGuides } from "./integration-files.mjs";

import { exampleSource } from "../src/playground/presets.ts";
import { inlineCodeParts } from "../src/playground/inline-code.ts";
const fixture = "website-smoke.html";
const distributionDirectory = join(websiteRoot, "dist");
const applicationTimeoutMilliseconds = 150_000;
const routesPerLayoutBatch = 128;
const layoutWidths = [320, 768, 1280];
const routes = (await outputFiles(distributionDirectory)).filter(file => file.endsWith(".html"))
  .map(file => "/" + file.replace(/(^|\/)index\.html$/, "$1")).sort();
assert.ok(routes.length > 0, "Build the website before checking its route inventory");
assert.equal(new Set(routes).size, routes.length, "the route inventory must be unique");

/** @param {string[]} batchRoutes */
function viewportPairs(batchRoutes) {
  return batchRoutes.flatMap(path => layoutWidths.map(width => ({ path, width })));
}

const layoutBatches = [];
const layoutManifests = new Map();
for (let offset = 0; offset < routes.length; offset += routesPerLayoutBatch) {
  const name = `website-layout-${layoutBatches.length + 1}`;
  const batchRoutes = routes.slice(offset, offset + routesPerLayoutBatch);
  layoutBatches.push({ page: `${name}.html`, routes: batchRoutes });
  layoutManifests.set(`/${name}.json`, Buffer.from(JSON.stringify({ routes: batchRoutes, widths: layoutWidths })));
}
const fixtureNames = [fixture, ...layoutBatches.map(batch => batch.page)];
const fixturePaths = new Set(fixtureNames.map(name => join(repositoryRoot, "js-tests", "browser", name)));
const requestedAssets = new Set();
const native = nativeAssets(process.env.TABGRAD_WEBSITE_NATIVE_ORIGIN, distributionDirectory);
const prepared = JSON.parse(await readFile(join(websiteRoot, ".generated/site-data.json"), "utf8"));
assert.equal(prepared.runtimeVersion, runtimeVersion, "Build the selected website before browser qualification");
const releaseData = await loadReleaseData(repositoryRoot, runtimeVersion, { release: releaseInput?.release,
  candidateRevision: prepared.sourceRevision, publication: process.env.TABGRAD_WEBSITE_MODE === "publish" });
const selectedSupport = releaseData.releases.find(release => release.version === runtimeVersion)?.support;
assert.ok(selectedSupport, 'the selected runtime has an admitted support record');
/** @param {string} description */
const visibleSupportText = description => inlineCodeParts(description).map(part => part.text).join("").replace(/\s+/g, " ").trim();
const supportExpectation = {
  version: runtimeVersion,
  capabilities: selectedSupport.capabilities.map(row => ({
    title: row.title, href: documentRoute(row.source, runtimeVersion), description: visibleSupportText(row.description),
  })),
  limits: selectedSupport.limits.map(row => ({ title: row.title, description: visibleSupportText(row.description) })),
};
const pythonHost = integrationGuides(releaseData.groups.find(group => group.version === runtimeVersion)).python;
const diagnosticsSection = pythonHost.split("## Read local runtime observations\n")[1]?.split("\n## ")[0];
assert.ok(diagnosticsSection, "the documented local diagnostics section exists");
const diagnosticsSource = `import { loadPyodide } from '/vendor/pyodide/${pyodideVersion}/pyodide.mjs';
import { attachPython } from '/vendor/tabgrad/${runtimeVersion}/python.js';
const interpreter = await loadPyodide({indexURL:'/vendor/pyodide/${pyodideVersion}/'});
const printed = [];
const console = {log: value => printed.push(value)};
try {
${firstCodeBlock(diagnosticsSection, "javascript")}
const after = binding.diagnostics();
let closed = false;
try { await binding.runPythonAsync('pass'); }
catch (error) { closed = error.code === 'CLOSED_PYTHON_BINDING'; }
postMessage({ok:true, peak:printed[0], after:after.highWaterAllocationBytes, closed});
} catch (error) { postMessage({ok:false, error:String(error)}); }
`;
// The fixture uses the same per-worker CSP and exact published assets as the app.
const diagnosticsPath = `/playground/executor-${sha256(diagnosticsSource)}.worker.js`;
/** Adapt only the registered fixture; all app requests read the built output.
 * @param {string} path @returns {Promise<Buffer>}
 */
async function readAsset(path) {
  if (fixturePaths.has(path)) return readFile(join(websiteRoot, "tests/browser.html"));
  const layoutManifest = layoutManifests.get("/" + relative(distributionDirectory, path).replaceAll("\\", "/"));
  if (layoutManifest) return layoutManifest;
  if (path === join(websiteRoot, "dist/__example_checks.mjs")) return readFile(join(websiteRoot, "tests/example-checks.mjs"));
  if (path === join(websiteRoot, "dist", diagnosticsPath.slice(1))) return Buffer.from(diagnosticsSource);
  if (path === join(websiteRoot, "dist/__diagnostics-worker.json")) return Buffer.from(JSON.stringify({url:diagnosticsPath}));
  if (path === join(websiteRoot, "dist/__release-support.json")) return Buffer.from(JSON.stringify(supportExpectation));
  if (path === join(websiteRoot, "dist/__examples.json")) {
    const catalog = JSON.parse(await readFile(join(websiteRoot, "src/playground/examples.json"), "utf8"));
    return Buffer.from(JSON.stringify(catalog.map((example) => ({ ...example, python: { ...example.python, code: exampleSource(example, "python", "cpu") }, javascript: { ...example.javascript, code: exampleSource(example, "javascript", "cpu") } }))));
  }
  if (path === join(websiteRoot, "dist/__blog-example.json")) {
    const post = await readFile(join(websiteRoot, "content/blog/introducing-tabgrad.md"), "utf8");
    const { posts } = JSON.parse(await readFile(join(websiteRoot, ".generated/site-data.json"), "utf8"));
    return Buffer.from(JSON.stringify({ python: firstCodeBlock(post, "python"), posts }));
  }
  if (path === join(websiteRoot, "dist/__requests.json")) return Buffer.from(JSON.stringify([...requestedAssets]));
  requestedAssets.add(relative(join(websiteRoot, "dist"), path));
  if (native.read) return native.read(path);
  return readFile((await stat(path)).isDirectory() ? join(path, "index.html") : path);
}
const server = await startBrowserServer(fixtureNames, {
  distributionDirectory, readAsset,
  assetHeaders(path, body) {
    // The fixture drives the app; app and worker retain the preview's real CSP.
    if (fixtureNames.includes(path.slice(1)) || path === "/__examples.json") return { "content-type": contentType(path) };
    if (native.read && !layoutManifests.has(path) && ![diagnosticsPath, "/__diagnostics-worker.json", "/__blog-example.json", "/__requests.json", "/__example_checks.mjs", "/__release-support.json"].includes(path)) return native.headers(path);
    const html = path.endsWith("/") || path.endsWith(".html");
    return { "content-type": contentType(html ? "index.html" : path), ...deliveryHeaders(path, html ? body.toString("utf8") : "") };
  },
});
try {
  if (process.argv.includes("--serve")) {
    for (const page of fixtureNames) console.log(`${server.origin}/${page}`);
    process.once("SIGINT", () => server.close());
    process.once("SIGTERM", () => server.close());
  } else {
    const reports = [];
    for (const browser of selectBrowserDefinitions(process.env.TABGRAD_BROWSER)) {
      requestedAssets.clear();
      const executable = await resolveBrowser(browser);
      const version = browserVersion(executable);
      const browserRun = { server, browser, executable, version, applicationTimeoutMilliseconds };
      const interactionsStarted = performance.now();
      const result = await runBrowserPage({ ...browserRun, page: fixture,
        validateResult(report) {
          assert.equal(report.passed, true, report.error);
          assert.equal(report.cases.length, 13);
          return report;
        },
      });
      console.log(`${browser.name}: ${fixture} passed (${result.cases.length} cases in ${Math.round(performance.now() - interactionsStarted)} ms)`);
      const pageRender = [];
      let layoutMilliseconds = 0;
      for (const batch of layoutBatches) {
        console.log(`${browser.name}: ${batch.page} started (${batch.routes.length} routes)`);
        const layout = await runBrowserPage({ ...browserRun, page: batch.page,
          validateResult(report) {
            assert.equal(report.passed, true, report.error);
            assert.deepEqual(report.pageRender, viewportPairs(batch.routes), "every route in the batch was checked at every layout width");
            return report;
          },
        });
        pageRender.push(...layout.pageRender);
        layoutMilliseconds += layout.layoutMilliseconds;
        console.log(`${browser.name}: ${batch.page} passed (${layout.pageRender.length} static viewport checks in ${layout.layoutMilliseconds} ms)`);
      }
      assert.deepEqual(pageRender, viewportPairs(routes), "every emitted route was checked at every layout width");
      Object.assign(result.cases.at(-1), { pageRender, layoutMilliseconds });
      reports.push({ browser: browser.name, version, result });
      console.log(`${version}: website CPU integration passed (${pageRender.length} static viewport checks in ${layoutMilliseconds} ms)`);
    }
    await writeChanged(join(websiteRoot, `.generated/${native.read ? "native-" : ""}browser-check.json`), JSON.stringify(reports, null, 2) + "\n");
    await server.close();
  }
} catch (error) { await server.close(); throw error; }
