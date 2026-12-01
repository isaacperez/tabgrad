import assert from "node:assert/strict";
import { mkdir, readFile, access } from "node:fs/promises";
import { join } from "node:path";
import test from "node:test";
import { publicationServiceFixture } from "../../fixtures/publication-service.mjs";
import { controlledConsumerReport } from "../../fixtures/package-provenance.mjs";
import { canonicalBytes } from "../../../scripts/release-record-data.mjs";
import { verifyPublishedConsumerResult } from "../../../scripts/release-publication.mjs";
import { publicationRegistry } from "../../../scripts/publication-registry.mjs";

function report(f) {
  const value = controlledConsumerReport(f.candidate, canonicalBytes(f.candidate), { input: "registry-version" });
  value.registry = { status: "passed", npm: "11.1.0", channel: f.plan.npm.channel, transport: { rejected: 0 },
    consumedArchive: f.candidate.tarball,
    checks: ["exact-registry-metadata", "channel", "dependency-boundary", "downloaded-archive-identity",
      "approved-cache-population", "named-registry-installation", "consumed-archive-integrity", "installed-inventory"] };
  return value;
}

for (const phase of ["success", "registry", "provenance", "consumers", "child-report", "admission"]) {
  test(`actual consumer orchestration conserves safe ${phase} evidence without publishing`, async t => {
    const f = await publicationServiceFixture(t); f.applyPublishedState();
    await mkdir(join(f.root, "public-output"), { recursive: true });
    const options = { plan: f.plan, candidate: f.candidate, proof: f.material.proof, registry: f.registry,
      report: async () => [report(f)] };
    if (phase === "registry") {
      options.registry = publicationRegistry({ fetcher: async () => new Response(JSON.stringify({
        name: f.plan.candidate.name, versions: { [f.plan.candidate.version]: { name: "contrary" } },
        "dist-tags": { latest: f.plan.candidate.version },
      })) });
    }
    if (phase === "provenance") options.proof = join(f.root, "absent-proof.json");
    if (phase === "consumers") options.report = async () => { throw new Error("PRIVATE DETAILS"); };
    if (phase === "child-report") options.report = async () => {
      throw Object.assign(new Error("PRIVATE DETAILS"), { code: "PUBLICATION_CLIENT_REJECTED", privateClientEvidence: {
        stdout: JSON.stringify({ schemaVersion: 1, input: "registry-version", status: "failed",
          failure: { phase: "Chrome-direct", code: "BROWSER_FAILED", message: "PRIVATE DETAILS" }, privateField: f.root }),
        stderr: "PRIVATE DETAILS",
      } });
    };
    if (phase === "admission") options.report = async () => { const r = report(f); r.profiles[0].status = "failed"; return [r]; };
    if (phase === "success") {
      assert.equal((await verifyPublishedConsumerResult(f.root, options)).status, "published-consumers-verified");
      assert.equal(JSON.parse(await readFile(join(f.root, "public-output/consumers.json"))).status, "passed");
    } else {
      await assert.rejects(verifyPublishedConsumerResult(f.root, options));
      await assert.rejects(access(join(f.root, "public-output/consumers.json")));
    }
    const raw = await readFile(join(f.root, "public-output/consumer-diagnostics.json"), "utf8"), evidence = JSON.parse(raw);
    assert.equal(evidence.status, phase === "success" ? "passed" : "failed");
    assert.equal(evidence.phase, phase === "success" || phase === "admission" ? "admission"
      : phase === "child-report" ? "consumers" : phase);
    assert.ok(evidence.observations.length > 0); assert.equal(evidence.omittedObservations, 0);
    assert.equal(raw.includes("PRIVATE DETAILS"), false); assert.equal(raw.includes(f.root), false);
    assert.equal(raw.includes("fixture-not-a-credential"), false);
    assert.deepEqual(evidence.consumerFailure, phase === "child-report" ? { phase: "Chrome-direct", code: "BROWSER_FAILED" } : null);
    assert.equal(f.calls, 0); // This route never invokes the fixture's publishing client.
  });
}

for (const mode of ['success', 'unavailable', 'shared-budget', 'mismatch', 'abort']) {
  test(`consumer orchestration admits only strict proof readiness (${mode})`, async t => {
    const f = await publicationServiceFixture(t);
    let now = Date.now(), metadata = 0, proofs = 0, reports = 0;
    f.plan.window.deadline = new Date(now + 30000).toISOString();
    f.plan.npm.before.channel = '0.9.6';
    const abort = new AbortController(), original = JSON.parse(await readFile(f.material.proof));
    const pack = { name: f.plan.candidate.name, 'dist-tags': { latest: f.plan.candidate.version }, versions: {
      [f.plan.candidate.version]: { name: f.plan.candidate.name, version: f.plan.candidate.version,
        dist: { integrity: f.candidate.tarball.integrity,
          attestations: { url: 'https://registry.npmjs.org/-/npm/v1/attestations/fixture' } } },
    } };
    const registry = publicationRegistry({ clock: () => now, pause: async ms => { now += ms; }, fetcher: async url => {
      if (!url.pathname.startsWith('/-/')) {
        metadata++;
        return new Response(JSON.stringify(mode === 'shared-budget' && metadata === 1
          ? { name: pack.name, versions: {}, 'dist-tags': { latest: '0.9.6' } } : pack));
      }
      proofs++;
      if (mode === 'abort') abort.abort();
      if (mode === 'unavailable' || mode === 'shared-budget' || mode === 'success' && proofs === 1) {
        return new Response('PRIVATE registry diagnostic', { status: 404 });
      }
      return new Response(JSON.stringify({ attestations: mode === 'mismatch' ? []
        : [{ predicateType: 'https://slsa.dev/provenance/v1', bundle: original }] }));
    } });
    const options = { plan: f.plan, candidate: f.candidate, proof: f.material.proof, registry, clock: () => now,
      signal: abort.signal, report: async () => {
        reports++;
        assert.equal(proofs, 2, 'consumer execution follows the unavailable and then strictly associated proof');
        return [report(f)];
      } };
    if (mode === 'success') await verifyPublishedConsumerResult(f.root, options);
    else {
      await assert.rejects(verifyPublishedConsumerResult(f.root, options), mode === 'abort' ? { name: 'AbortError' }
        : { code: mode === 'mismatch' ? 'PUBLICATION_REGISTRY_PROVENANCE_MISMATCH' : 'PUBLICATION_REGISTRY_NOT_READY' });
      await assert.rejects(access(join(f.root, 'public-output/consumers.json')));
    }
    assert.equal(reports, mode === 'success' ? 1 : 0);
    assert.equal(f.calls, 0, 'readiness never invokes the publishing client');
    const raw = await readFile(join(f.root, 'public-output/consumer-diagnostics.json'), 'utf8');
    const diagnostics = JSON.parse(raw);
    assert.equal(diagnostics.status, mode === 'success' ? 'passed' : 'failed');
    assert.equal(raw.includes('PRIVATE registry diagnostic'), false);
    assert.equal(raw.includes(f.root), false);
    if (mode === 'shared-budget') { assert.equal(metadata, 2); assert.equal(proofs, 1); }
    if (mode === 'success') assert.deepEqual(diagnostics.observations.map(row => row.status), [200, 404, 200, 200]);
    else assert.equal(diagnostics.phase, 'provenance');
  });
}

test("a later consumer check can pass after metadata was visible but the archive download failed", async t => {
  const f = await publicationServiceFixture(t);
  f.applyPublishedState();
  const options = { plan: f.plan, candidate: f.candidate, proof: f.material.proof, registry: f.registry };
  const failed = join(f.root, "failed-consumer"), recovered = join(f.root, "recovered-consumer");
  await Promise.all([failed, recovered].map(path => mkdir(join(path, "public-output"), { recursive: true })));
  await assert.rejects(verifyPublishedConsumerResult(failed, { ...options, report: async () => {
    throw Object.assign(new Error("download failed"), { code: "PUBLICATION_CLIENT_REJECTED", privateClientEvidence: {
      stdout: JSON.stringify({ schemaVersion: 1, input: "registry-version", status: "failed",
        failure: { phase: "admission-and-installation", code: "REGISTRY_DOWNLOAD_FAILED" } }),
    } });
  } }), { code: "PUBLICATION_CLIENT_REJECTED" });
  await assert.rejects(access(join(failed, "public-output/consumers.json")));
  const diagnostic = JSON.parse(await readFile(join(failed, "public-output/consumer-diagnostics.json")));
  assert.equal(diagnostic.consumerFailure.code, "REGISTRY_DOWNLOAD_FAILED");

  assert.equal((await verifyPublishedConsumerResult(recovered, { ...options, report: async () => [report(f)] })).status,
    "published-consumers-verified");
  assert.equal(f.calls, 0);
});
