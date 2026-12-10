import assert from "node:assert/strict";
import test from "node:test";
import { cp, mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tagPreparationFixture } from "../../fixtures/tag-release.mjs";
import { activateReleaseInputs, composeReleaseInputs, selectReleaseInputs } from "../../../scripts/prepare-release.mjs";
import { publicationContext } from "../../../scripts/release-publication.mjs";
import { resolvePublicationExecution } from "../../../scripts/publication-authority.mjs";
import { publicationRecordFixture } from "../../fixtures/publication-record.mjs";
import { publicationGithub } from "../../../scripts/publication-github.mjs";
import { publicationRecord } from "../../../scripts/publication-record.mjs";
import { releaseRecord } from "../../../scripts/release-record.mjs";
import { canonicalBytes, sha256 } from "../../../scripts/release-record-data.mjs";
import { npmCallReceipt } from "../../../scripts/publication-effects.mjs";
import { publicationAuthorityDocument, publicationCandidateIdentity, publicationEffects, validatePublicationPlan } from "../../../scripts/publication-plan.mjs";
import { corroborateRecoveryRun, observeRecoveryTag, recoveryClosure, recoveryFromObservation, recoveryPredecessor } from "../../../scripts/publication-recovery.mjs";
import { candidateTagMessage } from "../../../scripts/release-readiness.mjs";

const tagObjectSha = "4".repeat(40);

function makeTagged(plan) {
  return { ...plan, schemaVersion: 3, github: { ...plan.github,
    before: { ...plan.github.before, tagRevision: plan.candidate.sourceRevision } },
  qualification: { ...plan.qualification, gpu: true, registryGpu: false },
  website: { configurationSha256: "5".repeat(64), originSha256: "6".repeat(64) } };
}

function approval(f, plan, runId) {
  return { ...f.authorityObservation, planSha256: sha256(canonicalBytes(plan)),
    authority: plan.authority, window: plan.window, runId };
}

async function setup(t, outcome = "verified-effect") {
  const f = await publicationRecordFixture(t);
  const old = makeTagged(f.plan);
  old.npm.mode = "oidc";
  old.npm.before.package = "existing";
  for (const artifact of [old.producer.data, old.producer.proofs, old.producer.corroboration])
    artifact.expiresAt = new Date(Date.parse(old.producer.verification.expiresAt) + 3600000).toISOString();
  const history = { runId: "302", revision: old.publisher.revision, sha256: "7".repeat(64) };
  const authorityObservation = { ...approval(f, old, history.runId), schemaVersion: 2,
    preparation: { runId: "300", readinessSha256: "8".repeat(64), approvalSha256: "9".repeat(64),
      requestRun: "303", controllerRun: "304", tagObjectSha } };
  const initial = await publicationRecord({ ...f, plan: validatePublicationPlan(old, f.now), authorityObservation });
  const effect = publicationEffects(old)[0];
  const call = await initial.intent(effect);
  const beforeNpm = outcome === "verified-no-effect";
  const receipt = npmCallReceipt(old, { call, effect: effect.identity }, { manifestSha256: old.publisher.clientSha256 },
    beforeNpm ? undefined : { dispatched: true, status: 0, stdout: JSON.stringify({ [old.candidate.name]: {
      name: old.candidate.name, version: old.candidate.version,
      integrity: `sha512-${Buffer.from(old.candidate.archiveSha512, "hex").toString("base64")}`,
    } }) }, beforeNpm ? { dispatched: false, code: "PUBLICATION_GATE_JOB_FAILED" } : undefined);
  Object.assign(receipt, { status: beforeNpm ? "failed" : "passed", cleanup: "completed" });
  await initial.observe(call, effect, outcome, receipt);
  const now = Date.parse(old.producer.verification.expiresAt) + 1;
  const recovery = { tagObjectSha, originalHead: initial.head, ...(beforeNpm ? { outcome } : {}) };
  const closure = recoveryClosure(recovery, history);
  const plan = { ...old, operation: "a".repeat(64),
    publisher: { ...old.publisher, revision: "b".repeat(40) },
    npm: beforeNpm ? old.npm : { ...old.npm, mode: "observe",
      before: { package: "existing", version: "matching", channel: old.candidate.version } },
    window: { start: new Date(now).toISOString(), deadline: new Date(now + 60000).toISOString() },
    continuation: { operation: old.operation, evidenceSha256: sha256(canonicalBytes(closure)), proofAsOf: old.window.start } };
  const options = { ...f, plan, expectedHead: initial.head, clock: () => now, config: initial.config,
    policy: { ...f.policy, recovery, history }, authorityObservation: approval(f, plan, "305") };
  return { f, old, plan, recovery, history, effect, options, now, initial, receipt, closure };
}

test("actual Git: stable recovery crosses proof expiry and admits only the pending GitHub effects", async t => {
  const { old, plan, effect, options, now } = await setup(t);
  assert.throws(() => validatePublicationPlan(old, now), { code: "PUBLICATION_WINDOW_INVALID" });
  assert.deepEqual(validatePublicationPlan(plan, now), plan);
  assert.throws(() => validatePublicationPlan({ ...plan,
    continuation: { ...plan.continuation, proofAsOf: plan.window.start } }, now));
  let guards = 0;
  const recovered = await publicationRecord({ ...options, authorizeRecovery: async () => { guards++; } });
  assert.equal(guards, 1);
  assert.ok(recovered.complete.has(effect.identity));
  assert.ok(!recovered.effects.some(value => value.kind === "github-tag"));
  await assert.rejects(recovered.intent(effect), { code: "PUBLICATION_EFFECT_ALREADY_COMPLETE" });
  const replay = await releaseRecord({ command: "read", config: recovered.config, expectedHead: recovered.head, clock: options.clock });
  assert.equal(replay.operations[0].closure.evidence, plan.continuation.evidenceSha256);
  assert.equal(replay.operations[1].admission.effects.includes(effect.identity), false);
  assert.deepEqual(replay.operations[1].calls, []);
  const resumedRole = await publicationRecord({ ...options, config: recovered.config, expectedHead: recovered.head });
  assert.equal(resumedRole.head, recovered.head);
  const duplicate = { ...plan, operation: "d".repeat(64) };
  await assert.rejects(publicationRecord({ ...options, plan: duplicate, config: recovered.config,
    expectedHead: recovered.head, authorityObservation: approval(options, duplicate, "306"),
    authorizeRecovery: async () => assert.fail("duplicate recovery reached write guard") }),
  { code: "PUBLICATION_RECOVERY_APPROVAL_REQUIRED" });
});

test("actual Git: pre-npm recovery opens one new intent after a proven non-dispatch", async t => {
  const { options, recovery, plan, old, effect, history, receipt, now } = await setup(t, "verified-no-effect");
  assert.deepEqual(validatePublicationPlan(plan, now), plan);
  assert.throws(() => validatePublicationPlan({ ...plan, continuation: { operation: old.operation,
    evidenceSha256: plan.continuation.evidenceSha256 } }, now), { code: "PUBLICATION_CONTINUATION_INVALID" });
  await assert.rejects(publicationRecord(options), { code: "PUBLICATION_RECOVERY_APPROVAL_REQUIRED" });
  const read = expectedHead => releaseRecord({ command: "read", config: options.config, expectedHead, clock: options.clock });
  const journal = await read(options.expectedHead);
  await assert.rejects(recoveryPredecessor(journal, options.config, { ...recovery, outcome: "verified-effect" }, history),
    { code: "PUBLICATION_RECOVERY_NPM" });
  const advanced = { ...plan, npm: { ...plan.npm, before: { ...plan.npm.before, channel: "99.0.0" } } };
  await assert.rejects(publicationRecord({ ...options, plan: advanced, authorityObservation: approval(options, advanced, "305"),
    authorizeRecovery: async () => assert.fail("changed registry state reached the writer") }),
  { code: "PUBLICATION_RECOVERY_PLAN_CHANGED" });
  await assert.rejects(publicationRecord({ ...options, authorizeRecovery: async () => { throw Error("draft visible"); } }), /draft visible/);
  assert.equal((await read(options.expectedHead)).operations.at(-1).closure, null);
  const recovered = await publicationRecord({ ...options, authorizeRecovery: async () => {} });
  assert.equal(recovered.complete.has(effect.identity), false);
  assert.ok(!recovered.effects.some(value => value.kind === "github-tag"));
  const newCall = await recovered.intent(effect);
  assert.notEqual(newCall, receipt.call);
  await assert.rejects(recovered.intent(effect));
  const result = await releaseRecord({ command: "read", config: recovered.config, expectedHead: recovered.head, clock: options.clock });
  assert.equal(result.operations[0].closure.evidence, plan.continuation.evidenceSha256);
  assert.equal(result.operations[0].calls[0].outcome, "verified-no-effect");
  assert.deepEqual(result.operations[1].calls.map(call => call.call), [newCall]);
});

test("observation without a head resumes the original evidence after closure only", async () => {
  const original = "7".repeat(40), closed = "8".repeat(40), operation = "9".repeat(64);
  const frame = { event: { type: "observe", outcome: "verified-no-effect", basis: "call", operation },
    checkpoint: { activeOperation: operation, blockingUnresolvedCalls: 0, conflictingCalls: 0 } };
  const locator = { schemaVersion: 1, status: "failed", code: "PUBLICATION_NPM_NOT_CONFIRMED" };
  const api = { request: async route => {
    if (route.startsWith("/git/commits/")) return { sha: closed, parents: [{ sha: original }] };
    const raw = canonicalBytes(route.endsWith(original) ? frame : { event: { type: "close", result: "abandoned" } });
    return { type: "file", encoding: "base64", size: raw.length, content: raw.toString("base64") };
  } };
  assert.deepEqual(await recoveryFromObservation(api, tagObjectSha, closed, locator),
    { tagObjectSha, originalHead: original, outcome: "verified-no-effect" });
  await assert.rejects(recoveryFromObservation(api, tagObjectSha, original, { ...locator, head: original }),
    { code: "PUBLICATION_RECOVERY_EVIDENCE" });
  frame.event.basis = "destination";
  await assert.rejects(recoveryFromObservation(api, tagObjectSha, original, locator), { code: "PUBLICATION_RECOVERY_RECORD" });
});

test("stable recovery rejects an unknown npm effect and accepts no substituted authority or proof", async t => {
  const pending = await setup(t, "unknown");
  await assert.rejects(publicationRecord(pending.options), { code: "PUBLICATION_RECORD_UNSETTLED" });
  const { options, plan, recovery, history } = await setup(t);
  await assert.rejects(publicationRecord(options), { code: "PUBLICATION_RECOVERY_APPROVAL_REQUIRED" });
  const journal = await releaseRecord({ command: "read", config: options.config, expectedHead: options.expectedHead, clock: options.clock });
  await assert.rejects(recoveryPredecessor(journal, options.config, { ...recovery, originalHead: "0".repeat(40) }, history),
    { code: "PUBLICATION_RECOVERY_RECORD" });
  await assert.rejects(recoveryPredecessor(journal, options.config, { ...recovery, tagObjectSha: "0".repeat(40) }, history),
    { code: "PUBLICATION_RECOVERY_PREDECESSOR" });
  const changed = { ...plan, producer: { ...plan.producer, archiveProofSha256: "e".repeat(64) } };
  await assert.rejects(publicationRecord({ ...options, plan: changed, authorityObservation: approval(options, changed, "305") }),
    { code: "PUBLICATION_RECOVERY_PLAN_CHANGED" });
  await assert.rejects(publicationRecord({ ...options, clock: () => Date.parse(plan.window.deadline) }),
    { code: "PUBLICATION_AUTHORITY_INVALID" });
  await assert.rejects(publicationRecord({ ...options, authorizeRecovery: async () => { throw Error("draft visible"); } }), /draft visible/);
  const unchanged = await releaseRecord({ command: "read", config: options.config, expectedHead: options.expectedHead, clock: options.clock });
  assert.equal(unchanged.operations[0].closure, null);
  const receipt = unchanged.operations[0].calls[0].lastObservation.evidence;
  const evidence = { ...options.config.evidence, [receipt]: options.config.evidence[unchanged.operations[0].admission.authority] };
  await assert.rejects(recoveryPredecessor(unchanged, { ...options.config, evidence }, recovery, history),
    { code: "PUBLICATION_RECOVERY_EVIDENCE" });
});

test("a replacement annotated tag on the same commit is rejected", async () => {
  const source = "1".repeat(40), replacement = "2".repeat(40), version = "0.8.0", tag = "v" + version;
  const message = candidateTagMessage({ version, sourceRevision: source,
    readiness: { runId: "1", artifactId: "2", artifactSha256: "3".repeat(64), sha256: "4".repeat(64) } });
  const api = { request: async route => route.startsWith("/git/ref/") ? { ref: "refs/tags/" + tag,
    object: { type: "tag", sha: replacement } } : { sha: replacement, tag, object: { type: "commit", sha: source },
    message: canonicalBytes(message).toString() } };
  await assert.rejects(observeRecoveryTag(api, tag, source, tagObjectSha), { code: "PUBLICATION_RECOVERY_TAG_CHANGED" });
});

for (const outcome of ["verified-effect", "verified-no-effect"]) test("the unchanged workflow inputs select a new human-approved recovery for " + outcome, async t => {
  const beforeNpm = outcome === "verified-no-effect";
  const f = await tagPreparationFixture(t);
  const proofExpiry = f.profile.operationalEvidence.expiresAt;
  const expiry = new Date(Date.parse(proofExpiry) + 3600000).toISOString();
  f.profile.operationalEvidence.expiresAt = expiry;
  for (const artifact of [...f.outputs, f.history]) artifact.expires_at = expiry;
  f.environment.TABGRAD_RELEASE_POLICY_JSON = canonicalBytes(f.profile).toString();
  f.environment.TABGRAD_RELEASE_POLICY_SHA256 = sha256(Buffer.from(f.environment.TABGRAD_RELEASE_POLICY_JSON));
  await selectReleaseInputs(f.root, f.environment, f);
  await f.receive();
  await composeReleaseInputs(f.root, f.environment, f);
  const old = JSON.parse(await readFile(join(f.root, "input/plan.json")));
  const historicalRun = String(f.history.workflow_run.id);
  f.history.name = `tabgrad-publication-observation-${historicalRun}-1`;
  f.history.workflow_run.head_sha = old.publisher.revision;
  f.values.set(`/actions/runs/${historicalRun}`, { ...f.values.get("/actions/runs/301"),
    id: Number(historicalRun), status: "completed", conclusion: "failure" });
  const step = (name, conclusion) => ({ name, conclusion, status: "completed" });
  const job = (name, conclusion, steps) => ({ name, status: "completed", conclusion, steps, run_attempt: 1,
    run_id: Number(historicalRun), head_sha: old.publisher.revision });
  const jobs = [job("record-npm-outcome", beforeNpm ? "failure" : "success", [
    step("Run the maintained publication role", "failure"), step("Preserve the recorded outcome and original history", "success"),
  ])];
  if (beforeNpm) jobs.push(job("publish-approved-npm", "failure", [
    step("Await observed permission", "failure"), step("Run the maintained publication role", "skipped"),
    step("Preserve the sanitized npm call outcome", "success"),
  ]));
  f.values.set("/actions/runs/" + historicalRun + "/attempts/1/jobs?per_page=100", { total_count: jobs.length, jobs });
  const locator = { runId: "300", artifactId: "400", artifactSha256: "8".repeat(64), sha256: "9".repeat(64) };
  const message = candidateTagMessage({ version: old.candidate.version, sourceRevision: old.candidate.sourceRevision, readiness: locator });
  f.values.set(`/git/ref/tags/${old.github.tag}`, { ref: `refs/tags/${old.github.tag}`, object: { type: "tag", sha: tagObjectSha } });
  f.values.set(`/git/tags/${tagObjectSha}`, { sha: tagObjectSha, tag: old.github.tag,
    object: { type: "commit", sha: old.candidate.sourceRevision }, message: canonicalBytes(message).toString() });
  f.values.set(`/releases/tags/${old.github.tag}`, null);

  const root = join(f.root, "recovery"), evidence = join(root, "initial-history/evidence");
  const environment = { ...f.environment, TABGRAD_RELEASE_PREPARE_ONLY: "false",
    TABGRAD_RELEASE_TAG: old.github.tag, TABGRAD_TAG_OBJECT: tagObjectSha,
    TABGRAD_RELEASE_HISTORY_ARTIFACT: String(f.history.id), TABGRAD_RELEASE_PRODUCER_RUN: "131", TABGRAD_RELEASE_PHYSICAL_COMMENT: "56" };
  const later = Date.parse(proofExpiry) + 1000;
  const selectOptions = { ...f, clock: () => later };
  await assert.rejects(selectReleaseInputs(root, { ...environment, TABGRAD_TAG_OBJECT: "" }, selectOptions),
    { code: "PUBLICATION_RECOVERY_INTENT" });
  assert.equal((await selectReleaseInputs(root, environment, selectOptions)).mode, "intent");
  assert.equal((await activateReleaseInputs(root, environment, selectOptions)).mode, "intent");
  await mkdir(evidence, { recursive: true });
  for (const path of ["data", "proofs", "verification"]) await cp(join(f.root, path), join(root, path), { recursive: true });
  const save = async value => {
    const bytes = canonicalBytes(value), hash = sha256(bytes);
    await writeFile(join(evidence, hash + ".json"), bytes, { flag: "wx" });
    return hash;
  };
  const head = f.values.get("/git/ref/heads/release-control").object.sha;
  await writeFile(join(root, "initial-history/role-result.json"), canonicalBytes(beforeNpm
    ? { schemaVersion: 1, status: "failed", code: "PUBLICATION_NPM_NOT_CONFIRMED" } : { status: "verified-effect", head }));
  if (beforeNpm) {
    const raw = canonicalBytes({ checkpoint: { activeOperation: old.operation, conflictingCalls: 0, blockingUnresolvedCalls: 0 },
      event: { type: "observe", outcome, basis: "call", operation: old.operation } });
    f.values.set("/contents/checkpoint.json?ref=" + head,
      { type: "file", encoding: "base64", size: raw.length, content: raw.toString("base64") });
  }
  const planSha256 = await save(old);
  const oldApproval = { schemaVersion: 2, planSha256, authority: old.authority, owner: old.owner, window: old.window,
    writerPolicySha256: f.profile.writerPolicySha256, repository: old.publisher.repository, workflow: old.publisher.workflow,
    revision: old.publisher.revision, runId: historicalRun, runAttempt: "1", approved: true,
    preparation: { runId: locator.runId, readinessSha256: locator.sha256, approvalSha256: "b".repeat(64),
      requestRun: "501", controllerRun: "511", tagObjectSha } };
  const authority = await save(publicationAuthorityDocument(old, oldApproval));
  const effect = publicationEffects(old)[0], call = "8".repeat(64);
  const receipt = await save({ operation: old.operation, planSha256, call, effect: effect.identity,
    schemaVersion: 1, clientSha256: old.publisher.clientSha256, receiptSha256: "c".repeat(64),
    outcome, status: beforeNpm ? "failed" : "passed", cleanup: "completed", dispatched: !beforeNpm,
    code: beforeNpm ? "PUBLICATION_GATE_JOB_FAILED" : "PUBLICATION_NPM_CLIENT_SUCCESS" });
  const replay = async options => {
    assert.equal(options.command, "read");
    return { head, recordVersion: 2, checkpoint: { activeOperation: old.operation, unresolvedCalls: 0, blockingUnresolvedCalls: 0, conflictingCalls: 0 },
      operations: [{ operation: old.operation, writerPolicyAtAdmission: f.profile.writerPolicySha256, closure: null,
        admission: { authority, owner: old.owner, window: old.window, candidate: publicationCandidateIdentity(old),
          effects: publicationEffects(old).map(value => value.identity) },
        calls: [{ call, intent: { effect: effect.identity }, outcome,
          lastObservation: { basis: "call", outcome, evidence: receipt } }] }] };
  };

  let registryReads = 0;
  const registry = {
    inspect: async (plan, phase) => { assert.deepEqual(plan, old); assert.equal(phase, beforeNpm ? "before" : "after"); registryReads++; },
    startingState: async () => assert.fail("Recovery is not an unused-version publication"),
  };
  const options = { ...f, clock: () => later, replay, registry };


  assert.equal((await composeReleaseInputs(root, environment, options)).mode, beforeNpm ? "oidc" : "observe");
  assert.equal(registryReads, 1);
  const plan = JSON.parse(await readFile(join(root, "input/plan.json")));
  const execution = JSON.parse(await readFile(join(root, "input/execution.json")));
  const policy = resolvePublicationExecution(f.profile, execution, plan, publicationContext(environment), later);
  assert.equal(policy.environment.name, "tabgrad-npm-publication");
  assert.equal(policy.tagAdmission, undefined);
  assert.equal(policy.recovery.tagObjectSha, tagObjectSha);
  assert.equal(policy.recovery.outcome, beforeNpm ? outcome : undefined);
  if (beforeNpm) {
    assert.deepEqual(plan.npm, old.npm);
    const executed = jobs[1].steps.find(value => value.name === "Run the maintained publication role");
    executed.conclusion = "failure";
    await assert.rejects(corroborateRecoveryRun(f.api, execution.history, policy), { code: "PUBLICATION_RECOVERY_RUN" });
  }
  assert.equal(plan.continuation.proofAsOf, old.window.start);
  assert.deepEqual(publicationEffects(plan), publicationEffects(old));
  assert.deepEqual(await readFile(join(root, "input/notes.md")), await readFile(join(f.root, "input/notes.md")));
  assert.ok(!f.requests.some(path => path.includes("/dispatches")));
});


test("only opted-in GitHub reads retry transient HTTP status within the permission window", async () => {
  const repository = "example/project";
  const clock = () => 1000;
  let calls = 0;
  const setup = (statuses, readRetryDeadline) => {
    calls = 0;
    return publicationGithub({ repository, token: "fixture", clock, readRetryDeadline,
      fetcher: async () => new Response("{}", { status: statuses[calls++] }) });
  };
  assert.deepEqual(await setup([503, 502, 200], 2000).request("/releases"), {});
  assert.equal(calls, 3);
  assert.equal((await setup([404], 2000).request("/releases", { absent: true })), null);
  assert.equal(calls, 1);
  for (const [status, deadline, method] of [[503, undefined, "GET"], [503, 1150, "GET"],
    [503, 2000, "POST"], [403, 2000, "GET"], [404, 2000, "GET"], [429, 2000, "GET"]]) {
    await assert.rejects(setup([status], deadline).request("/releases", { method }),
      error => error.code === "PUBLICATION_GITHUB_RESPONSE" && error.privateHttpEvidence.status === status);
    assert.equal(calls, 1);
  }
  await assert.rejects(setup([503, 503, 503], 2000).request("/releases"), { code: "PUBLICATION_GITHUB_RESPONSE" });
  assert.equal(calls, 3);
});
