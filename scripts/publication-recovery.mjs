/** Evidence from the original tagged publisher and its single npm intent. */
import { readFile } from "node:fs/promises";
import { isDeepStrictEqual } from "node:util";
import { blockingRecordCalls, canonicalBytes, sha256 } from "./release-record-data.mjs";
import { exactPublicationKeys, publicationAuthorityDocument, publicationCandidateIdentity,
  publicationEffects, requirePublication, validatePublicationPlan, verifyPublicationAuthority } from "./publication-plan.mjs";
import { observeCandidateTag } from "./release-readiness.mjs";
import { requireNpmCallReceipt } from "./publication-effects.mjs";

export function recoveryClosure(recovery, history) {
  const beforeNpm = recovery.outcome === "verified-no-effect";
  return { schemaVersion: beforeNpm ? 2 : 1, kind: "stable-tag-continuation", originalHead: recovery.originalHead,
    tagObjectSha: recovery.tagObjectSha, runId: history.runId, historySha256: history.sha256,
    ...(beforeNpm ? { outcome: recovery.outcome } : {}) };
}

export async function observeRecoveryTag(api, tag, source, tagObjectSha) {
  const observed = await observeCandidateTag(api, tag);
  requirePublication(observed.objectSha === tagObjectSha && observed.message.sourceRevision === source,
    "PUBLICATION_RECOVERY_TAG_CHANGED");
  return observed;
}

export async function corroborateRecoveryRun(api, history, policy) {
  const run = await api.request(`/actions/runs/${history.runId}`);
  requirePublication(history.name === `tabgrad-publication-observation-${history.runId}-1`
    && String(run.id) === history.runId && run.path === policy.workflow && run.head_branch === "main"
    && run.head_sha === history.revision && run.event === "workflow_dispatch" && run.run_attempt === 1
    && String(run.repository?.id) === policy.repositoryId && String(run.head_repository?.id) === policy.repositoryId
    && run.status === "completed" && run.conclusion !== "success", "PUBLICATION_RECOVERY_RUN");
  const jobs = await api.request(`/actions/runs/${history.runId}/attempts/1/jobs?per_page=100`);
  requirePublication(Array.isArray(jobs.jobs) && jobs.total_count === jobs.jobs.length && jobs.total_count <= 100,
    "PUBLICATION_RECOVERY_RUN");
  const completed = name => jobs.jobs.filter(job => job.name === name && job.status === "completed"
    && String(job.run_id) === history.runId && job.head_sha === history.revision);
  const recorder = completed("record-npm-outcome");
  requirePublication(recorder.length === 1, "PUBLICATION_RECOVERY_RUN");
  if (recorder[0].conclusion === "success") return "verified-effect";

  const npm = completed("publish-approved-npm");
  const hasStep = (job, name, conclusion) => Array.isArray(job.steps)
    && job.steps.filter(step => step.name === name && step.status === "completed" && step.conclusion === conclusion).length === 1;
  requirePublication(recorder[0].conclusion === "failure" && String(recorder[0].run_attempt) === "1"
    && hasStep(recorder[0], "Run the maintained publication role", "failure")
    && hasStep(recorder[0], "Preserve the recorded outcome and original history", "success")
    && npm.length === 1 && npm[0].conclusion === "failure" && String(npm[0].run_attempt) === "1"
    && hasStep(npm[0], "Await observed permission", "failure")
    && hasStep(npm[0], "Run the maintained publication role", "skipped")
    && hasStep(npm[0], "Preserve the sanitized npm call outcome", "success"), "PUBLICATION_RECOVERY_RUN");
  return "verified-no-effect";
}

export async function recoveryFromObservation(api, tagObjectSha, recordHead, result) {
  if (result?.status === "verified-effect") {
    requirePublication(/^[a-f0-9]{40}$/.test(result.head), "PUBLICATION_RECOVERY_EVIDENCE");
    return { tagObjectSha, originalHead: result.head };
  }

  requirePublication(exactPublicationKeys(result, ["schemaVersion", "status", "code"]) && result.schemaVersion === 1
    && result.status === "failed" && result.code === "PUBLICATION_NPM_NOT_CONFIRMED", "PUBLICATION_RECOVERY_EVIDENCE");
  const checkpointAt = async head => {
    requirePublication(/^[a-f0-9]{40}$/.test(head), "PUBLICATION_RECOVERY_RECORD");
    const file = await api.request(`/contents/checkpoint.json?ref=${head}`);
    requirePublication(file.type === "file" && file.encoding === "base64" && typeof file.content === "string"
      && Number.isSafeInteger(file.size) && file.size > 0 && file.size <= 65536, "PUBLICATION_RECOVERY_RECORD");
    const bytes = Buffer.from(file.content, "base64");
    const frame = JSON.parse(bytes);
    requirePublication(bytes.length === file.size && canonicalBytes(frame).equals(bytes), "PUBLICATION_RECOVERY_RECORD");
    return frame;
  };
  let originalHead = recordHead, frame = await checkpointAt(recordHead);
  if (frame.event?.type === "close" && frame.event.result === "abandoned") {
    // When closure reached Git but a continuation did not open, recover its
    // predecessor with the same identity. Replay still checks the exact closure.
    const tip = await api.request(`/git/commits/${recordHead}`);
    requirePublication(tip.sha === recordHead && Array.isArray(tip.parents) && tip.parents.length === 1,
      "PUBLICATION_RECOVERY_RECORD");
    originalHead = tip.parents[0].sha;
    frame = await checkpointAt(originalHead);
  }
  requirePublication(frame.event?.type === "observe" && frame.event.basis === "call"
    && frame.event.outcome === "verified-no-effect" && frame.checkpoint?.activeOperation === frame.event.operation
    && frame.checkpoint.blockingUnresolvedCalls === 0 && frame.checkpoint.conflictingCalls === 0,
  "PUBLICATION_RECOVERY_RECORD");
  return { tagObjectSha, originalHead, outcome: "verified-no-effect" };
}

/** Derive the predecessor from replay, never from a matching registry read alone. */
export async function recoveryPredecessor(journal, config, recovery, history, requestedOperation) {
  requirePublication(blockingRecordCalls(journal) === 0 && journal.checkpoint.conflictingCalls === 0,
    "PUBLICATION_RECOVERY_RECORD");
  const before = requestedOperation === undefined ? journal.operations.at(-1)
    : journal.operations.find(operation => operation.operation === requestedOperation);
  requirePublication(before && !before.retirement, "PUBLICATION_RECOVERY_RECORD");
  const closure = recoveryClosure(recovery, history);
  const closureSha256 = sha256(canonicalBytes(closure));
  requirePublication(before.closure === null
    ? journal.checkpoint.activeOperation === before.operation && journal.head === recovery.originalHead
    : before.closure.result === "abandoned" && before.closure.evidence === closureSha256,
  "PUBLICATION_RECOVERY_RECORD");

  const original = async identity => {
    const file = config.evidence[identity];
    requirePublication(typeof file === "string", "PUBLICATION_RECOVERY_EVIDENCE");
    const bytes = await readFile(file);
    requirePublication(sha256(bytes) === identity, "PUBLICATION_RECOVERY_EVIDENCE");
    const value = JSON.parse(bytes);
    requirePublication(canonicalBytes(value).equals(bytes), "PUBLICATION_RECOVERY_EVIDENCE");
    return value;
  };
  const authority = await original(before.admission.authority);
  const old = await original(authority.publicationPlanSha256);
  const proofAsOf = old.window?.start;
  validatePublicationPlan(old, Date.parse(proofAsOf));
  requirePublication(old.schemaVersion === 3 && old.npm.mode === "oidc" && old.continuation === null
    && old.operation === before.operation && before.admission.candidate === publicationCandidateIdentity(old)
    && before.admission.owner === old.owner && isDeepStrictEqual(before.admission.window, old.window)
    && old.publisher.revision === history.revision
    && isDeepStrictEqual(publicationAuthorityDocument(old, authority.execution), authority)
    && authority.execution.runId === history.runId && authority.execution.runAttempt === "1"
    && authority.execution.preparation?.tagObjectSha === recovery.tagObjectSha,
  "PUBLICATION_RECOVERY_PREDECESSOR");
  verifyPublicationAuthority(old, authority.publicationPlanSha256, authority.execution,
    before.writerPolicyAtAdmission ?? (journal.recordVersion === 1 ? config.writerPolicy : null), Date.parse(proofAsOf));

  const effects = publicationEffects(old);
  const effect = effects.find(value => value.kind === "npm-publish");
  requirePublication(isDeepStrictEqual(before.admission.effects, effects.map(value => value.identity))
    && before.calls.length === 1, "PUBLICATION_RECOVERY_EFFECTS");
  const [call] = before.calls;
  const observed = call.lastObservation;
  const outcome = recovery.outcome ?? "verified-effect";
  requirePublication(["verified-no-effect", "verified-effect"].includes(outcome)
    && call.intent.effect === effect.identity && call.outcome === outcome
    && observed?.basis === "call" && observed.outcome === outcome, "PUBLICATION_RECOVERY_NPM");
  const receipt = await original(observed.evidence);
  requireNpmCallReceipt(old, { call: call.call, effect: effect.identity }, receipt);
  requirePublication(receipt.outcome === outcome && (outcome === "verified-no-effect"
    ? receipt.status === "failed" && receipt.dispatched === false
    : receipt.status === "passed" && receipt.dispatched === true && receipt.code === "PUBLICATION_NPM_CLIENT_SUCCESS"),
  "PUBLICATION_RECOVERY_NPM");
  return { old, before, closure, closureSha256, proofAsOf, outcome };
}

export function requireRecoveryPreservation(plan, { old, before, closureSha256, proofAsOf, outcome }) {
  const expectedNpm = outcome === "verified-no-effect" ? old.npm : { ...old.npm, mode: "observe",
    before: { package: "existing", version: "matching", channel: old.candidate.version } };
  requirePublication(exactPublicationKeys(plan.continuation, ["operation", "evidenceSha256", "proofAsOf"])
    && plan.continuation.operation === before.operation && plan.continuation.evidenceSha256 === closureSha256
    && plan.continuation.proofAsOf === proofAsOf && plan.owner === old.owner
    && isDeepStrictEqual(plan.candidate, old.candidate) && isDeepStrictEqual(plan.producer, old.producer)
    && isDeepStrictEqual(plan.npm, expectedNpm)
    && isDeepStrictEqual(plan.github, old.github) && isDeepStrictEqual(plan.qualification, old.qualification)
    && isDeepStrictEqual(plan.website, old.website)
    && isDeepStrictEqual(publicationEffects(plan), publicationEffects(old)), "PUBLICATION_RECOVERY_PLAN_CHANGED");
}
