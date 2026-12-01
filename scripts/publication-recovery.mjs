/** Evidence for a tagged publication whose only recorded effect is npm. */
import { readFile } from "node:fs/promises";
import { isDeepStrictEqual } from "node:util";
import { blockingRecordCalls, canonicalBytes, sha256 } from "./release-record-data.mjs";
import { exactPublicationKeys, publicationAuthorityDocument, publicationCandidateIdentity,
  publicationEffects, requirePublication, validatePublicationPlan, verifyPublicationAuthority } from "./publication-plan.mjs";
import { observeCandidateTag } from "./release-readiness.mjs";
import { requireNpmCallReceipt } from "./publication-effects.mjs";

export function recoveryClosure(recovery, history) {
  return { schemaVersion: 1, kind: "stable-tag-continuation", originalHead: recovery.originalHead,
    tagObjectSha: recovery.tagObjectSha, runId: history.runId, historySha256: history.sha256 };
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
  requirePublication(Array.isArray(jobs.jobs) && jobs.total_count === jobs.jobs.length && jobs.total_count <= 100
    && jobs.jobs.filter(job => job.name === "record-npm-outcome" && job.status === "completed"
      && job.conclusion === "success" && String(job.run_id) === history.runId && job.head_sha === history.revision).length === 1,
  "PUBLICATION_RECOVERY_RUN");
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
  requirePublication(call.intent.effect === effect.identity && call.outcome === "verified-effect"
    && observed?.basis === "call" && observed.outcome === "verified-effect", "PUBLICATION_RECOVERY_NPM");
  const receipt = await original(observed.evidence);
  requireNpmCallReceipt(old, { call: call.call, effect: effect.identity }, receipt);
  requirePublication(receipt.status === "passed" && receipt.code === "PUBLICATION_NPM_CLIENT_SUCCESS",
    "PUBLICATION_RECOVERY_NPM");
  return { old, before, closure, closureSha256, proofAsOf };
}

export function requireRecoveryPreservation(plan, { old, before, closureSha256, proofAsOf }) {
  requirePublication(exactPublicationKeys(plan.continuation, ["operation", "evidenceSha256", "proofAsOf"])
    && plan.continuation.operation === before.operation && plan.continuation.evidenceSha256 === closureSha256
    && plan.continuation.proofAsOf === proofAsOf && plan.owner === old.owner
    && isDeepStrictEqual(plan.candidate, old.candidate) && isDeepStrictEqual(plan.producer, old.producer)
    && isDeepStrictEqual(plan.github, old.github) && isDeepStrictEqual(plan.qualification, old.qualification)
    && isDeepStrictEqual(plan.website, old.website)
    && isDeepStrictEqual(publicationEffects(plan), publicationEffects(old)), "PUBLICATION_RECOVERY_PLAN_CHANGED");
}
