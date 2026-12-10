/** Read-only release preparation. Importing this module performs no service operation. */
import { appendFile, cp, mkdir, readFile, writeFile } from "node:fs/promises";
import { isAbsolute, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { canonicalBytes, sha256 } from "./release-record-data.mjs";
import { requirePublication } from "./publication-plan.mjs";
import { corroborateRecoveryRun, observeRecoveryTag, recoveryClosure, recoveryFromObservation, recoveryPredecessor,
  requireRecoveryPreservation } from "./publication-recovery.mjs";
import { admitPublicationPolicy, observePublicationPreparation, observePublicationPrecheck, observePublicationProducer,
  resolvePublicationExecution, corroboratePublicationExecution } from "./publication-authority.mjs";
import { githubCollection as releasePreparationPages, publicationGithub } from "./publication-github.mjs";
import { publicationRegistry } from "./publication-registry.mjs";
import { publicationFile, validatePublicationQualification } from "./publication-admission.mjs";
import { preparePublicationPlan } from "./prepare-publication-plan.mjs";
import { publicationContext } from "./release-publication.mjs";
import { readProducerInventory } from "./package-provenance.mjs";
import { publicationHistoryInput, publicationRecordConfig, transferPublicationHistory } from "./publication-controller.mjs";
import { releaseRecord } from "./release-record.mjs";
import { selectTagCandidate, activateTagCandidate } from "./tag-delivery.mjs";
import { documentationCataloguePath, parseReleaseCatalogue, resolveReleaseCatalogue, releaseNotesSection,
  admitReleaseDocumentation } from "./release-documentation.mjs";

const id = value => typeof value === "string" && /^[1-9][0-9]*$/.test(value);
const commit = value => typeof value === "string" && /^(?!0{40}$)[a-f0-9]{40}$/.test(value);
const version = value => typeof value === "string" && /^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$/.test(value);
const producerWorkflow = ".github/workflows/producer-trial.yml";
const sourceWorkflow = ".github/workflows/repository-checks.yml";

export { githubCollection as releasePreparationPages } from "./publication-github.mjs";

export function selectReleaseProducer(runs, source, repositoryId, explicit = "") {
  requirePublication(commit(source) && (explicit === "" || id(explicit)), "PUBLICATION_PREPARATION_INTENT");
  const eligible = runs.filter(run => Number.isSafeInteger(run.id) && run.id > 0 && (explicit === "" || String(run.id) === explicit)
    && run.head_sha === source && run.head_branch === "main" && run.event === "workflow_dispatch"
    && run.run_attempt === 1 && run.path === producerWorkflow && run.status === "completed" && run.conclusion === "success"
    && String(run.repository?.id) === repositoryId && String(run.head_repository?.id) === repositoryId);
  requirePublication(eligible.length === 1, "PUBLICATION_PRODUCER_SELECTION");
  return eligible[0];
}

export function releaseArtifact(artifact, runId, repositoryId, revision, now = Date.now()) {
  requirePublication(id(runId) && id(repositoryId) && commit(revision)
    && Number.isSafeInteger(artifact?.id) && artifact.id > 0 && artifact.expired === false
    && Number.isSafeInteger(artifact.size_in_bytes) && artifact.size_in_bytes > 0 && artifact.size_in_bytes <= 128 * 1024 * 1024
    && /^sha256:[a-f0-9]{64}$/.test(artifact.digest) && Date.parse(artifact.expires_at) > now
    && String(artifact.workflow_run?.id) === runId && artifact.workflow_run.head_sha === revision
    && artifact.workflow_run.head_branch === "main"
    && String(artifact.workflow_run.repository_id) === repositoryId && String(artifact.workflow_run.head_repository_id) === repositoryId,
  "PUBLICATION_PREPARATION_ARTIFACT");
  return { id: String(artifact.id), sha256: artifact.digest.slice(7), expiresAt: new Date(artifact.expires_at).toISOString() };
}

function historyCreationTime(artifact, now) {
  const value = artifact.created_at, time = typeof value === "string" ? Date.parse(value) : NaN;
  requirePublication(Number.isFinite(time) && time <= now
    && new Date(time).toISOString().replace(".000Z", "Z") === value.replace(".000Z", "Z"),
  "PUBLICATION_HISTORY_SELECTION");
  return time;
}

/** Selection is only a transfer hint; complete replay against the actual enrolled head is mandatory. */
export function selectReleaseHistory(artifacts, repositoryId, explicit = "", now = Date.now()) {
  requirePublication(explicit === "" || id(explicit), "PUBLICATION_HISTORY_SELECTION");
  const eligible = artifacts.filter(a => {
    const run = String(a.workflow_run?.id);
    return (explicit === "" || String(a.id) === explicit) && a.expired === false && Date.parse(a.expires_at) > now
      && ["history", "observation", "completion"].some(kind => a.name === `tabgrad-publication-${kind}-${run}-1`);
  });
  requirePublication(eligible.length > 0 && (explicit === "" || eligible.length === 1), "PUBLICATION_HISTORY_SELECTION");
  let selected = eligible[0];
  if (explicit === "") {
    let latestCreated = -Infinity, ambiguous = false;
    for (const artifact of eligible) {
      const created = historyCreationTime(artifact, now);
      if (created > latestCreated) { selected = artifact; latestCreated = created; ambiguous = false; }
      else if (created === latestCreated) ambiguous = true;
    }
    requirePublication(!ambiguous, "PUBLICATION_HISTORY_SELECTION");
  }
  const runId = String(selected.workflow_run.id), revision = selected.workflow_run.head_sha;
  return { ...releaseArtifact(selected, runId, repositoryId, revision, now), runId, revision, name: selected.name };
}

async function sourceFile(api, path, revision) {
  const file = await api.request(`/contents/${path}?ref=${revision}`);
  requirePublication(file.type === "file" && file.encoding === "base64" && typeof file.content === "string"
    && Number.isSafeInteger(file.size) && file.size > 0 && file.size <= 1024 * 1024, "PUBLICATION_SOURCE_FILE");
  const raw = Buffer.from(file.content.replace(/\n/g, ""), "base64");
  requirePublication(raw.length === file.size, "PUBLICATION_SOURCE_FILE");
  return raw;
}

export function releaseNotes(changelog, selectedVersion, repository, source) {
  let notes;
  try { notes = releaseNotesSection(changelog, selectedVersion).body; }
  catch { requirePublication(false, "PUBLICATION_SOURCE_NOTES"); }
  return notes.replace(/\]\((?![a-z]+:|#)([^\s)]+)\)/gi,
    (_match, path) => `](https://github.com/${repository}/blob/${source}/${path})`);
}

async function sourceDocumentation(api, selectedVersion, revision, packageVersion) {
  try {
    const raw = await sourceFile(api, documentationCataloguePath, revision), catalogue = parseReleaseCatalogue(raw);
    const records = new Map(await Promise.all(catalogue.releases.map(async entry => [entry.version,
      (await sourceFile(api, `docs/reference/release-${entry.version}.md`, revision)).toString("utf8")])));
    const selected = admitReleaseDocumentation(resolveReleaseCatalogue(catalogue, records), selectedVersion, revision, packageVersion);
    return { catalogueSha256: sha256(raw), recordSha256: selected.recordSha256 };
  } catch { requirePublication(false, "PUBLICATION_SOURCE_DOCUMENTATION"); }
}

/** Exact generated-output success is a pre-tag gate, separate from repository checks. */
async function websiteCheck(api, revision, repositoryId) {
  const workflow = ".github/workflows/website-checks.yml";
  const runs = await releasePreparationPages(api,
    `/actions/workflows/${encodeURIComponent(workflow)}/runs?branch=main&event=push&head_sha=${revision}`, "workflow_runs");
  const matches = runs.filter(run => run.head_sha === revision && run.path === workflow && run.head_branch === "main"
    && run.event === "push" && run.status === "completed" && run.conclusion === "success"
    && String(run.repository?.id) === repositoryId && String(run.head_repository?.id) === repositoryId);
  requirePublication(matches.length === 1, "PUBLICATION_WEBSITE_CHECKS_INVALID");
  const run = matches[0];
  const jobs = await releasePreparationPages(api, `/actions/runs/${run.id}/attempts/${run.run_attempt}/jobs`, "jobs");
  const website = jobs.filter(job => job.name === "website" && job.status === "completed" && job.conclusion === "success"
    && job.head_sha === revision && job.run_id === run.id);
  requirePublication(website.length === 1 && ["Verify emitted links, diagrams and runtime bytes", "Check versioned documentation in desktop and mobile browsers"]
    .every(name => website[0].steps?.some(step => step.name === name && step.status === "completed" && step.conclusion === "success")),
  "PUBLICATION_WEBSITE_CHECKS_INVALID");
  return { revision, runId: String(run.id), attempt: String(run.run_attempt) };
}

async function sourceCheck(api, revision, repositoryId) {
  const runs = await releasePreparationPages(api,
    `/actions/workflows/${encodeURIComponent(sourceWorkflow)}/runs?branch=main&event=push&head_sha=${revision}`, "workflow_runs");
  const matches = runs.filter(run => run.head_sha === revision && run.path === sourceWorkflow && run.head_branch === "main"
    && run.event === "push" && run.status === "completed" && run.conclusion === "success"
    && String(run.repository?.id) === repositoryId && String(run.head_repository?.id) === repositoryId);
  requirePublication(matches.length === 1, "PUBLICATION_SOURCE_CHECKS_INVALID");
  return { revision, runId: String(matches[0].id), attempt: String(matches[0].run_attempt) };
}

async function sourceChecks(api, revisions, repositoryId) {
  const results = await Promise.allSettled([...new Set(revisions)].map(revision => sourceCheck(api, revision, repositoryId)));
  const failure = results.find(result => result.status === "rejected");
  if (failure) throw failure.reason;
  return results.map(result => result.value);
}

async function preparationState(environment, clock) {
  requirePublication(environment.TABGRAD_PUBLICATION_ENABLED === "true"
    && environment.TABGRAD_PUBLICATION_CONFIRMATION === "release-publication", "PUBLICATION_DISABLED");
  const profile = admitPublicationPolicy(Buffer.from(environment.TABGRAD_RELEASE_POLICY_JSON ?? ""),
    environment.TABGRAD_RELEASE_POLICY_SHA256, clock());
  requirePublication([undefined, "", "false", "true"].includes(environment.TABGRAD_RELEASE_PREPARE_ONLY), "PUBLICATION_PREPARATION_INTENT");
  const prepareOnly = environment.TABGRAD_RELEASE_PREPARE_ONLY === "true";
  requirePublication(!prepareOnly || profile.schemaVersion === 3, "PUBLICATION_TAG_POLICY_REQUIRED");
  const intent = environment.TABGRAD_RELEASE_VERSION ?? "", source = environment.TABGRAD_RELEASE_SOURCE ?? "";
  if (profile.schemaVersion === 1) {
    requirePublication(intent === "" && source === "" && !environment.TABGRAD_RELEASE_TAG && !environment.TABGRAD_TAG_OBJECT
      && !environment.TABGRAD_TAG_CONTROLLER_RUN, "PUBLICATION_MIXED_EPOCHS"); return { legacy: true };
  }
  requirePublication(version(intent) && commit(source) && !environment.TABGRAD_PUBLICATION_PLAN_JSON
    && !environment.TABGRAD_PUBLICATION_PLAN_SHA256 && !environment.TABGRAD_PUBLICATION_NOTES
    && !environment.TABGRAD_PUBLICATION_QUALIFICATION_JSON, "PUBLICATION_PREPARATION_INTENT");
  const tag = environment.TABGRAD_RELEASE_TAG ?? "", object = environment.TABGRAD_TAG_OBJECT ?? "";
  const recovery = tag !== "" || object !== "" || Boolean(environment.TABGRAD_TAG_CONTROLLER_RUN);
  requirePublication(!recovery || (!prepareOnly && profile.schemaVersion === 3 && !environment.TABGRAD_TAG_CONTROLLER_RUN
    && tag === `v${intent}` && commit(object) && id(environment.TABGRAD_RELEASE_HISTORY_ARTIFACT)
    && id(environment.TABGRAD_RELEASE_PRODUCER_RUN) && id(environment.TABGRAD_RELEASE_PHYSICAL_COMMENT)),
  "PUBLICATION_RECOVERY_INTENT");
  const repository = environment.GITHUB_REPOSITORY, context = publicationContext(environment);
  requirePublication(typeof repository === "string" && /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(repository), "PUBLICATION_PREPARATION_CONTEXT");
  const evidence = Buffer.from(environment.TABGRAD_RELEASE_QUALIFICATION_JSON ?? "");
  requirePublication(sha256(evidence) === profile.operationalEvidence.sha256, "PUBLICATION_OPERATIONAL_EVIDENCE_UNAVAILABLE");
  return { legacy: false, profile, version: intent, source, repository, context, prepareOnly, recovery: recovery ? object : null };
}

/** No provider write, npm identity, artifact execution or approval. */
export async function selectReleaseInputs(root, environment, { clock = Date.now, api: suppliedApi } = {}) {
  if (environment.TABGRAD_TAG_REQUEST_RUN) {
    requirePublication(!environment.TABGRAD_RELEASE_VERSION && !environment.TABGRAD_RELEASE_SOURCE
      && ["TABGRAD_PUBLICATION_PLAN_JSON", "TABGRAD_PUBLICATION_PLAN_SHA256", "TABGRAD_PUBLICATION_NOTES", "TABGRAD_PUBLICATION_QUALIFICATION_JSON",
        "TABGRAD_RELEASE_PRODUCER_RUN", "TABGRAD_RELEASE_HISTORY_ARTIFACT", "TABGRAD_RELEASE_PHYSICAL_COMMENT"].every(key => !environment[key])
      && environment.TABGRAD_RELEASE_PREPARE_ONLY !== "true", "PUBLICATION_MIXED_EPOCHS");
    return selectTagCandidate(root, environment, { clock, api: suppliedApi });
  }
  const state = await preparationState(environment, clock);
  if (state.legacy) return { mode: "legacy" };
  requirePublication(isAbsolute(root), "PUBLICATION_PREPARATION_ROOT");
  const { profile, context, repository, source } = state;
  const api = suppliedApi ?? publicationGithub({ repository, token: environment.GH_TOKEN, readOnly: true });
  const start = new Date(clock()).toISOString();
  await observePublicationPreparation({ api, profile, context, repository, clock,
    window: { start, deadline: profile.operationalEvidence.expiresAt } });
  const current = await api.request(`/actions/runs/${context.runId}`);
  const owner = profile.maintainers.find(actor => actor.id === String(current.actor?.id));
  requirePublication(owner !== undefined, "PUBLICATION_PREPARATION_OWNER");
  const metadata = JSON.parse(await sourceFile(api, "package.json", source));
  requirePublication(metadata.version === state.version && metadata.private !== true
    && typeof metadata.name === "string", "PUBLICATION_DRAFT_SOURCE_MISMATCH");
  const notes = releaseNotes((await sourceFile(api, "CHANGELOG.md", source)).toString(), state.version, repository, source);
  const documentation = await sourceDocumentation(api, state.version, source, metadata.version);
  const websiteChecks = await websiteCheck(api, source, profile.repositoryId);
  const explicit = environment.TABGRAD_RELEASE_PRODUCER_RUN ?? "";
  requirePublication(explicit === "" || id(explicit), "PUBLICATION_PRODUCER_SELECTION");
  const runs = explicit ? [await api.request(`/actions/runs/${explicit}`)]
    : await releasePreparationPages(api, `/actions/workflows/${encodeURIComponent(producerWorkflow)}/runs?branch=main&event=workflow_dispatch&status=success&head_sha=${source}`, "workflow_runs");
  const producer = selectReleaseProducer(runs, source, profile.repositoryId, explicit);
  const artifacts = await releasePreparationPages(api, `/actions/runs/${producer.id}/artifacts`, "artifacts");
  const outputs = {};
  for (const [key, kind] of [["data", "data"], ["proofs", "proofs"], ["corroboration", "verification"]]) {
    const matches = artifacts.filter(a => a.name === `tabgrad-producer-${kind}-${producer.id}-1`);
    requirePublication(matches.length === 1, "PUBLICATION_PREPARATION_ARTIFACT");
    outputs[key] = releaseArtifact(matches[0], String(producer.id), profile.repositoryId, source, clock());
  }
  const history = selectReleaseHistory(await releasePreparationPages(api, "/actions/artifacts", "artifacts"),
    profile.repositoryId, environment.TABGRAD_RELEASE_HISTORY_ARTIFACT ?? "", clock());
  if (state.recovery) {
    await corroborateRecoveryRun(api, history, profile);
    await observeRecoveryTag(api, `v${state.version}`, source, state.recovery);
    requirePublication(await api.request(`/releases/tags/v${state.version}`, { absent: true }) === null,
      "PUBLICATION_RECOVERY_RELEASE_PRESENT");
  }
  const head = await api.request(`/git/ref/${profile.record.ref.slice(5)}`);
  requirePublication(head.ref === profile.record.ref && head.object?.type === "commit" && commit(head.object.sha), "PUBLICATION_RECORD_HEAD");
  const checks = await sourceChecks(api, [source, context.revision], profile.repositoryId);
  const issue = environment.TABGRAD_RECEIPT_ISSUE;
  requirePublication(id(issue), "PUBLICATION_PHYSICAL_CHANNEL_REQUIRED");
  const selection = { schemaVersion: 1, publisher: { revision: context.revision, runId: context.runId, attempt: context.attempt },
    source, version: state.version, name: metadata.name, owner: owner.ownerSha256, notesSha256: sha256(Buffer.from(notes)), start,
    producerRun: String(producer.id), outputs, history, recordHead: head.object.sha, sourceChecks: checks,
    issue, physicalComment: environment.TABGRAD_RELEASE_PHYSICAL_COMMENT ?? "", prepareOnly: state.prepareOnly, documentation, websiteChecks,
    ...(state.recovery ? { recovery: state.recovery } : {}) };
  await mkdir(root, { mode: 0o700 });
  await writeFile(join(root, "selection.json"), canonicalBytes(selection), { flag: "wx", mode: 0o600 });
  return { mode: "intent", data_id: outputs.data.id, proofs_id: outputs.proofs.id, verification_id: outputs.corroboration.id,
    producer_run: selection.producerRun, history_id: history.id, history_run: history.runId };
}

/** Resolve the selected transport after the optional ready artifact has been received. */
export async function activateReleaseInputs(root, environment, options = {}) {
  if (environment.TABGRAD_TAG_REQUEST_RUN) return activateTagCandidate(root, environment, options);
  const state = await preparationState(environment, options.clock ?? Date.now);
  if (state.legacy) return { mode: "legacy" };
  const s = JSON.parse(await publicationFile(join(root, "selection.json"), 65536));
  requirePublication(s.publisher.runId === state.context.runId && s.publisher.revision === state.context.revision
    && s.source === state.source && s.version === state.version && s.prepareOnly === state.prepareOnly
    && (s.recovery ?? null) === state.recovery, "PUBLICATION_PREPARATION_CHANGED");
  return { mode: "intent", data_id: s.outputs.data.id, proofs_id: s.outputs.proofs.id,
    verification_id: s.outputs.corroboration.id, producer_run: s.producerRun, history_id: s.history.id, history_run: s.history.runId };
}

async function readPreparationRecord(root, history, profile, expectedHead, replay, recovery) {
  const source = await publicationHistoryInput(root, join(root, "initial-history"), history);
  const evidence = join(root, "preparation-evidence");
  await transferPublicationHistory(source, evidence);
  if (recovery) {
    const closure = canonicalBytes(recoveryClosure(recovery, history));
    await writeFile(join(evidence, sha256(closure) + ".json"), closure, { flag: "wx", mode: 0o600 });
  }
  const config = await publicationRecordConfig(evidence, profile);
  const journal = await replay({ command: "read", config, expectedHead });
  requirePublication(journal.head === expectedHead && journal.checkpoint.blockingUnresolvedCalls === 0
    && journal.checkpoint.conflictingCalls === 0, "PUBLICATION_RECORD_BLOCKED");
  if (!recovery) requirePublication(journal.checkpoint.activeOperation === null, "PUBLICATION_RECORD_BLOCKED");
  return { journal, config };
}

export async function composeReleaseInputs(root, environment, { clock = Date.now, api: suppliedApi, registry: suppliedRegistry,
  replay = releaseRecord } = {}) {
  const state = await preparationState(environment, clock);
  requirePublication(!state.legacy, "PUBLICATION_MIXED_EPOCHS");
  const { profile, context, repository } = state;
  const api = suppliedApi ?? publicationGithub({ repository, token: environment.GH_TOKEN, readOnly: true });
  const s = JSON.parse(await publicationFile(join(root, "selection.json"), 65536));
  requirePublication(s.source === state.source && s.version === state.version && s.prepareOnly === state.prepareOnly && s.publisher.revision === context.revision
    && s.publisher.runId === context.runId && s.publisher.attempt === context.attempt
    && (s.recovery ?? null) === state.recovery, "PUBLICATION_PREPARATION_CHANGED");
  const metadata = JSON.parse(await sourceFile(api, "package.json", state.source));
  const notes = releaseNotes((await sourceFile(api, "CHANGELOG.md", state.source)).toString(), state.version, repository, state.source);
  const documentation = await sourceDocumentation(api, state.version, state.source, metadata.version);
  const websiteChecks = await websiteCheck(api, state.source, profile.repositoryId);
  requirePublication(canonicalBytes(documentation).equals(canonicalBytes(s.documentation))
    && canonicalBytes(websiteChecks).equals(canonicalBytes(s.websiteChecks)), "PUBLICATION_PREPARATION_CHANGED");
  const current = await api.request(`/actions/runs/${context.runId}`);
  requirePublication(metadata.name === s.name && metadata.version === s.version && metadata.private !== true
    && s.notesSha256 === sha256(Buffer.from(notes)) && profile.maintainers.some(actor => actor.id === String(current.actor?.id) && actor.ownerSha256 === s.owner),
  "PUBLICATION_PREPARATION_CHANGED");
  const data = join(root, "data"), verification = join(root, "verification");
  const candidate = readProducerInventory(await publicationFile(join(data, "candidate.json"), 2 * 1024 * 1024));
  requirePublication(candidate.name === s.name && candidate.version === s.version && candidate.sourceRevision === s.source,
    "PUBLICATION_DRAFT_SOURCE_MISMATCH");
  const proofPlan = JSON.parse(await publicationFile(join(verification, "plan.json"), 65536));
  delete proofPlan.client.path;
  requirePublication(proofPlan.identity.runId === s.producerRun && proofPlan.identity.sourceRevision === s.source,
    "PUBLICATION_PRODUCER_SELECTION");
  const producer = JSON.parse(await publicationFile(join(data, "producer.json"), 65536));
  const expiry = [profile.operationalEvidence.expiresAt, s.history.expiresAt, ...Object.values(s.outputs).map(a => a.expiresAt)];
  const deadline = new Date(Math.min(...expiry.map(Date.parse), ...(state.recovery
    ? [Date.parse(s.start) + 60 * 60 * 1000] : [Date.parse(producer.expiresAt), Date.parse(proofPlan.expiresAt)]))).toISOString();
  await observePublicationPreparation({ api, profile, context, repository, clock, window: { start: s.start, deadline } });
  const inventorySha = sha256(await readFile(join(data, "candidate.json")));
  const prefix = `tabgrad-release-qualification ${s.producerRun}/1 ${inventorySha}\n`;
  const comments = s.physicalComment ? [await api.request(`/issues/comments/${id(s.physicalComment) ? s.physicalComment : "invalid"}`)]
    : await api.pages(`/issues/${s.issue}/comments`);
  const matches = comments.filter(c => (!s.physicalComment || String(c.id) === s.physicalComment)
    && typeof c.body === "string" && c.body.startsWith(prefix)
    && c.issue_url === `https://api.github.com/repos/${repository}/issues/${s.issue}`
    && profile.maintainers.some(actor => actor.id === String(c.user?.id) && actor.ownerSha256 === s.owner));
  requirePublication(matches.length === 1, "PUBLICATION_PHYSICAL_EVIDENCE_REQUIRED");
  const comment = matches[0], gpu = JSON.parse(comment.body.slice(prefix.length));
  const cpu = JSON.parse(await publicationFile(join(data, "qualification.json"), 4 * 1024 * 1024));
  const qualification = [cpu, gpu];
  const registry = suppliedRegistry ?? publicationRegistry();
  let predecessor, recovery;
  if (state.recovery) {
    const observation = JSON.parse(await publicationFile(join(root, "initial-history/role-result.json"), 65536));
    recovery = await recoveryFromObservation(api, state.recovery, s.recordHead, observation);
    const { journal, config } = await readPreparationRecord(root, s.history, profile, s.recordHead, replay, recovery);
    requirePublication(journal.checkpoint.activeOperation === null
      || journal.head === recovery.originalHead, "PUBLICATION_RECOVERY_RECORD");
    predecessor = await recoveryPredecessor(journal, config, recovery, s.history);
    await registry.inspect(predecessor.old, predecessor.outcome === "verified-no-effect" ? "before" : "after");
  }

  const beforeNpm = predecessor?.outcome === "verified-no-effect";
  const before = beforeNpm ? predecessor.old.npm.before
    : recovery ? { package: "existing", version: "matching", channel: s.version }
      : await registry.startingState(candidate.name, candidate.version, "latest");
  const tagged = state.prepareOnly || Boolean(recovery);
  const draft = { schemaVersion: tagged ? 3 : 1, owner: s.owner, window: { start: s.start, deadline },
    candidate: { name: s.name, version: s.version, sourceRevision: s.source },
    producer: { verification: proofPlan, ...s.outputs },
    publisher: { repository, workflow: profile.workflow, revision: context.revision,
      clientSha256: profile.clients.npm, githubClientSha256: profile.clients.controller },
    npm: { registry: "https://registry.npmjs.org/", channel: "latest", access: "public", mode: recovery && !beforeNpm ? "observe" : "oidc", before },
    github: { repository, tag: `v${s.version}`, latest: true, prerelease: false, before: { tagRevision: tagged ? s.source : null, releaseId: null },
      assets: [["archive", candidate.tarball.path], ["inventory", "candidate.json"], ["archive-proof", "archive-proof.json"],
        ["inventory-proof", "inventory-proof.json"], ["evidence", "producer-evidence.json"], ["checksums", "release-checksums.txt"]]
        .map(([kind, name]) => ({ kind, name })) },
    qualification: { browsers: ["Chrome", "Firefox"], gpu: true, ...(tagged ? { registryGpu: false } : {}) },
    continuation: predecessor ? { operation: predecessor.before.operation, evidenceSha256: predecessor.closureSha256,
      proofAsOf: predecessor.proofAsOf } : null, ...(tagged ? { website: profile.tagDelivery.website } : {}) };
  if (recovery) requirePublication(predecessor.old.owner === s.owner, "PUBLICATION_RECOVERY_PREDECESSOR");
  await mkdir(join(root, "input"), { mode: 0o700 });
  await writeFile(join(root, "input/notes.md"), notes, { flag: "wx", mode: 0o600 });
  await writeFile(join(root, "input/qualification.json"), canonicalBytes(qualification), { flag: "wx", mode: 0o600 });
  await writeFile(join(root, "draft.json"), canonicalBytes(draft), { flag: "wx", mode: 0o600 });
  const prepared = await preparePublicationPlan(root, join(root, "composed"), clock);
  const plan = JSON.parse(await readFile(join(root, "composed/input/plan.json")));
  validatePublicationQualification(qualification, candidate, plan);
  if (predecessor) requireRecoveryPreservation(plan, predecessor);
  const execution = { schemaVersion: recovery ? 3 : 1, planSha256: prepared.planSha256, publisher: s.publisher,
    sourceChecks: s.sourceChecks, history: s.history, recordHead: s.recordHead,
    physical: { issue: s.issue, commentId: String(comment.id), sha256: sha256(Buffer.from(comment.body)) },
    ...(recovery ? { recovery } : {}) };
  const policy = resolvePublicationExecution(profile, execution, plan, context, clock());
  await corroboratePublicationExecution({ api, policy, execution, plan, context, initial: true, clock });
  await observePublicationPrecheck({ api, policy, plan, context, activeJobName: "precheck-publication", clock });
  await observePublicationProducer(api, plan); await api.prerequisites(plan);
  if (!recovery) await readPreparationRecord(root, policy.history, policy, execution.recordHead, replay);
  await writeFile(join(root, "composed/input/execution.json"), canonicalBytes(execution), { flag: "wx", mode: 0o600 });
  for (const name of ["plan.json", "notes.md", "qualification.json", "producer-evidence.json", "release-checksums.txt", "execution.json"]) {
    await cp(join(root, "composed/input", name), join(root, "input", name));
  }
  return { plan_sha256: prepared.planSha256, mode: state.prepareOnly ? "prepared" : plan.npm.mode };
}

/** Exact single-line Actions handoff; data values are not shell or workflow source. */
export async function writeReleasePreparationOutputs(result, environment) {
  if (environment.GITHUB_OUTPUT) for (const [key, value] of Object.entries(result)) {
    requirePublication(/^[a-z_][a-z0-9_]*$/.test(key) && typeof value === "string" && !/[\r\n]/.test(value), "PUBLICATION_OUTPUT_INVALID");
    await appendFile(environment.GITHUB_OUTPUT, `${key}=${value}\n`);
  }
}

async function main() {
  const [command, root] = process.argv.slice(2);
  requirePublication(process.argv.length === 4 && ["select", "activate", "compose"].includes(command), "PUBLICATION_PREPARATION_USAGE");
  requirePublication(process.execArgv.length === 0 && ["NODE_OPTIONS", "NODE_PATH", "NODE_EXTRA_CA_CERTS", "NODE_USE_ENV_PROXY"]
    .every(key => !process.env[key]) && process.env.NODE_TLS_REJECT_UNAUTHORIZED !== "0", "PUBLICATION_PROCESS_PROFILE");
  requirePublication(process.env.TABGRAD_PUBLICATION_ENABLED === "true"
    && process.env.TABGRAD_PUBLICATION_CONFIRMATION === "release-publication", "PUBLICATION_DISABLED");
  const profile = admitPublicationPolicy(Buffer.from(process.env.TABGRAD_RELEASE_POLICY_JSON ?? ""), process.env.TABGRAD_RELEASE_POLICY_SHA256);
  if ([2, 3].includes(profile.schemaVersion)) requirePublication(process.version === "v22.12.0"
    && sha256(await readFile(process.execPath)) === profile.clients.controller, "PUBLICATION_RECIPE_RUNTIME");
  process.env.GIT_ASKPASS = fileURLToPath(new URL("./release-record-askpass.mjs", import.meta.url));
  if (process.env.GH_TOKEN) process.env.GITHUB_TOKEN = process.env.GH_TOKEN;
  const result = command === "select" ? await selectReleaseInputs(root, process.env)
    : command === "activate" ? await activateReleaseInputs(root, process.env) : await composeReleaseInputs(root, process.env);
  await writeReleasePreparationOutputs(result, process.env);
  process.stdout.write(`${JSON.stringify(result)}\n`);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  try { await main(); }
  catch (error) { process.stdout.write(`${JSON.stringify({ status: "failed", code: error.code ?? "PUBLICATION_PREPARATION_FAILED" })}\n`); process.exitCode = 1; }
}
