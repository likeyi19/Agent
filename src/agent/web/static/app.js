"use strict";

// Browser storage holds display conveniences. Session generations and history
// are reconstructed from Agent whenever a session is opened or a turn completes.
const STORAGE_KEY = "agent.web.presentation.v1";
const RECENT_SESSIONS_KEY = "agent.web.recent-sessions.v1";
const RESOURCE_STORAGE_KEY = "agent.web.selected-resource.v1";
const MULTI_RESOURCE_STORAGE_KEY = "agent.web.selected-resources.v1";
const MAX_SELECTED_RESOURCES = 8;
const POLL_INTERVAL_MS = 2000;
const TERMINAL_STATES = new Set([
  "answered", "clarification", "navigated", "succeeded", "failed", "cancelled",
  "interrupted", "unavailable", "stale", "activated", "planned",
]);
const element = (id) => document.getElementById(id);
const state = {
  session: null, models: [], activeTurn: null, submission: null, initializing: true,
  durableTurnIds: new Set(),
  posting: false, opening: false, timer: null, epoch: 0, pollEpoch: 0,
  viewedRevisionId: null, revision: null, revisionEpoch: 0,
  evidenceEpoch: 0, evidence: null, artifactUrl: null, artifactEpoch: 0,
  attachments: [], attachmentSession: null, restoringAttachments: false,
  attachmentPicker: "attachment", referenceQuestion: null,
  resources: [], resourcesEnabled: false, uploadMaxBytes: null, upload: null,
  selectedResourceIds: [],
  parameterEditor: null, clusterRefinementDraft: null, requestOptions: null, optionsEpoch: 0,
  fastqMembers: [], fastqCompletion: null,
  inputSets: [],
  scientificFiles: new Map(),
  artifactPreview: false,
};

class ApiError extends Error {
  constructor(code, message, status = 0) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

function readConveniences() {
  try {
    const value = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || "{}");
    return value && typeof value === "object" ? value : {};
  } catch (_) {
    return {};
  }
}

function recentSessions() {
  try {
    const rows = JSON.parse(localStorage.getItem(RECENT_SESSIONS_KEY) || "[]");
    return Array.isArray(rows) ? rows.filter((r) => r && typeof r.id === "string"
      && r.id.length > 0 && r.id.length <= 256 && typeof r.label === "string").slice(0, 30) : [];
  } catch (_) { return []; }
}

function writeRecentSessions(rows) {
  try { localStorage.setItem(RECENT_SESSIONS_KEY, JSON.stringify(rows)); } catch (_) {}
}

function rememberSession(view, add) {
  const rows = recentSessions();
  const previous = rows.find((r) => r.id === view.session_id);
  if (!view.conversation_title && previous) {
    writeRecentSessions(rows.filter((r) => r.id !== view.session_id));
  } else if (view.conversation_title && (previous || add)) {
    const row = {id: view.session_id, label: view.conversation_title};
    if (add) writeRecentSessions([row, ...rows.filter((r) => r.id !== row.id)].slice(0, 30));
    else if (previous.label !== row.label) writeRecentSessions(rows.map((r) => r === previous ? row : r));
  }
  renderRecentSessions();
}

function renderRecentSessions() {
  const rows = recentSessions();
  const select = element("recent-sessions");
  const prompt = document.createElement("option");
  prompt.value = ""; prompt.textContent = rows.length ? "Open a recent conversation…" : "No recent conversations";
  select.replaceChildren(prompt, ...rows.map((r) => {
    const option = document.createElement("option");
    const duplicate = rows.some((other) => other !== r && other.label === r.label);
    option.value = r.id;
    option.textContent = duplicate ? `${r.label.slice(0, 72)} · ${r.id.slice(0, 8)}` : r.label.slice(0, 80);
    option.title = r.id;
    return option;
  }));
  select.value = rows.some((row) => row.id === state.session?.session_id) ? state.session.session_id : "";
  element("clear-recent-sessions").disabled = !rows.length;
}

function saveConveniences() {
  if (state.initializing) return;
  const value = {
    sessionId: state.session ? state.session.session_id : "",
    profileId: element("model-choice").value,
    polledTurnId: state.activeTurn ? state.activeTurn.turn_id : "",
    draft: element("utterance").value,
    inputSetId: element("input-choice").value,
    viewedRevisionId: state.session && state.viewedRevisionId !== state.session.active_revision_id ? state.viewedRevisionId : null,
    workspacePanel: element("research-layout").dataset.panel,
  };
  try { sessionStorage.setItem(STORAGE_KEY, JSON.stringify(value)); } catch (_) {}
}

async function api(path, method = "GET", body = null) {
  let response;
  try {
    response = await fetch(`/api/v1${path}`, {
      method, credentials: "same-origin", cache: "no-store",
      headers: body === null ? {} : { "Content-Type": "application/json" },
      body: body === null ? undefined : JSON.stringify(body),
    });
  } catch (_) {
    throw new ApiError("CONNECTION_UNAVAILABLE", "Agent could not be reached. Your submitted turn ID is retained for polling or an exact retry.");
  }
  let data;
  try { data = await response.json(); } catch (_) {
    throw new ApiError("RESPONSE_UNAVAILABLE", "Agent returned an unreadable response.", response.status);
  }
  if (!response.ok) {
    const error = data && data.error;
    throw new ApiError(error && error.code || "HTTP_ERROR",
      error && error.message || "Agent could not complete this request.", response.status);
  }
  return data;
}

function sessionPath(sessionId) {
  return `/sessions/${encodeURIComponent(sessionId)}`;
}

function turnPath(sessionId, turnId) {
  return `${sessionPath(sessionId)}/turns/${encodeURIComponent(turnId)}`;
}

function revisionPath(sessionId, revisionId) {
  return `${sessionPath(sessionId)}/revisions/${encodeURIComponent(revisionId)}`;
}

function showError(error) {
  const banner = element("client-error");
  banner.textContent = error ? errorText(error, state.activeTurn?.language || state.session?.language) : "";
  banner.hidden = !error;
}

function errorText(error, language) {
  return `${error.code || "CLIENT_ERROR"}: ${preparationText(language, error.message)}`;
}

function terminal(turn) {
  return Boolean(turn.response) || TERMINAL_STATES.has(turn.status);
}

function checkpointText(turn) {
  const wording = (text) => preparationText(turn.language, text);
  return `${wording("Turn")} ${turn.turn_id} · ${wording(statusLabel(turn.status, turn.response?.kind,
    turn.revision_id, turn.run_id, turn.steps))}${turn.profile_id ? ` · ${turn.profile_id}` : ""}`;
}

function shortIdentity(value) {
  // Compact labels are display only; requests and expanded metadata keep full IDs.
  return value.length > 16 ? `${value.slice(0, 8)}…${value.slice(-4)}` : value;
}

function messageNode(label, text, className) {
  const message = document.createElement("div");
  message.className = `message ${className}`;
  const title = document.createElement("div");
  title.className = "message-label";
  title.textContent = label;
  const content = document.createElement("p");
  content.className = "message-text";
  // Persisted assistant wording is displayed exactly, without HTML or Markdown
  // interpretation. Neither historical text nor browser state is evidence.
  content.textContent = text;
  message.append(title, content);
  return message;
}

function guidanceNode(guidance, language) {
  const section = document.createElement("section");
  const wording = (text) => preparationText(language, text);
  section.className = "guidance";
  const heading = document.createElement("h3");
  heading.textContent = wording("Suggested analyses");
  section.append(heading);
  for (const candidate of guidance.candidates) {
    const card = document.createElement("div");
    card.className = "guidance-candidate";
    card.dataset.candidateId = candidate.candidate_id;
    const title = document.createElement("h3");
    title.textContent = `${wording("Option")} ${candidate.option}`;
    const rationale = document.createElement("p");
    rationale.textContent = candidate.text;
    const metadata = document.createElement("span");
    metadata.className = "candidate-metadata";
    metadata.textContent = `${candidate.capability} · Candidate ${candidate.candidate_id} · Origin turn ${candidate.origin_turn_id}`;
    card.append(title, rationale);
    const context = document.createElement("p");
    context.className = "muted small";
    context.textContent = candidate.base_revision_id ? `Captured revision: ${candidate.base_revision_id}` : "Captured revision metadata was not stored in this historical display.";
    const diagnostics = document.createElement("details");
    diagnostics.dataset.detailKey = `candidate:${candidate.candidate_id}`;
    const diagnosticsLabel = document.createElement("summary");
    diagnosticsLabel.textContent = preparationText(language, "Details");
    diagnosticsLabel.dataset.actionKey = `candidate-details:${candidate.candidate_id}`;
    diagnostics.append(diagnosticsLabel, metadata, context, textList(candidate.limitations));
    card.append(diagnostics);
    if (candidate.readiness) {
      const readiness = document.createElement("details");
      readiness.dataset.detailKey = `readiness:${candidate.candidate_id}`;
      const readinessLabel = document.createElement("summary");
      readinessLabel.dataset.actionKey = `readiness-details:${candidate.candidate_id}`;
      readinessLabel.textContent = wording("Analysis requirements");
      const rows = document.createElement("dl");
      rows.className = "revision-summary";
      rows.replaceChildren(...summaryRows([
        ["Readiness", candidate.readiness.readiness],
        ["Registered", candidate.readiness.capability_registered],
        ["Request scope", candidate.readiness.request_scope],
        ["Evidence handles", candidate.readiness.accepted_evidence_handles.join(", ")],
        ["Required ports", candidate.readiness.required_ports_without_supplied_request_source.join(", ")],
        ["Required parameters", candidate.readiness.required_scientific_parameters.join(", ")],
        ["Explicit inputs", candidate.readiness.explicit_request_source_choices.join(", ")],
      ]));
      readiness.append(readinessLabel, rows);
      card.append(readiness);
    } else {
      const readiness = document.createElement("p");
      readiness.className = "muted small";
      readiness.textContent = "Readiness metadata was not stored for this historical candidate.";
      diagnostics.append(readiness);
    }
    const action = document.createElement("button");
    action.className = "guidance-select";
    action.dataset.actionKey = `guidance:${candidate.candidate_id}`;
    action.type = "button";
    action.textContent = wording("Start this analysis");
    action.addEventListener("click", () => {
      submitRequest(`${action.textContent} · ${title.textContent}`, candidate.origin_turn_id, null,
        {origin_turn_id: candidate.origin_turn_id, candidate_id: candidate.candidate_id});
    });
    card.append(action);
    section.append(card);
  }
  if (guidance.limitations.length) {
    const details = document.createElement("details");
    const label = document.createElement("summary"); label.textContent = wording("Guidance scope");
    details.append(label, textList(guidance.limitations)); section.append(details);
  }
  return section;
}

function textList(values) {
  const list = document.createElement("ul");
  list.className = "compact-list";
  for (const value of values || []) {
    const item = document.createElement("li");
    item.textContent = value;
    list.append(item);
  }
  return list;
}

function summaryRows(rows) {
  const nodes = [];
  for (const [label, value] of rows) {
    const name = document.createElement("dt");
    name.textContent = label;
    const content = document.createElement("dd");
    content.textContent = value === null || value === undefined ? "Unavailable" : String(value);
    nodes.push(name, content);
  }
  return nodes;
}

function formatBytes(bytes) {
  if (!Number.isSafeInteger(bytes) || bytes < 0) return "";
  const units = ["B", "KiB", "MiB", "GiB"];
  const index = bytes ? Math.min(3, Math.floor(Math.log(bytes) / Math.log(1024))) : 0;
  return `${Number((bytes / 1024 ** index).toFixed(1))} ${units[index]}`;
}

function resultLabel(revisionId) {
  const index = state.session ? state.session.revisions.findIndex((r) => r.revision_id === revisionId) : -1;
  const language = state.session?.language;
  return index < 0 ? preparationText(language, "Result outside available history")
    : `${preparationText(language, state.session.history_truncated ? "Recent result" : "Result")} ${index + 1}`;
}

function showWorkspacePanel(panel, focus = false) {
  element("research-layout").dataset.panel = panel;
  element("show-conversation").setAttribute("aria-pressed", String(panel === "conversation"));
  element("show-results").setAttribute("aria-pressed", String(panel === "results"));
  if (focus) {
    const target = element(panel === "results" ? "scientific-details" : "utterance");
    target.focus({ preventScroll: true });
  }
  saveConveniences();
}

function renderResultNavigation() {
  const hasResults = Boolean(state.session?.revisions.length);
  element("research-layout").classList.toggle("has-results", hasResults);
  element("result-navigation").hidden = !hasResults;
  element("show-results").disabled = !hasResults;
  if (!hasResults) showWorkspacePanel("conversation");
}

function showResult(revisionId) {
  showWorkspacePanel("results");
  element("artifact-panel").open = true;
  loadRevision(revisionId);
  element("scientific-details").focus({ preventScroll: true });
}

function renderRevisionHistory() {
  const revisions = state.session ? state.session.revisions : [];
  const current = preparationText(state.session?.language, "Current");
  element("result-choice").disabled = !revisions.length;
  element("result-choice").replaceChildren(...revisions.map((revision) => {
    const option = document.createElement("option");
    option.value = revision.revision_id;
    option.textContent = `${resultLabel(revision.revision_id)}${revision.is_active ? ` · ${current}` : ""}`;
    return option;
  }));
  element("result-choice").value = state.viewedRevisionId || state.session?.active_revision_id || "";

}

function clearArtifactView() {
  state.artifactEpoch += 1;
  if (state.artifactUrl) URL.revokeObjectURL(state.artifactUrl);
  state.artifactUrl = null;
  element("artifact-viewer").hidden = true;
  element("figure-description").hidden = true;
  element("figure-full-size").hidden = true;
  element("figure-content").hidden = true;
  element("figure-content").removeAttribute("src");
  element("artifact-view-error").hidden = true;
}

function clearRevisionView() {
  state.revisionEpoch += 1;
  state.evidenceEpoch += 1;
  state.revision = null;
  state.evidence = null;
  state.viewedRevisionId = null;
  const wording = (text) => preparationText(state.session?.language, text);
  element("result-method").textContent = wording("Results");
  clearArtifactView();
  element("revision-view").hidden = true;
  element("scientific-empty").hidden = false;
  element("scientific-empty").textContent = wording("Your accepted results will appear here. Start with a question or attach data in the conversation.");
  updateControls();
}

async function loadRevision(revisionId) {
  if (!state.session) return;
  const sessionId = state.session.session_id;
  const epoch = state.epoch;
  const revisionEpoch = ++state.revisionEpoch;
  const previousOutput = state.revision?.revision_id === revisionId ? element("evidence-output").value : null;
  if (state.viewedRevisionId !== revisionId) element("scientific-panel").scrollTop = 0;
  state.evidenceEpoch += 1;
  state.revision = null;
  state.evidence = null;
  state.viewedRevisionId = revisionId;
  state.artifactPreview = false;
  element("result-choice").value = revisionId;
  renderResultNavigation();
  saveConveniences();
  clearArtifactView();
  element("revision-view").hidden = true;
  element("scientific-empty").hidden = false;
  element("scientific-empty").textContent = preparationText(state.session.language, "Loading results…");
  updateControls();
  try {
    const revision = await api(revisionPath(sessionId, revisionId));
    if (epoch !== state.epoch || revisionEpoch !== state.revisionEpoch) return;
    state.revision = revision;
    renderRevision(revision);
    if (previousOutput && revision.evidence_outputs.includes(previousOutput)) element("evidence-output").value = previousOutput;
    renderResultSelection();
  } catch (error) {
    if (epoch !== state.epoch || revisionEpoch !== state.revisionEpoch) return;
    element("scientific-empty").textContent = `${error.code}: ${error.message}`;
  }
  updateControls();
}

function renderRevisionContext(revision) {
  const wording = (text) => preparationText(revision.language, text);
  element("result-heading").textContent = `${resultLabel(revision.revision_id)} · ${wording(revision.is_active ? "Current" : "Earlier result")} · ${wording(statusLabel(revision.status))}`;
  element("result-heading").title = revision.revision_id;

}

function renderResultMethods(revision, wording) {
  const steps = new Map((revision.steps || []).map((step) => [step.step_id, step]));
  const origins = {
    accepted_argument: "Accepted argument", accepted_effective: "Accepted and effective",
    recorded_effective: "Recorded effective value", recorded_invocation: "Recorded invocation",
    automatic: "Selected by ASW", retained_fitted: "Retained fitted value",
    explicit: "Explicit value", native_default: "Recorded native default",
    agent_selected: "Selected by Agent",
  };
  const contextLabels = {n_cells: "Cells", n_features: "Features", n_peaks: "Peaks",
    input_barcodes: "QC input barcodes", output_barcodes: "QC retained barcodes",
    n_branches: "N branches", levels_reached: "Levels reached", terminal_populations: "Terminal populations",
    method: "Annotation method", marker_reference: "Marker reference", activity_function: "Gene Activity function",
    activity_use_x: "Gene Activity use_x"};
  const scope = element("methods-scope");
  scope.textContent = wording("Execution steps for this revision");
  if (revision.parent_revision_id) scope.textContent += " · " + wording("Earlier operations remain in their own results");
  const methods = [], provenance = [];
  for (const method of revision.methods || []) {
    const step = steps.get(method.step_id);
    if (!step) continue;
    const operation = step.tool_name === "call_scATAC_peaks" ? "MACS3 callpeak" : step.function_name || step.tool_name;
    const item = document.createElement("li");
    item.dataset.stepId = step.step_id;
    const disclosure = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = operation + " · " + wording(readableLabel(step.status.toLowerCase()));
    disclosure.append(summary);
    const values = document.createElement("dl"); values.className = "step-parameters";
    for (const [key, value] of Object.entries(method.context)) {
      const label = document.createElement("dt"); label.textContent = wording(contextLabels[key] || readableLabel(key));
      const row = document.createElement("dd"); row.textContent = String(value);
      values.append(label, row);
    }
    for (const parameter of method.parameters) {
      const label = document.createElement("dt"); label.textContent = parameter.name;
      const row = document.createElement("dd");
      const value = document.createElement("code"); value.textContent = JSON.stringify(parameter.value);
      const origin = document.createElement("span"); origin.className = "muted small";
      origin.textContent = wording(origins[parameter.origin] || parameter.origin);
      row.append(value, origin);
      if (Object.hasOwn(parameter, "accepted_argument")) {
        const accepted = document.createElement("span"); accepted.className = "accepted-argument muted small";
        accepted.textContent = wording("Accepted argument") + " · " + JSON.stringify(parameter.accepted_argument);
        row.append(accepted);
      }
      values.append(label, row);
    }
    if (!method.parameters.length) {
      const missing = document.createElement("p"); missing.className = "muted small";
      missing.textContent = wording("No parameters recorded for this step.");
      disclosure.append(missing);
    }
    if (values.childElementCount) disclosure.append(values);
    item.append(disclosure); methods.push(item);

    const detail = document.createElement("details");
    const title = document.createElement("summary"); title.textContent = operation + " · " + step.step_id;
    detail.append(title);
    detail.addEventListener("toggle", () => {
      if (!detail.open || detail.childElementCount !== 1) return;
      detail.append(evidenceValueNode(method.provenance));
      const hierarchy = revision.scientific_artifacts?.find((file) =>
        file.source_step?.run_id === revision.run_id && file.source_step.step_id === step.step_id
        && file.filename === "hierarchy.json" && file.artifact_type === "scientific_annotation");
      if (hierarchy) detail.append(scientificFileNode(state.session.session_id, hierarchy, revision.language));
    });
    provenance.push(detail);
  }
  element("result-operations").replaceChildren(...methods);
  const technical = element("step-provenance");
  technical.hidden = !provenance.length;
  technical.open = false;
  element("step-provenance-rows").replaceChildren(...provenance);
}

function renderRevision(revision) {
  const wording = (text) => preparationText(revision.language, text);
  element("scientific-empty").hidden = true;
  element("revision-view").hidden = false;
  renderRevisionContext(revision);
  renderResultMethods(revision, wording);
  const groups = revision.result_groups || [];
  element("detail-comparison").replaceChildren(...[["", wording("Same result")],
    ...groups.map((group) => [group.canonical_output, wording(group.label)])].map(([value, label]) => {
      const option = document.createElement("option"); option.value = value; option.textContent = label; return option;
    }));
  element("evidence-output").replaceChildren(...revision.evidence_outputs.map((output) => {
    const group = groups.find((g) => g.outputs.some((entry) => entry.name === output));
    const field = group?.outputs.find((entry) => entry.name === output)?.field;
    const option = document.createElement("option");
    option.value = output;
    option.textContent = group ? `${wording(group.label)} · ${wording(readableLabel(field))} (${output})` : output;
    return option;
  }));
  element("evidence-output").disabled = !revision.evidence_outputs.length;
  element("load-evidence").disabled = !revision.evidence_outputs.length;
  element("result-method").textContent = wording("Results");
  element("result-facts").textContent = wording("No accepted summary is available.");
  element("evidence-content").replaceChildren();
  element("detail-content").replaceChildren();
  element("detail-form").hidden = true;
  element("detail-subject").value = "";
  if (!revision.evidence_outputs.length) {
    element("evidence-content").textContent = wording("Accepted evidence is unavailable for these output names.");
  }
}

function artifactPath(sessionId, revisionId, handle, turnId = null) {
  const owner = revisionId === null ? turnPath(sessionId, turnId) : revisionPath(sessionId, revisionId);
  return `${owner}/artifacts/${encodeURIComponent(handle)}`;
}

function distinctFigureArtifacts(artifacts) {
  const seen = new Set();
  return artifacts.filter((artifact) => {
    const key = artifact.figure ? `${artifact.revision_id}:${artifact.figure.manifest_sha256}:${artifact.figure.figure_id}`
      : `${artifact.revision_id}:${artifact.turn_id}:${artifact.handle}`;
    if (seen.has(key)) return false;
    seen.add(key); return true;
  });
}

// Display association uses the published source references, never captured base
// context, filenames, prose, cell counts or the currently active revision.
function presentationChoices() {
  if (!state.revision || !state.session) return [];
  const revisionId = state.revision.revision_id;
  return state.session.turns.flatMap((turn) => {
    const entry = state.scientificFiles.get(JSON.stringify([state.session.session_id, turn.turn_id, turn.revision_id]));
    if (!entry) return [];
    const presentations = entry.presentations.filter((artifact) => artifact.turn_id === turn.turn_id
      && artifact.revision_id === null && artifact.figure?.sources.some((source) =>
        ["coordinates", "qc"].includes(source.role) && source.output?.revision_id === revisionId));
    const artifacts = entry.artifacts.filter((artifact) => {
      if (artifact.artifact_type !== "scientific_composition" || artifact.turn_id !== turn.turn_id) return false;
      const contents = artifact.contents || {};
      return [contents.measurement, ...(contents.observations || []), ...(contents.representations || [])]
        .some((source) => source?.accepted_output?.revision_id === revisionId);
    });
    return presentations.length || artifacts.length ? [{turn, presentations, artifacts}] : [];
  });
}

function resultFigureArtifacts(group = null, presentation = null) {
  if (presentation?.presentations.length) {
    return distinctFigureArtifacts([...presentation.presentations, ...state.revision.artifacts.filter((a) => a.figure)]);
  }
  const names = group ? new Set(group.outputs.map((o) => o.name)) : null;
  const matching = state.revision.artifacts.filter((artifact) => artifact.figure
    && artifact.artifact_type === "analysis_figure"
    && (!names || artifact.figure.output_names.some((name) => names.has(name))));
  return distinctFigureArtifacts(matching);
}

function annotationLevelLabel(level, language) {
  return level === "final" ? (language ? preparationText(language, "Final annotation") : "Final annotation")
    : language === "zh" ? "第 " + level + " 层" : "Level " + level;
}

function figureTitles(artifacts, language) {
  const names = new Map(), counts = new Map();
  const wording = (text) => language ? preparationText(language, text) : text;
  for (const artifact of artifacts) {
    if (artifact.artifact_type !== "analysis_figure") continue;
    const figure = artifact.figure;
    const title = [wording(figure ? readableLabel(figure.kind) : "Analysis figure")];
    if (figure?.kind === "annotation_umap" && figure.annotation_level != null) {
      title.push(annotationLevelLabel(figure.annotation_level, language));
    }
    const field = figure?.sources?.find((source) => source.role === "categories")?.field;
    if (figure?.kind === "umap_categorical" && field) title.push(field);
    if (figure?.activity?.genes?.length === 1) title.push(figure.activity.genes[0]);
    const name = title.join(" · ");
    names.set(artifact.handle, name);
    counts.set(name, (counts.get(name) || 0) + 1);
  }
  for (const artifact of artifacts) {
    const name = names.get(artifact.handle);
    if (name && (!artifact.figure || counts.get(name) > 1)) {
      names.set(artifact.handle, name + " · " + shortIdentity(artifact.handle));
    }
  }
  return names;
}

function loadScientificPreview(image, url) {
  if (!image.isConnected) return;
  return new Promise(resolve => {
    image.addEventListener("load", resolve, {once: true});
    image.addEventListener("error", resolve, {once: true});
    image.src = url;
  });
}

function resultFigureGallery(artifacts, language = null, titles = figureTitles(artifacts, language)) {
  if (!artifacts.length) return null;
  const wording = (text) => language ? preparationText(language, text) : text;
  const section = document.createElement("section"); section.className = "result-figures";
  const heading = document.createElement("h3"); heading.textContent = wording("Figures");
  section.append(heading);
  const captions = {
    regulatory_sequence_attribution: "Signed nucleotide contributions on a common axis for the selected cell groups. Grey spans mark unencoded bases.",
    regulatory_motif_annotation: "Shading marks candidate windows. Bottom bars mark the aligned segment of the first reported Tomtom match. The report contains every match.",
    qc_metrics: "Saved native QC measurements and recorded producer populations. Missing values are explicit; profiles are not recomputed after filtering. Thresholds describe the selected filtering result.",
    annotation_composition: "Final cell_type_final labels may be inherited from an ancestor. Current-round annotation_status retains ambiguous or unresolved evidence; inherited labels are not independent confident subtype assignments. Branch IDs identify computational populations, not biological truth.",
    marker_activity_dot: "Accepted Gene Activity: color = log1p(mean Gene Activity), size = fraction activity > 0. Representative positive native markers; accessibility-derived activity, not measured RNA expression or independent validation.",
    marker_activity_heatmap: "Color = log1p(mean accepted Gene Activity). Representative positive native markers; accessibility-derived activity, not measured RNA expression. Bounded groups and genes are named on the plot.",
    annotation_hierarchy: "Accepted branch relationships and actual stopping outcomes. Computational subdivisions are not independently validated cell types.",
    marker_activity_umap: "Color = log1p(Gene Activity), without additional normalization. All cells use the same accepted UMAP. Accessibility-derived activity is not measured RNA expression. Native markers can help inspect candidate annotations and within-cluster heterogeneity; they are dependent evidence, not independent biological validation.",
    annotation_umap: "Accepted UMAP colored by hierarchical annotations using exact original-source ancestry and ordered cells. Final labels may be inherited; annotation_status retains current-round evidence. Gray = unassigned. Coordinates were reused.",
    umap_leiden: "UMAP colored by accepted native clustering groups. Separation is descriptive, not independent validation of cell identity.",
    umap_coordinates: "Accepted UMAP coordinates. No cluster or cell-type assignment is implied by this coordinate plot.",
    umap_categorical: "Accepted UMAP coordinates colored by the recorded categorical field. Supplied or predicted labels are not independent validation.",
    clustering_metrics: "Clustering agreement with the recorded reference labels. Interpretation depends on the reference's provenance and independence.",
  };
  const overlays = artifacts.filter((a) => a.figure.kind === "annotation_umap" && a.figure.annotation_level != null);
  const levels = new Set(overlays.map((a) => a.figure.annotation_level));
  const choices = new Map(overlays.map((a) =>
    [a.handle, levels.size === overlays.length ? String(a.figure.annotation_level) : a.handle]));
  const selected = overlays.find((a) => a.figure.annotation_level === "final") || overlays[0];
  const overlayCards = [];
  if (overlays.length > 1) {
    const label = document.createElement("label"); label.textContent = wording("Annotation level") + " ";
    const select = document.createElement("select"); select.setAttribute("aria-label", wording("Annotation level"));
    for (const artifact of overlays) {
      const option = document.createElement("option"); option.value = choices.get(artifact.handle);
      option.textContent = titles.get(artifact.handle);
      select.append(option);
    }
    select.value = choices.get(selected.handle);
    select.addEventListener("change", () => {
      for (const [card, handle] of overlayCards) card.hidden = choices.get(handle) !== select.value;
    });
    label.append(select); section.append(label);
  }
  // Serialize requests within this gallery. A pending request for a previous
  // Revision must not delay the current gallery's first preview.
  let nextPreview = Promise.resolve();
  for (const artifact of artifacts) {
    const card = document.createElement("figure");
    const title = document.createElement("h4"); title.textContent = titles.get(artifact.handle) || artifact.title;
    const image = document.createElement("img"); image.className = "analysis-figure";
    image.loading = "lazy"; image.alt = title.textContent;
    const path = artifact.source_step?.figure_kind ? scientificArtifactPath : artifactPath;
    const url = `/api/v1${path(state.session.session_id, artifact.revision_id, artifact.handle, artifact.turn_id)}`;
    if (artifact.source_step?.figure_kind) {
      image.loading = "eager";
      nextPreview = nextPreview.then(() => loadScientificPreview(image, url));
    } else image.src = url;
    const caption = document.createElement("figcaption"); caption.className = "small";
    caption.textContent = wording(captions[artifact.figure.kind] || "Published figure. See source details below.");
    if (artifact.figure.ambiguous_marker_count > 0) {
      const count = artifact.figure.ambiguous_marker_count;
      caption.textContent += language === "zh" ? ` 已省略 ${count} 个重名标志，因为原生排名无法唯一确定特征列。详情见完整标志证据。`
        : ` ${count} repeated selected names omitted because native ranks do not identify a unique feature column; see the complete marker evidence.`;
    }
    if (artifact.figure.compatible_umap_available === false) caption.textContent += " " + wording("No compatible accepted UMAP was available for this publication.");
    image.addEventListener("error", () => {
      image.hidden = true;
      caption.textContent = wording("Figure preview unavailable. Download the saved PNG to inspect it; no analysis was rerun.");
    });
    if (overlays.length > 1 && choices.has(artifact.handle)) {
      overlayCards.push([card, artifact.handle]); card.hidden = artifact.handle !== selected.handle;
    }
    card.append(title, image, caption); section.append(card);
  }
  return section;
}

function sequenceResultGallery(revision, language) {
  const toolNames = ["interpret_regulatory_sequences", "annotate_regulatory_motifs"];
  const groups = revision.result_groups || [];
  const attribution = groups.find(group => group.tool === toolNames[0]);
  const motif = groups.find(group => group.tool === toolNames[1]);
  if (!attribution && !motif) return null;

  const wording = value => preparationText(language, value);
  const make = (tag, label, cls) => {
    const node = document.createElement(tag);
    if (label) node.textContent = wording(label);
    if (cls) node.className = cls;
    return node;
  };
  const options = (select, items) => {
    select.replaceChildren(...items.map(([value, label]) => new Option(label, value)));
  };
  const selectField = (name, select) => {
    const label = make("label", null, "sequence-control");
    label.append(make("span", name), select);
    return label;
  };
  const sessionId = state.session.session_id;
  const evidencePath = `${revisionPath(sessionId, revision.revision_id)}/evidence`;
  const query = (group, fields) => new URLSearchParams({output_name: group.canonical_output, ...fields});
  const detail = async (group, section, fields = {}) => {
    const data = await api(`${evidencePath}?${query(group, {detail_section: section, ...fields})}`);
    const fact = data.detail?.find(item => item.field === section && item.status === "available");
    if (!fact) throw new Error(wording("Accepted sequence detail is unavailable."));
    return fact.value;
  };
  const imageUrl = (group, fields) => `/api/v1${evidencePath}/sequence-image?${query(group, fields)}`;
  const root = make("section", null, "sequence-results");
  const controls = make("div", null, "sequence-controls");
  const dna = make("select"), group = make("select");
  const dnaField = selectField("DNA record", dna);
  const groupField = selectField("Cell group", group);
  controls.append(dnaField, groupField);
  const tabs = make("div", null, "sequence-tabs");
  const viewNames = [
    ...(attribution ? [["attribution", "Attribution"]] : []),
    ...(motif ? [["motifs", "Motif matches"]] : []),
  ];
  let mode = motif ? "motifs" : "attribution";
  let profiles = [], motifProfiles = [], request = 0;
  const content = make("div", null, "sequence-content");
  const stateText = make("p", "Loading accepted sequence results…", "muted small");
  root.append(make("h3", "Regulatory sequence results"), controls, tabs, stateText, content);
  const buttons = new Map(viewNames.map(([key, label]) => {
    const button = make("button", label, "secondary");
    button.type = "button";
    button.addEventListener("click", () => { mode = key; refreshGroups(); render(); });
    tabs.append(button);
    return [key, button];
  }));

  const overlaps = value => value ? `${value.chrom}:${value.start.toLocaleString()}–${value.end.toLocaleString()} (${value.strand})` : "—";
  const span = value => value ? `[${value[0]}, ${value[1]})` : "—";
  const appendFigure = (target, owner, matches, viewId, title) => {
    const provided = matches[0];
    if (!provided && !viewId) return;
    const figure = make("figure", null, "sequence-profile");
    const image = make("img", null, "analysis-figure");
    const caption = make("figcaption");
    const heading = make("strong", provided?.source_step?.sequence_view?.title || title);
    const url = provided
      ? `/api/v1${scientificArtifactPath(sessionId, provided.revision_id, provided.handle, provided.turn_id)}`
      : imageUrl(owner, {view_id: viewId});
    const link = make("a", "Download PNG");
    link.href = provided ? url : imageUrl(owner, {view_id: viewId, download: "true"});
    link.download = provided?.filename || "attribution-view.png";
    const links = make("span", null, "sequence-figure-links");
    links.append(link);
    if (provided && viewId) {
      const rebuild = make("a", "Rebuild view");
      rebuild.href = imageUrl(owner, {view_id: viewId});
      rebuild.target = "_blank";
      rebuild.rel = "noopener";
      links.append(rebuild);
    }
    caption.append(heading, links);
    image.alt = heading.textContent;
    image.addEventListener("error", () => {
      image.hidden = true;
      figure.append(make("p", "This saved figure is unavailable.", "muted small"));
    }, {once: true});
    figure.append(caption, image);
    target.append(figure);
    image.src = url;
  };

  const displayMatches = (target, row, token) => {
    const panel = make("div", null, "sequence-matches");
    const status = make("p", null, "sequence-match-status");
    const preview = make("div", null, "sequence-alignment");
    const results = make("div", null, "sequence-match-table");
    panel.append(status, preview, results);
    target.append(panel);
    if (!row.reported_matches) {
      status.textContent = wording("No matches met the recorded reporting rule for this candidate.");
      return;
    }

    let offset = 0;
    const pages = async () => {
      const data = await detail(motif, "motif_matches", {candidate: row.id, limit: "8", offset: String(offset)});
      if (token !== request || !panel.isConnected) return;
      status.textContent = `${offset+1}–${offset+data.records.length} / ${data.total_records} · ${wording("Native report order")}`;
      const table = make("table");
      const head = make("thead"), headers = make("tr");
      for (const label of ["TF and accession", "P-value", "E-value", "Q-value", "Overlap"]) {
        const th = make("th", label); th.scope = "col"; headers.append(th);
      }
      head.append(headers);
      const tbody = make("tbody");
      const rowButtons = [];
      const inspect = (match, selected) => {
        rowButtons.forEach(button => button.setAttribute("aria-pressed", String(button === selected)));
        preview.replaceChildren(make("strong", `${match.tf || match.accession} · ${match.accession}`),
          make("p", `${wording("Aligned sequence segment")} ${span(match.aligned_sequence_span)} · ${overlaps(match.aligned_genomic_overlap)}`),
          make("p", `${wording("Tomtom orientation")} ${match.orientation} · ${wording("Optimal offset")} ${match.optimal_offset} · Q ${match.q_value}`));
        if (match.alignment_available) {
          const image = make("img");
          image.alt = `${match.accession} ${wording("native Tomtom alignment")}`;
          image.src = imageUrl(motif, {alignment: match.order});
          const download = make("a", "Download native alignment");
          download.href = imageUrl(motif, {alignment: match.order, download: "true"});
          preview.append(image, download);
        }
      };
      for (const match of data.records) {
        const tr = make("tr");
        const link = make("button", `${match.tf || match.accession} · ${match.accession}`, "sequence-match-button");
        link.type = "button";
        link.addEventListener("click", () => inspect(match, link));
        rowButtons.push(link);
        const cell = make("td"); cell.append(link);
        tr.append(cell, make("td", match.p_value), make("td", match.e_value),
          make("td", match.q_value), make("td", `${match.overlap} bp`));
        tbody.append(tr);
      }
      table.append(head, tbody);
      const pager = make("div", null, "sequence-pages");
      for (const [label, direction, disabled] of [["Previous", -8, offset === 0],
          ["Next", 8, offset+data.records.length >= data.total_records]]) {
        const button = make("button", label, "secondary");
        button.type = "button"; button.disabled = disabled;
        button.addEventListener("click", () => { offset += direction; pages().catch(showDetailError); });
        pager.append(button);
      }
      results.replaceChildren(table, pager);
      if (data.records.length) inspect(data.records[0], rowButtons[0]);
    };
    const showDetailError = error => { if (panel.isConnected) status.textContent = error.message; };
    pages().catch(showDetailError);
  };

  const render = async () => {
    const token = ++request;
    content.replaceChildren();
    for (const [key, button] of buttons) button.setAttribute("aria-pressed", String(key === mode));
    const owner = mode === "attribution" ? attribution : motif;
    const selected = (mode === "attribution" ? profiles : motifProfiles).find(item => item.id === group.value);
    const files = (revision.scientific_artifacts || []).filter(file => file.source_step?.sequence_view &&
      file.source_step?.output_names?.includes(owner.canonical_output));
    const sequenceFiles = files.filter(file => (file.source_step.sequence_view.sequence_id || "") === dna.value);
    const chosen = sequenceFiles.filter(file => (file.source_step.sequence_view.attribution_id || "") === group.value)
      .sort((a, b) => a.filename.localeCompare(b.filename, undefined, {numeric: true}));
    if (mode === "attribution") {
      const name = selected?.group || wording("Aligned attribution");
      appendFigure(content, owner, chosen, selected?.id || dna.value, name);
      content.append(make("p", group.value
        ? "Individual vertical scale. Values retain their recorded signs and magnitudes."
        : "Groups share a vertical scale and an aligned sequence axis. Choose one group for its individual scale.", "muted small"));
      return;
    }
    const anchor = make("div");
    const showOverview = index => {
      anchor.replaceChildren();
      const file = chosen[index];
      appendFigure(anchor, motif, file ? [file] : [], file?.filename || selected?.id || "native-overview",
        selected?.group || wording("Attribution and candidate windows"));
      if (chosen.length < 2) return;
      const pager = make("div", null, "sequence-pages");
      pager.append(make("span", `${wording("Candidate overview")} ${index+1} / ${chosen.length}`));
      for (const [label, delta, disabled] of [["Previous overview", -1, index === 0],
          ["Next overview", 1, index+1 === chosen.length]]) {
        const button = make("button", label, "secondary");
        button.type = "button"; button.disabled = disabled;
        button.onclick = () => showOverview(index + delta);
        pager.append(button);
      }
      anchor.append(pager);
    };
    showOverview(0);
    content.append(anchor);
    try {
      const data = await detail(motif, "motif_candidates", selected ? {subject: selected.id, limit: "16"} : {limit: "16"});
      if (token !== request || !root.isConnected) return;
      const rule = data.reporting_rule;
      content.append(make("p", `Tomtom · ${rule.distance} · ${wording("Reporting rule")} ${rule.metric} ≤ ${rule.threshold}`, "sequence-reporting-rule"));
      content.append(make("p", "Rows report motif similarity. P, E and Q values describe statistical support for the match. Binding and regulatory activity require experimental evidence.", "muted small"));
      if (!data.total_records) {
        content.append(make("p", "No informative candidate peaks were published for this profile."));
        return;
      }
      const candidate = make("select"), description = make("p", null, "sequence-candidate-description"), matches = make("div");
      const pages = make("div", null, "sequence-pages");
      content.append(selectField("Candidate window", candidate), description, matches, pages);
      const loadPage = async offset => {
        const page = offset ? await detail(motif, "motif_candidates",
          {...(selected ? {subject: selected.id} : {}), offset: String(offset), limit: "16"}) : data;
        if (token !== request || !candidate.isConnected) return;
        options(candidate, page.records.map(row => [row.id,
          `${row.id}${row.mode ? ` · ${wording(row.mode === "activator" ? "Positive" : "Negative")}` : ""} · ${row.reported_matches} ${wording("reported matches")}`]));
        candidate.onchange = () => {
          const row = page.records.find(value => value.id === candidate.value);
          description.textContent = row.start === undefined ? (row.query || row.id) :
            `${wording("Window")} ${span([row.start, row.end])} · ${overlaps(row.genomic_overlap)} · ${row.query}`;
          matches.replaceChildren();
          displayMatches(matches, row, token);
        };
        candidate.onchange();
        pages.replaceChildren();
        if (page.total_records > 16) {
          for (const [label, shift, disabled] of [["Previous candidates", -16, offset === 0],
              ["Next candidates", 16, offset + page.records.length >= page.total_records]]) {
            const button = make("button", label, "secondary");
            button.type = "button"; button.disabled = disabled;
            button.onclick = () => loadPage(offset + shift).catch(error => { stateText.textContent = error.message; });
            pages.append(button);
          }
        }
      };
      await loadPage(0);
    } catch (error) {
      if (token === request) content.append(make("p", error.message, "muted small"));
    }
  };
  const refreshGroups = () => {
    const records = mode === "attribution" ? profiles : motifProfiles;
    const lastDNA = dna.value;
    const sequences = new Map(records.map(row => [row.sequence_id, row.label]));
    options(dna, [...sequences]);
    if (sequences.has(lastDNA)) dna.value = lastDNA;
    dnaField.hidden = !sequences.size;
    const items = records.filter(row => row.sequence_id === dna.value);
    const last = group.value;
    const choices = items.map(row => [row.id, row.group]);
    if (mode === "attribution" && choices.length > 1) choices.unshift(["", wording("Aligned groups")]);
    options(group, choices);
    if (choices.some(([key]) => key === last)) group.value = last;
    groupField.hidden = !choices.length;
  };
  dna.addEventListener("change", () => { refreshGroups(); render(); });
  group.addEventListener("change", render);
  Promise.all([
    attribution ? detail(attribution, "attribution_profiles", {limit: "16"}) : null,
    motif ? detail(motif, "motif_candidates", {limit: "8"}) : null,
  ]).then(async ([profilePage, motifPage]) => {
    for (let page = profilePage; page; ) {
      profiles.push(...page.records);
      if (!root.isConnected || profiles.length >= page.total_records) break;
      page = await detail(attribution, "attribution_profiles", {limit: "16", offset: String(profiles.length)});
    }
    for (let page = motifPage; page; ) {
      motifProfiles.push(...page.profiles);
      if (!root.isConnected || motifProfiles.length >= page.total_profiles) break;
      page = await detail(motif, "motif_candidates", {limit: "8", offset: String(motifProfiles.length)});
    }
    if (!root.isConnected) return;
    if (attribution && motif && profiles.length) mode = "attribution";
    refreshGroups();
    stateText.remove();
    await render();
  }).catch(error => { stateText.textContent = error.message; });
  return root;
}

function workflowSummaryFacts(groups) {
  const rows = new Map();
  const byHandle = new Map(groups.map((group) => [group.handle, group]));
  const derivesFrom = (group, ancestor) => {
    const pending = [...(group.derived_from || [])], seen = new Set();
    while (pending.length) {
      const handle = pending.pop();
      if (handle === ancestor) return true;
      if (seen.has(handle)) continue;
      seen.add(handle);
      pending.push(...(byHandle.get(handle)?.derived_from || []));
    }
    return false;
  };
  const add = (field, label, value, source) => {
    const key = JSON.stringify([field, value]);
    if (!rows.has(key)) rows.set(key, {field, label, value, sources: []});
    const row = rows.get(key);
    if (!row.sources.includes(source)) row.sources.push(source);
  };
  const populations = groups.flatMap((group) => {
    const parameters = group.evidence?.facts.find((f) => f.field === "parameters" && f.status === "available")?.value;
    const population = parameters?.population;
    return population?.stage === "native_cell_filter" ? [{group, population}] : [];
  });
  for (const {group, population} of populations) {
    if (typeof population.input_barcodes === "number") add("input_barcodes", "QC input barcodes", population.input_barcodes, group.label);
    if (typeof population.output_barcodes === "number") add("retained_barcodes", "QC retained barcodes", population.output_barcodes, group.label);
  }
  for (const group of groups) {
    for (const fact of group.evidence?.facts || []) {
      if (!group.summary_fields.includes(fact.field) || fact.status !== "available" || typeof fact.value !== "number") continue;
      if (fact.field === "n_features" && fact.value === 0) continue;
      if (fact.field === "n_cells" && populations.some(({group: filter, population}) =>
        (group.handle === filter.handle || derivesFrom(group, filter.handle) || derivesFrom(filter, group.handle))
        && [population.input_barcodes, population.output_barcodes].includes(fact.value))) continue;
      add(fact.field, group.evidence.field_labels[fact.field] || readableLabel(fact.field), fact.value, group.label);
    }
  }
  return [...rows.values()];
}

function renderResultSelection() {
  if (!state.revision) return;
  const language = state.revision.language;
  const wording = (text) => language ? preparationText(language, text) : text;
  state.evidenceEpoch += 1;
  const groups = state.revision.result_groups || [];
  const presentations = presentationChoices();
  const presentation = {presentations: presentations.flatMap((p) => p.presentations), artifacts: presentations.flatMap((p) => p.artifacts)};
  const retained = new Set(state.revision.retained_outputs || []);
  const visible = groups.filter((g) => g.outputs.some((o) => !retained.has(o.name)));
  element("result-method").textContent = wording("Results");
  const nodes = [];
  const technicalNodes = [];
  const limitations = [];
  limitations.push(...(state.revision.result?.scientific?.limitations || []));
  const summaryFacts = workflowSummaryFacts(visible);
  if (summaryFacts.length) {
    const values = document.createElement("dl"); values.className = "result-values workflow-summary";
    for (const fact of summaryFacts) {
      const name = document.createElement("dt"); name.textContent = wording(fact.label);
      const value = document.createElement("dd"); value.append(evidenceValueNode(fact.value));
      if (fact.sources.length > 1) value.title = `Recorded for ${fact.sources.length} accepted outputs: ${fact.sources.join("; ")}. Equal counts alone do not establish shared cells.`;
      values.append(name, value);
    }
    nodes.push(values);
  }
  limitations.push(...visible.flatMap((group) => group.summary_limitations || []));
  limitations.push(...visible.flatMap((group) => group.evidence?.limitations || []));
  if (limitations.length) {
    const record = document.createElement("details");
    const title = document.createElement("summary"); title.textContent = wording("Evidence scope & technical qualifications");
    const text = document.createElement("p"); text.textContent = [...new Set(limitations)].map(wording).join(" ");
    record.append(title, text); technicalNodes.push(record);
  }
  const artifacts = distinctFigureArtifacts([...presentation.presentations, ...state.revision.artifacts]);
  const figureNames = figureTitles(artifacts, language);
  const figures = resultFigureArtifacts(null, presentation);
  const sourceKey = (run, step, name) => JSON.stringify([run, step, name]);
  const shown = new Set(figures.flatMap(({figure}) => (figure?.sources || [])
    .filter(source => source.role === "native_scientific_figure")
    .map(source => sourceKey(source.output.run_id, source.output.step_id, figure.figure_id))));
  for (const file of state.revision.scientific_artifacts || []) {
    const key = sourceKey(file.source_step?.run_id, file.source_step?.step_id, file.filename);
    if (file.source_step?.figure_kind && file.source_step.run_id === state.revision.run_id && !shown.has(key)) {
      figures.push({...file, figure: {kind: file.source_step.figure_kind}});
      shown.add(key);
    }
  }
  const sequenceGallery = sequenceResultGallery(state.revision, language);
  const sequenceKinds = new Set(["regulatory_sequence_attribution", "regulatory_motif_annotation"]);
  const gallery = resultFigureGallery(figures.filter(file => !sequenceGallery || !sequenceKinds.has(file.figure?.kind)),
    language, figureNames);
  element("result-figures").replaceChildren(...[sequenceGallery, gallery].filter(Boolean));
  for (const group of visible) {
    const section = document.createElement("section");
    section.className = "scientific-result";
    const heading = document.createElement("h3");
    const fn = group.evidence?.facts.find((f) => f.field === "function_name" && f.status === "available");
    heading.textContent = fn?.value || wording(group.label);
    if (!group.factual_report) section.append(heading);
    if (group.evidence?.facts.some((f) => f.field === "n_features" && f.value === 0 && f.status === "available")) {
      const context = document.createElement("p"); context.className = "muted small";
      context.textContent = wording("This native observation stage has no feature matrix yet. Its feature count describes this step, not the final count matrix.");
      section.append(context);
    }
    if (group.factual_report) {
      section.append(scientificReportNode(group.factual_report));
    }
    if (group.evidence) {
      const view = group.evidence;
      const facts = (group.factual_report ? [] : group.summary_fields)
        .flatMap((field) => view.facts.filter((fact) => fact.field === field))
        .filter((fact) => !summaryFacts.some((shown) => shown.field === fact.field && shown.value === fact.value));
      const values = document.createElement("dl"); values.className = "result-values";
      for (const fact of facts) {
        const label = document.createElement("dt"); label.textContent = wording(view.field_labels[fact.field] || readableLabel(fact.field));
        const value = document.createElement("dd");
        if (fact.status !== "available") value.textContent = `${fact.status}: ${fact.reason || "No accepted value"}`;
        else if (["branch_summary", "population_summary", "metrics"].includes(fact.field)) {
          const preview = fact.value;
          value.append(evidenceValueNode(preview));
          if (fact.field === "branch_summary") {
            const note = document.createElement("p"); note.className = "muted small";
            note.textContent = wording("Recorded branch summary; omitted branches do not establish absence. Full results remain available in downloads.");
            value.append(note);
          }
        } else if (fact.value !== null && typeof fact.value === "object") {
          const records = document.createElement("details");
          records.open = fact.field === "score_examples";
          const summary = document.createElement("summary"); summary.textContent = wording("Structured accepted records");
          const preview = fact.field === "score_examples" && Array.isArray(fact.value)
            ? fact.value.map(({sequence_id, condition, mean, fold_std, fold_0, fold_1, fold_3}) =>
                ({sequence_id, condition, mean, fold_std, fold_0, fold_1, fold_3})) : fact.value;
          records.append(summary, evidenceValueNode(preview)); value.append(records);
        } else value.append(evidenceValueNode(fact.value));
        values.append(label, value);
      }
      if (values.childElementCount) section.append(values);
      if (!group.factual_report && group.summary_fields.length
          && !view.facts.some((fact) => group.summary_fields.includes(fact.field))) {
        const empty = document.createElement("p");
        empty.textContent = `${wording("Summary")}: ${view.reason || view.status}. ${wording("See accepted fields in details.")}`;
        section.append(empty);
      }
      if (view.coverage.length) section.append(...evidenceFactNodes(view.coverage.filter((fact) =>
        !facts.some((shown) => shown.field === fact.field)), view.field_labels || {}));
    } else {
      const omitted = document.createElement("p");
      omitted.textContent = wording("Summary omitted from this bounded view. Select an accepted field in details to read it.");
      section.append(omitted);
    }
    if (group.factual_report || section.childElementCount > 1) nodes.push(section);
  }
  element("result-qualifications").replaceChildren(...technicalNodes);
  element("result-facts").replaceChildren(...nodes);
  if (!nodes.length) element("result-facts").textContent = wording("Accepted summary unavailable. Detailed historical outputs remain accessible.");
  state.evidence = null;
  element("evidence-content").textContent = wording("Select an accepted field to inspect its exact value and provenance.");
  element("detail-section").replaceChildren();
  element("detail-form").hidden = true;
  element("detail-content").replaceChildren();
  renderArtifacts({...state.revision, artifacts,
    scientific_artifacts: [...presentation.artifacts, ...(state.revision.scientific_artifacts || [])]},
    element("artifact-inventory"), figureNames);
  if (!state.artifactPreview) clearArtifactView();
}

function scientificArtifactPath(sessionId, revisionId, handle, turnId = null) {
  const owner = revisionId === null ? turnPath(sessionId, turnId) : revisionPath(sessionId, revisionId);
  return `${owner}/scientific-artifacts/${encodeURIComponent(handle)}`;
}

function supportedScientificFile(artifact) {
  // The application validates the closed descriptors. Wording and file-purpose
  // policies belong there, shared by the conversation and result inventory.
  return ["scientific_native_result", "scientific_motif_matches", "scientific_peaks", "scientific_motifs", "scientific_sequence", "scientific_matrix", "scientific_qc_table", "scientific_selection_table",
    "scientific_analysis", "scientific_integrated", "scientific_annotation", "scientific_annotation_evidence", "scientific_model", "scientific_composition", "scientific_statistics"]
    .includes(artifact.artifact_type) && typeof artifact.filename === "string";
}

const recentDownloads = new Map();

function guardDownload(link, language = null) {
  link.addEventListener("click", (event) => {
    const now = Date.now();
    for (const [url, time] of recentDownloads) if (now - time >= 2000) recentDownloads.delete(url);
    if (now - (recentDownloads.get(link.href) || 0) < 2000) {
      event.preventDefault();
      return;
    }
    recentDownloads.set(link.href, now);
    link.textContent = language ? preparationText(language, "Requested — retry if needed") : "Requested — retry if needed";
    // Streaming attachments have no reliable browser completion event. This
    // indicates a request only; never claim that preparation or transfer passed.
  });
}

function scientificFileNode(sessionId, artifact, language = null) {
  const wording = (text) => language ? preparationText(language, text) : text;
  const row = document.createElement("div");
  row.className = "scientific-file";
  const title = document.createElement("span");
  const name = document.createElement("strong");
  name.textContent = wording(artifact.title || artifact.label);
  const description = document.createElement("span");
  description.className = "file-description";
  const size = formatBytes(artifact.size_bytes);
  description.textContent = `${artifact.filename}${size ? ` · ${wording("Source size")}: ${size}` : ""} · ${wording(artifact.description || "Accepted output")}`;
  title.append(name, description);
  const download = document.createElement("a");
  download.textContent = wording("Download");
  download.href = `/api/v1${scientificArtifactPath(sessionId, artifact.revision_id, artifact.handle, artifact.turn_id)}`;
  download.download = artifact.filename;
  download.target = "_blank";
  download.rel = "noopener";
  download.dataset.actionKey = `scientific-download:${artifact.handle}`;
  download.setAttribute("aria-label", `${download.textContent} ${artifact.filename}`);
  guardDownload(download, language);
  // The browser streams an attachment directly; scientific bytes stay out of JS.
  row.append(title, download);
  if (artifact.artifact_type === "scientific_model") {
    const note = document.createElement("span");
    note.className = "scientific-export-note";
    note.textContent = "Accepted model. Read the configuration for initialization or training status and reuse requirements; these downloads are not a standalone inference bundle.";
    row.append(note);
  }
  return row;
}

function scientificFileGroups(sessionId, artifacts, selectedOutputs = [], language = null) {
  const files = [...new Map(artifacts.filter(supportedScientificFile).map((a) => [a.handle, a])).values()];
  const primaryFiles = primaryScientificFiles(files, selectedOutputs);
  const primary = document.createElement("li"); primary.className = "download-group primary-downloads";
  const additional = document.createElement("details"); additional.className = "additional-downloads";
  const title = document.createElement("summary");
  title.textContent = language ? preparationText(language, "Additional files") : "Additional files";
  additional.append(title);
  for (const file of files) (primaryFiles.has(file.handle) ? primary : additional).append(scientificFileNode(sessionId, file, language));
  const nodes = [primary];
  if (additional.childElementCount > 1) { const item = document.createElement("li"); item.append(additional); nodes.push(item); }
  return nodes;
}

function primaryScientificFiles(artifacts, selectedOutputs = []) {
  // Presentation ranking only. Every exact handle stays in the advanced list.
  const files = artifacts.filter(supportedScientificFile);
  return new Set(files.filter((a) => {
    if (a.artifact_type === "scientific_annotation_evidence") return false;
    if (a.source_step?.data_output === false) return false;
    if (selectedOutputs.length && a.source_step) return a.source_step.output_names?.some((name) => selectedOutputs.includes(name));
    if (a.artifact_type === "scientific_integrated") return !files.some((other) =>
      other.artifact_type === "scientific_integrated" && a.source_step?.original_sha256
      && other.source_step?.original_sha256 === a.source_step.original_sha256
      && other.source_step.run_id === a.source_step.run_id
      && other.source_step.ancestors?.includes(a.source_step.step_id));
    if (["scientific_annotation", "scientific_matrix", "scientific_composition", "scientific_statistics", "scientific_model"].includes(a.artifact_type)) return true;
    if (a.source_step) return a.source_step.terminal;
    return a.artifact_type !== "scientific_analysis";
  }).map((a) => a.handle));
}

function loadRequestedArtifacts(turn) {
  const presentation = Boolean(turn.response.artifacts?.length);
  const recipe = turn.export_requested === true;
  if (!presentation && !recipe) return;
  const sessionId = state.session.session_id;
  const key = JSON.stringify([sessionId, turn.turn_id, turn.revision_id]);
  const cached = state.scientificFiles.get(key);
  if (cached) return;
  const epoch = state.epoch;
  const entry = { artifacts: [], presentations: [] };
  state.scientificFiles.set(key, entry);
  // Inventory is metadata only and requested once per captured result. Regular
  // conversation polling reuses this display cache; refresh reads it afresh.
  Promise.allSettled([
    recipe ? api(`${turnPath(sessionId, turn.turn_id)}/scientific-artifacts`) : Promise.resolve({ artifacts: [] }),
    presentation ? api(`${turnPath(sessionId, turn.turn_id)}/artifacts`) : Promise.resolve({ artifacts: [] }),
  ]).then(([inventory, figures]) => {
    if (epoch !== state.epoch || state.scientificFiles.get(key) !== entry) return;
    if (inventory.status === "fulfilled") {
      entry.artifacts = inventory.value.artifacts.filter((artifact) => supportedScientificFile(artifact)
        && artifact.turn_id === turn.turn_id && (artifact.revision_id === turn.revision_id
          || recipe && artifact.artifact_type === "scientific_composition" && artifact.revision_id === null));
    }
    if (figures.status === "fulfilled") entry.presentations = figures.value.artifacts;
    renderHistory();
    if (!state.artifactPreview) renderResultSelection();
  }).catch(() => {
    // Missing or unqualified historical associations expose no download.
  });
}

function renderArtifacts(revision, target, figureNames) {
  const sessionId = state.session.session_id;
  const language = revision.language;
  const wording = (text) => language ? preparationText(language, text) : text;
  const artifacts = revision.artifacts;
  const reports = artifacts.filter((entry) => entry.artifact_type === "analysis_report");
  const artifactNode = (artifact) => {
    const item = document.createElement("div"); item.className = "scientific-file";
    const supported = ["analysis_report", "analysis_figure"].includes(artifact.artifact_type);
    const title = document.createElement("span");
    const kind = artifact.artifact_type;
    const number = kind === "analysis_report" && reports.length > 1 ? ` ${reports.indexOf(artifact) + 1}` : "";
    const figureName = figureNames.get(artifact.handle);
    const name = kind === "analysis_report" ? `${wording("Technical report")}${number} (TXT)`
      : kind === "analysis_figure" ? figureName + " (PNG)" : wording("Accepted artifact");
    const heading = document.createElement("strong"); heading.textContent = name;
    title.append(heading);
    if (kind === "analysis_report") {
      const description = document.createElement("span"); description.className = "file-description";
      description.textContent = wording("Accepted methods, parameters and execution/provenance record; saved with this analysis.");
      title.append(description);
    }
    item.append(title);
    if (supported) {
      const actions = document.createElement("div");
      actions.className = "artifact-actions";
      if (kind === "analysis_figure") {
        const view = document.createElement("button");
        view.type = "button"; view.className = "secondary"; view.textContent = wording("View figure");
        view.setAttribute("aria-label", `${view.textContent}: ${name}`);
        view.dataset.artifactHandle = artifact.handle;
        view.dataset.actionKey = `artifact-view:${artifact.handle}`;
        view.addEventListener("click", () => viewArtifact(sessionId, artifact.revision_id, artifact, figureName));
        actions.append(view);
      }
      const download = document.createElement("a");
      download.textContent = wording("Download");
      download.setAttribute("aria-label", `${download.textContent} ${name}`);
      download.dataset.actionKey = `artifact-download:${artifact.handle}`;
      download.href = `/api/v1${artifactPath(sessionId, artifact.revision_id, artifact.handle, artifact.turn_id)}?download=true`;
      download.target = "_blank";
      download.rel = "noopener";
      guardDownload(download, language);
      actions.append(download);
      item.append(actions);
    }
    return item;
  };
  const nodes = scientificFileGroups(sessionId, revision.scientific_artifacts || [], [], language);
  const primary = nodes[0];
  for (const artifact of artifacts) primary.append(artifactNode(artifact));
  if (!primary.childElementCount) nodes.shift();
  if (!nodes.length) {
    const empty = document.createElement("li"); empty.textContent = wording("No downloads are available for this result."); nodes.push(empty);
  }
  target.replaceChildren(...nodes);
}

async function viewArtifact(sessionId, revisionId, artifact, figureName) {
  const epoch = state.epoch;
  if (!state.session || state.session.session_id !== sessionId) return;
  showWorkspacePanel("results");
  element("artifact-panel").open = true;
  const coordinateRevision = artifact.figure?.sources?.find((source) => source.role === "coordinates")?.output?.revision_id;
  if (revisionId === null && coordinateRevision && state.viewedRevisionId !== coordinateRevision) await loadRevision(coordinateRevision);
  if (revisionId !== null && (!state.revision || state.revision.revision_id !== revisionId)) await loadRevision(revisionId);
  if (epoch !== state.epoch) return;
  if (!state.session || state.session.session_id !== sessionId
      || (revisionId === null && coordinateRevision && state.viewedRevisionId !== coordinateRevision)
      || (revisionId !== null && (!state.revision || state.revision.revision_id !== revisionId))) {
    if (state.session && state.session.session_id === sessionId) element("scientific-details").scrollIntoView({ block: "nearest" });
    return;
  }
  state.artifactPreview = true;
  clearArtifactView();
  const artifactEpoch = state.artifactEpoch;
  const revisionEpoch = state.revisionEpoch;
  element("artifact-viewer").hidden = false;
  const language = state.revision?.language ?? state.session?.language;
  const wording = (text) => language ? preparationText(language, text) : text;
  element("artifact-title").textContent = figureName;
  element("figure-content").alt = figureName;
  try {
    const response = await fetch(`/api/v1${artifactPath(sessionId, revisionId, artifact.handle, artifact.turn_id)}`, {
      credentials: "same-origin", cache: "no-store",
    });
    if (!response.ok) {
      const data = await response.json();
      throw new ApiError(data.error.code, data.error.message, response.status);
    }
    const contentType = response.headers.get("Content-Type") || "";
    if (artifact.artifact_type === "analysis_figure") {
      if (!contentType.startsWith("image/png")) throw new ApiError("ARTIFACT_TYPE_UNSUPPORTED", "This artifact is not a supported PNG figure.");
      const blob = await response.blob();
      if (epoch !== state.epoch || revisionEpoch !== state.revisionEpoch || artifactEpoch !== state.artifactEpoch) return;
      state.artifactUrl = URL.createObjectURL(blob);
      element("figure-content").src = state.artifactUrl;
      element("figure-content").hidden = false;
      element("figure-full-size").href = `/api/v1${artifactPath(sessionId, revisionId, artifact.handle, artifact.turn_id)}`;
      element("figure-full-size").hidden = false;
      element("figure-description").hidden = false;
      const sources = artifact.figure ? [...new Set([artifact.figure.run_id, ...(artifact.figure.sources || []).map((s) => s.run_id)].filter(Boolean))] : [];
      element("figure-description").textContent = artifact.figure
        ? `${figureName} · ${wording("Source runs")}: ${sources.join(", ")} · ${wording("Operations")}: ${artifact.figure.step_ids.join(", ")}. ${wording("Exact sources are saved in the technical report.")}`
        : wording("Accepted historical PNG. Figure subject metadata is unavailable; no association with the selected field is asserted.");
      if (artifact.figure?.kind === "marker_activity_umap") {
        element("figure-description").textContent += " " + wording("Accepted Gene Activity on reused UMAP coordinates; no fitting or additional normalization. Accessibility-derived activity is not RNA expression or independent validation.");
      } else if (artifact.figure?.coordinate_reused) {
        const coordinates = artifact.figure.sources.find((source) => source.role === "coordinates");
        const categories = artifact.figure.sources.find((source) => source.role === "categories");
        const labelSource = categories.output ? resultLabel(categories.output.revision_id) : wording("the registered input");
        const coordinateSource = resultLabel(coordinates.output.revision_id);
        element("figure-description").textContent = language === "zh"
          ? `沿用${coordinateSource}中已验收的 UMAP 坐标，分类字段 ${categories.field} 来自${labelSource}。确切来源见技术报告。`
          : `Accepted UMAP coordinates from ${coordinateSource}. Categories: ${categories.field}, from ${labelSource}. No UMAP fit was performed to render this figure; exact sources are saved in the technical report.`;
      }
    }
    element("artifact-viewer").scrollIntoView({ block: "nearest" });
  } catch (error) {
    if (epoch !== state.epoch || revisionEpoch !== state.revisionEpoch || artifactEpoch !== state.artifactEpoch) return;
    element("artifact-view-error").textContent = `${error.code || "ARTIFACT_UNAVAILABLE"}: ${error instanceof ApiError ? error.message : "The accepted artifact could not be read."}`;
    element("artifact-view-error").hidden = false;
  }
}

function readableLabel(value) {
  const scientificLabels = {umap_leiden: "UMAP · clusters", umap_coordinates: "UMAP coordinates",
    umap_categorical: "UMAP · categorical field", annotation_umap: "UMAP · cell-type annotation",
    qc_metrics: "QC measurements", annotation_composition: "Cell-type composition",
    marker_activity_umap: "UMAP · marker activity", marker_activity_dot: "Marker activity dot plot",
    marker_activity_heatmap: "Marker activity heatmap", annotation_hierarchy: "Annotation hierarchy"};
  if (scientificLabels[value]) return scientificLabels[value];
  const label = String(value).replace(/_/g, " ");
  return label.charAt(0).toUpperCase() + label.slice(1);
}

function statusLabel(status, responseKind = null, revisionId = null, runId = undefined, steps = undefined) {
  if (status === "finalizing") {
    if (responseKind) return "Saved progress requires recovery";
    return revisionId ? "Analysis completed. Preparing the results and explanation."
      : "Preparing response…";
  }
  if (status === "failed" && responseKind === "answer") return "Answer unavailable";
  if (status === "failed" && (runId === null || (Array.isArray(steps) && steps.every((step) => step.attempts === 0)))) return "Request failed before analysis started";
  const labels = {
    activated: "Analysis completed", succeeded: "Analysis completed",
    stale: "Analysis completed · Historical result", failed: "Analysis failed",
    cancelled: "Cancelled", clarification: "Clarification needed",
    answered: "Answer available", navigated: "Revision selected",
    unavailable: "Result unavailable", running: "Analysis in progress",
    planning: "Planning", validated: "Ready for execution", submitted: "Request received",
    planned: "Plan prepared", interrupted: "Interrupted",
  };
  return labels[status] || readableLabel(status || "Unavailable");
}

function scientificReportNode(text) {
  // Format only the deterministic report owner's headings/tables. Every value
  // uses textContent; this does not interpret model prose or execute raw HTML.
  const report = document.createElement("div"); report.className = "factual-report";
  const lines = text.split("\n");
  const cells = line => line.split(/(?<!\\)\s*\|\s*/).map(value => value.replace(/\\\|/g, "|"));
  for (let i = 0; i < lines.length; i += 1) {
    if (!lines[i].trim()) continue;
    if (lines[i + 1] && cells(lines[i + 1]).every(value => value.trim() === "---")) {
      const wrapper = document.createElement("div"); wrapper.className = "scientific-table";
      const table = document.createElement("table"); const head = document.createElement("thead");
      const header = document.createElement("tr");
      for (const value of cells(lines[i])) { const th = document.createElement("th"); th.textContent = value; header.append(th); }
      head.append(header); table.append(head); i += 2;
      const body = document.createElement("tbody");
      while (i < lines.length && lines[i].trim()) {
        const row = document.createElement("tr");
        for (const value of cells(lines[i])) { const td = document.createElement("td"); td.textContent = value; row.append(td); }
        body.append(row); i += 1;
      }
      table.append(body); wrapper.append(table); report.append(wrapper);
    } else {
      const heading = lines[i].match(/^(#{3,4}) (.*)$/);
      const node = document.createElement(heading ? (heading[1].length === 3 ? "h3" : "h4") : "p");
      node.textContent = heading ? heading[2] : lines[i]; report.append(node);
    }
  }
  return report;
}

function evidenceValueNode(value) {
  if (Array.isArray(value)) {
    if (value.length && value.every((entry) => entry !== null && !Array.isArray(entry) && typeof entry === "object")) {
      const columns = [...new Set(value.flatMap((entry) => Object.keys(entry)))];
      const wrapper = document.createElement("div"); wrapper.className = "scientific-table";
      const table = document.createElement("table");
      const header = document.createElement("tr");
      const overlapCounts = ["N", "K", "n", "O", "trait_id"].every(key => columns.includes(key));
      const labels = overlapCounts ? {N: "Background (N)", K: "Background hits (K)", n: "Target (n)", O: "Target hits (O)"} : {};
      for (const key of columns) { const cell = document.createElement("th"); cell.scope = "col"; cell.textContent = Object.hasOwn(labels, key) ? labels[key] : readableLabel(key); header.append(cell); }
      const head = document.createElement("thead"); head.append(header); table.append(head);
      const body = document.createElement("tbody");
      for (const row of value) {
        const line = document.createElement("tr");
        for (const key of columns) { const cell = document.createElement("td"); cell.append(Object.hasOwn(row, key) ? evidenceValueNode(row[key]) : document.createTextNode("Not recorded")); line.append(cell); }
        body.append(line);
      }
      table.append(body); wrapper.append(table); return wrapper;
    }
    const list = document.createElement("ul");
    list.className = "compact-list";
    for (const entry of value) {
      const item = document.createElement("li");
      item.append(evidenceValueNode(entry));
      list.append(item);
    }
    return list;
  }
  if (value !== null && typeof value === "object") {
    const container = document.createElement("div");
    if (value.complete === false) {
      const coverage = document.createElement("p"); coverage.className = "partial-coverage";
      coverage.textContent = "Partial coverage — omitted records do not establish absence.";
      container.append(coverage);
    }
    const list = document.createElement("dl");
    list.className = "fact-values";
    const entries = Object.entries(value);
    // Owner record tables are the primary structured result; retain every
    // denominator, source role and coverage value alongside them.
    entries.sort(([a], [b]) => (a === "records" ? -1 : b === "records" ? 1 : 0));
    for (const [key, entry] of entries) {
      const label = document.createElement("dt");
      label.textContent = readableLabel(key);
      const content = document.createElement("dd");
      content.append(evidenceValueNode(entry));
      list.append(label, content);
    }
    container.append(list); return container;
  }
  const content = document.createElement("span");
  content.textContent = value === null ? "Recorded null" : String(value);
  return content;
}

function evidenceFactNodes(facts, fieldLabels = {}) {
  return (facts || []).map((fact) => {
    const technical = fact.field.endsWith("_sha256") || fact.field.includes("contract");
    const item = document.createElement(technical ? "details" : "section");
    item.className = "scientific-fact";
    if (fact.field === "branch_summary") item.classList.add("annotation-groups");
    const title = document.createElement(technical ? "summary" : "h4");
    title.textContent = `${fieldLabels[fact.field] || readableLabel(fact.field)}${fact.status === "available" ? "" : ` · ${fact.status}`}`;
    const content = fact.status === "available" ? evidenceValueNode(fact.value) : document.createElement("p");
    if (fact.status !== "available") content.textContent = fact.reason || "No accepted value is available.";
    item.append(title, content);
    if (fact.derivation) {
      const provenance = document.createElement("details");
      const label = document.createElement("summary"); label.textContent = "Descriptive read sources & coverage";
      provenance.append(label, evidenceValueNode(fact.derivation)); item.append(provenance);
    }
    return item;
  });
}

function renderEvidence(view, target) {
  const status = document.createElement("p");
  status.className = "small";
  status.textContent = `Availability: ${view.status}${view.reason ? ` · ${view.reason}` : ""}\nScope: ${view.evidence_scope} · Generation: ${view.generation === null ? "Unavailable" : view.generation}`;
  const nodes = [status];
  if (view.status === "available" && view.source) {
    const operation = document.createElement("p");
    operation.className = "accepted-operation";
    operation.textContent = `Accepted operation: ${readableLabel(view.source.tool_name)}.`;
    nodes.push(operation);
    for (const prior of view.source.prior_outputs) {
      const reused = document.createElement("p");
      reused.className = "accepted-reuse";
      reused.textContent = `Prior accepted input consumed: ${readableLabel(prior.argument)}. This binding identifies historical input reuse.`;
      nodes.push(reused);
    }
    if (view.source.authority_sha256 === null) {
      const authority = document.createElement("p");
      authority.className = "muted small";
      authority.textContent = "Reusable scientific authority is unavailable for this accepted result.";
      nodes.push(authority);
    }
  }
  for (const [heading, facts] of [["Coverage", view.coverage], ["Accepted bounded facts", view.facts], ["Detailed evidence", view.detail]]) {
    if (!facts.length) continue;
    const title = document.createElement("h3");
    title.textContent = heading;
    if (heading === "Accepted bounded facts" && view.detail.length) {
      const summary = document.createElement("details");
      const label = document.createElement("summary"); label.textContent = heading;
      summary.append(label, ...evidenceFactNodes(facts, view.field_labels || {})); nodes.push(summary);
    } else nodes.push(title, ...evidenceFactNodes(facts, view.field_labels || {}));
  }
  if (view.source) {
    const provenance = document.createElement("details");
    const label = document.createElement("summary");
    label.textContent = "Verification & provenance";
    const source = view.source;
    const rows = document.createElement("dl");
    rows.className = "revision-summary";
    rows.replaceChildren(...summaryRows([
      ["Tool", source.tool_name], ["Result contract", source.result_contract],
      ["Source run", source.output_locator.run_id], ["Source step", source.output_locator.step_id],
      ["Source output", source.output_locator.name], ["Accepted step SHA", source.output_locator.accepted_step_sha256],
      ["Recovery contract", source.recovery_identity], ["Evidence SHA", source.evidence_sha256],
      ["Run result SHA", source.source_run_result_sha256], ["Authority scope", source.authority_scope],
    ]));
    const checks = document.createElement("h3");
    checks.textContent = "Accepted verification checks";
    const lineage = document.createElement("h3");
    lineage.textContent = "Accepted lineage";
    const prior = source.prior_outputs.map((output) => `${output.argument}: ${output.run_id} / ${output.step_id} / ${output.output_key}`);
    provenance.append(label, rows, checks, textList(source.verification_checks), lineage,
      textList([...source.depends_on.map((step) => `Step dependency: ${step}`), ...prior]));
    nodes.push(provenance);
  }
  const limitations = document.createElement("h3");
  limitations.textContent = "Limitations";
  nodes.push(limitations, textList(view.limitations));
  target.replaceChildren(...nodes);
}

async function loadEvidence(detail = false) {
  if (!state.session || !state.revision || !element("evidence-output").value) return;
  const sessionId = state.session.session_id;
  const revisionId = state.revision.revision_id;
  const epoch = state.epoch;
  const revisionEpoch = state.revisionEpoch;
  const evidenceEpoch = ++state.evidenceEpoch;
  const query = new URLSearchParams({ output_name: element("evidence-output").value });
  if (!detail) {
    const group = (state.revision.result_groups || []).find((g) => g.outputs.some((o) => o.name === element("evidence-output").value));
    const binding = group?.outputs.find((o) => o.name === element("evidence-output").value);
    if (binding) query.append("fields", binding.field);
  }
  if (detail) {
    const section = element("detail-section").value;
    if (["category_counts", "category_association", "categorical_fields"].includes(section)) {
      if (element("detail-field").value) query.set("field", element("detail-field").value);
      query.set("offset", element("detail-offset").value);
      if (section === "category_association") {
        query.set("other_field", element("detail-other-field").value);
        if (element("detail-comparison").value) query.set("comparison_output_name", element("detail-comparison").value);
      }
    }
    query.set("detail_section", element("detail-section").value);
    query.set("limit", element("detail-limit").value);
    if (!["category_counts", "category_association", "categorical_fields"].includes(section) && element("detail-subject").value) query.set("subject", element("detail-subject").value);
  }
  const target = element(detail ? "detail-content" : "evidence-content");
  if (!detail) {
    state.evidence = null;
    element("detail-form").hidden = true;
    element("detail-content").replaceChildren();
  }
  target.textContent = "Reading accepted evidence…";
  let view;
  try {
    view = await api(`${revisionPath(sessionId, revisionId)}/evidence?${query}`);
  } catch (error) {
    if (epoch !== state.epoch || revisionEpoch !== state.revisionEpoch || evidenceEpoch !== state.evidenceEpoch) return;
    target.textContent = `${error.code || "EVIDENCE_REQUEST_FAILED"}: ${error.message}`;
    return;
  }
  if (epoch !== state.epoch || revisionEpoch !== state.revisionEpoch || evidenceEpoch !== state.evidenceEpoch) return;
  try {
    renderEvidence(view, target);
    if (!detail) {
      element("detail-section").replaceChildren(...view.supported_details.map((section) => {
        const option = document.createElement("option");
        option.value = section;
        option.textContent = section;
        return option;
      }));
      element("detail-form").hidden = !view.supported_details.length;
      if (!view.supported_details.length) {
        element("detail-content").textContent = "No reviewed detailed-evidence section is offered for this output.";
      }
      state.evidence = view;
      saveConveniences();
    }
  } catch (error) {
    console.error("Accepted evidence rendering failed.", error);
    target.textContent = "EVIDENCE_RENDER_FAILED: Accepted evidence was received, but this browser could not display it. Reload the page to try again.";
  }
}

function captureConversationUi(history) {
  const expanded = new Set(Array.from(history.querySelectorAll("details[open][data-detail-key]")).map((details) =>
    JSON.stringify([details.closest(".turn").dataset.turnId, details.dataset.detailKey])));
  const focused = document.activeElement;
  const turn = focused && history.contains(focused) && focused.closest(".turn");
  const known = new Set(Array.from(history.querySelectorAll("details[data-detail-key]")).map((details) =>
    JSON.stringify([details.closest(".turn").dataset.turnId, details.dataset.detailKey])));
  return { expanded, known, focus: turn && focused.dataset.actionKey
    ? { turnId: turn.dataset.turnId, actionKey: focused.dataset.actionKey } : null };
}

function restoreConversationUi(history, captured) {
  for (const details of history.querySelectorAll("details[data-detail-key]")) {
    const key = JSON.stringify([details.closest(".turn").dataset.turnId, details.dataset.detailKey]);
    if (captured.known.has(key)) details.open = captured.expanded.has(key);
  }
  if (!captured.focus) return;
  const turn = Array.from(history.children).find((node) => node.dataset.turnId === captured.focus.turnId);
  const target = turn && Array.from(turn.querySelectorAll("[data-action-key]")).find((node) =>
    node.dataset.actionKey === captured.focus.actionKey);
  if (target) target.focus({ preventScroll: true });
}

// Draft storage contains opaque references and display labels, never file bytes.
function saveAttachments() {
  if (!state.attachmentSession) return;
  try { sessionStorage.setItem(`agent.web.attachments.${state.attachmentSession}`, JSON.stringify(
    state.attachments.map((a) => ({ resource: a.resource, label: a.label, size: a.size })))); } catch (_) {}
}

function renderAttachments() {
  element("chat-attachments").replaceChildren(...state.attachments.map((a) => {
    const row = document.createElement("li");
    const label = document.createElement("span");
    row.className = `attachment attachment-${a.status}`;
    const name = document.createElement("strong");
    name.textContent = a.label;
    const detail = document.createElement("span");
    detail.className = "attachment-state";
    detail.textContent = [formatBytes(a.size), a.status === "uploaded" ? "Uploaded · eligibility checked during analysis"
      : a.status === "uploading" ? (a.percent === 100 ? "Transfer complete · registering…" : `Uploading ${a.percent || 0}%`)
        : a.status === "failed" ? a.error || "Upload failed" : "Waiting to upload"].filter(Boolean).join(" · ");
    label.append(name, detail);
    row.append(label);
    if (a.status === "uploading") {
      const progress = document.createElement("progress");
      progress.max = 100; progress.value = a.percent || 0;
      progress.setAttribute("aria-label", `Upload progress for ${a.label}`);
      row.append(progress);
    }
    if (a.status === "failed" && a.file) {
      const retry = document.createElement("button"); retry.type = "button"; retry.className = "secondary";
      retry.textContent = "Retry"; retry.setAttribute("aria-label", `Retry upload ${a.label}`); retry.addEventListener("click", () => uploadChatAttachment(a)); row.append(retry);
    }
    const remove = document.createElement("button"); remove.type = "button"; remove.className = "secondary";
    remove.textContent = "Remove"; remove.setAttribute("aria-label", `Remove attachment ${a.label}`);
    remove.disabled = state.posting || Boolean(state.activeTurn && !terminal(state.activeTurn));
    remove.addEventListener("click", () => {
      state.attachments = state.attachments.filter((item) => item !== a);
      if (a.request) a.request.abort();
      saveAttachments(); renderAttachments(); inputContext(); updateControls();
      element("attach-chat-files").focus();
    });
    row.append(remove); return row;
  }));
  const pending = state.session?.turns.find((turn) => turn.turn_id === state.session.active_preparation_turn_id) || state.session?.turns.at(-1);
  if (pending?.preparation_question?.kind === "input_role"
      || pending?.clarification_choices?.some((row) => ["input_role", "upload_source"].includes(row.action))) renderHistory();
  element("chat-attachment-status").textContent = state.attachments.some((a) => a.status !== "uploaded")
    ? "Wait for uploads to finish, or retry/remove failed files before sending."
    : state.attachments.length ? "Files accompany this message. Uploading does not qualify a file or complete its analysis." : "";
}

async function restoreAttachments(sessionId) {
  for (const a of state.attachments) if (a.request) a.request.abort();
  state.attachments = []; state.attachmentSession = sessionId; state.restoringAttachments = true;
  renderAttachments(); updateControls();
  let saved = [];
  try { saved = JSON.parse(sessionStorage.getItem(`agent.web.attachments.${sessionId}`) || "[]"); } catch (_) {}
  if (!Array.isArray(saved)) saved = [];
  try {
    const catalog = await api(`${sessionPath(sessionId)}/attachments`);
    if (state.attachmentSession !== sessionId) return;
    const used = new Set(state.session.turns.flatMap((t) => (t.attachments || []).map((a) => a.resource_id)));
    if (Array.isArray(saved)) state.attachments = saved.slice(0, 16).filter((a) => a && typeof a.label === "string")
      .filter((a) => !(a.resource && used.has(a.resource.resource_id))).map((a) => {
        const resource = catalog.choices.find((r) => a.resource && r.resource_id === a.resource.resource_id);
        return { label: resource ? resource.label : a.label, size: a.size, resource, status: resource ? "uploaded" : "failed",
          error: "Transfer unavailable after refresh. Remove and select the file again." };
      });
    saveAttachments();
  } catch (error) {
    if (state.attachmentSession === sessionId) {
      state.attachments = saved.slice(0, 16).filter((a) => a && typeof a.label === "string").map((a) => ({
        label: a.label, status: "failed", error: "Cannot confirm this attachment. Reopen the session to retry, or remove it." }));
      showError(error);
    }
  } finally {
    if (state.attachmentSession === sessionId) {
      state.restoringAttachments = false; renderAttachments(); inputContext(); updateControls();
    }
  }
}

async function uploadChatAttachment(a) {
  if (a.status === "uploading") return;
  if (state.uploadMaxBytes && a.file.size > state.uploadMaxBytes) {
    a.status = "failed";
    a.error = `Exceeds this server’s ${formatBytes(state.uploadMaxBytes)} per-file limit. Remove this file or ask the operator to raise the limit, then retry.`;
    renderAttachments(); updateControls(); saveAttachments(); return;
  }
  a.status = "uploading"; a.percent = 0;
  renderAttachments(); updateControls(); saveAttachments();
  try {
    a.resource = await new Promise((resolve, reject) => {
      const request = new XMLHttpRequest(); a.request = request;
      // Extension is an explicit H5AD candidate hint only; the existing owner validates bytes.
      const inputType = a.file.name.toLowerCase().endsWith(".h5ad") ? "h5ad" : "attachment";
      request.open("PUT", `/api/v1/sessions/${encodeURIComponent(a.sessionId)}/uploads/${encodeURIComponent(a.uploadId)}?filename=${encodeURIComponent(a.file.name)}&input_type=${inputType}`);
      request.setRequestHeader("Content-Type", "application/octet-stream");
      request.upload.addEventListener("progress", (event) => {
        if (event.lengthComputable) a.percent = Math.floor(event.loaded * 100 / event.total);
        if (state.attachments.includes(a)) renderAttachments();
      });
      request.addEventListener("load", () => {
        let data; try { data = JSON.parse(request.responseText); } catch (_) {}
        if (request.status >= 200 && request.status < 300 && data && data.status === "registered"
            && /^local-[0-9a-f]{64}$/.test(data.resource_id) && data.input_type === inputType) resolve(data);
        else reject(new Error(data && data.error ? data.error.message : "Upload failed. Retry this file."));
      });
      for (const event of ["error", "abort", "timeout"]) request.addEventListener(event,
        () => reject(new Error("Upload interrupted. Retry this file.")));
      request.send(a.file);
    });
    a.status = "uploaded";
  } catch (error) { a.status = "failed"; a.error = error.message; }
  if (state.attachments.includes(a)) { saveAttachments(); renderAttachments(); inputContext(); updateControls(); }
}

const referenceUploadKinds = {
  genome: ["fasta", "Add a reference genome", "Choose FASTA", "Upload reusable reference FASTA"],
  liftover_chain: ["chain", "Add a reusable liftOver chain", "Choose chain", "Upload reusable liftOver chain"],
  gene_annotation: ["gene_annotation", "Add reusable gene annotation", "Choose GTF or GFF", "Upload reusable gene annotation"],
  go_ontology: ["go_ontology", "Add GO ontology", "Choose OBO file", "Upload GO ontology"],
  go_annotation: ["go_annotation", "Add GO annotations", "Choose gene2go file", "Upload GO annotations"],
  go_gene_mapping: ["go_gene_mapping", "Add gene identifier mapping", "Choose mapping file", "Upload gene identifier mapping"],
  gene_relationship: ["gene_relationship", "Add reusable gene relationships", "Choose relationships TSV", "Upload reusable gene relationships"],
};

function referenceUploadKind(turn) {
  const kind = turn?.preparation_question.reference_kind;
  return turn ? referenceUploadKinds[kind] || referenceUploadKinds.genome : null;
}

function openAttachments(referenceQuestion = null) {
  if (state.upload && state.upload.referenceQuestion !== referenceQuestion) clearPendingUpload();
  state.referenceQuestion = referenceQuestion;
  const language = referenceQuestion?.language || state.session?.language;
  const kind = referenceUploadKind(referenceQuestion);
  element("attachment-heading").textContent = preparationText(language, kind?.[1] || "Attach data");
  element("browse-chat-files").textContent = preparationText(language, kind?.[2] || "Choose files");
  for (const id of ["advanced-uploads", "registered-input-controls", "shared-reference-controls"]) {
    element(id).hidden = Boolean(referenceQuestion);
  }
  if (referenceQuestion) element("scientific-input-settings").hidden = true;
  else inputContext();
  renderUploadType();
  element("attachment-dialog").showModal();
}

function browseAttachment(type) {
  state.attachmentPicker = type;
  const picker = element("chat-files");
  picker.multiple = type === "attachment";
  picker.accept = {chain: ".chain,.gz", gene_annotation: ".gtf,.gff,.gff3,.gz", gene_relationship: ".tsv,.gz", go_ontology: ".obo,.gz", go_annotation: ".tsv,.txt,.gz", go_gene_mapping: ".tsv,.txt,.gz", fasta: ".fa,.fasta,.fna", external_fragments: ".tsv,.gz,.bgz,.bgzf",
    bam: ".bam", fastq: ".fastq,.fq,.fastq.gz,.fq.gz", groups: ".tsv", h5ad: ".h5ad"}[type] || "";
  picker.click();
}

element("attach-chat-files").addEventListener("click", () => openAttachments());
element("close-attachments").addEventListener("click", () => element("attachment-dialog").close());
element("browse-chat-files").addEventListener("click", () => browseAttachment(referenceUploadKind(state.referenceQuestion)?.[0] || "attachment"));
element("browse-declared-file").addEventListener("click", () => browseAttachment(element("upload-type").value));
element("chat-files").addEventListener("change", () => {
  if (!state.session || element("attach-chat-files").disabled) return;
  const files = Array.from(element("chat-files").files);
  element("chat-files").value = "";
  if (state.attachmentPicker !== "attachment") {
    const type = ["chain", "gene_annotation", "gene_relationship", "go_ontology", "go_annotation", "go_gene_mapping"].includes(state.attachmentPicker) ? "attachment" : state.attachmentPicker;
    prepareDeclaredUpload(files[0], type);
    return;
  }
  element("attachment-dialog").close();
  if (state.attachments.length + files.length > 16) {
    showError(new Error("Attach at most 16 files to one message. Remove a file before adding more.")); return;
  }
  const additions = files.map((file) => ({file, label: file.name, size: file.size, status: "selected", uploadId: newTurnId(), sessionId: state.session.session_id}));
  state.attachments.push(...additions);
  // Sequential transfers use the existing bounded server capacity; failures are independent.
  (async () => { for (const a of additions) if (state.attachments.includes(a)) await uploadChatAttachment(a); })();
  renderAttachments(); updateControls(); saveAttachments();
});

function recheckPreparation(turn, referenceBinding = null) {
  if (state.posting || state.opening || !state.session || (state.activeTurn && !terminal(state.activeTurn))) return;
  const body = {turn_id: newTurnId(), expected_generation: state.session.generation,
    utterance: "", profile_id: element("model-choice").value, resume_task_id: turn.preparation_task_id};
  const uploaded = state.attachments.filter((a) => a.status === "uploaded").map((a) => a.resource.resource_id);
  if (uploaded.length) body.attachment_ids = uploaded;
  if (referenceBinding) body.parameter_overrides = [referenceBinding];
  startSubmission(body);
}

const PREPARATION_TEXT_ZH = {
  "Suggested analyses": "建议的分析",
  "Option": "方案",
  "Analysis requirements": "分析所需条件",
  "Start this analysis": "开始此项分析",
  "Guidance scope": "建议的适用范围",
  "Groups": "分组数",
  "Group": "分组",
  "Agent proposal": "模型建议",
  "Researcher edits": "研究者编辑",
  "New group": "新分组",
  "Final group name": "最终分组名称",
  "Choose a cluster": "选择簇",
  "Choose a cluster to add or move": "选择要添加或移动的簇",
  "Remove group": "移除分组",
  "Remove cluster": "移除簇",
  "Add or move": "添加或移动",
  "Independent clusters": "单独保留的簇",
  "Researcher-edited membership": "研究者编辑了组成员",
  "Agent rationale": "模型建议依据",
  "Original Agent rationale": "模型原建议依据",
  "Cited observations": "引用的观测",
  "Centroid cosine": "高维质心余弦",
  "Normalized graph weight": "归一化图权重",
  "UMAP centroid distance": "UMAP 质心距离",
  "Restore Agent proposal": "恢复模型建议",
  "Confirm edited grouping": "确认编辑后的分组",
  "Accept Agent proposal": "接受模型建议",
  "Keep current grouping": "保留当前分组",
  "Give each group a distinct name and at least one cluster.": "请为每个分组填写独立名称，并至少添加一个簇。",
  "Download reviewed evidence": "下载审查证据",
  "None": "无",
  "Agent — Research workspace": "Agent — 科研工作台",
  "Research assistant": "科研助手",
  "Opening workspace…": "正在打开工作台…",
  "Start with your data or a question.": "可以先上传数据或提出问题。",
  "Attach files or describe what you want to learn.": "添加文件或描述你想了解的问题。",
  "Details": "详情",
  "You": "你",
  "Recheck preparation": "重新检查准备状态",
  "Run prepared analysis": "运行已准备的分析",
  "The analysis is ready. Start it when you’re ready to proceed.": "分析已准备就绪，可以开始运行。",
  "Saved response": "已保存的回复",
  "Turn details": "回合详情",
  "Choose file": "选择文件",
  "Use this file": "使用此文件",
  "Choose a tissue scope": "选择组织范围",
  "Confirm and continue": "确认并继续",
  "Attach a file": "添加文件",
  "Add reference FASTA": "添加参考 FASTA",
  "Add reusable gene annotation": "添加可复用基因注释",
  "Choose GTF or GFF": "选择 GTF 或 GFF",
  "Upload reusable gene annotation": "上传可复用基因注释",
  "Add reusable gene relationships": "添加可复用基因关系表",
  "Choose relationships TSV": "选择基因关系 TSV",
  "Upload reusable gene relationships": "上传可复用基因关系表",
  "Add a reference genome": "添加参考基因组",
  "Choose FASTA": "选择 FASTA",
  "Apply and continue": "应用并继续",
  "Select all": "全选",
  "Regulatory sequence results": "调控序列结果",
  "Loading accepted sequence results…": "正在读取已保存的序列结果…",
  "DNA record": "DNA 序列",
  "Cell group": "细胞群体",
  "Attribution": "序列归因",
  "Motif matches": "基序匹配",
  "Aligned groups": "群体对齐比较",
  "Aligned attribution": "对齐归因",
  "Attribution and candidate windows": "归因与候选窗口",
  "Candidate window": "候选窗口",
  "Candidate overview": "候选窗口总览",
  "Previous overview": "上一张总览",
  "Next overview": "下一张总览",
  "Previous candidates": "上一页候选",
  "Next candidates": "下一页候选",
  "Download PNG": "下载 PNG",
  "Rebuild view": "重建视图",
  "This saved figure is unavailable.": "此已保存图表暂不可用。",
  "Accepted sequence detail is unavailable.": "已保存的序列详情暂不可用。",
  "Individual vertical scale. Values retain their recorded signs and magnitudes.": "纵轴使用该群体的独立刻度，贡献值保留原始正负和大小。",
  "Groups share a vertical scale and an aligned sequence axis. Choose one group for its individual scale.": "各群体共用贡献刻度和对齐的序列坐标。选择单个群体可以查看该群体的独立刻度。",
  "Reporting rule": "报告阈值",
  "Native report order": "原生报告顺序",
  "TF and accession": "转录因子及登录号",
  "P-value": "P 值",
  "E-value": "E 值",
  "Q-value": "Q 值",
  "Overlap": "重叠长度",
  "Previous": "上一页",
  "Next": "下一页",
  "Window": "窗口",
  "Positive": "正向贡献",
  "Negative": "负向贡献",
  "reported matches": "条报告匹配",
  "Aligned sequence segment": "实际对齐的序列区段",
  "Tomtom orientation": "Tomtom 方向",
  "Optimal offset": "最优偏移",
  "native Tomtom alignment": "Tomtom 原生对齐图",
  "Download native alignment": "下载原生对齐图",
  "No matches met the recorded reporting rule for this candidate.": "此候选窗口无满足报告阈值的匹配。",
  "No informative candidate peaks were published for this profile.": "此归因结果没有可报告的有效候选峰。",
  "Rows report motif similarity. P, E and Q values describe statistical support for the match. Binding and regulatory activity require experimental evidence.": "各行表示基序相似性。P、E、Q 值反映匹配的统计支持。转录因子结合与调控活性需要实验证据。",
  "Native shuffled control": "原生随机打乱对照",
  "Choose value": "选择一个值",
  "Cluster": "簇",
  "Category": "类别",
  "Species-specific": "物种特异",
  "Shared": "共享",
  "Add": "添加",
  "Remove": "移除",
  "Finish": "完成",
  "Search traits": "搜索性状",
  "Search": "搜索",
  "Load more": "加载更多",
  "Exact": "仅所选性状",
  "Include descendants": "包括后代性状",
  "No matching traits": "无匹配性状",
  "Yes": "是",
  "No": "否",
  "Supply requested parameter": "提供所需参数",
  "Supply the requested value to continue your pending request.": "请输入所需的值以继续此请求。",
  "You can supply this value in your reply.": "也可以在对话中回复这个值。",
  "Attached to this request": "已随本次请求提交",
  "Awaiting input selection": "等待确定输入用途",
  "Selected for analysis": "已选为分析输入",
  "Used in the accepted analysis": "已用于验收通过的分析",
  "Not used by this request": "本次分析未使用",
  "Some attachments were not used by this request": "本次分析有部分附件未使用",
  "Clarification needed": "需要补充信息",
  "Preparing response…": "正在准备回复…",
  "Analysis completed. Preparing the results and explanation.": "分析已完成，正在准备结果和说明。",
  "Analysis completed": "分析已完成",
  "Request received": "已收到请求",
  "Submitting request…": "正在提交请求…",
  "Ready for execution": "已准备运行",
  "Analysis in progress": "正在运行分析",
  "Analysis failed": "分析失败",
  "Cancelled": "已取消",
  "Interrupted": "已中断",
  "Result unavailable": "结果暂不可用",
  "Step progress": "步骤进度",
  "Step details": "执行步骤",
  "Running: ": "正在运行：",
  "Also running: ": "同时运行：",
  "Steps completed": "分析步骤已完成",
  "Interrupted. No automatic retry.": "已中断。不会自动重试。",
  "Pending": "待运行",
  "Running": "正在运行",
  "Succeeded": "已完成",
  "Failed": "失败",
  "Skipped": "已跳过",
  "Native unit active": "原生执行单元运行中",
  "Turn": "回合",
  "Planning": "正在规划",
  "Plan prepared": "规划已完成",
  "Answered": "已回复",
  "Answer available": "回复已就绪",
  "Answer unavailable": "回复暂不可用",
  "Revision selected": "已选定结果版本",
  "Analysis completed · Historical result": "分析已完成 · 历史结果",
  "Request failed before analysis started": "请求失败，分析尚未开始",
  "Saved progress requires recovery": "需要恢复已保存的进度",
  "Request rejected": "请求被拒绝",
  "Ready": "就绪",
  "Native operation running: ": "正在运行的原生操作：",
  "Most recent native operation: ": "最近记录的原生操作：",
  "Branch: ": "分支：",
  "Operation ID: ": "操作 ID：",
  "Recorded outcome: ": "记录结果：",
  "Conversation": "对话",
  "Results": "分析结果",
  "Result": "结果",
  "Recent result": "近期结果",
  "Earlier result": "历史结果",
  "Current": "当前",
  "Same result": "同一结果",
  "Result outside available history": "此结果超出当前加载的历史范围",
  "Summary": "结果摘要",
  "See accepted fields in details.": "已验收字段可在详情中查看。",
  "Figures": "图表",
  "Browse a result": "浏览结果",
  "No accepted summary is available.": "暂无已验收的摘要。",
  "Accepted summary unavailable. Detailed historical outputs remain accessible.": "暂无已验收的摘要，仍可查看历史结果详情。",
  "Loading results…": "正在加载结果…",
  "Your accepted results will appear here. Start with a question or attach data in the conversation.": "已验收的结果会显示在这里。可先在对话中提问或添加数据。",
  "Accepted evidence is unavailable for these output names.": "这些输出暂无可查看的已验收证据。",
  "Select an accepted field to inspect its exact value and provenance.": "选择已验收的字段以查看确切值及其来源。",
  "Structured accepted records": "已验收的结构化记录",
  "Summary omitted from this bounded view. Select an accepted field in details to read it.": "此摘要未在简要视图中展示，可在详情中选择已验收字段查看。",
  "Recorded branch summary; omitted branches do not establish absence. Full results remain available in downloads.": "此处为已记录的分支摘要。完整分支结果可在下载区获取。",
  "This native observation stage has no feature matrix yet. Its feature count describes this step, not the final count matrix.": "此原生观测阶段尚无特征矩阵。这里的特征数仅描述此步骤。",
  "Hierarchical cell-type annotation": "层级细胞类型注释",
  "Annotation level": "注释层级",
  "Final annotation": "最终注释",
  "UMAP · clusters": "UMAP · 聚类",
  "UMAP coordinates": "UMAP 坐标",
  "UMAP · categorical field": "UMAP · 分类字段",
  "UMAP · cell-type annotation": "UMAP · 细胞类型注释",
  "QC measurements": "QC 指标",
  "Cell-type composition": "细胞类型组成",
  "UMAP · marker activity": "UMAP · 标志基因活性",
  "Marker activity": "标志基因活性",
  "Marker activity dot plot": "标志基因活性点图",
  "Marker activity heatmap": "标志基因活性热图",
  "Annotation hierarchy": "注释层级结构",
  "Saved native QC measurements and recorded producer populations. Missing values are explicit; profiles are not recomputed after filtering. Thresholds describe the selected filtering result.": "图中为保存的原生 QC 指标及相应群体。缺失值单独标记，过滤后沿用已有指标。阈值对应本次选定的筛选结果。",
  "Final cell_type_final labels may be inherited from an ancestor. Current-round annotation_status retains ambiguous or unresolved evidence; inherited labels are not independent confident subtype assignments. Branch IDs identify computational populations, not biological truth.": "cell_type_final 可继承祖先标签。annotation_status 保留本轮的歧义或未决状态。继承标签缺少独立的亚型判定证据，分支 ID 标识计算所得群体。",
  "Accepted Gene Activity: color = log1p(mean Gene Activity), size = fraction activity > 0. Representative positive native markers; accessibility-derived activity, not measured RNA expression or independent validation.": "已验收的 Gene Activity。颜色为 log1p（平均 Gene Activity），点大小为活性大于 0 的细胞比例。代表性原生正向标志反映可及性，与实测 RNA 表达和独立验证是不同的证据。",
  "Color = log1p(mean accepted Gene Activity). Representative positive native markers; accessibility-derived activity, not measured RNA expression. Bounded groups and genes are named on the plot.": "颜色为 log1p（已验收的平均 Gene Activity）。代表性原生正向标志反映基因区域可及性。图中标出纳入显示的群和基因。",
  "Accepted branch relationships and actual stopping outcomes. Computational subdivisions are not independently validated cell types.": "已验收的分支关系与实际停止结果。细分群体仍需独立的细胞类型验证。",
  "Color = log1p(Gene Activity), without additional normalization. All cells use the same accepted UMAP. Accessibility-derived activity is not measured RNA expression. Native markers can help inspect candidate annotations and within-cluster heterogeneity; they are dependent evidence, not independent biological validation.": "颜色为 log1p（Gene Activity），沿用原有归一化和同一套已验收的 UMAP 坐标。活性来自可及性。原生标志可用于查看候选注释及簇内异质性，独立生物学验证需要其他证据。",
  "Accepted UMAP colored by hierarchical annotations using exact original-source ancestry and ordered cells. Final labels may be inherited; annotation_status retains current-round evidence. Gray = unassigned. Coordinates were reused.": "按层级注释着色的 UMAP，沿用来源与细胞顺序均已核对的坐标。最终标签可继承，annotation_status 保留本轮证据。灰色表示未分配。",
  "UMAP colored by accepted native clustering groups. Separation is descriptive, not independent validation of cell identity.": "按已验收的原生聚类着色的 UMAP。群体分离为描述性结果，细胞身份需要独立验证。",
  "Accepted UMAP coordinates. No cluster or cell-type assignment is implied by this coordinate plot.": "已验收的 UMAP 坐标图，仅展示坐标。",
  "Accepted UMAP coordinates colored by the recorded categorical field. Supplied or predicted labels are not independent validation.": "按记录的分类字段对已验收的 UMAP 坐标着色。给定或预测的标签仍需独立验证。",
  "Published figure. See source details below.": "已发布的图表。确切来源见下方。",
  "No compatible accepted UMAP was available for this publication.": "此结果没有兼容的已验收 UMAP。",
  "Figure preview unavailable. Download the saved PNG to inspect it; no analysis was rerun.": "暂无法预览，可下载已保存的 PNG 查看。",
  "Evidence scope & technical qualifications": "证据范围与技术说明",
  "Cell-type assignments are computational predictions, not independently validated biological identities or calibrated confidence.": "细胞类型为计算预测，尚缺少独立生物学验证与置信度校准。",
  "Computational identities and within-data sibling support. Independent biological validation was not performed.": "证据包括计算推断的身份和同一数据内同父分支的支持度，仍需独立生物学验证。",
  "QC input barcodes": "QC 输入条形码",
  "QC retained barcodes": "QC 保留条形码",
  "Branches omitted": "简要视图未收录的分支数",
  "Inherited label cells": "继承标签的细胞数",
  "Levels reached": "达到层级",
  "N branches": "分支数",
  "Terminal populations": "终末群体数",
  "Branch summary": "分支摘要",
  "Population summary": "群体摘要",
  "Maximum levels": "最大层级",
  "Limitations": "局限",
  "Cells": "细胞数",
  "Features": "特征数",
  "Peaks": "峰数",
  "Methods & parameters": "方法与参数",
  "Execution steps for this revision": "此版本的执行步骤",
  "Earlier operations remain in their own results": "先前操作见其对应结果",
  "Step provenance": "步骤来源记录",
  "Accepted argument": "已验收参数",
  "Accepted and effective": "已验收且实际生效",
  "Recorded effective value": "记录的生效值",
  "Recorded invocation": "记录的调用参数",
  "Selected by ASW": "ASW 选定",
  "Retained fitted value": "沿用已拟合值",
  "Explicit value": "显式指定值",
  "Recorded native default": "记录的原生默认值",
  "Selected by Agent": "Agent 选定",
  "No parameters recorded for this step.": "此步骤无已记录参数。",
  "Annotation method": "注释方法",
  "Marker reference": "标志参考",
  "Gene Activity function": "Gene Activity 函数",
  "Detailed evidence": "详细证据",
  "Result reference": "结果引用",
  "Revision": "版本",
  "Output": "输出",
  "Subject": "对象",
  "None specified": "未指定",
  "Result reference details were not saved for this turn.": "此回合未保存结果引用详情。",
  "Explanation": "说明",
  "Model identity is the captured turn profile.": "模型以该回合记录的配置为准。",
  "Exact citations": "确切引用",
  "Accepted field (details)": "已验收字段（详情）",
  "Show evidence": "查看证据",
  "Downloads": "下载",
  "Download": "下载",
  "Additional files": "其他文件",
  "Technical report": "技术报告",
  "Analysis figure": "分析图",
  "Accepted artifact": "已验收产物",
  "Accepted output": "已验收的输出",
  "Annotated original data (H5AD)": "含注释的原始数据（H5AD）",
  "Original measurements and features with accepted cell annotations; private metadata omitted. Coordinates are included only if present in its exact input, without adding another branch’s UMAP.": "包含原始测量、特征与已验收的细胞注释，省略私有元数据。坐标来自该结果的确切输入。",
  "Current-round cell identity and marker evidence": "本轮细胞身份与标志证据",
  "Complete annotation hierarchy": "完整注释层级",
  "Native local subdivision and supporting comparisons": "原生局部细分与支持证据",
  "Accepted tool output; provenance and method details are available with the result.": "已验收的工具输出，结果附有来源和方法详情。",
  "This view is not scientific authority or fresh artifact verification.": "此视图展示保存的证据，科学验收与产物验证以对应记录为准。",
  "Facts describe the accepted source result, not current artifact validity.": "事实描述已验收的来源结果。产物当前有效性需单独查验。",
  "A compact summary is not the complete scientific result; missing detail is not scientific absence.": "摘要仅展示部分结果，完整记录可在下载区获取。",
  "Detailed sidecars and raw artifacts are not read.": "此视图读取已保存的摘要。",
  "Active status is relative to the captured session generation.": "当前结果状态对应所记录的会话版本。",
  "Source size": "源文件大小",
  "Source runs": "来源运行",
  "Operations": "操作",
  "Exact sources are saved in the technical report.": "确切来源已保存在技术报告中。",
  "the registered input": "已登记的输入",
  "Accepted historical PNG. Figure subject metadata is unavailable; no association with the selected field is asserted.": "已验收的历史 PNG。图表主题的元数据不可用，因此无法确认与所选字段的关联。",
  "Accepted Gene Activity on reused UMAP coordinates; no fitting or additional normalization. Accessibility-derived activity is not RNA expression or independent validation.": "使用已验收的 Gene Activity 和已有 UMAP 坐标，沿用现有归一化结果。活性来自可及性，独立生物学验证需要其他证据。",
  "Accepted methods, parameters and execution/provenance record; saved with this analysis.": "与本次分析一同保存的已验收方法、参数、执行记录与来源信息。",
  "Requested — retry if needed": "已请求下载，可按需重试",
  "No downloads are available for this result.": "此结果暂无可下载文件。",
  "View figure": "查看图表",
  "Open full-size PNG": "打开原尺寸 PNG",
  "View result details": "查看结果详情",
  "Continue from this result": "从此结果继续",
  "Adjust parameters": "调整参数",
  "Run with changes": "按修改后的参数运行",
  "Cancel": "取消",
  "Cancel turn": "取消当前请求",
  "Recover saved progress": "恢复已保存的进度",
  "The response was not saved. Existing results are still available. Reopening or retrying does not repeat the analysis.": "回复未保存。已有结果仍可查看。重新打开或重试不会重复运行分析。",
  "No stored displayed response is available for this historical turn.": "该历史回合没有已保存的显示回复。",
  "Submission status unavailable. Retry the same submission or reopen the session.": "暂无法确认提交状态。可重试同一提交或重新打开会话。",
  "No durable turn was found. Reopen the session to continue.": "找不到已保存的回合。请重新打开会话后继续。",
  "The interpreted request could not be matched to the offered data or results. No new analysis was started.": "无法将请求匹配到可用的数据或结果，分析尚未开始。",
  "The saved evidence required for this answer is unavailable or invalid.": "回复所需的已保存证据不可用或无效。",
  "Accepted continuation result. Earlier interruption notices describe prior attempts.": "续接结果已验收。之前的中断提示对应先前的尝试。",
  "Send": "发送",
  "Attach files": "添加文件",
  "Registered input": "已登记输入",
  "Configured resources": "已配置资源",
  "Inputs and declarations": "输入与声明",
  "Describe how each selected input should be used. Configured inputs may provide related settings.": "请说明每个所选输入的用途。已配置的输入可以提供相关设置。",
  "Attach a file or choose a registered input. Uploading does not start an analysis.": "可添加文件或选择已登记输入。上传后由你发起分析。",
  "Attachments are unavailable on this server.": "此服务暂不支持附件。",
  "Specify the value and the operation it applies to.": "请说明参数值及其适用的操作。",
  "No adjustable parameters for this step.": "此步骤没有可调整的参数。",
  "Cell type annotation": "细胞类型注释",
  "Maximum annotation depth": "最大注释深度",
  "Advanced parameters": "高级参数",
  "Shared preparation": "共享准备",
  "Population": "群体",
  "Cluster": "簇",
  "Read only": "只读",
  "Recorded execution details": "已记录的执行详情",
  "Recorded settings": "已记录的设置",
  "Tissue context": "解剖背景",
  "Retry same submission": "重试同一提交",
  "Load earlier messages": "加载更早的消息",
  "Enter for a new line · Ctrl / ⌘ + Enter to send": "Enter 换行 · Ctrl / ⌘ + Enter 发送",
  "File uploads are not configured on this server.": "此服务未配置文件上传。",
  "Attach data": "添加数据",
  "Choose files": "选择文件",
  "Done": "完成",
  "Use accepted results as inputs": "使用已验收结果作为输入",
  "Select the accepted results needed for this request. Then describe your task.": "选择本次请求所需的已验收结果，再描述任务。",
  "Describe an analysis, ask about a result, or answer Agent’s question…": "描述分析任务、询问结果，或回答 Agent 的问题…",
};

function preparationText(language, text) {
  return language === "zh" ? PREPARATION_TEXT_ZH[text] || text : text;
}

function localizeResearchChrome(language) {
  for (const node of document.querySelectorAll("[data-presentation-text]")) {
    const text = preparationText(language, node.dataset.presentationText);
    if (node.textContent !== text) node.textContent = text;
  }
  for (const node of document.querySelectorAll("[data-presentation-label]")) {
    const label = preparationText(language, node.dataset.presentationLabel);
    if (node.getAttribute("aria-label") !== label) node.setAttribute("aria-label", label);
  }
  const input = element("utterance");
  if (input.dataset.presentationPlaceholder) input.placeholder = preparationText(language, input.dataset.presentationPlaceholder);
}

function recheckButton(turn) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "secondary";
  button.textContent = preparationText(turn.language, "Recheck preparation");
  button.disabled = state.posting || Boolean(state.activeTurn && !terminal(state.activeTurn));
  button.addEventListener("click", () => recheckPreparation(turn));
  return button;
}

function renderHistory() {
  const history = element("conversation-history");
  const captured = captureConversationUi(history);
  const followLatest = history.scrollHeight - history.scrollTop - history.clientHeight < 80;
  const scrollTop = history.scrollTop;
  const turns = state.session ? state.session.turns.filter((turn) => turn.utterance || turn.response || turn.rerun_revision_id
    || turn.run_id || turn.preparation_answers?.length || turn.preparation_action || turn.preparation_question) : [];
  const acceptedInputs = new Map(turns.filter((turn) => turn.revision_id && turn.preparation_task_id)
    .map((turn) => [turn.preparation_task_id, new Map((turn.attachments || []).map((a) => [a.resource_id, a.use]))]));
  const visibleFileKeys = new Set(turns.map((turn) =>
    JSON.stringify([state.session.session_id, turn.turn_id, turn.revision_id])));
  for (const key of state.scientificFiles.keys()) {
    if (!visibleFileKeys.has(key)) state.scientificFiles.delete(key);
  }
  if (!turns.length) {
    const empty = document.createElement("p");
    empty.className = "empty-history";
    const welcome = document.createElement("strong");
    const wording = (text) => preparationText(state.session?.language, text);
    welcome.textContent = wording(state.session ? "Start with your data or a question." : "Opening workspace…");
    const help = document.createElement("span");
    help.textContent = wording("Attach files or describe what you want to learn.");
    empty.append(welcome, help);
    history.replaceChildren(empty);
    return;
  }
  history.replaceChildren(...turns.map((turn) => {
    const wording = (text) => preparationText(turn.language, text);
    const article = document.createElement("article");
    article.className = "turn";
    article.dataset.turnId = turn.turn_id;
    if (["zh", "en"].includes(turn.language)) article.lang = turn.language;
    if (turn.utterance) article.append(messageNode(wording("You"), turn.utterance, "user"));
    else if (turn.preparation_answers?.length) article.append(messageNode(wording("You"), turn.preparation_answers.map((answer) =>
      answer.text ?? `${readableLabel(answer.label)} · ${typeof answer.value === "string" ? answer.value
        : typeof answer.value === "boolean" ? wording(answer.value ? "Yes" : "No") : JSON.stringify(answer.value)}`).join("\n"), "user"));
    else if (turn.preparation_action) article.append(messageNode(wording("You"),
      wording(turn.preparation_action === "execute" ? "Run prepared analysis" : "Recheck preparation"), "user"));
    else if (turn.rerun_revision_id) article.append(messageNode(wording("You"), wording("Run with changes"), "user"));
    const submittedAttachments = (turn.attachments || []).filter((a) =>
      turn.submitted_attachment_ids === undefined || turn.submitted_attachment_ids.includes(a.resource_id));
    const accepted = acceptedInputs.get(turn.preparation_task_id);
    let unused = false;
    if (submittedAttachments.length) {
      const attachments = document.createElement("ul"); attachments.className = "message-attachments";
      for (const a of submittedAttachments) {
        const item = document.createElement("li");
        const finalUse = accepted?.get(a.resource_id) || (turn.revision_id ? a.use : null);
        unused ||= finalUse === "staged";
        let display = "Attached to this request";
        if (finalUse === "consumed") display = "Used in the accepted analysis";
        else if (finalUse === "staged") display = "Not used by this request";
        else if (a.use === "offered_for_analysis") display = "Selected for analysis";
        else if (!terminal(turn) || turn.status === "clarification") display = "Awaiting input selection";
        item.textContent = `${a.label} · ${wording(display)}`;
        attachments.append(item);
      }
      (article.querySelector(".user") || article).append(attachments);
    }
    let response = null;
    const question = turn.preparation_question;
    const currentQuestion = question && turn.turn_id === state.session.active_preparation_turn_id;
    const referenceUpload = currentQuestion && question.reference_upload;
    let options = turn.clarification_choices || [];
    if (question) options = currentQuestion ? options.filter((option) => option.requirement_id === question.requirement_id) : [];
    else if (options.length && ["input_role", "parameter"].includes(options[0].action)) options = options.slice(0, 1);
    const savedText = turn.response?.text?.trim() ? turn.response.text : "";
    const archivedQuestion = Boolean(question && turn.response?.clarification?.choices?.length > 1);
    const text = (archivedQuestion ? "" : savedText) || question?.text || (options.some((o) => o.action === "execute_preparation")
      ? wording("The analysis is ready. Start it when you’re ready to proceed.") : "");
    const needsSourceUpload = currentQuestion && question.kind === "input_role" && turn.preparation_recheck;
    const stagedSource = question && (needsSourceUpload || options.some((o) => o.action === "upload_source"))
      && state.attachments.some((a) => a.status === "uploaded") && state.attachments.every((a) => a.status === "uploaded");
    if (text || options.length || referenceUpload || turn.response?.guidance || turn.response?.artifacts?.length) {
      response = messageNode("Agent", text, "assistant");
      if (!text) response.querySelector(".message-text").remove();
      article.append(response);
      if (archivedQuestion && savedText) {
        const original = document.createElement("p");
        original.className = "message-text";
        original.textContent = savedText;
        response.append(parameterDetails(wording("Saved response"), () => [original]));
      }
      if (turn.response?.guidance) response.append(guidanceNode(turn.response.guidance, turn.language));
      if (turn.response?.cluster_refinement) response.append(clusterRefinementControl(turn));
      if (options.length || referenceUpload || needsSourceUpload) {
        const choices = document.createElement("div"); choices.className = "clarification-choices";
        if (question?.single_selection && options.length) {
          const select = document.createElement("select");
          select.setAttribute("aria-label", question.label);
          selectOptions(select, [["", wording("Choose a tissue scope")],
            ...options.map((option) => [option.handle, option.display_label || option.label])]);
          const confirm = document.createElement("button");
          confirm.type = "button";
          confirm.className = "secondary";
          confirm.textContent = wording("Confirm and continue");
          confirm.disabled = true;
          select.disabled = state.posting || Boolean(state.activeTurn && !terminal(state.activeTurn));
          select.addEventListener("change", () => { confirm.disabled = select.disabled || !select.value; });
          confirm.addEventListener("click", () => {
            if (!confirm.disabled) submitRequest("", null, {question_turn_id: turn.turn_id, handle: select.value});
          });
          choices.classList.add("clarification-select");
          choices.append(select, confirm);
        }
        for (const option of question?.single_selection ? [] : options) {
          if (option.action === "input_role") {
            const label = document.createElement("label"); label.textContent = (question?.label || readableLabel(option.port)) + " ";
            const select = document.createElement("select"); select.setAttribute("aria-label", label.textContent.trim() + " file");
            const files = new Map((option.sources || []).map((row) => [row.resource_id, row.label]));
            state.attachments.filter((row) => row.status === "uploaded").forEach((row) => files.set(row.resource.resource_id, row.resource.label));
            selectOptions(select, [["", wording("Choose file")], ...files]);
            const apply = document.createElement("button"); apply.type = "button"; apply.className = "secondary"; apply.textContent = wording("Use this file");
            apply.disabled = state.posting || !files.size;
            apply.addEventListener("click", () => { if (select.value) submitRequest("", null,
              {question_turn_id: turn.turn_id, handle: option.handle + ":" + select.value}); });
            label.append(select, apply); choices.append(label);
            continue;
          }
          if (option.action === "parameter") {
            choices.append(requestedParameterControl(option, turn.turn_id, question?.label, turn.language));
            continue;
          }
          const button = document.createElement("button"); button.type = "button";
          button.className = option.action === "upload_source" ? "secondary preparation-upload" : "secondary";
          button.textContent = option.display_label || option.description || (option.action === "upload_source" ? wording("Attach a file")
            : option.action === "execute_preparation" ? wording("Run prepared analysis") : option.label);
          button.dataset.actionKey = `clarification-choice:${option.handle}`;
          button.disabled = state.posting || Boolean(state.activeTurn && !terminal(state.activeTurn));
          button.addEventListener("click", () => {
            if (option.action === "upload_source") {
              openAttachments();
            } else submitRequest(option.handle.startsWith("annotation-umap:") ? option.label : "", null,
              {question_turn_id: turn.turn_id, handle: option.handle});
          });
          choices.append(button);
        }
        if (referenceUpload) {
          const upload = document.createElement("button");
          upload.type = "button"; upload.className = "secondary preparation-upload"; upload.textContent = wording(question.reference_kind ? referenceUploadKind(turn)[3] : "Add reference FASTA");
          upload.disabled = state.posting || Boolean(state.activeTurn && !terminal(state.activeTurn));
          upload.addEventListener("click", () => openAttachments(turn));
          choices.append(upload);
        }
        if (needsSourceUpload && !stagedSource) {
          const upload = document.createElement("button");
          upload.type = "button"; upload.className = "secondary preparation-upload"; upload.textContent = wording("Attach a file");
          upload.disabled = element("attach-chat-files").disabled;
          upload.addEventListener("click", () => openAttachments());
          choices.append(upload);
        }
        response.append(choices);
      }
      if (turn.preparation_recheck && stagedSource) response.append(recheckButton(turn));
      if (turn.response) loadRequestedArtifacts(turn);
    }
    const status = document.createElement("p");
    status.className = "turn-status-note";
    const liveHere = state.activeTurn?.turn_id === turn.turn_id && !terminal(turn);
    const notes = [];
    if (!liveHere) notes.push(wording(statusLabel(turn.status, turn.response?.kind, turn.revision_id, turn.run_id, turn.steps)));
    if (unused) notes.push(wording("Some attachments were not used by this request"));
    if (turn.revision_id && turn.steps?.some((step) => step.status === "SUCCEEDED" && step.annotation_progress?.continued_from_run_id)) {
      notes.push(wording("Accepted continuation result. Earlier interruption notices describe prior attempts."));
    }
    status.textContent = notes.join(" · ");
    const metadata = document.createElement("details");
    metadata.className = "turn-metadata";
    metadata.dataset.detailKey = "turn-details";
    const metadataLabel = document.createElement("summary");
    metadataLabel.dataset.actionKey = "turn-details";
    metadataLabel.textContent = wording("Turn details");
    metadata.append(metadataLabel);
    const checkpoint = document.createElement("div");
    checkpoint.className = "turn-checkpoint";
    checkpoint.textContent = checkpointText(turn);
    metadata.append(checkpoint);
    if (turn.preparation_recheck && !stagedSource && !options.some((o) => o.action === "execute_preparation")) {
      metadata.append(recheckButton(turn));
    }
    if (Object.prototype.hasOwnProperty.call(turn, "base_revision_id")) {
      const captured = document.createElement("div");
      captured.className = "turn-checkpoint";
      captured.textContent = `Captured base revision: ${turn.base_revision_id || "None"} · Generation: ${turn.base_generation}`;
      metadata.append(captured);
    }
    const scientific = turn.response && turn.response.scientific;
    if (scientific) {
      if (scientific.limitations?.length) {
        const note = document.createElement("p"); note.className = "result-caution small";
        note.textContent = scientific.limitations.join(" "); metadata.append(note);
      }
      const targets = document.createElement("div");
      targets.className = "turn-checkpoint";
      if (scientific.targets) {
        targets.append(textList(scientific.targets.map((target) =>
          `${wording("Result reference")}: ${wording("Revision")} ${target.revision_id} · ${wording("Output")} ${target.output_name} · ${wording("Subject")} ${target.subject === null ? wording("None specified") : target.subject}`)));
      } else {
        targets.textContent = wording("Result reference details were not saved for this turn.");
      }
      metadata.append(targets);
      if (scientific.availability) {
        const explanation = document.createElement("p");
        explanation.textContent = `${wording("Explanation")}: ${scientific.availability}. ${wording("Model identity is the captured turn profile.")}`;
        metadata.append(explanation);
      }
      if (scientific.citations?.length) {
        const references = document.createElement("details");
        const label = document.createElement("summary"); label.textContent = wording("Exact citations");
        references.append(label, evidenceValueNode(scientific.citations)); metadata.append(references);
      }
    }
    const discussed = [...new Set((scientific?.targets || []).map((target) => target.revision_id))];
    const resultRevision = turn.revision_id || (discussed.length === 1 ? discussed[0] : null);
    if (resultRevision) {
      const result = document.createElement("button");
      result.className = "secondary view-result";
      result.type = "button";
      result.dataset.actionKey = "view-result";
      result.textContent = wording("View result details");
      result.title = turn.response && turn.response.kind === "execute"
        ? `View created result revision ${resultRevision}` : `View revision ${resultRevision}`;
      result.addEventListener("click", () => {
        showWorkspacePanel("results");
        element("evidence-panel").open = false;
        element("artifact-panel").open = true;
        loadRevision(resultRevision);
        const details = element("scientific-details");
        details.focus({ preventScroll: true });
      });
      (response || article).append(result);
      if (turn.revision_id && ["activated", "stale", "succeeded"].includes(turn.status)) {
        for (const [label, action, key] of [
          ["Continue from this result", () => continueFromResult(resultRevision), "continue-result"],
          ["Adjust parameters", () => openResultParameters(resultRevision), "adjust-parameters"],
        ]) {
          const button = document.createElement("button"); button.type = "button"; button.className = "secondary result-action";
          button.textContent = wording(label); button.dataset.actionKey = key;
          button.addEventListener("click", () => action().catch(showError));
          (response || article).append(button);
        }
      }
    }
    if (notes.length) article.append(status);
    article.append(metadata);
    const error = turn.error || turn.response && turn.response.error;
    if (error) {
      const note = document.createElement("div");
      note.className = "turn-error";
      note.textContent = errorText(error, turn.language);
      article.append(note);
      if ((!turn.response && ["interrupted", "cancelled"].includes(turn.status)) || error.code === "INTERACTIVE_PROCESSING_INTERRUPTED" || (turn.status === "finalizing" && turn.response)) {
        const recover = document.createElement("button");
        recover.type = "button"; recover.className = "secondary";
        recover.textContent = wording("Recover saved progress");
        recover.addEventListener("click", async () => {
          recover.disabled = true;
          const sessionId = state.session.session_id, epoch = state.epoch;
          try {
            await api(`${turnPath(sessionId, turn.turn_id)}/recover`, "POST");
            await refreshCurrentSession(sessionId, epoch);
          } catch (failure) { showError(failure); }
          finally { recover.disabled = false; }
        });
        article.append(recover);
      }
    }
    return article;
  }));
  restoreConversationUi(history, captured);
  history.scrollTop = followLatest ? history.scrollHeight : scrollTop;
}

function updateControls() {
  const busy = state.posting || Boolean(state.activeTurn && !terminal(state.activeTurn));
  const cannotSubmit = !state.session || !state.models.length || busy || state.opening || state.restoringAttachments || state.attachments.some((a) => a.status !== "uploaded") || Boolean(state.upload) || Boolean(state.fastqCompletion && state.fastqCompletion.pending);
  element("submit-turn").disabled = cannotSubmit;
  element("attach-chat-files").disabled = !state.session || !state.resourcesEnabled || busy || state.opening || state.restoringAttachments;
  document.querySelectorAll(".preparation-upload").forEach((button) => { button.disabled = element("attach-chat-files").disabled; });
  document.querySelectorAll("#chat-attachments button").forEach((button) => { button.disabled = busy; });
  document.querySelectorAll(".guidance-select").forEach((button) => { button.disabled = cannotSubmit; });
  document.querySelectorAll(".requested-parameter input, .requested-parameter select, .requested-parameter button")
    .forEach((control) => { control.disabled = cannotSubmit; });
  element("utterance").disabled = !state.session;
  document.querySelectorAll(".result-action").forEach((button) => { button.disabled = cannotSubmit; });
  element("request-result-choices").querySelectorAll("input").forEach((input) => { input.disabled = cannotSubmit; });
  element("new-session").disabled = state.opening || state.posting;
  element("reopen-session").disabled = state.opening;
  element("recent-sessions").disabled = state.opening || state.posting;
  const cancel = element("cancel-turn");
  cancel.hidden = !(state.activeTurn && state.activeTurn.run_id &&
    ["planning", "validated", "running"].includes(state.activeTurn.status) && !terminal(state.activeTurn));
  cancel.disabled = cancel.hidden || state.posting;
  const uploading = Boolean(state.upload && state.upload.status === "uploading")
    || Boolean(state.fastqCompletion && state.fastqCompletion.pending);
  element("resource-choice").disabled = !state.resourcesEnabled || !state.resources.length || uploading;
  element("add-scientific-input").disabled = !canAddScientificInput() || uploading;
  document.querySelectorAll(".remove-scientific-input").forEach((button) => { button.disabled = uploading; });
  element("chat-files").disabled = !state.resourcesEnabled || uploading;
  element("browse-chat-files").disabled = !state.resourcesEnabled || uploading;
  element("browse-declared-file").disabled = !state.resourcesEnabled || uploading;
  element("upload-type").disabled = !state.resourcesEnabled || uploading;
  element("upload-index").disabled = !state.resourcesEnabled || uploading || !state.upload;
  element("clear-upload-index").hidden = !(state.upload && state.upload.index);
  element("clear-upload-index").disabled = uploading;
  element("upload-file-button").disabled = !state.resourcesEnabled || !state.upload || uploading;
  element("upload-file-button").textContent = state.upload && state.upload.status === "failed" ? "Retry upload" : "Upload";
  element("clear-upload").hidden = !state.upload;
  element("input-choice").disabled = !element("input-choice").options.length || element("input-choice").options.length === 1 || uploading;
  const completing = Boolean(state.fastqCompletion && state.fastqCompletion.pending);
  for (const id of ["fastq-library", "fastq-layout", "fastq-role", "fastq-lane", "fastq-chunk", "fastq-compression", "fastq-collection-label"]) {
    element(id).disabled = !state.resourcesEnabled || uploading || completing;
  }
  document.querySelectorAll(".fastq-member input").forEach((node) => { node.disabled = uploading || completing; });
  element("complete-fastq-collection").disabled = !state.resourcesEnabled || !state.fastqMembers.length || uploading || completing || Boolean(state.upload);
  element("complete-fastq-collection").textContent = completing ? "Completing library…" : "Complete FASTQ library";
}

function stepLabel(step) {
  if (step.tool_name === "annotate_scATAC_cell_types") return step.tool_name;
  return step.function_name || readableLabel(step.tool_name);
}

function trainingProgressView(progress, language) {
  const zh = language === "zh";
  const phases = {
    preparing_data: ["Preparing data", "准备数据"], loading_model: ["Loading model", "加载模型"],
    iterations_complete: ["Iterations complete · finalizing training", "迭代已完成 · 正在完成训练"],
    preparing_ot: ["Preparing optimal transport", "准备最优传输"], training: ["Training", "训练"],
    saving_checkpoint: ["Saving checkpoint", "保存检查点"], evaluating_reference: ["Evaluating reference", "评估参考数据"],
    verifying_publication: ["Verifying publication", "验证发布"]
  };
  const box = document.createElement("div");
  box.className = "step-progress-summary";
  const parts = [(phases[progress.phase] || ["Running", "执行中"])[zh ? 1 : 0]];
  const {completed, total, updates, skipped} = progress;
  const counted = Number.isSafeInteger(total) && total > 0 && Number.isSafeInteger(completed) && completed >= 0 && completed <= total;
  if (counted) parts.push(zh ? `迭代 ${completed}/${total}` : `${completed}/${total} iterations`);
  if (Number.isSafeInteger(updates)) parts.push(zh ? `更新 ${updates} 次` : `${updates} optimizer updates`);
  if (Number.isSafeInteger(skipped)) parts.push(zh ? `跳过 ${skipped} 次` : `${skipped} skipped`);
  parts.push(zh ? `已用 ${progress.elapsed_seconds} 秒` : `${progress.elapsed_seconds} s elapsed`);
  box.textContent = parts.join(" · ");
  if (counted) {
    const bar = document.createElement("progress");
    bar.className = "step-progress-bar";
    bar.max = total; bar.value = completed;
    bar.setAttribute("aria-label", zh ? "训练迭代" : "Training iterations");
    box.append(bar);
  }
  return box;
}

function annotationProgressText(progress, status, language) {
  const wording = (text) => preparationText(language, text);
  const parts = [];
  if (progress.level != null) parts.push(language === "zh" ? `第 ${progress.level} 层` : `Level ${progress.level}`);
  parts.push(language === "zh" ? `已完成 ${progress.completed_children} 个原生子步骤`
    : `Native child steps completed: ${progress.completed_children}`);
  if (status !== "succeeded" && progress.pending_branches != null) {
    parts.push(language === "zh" ? `已知待处理分支 ${progress.pending_branches} 个`
      : `Known pending branches: ${progress.pending_branches}`);
  }
  if (status === "running") {
    const current = progress.running.find((child) => child.function_name)?.function_name;
    const latest = progress.function_name || (progress.children || []).findLast(
      (child) => child.function_name && child.status === "SUCCEEDED")?.function_name;
    if (current) parts.push(wording("Native operation running: ") + current);
    else if (latest) parts.push(wording("Most recent native operation: ") + latest);
  }
  return parts.join(" · ");
}

function stepProgress(steps, status, expanded, language) {
  const wording = (text) => preparationText(language, text);
  const section = document.createElement("div");
  if (!steps.length) return section;
  const summary = document.createElement("p"); summary.className = "step-progress-summary";
  section.append(summary);

  const completed = steps.filter((step) => step.status === "SUCCEEDED").length;
  const running = status === "running" ? steps.filter((step) => step.executing ?? (step.status === "RUNNING")) : [];
  const current = running.at(-1);
  const position = current ? steps.indexOf(current) + 1 : completed;
  const interrupted = status === "interrupted";
  const cancelled = status === "cancelled";
  const displayStatus = (step) => {
    if (cancelled && ["PENDING", "RUNNING", "SKIPPED"].includes(step.status)) return "Cancelled";
    if (interrupted && step.status === "RUNNING") return "Interrupted";
    if (running.includes(step)) return "Running";
    if (status === "running" && step.executing === false) return "Native unit active";
    return readableLabel(step.status.toLowerCase());
  };
  if (steps.length === 1) {
    summary.textContent = stepLabel(steps[0]) + " · " + wording(displayStatus(steps[0]));
    if (current) summary.className += " operation-running";
  } else {
    summary.textContent = position + "/" + steps.length;
    if (interrupted) summary.textContent += " · " + wording("Interrupted. No automatic retry.");
    else if (cancelled) summary.textContent += " · " + wording("Cancelled");
    else if (status === "failed") summary.textContent += " · " + wording("Failed");
    else if (current) {
      summary.textContent += " · " + wording("Running: ") + stepLabel(current);
      if (running.length > 1) {
        summary.textContent += " · " + wording("Also running: ") + running.slice(0, -1).map(stepLabel).join(", ");
      }
    } else if (completed === steps.length) summary.textContent += " · " + wording("Steps completed");
    const bar = document.createElement("progress"); bar.className = "step-progress-bar";
    bar.max = steps.length; bar.value = position;
    bar.setAttribute("aria-label", wording("Step progress"));
    bar.setAttribute("aria-valuetext", summary.textContent);
    section.append(bar);
  }
  const details = document.createElement("details"); details.open = expanded;
  details.dataset.detailKey = "execution-steps";
  const title = document.createElement("summary"); title.textContent = wording("Step details");
  const list = document.createElement("ol"); list.className = "step-detail-list";
  for (const step of steps) {
    const label = displayStatus(step);
    const text = stepLabel(step) + " · " + wording(label);
    const item = document.createElement("li"); item.textContent = text;
    if (step.error_message) { const error = document.createElement("p"); error.className = "turn-error"; error.textContent = step.error_message; item.append(error); }
    if (step.training_progress) section.append(trainingProgressView(step.training_progress, language));
    if (step.annotation_progress) {
      const progress = step.annotation_progress;
      const activity = document.createElement("p");
      activity.className = "step-progress-summary";
      activity.textContent = (steps.length > 1 ? stepLabel(step) + " · " : "") +
        annotationProgressText(progress, label.toLowerCase(), language);
      section.append(activity);
      const note = document.createElement("p");
      const branch = progress.branch_id ? wording("Branch: ") + progress.branch_id : null;
      const operation = progress.operation_id ? wording("Operation ID: ") + progress.operation_id : null;
      const outcome = progress.outcome ? wording("Recorded outcome: ") + progress.outcome : null;
      note.textContent = [branch, operation, outcome].filter(Boolean).join(" · ");
      if (note.textContent) item.append(note);
    }
    list.append(item);
  }
  details.append(title, list); section.append(details); return section;
}

function renderExecution() {
  const language = state.activeTurn?.language || state.session?.language;
  localizeResearchChrome(language);
  const live = state.activeTurn && !terminal(state.activeTurn);
  element("turn-status").parentElement.hidden = !state.posting && !live;
  element("turn-status").textContent = state.posting ? preparationText(language, "Submitting request…") : state.activeTurn
    ? preparationText(language, statusLabel(state.activeTurn.status, state.activeTurn.response?.kind,
      state.activeTurn.revision_id, state.activeTurn.run_id, state.activeTurn.steps)) : preparationText(language, "Ready");
  element("turn-status").title = state.activeTurn ? checkpointText(state.activeTurn) : "";
  const steps = state.activeTurn && state.activeTurn.steps || [];
  const list = element("step-status");
  const showProgress = steps.length > 0;
  element("turn-status").classList.toggle("operation-running", live && !showProgress && state.activeTurn.status === "running");
  list.hidden = !showProgress;
  const expanded = list.querySelector("details")?.open || false;
  list.replaceChildren(...(showProgress ? [stepProgress(steps, state.activeTurn.status, expanded, language)] : []));
  updateControls();
}

function mergeTurn(turn) {
  if (!state.session || turn.session_id !== state.session.session_id) return;
  const turns = [...state.session.turns];
  const index = turns.findIndex((item) => item.turn_id === turn.turn_id);
  if (index === -1) turns.push(turn); else turns[index] = turn;
  const language = turn.language || state.session.language;
  const languageChanged = language !== state.session.language;
  state.session = { ...state.session, turns, language };
  // A 202 receipt is transient. Clear only references echoed by a captured turn.
  if (state.submission && state.submission.body.turn_id === turn.turn_id && turn.attachments) {
    const captured = new Set(turn.submitted_attachment_ids ?? turn.attachments.map((a) => a.resource_id));
    state.attachments = state.attachments.filter((a) => !a.resource || !captured.has(a.resource.resource_id));
    saveAttachments(); renderAttachments(); inputContext();
  }
  renderHistory();
  if (languageChanged) {
    renderRevisionHistory();
    if (state.viewedRevisionId) loadRevision(state.viewedRevisionId);
  }
}

function stopPolling() {
  clearTimeout(state.timer);
  state.timer = null;
  state.pollEpoch += 1;
}

// Display choice only: revisions and their active identity always come from Agent.
function revisionToDisplay(previous, view, viewedRevisionId) {
  const offered = (id) => view.revisions.some((revision) => revision.revision_id === id);
  const sameSession = previous && previous.session_id === view.session_id;
  const historicalPreview = sameSession && viewedRevisionId
    && viewedRevisionId !== previous.active_revision_id && offered(viewedRevisionId);
  if (historicalPreview) return viewedRevisionId;
  if (view.active_revision_id && offered(view.active_revision_id)) return view.active_revision_id;
  // No active revision is not permission to select an arbitrary historical output.
  return sameSession && offered(viewedRevisionId) ? viewedRevisionId : null;
}

function displaySession(view, preferredRevisionId = null, addRecent = false) {
  const previous = state.session;
  const nextRevisionId = preferredRevisionId && view.revisions.some((revision) => revision.revision_id === preferredRevisionId)
    ? preferredRevisionId : revisionToDisplay(previous, view, state.viewedRevisionId);
  const refreshRevision = !state.revision || state.revision.revision_id !== nextRevisionId
    || !previous || previous.session_id !== view.session_id
    || (state.revision.language || null) !== (view.language || null)
    || (!state.revision.result && view.turns.some((turn) => turn.turn_id === state.revision.turn_id && turn.response));
  state.session = view;
  localizeResearchChrome(view.language);
  refreshRequestOptions(view.session_id);
  rememberSession(view, addRecent);
  if (state.attachmentSession !== view.session_id) restoreAttachments(view.session_id);
  state.durableTurnIds = new Set(view.turns.map((turn) => turn.turn_id));
  element("session-input").value = view.session_id;
  element("history-notice").hidden = !view.history_truncated;
  renderHistory();
  renderRevisionHistory();
  if (nextRevisionId) {
    if (refreshRevision) loadRevision(nextRevisionId);
    else {
      // Immutable result content stays in place while only Session context changes.
      state.revision = { ...state.revision, is_active: nextRevisionId === view.active_revision_id,
        session_generation: view.generation };
      renderRevisionContext(state.revision);
    }
  } else clearRevisionView();
  renderResultNavigation();
  updateControls();
}

async function refreshCurrentSession(sessionId, epoch, addRecent = false) {
  const view = await api(sessionPath(sessionId));
  if (epoch === state.epoch && state.session && sessionId === state.session.session_id) displaySession(view, null, addRecent);
}

function watchTurn(sessionId, turnId) {
  stopPolling();
  const pollEpoch = state.pollEpoch;
  const epoch = state.epoch;
  const tick = async () => {
    if (epoch !== state.epoch || pollEpoch !== state.pollEpoch) return;
    try {
      const turn = await api(`${turnPath(sessionId, turnId)}/status`);
      if (epoch !== state.epoch || pollEpoch !== state.pollEpoch) return;
      state.activeTurn = turn;
      mergeTurn(turn);
      renderExecution();
      saveConveniences();
      showError(turn.error || turn.response && turn.response.error || null);
      if (!terminal(turn) && turn.revision_id && state.session && !state.session.revisions.some((revision) => revision.revision_id === turn.revision_id)) {
        // Scientific acceptance can precede the immutable response. Refresh its
        // authoritative result view without publishing pending delivery bytes.
        try {
          await refreshCurrentSession(sessionId, epoch);
        } catch (error) {
          if (epoch === state.epoch) showError(error);
        }
        if (epoch !== state.epoch || pollEpoch !== state.pollEpoch) return;
      }
      if (terminal(turn)) {
        stopPolling();
        const submittedHere = state.submission?.body.turn_id === turn.turn_id;
        state.submission = null;
        element("retry-turn").hidden = true;
        try {
          await refreshCurrentSession(sessionId, epoch, submittedHere);
        } catch (error) {
          if (epoch === state.epoch) showError(error);
        }
        if (epoch !== state.epoch) return;
        state.activeTurn = null;
        // The persisted conversation displays the outcome. Leave the completed
        // step details available until the next submission or Session change.
        updateControls();
        saveConveniences();
        return;
      }
    } catch (error) {
      if (epoch !== state.epoch || pollEpoch !== state.pollEpoch) return;
      showError(error);
      if (state.submission) element("retry-turn").hidden = false;
      if (error.status && error.status !== 503) {
        stopPolling();
        if (!state.durableTurnIds.has(turnId)) {
          state.activeTurn = null;
          if (state.session) {
            state.session = { ...state.session, turns: state.session.turns.filter((turn) => turn.turn_id !== turnId) };
            renderHistory();
          }
          element("turn-status").textContent = preparationText(state.session?.language, state.submission
            ? "Submission status unavailable. Retry the same submission or reopen the session."
            : "No durable turn was found. Reopen the session to continue.");
          updateControls();
          saveConveniences();
        }
        return;
      }
    }
    state.timer = setTimeout(tick, POLL_INTERVAL_MS);
  };
  tick();
}

async function openSession(sessionId, resumeTurnId = "", preferredRevisionId = null, addRecent = false) {
  const epoch = ++state.epoch;
  stopPolling();
  state.opening = true;
  renderExecution();
  showError(null);
  try {
    const view = await api(sessionPath(sessionId));
    if (epoch !== state.epoch) return;
    if (state.session?.session_id !== sessionId) element("utterance").value = "";
    state.attachmentSession = null;
    state.revision = null;
    state.scientificFiles.clear();
    state.submission = null;
    state.activeTurn = null;
    element("retry-turn").hidden = true;
    const current = [...view.turns].reverse().find((turn) => (turn.utterance || turn.response || turn.rerun_revision_id) && !terminal(turn));
    const requested = resumeTurnId && view.turns.find((turn) => turn.turn_id === resumeTurnId);
    const requestedConversation = requested && (requested.utterance || requested.response);
    const pendingId = requestedConversation && !terminal(requested) ? requested.turn_id : current ? current.turn_id : resumeTurnId && !requested ? resumeTurnId : "";
    if (pendingId) {
      state.activeTurn = requested || current || { session_id: sessionId, turn_id: pendingId, status: "submitted", steps: [] };
    }
    displaySession(view, preferredRevisionId, addRecent);
    if (pendingId) {
      renderExecution();
      watchTurn(sessionId, pendingId);
    }
    saveConveniences();
  } catch (error) {
    if (epoch === state.epoch) {
      if (error.code === "INTERACTIVE_SESSION_NOT_FOUND") writeRecentSessions(recentSessions().filter((r) => r.id !== sessionId));
      element("session-input").value = state.session?.session_id || "";
      renderRecentSessions();
      showError(error);
      if (state.activeTurn && !terminal(state.activeTurn)) watchTurn(state.activeTurn.session_id, state.activeTurn.turn_id);
    }
  } finally {
    if (epoch === state.epoch) {
      state.opening = false;
      updateControls();
    }
  }
}

function newTurnId() {
  if (crypto.randomUUID) return crypto.randomUUID();
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

async function postSubmission(submission) {
  const epoch = state.epoch;
  state.posting = true;
  element("retry-turn").hidden = true;
  showError(null);
  renderExecution();
  try {
    await api(`${sessionPath(submission.sessionId)}/turns`, "POST", submission.body);
    if (epoch !== state.epoch) return;
    if (element("utterance").value === submission.body.utterance) element("utterance").value = "";
    closeParameters();
    element("request-result-choices").querySelectorAll("input").forEach((input) => { input.checked = false; });
    watchTurn(submission.sessionId, submission.body.turn_id);
  } catch (error) {
    if (epoch !== state.epoch) return;
    showError(error);
    if (!error.status || error.status >= 500) {
      element("retry-turn").hidden = false;
      watchTurn(submission.sessionId, submission.body.turn_id);
    } else {
      state.submission = null;
      state.activeTurn = null;
      element("turn-status").textContent = preparationText(state.session?.language, "Request rejected");
      try { await refreshCurrentSession(submission.sessionId, epoch); } catch (_) {}
    }
  } finally {
    if (epoch === state.epoch) {
      state.posting = false;
      if (state.activeTurn) renderExecution(); else updateControls();
      saveConveniences();
    }
  }
}

function modelDescription() {
  const choice = state.models.find((m) => m.profile_id === element("model-choice").value);
  element("model-choice").title = choice ? `${choice.provider_id} · ${choice.model_id}` : "";
  saveConveniences();
}

function inputContext() {
  // Repeat the operator-admitted display label without deriving scientific context.
  const choice = element("input-choice").selectedOptions[0];
  const resources = [...selectedResourceIds().map((id) => state.resources.find((choice) => choice.resource_id === id)),
    ...state.attachments.filter((a) => a.resource && a.resource.input_type === "h5ad").map((a) => a.resource)];
  const multiple = resources.length > 1 || state.selectedResourceIds.length > 0;
  const labels = [...resources.map((resource, index) => `${multiple ? `${index + 1}. ` : ""}${resource.label}`),
    choice && choice.value ? choice.textContent : ""].filter(Boolean);
  const label = labels.length ? labels.join(" · ") : "none selected";
  element("selected-input-context").textContent = `Additional configured inputs: ${label}`;
  element("selected-input-context").hidden = !selectedResourceIds().length && !(choice && choice.value);
  const fragments = selectedResourceType() === "external_fragments";
  const bam = selectedResourceType() === "bam";
  const fastq = selectedResourceType() === "fastq";
  const configuredDefaults = state.inputSets.filter((item) => item.fragments_default === true);
  const bamDefaults = state.inputSets.filter((item) => item.bam_default === true);
  const fastqDefaults = state.inputSets.filter((item) => item.fastq_default === true);
  element("input-choice").options[0].textContent = fragments
    ? configuredDefaults.length === 1 ? "Use explicitly configured fragments default" : "Choose approved fragments declarations"
    : bam ? bamDefaults.length === 1 ? "Use explicitly configured BAM context" : "Choose configured BAM inputs"
      : fastq ? fastqDefaults.length === 1 ? "Use explicitly configured FASTQ context" : "Choose configured FASTQ inputs"
        : "No structured inputs";
  element("input-choice-help").textContent = fragments
    ? "Choose an approved fragments declaration set with a reference, source profile and namespace. Missing prerequisites are reported when you send the request."
    : bam ? "Describe how you want to process this BAM. Missing inputs will be requested before analysis."
      : fastq ? "Describe how you want to process this FASTQ library. Reference and barcode requirements depend on the analysis."
        : multiple ? preparationText(state.session?.language, "Describe how each selected input should be used. Configured inputs may provide related settings.")
          : "Choose configured inputs or declarations for an uploaded source.";
  for (const option of element("input-choice").options) {
    const configured = state.inputSets.find((item) => item.input_set_id === option.value);
    option.disabled = Boolean(option.value) && (multiple && configured && (configured.h5ad_companion === true
      || configured.fragments_companion === true || configured.bam_companion === true || configured.fastq_companion === true)
      || fragments && !(configured && configured.fragments_companion === true)
      || bam && !(configured && configured.bam_companion === true)
      || fastq && !(configured && configured.fastq_companion === true));
    option.hidden = option.disabled;
  }
  element("configured-input-controls").hidden = !Array.from(element("input-choice").options)
    .some((option) => option.value && !option.disabled);
  const irrelevant = element("configured-input-controls").hidden;
  element("scientific-input-settings").hidden = irrelevant || Boolean(state.referenceQuestion && element("attachment-dialog").open);

}

function selectedResourceIds() {
  const current = element("resource-choice").value;
  return [...state.selectedResourceIds, ...(current && !state.selectedResourceIds.includes(current) ? [current] : [])];
}

function canAddScientificInput() {
  const ids = selectedResourceIds();
  return Boolean(element("resource-choice").value) && ids.length < MAX_SELECTED_RESOURCES
    && ids.every((id) => state.resources.some((resource) => resource.resource_id === id && ["h5ad", "groups"].includes(resource.input_type)));
}

function renderSelectedResources() {
  const list = element("selected-scientific-inputs");
  const ids = selectedResourceIds();
  list.hidden = !ids.length;
  list.replaceChildren(...ids.map((id) => {
    const resource = state.resources.find((choice) => choice.resource_id === id);
    const item = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = resource.label;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "secondary remove-scientific-input";
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", `Remove ${resource.label} from selected inputs`);
    remove.addEventListener("click", () => {
      state.selectedResourceIds = state.selectedResourceIds.filter((value) => value !== id);
      if (element("resource-choice").value === id) element("resource-choice").value = "";
      renderResources(element("resource-choice").value);
    });
    item.append(label, remove);
    return item;
  }));
}

function selectedResourceType() {
  if (selectedResourceIds().length > 1) return null;
  const resource = state.resources.find((choice) => choice.resource_id === selectedResourceIds()[0]);
  const attached = state.attachments.filter((a) => a.resource && a.resource.input_type === "h5ad");
  return resource ? resource.input_type : state.upload ? state.upload.inputType : attached.length === 1 ? "h5ad" : null;
}

function selectedCompanion(inputType = selectedResourceType()) {
  if (selectedResourceIds().length > 1) return false;
  return state.inputSets.some((choice) => choice.input_set_id === element("input-choice").value &&
    (inputType === "external_fragments" ? choice.fragments_companion === true :
      inputType === "h5ad" ? choice.h5ad_companion === true :
        inputType === "bam" ? choice.bam_companion === true :
          inputType === "fastq" ? choice.fastq_companion === true :
            choice.h5ad_companion === true || choice.fragments_companion === true || choice.bam_companion === true || choice.fastq_companion === true));
}

function saveResourceSelection() {
  // This convenience is rechecked against the server catalog and sent per turn.
  try { sessionStorage.setItem(RESOURCE_STORAGE_KEY, element("resource-choice").value); } catch (_) {}
  try { sessionStorage.setItem(MULTI_RESOURCE_STORAGE_KEY, JSON.stringify(selectedResourceIds())); } catch (_) {}
}

function uploadStatus(text, failed = false, completed = false) {
  element("upload-status").textContent = text;
  element("upload-status").classList.toggle("upload-error", failed);
  element("upload-status").hidden = !failed && !state.upload && !completed;
}

function renderResources(selectedId = "", restoreSavedSelection = false) {
  const selected = state.resources.find((choice) => choice.resource_id === selectedId);
  const canSelect = selected && (restoreSavedSelection || !state.selectedResourceIds.length || ["h5ad", "groups"].includes(selected.input_type));
  if (selected && !canSelect) state.selectedResourceIds = selectedResourceIds();
  const none = document.createElement("option");
  none.value = "";
  none.textContent = "No uploaded input selected";
  element("resource-choice").replaceChildren(none, ...state.resources.map((choice) => {
    const option = document.createElement("option");
    option.value = choice.resource_id;
    const role = choice.input_type === "external_fragments" ? `Fragments${choice.has_source_index === true ? " + TBI" : ""}` : choice.input_type === "bam" ? "BAM" : choice.input_type === "fastq" ? "FASTQ library" : choice.input_type === "groups" ? "Cell groups" : "H5AD";
    option.textContent = `${choice.label} · ${role} · registered`;
    option.disabled = state.selectedResourceIds.includes(choice.resource_id)
      || state.selectedResourceIds.length > 0 && !["h5ad", "groups"].includes(choice.input_type);
    return option;
  }));
  if (canSelect) {
    element("resource-choice").value = selectedId;
  }
  if (selectedResourceIds().length === 1 && !state.selectedResourceIds.length && !selectedCompanion()) element("input-choice").value = "";
  renderSelectedResources();
  saveResourceSelection();
  saveConveniences();
  inputContext();
  updateControls();
  return Boolean(selectedId && element("resource-choice").value === selectedId);
}

async function loadResources() {
  let selectedId = "";
  let savedIds = [];
  try { selectedId = sessionStorage.getItem(RESOURCE_STORAGE_KEY) || ""; } catch (_) {}
  try {
    const saved = JSON.parse(sessionStorage.getItem(MULTI_RESOURCE_STORAGE_KEY) || "[]");
    if (Array.isArray(saved) && saved.length <= MAX_SELECTED_RESOURCES
        && new Set(saved).size === saved.length && saved.every((id) => typeof id === "string")) savedIds = saved;
  } catch (_) {}
  try {
    const catalog = await api("/resources");
    state.resourcesEnabled = catalog.enabled === true;
    state.uploadMaxBytes = Number.isSafeInteger(catalog.upload_max_bytes) && catalog.upload_max_bytes > 0 ? catalog.upload_max_bytes : null;
    element("upload-limit").textContent = state.resourcesEnabled
      ? `Up to 16 files per message${state.uploadMaxBytes ? ` · ${formatBytes(state.uploadMaxBytes)} per file` : ""}`
      : "File uploads are not configured on this server.";
    state.resources = state.resourcesEnabled ? catalog.choices : [];
    state.fastqMembers = state.resourcesEnabled && Array.isArray(catalog.fastq_members) ? catalog.fastq_members : [];
    savedIds = savedIds.filter((id) => state.resources.some((choice) => choice.resource_id === id));
    if (savedIds.length) {
      selectedId = savedIds[savedIds.length - 1];
      state.selectedResourceIds = savedIds.slice(0, -1);
    }
    renderFastqMembers();
    const selected = state.resources.find((choice) => choice.resource_id === selectedId);
    renderResources(element("input-choice").value && !state.selectedResourceIds.length
      && !selectedCompanion(selected && selected.input_type) ? "" : selectedId, true);
    uploadStatus(preparationText(state.session?.language, state.resourcesEnabled
      ? "Attach a file or choose a registered input. Uploading does not start an analysis."
      : "Attachments are unavailable on this server."));
  } catch (error) {
    state.resourcesEnabled = false;
    state.resources = [];
    state.selectedResourceIds = [];
    state.fastqMembers = [];
    renderFastqMembers();
    renderResources();
    uploadStatus(`${error.code}: ${error.message}`, true);
  }
}

function clearPendingUpload(keepFile = false) {
  const upload = state.upload;
  state.upload = null;
  if (upload && upload.request) upload.request.abort();
  if (!keepFile) element("chat-files").value = "";
  element("upload-index").value = "";
  element("upload-progress").hidden = true;
  uploadStatus("No file awaiting upload. You can send a message without an attachment.");
  updateControls();
}

function renderUploadType() {
  element("reference-taxon-field").hidden = !state.referenceQuestion?.preparation_question.needs_taxonomy_id;
  const type = referenceUploadKind(state.referenceQuestion)?.[0] || element("upload-type").value;
  const fasta = type === "fasta", fragments = type === "external_fragments", fastq = type === "fastq";
  element("declared-transfer").hidden = !(state.referenceQuestion || fasta || state.upload || element("advanced-uploads").open);
  element("upload-index-fields").hidden = !(fragments || fasta);
  document.querySelector('label[for="upload-index"]').textContent = fasta ? "FAI index (optional; generated if omitted)" : "Paired TBI index (optional)";
  element("upload-index").accept = fasta ? ".fai" : ".tbi";
  element("fastq-fields").hidden = !fastq;
  element("fastq-collection-fields").hidden = !fastq;
}

function fastqAttribution() {
  return Object.freeze({ library_id: element("fastq-library").value,
    fastq_layout: element("fastq-layout").value, role: element("fastq-role").value,
    lane: element("fastq-lane").value, chunk: element("fastq-chunk").value,
    compression: element("fastq-compression").value });
}

function selectedFastqMembers() {
  return Array.from(document.querySelectorAll(".fastq-member input:checked")).map((node) => node.value);
}

function renderFastqMembers(selectId = "") {
  const selected = new Set(selectedFastqMembers());
  if (selectId) selected.add(selectId);
  element("fastq-members").replaceChildren(...state.fastqMembers.map((member) => {
    const row = document.createElement("label");
    row.className = "fastq-member";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = member.resource_id;
    checkbox.checked = selected.has(member.resource_id);
    const text = document.createElement("span");
    const facts = member.fastq_attribution;
    text.textContent = `${member.label} · ${facts.library_id} · ${facts.role} · lane ${facts.lane || "unspecified"} / chunk ${facts.chunk}`;
    row.append(checkbox, text);
    return row;
  }));
}

function fastqCollectionStatus(text, failed = false) {
  element("fastq-collection-status").textContent = text;
  element("fastq-collection-status").classList.toggle("upload-error", failed);
}

async function completeFastqCollection() {
  if (!state.resourcesEnabled || state.upload || state.fastqCompletion && state.fastqCompletion.pending) return;
  if (!state.fastqCompletion) {
    state.fastqCompletion = { pending: false, body: Object.freeze({ collection_id: newTurnId(),
      label: element("fastq-collection-label").value, member_ids: Object.freeze(selectedFastqMembers()) }) };
  }
  const completion = state.fastqCompletion;
  completion.pending = true;
  fastqCollectionStatus("Checking declared members and completing the library…");
  updateControls();
  try {
    const collection = await api("/uploads/fastq-collections", "POST", completion.body);
    if (state.fastqCompletion !== completion) return;
    state.resources = [...state.resources.filter((choice) => choice.resource_id !== collection.resource_id), collection];
    state.fastqCompletion = null;
    const selected = renderResources(collection.resource_id);
    fastqCollectionStatus(selected
      ? `${collection.label} · library registered. Describe the analysis in your message. Fragment production requires qualified context.`
      : `${collection.label} · library registered, not selected. Remove the current selected inputs before choosing this library.`);
    if (!selected) uploadStatus(`${collection.label} · library registered, not selected. Remove the current selected inputs before choosing this library.`);
  } catch (error) {
    if (state.fastqCompletion !== completion) return;
    completion.pending = false;
    fastqCollectionStatus(`${error.code || "COLLECTION_FAILED"}: ${error.message}`, true);
  }
  updateControls();
}

function transferUpload(upload) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    upload.request = request;
    let query = `?filename=${encodeURIComponent(upload.file.name)}&input_type=${encodeURIComponent(upload.inputType)}`;
    if (upload.index) query += `&index_filename=${encodeURIComponent(upload.index.name)}&source_size=${upload.file.size}`;
    if (upload.fastq) {
      for (const [key, value] of Object.entries(upload.fastq)) query += `&${key}=${encodeURIComponent(value)}`;
    }
    const uploadBase = "/api/v1" + (upload.inputType === "attachment" ? sessionPath(upload.referenceQuestion.session_id) : "");
    request.open("PUT", `${uploadBase}/uploads/${encodeURIComponent(upload.uploadId)}${query}`);
    request.setRequestHeader("Content-Type", "application/octet-stream");
    request.responseType = "json";
    request.upload.addEventListener("progress", (event) => {
      if (state.upload !== upload || !event.lengthComputable || event.total <= 0) return;
      const percent = Math.min(100, Math.round(event.loaded * 100 / event.total));
      element("upload-progress").value = percent;
      uploadStatus(percent === 100 ? "Transfer complete. Waiting for registration…" : `Uploading ${upload.file.name} · ${percent}%`);
    });
    request.onload = () => {
      const data = request.response;
      if (request.status < 200 || request.status >= 300) {
        const error = data && data.error;
        reject(new ApiError(error && error.code || "UPLOAD_FAILED", error && error.message || "The file could not be registered.", request.status));
      } else if (!data || typeof data.resource_id !== "string" || typeof data.label !== "string" || data.input_type !== upload.inputType || data.status !== "registered") {
        reject(new ApiError("RESPONSE_UNAVAILABLE", "The upload response could not be read. Retry the same file to recover its registration."));
      } else {
        resolve(data);
      }
    };
    const interrupted = () => reject(new ApiError("UPLOAD_INTERRUPTED", "The upload was interrupted. Retry the same file to recover its registration."));
    request.onerror = interrupted;
    request.onabort = interrupted;
    request.ontimeout = interrupted;
    request.send(upload.index ? new Blob([upload.file, upload.index]) : upload.file);
  });
}

async function uploadSelectedFile() {
  const upload = state.upload;
  if (!state.resourcesEnabled || !upload || upload.status === "uploading") return;
  upload.status = "uploading";
  element("upload-progress").hidden = false;
  element("upload-progress").value = 0;
  uploadStatus(`Uploading ${upload.file.name}…`);
  updateControls();
  try {
    const sessionId = state.session && state.session.session_id;
    let referencePending = null;
    if (upload.referenceQuestion) {
      const turn = upload.referenceQuestion;
      if (sessionId !== turn.session_id) throw new Error("Reopen the pending reference request.");
      referencePending = (await api(`${sessionPath(sessionId)}/reference-prerequisite`)).pending;
      if (!referencePending || referencePending.origin_turn_id !== turn.preparation_question.reference_upload
          || referencePending.expected_generation !== turn.base_generation) {
        throw new Error("The pending reference request changed. Reopen its question.");
      }
    }
    const resource = await transferUpload(upload);
    if (upload.referenceQuestion) {
      uploadStatus("Reference uploaded. Verifying the selected scientific resource…");
      const installed = await api(`${sessionPath(sessionId)}/reference-prerequisite`, "POST", {
        resource_id: resource.resource_id, expected_generation: referencePending.expected_generation,
        origin_turn_id: referencePending.origin_turn_id, ...(referencePending.needs_taxonomy_id && element("reference-taxon").value ? {taxonomy_id: Number(element("reference-taxon").value)} : {}) });
      if (state.upload !== upload) return;
      state.upload = null;
      element("chat-files").value = "";
      element("upload-index").value = "";
      element("upload-progress").hidden = true;
      element("attachment-dialog").close();
      recheckPreparation(upload.referenceQuestion, installed.binding);
      updateControls();
      return;
    }
    if (state.upload !== upload) return;
    if (resource.input_type === "fastq") {
      state.fastqMembers = [...state.fastqMembers.filter((choice) => choice.resource_id !== resource.resource_id), resource];
      state.fastqCompletion = null;
      renderFastqMembers(resource.resource_id);
    } else {
      state.resources = [...state.resources.filter((choice) => choice.resource_id !== resource.resource_id), resource];
    }
    state.upload = null;
    element("chat-files").value = "";
    element("upload-index").value = "";
    element("upload-progress").hidden = true;
    if (resource.input_type === "fastq") {
      renderResources();
      uploadStatus(`${resource.label} · member registered. Upload the remaining declared roles, then complete the FASTQ library.`, false, true);
    } else {
      const selected = renderResources(resource.resource_id);
      uploadStatus(selected
        ? `${resource.label} · registered. Describe what you want Agent to do, then send your message.`
        : `${resource.label} · registered, not selected. Remove the current selected inputs before choosing this file.`, false, true);
    }
  } catch (error) {
    if (state.upload !== upload) return;
    upload.status = "failed";
    element("upload-progress").hidden = true;
    uploadStatus(`${error.code || "UPLOAD_FAILED"}: ${error.message}`, true);
  }
  updateControls();
}

function prepareDeclaredUpload(file, inputType) {
  clearPendingUpload(true);
  if (!file) return;
  // Selection creates a new transfer identity; Retry keeps this same File and ID.
  state.upload = { uploadId: newTurnId(), file, inputType, index: null, status: "selected", request: null,
    fastq: inputType === "fastq" ? fastqAttribution() : null, referenceQuestion: state.referenceQuestion };
  if (state.selectedResourceIds.length && state.upload.inputType !== "h5ad") {
    state.selectedResourceIds = selectedResourceIds();
  }
  if (state.upload.inputType !== "fasta") {
    element("resource-choice").value = "";
    if (!selectedCompanion()) element("input-choice").value = "";
  }
  saveResourceSelection();
  saveConveniences();
  inputContext();
  uploadStatus(`${file.name} · selected. Upload this file before sending your request.`);
  updateControls();
}

element("upload-type").addEventListener("change", () => {
  clearPendingUpload();
  renderUploadType();
});
element("advanced-uploads").addEventListener("toggle", renderUploadType);
for (const id of ["fastq-library", "fastq-layout", "fastq-role", "fastq-lane", "fastq-chunk", "fastq-compression"]) {
  element(id).addEventListener("change", () => {
    if (!state.upload || state.upload.inputType !== "fastq" || state.upload.status === "uploading") return;
    state.upload = { ...state.upload, uploadId: newTurnId(), fastq: fastqAttribution(), status: "selected", request: null };
    updateControls();
  });
}
element("fastq-members").addEventListener("change", () => { state.fastqCompletion = null; });
element("fastq-collection-label").addEventListener("input", () => { state.fastqCompletion = null; });
element("complete-fastq-collection").addEventListener("click", completeFastqCollection);
function changePairedIndex(index) {
  const upload = state.upload;
  if (!upload || !(["external_fragments", "fasta"].includes(upload.inputType)) || upload.status === "uploading") return;
  // Changing the explicit pair creates a new unit identity. Retry keeps it exact.
  state.upload = { ...upload, uploadId: newTurnId(), index, status: "selected", request: null };
  uploadStatus(`${upload.file.name}${index ? ` + ${index.name}` : ""} · selected. Upload this source before sending your request.`);
  updateControls();
}
element("upload-index").addEventListener("change", () => changePairedIndex(element("upload-index").files[0] || null));
element("clear-upload-index").addEventListener("click", () => {
  element("upload-index").value = "";
  changePairedIndex(null);
});
element("upload-file-button").addEventListener("click", uploadSelectedFile);
element("clear-upload").addEventListener("click", () => clearPendingUpload());
element("resource-choice").addEventListener("change", () => {
  if (state.upload) clearPendingUpload();
  if (element("resource-choice").value && !selectedCompanion()
      && (selectedResourceIds().length === 1 || state.inputSets.some((choice) =>
        choice.input_set_id === element("input-choice").value && (choice.h5ad_companion === true
          || choice.fragments_companion === true || choice.bam_companion === true || choice.fastq_companion === true)))) {
    element("input-choice").value = "";
  }
  renderSelectedResources();
  saveResourceSelection();
  saveConveniences();
  inputContext();
  updateControls();
});
element("add-scientific-input").addEventListener("click", () => {
  const current = element("resource-choice").value;
  if (!current || !canAddScientificInput()) return;
  state.selectedResourceIds = selectedResourceIds();
  element("resource-choice").value = "";
  renderResources();
});

element("new-session").addEventListener("click", () => createSession());
element("recent-sessions").addEventListener("change", (event) => {
  if (event.target.value) openSession(event.target.value, "", null, true);
});
element("clear-recent-sessions").addEventListener("click", () => {
  writeRecentSessions([]);
  renderRecentSessions();
});
window.addEventListener("storage", (event) => {
  if (event.key === RECENT_SESSIONS_KEY || event.key === null) renderRecentSessions();
});
element("history-notice").addEventListener("click", async () => {
  if (!state.session || !state.session.turns.length) return;
  const button = element("history-notice"), sessionId = state.session.session_id, epoch = state.epoch;
  button.disabled = true;
  try {
    const first = state.session.turns[0].turn_id;
    const page = await api(`${sessionPath(sessionId)}?before_turn_id=${encodeURIComponent(first)}`);
    if (epoch !== state.epoch) return;
    const existing = new Set(state.session.turns.map((turn) => turn.turn_id));
    state.session = {...state.session, turns: [...page.turns.filter((turn) => !existing.has(turn.turn_id)), ...state.session.turns],
      history_truncated: page.history_truncated};
    button.hidden = !page.history_truncated;
    renderHistory();
  } catch (error) { showError(error); }
  finally { button.disabled = false; }
});

async function createSession() {
  const epoch = ++state.epoch;
  state.scientificFiles.clear();
  stopPolling();
  state.opening = true;
  state.submission = null;
  state.activeTurn = null;
  element("retry-turn").hidden = true;
  renderExecution();
  showError(null);
  try {
    const view = await api("/sessions", "POST", {});
    if (epoch !== state.epoch) return;
    element("utterance").value = "";
    closeParameters();
    state.selectedResourceIds = [];
    element("resource-choice").value = "";
    element("input-choice").value = "";
    saveResourceSelection(); renderSelectedResources();
    displaySession(view);
    saveConveniences();
    element("utterance").focus();
  } catch (error) {
    if (epoch === state.epoch) showError(error);
  } finally {
    if (epoch === state.epoch) { state.opening = false; updateControls(); }
  }
}

element("reopen-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const id = element("session-input").value.trim();
  if (id) openSession(id, "", null, true);
});


function selectOptions(select, rows) {
  select.replaceChildren(...rows.map(([value, label]) => {
    const option = document.createElement("option"); option.value = value; option.textContent = label; return option;
  }));
}

function closeParameters() {
  element("parameter-dialog").close();
  state.parameterEditor = null;
  element("parameter-steps").replaceChildren();
}

async function continueFromResult(revisionId) {
  const sessionId = state.session.session_id;
  element("request-result-choices").querySelectorAll("input").forEach((input) => { input.checked = false; });
  state.requestOptionsKey = null;
  if (state.session.active_revision_id !== revisionId) {
    const view = await api(`${sessionPath(sessionId)}/activate`, "POST", {
      turn_id: newTurnId(), revision_id: revisionId, expected_generation: state.session.generation,
    });
    if (state.session?.session_id !== sessionId) return false;
    displaySession(view, revisionId);
  } else {
    displaySession(state.session, revisionId);
  }
  element("utterance").value = "";
  saveConveniences();
  inputContext();
  showWorkspacePanel("conversation");
  element("utterance").focus();
  return true;
}

async function openResultParameters(revisionId) {
  const sessionId = state.session.session_id;
  const view = await api(`${sessionPath(sessionId)}/revisions/${encodeURIComponent(revisionId)}/parameters`);
  if (state.session?.session_id !== sessionId) return;
  showParameters({sessionId, revisionId, generation: view.generation, steps: view.steps, language: state.session.language});
}

async function requestedParameterStep(option, sessionId) {
  const view = await api(`/parameters?tool=${encodeURIComponent(option.tool)}` +
    (option.native_function ? `&function=${encodeURIComponent(option.native_function)}` : ""));
  const recorded = option.previous_revision_id && !option.source
    ? await api(`${sessionPath(sessionId)}/revisions/${encodeURIComponent(option.previous_revision_id)}/parameters`)
    : null;
  const tool = view.tools[0];
  const specs = option.argument === "kwargs"
    ? (tool.kwargs || []).filter((p) => !option.member || p.argument === option.member).map((p) => ({...p, kwarg: true}))
    : tool.parameters.filter((p) => p.argument === option.argument);
  if (!specs.length) throw new Error(preparationText(state.session?.language, "Specify the value and the operation it applies to."));
  return {step_id: option.step_id, tool: option.tool, native_function: option.native_function, functions: tool.functions,
    ...(option.requirement_id ? {} : {port: option.port, source: option.source}),
    parameters: specs.map((spec) => {
      let previous = spec.kwarg && !option.member ? option.previous_value?.[spec.argument] : option.previous_value;
      const matches = (recorded?.steps || []).filter((step) => step.tool === option.tool &&
        step.native_function === option.native_function).flatMap((step) => step.parameters.filter((p) =>
          p.argument === spec.argument && Boolean(p.kwarg) === Boolean(spec.kwarg) && p.recorded));
      if (previous === undefined && matches.length === 1) previous = matches[0].value;
      return {...spec, ...(previous !== undefined ? {previous_value: previous} : {})};
    })};
}

function clusterRefinementControl(turn) {
  const review = turn.response.cluster_refinement;
  const wording = (text) => preparationText(turn.language, text);
  const form = document.createElement("form");
  form.className = "cluster-refinement";
  const proposal = Object.entries(review.mapping);
  const sources = proposal.map(([source]) => source);
  const isCurrent = () => state.session?.generation === review.generation
    && state.session.active_revision_id === review.base_revision_id
    && state.session.turns.at(-1)?.turn_id === turn.turn_id;
  const live = isCurrent();
  const key = JSON.stringify([state.session.session_id, turn.turn_id, review.handle]);
  const createDraft = () => {
    const groups = new Map();
    for (const [source, name] of proposal) {
      if (!groups.has(name)) groups.set(name, []);
      groups.get(name).push(source);
    }
    const changed = Array.from(groups, ([name, members]) => ({name, members}))
      .filter(({name, members}) => members.length > 1 || members[0] !== name);
    return {key, nextId: changed.length, groups: changed.map((group, id) => ({...group, id}))};
  };
  if (live && state.clusterRefinementDraft?.key !== key) state.clusterRefinementDraft = createDraft();
  let draft = live ? state.clusterRefinementDraft : createDraft();

  const node = (tag, className, text) => {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text !== undefined) item.textContent = text;
    return item;
  };
  const button = (label, action, attributes = {}) => {
    const item = node("button", "secondary small", wording(label));
    item.type = "button";
    Object.assign(item.dataset, attributes);
    item.addEventListener("click", action);
    return item;
  };
  const rationale = ({reason, evidence}) => [
    node("p", "cluster-rationale", reason),
    parameterDetails(wording("Cited observations"), () => evidence.map((pair) => {
      const observations = [
        [wording("Centroid cosine"), pair.centroid_cosine?.toFixed(4) ?? "—"],
        [wording("Normalized graph weight"), pair.normalized_graph_weight.toPrecision(3)],
        [wording("UMAP centroid distance"), pair.umap_centroid_distance.toFixed(2)],
      ];
      return node("p", "cluster-observation", `${pair.id} (${pair.groups.join(", ")}) · ${observations.map((row) => row.join(" ")).join(" · ")}`);
    })),
  ];
  const preview = node("p", "cluster-refinement-preview");
  preview.setAttribute("aria-live", "polite");
  const validation = node("p", "cluster-refinement-validation", wording("Give each group a distinct name and at least one cluster."));
  validation.setAttribute("aria-live", "polite");
  const cards = node("div", "cluster-group-cards");
  const independent = node("div", "cluster-independent");
  const originalRationale = node("div", "cluster-original-rationale");
  form.append(preview, validation, cards, independent, originalRationale);
  const actions = node("div", "cluster-refinement-actions");
  const addGroup = button("New group", () => {
    const names = new Set([...sources, ...draft.groups.map((group) => group.name)]);
    let ordinal = 1;
    while (names.has(`${wording("Group")} ${ordinal}`)) ordinal++;
    const group = {id: draft.nextId++, name: `${wording("Group")} ${ordinal}`, members: []};
    draft.groups.push(group);
    renderGroups(`cluster-name:${group.id}`);
  }, {actionKey: "cluster-create"});
  const restore = button("Restore Agent proposal", () => {
    draft = state.clusterRefinementDraft = createDraft();
    renderGroups("cluster-restore");
  }, {actionKey: "cluster-restore"});
  restore.classList.add("cluster-refinement-restore");
  const accept = node("button", "secondary cluster-refinement-accept");
  accept.type = "submit";
  const skip = button("Keep current grouping", () => submit("skip"), {actionKey: "cluster-skip"});
  skip.classList.add("cluster-refinement-skip");
  if (live) {
    actions.append(addGroup, restore, accept, skip);
    form.append(actions);
  }
  if (review.evidence) {
    const link = node("a", "cluster-evidence-link", wording("Download reviewed evidence"));
    link.href = "#";
    link.download = "reviewed-cluster-evidence.json";
    link.addEventListener("click", () => {
      const url = URL.createObjectURL(new Blob([JSON.stringify(review.evidence, null, 2)], {type: "application/json"}));
      link.href = url;
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    });
    form.append(link);
  }

  const assignments = () => new Map(draft.groups.flatMap((group) => group.members.map((source) => [source, group])));
  const mapping = () => {
    const assigned = assignments();
    return Object.fromEntries(sources.map((source) => [source, assigned.get(source)?.name.trim() ?? source]));
  };
  const isEdited = (values) => proposal.some(([source, target]) => values[source] !== target);
  const chip = (source) => node("span", "cluster-chip", source);
  const groupSelects = new Map();
  const update = () => {
    const assigned = assignments();
    const values = mapping();
    const names = new Set(Object.values(values));
    const valid = draft.groups.every(({name, members}) => name.trim() && members.length)
      && names.size === draft.groups.length + sources.length - assigned.size;
    const modified = isEdited(values);
    preview.textContent = `${wording("Groups")} ${sources.length} → ${valid ? names.size : "—"} · ${wording(modified ? "Researcher edits" : "Agent proposal")} · ${review.grouping_field}`;
    accept.textContent = wording(modified ? "Confirm edited grouping" : "Accept Agent proposal");
    validation.hidden = valid;
    accept.disabled = !live || !valid || state.posting;
    skip.disabled = !live || state.posting;
    restore.disabled = !live || (!modified && valid) || state.posting;
    addGroup.disabled = !live || draft.groups.some((group) => !group.members.length) || state.posting;
    for (const [group, {name, removeGroup, select, add}] of groupSelects) {
      const label = group.name.trim() || wording("New group");
      name.setAttribute("aria-label", `${wording("Final group name")} · ${label}`);
      removeGroup.setAttribute("aria-label", `${wording("Remove group")} · ${label}`);
      select.setAttribute("aria-label", `${wording("Choose a cluster to add or move")} · ${label}`);
      const selected = select.value;
      selectOptions(select, [["", wording("Choose a cluster")], ...sources
        .filter((source) => assigned.get(source) !== group)
        .map((source) => {
          const other = assigned.get(source);
          return [source, other ? `${source} · ${other.name.trim() || wording("New group")}` : source];
        })]);
      if (Array.from(select.options).some((item) => item.value === selected)) select.value = selected;
      add.disabled = !select.value;
    }
    return valid;
  };
  const removeEmpty = () => { draft.groups = draft.groups.filter((group) => group.members.length); };
  function renderGroups(focusKey) {
    groupSelects.clear();
    cards.replaceChildren();
    const attached = new Set();
    for (const group of draft.groups) {
      const card = node("section", "cluster-group-card");
      card.dataset.clusterGroup = group.id;
      const header = node("div", "cluster-group-heading");
      if (live) {
        const name = node("input", "cluster-group-name");
        name.type = "text";
        name.maxLength = 80;
        name.value = group.name;
        name.dataset.actionKey = `cluster-name:${group.id}`;
        name.addEventListener("input", () => { group.name = name.value; update(); });
        name.addEventListener("keydown", (event) => {
          if (event.key === "Enter" && !event.isComposing) event.preventDefault();
        });
        const removeGroup = button("Remove group", () => {
          draft.groups = draft.groups.filter((other) => other !== group);
          renderGroups("cluster-create");
        });
        header.append(name, removeGroup);
        const select = node("select", "cluster-member-select");
        select.dataset.actionKey = `cluster-select:${group.id}`;
        const add = button("Add or move", () => {
          if (!select.value) return;
          const source = select.value;
          const previous = assignments().get(source);
          if (previous) previous.members = previous.members.filter((member) => member !== source);
          group.members.push(source);
          removeEmpty();
          renderGroups(select.dataset.actionKey);
        }, {clusterAdd: group.id});
        select.addEventListener("change", () => { add.disabled = !select.value; });
        const picker = node("div", "cluster-membership-controls");
        picker.append(select, add);
        groupSelects.set(group, {name, removeGroup, select, add, picker});
      } else {
        header.append(node("strong", null, group.name));
      }
      const members = node("div", "cluster-chip-list");
      for (const source of group.members) {
        const item = chip(source);
        if (live) {
          const remove = button("Remove cluster", () => {
            group.members = group.members.filter((member) => member !== source);
            if (!group.members.length) draft.groups = draft.groups.filter((other) => other !== group);
            renderGroups(group.members.length ? `cluster-select:${group.id}` : "cluster-create");
          }, {clusterRemove: source});
          remove.textContent = "×";
          remove.setAttribute("aria-label", `${wording("Remove cluster")} ${source}`);
          item.append(remove);
        }
        members.append(item);
      }
      card.append(header, members);
      if (live) card.append(groupSelects.get(group).picker);
      const matching = review.reasons.find((reason) => reason.groups.length === group.members.length
        && reason.groups.every((member) => group.members.includes(member)));
      if (matching) {
        attached.add(matching);
        const details = node("div", "cluster-rationale-block");
        details.append(node("strong", null, wording("Agent rationale")), ...rationale(matching));
        card.append(details);
      } else if (group.members.length) {
        card.append(node("p", "cluster-rationale", wording("Researcher-edited membership")));
      }
      cards.append(card);
    }
    const unassigned = sources.filter((source) => !assignments().has(source));
    const chips = node("div", "cluster-chip-list");
    chips.append(...unassigned.map(chip));
    independent.replaceChildren(node("strong", null, wording("Independent clusters")),
      unassigned.length ? chips : node("p", "cluster-rationale", wording("None")));
    originalRationale.replaceChildren();
    const archived = review.reasons.filter((reason) => !attached.has(reason));
    if (archived.length) {
      originalRationale.append(parameterDetails(wording("Original Agent rationale"), () => archived.map((reason) => {
        const entry = node("div", "cluster-rationale-block");
        entry.append(node("strong", null, `${reason.groups.join(" + ")} → ${reason.name}`), ...rationale(reason));
        return entry;
      })));
    }
    update();
    if (focusKey) Array.from(form.querySelectorAll("[data-action-key]"))
      .find((item) => item.dataset.actionKey === focusKey)?.focus({preventScroll: true});
  }
  function submit(action) {
    if (!live || state.posting || !isCurrent()) return;
    if (action === "accept" && !update()) return;
    const body = {turn_id: newTurnId(), expected_generation: review.generation, utterance: "",
      profile_id: element("model-choice").value,
      clarification_choice: {question_turn_id: turn.turn_id, handle: review.handle + "." + action}};
    const values = mapping();
    if (action === "accept" && isEdited(values)) body.parameter_overrides = [{
      tool: "merge_clusters", step_id: "refine_clusters", argument: "mapping", value: values}];
    startSubmission(body);
  }
  form.addEventListener("submit", (event) => { event.preventDefault(); submit("accept"); });
  renderGroups();
  return form;
}

function selectionCaption(option) {
  const caption = document.createElement("span");
  caption.className = "selection-caption";
  if (!option.name) {
    caption.textContent = option.label;
    return caption;
  }
  const name = document.createElement("strong");
  name.textContent = option.name;
  caption.append(name);
  if (option.detail) {
    const detail = document.createElement("span");
    detail.className = "muted small";
    detail.textContent = option.detail;
    caption.append(detail);
  }
  if (option.count) {
    const count = document.createElement("span");
    count.className = "selection-count small";
    count.textContent = option.count;
    caption.append(count);
  }
  return caption;
}

function pendingSelection(form, wording, submit) {
  const list = document.createElement("ul"), finish = document.createElement("button");
  const selected = new Map();
  finish.type = "submit";
  finish.className = "secondary";
  finish.textContent = wording("Finish");
  function update() {
    list.replaceChildren();
    for (const [key, item] of selected) {
      const row = document.createElement("li"), remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = wording("Remove");
      remove.addEventListener("click", () => { selected.delete(key); update(); });
      row.append(document.createTextNode(item.label + " "), remove);
      list.append(row);
    }
    finish.disabled = !selected.size;
  }
  form.addEventListener("submit", event => {
    event.preventDefault();
    if (selected.size) submit(Array.from(selected.values(), item => item.value));
  });
  update();
  return {list, finish,
    add(key, value, label) { selected.set(key, {value, label}); update(); },
    relabel(key, label) {
      if (selected.has(key)) { selected.get(key).label = label; update(); }
    }};
}

function buildSelection(form, spec, wording, submit) {
  const pending = pendingSelection(form, wording, submit);
  const controls = spec.fields.map(field => {
    const label = document.createElement("label"), input = document.createElement("select");
    label.append(document.createTextNode(wording(field.label)), input);
    form.append(label);
    return {label, input, field};
  });
  const add = document.createElement("button");
  add.type = "button"; add.textContent = wording("Add");
  let match;
  function refresh() {
    let candidates = spec.items;
    let complete = true;
    const picked = {};
    for (const {label, input, field} of controls) {
      label.hidden = Object.entries(field.when || {}).some(([key, value]) => picked[key] !== value);
      input.disabled = label.hidden;
      if (label.hidden) continue;
      const values = [...new Set(candidates.map(item => item[field.key]).filter(value => value != null))];
      const previous = input.value;
      selectOptions(input, [["", wording("Choose value")], ...values.map(value => [value, wording(field.labels?.[value] || value)])]);
      input.value = values.includes(previous) ? previous : "";
      picked[field.key] = input.value;
      complete &&= Boolean(input.value);
      candidates = input.value ? candidates.filter(item => item[field.key] === input.value) : [];
    }
    match = complete && candidates.length === 1 ? candidates[0] : null;
    add.disabled = !match;
  }
  controls.forEach(({input}) => input.addEventListener("change", refresh));
  add.addEventListener("click", () => {
    if (match) pending.add(match.value, match.value, [match.label, match.detail].filter(Boolean).join(" · "));
  });
  form.append(add, pending.list, pending.finish);
  refresh();
}

function indexedSelection(form, spec, wording, submit, endpoint) {
  const pending = pendingSelection(form, wording, submit);
  const input = document.createElement("input"), search = document.createElement("button");
  const more = document.createElement("button"), results = document.createElement("div");
  const note = document.createElement("p");
  note.textContent = spec.label;
  input.type = "search"; input.placeholder = wording("Search traits"); input.maxLength = 200;
  input.setAttribute("aria-label", wording("Search traits")); input.value = spec.initial_query;
  search.type = more.type = "button";
  search.textContent = wording("Search"); more.textContent = wording("Load more");
  more.hidden = true;
  let generation = 0, next = null, currentQuery = "";
  const scopeName = value => wording(value === "exact" ? "Exact" : "Include descendants");
  const countText = item => `${item.locus_count.toLocaleString()} ${wording("Mapped loci")} · ${item.association_count.toLocaleString()} ${wording("Associations")} · ${item.study_count.toLocaleString()} ${wording("Studies")}`;
  const fetchCounts = (id, scope) => api(`${endpoint}&identity=${encodeURIComponent(id)}&scope=${scope}`);
  (spec.selected || []).forEach(async item => {
    const key = `${item.id}/${item.scope}`, label = `${item.id} · ${scopeName(item.scope)}`;
    pending.add(key, item, label);
    try { pending.relabel(key, `${label} · ${countText(await fetchCounts(item.id, item.scope))}`); }
    catch { return; }
  });
  async function load(reset) {
    const sequence = ++generation;
    if (reset) { currentQuery = input.value; next = 0; results.replaceChildren(); }
    if (next === null) return;
    more.disabled = true;
    try {
      const data = await api(`${endpoint}&query=${encodeURIComponent(currentQuery)}&offset=${next}`);
      if (sequence !== generation) return;
      next = data.next_offset;
      more.hidden = next === null;
      if (reset && !data.items.length) results.textContent = wording("No matching traits");
      for (const item of data.items) {
        const row = document.createElement("div"), scope = document.createElement("select");
        const add = document.createElement("button"), caption = document.createElement("span");
        const label = `${item.label} [${item.id}]`;
        selectOptions(scope, [["exact", scopeName("exact")], ["descendants", scopeName("descendants")]]);
        scope.setAttribute("aria-label", label); scope.value = spec.default_scope;
        add.type = "button"; add.textContent = wording("Add");
        let revision = 0, counts = "";
        async function refreshCounts() {
          const requested = ++revision, selectedScope = scope.value;
          caption.textContent = "";
          add.disabled = true;
          try {
            const measured = selectedScope === "exact" && spec.association_p_max == null
              ? item : await fetchCounts(item.id, selectedScope);
            if (requested !== revision) return;
            counts = countText(measured);
            caption.textContent = `${counts} `;
            add.disabled = false;
          } catch (error) {
            if (requested === revision) caption.textContent = String(error.message || error);
          }
        }
        scope.addEventListener("change", refreshCounts);
        add.addEventListener("click", () => pending.add(`${item.id}/${scope.value}`,
          {id: item.id, scope: scope.value}, `${label} · ${scopeName(scope.value)} · ${counts}`));
        row.append(document.createTextNode(`${label} · `), caption, scope, add);
        results.append(row);
        refreshCounts();
      }
    } catch (error) {
      if (sequence === generation) results.textContent = String(error.message || error);
    } finally {
      if (sequence === generation) more.disabled = false;
    }
  }
  search.addEventListener("click", () => load(true));
  input.addEventListener("keydown", event => {
    if (event.key === "Enter") { event.preventDefault(); load(true); }
  });
  more.addEventListener("click", () => load(false));
  form.append(note, input, search, results, more, pending.list, pending.finish);
  load(true);
}

function requestedParameterControl(option, questionTurnId, caption, language) {
  const wording = (text) => preparationText(language, text);
  const form = document.createElement("form");
  form.className = "requested-parameter";
  const sessionId = state.session.session_id, generation = state.session.generation;
  const question = {question_turn_id: questionTurnId, handle: option.handle};
  const name = caption || readableLabel(option.member || option.argument);
  const submit = value => {
    if (state.posting || state.session?.session_id !== sessionId || state.session.generation !== generation) return;
    startSubmission({turn_id: newTurnId(), expected_generation: generation, utterance: "",
      profile_id: element("model-choice").value, clarification_choice: question,
      parameter_overrides: [{tool: option.tool, step_id: option.step_id, argument: option.argument, value}]});
  };
  if (option.selection_builder) {
    buildSelection(form, option.selection_builder, wording, submit);
    return form;
  }
  if (option.indexed_selection) {
    indexedSelection(form, option.indexed_selection, wording, value => submit(option.member ? {[option.member]: value} : value),
      `/sessions/${encodeURIComponent(sessionId)}/turns/${encodeURIComponent(questionTurnId)}/indexed-options?handle=${encodeURIComponent(option.handle)}`);
    return form;
  }
  if (option.selection_mapping) {
    form.classList.add("selection-mapping");
    const inputs = option.selection_mapping.map(row => {
      const label = document.createElement("label");
      const input = document.createElement("select");
      label.className = "selection-mapping-row";
      input.required = true;
      selectOptions(input, [["", wording("Choose value")], ...row.choices.map(choice => [choice.value, wording(choice.label)])]);
      input.value = row.value || "";
      label.append(selectionCaption(row), input); form.append(label);
      return [row.key, input];
    });
    const apply = document.createElement("button");
    apply.type = "submit"; apply.className = "secondary"; apply.textContent = wording("Apply and continue");
    form.append(apply);
    form.addEventListener("submit", event => {
      event.preventDefault();
      submit(Object.fromEntries(inputs.map(([key, input]) => [key, input.value])));
    });
    return form;
  }
  if (option.multiple_selection) {
    form.classList.add("selection-list");
    const all = option.offer_select_all ? document.createElement("input") : null;
    if (all) {
      all.type = "checkbox";
      const label = document.createElement("label");
      label.className = "selection-row selection-all";
      label.append(all, document.createTextNode(wording("Select all"))); form.append(label);
    }
    const boxes = option.multiple_selection.map(choice => {
      const box = document.createElement("input");
      box.type = "checkbox"; box.value = choice.value; box.checked = option.select_all;
      const item = document.createElement("label");
      item.className = "selection-row";
      item.append(box, selectionCaption(choice)); form.append(item);
      return box;
    });
    const apply = document.createElement("button");
    apply.className = "secondary"; apply.type = "submit"; apply.textContent = wording("Apply and continue");
    const update = (event) => {
      if (all && event?.target === all) boxes.forEach(box => { box.checked = all.checked; });
      const checked = boxes.filter(box => box.checked).length;
      if (all) {
        all.checked = checked === boxes.length;
        all.indeterminate = checked > 0 && checked < boxes.length;
      }
      apply.disabled = state.posting || checked === 0;
    };
    form.addEventListener("change", update); form.append(apply); update();
    form.addEventListener("submit", event => {
      event.preventDefault();
      if (apply.disabled || state.session?.session_id !== sessionId || state.session.generation !== generation) return;
      const value = boxes.filter(box => box.checked).map(box => box.value);
      if (value.length) submit(value);
    });
    return form;
  }
  requestedParameterStep(option, sessionId).then((step) => {
    if (!form.isConnected || state.session?.session_id !== sessionId || state.session.generation !== generation) return;
    const [spec] = step.parameters;
    const types = (spec.types || []).filter((t) => t !== "NoneType");
    const type = spec.choices?.length ? "choice" : !types.length ? null
      : types.every((t) => ["int", "float"].includes(t)) ? types.includes("float") ? "number" : "integer"
      : types.length === 1 ? {str: "string", bool: "boolean"}[types[0]] : null;
    const apply = document.createElement("button");
    apply.className = "secondary";
    apply.dataset.actionKey = `clarification-choice:${option.handle}`;
    if (!type || step.parameters.length !== 1 || step.functions?.length && !step.native_function) {
      apply.type = "button"; apply.textContent = language === "zh" ? `设置${name}` : `Set ${name}`;
      apply.addEventListener("click", () => showParameters({sessionId, generation, question, language, steps: [step]}));
      form.append(apply);
      updateControls();
      return;
    }
    apply.type = "submit"; apply.textContent = wording("Apply and continue");
    const label = document.createElement("label");
    label.textContent = readableLabel(name);
    const input = document.createElement(type === "choice" || type === "boolean" ? "select" : "input");
    input.required = true;
    if (type === "choice") selectOptions(input, [["", wording("Choose value")], ...spec.choices.map((v, i) => [String(i), String(v)])]);
    else if (type === "boolean") selectOptions(input, [["", wording("Choose value")], ["true", wording("Yes")], ["false", wording("No")]]);
    else {
      input.type = type === "string" ? "text" : "number";
      input.step = type === "integer" ? "1" : "any";
      if (spec.minimum !== undefined) input.min = spec.minimum;
      if (spec.previous_value !== undefined && spec.previous_value !== null &&
          (spec.minimum === undefined || Number.isFinite(spec.previous_value) && spec.previous_value >= spec.minimum)) {
        input.value = spec.previous_value;
      }
    }
    const error = document.createElement("p");
    error.className = "upload-error small"; error.setAttribute("role", "alert"); error.hidden = true;
    label.append(input);
    form.append(label, apply, error);
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      if (element("submit-turn").disabled || state.session?.session_id !== sessionId || state.session.generation !== generation) return;
      try {
        const value = parameterValue({input, typeInput: {value: type}, spec});
        const override = {tool: step.tool, argument: option.argument, value: spec.kwarg ? {[spec.argument]: value} : value};
        if (step.step_id) override.step_id = step.step_id;
        if (step.native_function) override.native_function = step.native_function;
        if (step.port) { override.port = step.port; override.source = step.source; }
        startSubmission({turn_id: newTurnId(), expected_generation: generation, utterance: "",
          profile_id: element("model-choice").value, clarification_choice: question, parameter_overrides: [override]});
      } catch (failure) {
        error.textContent = language === "zh" ? `请输入有效的${name}。` : failure.message;
        error.hidden = false;
      }
    });
    updateControls();
  }).catch(() => {
    form.textContent = wording("You can supply this value in your reply.");
  });
  return form;
}

function parameterDetails(label, build) {
  const details = document.createElement("details"), summary = document.createElement("summary");
  summary.textContent = label;
  details.append(summary);
  details.addEventListener("toggle", () => {
    if (details.open && details.childElementCount === 1) details.append(...build());
  });
  return details;
}

function showParameters(editor) {
  editor.rows = [];
  state.parameterEditor = editor;
  const wording = (text) => preparationText(editor.language, text);
  element("parameter-heading").textContent = wording(editor.revisionId ? "Adjust parameters" : "Supply requested parameter");
  const selected = editor.revisionId?.slice(0, 12);
  element("parameter-context").textContent = editor.revisionId
    ? (editor.language === "zh" ? `所选分析 ${selected} · 提交修改项，支持复用的步骤将沿用原结果。`
      : `Selected analysis ${selected} · Only changes are submitted. Unchanged steps are reused where supported.`)
    : wording("Supply the requested value to continue your pending request.");
  element("cancel-parameters").textContent = wording("Cancel");
  element("run-parameters").textContent = wording(editor.revisionId ? "Run with changes" : "Apply and continue");
  element("parameter-error").textContent = "";
  const renderStep = (step, heading = null) => {
    const section = document.createElement("section");
    if (heading) {
      const title = document.createElement("h3"); title.textContent = heading; section.append(title);
    }
    if (!editor.revisionId && step.functions?.length && !step.native_function) {
      const label = document.createElement("label"); label.textContent = "Requested native function";
      const select = document.createElement("select");
      selectOptions(select, [["", "Choose the function for this value"], ...step.functions.map((name) => [name,name])]);
      select.addEventListener("change", () => {
        editor.rows.filter((row) => row.tool === step.tool).forEach((row) => { row.nativeFunction = select.value; });
      });
      label.append(select); section.append(label);
    }
    if (!step.parameters.length) {
      const note = document.createElement("p"); note.className = "muted small";
      note.textContent = wording("No adjustable parameters for this step."); section.append(note);
    }
    for (const spec of step.parameters) {
      if (spec.editable === false) {
        const note = document.createElement("p"); note.textContent = spec.argument + " · " + wording("Read only");
        section.append(note, evidenceValueNode(spec.value)); continue;
      }
      const value = spec.value;
      const valueType = spec.choices ? "choice" : value === null && spec.recorded ? "null" :
        typeof value === "boolean" ? "boolean" : typeof value === "number" ? "number" :
        Array.isArray(value) ? (value.every((v) => typeof v === "number") ? "numbers" : "strings") :
        typeof value === "string" ? "string" : spec.types?.includes("dict") ? "object" : "auto";
      const raw = !spec.recorded ? "" : spec.choices ? String(spec.choices.indexOf(value)) :
        Array.isArray(value) ? value.join(", ") : value === null ? "" :
        valueType === "object" ? JSON.stringify(value) : String(value);
      const row = {tool: step.tool, port: step.port, source: step.source, needsFunction: Boolean(step.functions?.length), nativeFunction: step.native_function, stepId: step.step_id, spec, valueType, raw};
      editor.rows.push(row);
      const field = document.createElement("div"); field.className = "parameter-row";
      const label = document.createElement("label");
      label.textContent = step.tool === "annotate_scATAC_cell_types" && spec.argument === "maximum_levels"
        ? wording("Maximum annotation depth") + " · " + spec.argument : spec.argument;
      const input = document.createElement(spec.choices || valueType === "boolean" ? "select" : "input");
      input.setAttribute("aria-label", `${step.step_id || step.tool} ${spec.argument}`);
      if (spec.choices) selectOptions(input, [["", "Choose value"], ...spec.choices.map((v,i) => [String(i), String(v)])]);
      else if (valueType === "boolean") selectOptions(input, [["", "Choose value"], ["true", "true"], ["false", "false"]]);
      else { input.type = valueType === "number" ? "number" : "text"; input.step = "any"; }
      input.value = raw; row.input = input;
      const typeInput = document.createElement("select"); row.typeInput = typeInput;
      typeInput.setAttribute("aria-label", `${step.step_id || step.tool} ${spec.argument} value type`);
      const types = [["auto", "Number or text"], ["string", "Text"], ["number", "Number"], ["boolean", "Boolean"],
        ["null", "null"], ["strings", "Text list"], ["numbers", "Number list"]];
      if (spec.types?.includes("dict")) types.push(["object", "JSON object"]);
      selectOptions(typeInput, spec.choices ? [["choice", "Choice"]] : types);
      typeInput.value = valueType;
      const help = document.createElement("p"); help.className = "muted small";
      help.textContent = spec.description + (spec.recorded ? "" :
        Object.hasOwn(spec, "default_when_omitted") ? ` · Native/default when omitted: ${JSON.stringify(spec.default_when_omitted)}` :
        editor.question ? " · Enter a value to resolve this question." : " · Value not recorded; leave empty to preserve omission.");
      if (Object.hasOwn(spec, "previous_value")) help.textContent += ` · Recorded previous value: ${JSON.stringify(spec.previous_value)}`;
      label.append(input); field.append(label, typeInput, help); section.append(field);
    }
    if (step.context && Object.keys(step.context).length) {
      const names = {method: "Annotation method", marker_reference: "Marker reference", tissue_context: "Tissue context",
        levels_reached: "Levels reached", activity_function: "Gene Activity function", activity_use_x: "Gene Activity use_x"};
      const caption = document.createElement("p"); caption.className = "muted small";
      caption.textContent = wording("Recorded settings") + " · " + wording("Read only");
      const recorded = document.createElement("dl"); recorded.className = "step-parameters";
      recorded.setAttribute("aria-label", caption.textContent);
      for (const [key, value] of Object.entries(step.context)) {
        const term = document.createElement("dt"); term.textContent = wording(names[key]);
        const detail = document.createElement("dd"); detail.textContent = String(value);
        recorded.append(term, detail);
      }
      section.append(caption, recorded);
    }
    if (step.recorded || step.step_id && editor.revisionId) {
      section.append(parameterDetails(wording("Recorded execution details"), () => {
        const identity = Object.fromEntries(["step_id", "parent_step_id", "branch_id", "operation_id", "run_id"]
          .filter((key) => step[key] != null).map((key) => [key, step[key]]));
        return [evidenceValueNode({...identity, parameters: step.recorded || {}})];
      }));
    }
    return section;
  };
  const operationName = (step) => step.native_function || wording(readableLabel(step.tool));
  const operations = (steps) => steps.map((step) => {
    const name = operationName(step);
    const repeated = steps.some((other) => other !== step && operationName(other) === name);
    const label = repeated ? name + " · " + shortIdentity(step.step_id) : name;
    return parameterDetails(label, () => [renderStep(step)]);
  });
  if (editor.revisionId) {
    const global = editor.steps.filter((step) => !step.parent_step_id && step.tool !== "annotate_scATAC_cell_types");
    const groups = global.length ? [parameterDetails(wording("Operations"), () => operations(global))] : [];
    for (const parent of editor.steps.filter((step) => step.tool === "annotate_scATAC_cell_types" && !step.parent_step_id)) {
      const children = editor.steps.filter((step) => step.parent_step_id === parent.step_id);
      groups.push(renderStep(parent, wording("Cell type annotation")));
      if (!children.length) continue;
      const advanced = parameterDetails(wording("Advanced parameters"), () => {
        const branches = new Map();
        for (const step of children) {
          if (!branches.has(step.branch_id)) branches.set(step.branch_id, []);
          branches.get(step.branch_id).push(step);
        }
        const names = new Map([...branches].map(([branch, steps]) => {
          if (branch === "initial") return [branch, wording("Shared preparation")];
          const population = steps[0].population;
          const title = [population?.level != null ? annotationLevelLabel(population.level, editor.language) : null,
            population?.label || (population?.cluster != null ? wording("Cluster") + " " + population.cluster : wording("Population"))]
            .filter(Boolean).join(" · ");
          return [branch, title];
        }));
        const titles = [...names.values()];
        return [...branches].map(([branch, steps]) => {
          const title = names.get(branch);
          const repeated = titles.indexOf(title) !== titles.lastIndexOf(title);
          const population = steps[0].population;
          const named = population?.label || population?.cluster != null;
          const reference = branch !== "initial" && (!named || repeated)
            ? " · " + shortIdentity(branch.replace(/^branch-/, "")) : "";
          return parameterDetails(title + reference, () => operations(steps));
        });
      });
      advanced.className = "advanced-parameters";
      groups.push(advanced);
    }
    element("parameter-steps").replaceChildren(...groups);
  } else {
    element("parameter-steps").replaceChildren(...editor.steps.map((step) =>
      renderStep(step, (step.native_function || step.tool) + (step.step_id ? " · " + step.step_id : ""))));
  }
  element("run-parameters").disabled = !editor.steps.some((step) => step.parameters.some((spec) => spec.editable !== false));
  element("parameter-dialog").showModal();
}

function parameterValue(row) {
  const raw = row.input.value, type = row.typeInput.value;
  if (type === "null") return null;
  if (!raw.trim()) throw new Error(`Enter ${row.spec.argument}, or keep its recorded value unchanged.`);
  if (type === "choice") return row.spec.choices[Number(raw)];
  if (type === "string") return raw;
  if (type === "object") {
    const value = JSON.parse(raw);
    if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Enter a JSON object.");
    return value;
  }
  if (type === "boolean") {
    if (!["true", "false"].includes(raw)) throw new Error("Choose true or false.");
    return raw === "true";
  }
  if (type === "strings") return raw.split(",").map((s) => s.trim());
  if (type === "numbers") {
    const values = raw.split(",").map((s) => Number(s.trim()));
    if (values.some((v) => !Number.isFinite(v))) throw new Error("Enter comma-separated numbers.");
    return values;
  }
  if (type === "auto") {
    if (["true", "false"].includes(raw)) return raw === "true";
    return Number.isFinite(Number(raw)) ? Number(raw) : raw;
  }
  const value = Number(raw);
  if (!Number.isFinite(value) || type === "integer" && !Number.isInteger(value)) throw new Error(`Parameter ${row.spec.argument} requires a ${type === "integer" ? "whole number" : "number"}.`);
  if (row.spec.minimum !== undefined && value < row.spec.minimum) throw new Error(`Enter a value of at least ${row.spec.minimum}.`);
  return value;
}

function collectedParameters() {
  const rows = new Map();
  for (const row of state.parameterEditor.rows) {
    if (row.input.value === row.raw && row.typeInput.value === row.valueType) continue;
    if (row.needsFunction && !row.nativeFunction) throw new Error("Choose the requested native function for this parameter.");
    const value = parameterValue(row);
    if (row.spec.recorded && JSON.stringify(value) === JSON.stringify(row.spec.value)) continue;
    const argument = row.spec.kwarg ? "kwargs" : row.spec.argument;
    const key = JSON.stringify([row.stepId, row.tool, row.nativeFunction, row.port, row.source, argument]);
    let setting = rows.get(key);
    if (!setting) {
      setting = {tool: row.tool, argument, value: row.spec.kwarg ? {} : null};
      if (row.nativeFunction) setting.native_function = row.nativeFunction;
      if (row.stepId) setting.step_id = row.stepId;
      if (row.port) { setting.port = row.port; setting.source = row.source; }
      rows.set(key, setting);
    }
    if (row.spec.kwarg) setting.value[row.spec.argument] = value;
    else setting.value = value;
  }
  return Array.from(rows.values());
}

async function refreshRequestOptions(sessionId = state.session?.session_id) {
  if (!sessionId) return;
  const query = new URLSearchParams();
  const ids = [...new Set([...selectedResourceIds(), ...state.attachments.filter((a) => a.resource).map((a) => a.resource.resource_id)])];
  ids.forEach((id) => query.append("resource_ids", id));
  const key = JSON.stringify([sessionId, state.session?.generation, ids]);
  if (state.requestOptionsKey === key) return;
  const epoch = ++state.optionsEpoch;
  try {
    const view = await api(`${sessionPath(sessionId)}/interaction-options?${query}`);
    if (epoch !== state.optionsEpoch || state.session?.session_id !== sessionId) return;
    const checkedResults = new Set(Array.from(element("request-result-choices").querySelectorAll("input:checked")).map((input) => input.value));
    const selector = element("input-choice");
    const previousModel = selector.value;
    for (const option of selector.querySelectorAll("option[data-trained-model]")) option.remove();
    state.inputSets = state.inputSets.filter(choice => !choice.input_set_id.startsWith("captured-model-"));
    for (const model of view.trained_models || []) {
      state.inputSets.push(model);
      const option = nativeOption(model.input_set_id, model.display_label);
      option.dataset.trainedModel = "true";
      selector.append(option);
    }
    selector.value = previousModel;
    selector.disabled = selector.options.length <= 1;
    inputContext();
    state.requestOptions = view;
    state.requestOptionsKey = key;
    element("request-results-panel").hidden = !view.results.length;
    element("request-result-choices").replaceChildren(...view.results.map((result, index) => {
      const label = document.createElement("label"), input = document.createElement("input");
      input.type = "checkbox"; input.value = JSON.stringify(result.identity);
      input.checked = checkedResults.has(input.value);
      label.append(input, document.createTextNode(`${result.label} · ${result.tool}${result.current ? " · Current" : ""}`));
      return label;
    }));
  } catch (error) { showError(error); }
}

element("cancel-parameters").addEventListener("click", closeParameters);
element("parameter-dialog").addEventListener("cancel", closeParameters);
element("parameter-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const editor = state.parameterEditor;
  try {
    if (!editor || editor.sessionId !== state.session?.session_id || editor.generation !== state.session.generation)
      throw new Error("The conversation changed. Reopen the parameter dialog for the result you want.");
    const overrides = collectedParameters();
    if (!overrides.length) throw new Error("Change at least one parameter before running.");
    element("run-parameters").disabled = true;
    if (editor.revisionId && !await continueFromResult(editor.revisionId)) return;
    const body = {turn_id: newTurnId(), expected_generation: state.session.generation, utterance: "",
      profile_id: element("model-choice").value, parameter_overrides: overrides};
    if (editor.revisionId) body.rerun_revision_id = editor.revisionId;
    if (editor.question) body.clarification_choice = editor.question;
    closeParameters();
    startSubmission(body);
  } catch (error) {
    element("parameter-error").textContent = error.message;
    element("run-parameters").disabled = false;
  }
});

function startSubmission(body) {
  state.submission = Object.freeze({ sessionId: state.session.session_id, body: Object.freeze(body) });
  state.activeTurn = { session_id: state.session.session_id, turn_id: body.turn_id, status: "submitted", steps: [] };
  saveConveniences();
  postSubmission(state.submission);
}

function submitRequest(utterance, predecessorTurnId = null, clarificationChoice = null, candidateSelection = null) {
  if (element("submit-turn").disabled || !state.session) return;
  if (!utterance.trim() && !clarificationChoice) return;
  const body = {
    turn_id: newTurnId(), expected_generation: state.session.generation,
    utterance, profile_id: element("model-choice").value,
  };
  if (candidateSelection !== null) body.candidate_selection = Object.freeze(candidateSelection);
  const selectedResults = Array.from(element("request-result-choices").querySelectorAll("input:checked"))
    .map((input) => JSON.parse(input.value));
  if (selectedResults.length) body.selected_results = selectedResults;
  if (predecessorTurnId !== null) body.predecessor_turn_id = predecessorTurnId;
  if (clarificationChoice !== null) body.clarification_choice = Object.freeze(clarificationChoice);
  const selectedIds = selectedResourceIds();
  const h5ads = state.attachments.filter((a) => a.resource.input_type === "h5ad").map((a) => a.resource.resource_id);
  if (state.attachments.length) body.attachment_ids = Object.freeze(state.attachments.map((a) => a.resource.resource_id));
  if (h5ads.length && selectedIds.length) {
    showError(new Error("New H5AD attachments and previously selected inputs are both present. Remove the earlier input selection or the new H5AD attachments before sending.")); return;
  }
  const lastTurn = state.session.turns[state.session.turns.length - 1];
  const pendingRoles = lastTurn && lastTurn.response && lastTurn.response.clarification && ["missing_input_roles", "missing_fastq_declarations", "missing_bam_declarations", "missing_fragments_declarations", "missing_annotation_declarations"].includes(lastTurn.response.clarification.reason);
  if (h5ads.length === 1 && state.attachments.length === 1 && !pendingRoles) {
    body.resource_id = h5ads[0];
    if (element("input-choice").value) body.input_set_id = element("input-choice").value;
  }
  else if (selectedIds.length > 1 || state.selectedResourceIds.length || selectedResourceType() === "groups") {
    body.resource_ids = Object.freeze(selectedIds);
    if (element("input-choice").value) body.input_set_id = element("input-choice").value;
  }
  else if (selectedIds.length) {
    if (!element("resource-choice").value) element("resource-choice").value = selectedIds[0];
    body.resource_id = element("resource-choice").value;
    if (selectedCompanion()) body.input_set_id = element("input-choice").value;
  }
  else if (element("input-choice").value && !selectedCompanion()) body.input_set_id = element("input-choice").value;
  startSubmission(body);
}

element("turn-form").addEventListener("submit", (event) => {
  event.preventDefault();
  submitRequest(element("utterance").value);
});

element("retry-turn").addEventListener("click", () => {
  if (state.submission && !state.posting) postSubmission(state.submission);
});

element("cancel-turn").addEventListener("click", async () => {
  if (!state.activeTurn || element("cancel-turn").disabled) return;
  const turn = state.activeTurn;
  const epoch = state.epoch;
  element("cancel-turn").disabled = true;
  try {
    const view = await api(`${turnPath(turn.session_id, turn.turn_id)}/cancel`, "POST", {});
    if (epoch !== state.epoch) return;
    state.activeTurn = view;
    mergeTurn(view);
    renderExecution();
    // Cooperative cancellation is a request; poll the persisted terminal state.
    watchTurn(turn.session_id, turn.turn_id);
  } catch (error) {
    if (epoch === state.epoch) { showError(error); updateControls(); }
  }
});

element("load-evidence").addEventListener("click", () => loadEvidence());
element("evidence-output").addEventListener("change", () => loadEvidence());
element("evidence-panel").addEventListener("toggle", () => {
  if (element("evidence-panel").open && state.revision && !state.evidence) {
    element("evidence-content").textContent = "Choose an accepted field and select Show evidence to read its exact value.";
  }
});
element("detail-form").addEventListener("submit", (event) => {
  event.preventDefault();
  loadEvidence(true);
});

element("model-choice").addEventListener("change", modelDescription);
element("input-choice").addEventListener("change", () => {
  if (state.upload) clearPendingUpload();
  if (element("input-choice").value && !selectedCompanion()) {
    if (selectedResourceIds().length < 2 && !state.selectedResourceIds.length) {
      state.selectedResourceIds = [];
      element("resource-choice").value = "";
    }
  }
  renderSelectedResources();
  saveResourceSelection();
  saveConveniences();
  inputContext();
  updateControls();
});
element("show-conversation").addEventListener("click", () => showWorkspacePanel("conversation", true));
element("show-results").addEventListener("click", () => showWorkspacePanel("results", true));


element("result-choice").addEventListener("change", () => {
  if (element("result-choice").value) loadRevision(element("result-choice").value);
});
element("utterance").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)
      && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    element("turn-form").requestSubmit();
  }
});
element("utterance").addEventListener("input", saveConveniences);

async function initialize() {
  const conveniences = readConveniences();
  let resources;
  if (typeof conveniences.draft === "string") element("utterance").value = conveniences.draft.slice(0, 4096);
  try {
    const [, models, inputs] = await Promise.all([api("/health"), api("/models"), api("/input-sets")]);
    state.models = models.choices;
    state.inputSets = inputs.choices;
    element("model-choice").replaceChildren(...state.models.map((choice) => {
      const option = document.createElement("option");
      option.value = choice.profile_id;
      option.textContent = `${choice.display_label}${choice.is_default ? " (default)" : ""}`;
      option.title = choice.display_label;
      return option;
    }));
    const selected = state.models.find((choice) => choice.profile_id === conveniences.profileId) || state.models.find((choice) => choice.is_default) || state.models[0];
    if (selected) element("model-choice").value = selected.profile_id;
    element("model-choice").disabled = !state.models.length;
    const none = document.createElement("option");
    none.value = "";
    none.textContent = "No structured inputs";
    element("input-choice").replaceChildren(none, ...inputs.choices.map((choice) => {
      const option = document.createElement("option");
      option.value = choice.input_set_id;
      option.textContent = `${choice.display_label}${choice.fragments_default === true ? " (fragments default)" : choice.bam_default === true ? " (BAM default)" : ""}`;
      return option;
    }));
    element("input-choice").disabled = !inputs.choices.length;
    if (state.inputSets.some((choice) => choice.input_set_id === conveniences.inputSetId)) {
      element("input-choice").value = conveniences.inputSetId;
    }
    resources = loadResources();
    inputContext();
    modelDescription();
    if (typeof conveniences.sessionId === "string" && conveniences.sessionId) {
      await openSession(conveniences.sessionId, typeof conveniences.polledTurnId === "string" ? conveniences.polledTurnId : "",
        typeof conveniences.viewedRevisionId === "string" ? conveniences.viewedRevisionId : null);
        if (state.revision) renderResultSelection();
      if (typeof conveniences.draft === "string") element("utterance").value = conveniences.draft.slice(0, 4096);
        if (conveniences.workspacePanel === "results" && state.viewedRevisionId) showWorkspacePanel("results");
    } else {
      await createSession();
      if (typeof conveniences.draft === "string") element("utterance").value = conveniences.draft.slice(0, 4096);
    }
  } catch (error) {
    showError(error);
  }
  await resources;
  inputContext();
  state.initializing = false;
  if (state.session) saveConveniences();
  updateControls();
}

initialize();

// Explicit sharing is separate from ordinary attachment upload and analysis.
element("shared-reference-controls").addEventListener("toggle", async (event) => {
  if (!event.target.open) return;
  const target = element("private-reference-choices");
  target.replaceChildren();
  const sessionId = state.session && state.session.session_id;
  if (!sessionId) { target.textContent = "Open a session to see its references."; return; }
  try {
    const result = await api(`${sessionPath(sessionId)}/references`);
    if (!state.session || state.session.session_id !== sessionId) return;
    if (!result.enabled) { target.textContent = "A shared reference library is not configured."; return; }
    if (!result.choices.length) { target.textContent = "This session has no reusable references yet."; return; }
    for (const reference of result.choices) {
      const row = document.createElement("p");
      const name = document.createElement("span"); name.textContent = reference.label + " ";
      const button = document.createElement("button");
      button.type = "button"; button.className = "secondary";
      button.textContent = "Share for future laboratory analyses";
      button.addEventListener("click", async () => {
        if (!state.session || state.session.session_id !== sessionId) return;
        button.disabled = true;
        try {
          await api(`${sessionPath(sessionId)}/references/${encodeURIComponent(reference.resource_id)}/share`, "POST", {shared_use: true});
          button.textContent = "Available in the shared library";
        } catch (error) { button.disabled = false; showError(error); }
      });
      row.append(name, button); target.append(row);
    }
  } catch (error) { showError(error); }
});

// Native interaction holds display conveniences only. Scientific state lives in
// the same server Session/Revision and RunStore owners as AI Research.
const nativeView = {session: null, fields: [], resources: [], metadataEpoch: 0, timer: null, active: null};
const nativeOption = (value, label) => { const e = document.createElement('option'); e.value = value; e.textContent = label; return e; };
const nativeText = (tag, text, css = '') => { const e = document.createElement(tag); e.textContent = text; e.className = css; return e; };
function nativeError(error) { element('native-error').textContent = error ? error.message || String(error) : ''; }
async function nativeOpen() {
  if (nativeView.session) return;
  const saved = sessionStorage.getItem('agent.native.session');
  nativeView.session = saved ? await api(`/native/sessions/${encodeURIComponent(saved)}`) : await api('/native/sessions', 'POST', {});
  sessionStorage.setItem('agent.native.session', nativeView.session.session_id);
  const attachments = await api(`${sessionPath(nativeView.session.session_id)}/attachments`);
  nativeView.resources = attachments.choices;
  nativeRenderResults();
  const running = nativeView.session.calls.find(c => ['submitted','planning','validated','running','finalizing'].includes(c.status));
  if (running) { nativeView.active = running.call_id; nativePoll(); }
}
async function selectAgentMode(mode) {
  document.body.dataset.mode = mode;
  element('mode-research').setAttribute('aria-pressed', String(mode === 'research'));
  element('mode-native').setAttribute('aria-pressed', String(mode === 'native'));
  element('mode-research').classList.toggle('secondary', mode !== 'research');
  element('mode-native').classList.toggle('secondary', mode !== 'native');
  element('native-workspace').hidden = mode !== 'native';
  sessionStorage.setItem('agent.mode', mode);
  if (mode !== 'native') return;
  try {
    await nativeOpen();
    if (element('native-package').options.length === 1) {
      const catalog = await api('/native/packages');
      nativeView.models = catalog.models || [];
      nativeView.goReferences = catalog.go_references || [];
      nativeView.genomes = catalog.genomes || [];
      for (const p of catalog.packages) { const option = nativeOption(p.name, p.name); option.dataset.language = p.language; element('native-package').append(option); }
    }
  } catch (error) { nativeError(error); }
}
element('mode-native').addEventListener('click', () => selectAgentMode('native'));
element('mode-research').addEventListener('click', () => selectAgentMode('research'));
element('native-new').addEventListener('click', async () => {
  if (nativeView.active) return;
  try {
    nativeView.session = await api('/native/sessions', 'POST', {});
    nativeView.resources = []; sessionStorage.setItem('agent.native.session', nativeView.session.session_id);
    nativeRenderResults(); nativeRefreshSources();
  } catch (error) { nativeError(error); }
});
element('native-package').addEventListener('change', async () => {
  const epoch = ++nativeView.metadataEpoch;
  nativeError(null); element('native-function').disabled = true; element('native-run').disabled = true;
  element('native-inputs').replaceChildren(); element('native-fields').replaceChildren();
  element('native-description').textContent = 'Reading installed functions…';
  try {
    const packageName = element('native-package').value;
    if (!packageName) return;
    const data = await api(`/native/functions?package=${encodeURIComponent(packageName)}`);
    if (epoch !== nativeView.metadataEpoch) return;
    element('native-function').replaceChildren(nativeOption('', 'Choose a function…'), ...data.functions.map(f => nativeOption(f.name, `${packageName}.${f.name}`)));
    element('native-function').disabled = false;
    element('native-description').textContent = `${packageName} ${data.version}`;
  } catch (error) { nativeError(error); }
});
element('native-function').addEventListener('change', async () => {
  const epoch = ++nativeView.metadataEpoch;
  nativeError(null); element('native-run').disabled = true;
  try {
    const fn = element('native-function').value;
    if (!fn) return;
    const data = await api(`/native/functions?package=${encodeURIComponent(element('native-package').value)}&function=${encodeURIComponent(fn)}`);
    if (epoch !== nativeView.metadataEpoch) return;
    const metadata = data.functions[0];
    element('native-description').textContent = metadata.description || metadata.limitation || '';
    nativeView.fields = []; element('native-inputs').replaceChildren(); element('native-fields').replaceChildren();
    if (metadata.limitation) { nativeError(new Error(metadata.limitation)); return; }
    for (const spec of metadata.parameters) {
      if (['VAR_KEYWORD', 'VAR_POSITIONAL'].includes(spec.parameter_kind)) continue;
      nativeView.fields.push(nativeField(spec));
    }
    nativeRefreshSources(); element('native-run').disabled = false;
  } catch (error) { nativeError(error); }
});
function nativeField(spec) {
  const row = nativeText('div', '', 'native-argument');
  const enabled = document.createElement('input'); enabled.type = 'checkbox'; enabled.checked = spec.required;
  const label = nativeText('label', `${spec.name}${spec.required ? ' · required' : ''}`); label.prepend(enabled); row.append(label);
  if (!spec.required) row.append(nativeText('p', `Default: ${spec.default_known ? JSON.stringify(spec.default) : 'Native default'}`, 'muted small'));
  const controls = document.createElement('div'); controls.hidden = !enabled.checked;
  enabled.addEventListener('change', () => { controls.hidden = !enabled.checked; });
  const mode = document.createElement('select'); mode.setAttribute('aria-label', `${spec.name} input type`);
  for (const [value, name] of [['value', 'Parameter value'], ['null', 'Explicit null'], ['anndata', 'H5AD → AnnData'], ['r_matrix', 'H5AD → R matrix'], ['dataframe', 'CSV / TSV → DataFrame'], ['column', 'CSV / TSV column → list'], ['matrix', 'CSV / TSV → matrix'], ['array', 'Numeric array'], ['sparse', 'Sparse matrix'], ['numpy', 'NumPy array file'], ['file', 'Native file input'], ...(element('native-package').value === 'epizoo' && spec.name === 'state_dict' ? [['state_dict','Uploaded checkpoint state dictionary'], ['library_state_dict','Library checkpoint state dictionary']] : []), ['accepted', 'Accepted result'], ['output', 'Managed output filename']]) mode.append(nativeOption(value, name));
  const modelPackage = ['epiagent','epizoo'].includes(element('native-package').value);
  const construction = {model:'Model from library',seam_model:'SEAM checkpoint from library',dataloader:'Native DataLoader',train_dataloader:'Native DataLoader',self:'EpiZoo trainer'};
  const modelInput = ['model', 'seam_model'].includes(spec.name);
  const goStudy = spec.input_kind === 'goea_study';
  const genomeInput = spec.input_kind === 'genome_reference';
  if (genomeInput) mode.replaceChildren(nativeOption('library_genome', 'Indexed reference genome'));
  const sequenceTokenizer = spec.input_kind === 'seam_tokenizer';
  if (sequenceTokenizer) mode.replaceChildren(nativeOption('seam_tokenizer', 'Pinned DNABERT2 tokenizer'));
  const sequenceConfig = ['seam_config', 'epizoo_seq_config'].includes(spec.input_kind);
  if (sequenceConfig) {
    mode.append(nativeOption('construction', 'Pinned SEAM configuration'));
    mode.value = 'construction';
  }
  if (goStudy) {
    mode.replaceChildren(nativeOption('goea_study', 'GOEnrichmentStudyNS from library references'));
    mode.value = 'goea_study';
  }
  if (modelPackage && construction[spec.name]) mode.append(nativeOption('construction', construction[spec.name]));
  if (['epizoo_seq_model', 'seam_model'].includes(spec.input_kind)) mode.value = 'construction';
  const objectInput = spec.required && (/AnnData/.test(spec.annotation) || ['adata', 'data'].includes(spec.name));
  if (objectInput) mode.value = 'anndata';
  if (spec.input_kind === 'file') mode.value = 'file';
  if (!spec.required && spec.default_known && spec.default === null) mode.value = 'null';
  const value = document.createElement(spec.kind === 'list' || spec.kind === 'value' ? 'textarea' : 'input');
  value.setAttribute('aria-label', `${spec.name} value`);
  if (value.tagName === 'INPUT') value.type = spec.kind === 'integer' || spec.kind === 'number' ? 'number' : 'text';
  if (spec.kind === 'number') value.step = 'any';
  value.value = spec.default_known ? (spec.kind === 'string' ? spec.default : JSON.stringify(spec.default)) : '';
  value.placeholder = spec.kind === 'value' || spec.kind === 'list' ? 'JSON value, list or object' : spec.kind;
  const boolean = document.createElement('select'); boolean.setAttribute('aria-label', `${spec.name} boolean`);
  boolean.append(nativeOption('true', 'True'), nativeOption('false', 'False')); boolean.value = String(spec.default ?? true);
  const choice = document.createElement('select'); choice.setAttribute('aria-label', `${spec.name} choice`);
  for (const item of spec.choices || []) choice.append(nativeOption(JSON.stringify(item), String(item)));
  if (spec.default_known) choice.value = JSON.stringify(spec.default);
  const source = document.createElement('select'); source.setAttribute('aria-label', `${spec.name} source`);
  const upload = document.createElement('input'); upload.type = 'file'; upload.setAttribute('aria-label', `${spec.name} upload`);
  const separator = document.createElement('select'); separator.setAttribute('aria-label', `${spec.name} table format`);
  separator.append(nativeOption(',', 'CSV (comma separated)'), nativeOption('\t', 'TSV (tab separated)'));
  const column = document.createElement('input'); column.placeholder = 'Exact column name'; column.setAttribute('aria-label', `${spec.name} column`);
  const sparseFormat = document.createElement('select'); sparseFormat.setAttribute('aria-label', `${spec.name} sparse format`);
  sparseFormat.append(nativeOption('mtx', 'Matrix Market'), nativeOption('npz', 'SciPy NPZ'));
  const orientation = document.createElement('select'); orientation.setAttribute('aria-label', `${spec.name} matrix orientation`);
  orientation.append(nativeOption('unchanged', 'Cells × features'), nativeOption('transpose', 'Features × cells (transpose)'));
  const accepted = document.createElement('select'); accepted.setAttribute('aria-label', `${spec.name} accepted result`);
  const modelChoice = document.createElement('select');
  modelChoice.setAttribute('aria-label', 'Pretrained model');
  for (const model of (nativeView.models || []).filter(m => m.package === element('native-package').value
    && (spec.input_kind !== 'epizoo_seq_model' || m.kind === 'sequence_predictor')
    && (spec.input_kind !== 'seam_model' || m.kind === 'seam')))
    modelChoice.append(nativeOption(model.id, model.label));
  const genomeChoice = document.createElement('select');
  genomeChoice.hidden = !genomeInput;
  if (genomeInput) {
    genomeChoice.setAttribute('aria-label', 'Reference genome');
    genomeChoice.append(nativeOption('', 'Select reference genome…'),
      ...(nativeView.genomes || []).map(genome => nativeOption(genome.id, genome.label + ' · ' + genome.assembly)));
  }
  const goOntology = document.createElement('select');
  const goAnnotation = document.createElement('select');
  for (const [field, kind, label] of [[goOntology, 'go_ontology', 'GO ontology'], [goAnnotation, 'go_annotation', 'GO annotation']]) {
    field.setAttribute('aria-label', label);
    field.append(nativeOption('', 'Select ' + label));
    for (const ref of (nativeView.goReferences || []).filter(r => r.kind === kind))
      field.append(nativeOption(ref.id, ref.label + ' · ' + ref.version));
    field.hidden = !goStudy;
  }
  if (goStudy) {
    value.placeholder = 'Population gene IDs as a JSON list';
    value.setAttribute('aria-label', 'Population gene IDs');
  }
  const goOptions = document.createElement('textarea');
  goOptions.setAttribute('aria-label', 'GOEnrichmentStudyNS constructor options');
  goOptions.placeholder = 'Optional constructor JSON (namespaces, propagate_counts, alpha, methods)';
  goOptions.hidden = !goStudy;
  const update = () => {
    const constructing = mode.value === 'construction';
    modelChoice.hidden = mode.value !== 'library_state_dict' && (!constructing || !modelInput);
    const fn = element('native-function').value;
    const annotationTrainer = fn.includes('AnnotationTrainer');
    const cancerTrainer = fn.includes('EpiZooCancerTrainer');
    const rdi = fn.endsWith('for_RDI');
    const osp = fn.endsWith('for_OSP');
    const sca = annotationTrainer || fn.endsWith('for_SCA');
    const sequenceModel = spec.input_kind === 'epizoo_seq_model' || ['inference.seq.predict_seq_accessibility','inference.track.predict_genomic_track'].includes(fn) || fn.includes('EpiZooSeqTrainer');
    if (constructing && sequenceConfig && !value.value)
      value.value = JSON.stringify({adapter:spec.input_kind, config:{}});
    if (constructing && !value.value && modelInput) {
      value.value = JSON.stringify(sequenceModel ? {architecture:'EpiZooSeq'} : osp ? {architecture:'EpiAgent_OSP'} : rdi ? {architecture:'EpiAgent_BC',batch_num:2} : fn.endsWith('for_SCA') ? {architecture:'EpiAgent_supervised',classes:[]} : {});
      value.title = 'Model construction options. Select EpiAgent_MSE or EpiZooDI for continuous reconstruction.';
    }
    if (constructing && sequenceModel && !sequenceConfig && !value.value && !modelInput) {
      const loader = {adapter:'sequence_loader',sequences:[],options:{batch_size:1}};
      value.value = JSON.stringify(spec.name === 'self'
        ? {adapter:'sequence_trainer',model:{adapter:'model',architecture:'EpiZooSeq',
             model_resource_id:modelChoice.value,group_embeddings:[]},loader,config:{}} : loader, null, 2);
    }
    if (constructing && !value.value && !modelInput && !sequenceConfig) {
      const joint = element('native-package').value === 'epizoo';
      const training = element('native-function').value.includes('train.');
      const loader = {adapter:'cell_loader', resource_id:nativeView.resources[0]?.resource_id || '',
        options:{dataset:joint ? (training ? 'CellDataset' : 'InferenceCellDataset') : (training ? 'CellDatasetForUFE' : 'CellDataset'),
          sentence_key:joint ? 'cell_indices' : 'cell_sentences', batch_size:1}};
      if (osp) {
        loader.options.dataset = 'CellDatasetForOSP';
        loader.options.condition_column = 'condition';
      }
      if (rdi) {
        loader.options.dataset = training ? 'CellDatasetForRDI' : 'TestCellDatasetForRDI';
        loader.options.batch_column = 'batch_ids';
      }
      if (sca) {
        loader.options.dataset = joint ? 'CellDatasetAnno' : 'CellDatasetForSCA';
        loader.options.label_column = '';
        loader.options.classes = [];
      }
      if (joint && !sca) loader.options.species = 0;
      if (cancerTrainer) {
        loader.options.dataset = 'CellDatasetCancer';
        loader.options.cancer_column = 'cancer_type_id';
      }
      if (fn.includes('EpiZooXPostTrainer')) {
        loader.options.dataset = 'CellDatasetX';
        delete loader.options.species;
      } else if (joint && training && !sca) {
        loader.options.dataset_kwargs = {...spec.model_dimensions};
        const defaults = spec.dataset_defaults;
        value.title = `CellDataset native defaults: human_num_ccres=${defaults.human_num_ccres}, mouse_num_ccres=${defaults.mouse_num_ccres}. The editable values use the pretrained model dimensions.`;
      }
      value.value = JSON.stringify(spec.name === 'self' ?
        {adapter:'trainer',model:{adapter:'model',model_resource_id:modelChoice.value,
          ...(annotationTrainer ? {architecture:'EpiZooAnno',classes:[]} : {}),
          ...(cancerTrainer ? {architecture:'EpiZooCancer',cancer_labels:[]} : {})},loader,config:{},lora:{}} : loader, null, 2);
    }
    const file = ['anndata','r_matrix','dataframe','column','matrix','sparse','numpy','file','state_dict'].includes(mode.value);
    const loaderFile = constructing && !modelInput && !sequenceConfig && !sequenceModel;
    source.hidden = upload.hidden = !file && !loaderFile;
    separator.hidden = !['dataframe','column','matrix'].includes(mode.value); column.hidden = mode.value !== 'column';
    orientation.hidden = mode.value !== 'r_matrix';
    sparseFormat.hidden = mode.value !== 'sparse'; accepted.hidden = mode.value !== 'accepted';
    value.hidden = !['value','array','output','construction','goea_study'].includes(mode.value) || mode.value === 'value' && spec.kind === 'boolean';
    boolean.hidden = mode.value !== 'value' || spec.kind !== 'boolean' || Boolean(spec.choices?.length);
    choice.hidden = mode.value !== 'value' || !spec.choices?.length;
    if (!choice.hidden) value.hidden = true;
  };
  function selectLoaderFile() {
    if (mode.value !== 'construction' || modelInput || !source.value) return;
    try {
      const recipe = JSON.parse(value.value);
      const loader = spec.name === 'self' ? recipe.loader : recipe;
      delete loader.source;
      loader.resource_id = source.value;
      value.value = JSON.stringify(recipe, null, 2);
    } catch (error) { nativeError(error); }
  }
  source.addEventListener('change', selectLoaderFile);
  mode.addEventListener('change', update);
  upload.addEventListener('change', async () => {
    const file = upload.files[0]; if (!file) return;
    element('native-run').disabled = true; nativeError(null);
    try {
      const path = `${sessionPath(nativeView.session.session_id)}/uploads/${crypto.randomUUID()}?input_type=attachment&filename=${encodeURIComponent(file.name)}`;
      const response = await fetch('/api/v1' + path, {method:'PUT', headers:{'Content-Type':'application/octet-stream'}, body:file});
      const data = await response.json(); if (!response.ok) throw new Error(data.error?.message || 'Upload failed');
      nativeView.resources.push(data); nativeRefreshSources(); source.value = data.resource_id; selectLoaderFile();
    } catch (error) { nativeError(error); }
    finally { element('native-run').disabled = false; }
  });
  controls.append(goOntology, goAnnotation, goOptions, genomeChoice, mode, value, boolean, choice, source, upload, separator, column, sparseFormat, orientation, accepted, modelChoice); row.append(controls);
  (spec.required ? element('native-inputs') : element('native-fields')).append(row); update();
  return {spec, enabled, mode, value, genomeChoice, goOntology, goAnnotation, goOptions, boolean, choice, source, separator, column, sparseFormat, orientation, accepted, modelChoice};
}
function nativeRefreshSources() {
  for (const row of nativeView.fields) {
    const previous = row.source.value;
    row.source.replaceChildren(nativeOption('', 'Choose an uploaded file…'), ...nativeView.resources.map(r => nativeOption(r.resource_id, r.label)));
    row.source.value = previous;
    const selected = row.accepted.value;
    const language = element('native-package').selectedOptions[0]?.dataset.language;
    const choices = (nativeView.session?.calls || []).flatMap((call, i) => (call.outputs || []).filter(output => output.encoding !== 'r' || language === 'R').map(output => nativeOption(JSON.stringify({revision_id:call.revision_id, output:output.key}), `${i+1}. ${call.function} · ${output.key.startsWith('modified:') ? 'Modified ' + output.key.slice(9) : output.key === 'return' ? 'Return value' : output.key} · ${output.type.split('.').pop()}${output.shape ? ' ' + output.shape.join(' × ') : ''}`)));
    row.accepted.replaceChildren(nativeOption('', 'Choose an accepted output…'), ...choices); row.accepted.value = selected;
  }
}
function nativeValue(row) {
  if (row.spec.choices?.length) return JSON.parse(row.choice.value);
  if (row.spec.kind === 'boolean') return row.boolean.value === 'true';
  if (row.spec.kind === 'string') return row.value.value;
  const value = JSON.parse(row.value.value);
  if (row.spec.kind === 'integer' && !Number.isSafeInteger(value)) throw new Error(`${row.spec.name}: enter an integer representable exactly by this browser`);
  return value;
}
element('native-form').addEventListener('submit', async event => {
  event.preventDefault(); nativeError(null);
  const body = {call_id:crypto.randomUUID(), expected_generation:nativeView.session.generation, package:element('native-package').value, function:element('native-function').value, inputs:{}, parameters:{}, outputs:{}};
  try {
    for (const row of nativeView.fields) {
      if (!row.enabled.checked) continue;
      const key = row.spec.name, mode = row.mode.value;
      if (mode === 'null') body.parameters[key] = null;
      else if (mode === 'value') body.parameters[key] = nativeValue(row);
      else if (mode === 'output') body.outputs[key] = row.value.value;
      else if (mode === 'array') body.inputs[key] = {adapter:mode, value:JSON.parse(row.value.value)};
      else if (mode === 'seam_tokenizer') body.inputs[key] = {adapter:mode};
      else if (mode === 'library_genome') {
        if (!row.genomeChoice.value) throw new Error('Choose the indexed reference genome');
        body.inputs[key] = {adapter:mode, resource_id:row.genomeChoice.value};
      }
      else if (mode === 'library_state_dict') body.inputs[key] = {adapter:mode, model_resource_id:row.modelChoice.value};
      else if (mode === 'goea_study') body.inputs[key] = {adapter:mode,
        ontology_resource:row.goOntology.value, annotation_resource:row.goAnnotation.value,
        population:JSON.parse(row.value.value), options:JSON.parse(row.goOptions.value || '{}')};
      else if (mode === 'construction') body.inputs[key] = ['model', 'seam_model'].includes(key)
        ? {...JSON.parse(row.value.value || '{}'),adapter:'model',model_resource_id:row.modelChoice.value} : JSON.parse(row.value.value);
      else if (mode === 'accepted') body.inputs[key] = {adapter:mode, ...JSON.parse(row.accepted.value)};
      else {
        if (!row.source.value) throw new Error(`Choose a file for ${key}`);
        body.inputs[key] = {adapter:mode, resource_id:row.source.value};
        if (['dataframe','matrix','column'].includes(mode)) body.inputs[key].separator = row.separator.value;
        if (mode === 'column') body.inputs[key].column = row.column.value;
        if (mode === 'sparse') body.inputs[key].format = row.sparseFormat.value;
        if (mode === 'r_matrix') { body.inputs[key].format = 'h5ad'; body.inputs[key].orientation = row.orientation.value; }
      }
    }
    element('native-run').disabled = true; element('native-status').textContent = 'Submitting function…';
    await api(`/native/sessions/${nativeView.session.session_id}/calls`, 'POST', body);
    nativeView.active = body.call_id; element('native-cancel').hidden = false;
    nativePoll();
  } catch (error) { nativeError(error); element('native-run').disabled = false; element('native-status').textContent = ''; }
});
async function nativePoll() {
  try {
    nativeView.session = await api(`/native/sessions/${nativeView.session.session_id}`); nativeRenderResults();
    const call = nativeView.session.calls.find(r => r.call_id === nativeView.active);
    element('native-status').textContent = call?.status || 'Submitted';
    if (call?.training_progress) element('native-status').append(trainingProgressView(call.training_progress, nativeView.session.language));
    if (call && ['succeeded','failed','cancelled','interrupted','awaiting_acceptance'].includes(call.status)) {
      nativeView.active = null; element('native-run').disabled = !element('native-function').value; element('native-cancel').hidden = true; nativeRefreshSources(); return;
    }
    nativeView.timer = setTimeout(nativePoll, POLL_INTERVAL_MS);
  } catch (error) { nativeError(error); }
}
element('native-cancel').addEventListener('click', async () => {
  try { await api(`/native/sessions/${nativeView.session.session_id}/calls/${nativeView.active}/cancel`, 'POST', {}); }
  catch (error) { nativeError(error); }
});
function nativeRenderResults() {
  const container = element('native-call-results'); container.replaceChildren();
  if (!nativeView.session.calls.length) { container.append(nativeText('p', 'Your function results will appear here.', 'muted')); return; }
  for (const call of [...nativeView.session.calls].reverse()) {
    const section = nativeText('article', '', 'native-result');
    const status = call.preview?.native_status;
    section.append(nativeText('h3', call.function || 'Function call'),
      nativeText('p', status?.status === 'partial' ? 'Partial scientific result' : call.status));
    if (status?.component_failures?.length) {
      section.append(nativeText('p', 'Incomplete native components · ' + status.component_failures.join(', '), 'turn-error'));
    }
    if (status?.diagnostics?.length) section.append(nativeText('p', status.diagnostics.join(' '), 'turn-error'));
    if (status?.disabled?.length) section.append(nativeText('p', 'Disabled by native options · ' + status.disabled.join(', ')));
    if (call.status === 'awaiting_acceptance') { const recover = nativeText('button', 'Finish saved result'); recover.type = 'button'; recover.addEventListener('click', async () => { try { nativeView.session = await api(`/native/sessions/${nativeView.session.session_id}/calls/${call.call_id}/recover`, 'POST', {}); nativeRenderResults(); nativeRefreshSources(); if (!nativeView.active) element('native-status').textContent = nativeView.session.calls.at(-1)?.status || ''; } catch(error) { nativeError(error); } }); section.append(recover); }
    if (call.native_error) section.append(nativeText('p', `Native execution: ${call.native_error.native_execution}. ${call.native_error.message}`, 'turn-error'));
    if (call.error) section.append(nativeText('p', call.error, 'turn-error'));
    if (!call.native_error) for (const message of new Set((call.errors || []).map(e => e.message || e.code))) section.append(nativeText('p', message, 'turn-error'));
    const downloads = new Map((call.downloads || []).map(d => [d.filename, d]));
    const shownImages = new Set(), shownFiles = new Set();
    const image = (container, file) => {
      if (shownImages.has(file) || !/\.(png|jpg|jpeg|webp)$/i.test(file) || !downloads.has(file)) return;
      const img = document.createElement('img'); img.className = 'analysis-figure'; img.alt = 'Native graphical output'; img.loading = 'lazy';
      img.src = nativeDownloadUrl(call, downloads.get(file)); container.append(img); shownImages.add(file);
    };
    if (call.preview) {
      for (const [name, value] of [['Return value', call.preview.return_value], ...Object.entries(call.preview.modified_inputs).map(([k,v]) => ['Modified input: '+k,v])]) {
        section.append(nativeText('h4', name));
        if (value.encoding === 'json') section.append(nativeText('p', value.value === null ? 'None' : String(value.value)));
        else nativeRenderValue(section, value, image);
      }
      if (call.preview.produced_files.length) {
        section.append(nativeText('h4', 'Produced files'));
        for (const file of call.preview.produced_files) {
          const download = downloads.get(file.file);
          if (download && !shownFiles.has(file.file)) nativeRenderDownload(section, call, download, file.name);
          shownFiles.add(file.file); image(section, file.file);
        }
      }
      if (call.preview.return_value.encoding === 'json' && call.preview.return_value.value === null && !Object.keys(call.preview.modified_inputs).length && !call.preview.produced_files.length) section.append(nativeText('p', 'Completed without a data result.'));
    }
    const remaining = (call.downloads || []).filter(d => !shownFiles.has(d.filename));
    if (remaining.length) section.append(nativeText('h4', 'Downloads'));
    for (const download of remaining) nativeRenderDownload(section, call, download, download.label);
    container.append(section);
  }
}
selectAgentMode(sessionStorage.getItem('agent.mode') || 'research');

function nativeDownloadUrl(call, download) {
  return `/api/v1/sessions/${nativeView.session.session_id}/revisions/${call.revision_id}/scientific-artifacts/${download.handle}`;
}
function nativeRenderDownload(container, call, download, label) {
  const link = nativeText('a', label); link.href = nativeDownloadUrl(call, download); link.download = download.filename;
  const line = document.createElement('p'); line.append(link); container.append(line);
}
function nativeRenderValue(container, value, image) {
  container.append(nativeText('p', `${value.type}${value.shape ? ' · ' + value.shape.join(' × ') : ''}${value.dtype ? ' · ' + value.dtype : ''}`, 'muted small'));
  if (value.encoding === 'matplotlib') { image(container, value.file); container.append(nativeText('p', value.limitation, 'muted small')); }
  if (value.encoding === 'r') {
    container.append(nativeText('p', `R type: ${value.r_type}; classes: ${(value.classes || []).join(', ')}${value.slots?.length ? '; slots: ' + value.slots.join(', ') : ''}`, 'muted small'));
    if (value.names?.length) container.append(nativeText('p', 'Names: ' + value.names.join(', '), 'muted small'));
  }
  if (['dataframe','series'].includes(value.encoding) && value.preview) {
    const data = JSON.parse(value.preview), table = document.createElement('table');
    const header = document.createElement('tr');
    for (const label of ['Index', ...(data.columns || [data.name || 'Value'])]) header.append(nativeText('th', String(label)));
    table.append(header);
    data.data.forEach((values, i) => { const row = document.createElement('tr'); for (const item of [data.index[i], ...(Array.isArray(values) ? values : [values])]) row.append(nativeText('td', item === null ? 'null' : String(item))); table.append(row); });
    container.append(table);
  } else if (value.preview !== undefined) container.append(nativeText('pre', typeof value.preview === 'string' ? value.preview : JSON.stringify(value.preview, null, 2)));
  if (value.items) { for (const [i, item] of value.items.entries()) { container.append(nativeText('h5', value.encoding === 'dict' ? String(item.key.value ?? i) : String(i))); nativeRenderValue(container, value.encoding === 'dict' ? item.value : item, image); } }
  if (value.encoding === 'json') container.append(nativeText('p', value.value === null ? 'None' : String(value.value)));
  if (value.length !== undefined) container.append(nativeText('p', `${value.length} members; full values are saved.`, 'muted small'));
}
