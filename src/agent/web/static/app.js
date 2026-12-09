"use strict";

const THEME_KEY = "agent.web.theme.v1";
function restoreTheme() {
  try {
    return localStorage.getItem(THEME_KEY) === "dark" ? "dark" : "light";
  } catch (_) { return "light"; }
}
document.documentElement.dataset.theme = restoreTheme();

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
const inlineActivity = element("inline-activity");
const state = {
  session: null, models: [], activeTurn: null, submission: null, initializing: true,
  reasoningEfforts: new Map(),
  durableTurnIds: new Set(),
  posting: false, opening: false, timer: null, epoch: 0, pollEpoch: 0,
  viewedRevisionId: null, revision: null, revisionEpoch: 0,
  artifactUrl: null, artifactEpoch: 0,
  attachments: [], attachmentSession: null, restoringAttachments: false,
  attachmentPicker: "attachment", referenceQuestion: null,
  resources: [], resourcesEnabled: false, uploadMaxBytes: null, upload: null,
  selectedResourceIds: [],
  parameterEditor: null, parameterRequest: null, clusterRefinementDraft: null, requestOptions: null, optionsEpoch: 0,
  fastqMembers: [], fastqCompletion: null,
  inputSets: [],
  scientificFiles: new Map(),
  artifactPreview: false, pendingArtifactRefresh: false,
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
  const list = element("recent-sessions");
  const current = state.session?.session_id;
  const key = JSON.stringify([rows, current]);
  if (list.renderKey !== key) {
    const focused = list.contains(document.activeElement) ? document.activeElement.value : null;
    const entry = rows.find(row => row.id === current) || rows[0];
    list.replaceChildren(...rows.map(row => {
      const button = document.createElement("button");
      button.type = "button";
      button.value = row.id;
      button.tabIndex = row === entry ? 0 : -1;
      button.setAttribute("role", "menuitemradio");
      button.setAttribute("aria-checked", String(row.id === current));
      button.disabled = state.opening || state.posting;
      button.title = row.label;
      const details = document.createElement("span"); details.className = "recent-details";
      const title = document.createElement("span"); title.className = "recent-title";
      title.textContent = row.label; title.lang = "";
      const identity = document.createElement("code"); identity.textContent = row.id.slice(0, 8);
      identity.title = row.id;
      details.append(title, identity);
      button.append(details);
      return button;
    }));
    if (focused) Array.from(list.children).find(button => button.value === focused)?.focus({preventScroll: true});
    list.renderKey = key;
  }
  list.hidden = !rows.length;
  element("recent-empty").hidden = !!rows.length;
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
    viewedRevisionId: state.session && state.viewedRevisionId !== presentedActiveRevision(state.session) ? state.viewedRevisionId : null,
    workspacePanel: element("research-layout").dataset.panel,
  };
  if (localSubmission()) value.submission = state.submission;
  if (state.reasoningEfforts.size) value.reasoningEfforts = Object.fromEntries(state.reasoningEfforts);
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
    throw new ApiError("CONNECTION_UNAVAILABLE", UI_CATALOG.en["error.unreachable"]);
  }
  let data;
  try { data = await response.json(); } catch (_) {
    throw new ApiError("RESPONSE_UNAVAILABLE", UI_CATALOG.en["error.unreadable"], response.status);
  }
  if (!response.ok) {
    const error = data && data.error;
    throw new ApiError(error && error.code || "HTTP_ERROR",
      error && error.message || chromeMessage("error.genericRequest"), response.status);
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
  bindLocaleText(banner, state.session?.language, locale => error ? publicErrorMessage(error, locale) : "");
  banner.hidden = !error;
}

function terminal(turn) {
  return Boolean(turn.response) || TERMINAL_STATES.has(turn.status);
}

function checkpointText(turn) {
  const wording = chromeMessage;
  return `${wording("conversation.turn")} ${turn.turn_id} · ${statusLabel(wording, turn.status, turn.response?.kind,
    turn.revision_id, turn.run_id, turn.steps)}${turn.profile_id ? ` · ${turn.profile_id}` : ""}`;
}

function shortIdentity(value) {
  // Compact labels are display only; requests and expanded metadata keep full IDs.
  return value.length > 16 ? `${value.slice(0, 8)}…${value.slice(-4)}` : value;
}

// Construct only text and the supported formatting elements. Historical and live
// answers use the same projection; researcher messages retain their literal text.
function assistantText(text, language) {
  const body = document.createElement("div");
  body.className = "message-text";
  body.lang = language;
  const inline = (node, value) => {
    const tokens = /\\([\\*`])|(`+)(?!`)(.+?)\2(?!`)|\*\*(?=\S)((?:\\.|[^*\\]|\*(?!\*))+?)\*\*/g;
    let end = 0;
    for (const match of value.matchAll(tokens)) {
      node.append(document.createTextNode(value.slice(end, match.index)));
      if (match[1]) node.append(document.createTextNode(match[1]));
      else {
        const span = document.createElement(match[2] ? "code" : "strong");
        if (match[2]) span.textContent = match[3];
        else inline(span, match[4]);
        node.append(span);
      }
      end = match.index + match[0].length;
    }
    node.append(document.createTextNode(value.slice(end)));
  };
  let block = null;
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) { block = null; continue; }
    const marker = /^\s*(?:([-*+])|(\d{1,9})[.)])\s+(.*)$/.exec(line);
    const tag = marker ? (marker[1] ? "ul" : "ol") : "p";
    if (block?.localName !== tag) {
      block = document.createElement(tag);
      if (tag === "ol" && marker[2] !== "1") block.start = Number(marker[2]);
      body.append(block);
    } else if (!marker) block.append(document.createTextNode("\n"));
    if (marker) {
      const item = document.createElement("li");
      inline(item, marker[3]); block.append(item);
    } else inline(block, line);
  }
  return body;
}

function messageNode(label, text, className, contentLanguage = "") {
  const message = document.createElement("div");
  message.className = `message ${className}`;
  const title = document.createElement("div");
  title.className = "message-label";
  title.textContent = label;
  if (className === "assistant") title.lang = "en";
  title.prepend(element(className === "user" ? "researcher-mark" : "agent-mark").content.cloneNode(true));
  let content;
  if (className === "assistant") content = assistantText(text, contentLanguage);
  else {
    content = document.createElement("p");
    content.className = "message-text";
    content.lang = contentLanguage;
    content.textContent = text;
  }
  message.append(title, content);
  return message;
}

function guidanceNode(guidance, language, contentLanguage = "") {
  const section = document.createElement("section");
  const wording = (id) => uiMessage(language, id);
  section.className = "guidance";
  const heading = document.createElement("h3");
  heading.textContent = wording("guidance.title");
  section.append(heading);
  for (const candidate of guidance.candidates) {
    const card = document.createElement("div");
    card.className = "guidance-candidate";
    card.dataset.candidateId = candidate.candidate_id;
    const title = document.createElement("h4");
    title.textContent = `${wording("guidance.option")} ${candidate.option}`;
    const rationale = document.createElement("p");
    rationale.lang = contentLanguage;
    rationale.textContent = candidate.text;
    card.append(title, rationale);
    const readiness = candidate.readiness;
    const fields = readiness ? [
      ["guidance.readiness", readiness.readiness], ["guidance.registered", readiness.capability_registered],
      ["guidance.requestScope", readiness.request_scope], ["guidance.evidenceHandles", readiness.accepted_evidence_handles.join(", ")],
      ["guidance.requiredPorts", readiness.required_ports_without_supplied_request_source.join(", ")],
      ["guidance.requiredParameters", readiness.required_scientific_parameters.join(", ")],
      ["guidance.explicitInputs", readiness.explicit_request_source_choices.join(", ")],
    ].filter(([, value]) => value !== "" && value != null) : [];
    const limits = (candidate.limitations || []).filter(value => value.trim() && value.trim() !== candidate.text.trim());
    if (fields.length || limits.length || candidate.base_revision_id || candidate.capability && !candidate.text.includes(candidate.capability)) {
      const details = document.createElement("details");
      details.dataset.detailKey = `candidate:${candidate.candidate_id}`;
      const summary = document.createElement("summary");
      summary.dataset.actionKey = `candidate-details:${candidate.candidate_id}`;
      bindMessage(summary, fields.length ? "guidance.planPreparation" : "guidance.planNotes", language);
      details.append(summary);
      if (candidate.capability && !candidate.text.includes(candidate.capability)) {
        const method = document.createElement("code"); method.textContent = candidate.capability; details.append(method);
      }
      if (limits.length) details.append(textList(limits));
      if (candidate.base_revision_id) details.append(bindMessage(document.createElement("p"), "guidance.historical", language, {id: candidate.base_revision_id}));
      if (fields.length) {
        const rows = document.createElement("dl"); rows.className = "revision-summary";
        rows.append(...summaryRows(fields, language)); details.append(rows);
      }
      card.append(details);
    }
    const action = document.createElement("button");
    action.className = "guidance-select";
    action.dataset.originTurnId = candidate.origin_turn_id;
    action.dataset.actionKey = `guidance:${candidate.candidate_id}`;
    action.type = "button";
    action.textContent = wording("guidance.start");
    action.addEventListener("click", () => {
      submitRequest(`${action.textContent} · ${title.textContent}`, candidate.origin_turn_id, null,
        {origin_turn_id: candidate.origin_turn_id, candidate_id: candidate.candidate_id});
    });
    card.append(action);
    section.append(card);
  }
  if (guidance.limitations.length) {
    const details = document.createElement("details");
    const label = document.createElement("summary"); label.textContent = wording("guidance.guidanceScope");
    details.append(label, textList(guidance.limitations)); section.append(details);
  }
  return section;
}

function textList(values) {
  const list = document.createElement("ul");
  list.className = "compact-list";
  list.lang = "";
  for (const value of values || []) {
    const item = document.createElement("li");
    item.textContent = value;
    list.append(item);
  }
  return list;
}

function summaryRows(rows, language) {
  const nodes = [];
  for (const [label, value] of rows) {
    const name = document.createElement("dt");
    bindMessage(name, label, language);
    const content = document.createElement("dd");
    if (value == null) bindMessage(content, "status.unavailable", language);
    else content.textContent = String(value);
    nodes.push(name, content);
  }
  return nodes;
}

function formatBytes(bytes, language) {
  if (!Number.isSafeInteger(bytes) || bytes < 0) return "";
  const units = ["B", "KiB", "MiB", "GiB"];
  const index = bytes ? Math.min(3, Math.floor(Math.log(bytes) / Math.log(1024))) : 0;
  const number = bytes / 1024 ** index;
  const formatted = language ? new Intl.NumberFormat(displayLocale(language), {maximumFractionDigits: 1}).format(number)
    : Number(number.toFixed(1));
  return `${formatted} ${units[index]}`;
}

function resultLabel(revisionId) {
  const revisions = state.session?.revisions || [];
  const index = revisions.findIndex((r) => r.revision_id === revisionId);
  const language = state.session?.language;
  return index < 0 ? uiMessage(language, "results.resultOutsideAvailableHistory")
    : `${uiMessage(language, "results.item")} ${revisions[index].number ?? index + 1}`;
}

function showWorkspacePanel(panel, focus = false) {
  const layout = element("research-layout");
  if (layout.dataset.panel === panel) return;
  layout.dataset.panel = panel;
  element("show-conversation").setAttribute("aria-pressed", String(panel === "conversation"));
  element("show-results").setAttribute("aria-pressed", String(panel === "results"));
  if (element("show-results").offsetWidth) fadeIn(element(panel === "results" ? "scientific-panel" : "conversation-panel"), 175);
  if (focus) focusWorkspacePanel(panel);
  saveConveniences();
}

function resizeComposer() {
  const input = element("utterance");
  if (!input.value) {
    input.style.height = "";
    return;
  }
  // Measure from the minimum height so scrollHeight also reflects deletions.
  const scrollTop = input.scrollTop;
  input.style.height = "0px";
  input.style.height = `${input.scrollHeight}px`;
  input.scrollTop = scrollTop;
}

function setComposerDraft(value) {
  element("utterance").value = value;
  resizeComposer();
}

function setupComposerResize() {
  let width;
  new ResizeObserver(([entry]) => {
    if (entry.contentRect.width === width) return;
    width = entry.contentRect.width;
    resizeComposer();
  }).observe(element("conversation-panel"));
}

function setupWorkspaceSplit() {
  const layout = element("research-layout"), splitter = element("workspace-splitter");
  const history = element("conversation-history");
  const WORKSPACE_SPLIT_KEY = "agent.web.workspace-split.v1";
  let preference = 58, current = 58, minimum, maximum, restoreDragPosition;
  try {
    const saved = Number(localStorage.getItem(WORKSPACE_SPLIT_KEY));
    if (saved >= 25 && saved <= 75) preference = saved;
  } catch (_) {}
  function captureReadingPosition() {
    if (!history.scrollTop) return null;
    if (history.scrollHeight - history.clientHeight - history.scrollTop <= 1) {
      return () => { history.scrollTop = history.scrollHeight; };
    }
    const viewport = history.getBoundingClientRect();
    let anchor, offset;
    for (const turn of history.children) {
      if (!turn.dataset.turnId) continue;
      const {top, bottom} = turn.getBoundingClientRect();
      if (top >= viewport.bottom) break;
      if (bottom <= viewport.top) continue;
      anchor = turn;
      offset = top - viewport.top;
      if (offset >= 0) break;
    }
    return () => {
      if (anchor && history.contains(anchor)) {
        history.scrollTop += anchor.getBoundingClientRect().top - history.getBoundingClientRect().top - offset;
      }
    };
  }
  function resize(value, restoreReadingPosition) {
    const width = layout.clientWidth;
    if (!width || matchMedia("(max-width: 900px)").matches) return;
    minimum = Math.max(25, 100 * 420 / width);
    maximum = Math.min(75, 100 - 100 * 360 / width);
    current = Math.min(maximum, Math.max(minimum, value));
    layout.style.setProperty("--results-width", current + "%");
    for (const [attribute, percent] of [["min", minimum], ["max", maximum], ["now", current]]) {
      splitter.setAttribute("aria-value" + attribute, percent.toFixed(2));
    }
    restoreReadingPosition?.();
  }
  function resizeFromInput(value, restoreReadingPosition) {
    resize(value, restoreReadingPosition);
    preference = current;
    try { localStorage.setItem(WORKSPACE_SPLIT_KEY, String(current)); } catch (_) {}
  }
  new ResizeObserver(() => resize(preference)).observe(layout);
  splitter.addEventListener("pointerdown", event => {
    if (event.button !== 0 || !event.isPrimary) return;
    restoreDragPosition = captureReadingPosition();
    splitter.setPointerCapture(event.pointerId);
    splitter.dataset.dragging = "";
  });
  splitter.addEventListener("pointermove", event => {
    if (splitter.hasPointerCapture(event.pointerId)) {
      resizeFromInput(100 * (event.clientX - layout.getBoundingClientRect().left) / layout.clientWidth, restoreDragPosition);
    }
  });
  splitter.addEventListener("lostpointercapture", () => {
    restoreDragPosition = null;
    delete splitter.dataset.dragging;
  });
  splitter.addEventListener("keydown", event => {
    const delta = event.shiftKey ? 5 : 1;
    const values = {ArrowLeft: current - delta, ArrowRight: current + delta, Home: minimum, End: maximum};
    if (!Object.hasOwn(values, event.key)) return;
    event.preventDefault();
    resizeFromInput(values[event.key], captureReadingPosition());
  });
}

function placePaneControls(compact) {
  const nav = document.querySelector(".workspace-switch");
  for (const [id, header] of [["result-navigation", ".results-heading"], ["history-notice", ".conversation .section-heading"]]) {
    (compact ? nav : document.querySelector(header)).append(element(id));
  }
}

function focusWorkspacePanel(panel) {
  element(panel === "results" ? "scientific-details" : "utterance").focus({ preventScroll: true });
}

function renderResultNavigation() {
  const hasResults = state.session?.revisions.some(revision => revisionIsPresentable(state.session, revision)) ?? false;
  element("research-layout").classList.toggle("has-results", hasResults);
  element("result-navigation").hidden = !hasResults;
}

function showResult(revisionId) {
  showWorkspacePanel("results");
  element("artifact-panel").open = true;
  loadRevision(revisionId);
  element("scientific-details").focus({ preventScroll: true });
}

function renderRevisionHistory() {
  const revisions = state.session ? state.session.revisions.filter(revision => revisionIsPresentable(state.session, revision)) : [];
  const currentRevision = presentedActiveRevision(state.session);
  const language = state.session?.language;
  const current = uiMessage(language, "results.current");
  element("result-choice").disabled = !revisions.length;
  element("result-choice").replaceChildren(...revisions.map((revision, index) => {
    const option = document.createElement("option");
    option.value = revision.revision_id;
    const primary = `${uiMessage(language, "results.item")} ${revision.number ?? index + 1}`;
    const secondary = revision.revision_id === currentRevision ? current : "";
    option.dataset.selectionPrimary = primary;
    option.dataset.selectionSecondary = secondary;
    option.dataset.selectionDescription = revision.outputs[0] || "";
    option.textContent = [primary, secondary, option.dataset.selectionDescription].filter(Boolean).join(" · ");
    return option;
  }));
  element("result-choice").value = state.viewedRevisionId || currentRevision || "";

}

function clearArtifactView() {
  state.artifactEpoch += 1;
  if (state.artifactUrl) URL.revokeObjectURL(state.artifactUrl);
  state.artifactUrl = null;
  const viewer = element("artifact-viewer");
  if (viewer.open) viewer.close();
  state.artifactPreview = false;
  state.pendingArtifactRefresh = false;
  element("figure-loading").hidden = true;
  element("figure-full-size").hidden = true;
  element("figure-content").hidden = true;
  element("figure-content").removeAttribute("src");
  element("artifact-view-error").hidden = true;
}

function clearRevisionView() {
  state.revisionEpoch += 1;
  state.revision = null;
  state.viewedRevisionId = null;
  const wording = (id) => uiMessage(state.session?.language, id);
  element("result-method").textContent = wording("results.title");
  clearArtifactView();
  element("revision-view").hidden = true;
  element("scientific-empty").hidden = false;
  delete element("scientific-empty").dataset.localeText;
  bindMessage(element("scientific-empty"), "results.empty", state.session?.language);
  updateControls();
}

async function loadRevision(revisionId, read = null) {
  if (!state.session) return;
  if (state.revision?.revision_id === revisionId) return;
  const sessionId = state.session.session_id;
  const epoch = state.epoch;
  const revisionEpoch = ++state.revisionEpoch;
  if (state.viewedRevisionId !== revisionId) element("scientific-panel").scrollTop = 0;
  state.revision = null;
  state.viewedRevisionId = revisionId;
  state.artifactPreview = false;
  element("result-choice").value = revisionId;
  element("result-choice").refreshSelection?.();
  renderResultNavigation();
  saveConveniences();
  clearArtifactView();
  if (!read) {
    element("revision-view").hidden = true;
    element("scientific-empty").hidden = false;
    delete element("scientific-empty").dataset.localeText;
    bindMessage(element("scientific-empty"), "results.loadingResults", state.session.language);
    updateControls();
  }
  try {
    if (read?.error) throw read.error;
    const revision = read ? read.revision : await api(revisionPath(sessionId, revisionId));
    if (epoch !== state.epoch || revisionEpoch !== state.revisionEpoch) return;
    state.revision = revision;
    renderRevision(revision);
    renderResultSelection();
  } catch (error) {
    if (epoch !== state.epoch || revisionEpoch !== state.revisionEpoch) return;
    state.revision = null;
    clearArtifactView();
    element("revision-view").hidden = true;
    element("scientific-empty").hidden = false;
    delete element("scientific-empty").dataset.presentationText;
    bindLocaleText(element("scientific-empty"), state.session.language,
      locale => `${error.code || "RESULT_UNAVAILABLE"}: ${publicErrorMessage(error, locale)}`);
  }
  updateControls();
}

function renderRevisionContext(revision) {
  const outputs = revision.outputs.filter(name => !revision.retained_outputs.includes(name));
  element("result-title").lang = "";
  const names = outputs.map(name => {
    const group = revision.result_groups?.find(g => g.outputs.some(output => output.name === name));
    return group?.label === name ? toolTitle(group.tool, state.session?.language, name) : name;
  });
  element("result-title").textContent = names.join(" · ") || state.session.conversation_title || resultLabel(revision.revision_id);

}

function renderResultMethods(revision, wording) {
  const steps = new Map((revision.steps || []).map((step) => [step.step_id, step]));
  const origins = {
    accepted_argument: "results.acceptedArgument", accepted_effective: "results.acceptedAndEffective",
    recorded_effective: "results.recordedEffectiveValue", recorded_invocation: "results.recordedInvocation",
    automatic: "results.selectedByAsw", retained_fitted: "results.retainedFittedValue",
    explicit: "results.explicitValue", native_default: "results.recordedNativeDefault",
    agent_selected: "results.selectedByAgent", target_count: "clustering.targetStrategy",
  };
  const contextLabels = {n_cells: "results.cells", n_features: "results.features", n_peaks: "results.peaks",
    input_barcodes: "results.qcInputBarcodes", output_barcodes: "results.qcRetainedBarcodes",
    n_branches: "results.nBranches", levels_reached: "results.levelsReached", terminal_populations: "results.terminalPopulations",
    method: "editor.annotationMethod", marker_reference: "editor.markerReference", activity_function: "editor.geneActivityFunction",
    activity_use_x: "editor.geneActivityUseX", search_method: "clustering.strategy",
    target_count: "clustering.targetCount", actual_count: "clustering.actualCount",
    trial_count: "clustering.trials", target_status: "clustering.matchStatus"};
  const scope = element("methods-scope");
  bindLocaleText(scope, state.session?.language, locale => uiMessage(locale, "results.executionStepsForThisRevision")
    + (revision.parent_revision_id ? " · " + uiMessage(locale, "results.parentMethods") : ""));
  const methods = [];
  for (const method of revision.methods || []) {
    const step = steps.get(method.step_id);
    if (!step) continue;
    const operation = step.tool_name === "call_scATAC_peaks" ? "MACS3 callpeak" : step.function_name || step.tool_name;
    const item = document.createElement("li");
    item.dataset.stepId = step.step_id;
    const disclosure = document.createElement("details");
    const summary = document.createElement("summary");
    bindLocaleText(summary, state.session?.language, locale =>
      operation + " · " + stepStatusText(step.status, id => uiMessage(locale, id)));
    disclosure.append(summary);
    const values = document.createElement("dl"); values.className = "step-parameters";
    for (const [key, value] of Object.entries(method.context)) {
      const label = document.createElement("dt");
      if (contextLabels[key]) label.dataset.presentationText = contextLabels[key];
      if (contextLabels[key]) bindMessage(label, contextLabels[key], state.session?.language);
      else label.textContent = readableLabel(key);
      const row = document.createElement("dd");
      const message = key === "search_method" ? {
        binary_search: "clustering.binarySearch", direct_native_count: "clustering.directCount"
      }[value] : key === "target_status" ? {
        selected: "clustering.matched", unmatched: "clustering.unmatched", candidate_accepted: "clustering.candidateAccepted"
      }[value] : null;
      if (message) bindMessage(row, message, state.session?.language);
      else row.textContent = String(value);
      if (message) row.dataset.presentationText = message;
      values.append(label, row);
    }
    for (const parameter of method.parameters) {
      const label = document.createElement("dt"); label.textContent = parameter.name;
      const row = document.createElement("dd");
      const value = document.createElement("code"); value.textContent = JSON.stringify(parameter.value);
      const origin = document.createElement("span"); origin.className = "muted small";
      if (origins[parameter.origin]) origin.dataset.presentationText = origins[parameter.origin];
      if (origins[parameter.origin]) bindMessage(origin, origins[parameter.origin], state.session?.language);
      else origin.textContent = parameter.origin;
      row.append(value, origin);
      if (Object.hasOwn(parameter, "accepted_argument")) {
        const accepted = document.createElement("span"); accepted.className = "accepted-argument muted small";
        bindLocaleText(accepted, state.session?.language, locale => uiMessage(locale, "results.acceptedArgument") + " · " + JSON.stringify(parameter.accepted_argument));
        row.append(accepted);
      }
      values.append(label, row);
    }
    if (!method.parameters.length) {
      const missing = document.createElement("p"); missing.className = "muted small";
      bindMessage(missing, "results.noParametersRecordedForThisStep", state.session?.language);
      disclosure.append(missing);
    }
    if (values.childElementCount) disclosure.append(values);
    item.append(disclosure); methods.push(item);
  }
  element("result-operations").replaceChildren(...methods);
}

function renderRevision(revision) {
  const wording = (id) => uiMessage(state.session?.language, id);
  element("scientific-empty").hidden = true;
  element("revision-view").hidden = false;
  renderRevisionContext(revision);
  renderResultMethods(revision, wording);
  const link = element("evidence-download");
  link.href = "/api/v1" + revisionPath(state.session.session_id, revision.revision_id) + "/evidence-report";
  bindMessage(link.querySelector("[data-download-caption]"), "evidence.downloadReport", state.session?.language);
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
  return level === "final" ? uiMessage(language, "figure.finalAnnotation")
    : uiMessage(language, "progress.level", {level});
}

function figureTitles(artifacts, language) {
  const names = new Map(), counts = new Map();
  const wording = (id) => uiMessage(language, id);
  for (const artifact of artifacts) {
    const kind = artifact.figure?.kind || artifact.source_step?.figure_kind;
    if (artifact.artifact_type !== "analysis_figure" && !kind) continue;
    const figure = artifact.figure;
    const details = [];
    if (figure?.annotation_level != null) details.push(annotationLevelLabel(figure.annotation_level, language));
    const fields = figure?.sources?.filter(source => source.role === "categories")
      .map(source => source.field?.replace(/^(result|source):/, "")).filter(Boolean) || [];
    if (fields.length) details.push([...new Set(fields)].join(" / "));
    if (figure?.activity?.genes?.length === 1) details.push(figure.activity.genes[0]);
    const layouts = {umap: "UMAP", tsne: "t-SNE"};
    const layout = kind?.split("_").find(part => Object.hasOwn(layouts, part));
    const method = details.length && layout ? layouts[layout]
      : kind ? readableLabel(kind, language) : wording("figure.analysisFigure");
    const name = artifact.source_step?.sequence_view?.title || [method, ...details].join(" · ");
    names.set(artifact.handle, name);
    counts.set(name, (counts.get(name) || 0) + 1);
  }
  for (const artifact of artifacts) {
    const name = names.get(artifact.handle);
    if (name && (!(artifact.figure || artifact.source_step?.figure_kind) || counts.get(name) > 1)) {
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

function figureSourceUrl(sessionId, artifact) {
  const path = artifact.source_step?.figure_kind ? scientificArtifactPath : artifactPath;
  return `/api/v1${path(sessionId, artifact.revision_id, artifact.handle, artifact.turn_id)}`;
}

function inspectFigureButton(figureName, language, inspect) {
  const button = document.createElement("button");
  button.type = "button"; button.className = "secondary inspect-figure";
  bindMessage(button, "figure.inspectAction", language);
  bindMessageLabel(button, "figure.inspectAction", language, {},
    locale => ": " + (typeof figureName === "function" ? figureName(locale) : figureName));
  button.setAttribute("aria-haspopup", "dialog");
  button.addEventListener("click", () => {
    button.focus({preventScroll: true});
    inspect();
  });
  return button;
}

function artifactInspectButton(sessionId, artifact, title, language) {
  const button = inspectFigureButton(title, language, () => viewArtifact(sessionId, artifact.revision_id, artifact, title));
  button.dataset.artifactHandle = artifact.handle;
  return button;
}

function resultFigureGallery(artifacts, language = null,
  figureName = (artifact, locale) => figureTitles(artifacts, locale).get(artifact.handle) || artifact.title) {
  if (!artifacts.length) return null;
  const section = document.createElement("section"); section.className = "result-figures";
  const heading = document.createElement("h3"); bindMessage(heading, "figure.figures", language);
  section.append(heading);
  const overlays = artifacts.filter((a) => a.figure.kind === "annotation_umap" && a.figure.annotation_level != null);
  const levels = new Set(overlays.map((a) => a.figure.annotation_level));
  const choices = new Map(overlays.map((a) =>
    [a.handle, levels.size === overlays.length ? String(a.figure.annotation_level) : a.handle]));
  const selected = overlays.find((a) => a.figure.annotation_level === "final") || overlays[0];
  const overlayCards = [];
  if (overlays.length > 1) {
    const label = document.createElement("label");
    label.append(bindMessage(document.createElement("span"), "figure.annotationLevel", language), " ");
    const select = document.createElement("select");
    bindMessageLabel(select, "figure.annotationLevel", language);
    for (const artifact of overlays) {
      const option = document.createElement("option"); option.value = choices.get(artifact.handle);
      bindLocaleText(option, language, locale => figureName(artifact, locale));
      select.append(option);
    }
    select.value = choices.get(selected.handle);
    select.addEventListener("change", event => {
      for (const [card, handle] of overlayCards) {
        const visible = choices.get(handle) === select.value;
        if (event.isTrusted && visible && card.hidden) fadeIn(card, 140);
        card.hidden = !visible;
      }
    });
    label.append(select); section.append(label);
  }
  // Serialize requests within this gallery. A pending request for a previous
  // Revision must not delay the current gallery's first preview.
  const sessionId = state.session.session_id;
  let nextPreview = Promise.resolve();
  for (const artifact of artifacts) {
    const card = document.createElement("figure");
    const title = document.createElement("h4");
    const name = locale => figureName(artifact, locale);
    const image = document.createElement("img"); image.className = "analysis-figure";
    image.loading = "lazy";
    bindLocaleText(title, language, locale => (image.alt = name(locale)));
    const url = figureSourceUrl(sessionId, artifact);
    if (artifact.source_step?.figure_kind) {
      image.loading = "eager";
      nextPreview = nextPreview.then(() => loadScientificPreview(image, url));
    } else image.src = url;
    const header = document.createElement("div"); header.className = "figure-tools";
    header.append(title, artifactInspectButton(sessionId, artifact, name, language));
    image.addEventListener("error", () => {
      image.hidden = true;
      card.append(bindMessage(document.createElement("p"), "figure.previewUnavailable", language));
    }, {once: true});
    if (overlays.length > 1 && choices.has(artifact.handle)) {
      overlayCards.push([card, artifact.handle]); card.hidden = artifact.handle !== selected.handle;
    }
    card.append(header, image); section.append(card);
  }
  return section;
}

function sequenceResultGallery(revision, language, figureName) {
  const toolNames = ["interpret_regulatory_sequences", "annotate_regulatory_motifs"];
  const groups = revision.result_groups || [];
  const attribution = groups.find(group => group.tool === toolNames[0]);
  const motif = groups.find(group => group.tool === toolNames[1]);
  if (!attribution && !motif) return null;

  const wording = id => uiMessage(language, id);
  const make = (tag, label, cls) => {
    const node = document.createElement(tag);
    if (label) node.textContent = label;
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
    if (!fact) throw new Error(wording("sequence.missingDetail"));
    return fact.value;
  };
  const imageUrl = (group, fields) => `/api/v1${evidencePath}/sequence-image?${query(group, fields)}`;
  const root = make("section", null, "sequence-results");
  const controls = make("div", null, "sequence-controls");
  const dna = make("select"), group = make("select");
  const dnaField = selectField(wording("sequence.dnaRecord"), dna);
  const groupField = selectField(wording("sequence.cellGroup"), group);
  controls.append(dnaField, groupField);
  const tabs = make("div", null, "sequence-tabs");
  const viewNames = [
    ...(attribution ? [["attribution", wording("sequence.attribution")]] : []),
    ...(motif ? [["motifs", wording("sequence.motifMatches")]] : []),
  ];
  let mode = motif ? "motifs" : "attribution";
  let profiles = [], motifProfiles = [], request = 0;
  const content = make("div", null, "sequence-content");
  const stateText = make("p", wording("sequence.loadingAcceptedSequenceResults"), "muted small");
  root.append(make("h3", wording("sequence.regulatorySequenceResults")), controls, tabs, stateText, content);
  const buttons = new Map(viewNames.map(([key, label]) => {
    const button = make("button", label, "secondary");
    button.type = "button";
    button.addEventListener("click", () => {
      if (mode === key) return;
      mode = key; refreshGroups(); render();
    });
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
    const name = locale => provided ? figureName(provided, locale) || title : title;
    const heading = bindLocaleText(make("strong"), language, name);
    const url = provided
      ? `/api/v1${scientificArtifactPath(sessionId, provided.revision_id, provided.handle, provided.turn_id)}`
      : imageUrl(owner, {view_id: viewId});
    const link = make("a", wording("sequence.downloadPng"));
    link.href = provided ? url : imageUrl(owner, {view_id: viewId, download: "true"});
    link.download = provided?.filename || "attribution-view.png";
    const links = make("span", null, "sequence-figure-links");
    links.append(inspectFigureButton(name, language,
      () => openFigureViewer(url, name, Boolean(provided))), link);
    if (provided && viewId) {
      const rebuild = make("a", wording("sequence.rebuildView"));
      rebuild.href = imageUrl(owner, {view_id: viewId});
      rebuild.target = "_blank";
      rebuild.rel = "noopener";
      links.append(rebuild);
    }
    caption.append(heading, links);
    image.alt = heading.textContent;
    image.addEventListener("error", () => {
      image.hidden = true;
      figure.append(make("p", wording("sequence.thisSavedFigureIsUnavailable"), "muted small"));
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
      status.textContent = wording("sequence.noMatches");
      return;
    }

    let offset = 0;
    const pages = async () => {
      const data = await detail(motif, "motif_matches", {candidate: row.id, limit: "8", offset: String(offset)});
      if (token !== request || !panel.isConnected) return;
      status.textContent = `${offset+1}–${offset+data.records.length} / ${data.total_records} · ${wording("sequence.nativeReportOrder")}`;
      results.tabIndex = 0;
      const table = make("table"); table.setAttribute("aria-label", row.id);
      const head = make("thead"), headers = make("tr");
      for (const label of [wording("sequence.tfAndAccession"), wording("sequence.pValue"), wording("sequence.eValue"), wording("sequence.qValue"), wording("sequence.overlap")]) {
        const th = make("th", label); th.scope = "col"; headers.append(th);
      }
      head.append(headers);
      const tbody = make("tbody");
      const rowButtons = [];
      const inspect = (match, selected) => {
        if (selected.getAttribute("aria-pressed") === "true") return;
        rowButtons.forEach(button => button.setAttribute("aria-pressed", String(button === selected)));
        preview.replaceChildren(make("strong", `${match.tf || match.accession} · ${match.accession}`),
          make("p", `${wording("sequence.alignedSequenceSegment")} ${span(match.aligned_sequence_span)} · ${overlaps(match.aligned_genomic_overlap)}`),
          make("p", `${wording("sequence.tomtomOrientation")} ${match.orientation} · ${wording("sequence.optimalOffset")} ${match.optimal_offset} · Q ${match.q_value}`));
        if (match.alignment_available) {
          const image = make("img");
          image.alt = `${match.accession} ${wording("sequence.nativeTomtomAlignment")}`;
          image.src = imageUrl(motif, {alignment: match.order});
          const download = make("a", wording("sequence.downloadNativeAlignment"));
          download.href = imageUrl(motif, {alignment: match.order, download: "true"});
          const inspectImage = inspectFigureButton(image.alt, language, () =>
            openFigureViewer(image.src, image.alt));
          const links = make("span", null, "sequence-figure-links");
          links.append(inspectImage, download);
          preview.append(image, links);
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
      for (const [label, direction, disabled] of [[wording("sequence.previous"), -8, offset === 0],
          [wording("sequence.next"), 8, offset+data.records.length >= data.total_records]]) {
        const button = make("button", label, "secondary");
        button.type = "button"; button.disabled = disabled;
        button.addEventListener("click", () => { offset += direction; pages().catch(showDetailError); });
        pager.append(button);
      }
      results.replaceChildren(table, pager);
      if (data.records.length) inspect(data.records[0], rowButtons[0]);
    };
    const showDetailError = error => { if (panel.isConnected) status.textContent = publicErrorMessage(error); };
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
      const name = selected?.group || wording("sequence.alignedAttribution");
      appendFigure(content, owner, chosen, selected?.id || dna.value, name);
      content.append(make("p", group.value
        ? wording("sequence.individualScale")
        : wording("sequence.sharedScale"), "muted small"));
      return;
    }
    const anchor = make("div");
    const showOverview = index => {
      anchor.replaceChildren();
      const file = chosen[index];
      appendFigure(anchor, motif, file ? [file] : [], file?.filename || selected?.id || "native-overview",
        selected?.group || wording("sequence.attributionAndCandidateWindows"));
      if (chosen.length < 2) return;
      const pager = make("div", null, "sequence-pages");
      pager.append(make("span", `${wording("sequence.candidateOverview")} ${index+1} / ${chosen.length}`));
      for (const [label, delta, disabled] of [[wording("sequence.previousOverview"), -1, index === 0],
          [wording("sequence.nextOverview"), 1, index+1 === chosen.length]]) {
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
      content.append(make("p", `Tomtom · ${rule.distance} · ${wording("sequence.reportingRule")} ${rule.metric} ≤ ${rule.threshold}`, "sequence-reporting-rule"));
      content.append(make("p", wording("sequence.rowsReportMotifSimilarityPEAndQ"), "muted small"));
      if (!data.total_records) {
        content.append(make("p", wording("sequence.noPeaks")));
        return;
      }
      const candidate = make("select"), description = make("p", null, "sequence-candidate-description"), matches = make("div");
      const pages = make("div", null, "sequence-pages");
      content.append(selectField(wording("sequence.candidateWindow"), candidate), description, matches, pages);
      const loadPage = async offset => {
        const page = offset ? await detail(motif, "motif_candidates",
          {...(selected ? {subject: selected.id} : {}), offset: String(offset), limit: "16"}) : data;
        if (token !== request || !candidate.isConnected) return;
        options(candidate, page.records.map(row => [row.id,
          `${row.id}${row.mode ? ` · ${wording(row.mode === "activator" ? "sequence.positive" : "sequence.negative")}` : ""} · ${row.reported_matches} ${wording("sequence.reportedMatches")}`]));
        candidate.onchange = () => {
          const row = page.records.find(value => value.id === candidate.value);
          description.textContent = row.start === undefined ? (row.query || row.id) :
            `${wording("sequence.window")} ${span([row.start, row.end])} · ${overlaps(row.genomic_overlap)} · ${row.query}`;
          matches.replaceChildren();
          displayMatches(matches, row, token);
        };
        candidate.onchange();
        pages.replaceChildren();
        if (page.total_records > 16) {
          for (const [label, shift, disabled] of [[wording("sequence.previousCandidates"), -16, offset === 0],
              [wording("sequence.nextCandidates"), 16, offset + page.records.length >= page.total_records]]) {
            const button = make("button", label, "secondary");
            button.type = "button"; button.disabled = disabled;
            button.onclick = () => loadPage(offset + shift).catch(error => { stateText.textContent = publicErrorMessage(error); });
            pages.append(button);
          }
        }
      };
      await loadPage(0);
    } catch (error) {
      if (token === request) content.append(make("p", publicErrorMessage(error), "muted small"));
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
    if (mode === "attribution" && choices.length > 1) choices.unshift(["", wording("sequence.alignedGroups")]);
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
  }).catch(error => { stateText.textContent = publicErrorMessage(error); });
  return root;
}

function summaryLocaleKey(value) {
  return value.toLowerCase().replace(/_([a-z])/g, (_, initial) => initial.toUpperCase());
}

function summaryFactLabel(fact, language) {
  const labels = {n_cells: "results.cells", n_features: "results.features",
    input_barcodes: "results.qcInputBarcodes", retained_barcodes: "results.qcRetainedBarcodes",
    resolution: "clustering.selectedResolution", match_status: "clustering.matchStatus",
    target_count: "clustering.targetCount", nmi: "summary.field.normalizedMutualInformation",
    ari: "summary.field.adjustedRandIndex"};
  const field = fact.key === "embedding_dimensions" ? "embedding_dim" : fact.key;
  const id = fact.format === "duration" ? "results.executionDuration"
    : fact.field === "parameters.parameter_selection.actual_count" ? "clustering.actualCount"
    : labels[field] || "summary.field." + summaryLocaleKey(field);
  return Object.hasOwn(UI_CATALOG.en, id) ? uiMessage(language, id) : fact.label;
}

function summaryFactValue(fact, language) {
  if (typeof fact.value === "boolean") return uiMessage(language, fact.value ? "conversation.yes" : "conversation.no");
  if (typeof fact.value === "number") {
    if (fact.format === "duration") return formatExecutionDuration(Math.round(fact.value));
    const percent = fact.format === "percentage";
    const scaled = Math.abs(fact.value) * (percent ? 100 : 1);
    const precision = percent ? 2 : 3;
    const notation = scaled !== 0 && scaled < 10 ** -precision
      || scaled >= 10 ** 15 && !Number.isSafeInteger(fact.value) ? "scientific" : "standard";
    const options = notation === "scientific"
      ? {notation, maximumSignificantDigits: 3} : {maximumFractionDigits: precision};
    return new Intl.NumberFormat(displayLocale(language), {style: percent ? "percent" : "decimal", ...options}).format(fact.value);
  }
  if (typeof fact.value === "string" && fact.key) {
    const statuses = {selected: "clustering.matched", unmatched: "clustering.unmatched",
      candidate_accepted: "clustering.candidateAccepted"};
    const id = fact.key === "match_status" && statuses[fact.value] ? statuses[fact.value]
      : "summary.value." + summaryLocaleKey(fact.key) + "." + summaryLocaleKey(fact.value);
    if (Object.hasOwn(UI_CATALOG.en, id)) return uiMessage(language, id);
  }
  return fact.value;
}

function renderResultSelection() {
  if (!state.revision) return;
  const language = state.session?.language;
  const wording = (id) => uiMessage(language, id);
  const groups = state.revision.result_groups || [];
  const retained = new Set(state.revision.retained_outputs || []);
  const visible = groups.filter((g) => g.outputs.some((o) => !retained.has(o.name)));
  element("result-method").textContent = wording("results.title");
  const nodes = [];
  const summaryFacts = state.revision.summary || [];
  if (summaryFacts.length) {
    const values = document.createElement("dl"); values.className = "result-values workflow-summary";
    for (const fact of summaryFacts) {
      const name = document.createElement("dt");
      bindLocaleText(name, language, locale => summaryFactLabel(fact, locale));
      const value = document.createElement("dd");
      bindLocaleText(value, language, locale => {
        const sources = fact.sources.map((label, index) => fact.source_tools?.[index]
          ? toolTitle(fact.source_tools[index], locale, label) : label);
        value.title = sources.length > 1
          ? uiMessage(locale, "results.sharedCount", {count: sources.length, sources: sources.join("; ")})
          : sources[0] || "";
        return summaryFactValue(fact, locale);
      });
      const metric = document.createElement("div"); metric.append(name, value); values.append(metric);
    }
    nodes.push(values);
  }
  const outputs = (state.revision.outputs || []).filter(name => !retained.has(name));
  const soleOutput = outputs.length === 1 && visible.length === 1 ? outputs[0] : null;
  for (const group of visible) {
    const section = document.createElement("section");
    section.className = "scientific-result";
    const fn = group.evidence?.facts.find((f) => f.field === "function_name" && f.status === "available");
    const outputAlias = soleOutput !== null && group.canonical_output === soleOutput && group.label === soleOutput;
    const showHeading = !group.factual_report && (fn?.value || !outputAlias);
    if (showHeading) {
      const heading = document.createElement("h3");
      bindLocaleText(heading, language, locale => fn?.value || (group.tool ? toolTitle(group.tool, locale, group.label) : group.label));
      section.append(heading);
    }
    if (group.factual_report) {
      section.append(scientificReportNode(group.factual_report, group.label));
    }
    if (group.evidence) {
      const view = group.evidence;
      if (view.coverage.length) section.append(...evidenceFactNodes(view.coverage, view.field_labels || {}));
    } else {
      const omitted = document.createElement("p");
      bindMessage(omitted, "results.summaryBounded", language);
      section.append(omitted);
    }
    if (section.childElementCount > (showHeading ? 1 : 0)) nodes.push(section);
  }
  element("result-facts").replaceChildren(...nodes);
  if (!nodes.length) element("result-facts").textContent = wording("results.missingSummary");
  renderResultArtifacts(language);
  if (!state.artifactPreview) clearArtifactView();
}

function renderResultArtifacts(language, refresh = false) {
  const presentations = presentationChoices();
  const presentation = {presentations: presentations.flatMap((p) => p.presentations), artifacts: presentations.flatMap((p) => p.artifacts)};
  const artifacts = distinctFigureArtifacts([...presentation.presentations, ...state.revision.artifacts]);
  const figures = resultFigureArtifacts(null, presentation);
  const sourceKey = (run, step, name) => JSON.stringify([run, step, name]);
  const shown = new Map(figures.flatMap(artifact => (artifact.figure?.sources || [])
    .filter(source => source.role === "native_scientific_figure")
    .map(source => [sourceKey(source.output.run_id, source.output.step_id, artifact.figure.figure_id), artifact.handle])));
  for (const file of state.revision.scientific_artifacts || []) {
    const key = sourceKey(file.source_step?.run_id, file.source_step?.step_id, file.filename);
    if (file.source_step?.figure_kind && file.source_step.run_id === state.revision.run_id && !shown.has(key)) {
      figures.push({...file, figure: {kind: file.source_step.figure_kind}});
      shown.set(key, file.handle);
    }
  }
  const namedFigures = [...new Map([...artifacts, ...figures].map(artifact => [artifact.handle, artifact])).values()];
  const figureName = (artifact, locale) => {
    const step = artifact.source_step;
    if (step?.sequence_view?.title) return step.sequence_view.title;
    const handle = step?.figure_kind
      ? shown.get(sourceKey(step.run_id, step.step_id, artifact.filename)) || artifact.handle : artifact.handle;
    return figureTitles(namedFigures, locale).get(handle) || figureTitles([artifact], locale).get(artifact.handle) || artifact.title;
  };
  const container = element("result-figures");
  const previousSequence = refresh && container.querySelector(".sequence-results");
  const sequenceGallery = previousSequence || sequenceResultGallery(state.revision, language, figureName);
  const previousGallery = refresh && container.querySelector(".result-figures");
  const previousLevel = previousGallery && previousGallery.querySelector("select")?.value;
  const sequenceKinds = new Set(["regulatory_sequence_attribution", "regulatory_motif_annotation"]);
  const gallery = resultFigureGallery(figures.filter(file => !sequenceGallery || !sequenceKinds.has(file.figure?.kind)),
    language, figureName);
  if (previousSequence) {
    previousGallery?.remove();
    if (gallery) container.append(gallery);
  } else container.replaceChildren(...[sequenceGallery, gallery].filter(Boolean));
  if (previousLevel && gallery) {
    const selector = gallery.querySelector("select");
    if (selector && Array.from(selector.options).some(option => option.value === previousLevel)) {
      selector.value = previousLevel;
      selector.dispatchEvent(new Event("change"));
    }
  }

  renderArtifacts({...state.revision, artifacts,
    scientific_artifacts: [...presentation.artifacts, ...(state.revision.scientific_artifacts || [])]},
    element("artifact-inventory"), figureName);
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
    const locale = language || link.closest?.(".turn")?.lang || document.documentElement.lang;
    if (link.classList.contains("download-action")) {
      link.dataset.presentationTitle = "results.requestedRetryIfNeeded";
      link.title = uiMessage(locale, "results.requestedRetryIfNeeded");
    } else {
      bindMessage(link, "results.requestedRetryIfNeeded", locale);
    }
    // Streaming attachments have no reliable browser completion event. This
    // indicates a request only; never claim that preparation or transfer passed.
  });
}

function resultFileNode(artifact, purpose, language, url = null) {
  const row = document.createElement("div");
  row.className = "scientific-file";
  const title = document.createElement("span");
  const name = document.createElement(artifact.filename ? "code" : "strong");
  name.lang = "";
  if (artifact.filename) name.textContent = name.title = artifact.filename;
  else bindMessage(name, "results.acceptedArtifact", language);
  const format = artifact.filename || "";
  const mark = /\.png$/.test(format) ? "image-file-mark"
    : /\.(?:h5ad|h5|tsv|csv|mtx|bed)(?:\.gz)?$/.test(format) ? "table-file-mark" : "file-mark";
  row.append(element(mark).content.cloneNode(true));
  const description = document.createElement("span");
  description.className = "file-description";
  bindLocaleText(description.appendChild(document.createElement("span")), language, purpose);
  if (formatBytes(artifact.size_bytes)) description.append(bindLocaleText(document.createElement("span"), language,
    locale => " · " + formatBytes(artifact.size_bytes, displayLocale(locale))));
  title.append(name, description);
  row.append(title);
  if (!url) return row;
  const download = document.createElement("a");
  download.className = "download-action download-icon-action";
  download.append(element("download-mark").content.cloneNode(true));
  download.href = url;
  download.download = artifact.filename;
  download.target = "_blank";
  download.rel = "noopener";
  download.dataset.actionKey = `download:${artifact.handle}`;
  if (artifact.artifact_type === "analysis_report") download.id = "report-" + artifact.handle;
  download.dataset.presentationTitle = "results.download";
  download.title = uiMessage(language, "results.download");
  bindMessageLabel(download, "results.download", language, {}, " · " + artifact.filename);
  guardDownload(download, language);
  // The browser streams an attachment directly; scientific bytes stay out of JS.
  row.append(download);
  return row;
}

function scientificFileGroups(sessionId, artifacts, selectedOutputs = [], language = null) {
  const files = [...new Map(artifacts.filter(supportedScientificFile).map((a) => [a.handle, a])).values()];
  const primaryFiles = primaryScientificFiles(files, selectedOutputs);
  const primary = document.createElement("li"); primary.className = "download-group primary-downloads";
  const additional = document.createElement("details"); additional.className = "additional-downloads";
  const title = document.createElement("summary");
  bindMessage(title, "results.additionalFiles", language);
  additional.append(title);
  const purposes = {"Compact analysis-result H5AD": "results.fileAnalysis", "Integrated annotated H5AD": "results.fileAnnotated",
    "Original measurements with selected analysis": "results.fileIntegrated", "Statistical results": "results.fileStatistics"};
  for (const file of files) {
    const purpose = purposes[file.purpose] || "results.fileData";
    const url = `/api/v1${scientificArtifactPath(sessionId, file.revision_id, file.handle, file.turn_id)}`;
    (primaryFiles.has(file.handle) ? primary : additional).append(resultFileNode(file, locale => uiMessage(locale, purpose), language, url));
  }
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

function requestedArtifactKey(sessionId, turn) {
  return JSON.stringify([sessionId, turn.turn_id, turn.revision_id]);
}

async function readRequestedArtifacts(sessionId, turn) {
  const presentation = Boolean(turn.response?.artifacts?.length);
  const recipe = turn.export_requested === true;
  if (!presentation && !recipe) return;
  const [inventory, figures] = await Promise.allSettled([
    recipe ? api(`${turnPath(sessionId, turn.turn_id)}/scientific-artifacts`) : { artifacts: [] },
    presentation ? api(`${turnPath(sessionId, turn.turn_id)}/artifacts`) : { artifacts: [] },
  ]);
  return {
    artifacts: (inventory.value?.artifacts || []).filter(artifact => supportedScientificFile(artifact)
      && artifact.turn_id === turn.turn_id && (artifact.revision_id === turn.revision_id
        || recipe && artifact.artifact_type === "scientific_composition" && artifact.revision_id === null)),
    presentations: figures.value?.artifacts || [],
  };
}

function loadRequestedArtifacts(turn) {
  if (!turn.response.artifacts?.length && turn.export_requested !== true) return;
  const sessionId = state.session.session_id;
  const key = requestedArtifactKey(sessionId, turn);
  if (state.scientificFiles.has(key)) return;
  const epoch = state.epoch;
  const entry = { artifacts: [], presentations: [] };
  state.scientificFiles.set(key, entry);
  readRequestedArtifacts(sessionId, turn).then(files => {
    if (epoch !== state.epoch || state.scientificFiles.get(key) !== entry) return;
    state.scientificFiles.set(key, files);
    renderHistory();
    if (state.revision && presentationChoices().some(choice => choice.turn.turn_id === turn.turn_id)) {
      if (state.artifactPreview) state.pendingArtifactRefresh = true;
      else renderResultArtifacts(state.session?.language, true);
    }
  }).catch(() => {
    // Missing or unqualified historical associations expose no download.
  });
}

function renderArtifacts(revision, target, figureName) {
  const sessionId = state.session.session_id;
  const language = state.session?.language;
  const artifacts = revision.artifacts;
  const key = JSON.stringify([sessionId, revision.revision_id, artifacts, revision.scientific_artifacts, resolveLocale(language)]);
  if (target.renderKey === key && target.childElementCount) return;
  target.renderKey = key;
  const nodes = scientificFileGroups(sessionId, revision.scientific_artifacts || [], [], language);
  const primary = nodes[0];
  for (const artifact of artifacts) {
    const filename = artifact.download_filename;
    const purpose = locale => artifact.artifact_type === "analysis_report" ? uiMessage(locale, "figure.technicalReport")
      : artifact.artifact_type === "analysis_figure" ? figureName(artifact, locale) : uiMessage(locale, "results.inventoryOnly");
    const url = filename ? `/api/v1${artifactPath(sessionId, artifact.revision_id, artifact.handle, artifact.turn_id)}?download=true` : null;
    primary.append(resultFileNode({...artifact, filename}, purpose, language, url));
  }
  if (!primary.childElementCount) nodes.shift();
  if (!nodes.length) {
    const empty = document.createElement("li"); bindMessage(empty, "results.noDownloads", language); nodes.push(empty);
  }
  target.replaceChildren(...nodes);
}

async function viewArtifact(sessionId, revisionId, artifact, figureName) {
  const epoch = state.epoch;
  if (!state.session || state.session.session_id !== sessionId) return;
  showWorkspacePanel("results");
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
  await openFigureViewer(figureSourceUrl(sessionId, artifact), figureName, Boolean(artifact.source_step?.figure_kind));
}

async function openFigureViewer(url, figureName, attachment = false, language = state.session?.language) {
  const epoch = state.epoch;
  clearArtifactView();
  state.artifactPreview = true;
  const artifactEpoch = state.artifactEpoch;
  const current = () => epoch === state.epoch && artifactEpoch === state.artifactEpoch;
  const viewer = element("artifact-viewer");
  const image = element("figure-content");
  element("artifact-title").lang = "";
  bindLocaleText(element("artifact-title"), language, locale =>
    (image.alt = typeof figureName === "function" ? figureName(locale) : figureName));
  const sourceLink = element("figure-full-size");
  const label = attachment ? "downloads.png" : "figure.inspect";
  sourceLink.dataset.presentationText = label;
  sourceLink.textContent = uiMessage(language, label);
  sourceLink.href = url;
  element("figure-loading").hidden = false;
  viewer.showModal();
  element("close-artifact").focus();
  try {
    const response = await fetch(url, {credentials: "same-origin", cache: "no-store"});
    if (!response.ok) {
      const data = await response.json().catch(() => null);
      throw new ApiError(data?.error?.code || "ARTIFACT_UNAVAILABLE",
        data?.error?.message || `HTTP ${response.status} ${response.statusText}`, response.status);
    }
    const contentType = response.headers.get("Content-Type") || "";
    if (!contentType.startsWith("image/png")) {
      throw new ApiError("ARTIFACT_TYPE_UNSUPPORTED", chromeMessage("error.pngType"));
    }
    const blob = await response.blob();
    if (!current()) return;
    state.artifactUrl = URL.createObjectURL(blob);
    image.src = state.artifactUrl;
    await image.decode();
    if (current()) image.hidden = false;
  } catch (error) {
    if (!current()) return;
    element("artifact-view-error").textContent = `${error.code || "ARTIFACT_UNAVAILABLE"}: ${publicErrorMessage(error)}`;
    element("artifact-view-error").hidden = false;
    sourceLink.hidden = false;
  } finally {
    if (current()) element("figure-loading").hidden = true;
  }
}

function toolTitle(tool, language, fallback) {
  const identity = "task." + summaryLocaleKey(tool);
  if (Object.hasOwn(UI_CATALOG.en, identity)) return uiMessage(language, identity);
  if (tool === "annotate_scATAC_cell_types") return uiMessage(language, "editor.cellTypeAnnotation");
  const packageName = {run_scanpy: "Scanpy", run_snapatac2: "SnapATAC2", run_episcanpy: "epiScanpy",
    run_chromvar: "chromVAR", run_motifmatchr: "motifmatchr", run_archr: "ArchR", run_monalisa: "monalisa"}[tool];
  if (packageName) return uiMessage(language, "task.nativeFunction", {package: packageName});
  return fallback || [uiMessage(language, "task.analysis"), tool].join(" · ");
}

function readableLabel(value, language) {
  if (["tsne_coordinates", "tsne_categorical"].includes(value)) return "t-SNE";
  const scientificLabels = {umap_leiden: "results.umapClusters", umap_coordinates: "results.umapCoordinates",
    umap_categorical: "results.umapCategoricalField", annotation_umap: "results.umapCellTypeAnnotation",
    qc_metrics: "results.qcMeasurements", clustering_metrics: "figure.clusteringMetrics", annotation_composition: "results.cellTypeComposition",
    marker_activity_umap: "results.umapMarkerActivity", marker_activity_dot: "results.markerActivityDotPlot",
    marker_activity_heatmap: "results.markerActivityHeatmap", annotation_hierarchy: "results.annotationHierarchy",
    annotate_scATAC_cell_types: "editor.cellTypeAnnotation", extract_cell_embeddings: "progress.embeddingInference"};
  if (Object.hasOwn(scientificLabels, value)) return uiMessage(language, scientificLabels[value]);
  const label = String(value).replace(/_/g, " ");
  return label.charAt(0).toUpperCase() + label.slice(1);
}

function statusLabel(wording, status, responseKind = null, revisionId = null, runId = undefined, steps = undefined) {
  if (status === "finalizing") {
    if (responseKind) return wording("status.savedProgressRequiresRecovery");
    return wording(revisionId ? "status.preparingResults"
      : "status.preparingResponse");
  }
  if (status === "failed" && responseKind === "answer") return wording("status.answerUnavailable");
  if (status === "failed" && (runId === null || (Array.isArray(steps) && steps.every((step) => step.attempts === 0)))) return wording("status.requestFailedBeforeAnalysisStarted");
  const labels = {
    activated: "status.analysisCompleted", succeeded: "status.analysisCompleted",
    stale: "status.analysisCompletedHistoricalResult", failed: "status.analysisFailed",
    cancelled: "status.cancelled", clarification: "clarification.pending",
    answered: "status.answerAvailable", navigated: "status.revisionSelected",
    unavailable: "status.resultUnavailable", running: "status.analysisInProgress",
    planning: "status.planning", validated: "status.readyForExecution", submitted: "status.requestReceived",
    planned: "status.planPrepared", interrupted: "status.interrupted",
  };
  if (Object.hasOwn(labels, status)) return wording(labels[status]);
  return status ? readableLabel(status) : wording("status.unavailable");
}

function scientificReportNode(text, label) {
  // Format only the deterministic report owner's headings/tables. Every value
  // uses textContent; this does not interpret model prose or execute raw HTML.
  const report = document.createElement("div"); report.className = "factual-report"; report.lang = "";
  const lines = text.split("\n");
  const cells = line => line.split(/(?<!\\)\s*\|\s*/).map(value => value.replace(/\\\|/g, "|"));
  for (let i = 0; i < lines.length; i += 1) {
    if (!lines[i].trim()) continue;
    if (lines[i + 1] && cells(lines[i + 1]).every(value => value.trim() === "---")) {
      const wrapper = document.createElement("div"); wrapper.className = "scientific-table";
      wrapper.tabIndex = 0;
      const table = document.createElement("table"); table.setAttribute("aria-label", label);
      const head = document.createElement("thead");
      const header = document.createElement("tr");
      for (const value of cells(lines[i])) { const th = document.createElement("th"); th.scope = "col"; th.textContent = value; header.append(th); }
      head.append(header); table.append(head); i += 2;
      const body = document.createElement("tbody");
      while (i < lines.length && lines[i].trim()) {
        const row = document.createElement("tr");
        for (const value of cells(lines[i])) {
          const td = document.createElement("td"); td.textContent = value;
          if (/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(value.trim())) td.className = "numeric";
          row.append(td);
        }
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

function evidenceValueNode(value, tableLabel = "") {
  if (Array.isArray(value)) {
    if (value.length && value.every((entry) => entry !== null && !Array.isArray(entry) && typeof entry === "object")) {
      const columns = [...new Set(value.flatMap((entry) => Object.keys(entry)))];
      const wrapper = document.createElement("div"); wrapper.className = "scientific-table";
      const table = document.createElement("table");
      if (tableLabel) { wrapper.tabIndex = 0; table.setAttribute("aria-label", tableLabel); }
      const header = document.createElement("tr");
      const overlapCounts = ["N", "K", "n", "O", "trait_id"].every(key => columns.includes(key));
      const labels = overlapCounts ? {N: chromeMessage("evidence.backgroundSize"), K: chromeMessage("evidence.backgroundHits"), n: chromeMessage("evidence.targetSize"), O: chromeMessage("evidence.targetHits")} : {};
      for (const key of columns) { const cell = document.createElement("th"); cell.scope = "col"; cell.textContent = Object.hasOwn(labels, key) ? labels[key] : readableLabel(key); header.append(cell); }
      const head = document.createElement("thead"); head.append(header); table.append(head);
      const body = document.createElement("tbody");
      for (const row of value) {
        const line = document.createElement("tr");
        for (const key of columns) {
          const cell = document.createElement("td"); cell.lang = "";
          if (tableLabel && typeof row[key] === "number") cell.className = "numeric";
          cell.append(Object.hasOwn(row, key) ? evidenceValueNode(row[key], tableLabel && readableLabel(key)) : document.createTextNode(chromeMessage("evidence.notRecorded")));
          line.append(cell);
        }
        body.append(line);
      }
      table.append(body); wrapper.append(table); return wrapper;
    }
    const list = document.createElement("ul");
    list.className = "compact-list";
  list.lang = "";
    for (const entry of value) {
      const item = document.createElement("li");
      item.append(evidenceValueNode(entry, tableLabel));
      list.append(item);
    }
    return list;
  }
  if (value !== null && typeof value === "object") {
    const container = document.createElement("div");
    if (value.complete === false) {
      const coverage = document.createElement("p"); coverage.className = "partial-coverage";
      coverage.textContent = chromeMessage("evidence.partialCoverage");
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
      content.append(evidenceValueNode(entry, tableLabel && label.textContent));
      list.append(label, content);
    }
    container.append(list); return container;
  }
  const content = document.createElement("span");
  content.textContent = value === null ? chromeMessage("evidence.recordedNull") : String(value);
  return content;
}

function evidenceFactNodes(facts, fieldLabels = {}, language = state.session?.language) {
  return (facts || []).map((fact) => {
    const technical = fact.field.endsWith("_sha256") || fact.field.includes("contract");
    const item = document.createElement(technical ? "details" : "section");
    item.className = "scientific-fact";
    if (fact.field === "branch_summary") item.classList.add("annotation-groups");
    const title = document.createElement(technical ? "summary" : "h4");
    const status = {omitted: "evidence.omitted", unavailable: "evidence.unavailable", unsupported: "evidence.unsupported"}[fact.status];
    title.textContent = summaryFactLabel({key: fact.field, label: fieldLabels[fact.field] || fact.field}, language)
      + (status ? " · " + uiMessage(language, status) : "");
    const content = fact.status === "available" ? evidenceValueNode(fact.value, title.textContent) : document.createElement("p");
    if (fact.status !== "available") {
      bindMessage(content, "evidence.noValue", language);
      if (fact.reason) content.title = fact.reason;
    }
    item.append(title, content);
    if (fact.derivation) {
      const provenance = document.createElement("details");
      const label = document.createElement("summary"); label.textContent = chromeMessage("evidence.derivation");
      provenance.append(label, evidenceValueNode(fact.derivation, label.textContent)); item.append(provenance);
    }
    return item;
  });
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
  if (target && target !== document.activeElement) target.focus({ preventScroll: true });
}

// Draft storage contains opaque references and display labels, never file bytes.
function saveAttachments() {
  if (!state.attachmentSession) return;
  try { sessionStorage.setItem(`agent.web.attachments.${state.attachmentSession}`, JSON.stringify(
    state.attachments.map((a) => ({ resource: a.resource, label: a.label, size: a.size, selectedAfter: a.selectedAfter })))); } catch (_) {}
}

function renderAttachments(refreshHistory = true) {
  const language = state.session?.language;
  const draftFiles = state.attachments;
  element("chat-attachments").replaceChildren(...draftFiles.map((a) => {
    const row = document.createElement("li");
    const label = document.createElement("span");
    row.className = `attachment attachment-${a.status}`;
    const name = document.createElement("strong");
    name.textContent = a.label;
    const detail = document.createElement("span");
    detail.className = "attachment-state";
    bindLocaleText(detail, language, locale => {
      const wording = id => uiMessage(locale, id);
      const transfer = measuredProgress(a.completed, a.total, locale);
      if (a.status === "uploading") {
        const status = transfer?.fraction === 1 ? "attachment.transferCompleteRegistering" : "attachment.uploading";
        return [wording(status), transfer?.quantity, transfer?.percent].filter(Boolean).join(" · ");
      }
      return [formatBytes(a.size), a.status === "uploaded" ? wording("attachment.registeredEligibility")
        : a.status === "failed" ? a.error || wording("attachment.uploadFailed") : wording("attachment.waitingToUpload")].filter(Boolean).join(" · ");
    });
    label.append(name, detail);
    row.append(label);
    if (a.status === "uploading") {
      const progress = document.createElement("progress");
      if (measuredProgress(a.completed, a.total, language)) {
        progress.max = a.total;
        progress.value = a.completed;
      }
      bindMessageLabel(progress, "attachment.progress", language, {file: a.label});
      row.append(progress);
    }
    if (a.status === "failed" && a.file) {
      const retry = document.createElement("button"); retry.type = "button"; retry.className = "secondary";
      bindMessage(retry, "attachment.retry", language);
      bindMessageLabel(retry, "attachment.retryUpload", language, {}, " " + a.label);
      retry.addEventListener("click", () => uploadChatAttachment(a)); row.append(retry);
    }
    const remove = document.createElement("button"); remove.type = "button"; remove.className = "secondary";
    bindMessage(remove, "attachment.remove", language);
    bindMessageLabel(remove, "attachment.removeAttachment", language, {}, " " + a.label);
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
  if (refreshHistory && (pending?.preparation_question?.kind === "input_role"
      || pending?.clarification_choices?.some((row) => ["input_role", "upload_source"].includes(row.action)))) renderHistory();
  bindLocaleText(element("chat-attachment-status"), language, locale => draftFiles.some((a) => a.status !== "uploaded")
    ? uiMessage(locale, "attachment.waitForUploads")
    : draftFiles.length ? uiMessage(locale, "attachment.eligibilityNotice") : "");
}

async function restoreAttachments(sessionId) {
  for (const a of state.attachments) if (a.request) a.request.abort();
  state.attachments = []; state.attachmentSession = sessionId; state.restoringAttachments = true;
  renderAttachments(); updateControls();
  let saved = [];
  try { saved = JSON.parse(sessionStorage.getItem(`agent.web.attachments.${sessionId}`) || "[]"); } catch (_) {}
  if (!Array.isArray(saved)) saved = [];
  try {
    const catalog = await api(`${sessionPath(sessionId)}/attachments?available_only=true`);
    if (state.attachmentSession !== sessionId) return;
    const capturedSinceSelection = file => {
      const cursor = file.selectedAfter ? state.session.turns.findIndex(turn => turn.turn_id === file.selectedAfter) : -1;
      return state.session.turns.slice(cursor + 1).some(turn => (turn.submitted_attachment_ids
        ?? turn.attachments?.map(row => row.resource_id) ?? []).includes(file.resource?.resource_id));
    };
    if (!state.attachments.length) state.attachments = saved.slice(0, 16).filter((a) => a && typeof a.label === "string")
      .filter((a) => !capturedSinceSelection(a)).map((a) => {
        const resource = catalog.choices.find((r) => a.resource && r.resource_id === a.resource.resource_id);
        return { label: resource ? resource.label : a.label, size: resource?.size_bytes ?? a.size, selectedAfter: a.selectedAfter, resource, status: resource ? "uploaded" : "failed",
          error: chromeMessage("attachment.refreshLost") };
      });
    saveAttachments();
  } catch (error) {
    if (state.attachmentSession === sessionId) {
      if (!state.attachments.length) state.attachments = saved.slice(0, 16).filter((a) => a && typeof a.label === "string").map((a) => ({
        label: a.label, status: "failed", error: chromeMessage("attachment.unconfirmed") }));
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
    a.error = chromeMessage("attachment.limit", {limit: formatBytes(state.uploadMaxBytes)});
    renderAttachments(); updateControls(); saveAttachments(); return;
  }
  a.status = "uploading"; a.completed = a.total = null;
  renderAttachments(); updateControls(); saveAttachments();
  try {
    a.resource = await new Promise((resolve, reject) => {
      const request = new XMLHttpRequest(); a.request = request;
      // Extension is an explicit H5AD candidate hint only; the existing owner validates bytes.
      const inputType = a.file.name.toLowerCase().endsWith(".h5ad") ? "h5ad" : "attachment";
      request.open("PUT", `/api/v1/sessions/${encodeURIComponent(a.sessionId)}/uploads/${encodeURIComponent(a.uploadId)}?filename=${encodeURIComponent(a.file.name)}&input_type=${inputType}`);
      request.setRequestHeader("Content-Type", "application/octet-stream");
      request.upload.addEventListener("progress", (event) => {
        a.completed = event.lengthComputable ? event.loaded : null;
        a.total = event.lengthComputable ? event.total : null;
        if (state.attachments.includes(a)) renderAttachments();
      });
      request.addEventListener("load", () => {
        let data; try { data = JSON.parse(request.responseText); } catch (_) {}
        if (request.status >= 200 && request.status < 300 && data && data.status === "registered"
            && /^local-[0-9a-f]{64}$/.test(data.resource_id) && data.input_type === inputType) resolve(data);
        else reject(new Error(data && data.error ? publicErrorMessage(data.error) : chromeMessage("attachment.failedRetry")));
      });
      for (const event of ["error", "abort", "timeout"]) request.addEventListener(event,
        () => reject(new Error(chromeMessage("attachment.interruptedRetry"))));
      request.send(a.file);
    });
    a.status = "uploaded";
  } catch (error) { a.status = "failed"; a.error = publicErrorMessage(error); }
  if (state.attachments.includes(a)) { saveAttachments(); renderAttachments(); inputContext(); updateControls(); }
}

const referenceUploadKinds = {
  genome: ["fasta", "attachment.addAReferenceGenome", "attachment.chooseFasta", "attachment.uploadReusableReferenceFasta"],
  liftover_chain: ["chain", "attachment.addAReusableLiftoverChain", "attachment.chooseChain", "attachment.uploadReusableLiftoverChain"],
  gene_annotation: ["gene_annotation", "attachment.addReusableGeneAnnotation", "attachment.chooseGtfOrGff", "attachment.uploadReusableGeneAnnotation"],
  go_ontology: ["go_ontology", "attachment.addGoOntology", "attachment.chooseOboFile", "attachment.uploadGoOntology"],
  go_annotation: ["go_annotation", "attachment.addGoAnnotations", "attachment.chooseGene2GoFile", "attachment.uploadGoAnnotations"],
  go_gene_mapping: ["go_gene_mapping", "attachment.addGeneIdentifierMapping", "attachment.chooseMappingFile", "attachment.uploadGeneIdentifierMapping"],
  gene_relationship: ["gene_relationship", "attachment.addReusableGeneRelationships", "attachment.chooseRelationshipsTsv", "attachment.uploadReusableGeneRelationships"],
};

function referenceUploadKind(turn) {
  const kind = turn?.preparation_question.reference_kind;
  return turn ? referenceUploadKinds[kind] || referenceUploadKinds.genome : null;
}

function openAttachments(referenceQuestion = null, trigger = document.activeElement, sourceQuestion = null) {
  if (state.upload && state.upload.referenceQuestion !== referenceQuestion) clearPendingUpload();
  state.referenceQuestion = referenceQuestion;
  element("attachment-dialog").sourceQuestion = sourceQuestion;
  const language = state.session?.language;
  const kind = referenceUploadKind(referenceQuestion);
  bindMessage(element("attachment-heading"), kind?.[1] || "attachment.title", language);
  bindMessage(element("browse-chat-files"), kind?.[2] || "attachment.choose", language);
  element("advanced-uploads").hidden = Boolean(referenceQuestion);
  if (referenceQuestion) element("scientific-input-settings").hidden = true;
  else inputContext();
  renderUploadType();
  openConversationDialog(element("attachment-dialog"), trigger);
}

function browseAttachment(type) {
  state.attachmentPicker = type;
  const picker = element("chat-files");
  picker.multiple = type === "attachment";
  picker.accept = {chain: ".chain,.gz", gene_annotation: ".gtf,.gff,.gff3,.gz", gene_relationship: ".tsv,.gz", go_ontology: ".obo,.gz", go_annotation: ".tsv,.txt,.gz", go_gene_mapping: ".tsv,.txt,.gz", fasta: ".fa,.fasta,.fna", external_fragments: ".tsv,.gz,.bgz,.bgzf",
    bam: ".bam", fastq: ".fastq,.fq,.fastq.gz,.fq.gz", groups: ".tsv", h5ad: ".h5ad"}[type] || "";
  picker.click();
}

element("attach-chat-files").addEventListener("click", event => openAttachments(null, event.currentTarget));
element("choose-uploads").addEventListener("click", async event => {
  const sessionId = state.session.session_id, dialog = element("uploaded-dialog");
  const choices = element("uploaded-choices"), add = element("add-uploaded");
  const inventoryRequest = {};
  dialog.dataset.sessionId = sessionId;
  dialog.inventoryRequest = inventoryRequest;
  choices.replaceChildren(bindMessage(document.createElement("p"), "native.loading", state.session.language));
  add.disabled = true;
  openConversationDialog(dialog, event.currentTarget);
  try {
    const inventory = await api(sessionPath(sessionId) + "/attachments?available_only=true");
    if (!dialog.open || dialog.inventoryRequest !== inventoryRequest || sessionId !== state.session?.session_id) return;
    choices.replaceChildren();
    const selected = new Set(state.attachments.map(file => file.resource?.resource_id));
    for (const resource of inventory.choices) {
      const label = document.createElement("label"), input = document.createElement("input");
      input.type = "checkbox";
      input.value = resource.resource_id;
      input.resource = resource;
      input.checked = input.disabled = selected.has(resource.resource_id);
      label.append(input, document.createTextNode([resource.label, resource.input_type, formatBytes(resource.size_bytes)].filter(Boolean).join(" · ")));
      choices.append(label);
    }
    if (!inventory.choices.length) bindMessage(choices.appendChild(document.createElement("p")), "attachment.noRetained", state.session.language);
  } catch (error) { if (dialog.open && dialog.inventoryRequest === inventoryRequest) choices.textContent = publicErrorMessage(error); }
});
element("uploaded-choices").addEventListener("change", () => {
  const count = element("uploaded-choices").querySelectorAll("input:checked:enabled").length;
  element("add-uploaded").disabled = !count || count + state.attachments.length > 16;
});
element("add-uploaded").addEventListener("click", () => {
  if (element("choose-uploads").disabled || element("add-uploaded").disabled
      || element("uploaded-dialog").dataset.sessionId !== state.session?.session_id) return;
  for (const input of element("uploaded-choices").querySelectorAll("input:checked:enabled")) {
    const resource = input.resource;
    state.attachments.push({resource, label: resource.label, size: resource.size_bytes,
      selectedAfter: state.session.turns.at(-1)?.turn_id, status: "uploaded"});
  }
  saveAttachments(); renderAttachments(); inputContext(); updateControls();
  closeConversationDialog(element("uploaded-dialog"));
});
element("close-attachments").addEventListener("click", () => closeConversationDialog(element("attachment-dialog")));
element("browse-chat-files").addEventListener("click", () => browseAttachment(referenceUploadKind(state.referenceQuestion)?.[0] || "attachment"));
element("browse-declared-file").addEventListener("click", () => browseAttachment(element("upload-type").value));
element("chat-files").addEventListener("change", () => {
  if (!state.session || element("attach-chat-files").disabled) return;
  const files = Array.from(element("chat-files").files);
  clearFileSelection();
  element("chat-files").value = "";
  if (state.attachmentPicker !== "attachment") {
    const type = ["chain", "gene_annotation", "gene_relationship", "go_ontology", "go_annotation", "go_gene_mapping"].includes(state.attachmentPicker) ? "attachment" : state.attachmentPicker;
    prepareDeclaredUpload(files[0], type);
    return;
  }
  if (state.attachments.length + files.length > 16) {
    showError(new Error(chromeMessage("attachment.tooMany"))); return;
  }
  if (!files.length) return;
  if (files.some(file => !file.size || (state.uploadMaxBytes && file.size > state.uploadMaxBytes))) {
    showError(new Error(chromeMessage(files.some(file => !file.size) ? "error.uploadRequest" : "error.uploadTooLarge")));
    return;
  }
  clearPendingUpload();
  element("upload-selection").replaceChildren(...files.map(file => {
    const item = document.createElement("li");
    item.file = file;
    item.textContent = file.name + " · " + formatBytes(file.size);
    return item;
  }));
  updateControls();
});
element("attachment-dialog").addEventListener("close", clearFileSelection);
function clearFileSelection() {
  element("upload-selection").replaceChildren();
  updateControls();
}
async function uploadDraftFiles() {
  const files = Array.from(element("upload-selection").children, item => item.file);
  if (!files.length || !state.session || element("attach-chat-files").disabled || state.attachments.length + files.length > 16) return;
  const question = element("attachment-dialog").sourceQuestion;
  const additions = files.map(file => ({file, label: file.name, size: file.size, status: "selected", uploadId: newTurnId(), sessionId: state.session.session_id}));
  state.attachments.push(...additions);
  clearFileSelection();
  closeConversationDialog(element("attachment-dialog"));
  renderAttachments(); updateControls(); saveAttachments();
  for (const a of additions) if (state.attachments.includes(a)) await uploadChatAttachment(a);
  if (question && additions.every(a => a.status === "uploaded" && state.attachments.includes(a))
      && state.attachments.every(a => a.status === "uploaded")
      && state.session?.session_id === question.session_id && state.session.generation === question.base_generation
      && state.session.active_preparation_turn_id === question.turn_id) recheckPreparation(question);
}

function recheckPreparation(turn, referenceBinding = null) {
  if (state.posting || state.opening || !state.session || (state.activeTurn && !terminal(state.activeTurn))) return;
  const body = {turn_id: newTurnId(), expected_generation: state.session.generation,
    utterance: "", ...selectedModelConfiguration(), resume_task_id: turn.preparation_task_id};
  const uploaded = ["failed", "interrupted"].includes(turn.status) ? [] :
    state.attachments.filter((a) => a.status === "uploaded").map((a) => a.resource.resource_id);
  if (uploaded.length) body.attachment_ids = uploaded;
  if (referenceBinding) body.parameter_overrides = [referenceBinding];
  startSubmission(body);
}

// BEGIN generated UI catalog
const UI_CATALOG = {
  "de": {
    "action.cancel": "Abbrechen",
    "action.done": "Fertig",
    "action.send": "Senden",
    "attachment.aR1R2BarcodeR3": "A: R1 + R2-Barcode + R3",
    "attachment.addAReferenceGenome": "Referenzgenom hinzufügen",
    "attachment.addAReusableLiftoverChain": "Wiederverwendbare liftOver-Kette hinzufügen",
    "attachment.addGeneIdentifierMapping": "Zuordnung von Genkennungen hinzufügen",
    "attachment.addGoAnnotations": "GO-Annotationen hinzufügen",
    "attachment.addGoOntology": "GO-Ontologie hinzufügen",
    "attachment.addReferenceFasta": "Referenz-FASTA hinzufügen",
    "attachment.addReusableGeneAnnotation": "Wiederverwendbare Genannotation hinzufügen",
    "attachment.addReusableGeneRelationships": "Wiederverwendbare Genbeziehungen hinzufügen",
    "attachment.addSelected": "Ausgewählte Dateien hinzufügen",
    "attachment.bR1R2I2Barcode": "B: R1 + R2 + I2-Barcode",
    "attachment.bamChoice": "Konfigurierte BAM-Eingaben auswählen",
    "attachment.bamDefault": "Explizit konfigurierten BAM-Kontext verwenden",
    "attachment.bamHelp": "Beschreiben Sie, wie diese BAM-Datei verarbeitet werden soll. Fehlende Eingaben werden vor der Analyse angefordert.",
    "attachment.cellGroupingTsvCellIdGroup": "Zellgruppen als TSV (cell_id, group)",
    "attachment.cellGroups": "Zellgruppen",
    "attachment.changedReference": "Die ausstehende Referenzanforderung hat sich geändert. Öffnen Sie die zugehörige Frage erneut.",
    "attachment.checking": "Deklarierte Dateien werden geprüft und die Bibliothek wird vervollständigt…",
    "attachment.choose": "Dateien auswählen",
    "attachment.chooseASupportedLayout": "Unterstütztes Layout auswählen",
    "attachment.chooseChain": "Kettendatei auswählen",
    "attachment.chooseFasta": "FASTA auswählen",
    "attachment.chooseFileToRegister": "Datei zur Registrierung auswählen",
    "attachment.chooseGene2GoFile": "gene2go-Datei auswählen",
    "attachment.chooseGtfOrGff": "GTF oder GFF auswählen",
    "attachment.chooseMappingFile": "Zuordnungsdatei auswählen",
    "attachment.chooseOboFile": "OBO-Datei auswählen",
    "attachment.chooseRelationshipsTsv": "TSV-Datei mit Beziehungen auswählen",
    "attachment.chooseTheEncoding": "Kodierung auswählen",
    "attachment.chooseTheReadRole": "Read-Rolle auswählen",
    "attachment.chooseUploaded": "Hochgeladene Dateien auswählen",
    "attachment.chunk": "Abschnitt",
    "attachment.completeFastqLibrary": "FASTQ-Bibliothek vervollständigen",
    "attachment.completedLibraryLabel": "Bezeichnung der vollständigen Bibliothek",
    "attachment.completingLibrary": "Bibliothek wird vervollständigt…",
    "attachment.configuredHint": "Wählen Sie konfigurierte Eingaben oder Deklarationen für eine hochgeladene Quelle aus.",
    "attachment.declareFastq": "Geben Sie vor dem Hochladen Rolle und Kodierung jeder Datei an. Dateinamen legen keine Rollen fest. Laden Sie für jede Spur und jeden Abschnitt für jede erforderliche Rolle eine Datei hoch. I1 ist optional. Geben Sie zum Ersetzen einer registrierten Datei einen neuen Bibliotheksnamen an.",
    "attachment.eligibilityNotice": "Die Dateien werden dieser Nachricht beigefügt. Durch das Hochladen wird eine Datei weder qualifiziert noch fertig analysiert.",
    "attachment.emptyQueue": "Keine Datei wartet auf das Hochladen. Sie können die Nachricht ohne Anhang senden.",
    "attachment.externalFragments": "Externe Fragmente",
    "attachment.failedRetry": "Hochladen fehlgeschlagen. Versuchen Sie es mit derselben Datei erneut.",
    "attachment.fastaIndex": "FAI-Index (optional, wird bei Bedarf erzeugt)",
    "attachment.fastqChoice": "Konfigurierte FASTQ-Eingaben auswählen",
    "attachment.fastqDefault": "Explizit konfigurierten FASTQ-Kontext verwenden",
    "attachment.fastqHelp": "Beschreiben Sie, wie diese FASTQ-Bibliothek verarbeitet werden soll. Die Anforderungen an Referenz und Barcodes hängen von der Analyse ab.",
    "attachment.fastqLibrary": "FASTQ-Bibliothek",
    "attachment.fileCountLimit": "Bis zu 16 Dateien pro Nachricht",
    "attachment.fileEncoding": "Dateikodierung",
    "attachment.fileLimits": "Bis zu 16 Dateien pro Nachricht · {size} pro Datei",
    "attachment.fileRegistered": "{name} · {role} · registriert",
    "attachment.fileSelected": "{file} · ausgewählt. Laden Sie diese Datei hoch, bevor Sie Ihre Anfrage senden.",
    "attachment.fileTypeToRegister": "Zu registrierender Dateityp",
    "attachment.files": "Dateien",
    "attachment.fragmentChoice": "Freigegebene Fragmentdeklarationen auswählen",
    "attachment.fragmentDefault": "Explizit konfigurierte Fragmentvorgaben verwenden",
    "attachment.fragmentHelp": "Wählen Sie freigegebene Fragmentdeklarationen mit Referenz, Quellprofil und Namensraum aus. Fehlende Voraussetzungen werden beim Senden der Anfrage gemeldet.",
    "attachment.fragments": "Fragmente",
    "attachment.gzipFastq": "gzip-komprimiertes FASTQ",
    "attachment.h5adMatrix": "H5AD-Matrix",
    "attachment.help": "Hängen Sie eine Datei an oder wählen Sie eine registrierte Eingabe. Das Hochladen startet keine Analyse.",
    "attachment.i1OptionalIndex": "I1 (optionaler Index)",
    "attachment.i2BarcodeLayoutB": "I2 (Barcode, Layout B)",
    "attachment.indexedFragments": "Fragmente + TBI",
    "attachment.inputRoles": "Beschreiben Sie, wie jede ausgewählte Eingabe verwendet werden soll. Konfigurierte Eingaben können zugehörige Einstellungen bereitstellen.",
    "attachment.interrupted": "Das Hochladen wurde unterbrochen. Versuchen Sie es mit derselben Datei erneut, um ihre Registrierung wiederherzustellen.",
    "attachment.interruptedRetry": "Hochladen unterbrochen. Versuchen Sie es mit dieser Datei erneut.",
    "attachment.lane": "Spur",
    "attachment.libraryName": "Bibliotheksname",
    "attachment.libraryReady": "{name} · Bibliothek registriert. Beschreiben Sie die Analyse in Ihrer Nachricht. Die Erzeugung von Fragmenten erfordert einen qualifizierten Kontext.",
    "attachment.libraryUnselected": "{name} · Bibliothek registriert, nicht ausgewählt. Entfernen Sie die aktuelle Eingabeauswahl, bevor Sie diese Bibliothek auswählen.",
    "attachment.limit": "Die Dateigröße überschreitet das Serverlimit von {limit} pro Datei. Entfernen Sie die Datei oder bitten Sie den Betreiber, das Limit anzuheben. Versuchen Sie es anschließend erneut.",
    "attachment.memberIdentity": "{name} · {library} · {role} · Spur {lane} / Abschnitt {chunk}",
    "attachment.memberReady": "{name} · Datei registriert. Laden Sie die übrigen deklarierten Rollen hoch und vervollständigen Sie dann die FASTQ-Bibliothek.",
    "attachment.missingSubmission": "Kein dauerhaft gespeicherter Gesprächsschritt gefunden. Öffnen Sie die Sitzung erneut, um fortzufahren.",
    "attachment.mixedInputs": "Es liegen sowohl neue H5AD-Anhänge als auch zuvor ausgewählte Eingaben vor. Entfernen Sie vor dem Senden die frühere Auswahl oder die neuen H5AD-Anhänge.",
    "attachment.ncbiTaxonomyIdForANewSpecies": "NCBI-Taxonomie-ID für eine neue Art",
    "attachment.noRetained": "In dieser Sitzung sind keine hochgeladenen Dateien verfügbar.",
    "attachment.noStructuredInputs": "Keine strukturierten Eingaben",
    "attachment.noUploadedInputSelected": "Keine hochgeladene Eingabe ausgewählt",
    "attachment.orderedInputs": "Wählen Sie die Eingaben der Reihe nach und beschreiben Sie ihre Rollen in der Nachricht. Wählen Sie bis zu 8 H5AD-Dateien oder TSV-Dateien mit der genauen Gruppierung. Die Auswahl startet keine Analyse.",
    "attachment.pairedTbiIndexOptional": "Zugehöriger TBI-Index (optional)",
    "attachment.parameterScope": "Geben Sie den Wert und die zugehörige Operation an.",
    "attachment.plainFastq": "Unkomprimiertes FASTQ",
    "attachment.progress": "Upload-Fortschritt für {file}",
    "attachment.r1Genomic": "R1 (genomisch)",
    "attachment.r2ABarcodeBGenomic": "R2 (A: Barcode / B: genomisch)",
    "attachment.r3GenomicLayoutA": "R3 (genomisch, Layout A)",
    "attachment.readLayout": "Read-Layout",
    "attachment.refreshLost": "Übertragung nach dem Neuladen nicht verfügbar. Entfernen Sie die Datei und wählen Sie sie erneut aus.",
    "attachment.registered": "{name} · registriert. Beschreiben Sie den Auftrag für Agent und senden Sie Ihre Nachricht.",
    "attachment.registeredEligibility": "Hochgeladen · Eignung wird bei der Analyse geprüft",
    "attachment.registeredInputs": "Registrierte Eingaben",
    "attachment.registeredUnselected": "{name} · Datei registriert, nicht ausgewählt. Entfernen Sie die aktuelle Eingabeauswahl, bevor Sie diese Datei auswählen.",
    "attachment.registering": "Übertragung abgeschlossen. Registrierung ausstehend…",
    "attachment.registrationFailed": "Die Datei konnte nicht registriert werden.",
    "attachment.remove": "Entfernen",
    "attachment.removeAttachment": "Anhang entfernen",
    "attachment.removeFile": "Datei entfernen",
    "attachment.removeIndex": "Index entfernen",
    "attachment.removeSelected": "{name} aus den ausgewählten Eingaben entfernen",
    "attachment.reopenReference": "Öffnen Sie die ausstehende Referenzanforderung erneut.",
    "attachment.requestRejected": "Anfrage abgelehnt",
    "attachment.retry": "Erneut versuchen",
    "attachment.retryUpload": "Erneut hochladen",
    "attachment.roleOfTheNextFile": "Rolle der nächsten Datei",
    "attachment.scatacSeqBam": "scATAC-seq-BAM",
    "attachment.scatacSeqFastqLibrary": "scATAC-seq-FASTQ-Bibliothek",
    "attachment.selectLibraryMembers": "Wählen Sie vollständige Dateien einer einzelnen deklarierten Bibliothek aus. Vervollständigen Sie die Bibliothek, bevor Sie sie für eine Gesprächsanfrage auswählen.",
    "attachment.serverUploadsDisabled": "Dateiuploads sind auf diesem Server nicht konfiguriert.",
    "attachment.share": "Für künftige Laboranalysen freigeben",
    "attachment.shared": "In der gemeinsamen Bibliothek verfügbar",
    "attachment.sharedDisabled": "Es ist keine gemeinsame Referenzbibliothek konfiguriert.",
    "attachment.sharedEmpty": "Diese Sitzung enthält noch keine wiederverwendbaren Referenzen.",
    "attachment.sharedOpen": "Öffnen Sie eine Sitzung, um ihre Referenzen anzuzeigen.",
    "attachment.sharedReferenceHelp": "Hochgeladene Referenzen bleiben privat. Geben Sie nur Referenzen frei, die andere im Labor für künftige Analysen verwenden dürfen. Experimentelle Datensätze werden der gemeinsamen Bibliothek nie hinzugefügt.",
    "attachment.sourceSelected": "{files} · ausgewählt. Laden Sie diese Quelle hoch, bevor Sie Ihre Anfrage senden.",
    "attachment.title": "Daten anhängen",
    "attachment.tooMany": "Pro Nachricht sind höchstens 16 Anhänge möglich. Entfernen Sie eine Datei, bevor Sie weitere hinzufügen.",
    "attachment.transferCompleteRegistering": "Übertragung abgeschlossen · Registrierung läuft…",
    "attachment.unavailable": "Anhänge sind auf diesem Server nicht verfügbar.",
    "attachment.unconfirmed": "Dieser Anhang konnte nicht bestätigt werden. Öffnen Sie die Sitzung für einen neuen Versuch oder entfernen Sie den Anhang.",
    "attachment.unknownSubmission": "Sendestatus nicht verfügbar. Wiederholen Sie dieselbe Übermittlung oder öffnen Sie die Sitzung erneut.",
    "attachment.unreadable": "Die Antwort auf den Upload ist nicht lesbar. Laden Sie dieselbe Datei erneut hoch, um ihre Registrierung wiederherzustellen.",
    "attachment.unspecified": "nicht angegeben",
    "attachment.upload": "Hochladen",
    "attachment.uploadFailed": "Hochladen fehlgeschlagen",
    "attachment.uploadGeneIdentifierMapping": "Zuordnung von Genkennungen hochladen",
    "attachment.uploadGoAnnotations": "GO-Annotationen hochladen",
    "attachment.uploadGoOntology": "GO-Ontologie hochladen",
    "attachment.uploadNewFiles": "Neue Dateien hochladen",
    "attachment.uploadProgress": "{file} wird hochgeladen · {percent} %",
    "attachment.uploadReusableGeneAnnotation": "Wiederverwendbare Genannotation hochladen",
    "attachment.uploadReusableGeneRelationships": "Wiederverwendbare Genbeziehungen hochladen",
    "attachment.uploadReusableLiftoverChain": "Wiederverwendbare liftOver-Kette hochladen",
    "attachment.uploadReusableReferenceFasta": "Wiederverwendbare Referenz-FASTA hochladen",
    "attachment.uploadStart": "{file} wird hochgeladen…",
    "attachment.uploading": "Wird hochgeladen",
    "attachment.verifyReference": "Referenz hochgeladen. Die ausgewählte wissenschaftliche Ressource wird geprüft…",
    "attachment.waitForUploads": "Warten Sie vor dem Senden auf den Abschluss der Uploads. Entfernen Sie fehlgeschlagene Dateien oder laden Sie sie erneut hoch.",
    "attachment.waitingToUpload": "Warten auf Upload",
    "clarification.continue": "Bestätigen und fortfahren",
    "clarification.correct": "Angaben korrigieren",
    "clarification.pending": "Rückfrage",
    "clarification.plotField": "Welches Beobachtungsfeld soll diese Abbildung einfärben?",
    "clarification.plotFieldCount": "{field} ({count} beobachtete Kategorien)",
    "clarification.previousReference": "Zuvor als Referenz verwendet",
    "clarification.provideDetails": "Weitere Angaben erforderlich",
    "clarification.roleFile": "Datei für {role}",
    "clustering.actualCount": "Tatsächliche Clusterzahl",
    "clustering.aswStrategy": "ASW-Auswahl",
    "clustering.binarySearch": "Binäre Suche",
    "clustering.candidate": "Gespeichertes Ergebnis",
    "clustering.candidateAccepted": "Gespeichertes Ergebnis angenommen",
    "clustering.candidateLabel": "{count} Cluster · Auflösung {resolution}",
    "clustering.conflictQuestion": "Welche Einstellungen sollen für das Clustering gelten?",
    "clustering.countSource": "Quelle der Zielzahl",
    "clustering.directCount": "Direkte native Clusterzahl",
    "clustering.explicitCount": "Vorgegebene Zahl verwenden",
    "clustering.explicitSettings": "Angegebene native Einstellungen verwenden",
    "clustering.fixedCount": "Feste Clusterzahl",
    "clustering.fixedResolution": "Feste Auflösung",
    "clustering.lowerResolution": "Untere Auflösungsgrenze",
    "clustering.matchStatus": "Übereinstimmung",
    "clustering.matched": "Exakte Übereinstimmung",
    "clustering.maxTrials": "Maximale Zahl der Versuche",
    "clustering.nativeDefaults": "Native Standardwerte",
    "clustering.observedCategories": "Kategorien · {count}",
    "clustering.recordedValue": "Erfasster Wert {value}",
    "clustering.referenceCount": "Beobachtete Referenzkategorien zählen",
    "clustering.referenceField": "Referenzlabel-Feld",
    "clustering.referenceQuestion": "Welches Referenzlabel-Feld soll die Zielzahl bestimmen? Die angezeigten Zahlen geben die beobachteten Kategorien an.",
    "clustering.selectedResolution": "Gewählte Auflösung",
    "clustering.strategy": "Strategie für Clusterparameter",
    "clustering.targetCount": "Zielzahl der Cluster",
    "clustering.targetStrategy": "Suche nach Zielzahl der Cluster",
    "clustering.trials": "Suchversuche",
    "clustering.unmatched": "Keine exakte Übereinstimmung gefunden",
    "clustering.upperResolution": "Obere Auflösungsgrenze",
    "composer.hint": "Beschreiben Sie eine Analyse, fragen Sie nach einem Ergebnis oder beantworten Sie die Frage von Agent…",
    "composer.keyboardHelp": "Enter zum Senden · Umschalt+Enter für einen Zeilenumbruch",
    "composer.resizeHeight": "Höhe des Nachrichtenfelds anpassen",
    "conversation.acceptedContinuation": "Ergebnis der Fortsetzung akzeptiert. Frühere Unterbrechungshinweise beziehen sich auf vorherige Versuche.",
    "conversation.attachAFile": "Datei anhängen",
    "conversation.attachedToThisRequest": "Dieser Anfrage beigefügt",
    "conversation.awaitingInputSelection": "Warten auf Eingabeauswahl",
    "conversation.checkpoint": "Erfasste Basisrevision: {revision} · Generation: {generation}",
    "conversation.chooseATissueScope": "Gewebeumfang auswählen",
    "conversation.chooseFile": "Datei auswählen",
    "conversation.continueFromThisResult": "Mit diesem Ergebnis fortfahren",
    "conversation.emptyHistory": "Noch keine Dialogschritte.",
    "conversation.exactCitations": "Genaue Quellenverweise",
    "conversation.explanation": "Erläuterung",
    "conversation.missingTargets": "Für diesen Gesprächsschritt wurden keine Details zum Ergebnisverweis gespeichert.",
    "conversation.modelProfile": "Das für diesen Gesprächsschritt erfasste Profil identifiziert das Modell.",
    "conversation.no": "Nein",
    "conversation.noneSpecified": "Keine Angabe",
    "conversation.notUsedByThisRequest": "Für diese Anfrage nicht verwendet",
    "conversation.openingWorkspace": "Arbeitsbereich wird geöffnet…",
    "conversation.output": "Ausgabe",
    "conversation.readyToRun": "Die Analyse ist vorbereitet. Starten Sie sie, sobald Sie fortfahren möchten.",
    "conversation.recoverSavedProgress": "Gespeicherten Fortschritt wiederherstellen",
    "conversation.recoveringSavedProgress": "Gespeicherter Fortschritt wird wiederhergestellt…",
    "conversation.refreshAnalysisInputs": "Verfügbare Eingaben aktualisieren",
    "conversation.researcher": "Sie",
    "conversation.resultReference": "Ergebnisverweis",
    "conversation.resumeAnalysis": "Analyse fortsetzen",
    "conversation.revision": "Revision",
    "conversation.runPreparedAnalysis": "Vorbereitete Analyse starten",
    "conversation.savedResponse": "Gespeicherte Antwort",
    "conversation.selectedForAnalysis": "Für die Analyse ausgewählt",
    "conversation.startWithYourDataOrAQuestion": "Beginnen Sie mit Ihren Daten oder einer Frage.",
    "conversation.subject": "Gegenstand",
    "conversation.title": "Gespräch",
    "conversation.turn": "Gesprächsschritt",
    "conversation.turnDetails": "Details zum Gesprächsschritt",
    "conversation.turnHistory": "Verlauf der Dialogschritte",
    "conversation.unusedAttachments": "Einige Anhänge wurden für diese Anfrage nicht verwendet",
    "conversation.useThisFile": "Diese Datei verwenden",
    "conversation.useUploadedFiles": "Hochgeladene Dateien verwenden",
    "conversation.usedInTheAcceptedAnalysis": "In der akzeptierten Analyse verwendet",
    "conversation.viewResultDetails": "Ergebnisdetails anzeigen",
    "conversation.welcomeHelp": "Hängen Sie Dateien an oder beschreiben Sie, was Sie herausfinden möchten.",
    "conversation.yes": "Ja",
    "downloadError.compact": "Falls kein integrierter Export verfügbar ist, können Sie die kompakten Ergebnisse weiterverwenden.",
    "downloadError.heading": "Download konnte nicht vorbereitet werden",
    "downloadError.retry": "Kehren Sie zum Analyse-Tab zurück und versuchen Sie den Download erneut. Akzeptierte wissenschaftliche Ergebnisse bleiben verfügbar.",
    "downloadError.title": "Wissenschaftlicher Download",
    "downloads.png": "Original-PNG herunterladen",
    "editor.advancedParameters": "Erweiterte Parameter",
    "editor.annotationMethod": "Annotationsmethode",
    "editor.applyAndContinue": "Anwenden und fortfahren",
    "editor.boolean": "Boolescher Wert",
    "editor.cellTypeAnnotation": "Zelltypannotation",
    "editor.choice": "Auswahl",
    "editor.chooseFunction": "Funktion für diesen Wert auswählen",
    "editor.chooseTrueOrFalse": "Wählen Sie wahr oder falsch.",
    "editor.cluster": "Cluster",
    "editor.enterAJsonArray": "Geben Sie ein JSON-Array ein.",
    "editor.enterAJsonObject": "Geben Sie ein JSON-Objekt ein.",
    "editor.enterAValueOfAtLeastMinimum": "Geben Sie einen Wert von mindestens {minimum} ein.",
    "editor.enterCommaSeparatedNumbers": "Geben Sie durch Kommas getrennte Zahlen ein.",
    "editor.functionRequested": "Angeforderte native Funktion",
    "editor.functionRequired": "Wählen Sie die für diesen Parameter angeforderte native Funktion.",
    "editor.geneActivityFunction": "Gene-Activity-Funktion",
    "editor.geneActivityUseX": "Gene Activity: use_x",
    "editor.jsonArray": "JSON-Array",
    "editor.jsonObject": "JSON-Objekt",
    "editor.keepRecorded": "Geben Sie {name} ein oder behalten Sie den gespeicherten Wert bei.",
    "editor.markerReference": "Markerreferenz",
    "editor.maximumAnnotationDepth": "Maximale Annotationstiefe",
    "editor.noChanges": "Ändern Sie vor dem Start mindestens einen Parameter.",
    "editor.noParams": "Keine anpassbaren Parameter für diesen Schritt.",
    "editor.number": "Zahl",
    "editor.numberList": "Zahlenliste",
    "editor.numberOrText": "Zahl oder Text",
    "editor.parameterNameRequiresANumber": "Parameter {name} erfordert eine Zahl.",
    "editor.parameterNameRequiresAWholeNumber": "Parameter {name} erfordert eine ganze Zahl.",
    "editor.pendingValue": "Geben Sie den angeforderten Wert ein, um Ihre ausstehende Anfrage fortzusetzen.",
    "editor.population": "Population",
    "editor.preserveOmission": " · Kein Wert erfasst. Lassen Sie das Feld leer, um die Auslassung beizubehalten.",
    "editor.previousValue": " · Erfasster vorheriger Wert: {value}",
    "editor.readOnly": "Schreibgeschützt",
    "editor.recordedDefault": " · Nativ oder standardmäßig bei Auslassung: {value}",
    "editor.recordedExecutionDetails": "Erfasste Ausführungsdetails",
    "editor.recordedSettings": "Gespeicherte Einstellungen",
    "editor.resolveQuestion": " · Geben Sie einen Wert ein, um diese Frage zu beantworten.",
    "editor.run": "Mit Änderungen ausführen",
    "editor.selectAll": "Alle auswählen",
    "editor.selectedAnalysis": "Ausgewählte Analyse: {selected} · Nur Änderungen werden übermittelt. Unveränderte Schritte werden nach Möglichkeit wiederverwendet.",
    "editor.set": "{name} festlegen",
    "editor.setNull": "{name} explizit auf null setzen",
    "editor.sharedPreparation": "Gemeinsame Vorbereitung",
    "editor.staleDialog": "Das Gespräch hat sich geändert. Öffnen Sie den Parameterdialog für das gewünschte Ergebnis erneut.",
    "editor.supplyRequestedParameter": "Angeforderten Parameter angeben",
    "editor.text": "Text",
    "editor.textList": "Textliste",
    "editor.tissueContext": "Gewebekontext",
    "editor.title": "Parameter anpassen",
    "editor.valueType": "Werttyp für {argument} in {step}",
    "editor.youCanSupplyThisValueInYourReply": "Sie können diesen Wert in Ihrer Antwort angeben.",
    "error.applicationFailed": "Die Anwendung konnte diesen Gesprächsschritt nicht abschließen.",
    "error.attachmentsDisabled": "Wissenschaftliche Anhänge sind nicht konfiguriert.",
    "error.bamLibraryContextRequired": "Wählen Sie für genau diese BAM-Datei einen freigegebenen Paired-ATAC-Bibliothekskontext mit festgelegten Deklarationen für korrigierte Zellbarcodes (CB).",
    "error.bamProfileRequired": "Wählen Sie vor der Fragmentvorbereitung das qualifizierte Paired-ATAC-Quellprofil für BAM aus.",
    "error.bamReferenceRequired": "Wählen Sie ein freigegebenes Referenzpaket für Mensch/hg38 oder Maus/mm10, das mit dieser BAM-Datei kompatibel ist.",
    "error.bamResourceAmbiguous": "Es sind mehrere BAM-Standardkontexte konfiguriert. Wählen Sie den qualifizierten Kontext vor der Fragmentvorbereitung ausdrücklich aus.",
    "error.bamSourceMismatch": "Der Plan verwendet die ausgewählte registrierte BAM-Datei und den qualifizierten Kontext nicht wie angegeben.",
    "error.bamSourceRequired": "Laden Sie eine BAM-Quelle hoch und wählen Sie sie aus, bevor Sie diesen qualifizierten Kontext verwenden.",
    "error.binaryStream": "Senden Sie die Datei als Binärdatenstrom.",
    "error.changedSession": "Die Sitzung hat sich geändert. Öffnen Sie sie erneut, bevor Sie einen neuen Gesprächsschritt senden.",
    "error.downloadBusy": "Die Download-Kapazität ist ausgelastet. Warten Sie auf den Abschluss eines laufenden Downloads und versuchen Sie es erneut.",
    "error.epizooResourceConsumptionMismatch": "Der Plan verwendet die ausgewählte EpiZoo-Ressource und die zugehörigen Deklarationen nicht wie angegeben.",
    "error.epizooResourceRequired": "Wählen Sie das akzeptierte EpiZoo-Zielmodell für die Inferenz.",
    "error.fastqCollectionIncomplete": "In der FASTQ-Bibliothek fehlen erforderliche Read-Rollen.",
    "error.fastqCollectionInvalid": "Die Deklarationen der FASTQ-Bibliothek widersprechen sich oder verwenden ein nicht unterstütztes Layout oder eine nicht unterstützte Rolle.",
    "error.fastqCollectionRequired": "Vervollständigen Sie die FASTQ-Bibliothek und wählen Sie sie aus, bevor Sie eine wissenschaftliche Operation für ihre Dateien anfordern.",
    "error.fastqLibraryContextRequired": "Wählen Sie einen freigegebenen Bibliothekskontext, der genau diese FASTQ-Quellen, die Barcode-Regeln, den Namensraum und die gültige Positivliste zusammenführt.",
    "error.fastqReferenceRequired": "Wählen Sie ein freigegebenes Referenzpaket für Mensch/hg38 oder Maus/mm10, das mit dieser FASTQ-Bibliothek kompatibel ist.",
    "error.fastqResourceAmbiguous": "Es sind mehrere FASTQ-Standardkontexte konfiguriert. Wählen Sie den qualifizierten Kontext vor der Fragmentvorbereitung ausdrücklich aus.",
    "error.fastqSourceMismatch": "Der Plan verwendet die ausgewählte registrierte FASTQ-Bibliothek und den qualifizierten Kontext nicht wie angegeben.",
    "error.fastqSourceRequired": "Laden Sie eine FASTQ-Bibliothek hoch und vervollständigen Sie sie, bevor Sie diesen qualifizierten Kontext verwenden.",
    "error.fileLimit": "Die akzeptierte wissenschaftliche Datei überschreitet das konfigurierte Download-Limit.",
    "error.fileUnavailable": "Die akzeptierte wissenschaftliche Datei ist nicht verfügbar oder nicht zum Download zugelassen.",
    "error.fragmentsNamespaceRequired": "Deklarieren Sie den Verarbeitungsnamensraum für diese Fragmentquelle.",
    "error.fragmentsProfileRequired": "Deklarieren Sie das unterstützte Quellprofil für externe Fragmente.",
    "error.fragmentsReferenceRequired": "Wählen Sie ein freigegebenes Referenzpaket für die deklarierte Art und das deklarierte Assembly.",
    "error.fragmentsResourceAmbiguous": "Es sind mehrere Fragmentvorgaben konfiguriert. Wählen Sie die Referenz- und Quelldeklarationen ausdrücklich aus.",
    "error.fragmentsResourceRequired": "Wählen Sie freigegebene Referenz- und Quelldeklarationen für Fragmente oder bitten Sie den Betreiber, diese zu konfigurieren.",
    "error.fragmentsSourceMismatch": "Der Plan verwendet die ausgewählte registrierte Fragmentquelle und die zugehörigen Deklarationen nicht wie angegeben.",
    "error.fragmentsSourceRequired": "Laden Sie eine externe Fragmentquelle hoch und wählen Sie sie aus, bevor Sie diese Deklarationen verwenden.",
    "error.genericRequest": "Agent konnte diese Anfrage nicht abschließen.",
    "error.h5adSourceMismatch": "Der Plan verwendet die ausgewählte registrierte H5AD-Datei nicht.",
    "error.h5adSpeciesRequired": "Deklarieren Sie für die Inferenz mit dem Zielmodell die Art des Datensatzes.",
    "error.httpOperation": "Die angeforderte HTTP-Operation ist nicht verfügbar.",
    "error.incompleteIndex": "Die Übertragung des zugehörigen Index ist unvollständig.",
    "error.intentBinding": "Die interpretierte Anfrage konnte den angebotenen Daten oder Ergebnissen nicht zugeordnet werden. Es wurde keine neue Analyse gestartet.",
    "error.interruptedRecovery": "Diese Interaktion endete, bevor eine Antwort gespeichert wurde. Senden Sie zum Fortfahren eine neue Nachricht. Die wissenschaftliche Ausführung wurde nicht fortgesetzt.",
    "error.invalidHttp": "Die HTTP-Anfrage ist ungültig.",
    "error.invalidInput": "Die interaktive Anfrage ist ungültig.",
    "error.invalidSession": "Die Sitzung ist nicht verfügbar oder ungültig.",
    "error.localResourceAccessInvalid": "Die lokale Quelle ist nicht verfügbar oder liegt außerhalb der freigegebenen Quellenrichtlinie.",
    "error.localResourceBindingInvalid": "Die Bindung der registrierten Eingabe oder ihre expliziten wissenschaftlichen Deklarationen sind ungültig.",
    "error.localResourceConflict": "Diese Registrierungskennung gehört bereits zu einem anderen Quelldatensatz.",
    "error.localResourceConsumptionMismatch": "Der Plan verwendet die ausgewählten wissenschaftlichen Ressourcen nicht mit ihren exakten Bindungen.",
    "error.localResourceDeclarationRequired": "Erforderliche explizite Deklarationen für die wissenschaftlichen Eingaben fehlen.",
    "error.localResourceDiscoveryLimit": "Die Liste registrierter Ressourcen überschreitet die unterstützte Grenze.",
    "error.localResourceIntegrityInvalid": "Der Byteinhalt der lokalen Quelle stimmt nicht mehr mit der registrierten Identität überein.",
    "error.localResourceOperationUnsupported": "Die Bindung lokaler Ressourcen unterstützt diese Operation nicht.",
    "error.localResourceRecordInvalid": "Der lokale Ressourceneintrag ist unvollständig, beschädigt oder ungültig.",
    "error.localResourceTypeUnsupported": "Der deklarierte lokale Eingabetyp wird nicht unterstützt.",
    "error.localResourceUnavailable": "Die registrierte lokale Ressource ist nicht verfügbar.",
    "error.matrixLimit": "Die akzeptierte Matrix überschreitet das konfigurierte Download-Limit.",
    "error.matrixUnavailable": "Die akzeptierte Matrix ist nicht verfügbar oder nicht zum Download zugelassen.",
    "error.missingArtifact": "Das akzeptierte Darstellungsartefakt ist nicht verfügbar.",
    "error.missingPresentation": "Für diesen früheren Gesprächsschritt ist keine gespeicherte Anzeigeantwort verfügbar.",
    "error.missingReference": "Der angeforderte Gesprächsschritt, die Revision oder die Referenz ist nicht verfügbar.",
    "error.missingScientificFile": "Die akzeptierte wissenschaftliche Datei ist nicht verfügbar.",
    "error.missingSession": "Dieses Gespräch ist auf diesem Server nicht mehr vorhanden.",
    "error.modelLimit": "Der akzeptierte Modellprüfpunkt überschreitet die konfigurierte Download-Kapazität.",
    "error.modelUnavailable": "Das angeforderte Modellprofil wird nicht angeboten oder ist nicht verfügbar.",
    "error.multiInputRoleInvalid": "Die ausgewählten Eingaben benötigen unterschiedliche, unterstützte wissenschaftliche Rollen.",
    "error.multiInputSourceMismatch": "Der Plan verwendet die ausgewählten Eingaben nicht exakt in den deklarierten wissenschaftlichen Rollen.",
    "error.nativeExecutionBusy": "Der konfigurierte native Ausführungsplatz ist belegt. Es wurde keine weitere Aufgabe gestartet. Bitten Sie den Betrieb, die Verfügbarkeit zu prüfen.",
    "error.nativeExecutionFailed": "Die isolierte native Aufgabe ist fehlgeschlagen. Die Betriebsdiagnose wurde gespeichert. Es gab weder eine wissenschaftliche Schlussfolgerung noch einen automatischen Neuversuch.",
    "error.nativeExecutionTimeout": "Die native Aufgabe hat die konfigurierte Laufzeit überschritten. Ihr Prozessbaum wurde beendet. Es gab keinen automatischen Neuversuch.",
    "error.nativeExecutionUnavailable": "Das konfigurierte native Ausführungs-Backend ist nicht verfügbar oder konnte die Bereinigung nicht bestätigen. Bitten Sie den Betrieb, die Diagnose zu prüfen. Es gab keinen automatischen Neuversuch.",
    "error.nativeMemoryExhausted": "Die native Aufgabe hat den konfigurierten Speicher ausgeschöpft. Es wurde kein wissenschaftliches Ergebnis übernommen, kein Neuversuch gestartet und keine Datenmenge reduziert.",
    "error.nativeScientificRuntime": "Die isolierte wissenschaftliche Laufzeitumgebung ist nicht verfügbar oder inkompatibel. Lassen Sie sie vor einem erneuten Versuch reparieren.",
    "error.nativeScientificRuntimeNamed": "Die isolierte wissenschaftliche Laufzeitumgebung {runtime} ist nicht verfügbar oder inkompatibel. Lassen Sie sie vor einem erneuten Versuch reparieren.",
    "error.planningInterrupted": "Die Planung wurde unterbrochen, bevor ein fortsetzbarer Plan gespeichert wurde.",
    "error.pngType": "Dieses Artefakt ist keine unterstützte PNG-Abbildung.",
    "error.processing": "Dieser Gesprächsschritt wird bereits verarbeitet.",
    "error.processingInterrupted": "Die Verarbeitung endete, bevor die Antwort gespeichert wurde. Vorhandene wissenschaftliche Ergebnisse bleiben erhalten. Erneutes Öffnen oder Wiederholen der Anfrage führt die Analyse nicht nochmals aus.",
    "error.referenceQualification": "Referenzqualifikation fehlgeschlagen. Prüfen Sie FASTA, den optionalen FAI-Index sowie die genauen Contigs und Koordinaten der Merkmale.",
    "error.requestFailed": "Die Anwendung konnte diese Anfrage nicht abschließen.",
    "error.requestSize": "Die Anfrage ist zu groß.",
    "error.runCancelled": "Der Lauf wurde an einem Prüfpunkt abgebrochen.",
    "error.sameOrigin": "Verwenden Sie die Agent-Anwendung desselben Ursprungs.",
    "error.savedEvidence": "Die für diese Antwort gespeicherten Belege sind nicht verfügbar oder ungültig.",
    "error.scientificArgumentsInvalid": "Die Argumente des wissenschaftlichen Werkzeugs sind ungültig.",
    "error.sendJson": "Senden Sie eine gültige JSON-Anfrage.",
    "error.stepCancelled": "Der Lauf wurde abgebrochen, bevor dieser Schritt begonnen hat.",
    "error.turnConflict": "Diese Gesprächsschrittkennung gehört bereits zu einer anderen Übermittlung.",
    "error.unreachable": "Agent ist nicht erreichbar. Die ID des übermittelten Gesprächsschritts bleibt für Statusabfragen oder eine identische Wiederholung erhalten.",
    "error.unreadable": "Agent hat eine unlesbare Antwort zurückgegeben.",
    "error.uploadBusy": "Die Upload-Kapazität ist ausgelastet. Versuchen Sie es mit demselben Anhang erneut.",
    "error.uploadConflict": "Diese Upload-Kennung gehört bereits zu anderen Dateibytes oder Metadaten.",
    "error.uploadInterrupted": "Die Dateiübertragung wurde nicht abgeschlossen. Versuchen Sie es mit demselben Anhang erneut.",
    "error.uploadRequest": "Die Upload-Anfrage ist ungültig.",
    "error.uploadRequestInvalid": "Senden Sie eine Datei mit gültiger Upload-Kennung und gültigem Dateinamen.",
    "error.uploadStorageExhausted": "Der Upload-Speicher ist voll oder das Speicherkontingent ist ausgeschöpft. Bitten Sie den Betreiber, Speicherplatz freizugeben, und wiederholen Sie den Upload desselben Anhangs.",
    "error.uploadStorageInvalid": "Der kontrollierte Upload-Speicherort ist nicht verfügbar oder unsicher.",
    "error.uploadStorageLimit": "Die maximale Dateianzahl am kontrollierten Upload-Speicherort ist erreicht.",
    "error.uploadTooLarge": "Der Anhang überschreitet die konfigurierte maximale Upload-Größe.",
    "error.uploadTooLargeDetailed": "Das konfigurierte Upload-Limit beträgt {max_bytes} Byte pro Datei. Bitten Sie den Betreiber, upload_max_bytes für diese Eingabe zu prüfen.",
    "error.workersBusy": "Alle lokalen Prozesse für Gesprächsschritte sind ausgelastet. Wiederholen Sie diese Übermittlung in Kürze.",
    "evidence.authorityScope": "Geltungsbereich",
    "evidence.availability": "Verfügbarkeit: {status}\nUmfang: {scope} · Generation: {generation}",
    "evidence.backgroundHits": "Treffer im Hintergrund (K)",
    "evidence.backgroundSize": "Hintergrund (N)",
    "evidence.checks": "Akzeptierte Prüfergebnisse",
    "evidence.chooseField": "Wählen Sie ein akzeptiertes Feld und dann „Belege anzeigen“, um den genauen Wert zu lesen.",
    "evidence.contract": "Ergebnisvertrag",
    "evidence.coverage": "Abdeckung",
    "evidence.dependency": "Abhängigkeit des Schritts: {step}",
    "evidence.derivation": "Quellen der deskriptiven Auswertung und Abdeckung",
    "evidence.digest": "SHA der Belege",
    "evidence.displayFailure": "Die akzeptierten Belege wurden empfangen, konnten aber in diesem Browser nicht angezeigt werden. Laden Sie die Seite erneut.",
    "evidence.downloadReport": "Nachweisbericht herunterladen",
    "evidence.facts": "Akzeptierte Fakten im erfassten Umfang",
    "evidence.limitations": "Einschränkungen",
    "evidence.lineage": "Akzeptierte Herkunftskette",
    "evidence.missingAuthority": "Für dieses akzeptierte Ergebnis ist keine wiederverwendbare wissenschaftliche Grundlage verfügbar.",
    "evidence.missingValue": "Kein akzeptierter Wert",
    "evidence.noSections": "Für diese Ausgabe gibt es keinen geprüften Abschnitt mit detaillierten Belegen.",
    "evidence.noValue": "Es ist kein akzeptierter Wert verfügbar.",
    "evidence.notRecorded": "Nicht erfasst",
    "evidence.omitted": "Ausgelassen",
    "evidence.operation": "Akzeptierte Operation: {operation}.",
    "evidence.output": "Quellausgabe",
    "evidence.partialCoverage": "Teilweise Abdeckung. Aus ausgelassenen Einträgen lässt sich keine Abwesenheit ableiten.",
    "evidence.priorInput": "Verwendete frühere akzeptierte Eingabe: {argument}. Diese Bindung dokumentiert die Wiederverwendung einer früheren Eingabe.",
    "evidence.reading": "Akzeptierte Belege werden gelesen…",
    "evidence.recordedNull": "Erfasster null-Wert",
    "evidence.recovery": "Wiederherstellungsvertrag",
    "evidence.renderFailure": "Die akzeptierten Belege konnten nicht dargestellt werden.",
    "evidence.reportHelp": "Der vollständige Nachweis enthält die akzeptierten Fakten, ihre Quellen und Einschränkungen.",
    "evidence.reportTitle": "Nachweise und Herkunft",
    "evidence.run": "Quellausführung",
    "evidence.runSha": "SHA des Ausführungsergebnisses",
    "evidence.show": "Belege anzeigen",
    "evidence.step": "Quellschritt",
    "evidence.stepSha": "SHA des akzeptierten Schritts",
    "evidence.targetHits": "Treffer im Ziel (O)",
    "evidence.targetSize": "Ziel (n)",
    "evidence.tool": "Werkzeug",
    "evidence.unavailable": "Nicht verfügbar",
    "evidence.unsupported": "Nicht unterstützt",
    "evidence.verification": "Überprüfung und Herkunft",
    "figure.ambiguousMarkers": " Ausgelassene mehrfach ausgewählte Namen: {count}. Die nativen Ränge bestimmen die Merkmalsspalte nicht eindeutig. Siehe vollständige Markerbelege.",
    "figure.analysisFigure": "Analyseabbildung",
    "figure.annotationLevel": "Annotationsebene",
    "figure.annotationUmapCaption": "Akzeptierte UMAP-Darstellung, nach hierarchischer Annotation eingefärbt, mit exakter Rückverfolgung zur Originalquelle und geordneten Zellen. Endgültige Labels können geerbt sein. annotation_status enthält die Belege der aktuellen Runde. Grau bedeutet nicht zugeordnet. Die Koordinaten wurden wiederverwendet.",
    "figure.attributionCaption": "Vorzeichenbehaftete Nukleotidbeiträge auf einer gemeinsamen Achse für die ausgewählten Zellgruppen. Graue Bereiche kennzeichnen nicht kodierte Basen.",
    "figure.categoricalCaption": "Akzeptierte UMAP-Koordinaten, eingefärbt nach dem erfassten kategorialen Feld. Bereitgestellte oder vorhergesagte Labels sind keine unabhängige Validierung.",
    "figure.clusterUmapCaption": "UMAP, eingefärbt nach akzeptierten nativen Clustern. Die Trennung ist deskriptiv und validiert die Zellidentität nicht unabhängig.",
    "figure.clusteringCaption": "Übereinstimmung der Cluster mit den erfassten Referenzlabels. Die Interpretation hängt von Herkunft und Unabhängigkeit der Referenz ab.",
    "figure.clusteringMetrics": "Übereinstimmung der Cluster",
    "figure.compositionCaption": "Die endgültigen Labels in cell_type_final können von einem Vorfahren geerbt sein. annotation_status hält mehrdeutige oder ungeklärte Belege der aktuellen Runde fest. Geerbte Labels liefern keine unabhängigen, gesicherten Subtypzuweisungen. Zweigkennungen bezeichnen rechnerisch bestimmte Populationen und belegen keine biologische Identität.",
    "figure.coordinateCaption": "Akzeptierte UMAP-Koordinaten. Diese Darstellung impliziert keine Cluster- oder Zelltypzuordnung.",
    "figure.figures": "Abbildungen",
    "figure.finalAnnotation": "Endgültige Annotation",
    "figure.genericCaption": "Veröffentlichte Abbildung. Einzelheiten zur Quelle stehen weiter unten.",
    "figure.hierarchyCaption": "Akzeptierte Zweigbeziehungen und tatsächliche Abbruchergebnisse. Rechnerische Unterteilungen sind keine unabhängig validierten Zelltypen.",
    "figure.historicalCaption": "Akzeptierte historische PNG-Datei. Metadaten zum Gegenstand der Abbildung fehlen. Ein Bezug zum ausgewählten Feld ist nicht belegt.",
    "figure.inspect": "PNG in Originalgröße öffnen",
    "figure.inspectAction": "Untersuchen",
    "figure.markerDotCaption": "Akzeptierte Gene Activity: Farbe = log1p(mittlere Genaktivität), Größe = Anteil mit Aktivität > 0. Repräsentative positive native Marker. Die Aktivität leitet sich aus der Zugänglichkeit ab und liefert weder eine Messung der RNA-Expression noch eine unabhängige Validierung.",
    "figure.markerHeatmapCaption": "Farbe = log1p(mittlere akzeptierte Genaktivität). Repräsentative positive native Marker. Die Aktivität ist aus der Zugänglichkeit abgeleitet und keine gemessene RNA-Expression. Die berücksichtigten Gruppen und Gene sind in der Grafik benannt.",
    "figure.markerUmapCaption": "Farbe = log1p(Gene Activity), ohne weitere Normalisierung. Alle Zellen verwenden dieselbe akzeptierte UMAP-Darstellung. Aus Zugänglichkeit abgeleitete Aktivität misst keine RNA-Expression. Native Marker können bei der Prüfung möglicher Annotationen und der Heterogenität innerhalb von Clustern helfen. Sie sind abhängige Belege und keine unabhängige biologische Validierung.",
    "figure.missingUmap": "Für diese Veröffentlichung war keine kompatible akzeptierte UMAP-Darstellung verfügbar.",
    "figure.motifWindowCaption": "Schattierungen markieren Kandidatenfenster. Untere Balken kennzeichnen das ausgerichtete Segment des ersten gemeldeten Tomtom-Treffers. Der Bericht enthält sämtliche Treffer.",
    "figure.previewUnavailable": "Abbildungsvorschau nicht verfügbar. Laden Sie die gespeicherte PNG-Datei zur Prüfung herunter. Es wurde keine Analyse wiederholt.",
    "figure.qcCaption": "Gespeicherte native QC-Messwerte und erfasste Ursprungspopulationen. Fehlende Werte sind ausdrücklich gekennzeichnet. Profile werden nach dem Filtern nicht neu berechnet. Die Schwellenwerte beschreiben das ausgewählte Filterergebnis.",
    "figure.reusedCoordinates": "Akzeptierte UMAP-Koordinaten aus {coordinateSource}. Kategorien: {field} aus {labelSource}. Für diese Abbildung wurde keine UMAP-Anpassung durchgeführt. Die genauen Quellen sind im technischen Bericht dokumentiert.",
    "figure.technicalReport": "Technischer Bericht",
    "guidance.candidateIdentity": "{capability} · Vorschlag {candidate} · Ursprungsschritt {turn}",
    "guidance.details": "Details",
    "guidance.evidenceHandles": "Belegreferenzen",
    "guidance.explicitInputs": "Explizite Eingaben",
    "guidance.guidanceScope": "Geltungsbereich der Vorschläge",
    "guidance.historical": "Erfasste Revision: {id}",
    "guidance.missingReadiness": "Für diesen früheren Vorschlag wurden keine Metadaten zur Ausführungsbereitschaft gespeichert.",
    "guidance.missingRevision": "Die Metadaten der erfassten Revision wurden in dieser früheren Ansicht nicht gespeichert.",
    "guidance.option": "Option",
    "guidance.planNotes": "Planbeschreibung",
    "guidance.planPreparation": "Planbeschreibung und Voraussetzungen",
    "guidance.readiness": "Ausführungsbereitschaft",
    "guidance.registered": "Registriert",
    "guidance.requestScope": "Umfang der Anfrage",
    "guidance.requiredParameters": "Erforderliche Parameter",
    "guidance.requiredPorts": "Erforderliche Ports",
    "guidance.requirements": "Analysevoraussetzungen",
    "guidance.start": "Diese Analyse starten",
    "guidance.title": "Vorgeschlagene Analysen",
    "native.acceptedResult": "Akzeptiertes Ergebnis",
    "native.argumentAcceptedResult": "Akzeptiertes Ergebnis für {name}",
    "native.argumentBoolean": "Boolescher Wert für {name}",
    "native.argumentChoice": "Auswahl für {name}",
    "native.argumentColumn": "Spalte für {name}",
    "native.argumentInputType": "Eingabetyp für {name}",
    "native.argumentMatrixOrientation": "Matrixausrichtung für {name}",
    "native.argumentSource": "Quelle für {name}",
    "native.argumentSparseFormat": "Dünnbesetztes Format für {name}",
    "native.argumentTableFormat": "Tabellenformat für {name}",
    "native.argumentUpload": "Upload für {name}",
    "native.argumentValue": "Wert für {name}",
    "native.awaitingAcceptance": "Annahme ausstehend",
    "native.callDetails": "Aufrufdetails",
    "native.callDetailsUnavailable": "Aufrufdetails nicht verfügbar.",
    "native.callId": "Aufruf-ID",
    "native.cellsFeatures": "Zellen × Merkmale",
    "native.chooseAFunction": "Funktion auswählen…",
    "native.chooseAPackage": "Paket auswählen…",
    "native.chooseAnAcceptedOutput": "Akzeptierte Ausgabe auswählen…",
    "native.chooseAnUploadedFile": "Hochgeladene Datei auswählen…",
    "native.chooseFile": "Datei für {name} auswählen",
    "native.classes": "Klassen",
    "native.completed": "Abgeschlossen",
    "native.completedWithoutADataResult": "Ohne Datenergebnis abgeschlossen.",
    "native.configuration": "Konfiguration",
    "native.constructor": "Konstruktoroptionen für GOEnrichmentStudyNS",
    "native.constructorHint": "Optionales Konstruktor-JSON (namespaces, propagate_counts, alpha, methods)",
    "native.csvCommaSeparated": "CSV (kommagetrennt)",
    "native.csvTsvColumnList": "CSV-/TSV-Spalte → Liste",
    "native.csvTsvDataframe": "CSV / TSV → DataFrame",
    "native.csvTsvMatrix": "CSV / TSV → Matrix",
    "native.datasetDimensions": "CellDataset-Standardwerte · human_num_ccres={human}, mouse_num_ccres={mouse}. Änderbare Werte verwenden die Dimensionen des vortrainierten Modells.",
    "native.default": "Standard",
    "native.disabledByNativeOptions": "Durch native Optionen deaktiviert",
    "native.documentation": "Native Dokumentation",
    "native.downloadUnavailable": "Download nicht verfügbar.",
    "native.downloads": "Downloads",
    "native.empty": "Noch keine gespeicherten Aufrufe",
    "native.emptyCollection": "Leere Sammlung.",
    "native.emptyHelp": "Rückgabewerte, geänderte Eingaben und Dateien erscheinen hier.",
    "native.emptyString": "Angegeben · leere Zeichenfolge",
    "native.epizooTrainer": "EpiZoo-Trainer",
    "native.exactColumnName": "Genauer Spaltenname",
    "native.executionDiagnostic": "Native Ausführung: {execution}. {diagnostic}",
    "native.explicitNull": "Angegeben · explizites null",
    "native.featuresCellsTranspose": "Merkmale × Zellen (transponiert)",
    "native.figurePreviewOnly": "Das gespeicherte Bild erhält die Abbildung. Python-Objekte Figure und Axes lassen sich nicht wiederherstellen.",
    "native.finalizing": "Wird abgeschlossen",
    "native.finishSavedResult": "Gespeichertes Ergebnis abschließen",
    "native.function": "Funktion",
    "native.functionCall": "Funktionsaufruf",
    "native.goAnnotation": "GO-Annotation",
    "native.goOntology": "GO-Ontologie",
    "native.h5adAnndata": "H5AD → AnnData",
    "native.h5adRMatrix": "H5AD → R-Matrix",
    "native.handle": "Ressourcenkennung",
    "native.heading": "Gespeicherte Ausgaben",
    "native.incompleteNativeComponents": "Unvollständige native Komponenten",
    "native.index": "Index",
    "native.indexedReferenceGenome": "Indiziertes Referenzgenom",
    "native.inputs": "Eingaben",
    "native.integerRange": "{name}: Geben Sie eine ganze Zahl ein, die dieser Browser exakt darstellen kann",
    "native.jsonValueListOrObject": "JSON-Wert, Liste oder Objekt",
    "native.latest": "Neueste",
    "native.length": "Länge",
    "native.libraryCheckpointStateDictionary": "Zustandswörterbuch eines Prüfpunkts aus der Bibliothek",
    "native.libraryGoStudy": "GOEnrichmentStudyNS aus Bibliotheksreferenzen",
    "native.loading": "Wird geladen…",
    "native.managedOutputFilename": "Verwalteter Ausgabedateiname",
    "native.member": "Mitglied",
    "native.model": "Vortrainiertes Modell",
    "native.modelFromLibrary": "Modell aus der Bibliothek",
    "native.modelOptions": "Optionen zur Modellerstellung. Wählen Sie EpiAgent_MSE oder EpiZooDI für die kontinuierliche Rekonstruktion.",
    "native.modifiedArgument": "{name} geändert",
    "native.modifiedInput": "Geänderte Eingabe",
    "native.names": "Namen",
    "native.nativeDataloader": "Nativer DataLoader",
    "native.nativeDefault": "Nativer Standardwert",
    "native.nativeFileInput": "Native Dateieingabe",
    "native.nativeWorkspaceView": "Ansicht des nativen Arbeitsbereichs",
    "native.newWorkspace": "Neuer Arbeitsbereich",
    "native.noFunctionMetadataAvailable": "Keine Funktionsmetadaten verfügbar.",
    "native.noFunctionsAvailable": "Keine Funktionen verfügbar.",
    "native.noInstalledPackagesAvailable": "Keine installierten Pakete verfügbar.",
    "native.noSignature": "Die Signatur der installierten Funktion ist nicht einsehbar.",
    "native.nullOption": "Explizites null",
    "native.number": "Geben Sie eine endliche Zahl ein.",
    "native.numericArray": "Numerisches Array",
    "native.numpyArrayFile": "NumPy-Arraydatei",
    "native.omitted": "Ausgelassen",
    "native.package": "Paket",
    "native.parameterValue": "Parameterwert",
    "native.parameters": "Parameter",
    "native.partialScientificResult": "Wissenschaftliches Teilergebnis",
    "native.pinnedDnabert2Tokenizer": "Festgelegter DNABERT2-Tokenizer",
    "native.pinnedSeamConfiguration": "Festgelegte SEAM-Konfiguration",
    "native.populationGeneIdsAsAJsonList": "Genkennungen der Population als JSON-Liste",
    "native.populationIds": "Genkennungen der Population",
    "native.previewRows": "Vorschauzeilen",
    "native.previewUnavailable": "Vorschau nicht verfügbar.",
    "native.producedFiles": "Erzeugte Dateien",
    "native.rType": "R-Typ",
    "native.rdsRestoration": "Die installierte R-Laufzeit hat das Speichern und Lesen mit saveRDS/readRDS geprüft. Die Portabilität wurde nicht getestet.",
    "native.readingFunctionMetadata": "Funktionsmetadaten werden gelesen…",
    "native.readingInstalledFunctions": "Installierte Funktionen werden gelesen…",
    "native.readingInstalledPackages": "Installierte Pakete werden gelesen…",
    "native.recordedArguments": "Erfasste Argumente",
    "native.recovering": "Wiederherstellung läuft…",
    "native.reference": "Referenzgenom",
    "native.required": "Erforderlich",
    "native.returnValue": "Rückgabewert",
    "native.run": "Funktion ausführen",
    "native.runIdentity": "Ausführung",
    "native.savedCalls": "Gespeicherte Aufrufe",
    "native.seamCheckpointFromLibrary": "SEAM-Prüfpunkt aus der Bibliothek",
    "native.selectGenome": "Indiziertes Referenzgenom auswählen",
    "native.selectGoAnnotation": "GO-Annotation auswählen",
    "native.selectGoOntology": "GO-Ontologie auswählen",
    "native.selectReferenceGenome": "Referenzgenom auswählen…",
    "native.session": "Sitzung",
    "native.slots": "Slots",
    "native.sourceBytes": "Quellgröße in Byte",
    "native.sourceMime": "MIME-Typ der Quelle",
    "native.sourceSha256": "SHA-256 der Quelle",
    "native.sparseMatrix": "Dünnbesetzte Matrix",
    "native.submitted": "Übermittelt",
    "native.submittingFunction": "Funktionsaufruf wird übermittelt…",
    "native.supplied": "Angegeben",
    "native.tsvTabSeparated": "TSV (tabulatorgetrennt)",
    "native.uploadedCheckpointStateDictionary": "Hochgeladenes Zustandswörterbuch eines Prüfpunkts",
    "native.uploading": "Wird hochgeladen…",
    "native.validated": "Validiert",
    "native.value": "Wert",
    "parameterHelp.clusterCount": "Anzahl der Cluster, die an die native Funktion übergeben wird.",
    "parameterHelp.components": "Anzahl der Hauptkomponenten für die Erstellung des Nachbarschaftsgraphen.",
    "parameterHelp.countingStrategy": "Legt fest, ob Fragmente, Insertionen oder gepaarte Insertionen gezählt werden.",
    "parameterHelp.directedGraph": "Behandelt Kanten des Graphen als gerichtet.",
    "parameterHelp.distanceMetric": "Distanzmaß zum Vergleich von Zellen.",
    "parameterHelp.edgeWeights": "Verwendet die Kantengewichte des Graphen beim Clustering.",
    "parameterHelp.hardNeighborCutoff": "Beschränkt jede Zelle auf die angeforderte Anzahl nächster Nachbarn.",
    "parameterHelp.iterations": "Anzahl der Iterationen, die an die native Funktion übergeben wird.",
    "parameterHelp.metricOptions": "Spezifische Optionen für das gewählte Distanzmaß.",
    "parameterHelp.neighbors": "Anzahl der nächsten Nachbarn, die pro Zelle berücksichtigt werden.",
    "parameterHelp.neighborsKey": "Schlüssel des gespeicherten Nachbarschaftsgraphen.",
    "parameterHelp.neighborsMethod": "Verfahren zum Ableiten der Graphverbindungen aus Nachbardistanzen.",
    "parameterHelp.pairwiseKey": "Schlüssel der paarweisen Adjazenzmatrix in {slot}.",
    "parameterHelp.randomSeed": "Startwert für reproduzierbare Zufallsentscheidungen.",
    "parameterHelp.representation": "Verwenden Sie den genauen Schlüssel der Repräsentation aus den Eingabedaten.",
    "parameterHelp.resolution": "Die Auflösung bestimmt, wie fein der Graph unterteilt wird.",
    "parameterHelp.restrictGroups": "Beschränkt das Clustering auf ausgewählte Kategorien einer Beobachtungsspalte.",
    "parameterHelp.resultKey": "Datenschlüssel, unter dem diese Funktion ihr Ergebnis speichert.",
    "parameterHelp.returnCopy": "Fordert eine Kopie von der nativen Funktion an.",
    "preparation.addPopulation": "Fügen Sie die Populationen einzeln zur Auswahlliste hinzu und schließen Sie die Auswahl ab.",
    "preparation.additionalMatrix": "zusätzlichen Trainingsmatrix",
    "preparation.allCategories": "Alle Kategorien",
    "preparation.analyzeIndependently": "Einzeln analysieren",
    "preparation.anatomy": "Aktuelle anatomische Beschreibung: {anatomy}.",
    "preparation.anchorSpeciesGeneAnnotation": "Genannotation der Ankerart",
    "preparation.annotationSource": "Stellen Sie den ursprünglichen Zähldatensatz für die Annotation bereit und kennzeichnen Sie ihn.",
    "preparation.associationScopes": "Geben Sie die merkmalsassoziierten genomischen Koordinaten für {scopes} an.",
    "preparation.backgroundGeneIdentifierColumn": "Spalte der Hintergrund-Genkennungen",
    "preparation.barcodeExtraction": "Barcode-Extraktion",
    "preparation.barcodeRegex": "Regulärer Ausdruck für Barcodes",
    "preparation.barcodeRegexChoice": "Barcodes mit einem regulären Ausdruck extrahieren",
    "preparation.barcodeTag": "Barcode-Tag",
    "preparation.barcodeTagChoice": "Barcodes aus einem BAM-Tag extrahieren",
    "preparation.barcodesFromMultipleSamples": "Barcodes aus mehreren Proben",
    "preparation.basisForTheEffectiveGenomeSize": "Grundlage für die effektive Genomgröße",
    "preparation.binaryAccessibility": "Binäre Zugänglichkeit (0 oder 1)",
    "preparation.ccreGroups": "Wählen Sie für „{label}“ mindestens eine Option. Jede Option zeigt die Anzahl gemeinsamer und artspezifischer cCRE-Token.",
    "preparation.cellGroupingField": "Feld für die Zellgruppierung",
    "preparation.cellSelectionHistory": "Bisherige Zellauswahl",
    "preparation.cellsAlreadySelectedByTheStudy": "Bereits in der Studie ausgewählte Zellen",
    "preparation.chooseOperand": "Welche Auswahl soll für „{label}“ in dieser Analyse verwendet werden?",
    "preparation.chooseOperandForTask": "Welches Feld ({label}) soll für „{purpose}“ verwendet werden?",
    "preparation.chooseStep": "Welcher Analyseschritt soll die Einstellung „{label}“ verwenden?",
    "preparation.chromosomeSizesReference": "Referenz für Chromosomengrößen",
    "preparation.configuredResource": "Welche konfigurierte wissenschaftliche Ressource soll für diese Quelle verwendet werden?",
    "preparation.confirmOperand": "Bitte bestätigen Sie {value} für die Angabe {label}.",
    "preparation.contextChanged": "Der erfasste wissenschaftliche Kontext ist nicht verfügbar oder hat sich geändert.",
    "preparation.continueComposition": "Mit Clustering und Zusammensetzung fortfahren",
    "preparation.continuePairs": "Mit der cCRE-Paarung fortfahren",
    "preparation.controlCoordinateConvention": "Koordinatenkonvention der Kontrollen",
    "preparation.controlGroupingField": "Gruppierungsfeld der Kontrollen",
    "preparation.controlPopulations": "Kontrollpopulationen",
    "preparation.coordinateConflict": "Die gewählte Eingabe enthält widersprüchliche Angaben für {label}. Welcher Wert ist richtig?",
    "preparation.coordinateConvention": "Koordinatenkonvention",
    "preparation.crossSpeciesGeneRelationships": "Artübergreifende Genbeziehungen",
    "preparation.deNovo": "Zum De-novo-Transfer wechseln",
    "preparation.declarationDetails": "{label}: {details}",
    "preparation.depthFiltered": "Bereits nach Fragmentzahl gefilterte Barcodes",
    "preparation.dnaRecords": "DNA-Einträge",
    "preparation.effectiveGenomeSize": "Effektive Genomgröße",
    "preparation.fragmentCounts": "Fragmentzählwerte",
    "preparation.geneAnnotationReference": "Genannotationsreferenz",
    "preparation.generateUmap": "UMAP erzeugen",
    "preparation.genomeSizeQuestion": "Welche effektive Genomgröße in Basen soll MACS3 für dieses Assembly und diesen Analyseumfang verwenden?",
    "preparation.goOperands": "Wählen Sie für „{label}“ mindestens eine Option für die GO-Anreicherung.",
    "preparation.groupingField": "Gruppierungsfeld",
    "preparation.human": "Mensch",
    "preparation.incompatibleRepresentation": "Das gewünschte Modell {method} ist mit der gewählten Eingabe ({species}) nicht kompatibel. Stattdessen {alternative} verwenden?",
    "preparation.inputAssembly": "Referenzgenom-Assembly",
    "preparation.inputMatrix": "Eingabematrix",
    "preparation.inputMatrixQuestion": "Was stellen die Werte in der {matrix} dar?",
    "preparation.inputMatrixTfidfQuestion": "Was stellen die Werte in der {matrix} dar? Davon hängt ab, ob die Analyse TF-IDF anwendet oder die bereits normalisierten Werte übernimmt.",
    "preparation.inputOrganism": "Organismus der Eingabezellen",
    "preparation.insertionCounts": "Insertionszählwerte",
    "preparation.interrupted": "Die Vorbereitung wurde vor Beginn der Analyse unterbrochen. Ihre Antwort wurde gespeichert.",
    "preparation.louvainClusters": "Louvain-Cluster",
    "preparation.macroCcreGroups": "Makro-cCRE-Gruppen",
    "preparation.motifOperand": "Wählen Sie „{label}“ für die Motivanreicherung aus.",
    "preparation.mouse": "Maus",
    "preparation.nativeTfidf": "Bereits mit nativem TF-IDF normalisierte Zugänglichkeit",
    "preparation.numberOfClusters": "Anzahl der Cluster",
    "preparation.oneBasedClosed": "Einsbasiert, geschlossen",
    "preparation.orientedGenomicWindows": "Orientierte genomische Fenster",
    "preparation.pairedInsertionCounts": "Zählwerte für Paired-End-Insertionen",
    "preparation.pairingDirections": "Paarungsrichtungen",
    "preparation.partnerMatrix": "Matrix der Partnerart",
    "preparation.partnerSpeciesGeneAnnotation": "Genannotation der Partnerart",
    "preparation.peakCounts": "Zählwerte pro Peak",
    "preparation.poolSelectedPopulations": "Ausgewählte Populationen zusammenfassen",
    "preparation.populationAnalysis": "Populationsanalyse",
    "preparation.populationQuestion": "Wie wurden die Zellbarcodes in dieser Quelle ausgewählt?",
    "preparation.predictionGenes": "Wählen Sie mindestens ein Gen für unabhängige Vorhersagen. Jede Beschriftung zeigt die Rolle des Gens beim Training.",
    "preparation.previousReferenceField": "{field} · Bereits als Referenz verwendet",
    "preparation.primaryPopulations": "Primärpopulationen",
    "preparation.provideOperand": "Geben Sie „{label}“ für diese Analyse an.",
    "preparation.publishedGroups": "Bestätigte Gruppierung veröffentlicht (Gruppenanzahl: {before} → {after}).",
    "preparation.publishedGroupsAndPairs": "Bestätigte Gruppierung veröffentlicht (Gruppenanzahl: {before} → {after}). Die Makro-cCRE-Paare wurden veröffentlicht.",
    "preparation.questionStale": "Diese Frage wurde geändert oder bereits beantwortet.",
    "preparation.readGroupChoice": "BAM-Read-Group-Tag verwenden (barcode_tag=RG)",
    "preparation.referenceAnnotationField": "Referenzannotationsfeld",
    "preparation.referenceGenome": "Referenzgenom",
    "preparation.referenceGroups": "Wählen Sie die zu bewertenden Referenzzellgruppen aus.",
    "preparation.referenceMatrix": "Referenzmatrix",
    "preparation.refinedGroups": "Verfeinerte Gruppen",
    "preparation.regulatoryCategory": "Regulatorische Kategorie",
    "preparation.regulatoryGroups": "Regulatorische Gruppen",
    "preparation.representationMethod": "Repräsentationsmethode",
    "preparation.resumeUnavailable": "Für diese Analyse gibt es keine Vorbereitung, die fortgesetzt werden kann.",
    "preparation.retainedGroups": "Ausgewählte Gruppierung beibehalten (Gruppenanzahl: {before}).",
    "preparation.retainedPairs": "Ausgewählte Gruppierung beibehalten und Makro-cCRE-Paare veröffentlicht.",
    "preparation.scalarQuestion": "Welcher Wert soll für „{label}“ verwendet werden?",
    "preparation.searchTraits": "Suchen Sie Merkmale, fügen Sie sie hinzu und schließen Sie die Auswahl ab.",
    "preparation.secondCoordinates": "Koordinatenkonvention der zweiten Eingabe",
    "preparation.secondInputGroupingField": "Gruppierungsfeld der zweiten Eingabe",
    "preparation.secondInputPopulations": "Populationen der zweiten Eingabe",
    "preparation.selectControls": "Wählen Sie für jede Primärpopulation eine Kontrollpopulation.",
    "preparation.selectModelGroups": "Wählen Sie die Zellgruppen des Modells. Jede Gruppe wird mit jedem ausgewählten DNA-Eintrag analysiert.",
    "preparation.selectOneOrMoreLabel": "Wählen Sie für „{label}“ mindestens eine Option aus.",
    "preparation.selectTheGroupingField": "Wählen Sie das Gruppierungsfeld aus.",
    "preparation.selectedControls": "Ausgewählte Kontrollen",
    "preparation.selectedPopulations": "Ausgewählte Populationen",
    "preparation.selectedValues": "{title}: {values}",
    "preparation.sequenceAndGroupAttributions": "Attributionen nach Sequenz und Gruppe",
    "preparation.sequenceAndGroupPairs": "Sequenz-Gruppen-Paare",
    "preparation.shared": "Gemeinsam",
    "preparation.shuffledControl": "Nativ durchmischte Kontrolle",
    "preparation.skipUmap": "UMAP überspringen",
    "preparation.sourceField": "Feld der Quelldaten",
    "preparation.species": "Art",
    "preparation.speciesSpecific": "Artspezifisch",
    "preparation.stateBMatrix": "Matrix für Zustand B",
    "preparation.studyGeneIdentifierColumn": "Spalte der Studien-Genkennungen",
    "preparation.summedPeakSignal": "Summiertes Zugänglichkeitssignal überlappender Peaks",
    "preparation.tissueHelp": "Die Gewebeauswahl grenzt die Suche nach möglichen Identitäten ein. Bei unbekanntem Gewebe können Sie Markerbelege aus allen Geweben verwenden.",
    "preparation.tissueQuestion": "Wählen Sie den Gewebeumfang für die Zelltypannotation.",
    "preparation.tissueScope": "Gewebeumfang",
    "preparation.tissueUnrestricted": "Unbekanntes Gewebe / Keine Gewebeeinschränkung",
    "preparation.trainedSequenceModel": "Trainiertes Sequenzmodell",
    "preparation.trainingGenes": "Wählen Sie die Perturbationen für das Training. Die Anzahlen geben die gemessenen Zellen an. Deaktivieren Sie ein Gen, um alle Zellen mit dieser Perturbation vom Training auszuschließen.",
    "preparation.trainingGroups": "Wählen Sie die Gruppen, die sowohl zu den Einbettungen als auch zur Peak-Zugänglichkeit beitragen.",
    "preparation.umapQuestion": "UMAP erzeugen? Es wurden keine kompatiblen UMAP-Koordinaten gefunden. Möchten Sie UMAP für die Visualisierung berechnen? Dadurch wird eine zusätzliche wissenschaftliche Analyse gestartet.",
    "preparation.unavailableControl": "Eine bereitgestellte Kontrolle enthält keine nutzbaren Sequenzen. Wählen Sie eine verfügbare Kontrollpopulation oder ausdrücklich nativ durchmischte Kontrollen aus. Um die Kontrolldatei zu ersetzen, hängen Sie die Ersatzdatei an eine neue Anfrage an.",
    "preparation.uncalledSample": "Eine Probe ohne vorheriges Cell Calling",
    "preparation.ungrouped": "Gesamte Eingabe ohne Gruppierung verwenden",
    "preparation.uploadAnnotation": "Laden Sie eine wiederverwendbare GTF- oder GFF-Datei für {species} ({assembly}) hoch.",
    "preparation.uploadArgument": "{argument} hochladen",
    "preparation.uploadChain": "Laden Sie eine wiederverwendbare liftOver-Kette von {assembly} nach {destination_assembly} für den zuordnungsbasierten Transfer hoch.",
    "preparation.uploadGeneMapping": "NCBI gene_info oder versionierte TSV-Zuordnungstabelle",
    "preparation.uploadGenome": "Laden Sie eine wiederverwendbare Referenz-FASTA für {species} ({assembly}) hoch.",
    "preparation.uploadGo": "Fügen Sie eine wiederverwendbare Referenz im Format {format} für {species} hinzu.",
    "preparation.uploadIndexed": "Fügen Sie eine indizierte Referenz für {species} ({assembly}) hinzu.",
    "preparation.uploadRelationships": "Laden Sie eine versionierte TSV-Datei mit Genbeziehungen für {species} und {partner_species} hoch.",
    "preparation.validationMatrix": "Validierungsmatrix",
    "preparation.zeroBasedHalfOpen": "Nullbasiert, halboffen",
    "progress.alsoRunning": "Läuft ebenfalls: ",
    "progress.branch": "Zweig: ",
    "progress.childSteps": "Abgeschlossene native Teilschritte: {completed_children}",
    "progress.elapsed": "Vergangene Zeit: {elapsed_seconds} s",
    "progress.embeddingInference": "Extraktion von Zelleinbettungen",
    "progress.evaluatingReference": "Referenz wird ausgewertet",
    "progress.failed": "Fehlgeschlagen",
    "progress.figuresDelivered": "Abbildungen bereitgestellt",
    "progress.inferenceCells": "{completed}/{total} Zellen",
    "progress.interruptedNoAutomaticRetry": "Unterbrochen. Keine automatische Wiederholung.",
    "progress.iterations": "Iterationen: {completed}/{total}",
    "progress.level": "Ebene {level}",
    "progress.loadingModel": "Modell wird geladen",
    "progress.mostRecentNativeOperation": "Letzte native Operation: ",
    "progress.nativeOperationRunning": "Laufende native Operation: ",
    "progress.nativeUnitActive": "Native Einheit aktiv",
    "progress.operationId": "Operations-ID: ",
    "progress.optimizerUpdates": "Optimiererschritte: {updates}",
    "progress.pending": "Ausstehend",
    "progress.pendingBranches": "Bekannte ausstehende Zweige: {pending_branches}",
    "progress.preparingData": "Daten werden vorbereitet",
    "progress.preparingOptimalTransport": "Optimaler Transport wird vorbereitet",
    "progress.ready": "Bereit",
    "progress.recordedOutcome": "Erfasster Ausgang: ",
    "progress.running": "Läuft",
    "progress.runningOperation": "Läuft: ",
    "progress.savingCheckpoint": "Prüfpunkt wird gespeichert",
    "progress.savingResult": "Ergebnis wird gespeichert",
    "progress.skipped": "Übersprungen",
    "progress.skippedUpdates": "Übersprungen: {skipped}",
    "progress.stepDetails": "Ausführungsschritte",
    "progress.stepProgress": "Schrittfortschritt",
    "progress.stepsCompleted": "Abgeschlossene Schritte",
    "progress.submittingRequest": "Anfrage wird übermittelt…",
    "progress.succeeded": "Erfolgreich",
    "progress.training": "Training",
    "progress.trainingFinalizing": "Iterationen abgeschlossen · Training wird abgeschlossen",
    "progress.trainingIterations": "Trainingsiterationen",
    "progress.verifyingPublication": "Veröffentlichung wird geprüft",
    "reasoning.high": "Hoch",
    "reasoning.low": "Niedrig",
    "reasoning.max": "Maximal",
    "reasoning.medium": "Mittel",
    "reasoning.none": "Keiner",
    "reasoning.xhigh": "Sehr hoch",
    "recent.byId": "Über ID öffnen",
    "recent.clear": "Verlauf leeren",
    "recent.clearHelp": "Leert die Liste dieses Browsers. Das geöffnete Gespräch und gespeicherte Analysen bleiben über ihre ID verfügbar.",
    "recent.hint": "Bekannte Sitzungs-ID eingeben",
    "recent.noRecentConversations": "Keine letzten Gespräche",
    "results.acceptedAndEffective": "Akzeptiert und wirksam",
    "results.acceptedArgument": "Akzeptiertes Argument",
    "results.acceptedArtifact": "Akzeptiertes Artefakt",
    "results.additionalFiles": "Weitere Dateien",
    "results.annotationHierarchy": "Annotationshierarchie",
    "results.branchCoverage": "Gespeicherte Zweigübersicht. Aus ausgelassenen Zweigen lässt sich keine Abwesenheit ableiten. Die vollständigen Ergebnisse stehen zum Download bereit.",
    "results.cellTypeComposition": "Zelltypzusammensetzung",
    "results.cells": "Zellen",
    "results.createdRevision": "Erstellte Ergebnisrevision {revision} anzeigen",
    "results.current": "Aktuell",
    "results.download": "Herunterladen",
    "results.earlierResult": "Früheres Ergebnis",
    "results.empty": "Ihre akzeptierten Ergebnisse erscheinen hier. Stellen Sie im Gespräch eine Frage oder hängen Sie Daten an.",
    "results.emptyPicker": "Noch keine Ergebnisse",
    "results.executionDuration": "Ausführungszeit",
    "results.executionStepsForThisRevision": "Ausführungsschritte dieser Revision",
    "results.explicitValue": "Expliziter Wert",
    "results.features": "Merkmale",
    "results.fileAnalysis": "Kompaktes Analyseergebnis",
    "results.fileAnnotated": "Annotierte Daten",
    "results.fileData": "Wissenschaftliche Daten und Tabellen",
    "results.fileIntegrated": "Originalmesswerte mit Analyse",
    "results.fileStatistics": "Statistische Ergebnisse",
    "results.inspectField": "Wählen Sie ein akzeptiertes Feld aus, um seinen genauen Wert und seine Herkunft einzusehen.",
    "results.inventoryOnly": "Nur Bestandsliste",
    "results.item": "Ergebnis",
    "results.levelsReached": "Erreichte Ebenen",
    "results.loadingResults": "Ergebnisse werden geladen…",
    "results.markerActivityDotPlot": "Punktdiagramm der Markeraktivität",
    "results.markerActivityHeatmap": "Heatmap der Markeraktivität",
    "results.missingEvidence": "Für diese Ausgabenamen sind keine akzeptierten Belege verfügbar.",
    "results.missingSummary": "Akzeptierte Zusammenfassung nicht verfügbar. Frühere detaillierte Ausgaben bleiben zugänglich.",
    "results.nBranches": "Anzahl der Zweige",
    "results.noAcceptedSummaryIsAvailable": "Es ist keine akzeptierte Zusammenfassung verfügbar.",
    "results.noDownloads": "Für dieses Ergebnis sind keine Downloads verfügbar.",
    "results.noParametersRecordedForThisStep": "Für diesen Schritt wurden keine Parameter erfasst.",
    "results.operations": "Operationen",
    "results.parentMethods": "Frühere Operationen sind in ihren jeweiligen Ergebnissen aufgeführt",
    "results.peaks": "Peaks",
    "results.previewUnavailable": "Vorschau nicht verfügbar",
    "results.qcInputBarcodes": "Barcodes vor der Qualitätskontrolle",
    "results.qcMeasurements": "QC-Messwerte",
    "results.qcRetainedBarcodes": "Nach der Qualitätskontrolle beibehaltene Barcodes",
    "results.qualifications": "Geltungsbereich der Belege und technische Einschränkungen",
    "results.recentResult": "Neueres Ergebnis",
    "results.recordedEffectiveValue": "Erfasster effektiver Wert",
    "results.recordedInvocation": "Erfasster Aufruf",
    "results.recordedNativeDefault": "Erfasster nativer Standardwert",
    "results.requestedRetryIfNeeded": "Angefordert – bei Bedarf erneut versuchen",
    "results.resultIdentity": "Ergebnisidentität",
    "results.resultOutsideAvailableHistory": "Ergebnis außerhalb des verfügbaren Verlaufs",
    "results.retainedFittedValue": "Beibehaltener angepasster Wert",
    "results.reusedActivity": "Akzeptierte Gene Activity auf wiederverwendeten UMAP-Koordinaten, ohne Anpassung oder zusätzliche Normalisierung. Die aus Zugänglichkeit abgeleitete Aktivität ist weder eine Messung der RNA-Expression noch eine unabhängige Validierung.",
    "results.sameResult": "Dasselbe Ergebnis",
    "results.seeAcceptedFieldsInDetails": "Der Nachweisbericht enthält die verfügbaren akzeptierten Felder.",
    "results.selectedByAgent": "Von Agent ausgewählt",
    "results.selectedByAsw": "Durch ASW ausgewählt",
    "results.sharedCount": "Anzahl dokumentierter akzeptierter Ausgaben: {count}. Quellen: {sources}. Gleiche Anzahlen allein belegen keine gemeinsamen Zellen.",
    "results.sourceRuns": "Quellausführungen",
    "results.structuredAcceptedRecords": "Strukturierte akzeptierte Einträge",
    "results.summary": "Zusammenfassung",
    "results.summaryBounded": "In dieser Ansicht fehlt die Zusammenfassung. Der Nachweisbericht enthält die verfügbaren akzeptierten Felder.",
    "results.terminalPopulations": "Terminale Populationen",
    "results.theRegisteredInput": "die registrierte Eingabe",
    "results.title": "Ergebnisse",
    "results.umapCategoricalField": "UMAP · kategoriales Feld",
    "results.umapCellTypeAnnotation": "UMAP · Zelltypannotation",
    "results.umapClusters": "UMAP · Cluster",
    "results.umapCoordinates": "UMAP-Koordinaten",
    "results.umapMarkerActivity": "UMAP · Markeraktivität",
    "results.viewRevision": "Revision {revision} anzeigen",
    "selection.acceptAgentProposal": "Agent-Vorschlag annehmen",
    "selection.add": "Hinzufügen",
    "selection.addOrMove": "Hinzufügen oder verschieben",
    "selection.agentProposal": "Agent-Vorschlag",
    "selection.agentRationale": "Begründung von Agent",
    "selection.associations": "Assoziationen",
    "selection.category": "Kategorie",
    "selection.centroidCosine": "Kosinusähnlichkeit der Schwerpunkte",
    "selection.chooseACluster": "Cluster auswählen",
    "selection.chooseAClusterToAddOrMove": "Cluster zum Hinzufügen oder Verschieben auswählen",
    "selection.chooseValue": "Wert auswählen",
    "selection.citedObservations": "Zitierte Beobachtungen",
    "selection.confirmEditedGrouping": "Bearbeitete Gruppierung bestätigen",
    "selection.downloadReviewedEvidence": "Geprüfte Belege herunterladen",
    "selection.exact": "Exakt",
    "selection.finalGroupName": "Endgültiger Gruppenname",
    "selection.finish": "Abschließen",
    "selection.giveEachGroupADistinctNameAndAt": "Geben Sie jeder Gruppe einen eindeutigen Namen und ordnen Sie ihr mindestens einen Cluster zu.",
    "selection.group": "Gruppe",
    "selection.groups": "Gruppen",
    "selection.includeDescendants": "Nachfahren einbeziehen",
    "selection.independentClusters": "Unabhängige Cluster",
    "selection.keepCurrentGrouping": "Aktuelle Gruppierung beibehalten",
    "selection.loadMore": "Weitere laden",
    "selection.mappedLoci": "Zugeordnete Loci",
    "selection.newGroup": "Neue Gruppe",
    "selection.noMatchingTraits": "Keine passenden Merkmale",
    "selection.none": "Keine",
    "selection.normalizedGraphWeight": "Normalisiertes Graphgewicht",
    "selection.originalAgentRationale": "Ursprüngliche Begründung von Agent",
    "selection.removeCluster": "Cluster entfernen",
    "selection.removeGroup": "Gruppe entfernen",
    "selection.researcherEditedMembership": "Von Forschenden bearbeitete Gruppenzuordnung",
    "selection.researcherEdits": "Änderungen durch Forschende",
    "selection.restoreAgentProposal": "Agent-Vorschlag wiederherstellen",
    "selection.search": "Suchen",
    "selection.searchTraits": "Merkmale suchen",
    "selection.species": "Art",
    "selection.studies": "Studien",
    "selection.umapCentroidDistance": "Abstand der UMAP-Schwerpunkte",
    "sequence.alignedAttribution": "Ausgerichtete Attribution",
    "sequence.alignedGroups": "Ausgerichtete Gruppen",
    "sequence.alignedSequenceSegment": "Ausgerichteter Sequenzabschnitt",
    "sequence.attribution": "Attribution",
    "sequence.attributionAndCandidateWindows": "Attribution und Kandidatenfenster",
    "sequence.candidateOverview": "Kandidatenübersicht",
    "sequence.candidateWindow": "Kandidatenfenster",
    "sequence.cellGroup": "Zellgruppe",
    "sequence.dnaRecord": "DNA-Eintrag",
    "sequence.downloadNativeAlignment": "Natives Alignment herunterladen",
    "sequence.downloadPng": "PNG herunterladen",
    "sequence.eValue": "E-Wert",
    "sequence.individualScale": "Individuelle vertikale Skala. Die Werte behalten ihre erfassten Vorzeichen und Beträge.",
    "sequence.loadingAcceptedSequenceResults": "Akzeptierte Sequenzergebnisse werden geladen…",
    "sequence.missingDetail": "Akzeptierte Sequenzdetails sind nicht verfügbar.",
    "sequence.motifMatches": "Motivtreffer",
    "sequence.nativeReportOrder": "Reihenfolge im nativen Bericht",
    "sequence.nativeTomtomAlignment": "Natives Tomtom-Alignment",
    "sequence.negative": "Negativ",
    "sequence.next": "Weiter",
    "sequence.nextCandidates": "Nächste Kandidaten",
    "sequence.nextOverview": "Nächste Übersicht",
    "sequence.noMatches": "Für diesen Kandidaten erfüllte kein Treffer das erfasste Berichtskriterium.",
    "sequence.noPeaks": "Für dieses Profil wurden keine aussagekräftigen Kandidatenpeaks veröffentlicht.",
    "sequence.optimalOffset": "Optimaler Versatz",
    "sequence.overlap": "Überlappung",
    "sequence.pValue": "p-Wert",
    "sequence.positive": "Positiv",
    "sequence.previous": "Zurück",
    "sequence.previousCandidates": "Vorherige Kandidaten",
    "sequence.previousOverview": "Vorherige Übersicht",
    "sequence.qValue": "Q-Wert",
    "sequence.rebuildView": "Ansicht neu aufbauen",
    "sequence.regulatorySequenceResults": "Ergebnisse zu regulatorischen Sequenzen",
    "sequence.reportedMatches": "Gemeldete Treffer",
    "sequence.reportingRule": "Berichtskriterium",
    "sequence.rowsReportMotifSimilarityPEAndQ": "Die Zeilen zeigen die Ähnlichkeit der Motive. P-, E- und Q-Werte beschreiben die statistische Unterstützung für einen Treffer. Bindung und regulatorische Aktivität erfordern experimentelle Belege.",
    "sequence.sharedScale": "Die Gruppen haben eine gemeinsame vertikale Skala und eine ausgerichtete Sequenzachse. Wählen Sie eine Gruppe für ihre individuelle Skala aus.",
    "sequence.tfAndAccession": "Transkriptionsfaktor und Zugangsnummer",
    "sequence.thisSavedFigureIsUnavailable": "Diese gespeicherte Abbildung ist nicht verfügbar.",
    "sequence.tomtomOrientation": "Tomtom-Orientierung",
    "sequence.window": "Fenster",
    "status.analysisCompleted": "Analyse abgeschlossen",
    "status.analysisCompletedHistoricalResult": "Analyse abgeschlossen · Früheres Ergebnis",
    "status.analysisFailed": "Analyse fehlgeschlagen",
    "status.analysisInProgress": "Analyse läuft",
    "status.answerAvailable": "Antwort verfügbar",
    "status.answerUnavailable": "Antwort nicht verfügbar",
    "status.cancelled": "Abgebrochen",
    "status.interrupted": "Unterbrochen",
    "status.planPrepared": "Plan vorbereitet",
    "status.planning": "Planung",
    "status.preparingResponse": "Antwort wird vorbereitet…",
    "status.preparingResults": "Analyse abgeschlossen. Ergebnisse und Erläuterung werden vorbereitet.",
    "status.readyForExecution": "Zur Ausführung bereit",
    "status.requestFailedBeforeAnalysisStarted": "Anfrage vor Analysestart fehlgeschlagen",
    "status.requestReceived": "Anfrage erhalten",
    "status.resultUnavailable": "Ergebnis nicht verfügbar",
    "status.revisionSelected": "Revision ausgewählt",
    "status.savedProgressRequiresRecovery": "Gespeicherter Fortschritt muss wiederhergestellt werden",
    "status.unavailable": "Nicht verfügbar",
    "summary.field.adjustedRandIndex": "ARI",
    "summary.field.ampSkippedUpdates": "Von AMP übersprungene Updates",
    "summary.field.assignmentRate": "Zuordnungsrate",
    "summary.field.averageMethod": "Mittelungsverfahren",
    "summary.field.cellOrderPreserved": "Zellreihenfolge beibehalten",
    "summary.field.checkpointOptimizerUpdates": "Erfolgreiche Optimierer-Updates beim Training des Checkpoints",
    "summary.field.classifierAmpSkippedUpdates": "Von AMP übersprungene Klassifikator-Updates",
    "summary.field.classifierOptimizerUpdates": "Erfolgreiche Optimierer-Updates des Klassifikators",
    "summary.field.completeness": "Vollständigkeit",
    "summary.field.density": "Dichte",
    "summary.field.embeddingDim": "Einbettungsdimensionen",
    "summary.field.executedIterations": "Ausgeführte Trainingsiterationen",
    "summary.field.homogeneity": "Homogenität",
    "summary.field.mappedFraction": "Anteil zugeordneter Merkmale",
    "summary.field.measurement": "Wissenschaftliche Messung",
    "summary.field.metricBackend": "Metrik-Backend",
    "summary.field.modelState": "Trainingszustand des Modells",
    "summary.field.nConditions": "Bedingungen",
    "summary.field.nEvaluatedCells": "Ausgewertete Zellen",
    "summary.field.nFeatures": "Merkmale",
    "summary.field.nGroups": "Gruppen",
    "summary.field.nLists": "Eingereichte Listen",
    "summary.field.nNeighbors": "Nachbarn",
    "summary.field.nPeaks": "Peaks",
    "summary.field.nPredictedClusters": "Vorhergesagte Cluster",
    "summary.field.nReferenceCategories": "Referenzkategorien",
    "summary.field.nReferenceClasses": "Referenzklassen",
    "summary.field.nReported": "Berichtete Einträge",
    "summary.field.nSequences": "Sequenzen",
    "summary.field.nTests": "Angeforderte Tests",
    "summary.field.nValidTests": "Gültige Tests",
    "summary.field.nnz": "Einträge ungleich null",
    "summary.field.normalizedMutualInformation": "NMI",
    "summary.field.optimizerUpdates": "Erfolgreiche Optimierer-Updates",
    "summary.field.preparation": "Aufbereitung der Modelleingabe",
    "summary.field.referenceCategoryCount": "Beobachtete Referenzkategorien",
    "summary.field.requestedIterations": "Angeforderte Trainingsiterationen",
    "summary.field.species": "Spezies",
    "summary.field.targetMatched": "Ziel erreicht",
    "summary.field.vMeasure": "V-measure",
    "summary.value.averageMethod.arithmetic": "Arithmetisches Mittel",
    "summary.value.modelState.fineTuned": "Feinabgestimmt",
    "summary.value.modelState.initialized": "Initialisiert",
    "summary.value.modelState.posttrained": "Nachtrainiert",
    "summary.value.modelState.pretrained": "Vortrainiert",
    "summary.value.preparation.fragmentOverlapCounts": "Fragmentüberlappungszahlen",
    "summary.value.preparation.orderedCcreMatrix": "Geordnete cCRE-Matrix",
    "summary.value.preparation.reorderedCcreMatrix": "Neu geordnete cCRE-Matrix",
    "task.analysis": "Wissenschaftliche Analyse",
    "task.analyzeGoEnrichment": "Gene Ontology: Anreicherung",
    "task.analyzeGwasEnrichment": "Anreicherung von GWAS-Assoziationsloci",
    "task.analyzeMotifEnrichment": "Motivsuche und Anreicherung",
    "task.analyzeTfTargetEnrichment": "Anreicherung von Transkriptionsfaktor-Zielgenen",
    "task.buildReplicatePseudobulk": "Pseudobulk mit Replikaten",
    "task.buildScatacCellByFeatures": "Matrix regulatorischer Merkmale",
    "task.callScatacPeaks": "Zugängliche Peaks",
    "task.clustering": "Clustering",
    "task.clusteringUmap": "Clustering und UMAP",
    "task.computeScatacQc": "scATAC-Qualitätskontrolle",
    "task.differentialAccessibility": "Differenzielle Zugänglichkeit",
    "task.evaluateCellClustering": "Clustering-Auswertung",
    "task.evaluateCellPredictions": "Auswertung der Zellvorhersage",
    "task.extractCellEmbeddings": "Zelleinbettungen",
    "task.fineTuneFoundationModel": "Modelltraining",
    "task.imputeAccessibility": "Imputation der Zugänglichkeit",
    "task.inspectScatac": "Datensatzprüfung",
    "task.inspectScatacFragments": "Fragmentprüfung",
    "task.nativeFunction": "{package}-Funktion",
    "task.predictCellTypes": "Zelltypvorhersagen",
    "task.prepareScatacFragments": "Fragmentaufbereitung",
    "task.transferCellLabels": "Übertragung von Zelllabels",
    "toolbar.automatic": "Automatisch",
    "toolbar.dark": "Zur dunklen Darstellung wechseln",
    "toolbar.language": "Sprache",
    "toolbar.light": "Zur hellen Darstellung wechseln",
    "toolbar.mode": "Agent-Modus",
    "toolbar.model": "Gesprächsmodell",
    "toolbar.new": "Neues Gespräch",
    "toolbar.reasoning": "Denkaufwand",
    "toolbar.recent": "Zuletzt",
    "workspace.aUsefulLabelForThisLibrary": "Aussagekräftige Bezeichnung für diese Bibliothek",
    "workspace.acceptedFieldDetails": "Akzeptiertes Feld (Details)",
    "workspace.addAnotherInput": "Weitere Eingabe hinzufügen",
    "workspace.advancedFileRegistration": "Erweiterte Dateiregistrierung",
    "workspace.askAgent": "Agent fragen",
    "workspace.attachFiles": "Dateien anhängen",
    "workspace.bamDefaultSuffix": " (BAM-Standard)",
    "workspace.browseAResult": "Ergebnis ansehen",
    "workspace.cancelTurn": "Gesprächsschritt abbrechen",
    "workspace.close": "Schließen",
    "workspace.configuredResources": "Konfigurierte Ressourcen",
    "workspace.conversationAndMessageComposer": "Gespräch und Nachrichteneingabe",
    "workspace.conversationMessages": "Gesprächsnachrichten",
    "workspace.createASessionOrReopenOneToBegin": "Erstellen Sie eine Sitzung oder öffnen Sie eine vorhandene, um zu beginnen.",
    "workspace.default": " (Standard)",
    "workspace.detailSection": "Detailabschnitt",
    "workspace.detailedEvidence": "Detaillierte Belege",
    "workspace.eG001": "z. B. 001",
    "workspace.enterForANewLineCtrlEnterTo": "Eingabe für einen Zeilenumbruch · Ctrl / ⌘ + Eingabe zum Senden",
    "workspace.exactCategoricalField": "Genaues kategoriales Feld",
    "workspace.exactSubjectId": "Genaue Gegenstands-ID",
    "workspace.fileTransferProgress": "Fortschritt der Dateiübertragung",
    "workspace.forAContingencyTable": "Für eine Kontingenztabelle",
    "workspace.fragmentDefaultSuffix": " (Fragmentstandard)",
    "workspace.inputsAndDeclarations": "Eingaben und Deklarationen",
    "workspace.loadEarlierMessages": "Frühere Nachrichten laden",
    "workspace.loadingFigure": "Abbildung wird geladen…",
    "workspace.loadingModelChoices": "Modellauswahl wird geladen…",
    "workspace.maximumRecords": "Maximale Anzahl von Einträgen",
    "workspace.messageAttachments": "Nachrichtenanhänge",
    "workspace.methodsParameters": "Methoden und Parameter",
    "workspace.oneExplicitlyDeclaredLibrary": "Eine explizit deklarierte Bibliothek",
    "workspace.recentConversationsThisBrowser": "Letzte Gespräche · dieser Browser",
    "workspace.recordOffset": "Eintragsoffset",
    "workspace.registeredInput": "Registrierte Eingabe",
    "workspace.reopen": "Erneut öffnen",
    "workspace.resizePanes": "Arbeitsbereiche anpassen",
    "workspace.retrySameSubmission": "Dieselbe Übermittlung wiederholen",
    "workspace.reusableReferences": "Wiederverwendbare Referenzen",
    "workspace.secondAcceptedResult": "Zweites akzeptiertes Ergebnis",
    "workspace.secondCategoricalField": "Zweites kategoriales Feld",
    "workspace.selectAcceptedInputs": "Wählen Sie die für diese Anfrage benötigten akzeptierten Ergebnisse und beschreiben Sie dann Ihre Aufgabe.",
    "workspace.selectedInputOrder": "Reihenfolge der ausgewählten Eingaben",
    "workspace.showSupportedDetail": "Unterstützte Details anzeigen",
    "workspace.stepProvenance": "Herkunft des Schritts",
    "workspace.subjectWhenRequired": "Gegenstand, falls erforderlich",
    "workspace.supportedDetailedEvidence": "Unterstützte detaillierte Belege",
    "workspace.title": "Agent – Forschungsarbeitsbereich",
    "workspace.useAcceptedResultsAsInputs": "Akzeptierte Ergebnisse als Eingaben verwenden",
    "workspace.useRegisteredInputs": "Registrierte Eingaben verwenden",
    "workspace.workspaceView": "Arbeitsbereichsansicht",
    "workspace.writeARequest": "Anfrage verfassen"
  },
  "en": {
    "action.cancel": "Cancel",
    "action.done": "Done",
    "action.send": "Send",
    "attachment.aR1R2BarcodeR3": "A: R1 + R2 barcode + R3",
    "attachment.addAReferenceGenome": "Add a reference genome",
    "attachment.addAReusableLiftoverChain": "Add a reusable liftOver chain",
    "attachment.addGeneIdentifierMapping": "Add gene identifier mapping",
    "attachment.addGoAnnotations": "Add GO annotations",
    "attachment.addGoOntology": "Add GO ontology",
    "attachment.addReferenceFasta": "Add reference FASTA",
    "attachment.addReusableGeneAnnotation": "Add reusable gene annotation",
    "attachment.addReusableGeneRelationships": "Add reusable gene relationships",
    "attachment.addSelected": "Add selected files",
    "attachment.bR1R2I2Barcode": "B: R1 + R2 + I2 barcode",
    "attachment.bamChoice": "Choose configured BAM inputs",
    "attachment.bamDefault": "Use explicitly configured BAM context",
    "attachment.bamHelp": "Describe how you want to process this BAM. Missing inputs will be requested before analysis.",
    "attachment.cellGroupingTsvCellIdGroup": "Cell grouping TSV (cell_id, group)",
    "attachment.cellGroups": "Cell groups",
    "attachment.changedReference": "The pending reference request changed. Reopen its question.",
    "attachment.checking": "Checking declared members and completing the library…",
    "attachment.choose": "Choose files",
    "attachment.chooseASupportedLayout": "Choose a supported layout",
    "attachment.chooseChain": "Choose chain",
    "attachment.chooseFasta": "Choose FASTA",
    "attachment.chooseFileToRegister": "Choose file to register",
    "attachment.chooseGene2GoFile": "Choose gene2go file",
    "attachment.chooseGtfOrGff": "Choose GTF or GFF",
    "attachment.chooseMappingFile": "Choose mapping file",
    "attachment.chooseOboFile": "Choose OBO file",
    "attachment.chooseRelationshipsTsv": "Choose relationships TSV",
    "attachment.chooseTheEncoding": "Choose the encoding",
    "attachment.chooseTheReadRole": "Choose the read role",
    "attachment.chooseUploaded": "Choose uploaded files",
    "attachment.chunk": "Chunk",
    "attachment.completeFastqLibrary": "Complete FASTQ library",
    "attachment.completedLibraryLabel": "Completed library label",
    "attachment.completingLibrary": "Completing library…",
    "attachment.configuredHint": "Choose configured inputs or declarations for an uploaded source.",
    "attachment.declareFastq": "Declare each file's role and encoding before uploading. Filenames do not assign roles. Upload every required role for each lane/chunk; optional I1 is supported. To replace a registered file, declare a new library name.",
    "attachment.eligibilityNotice": "Files accompany this message. Uploading does not qualify a file or complete its analysis.",
    "attachment.emptyQueue": "No file awaiting upload. You can send a message without an attachment.",
    "attachment.externalFragments": "External fragments",
    "attachment.failedRetry": "Upload failed. Retry this file.",
    "attachment.fastaIndex": "FAI index (optional; generated if omitted)",
    "attachment.fastqChoice": "Choose configured FASTQ inputs",
    "attachment.fastqDefault": "Use explicitly configured FASTQ context",
    "attachment.fastqHelp": "Describe how you want to process this FASTQ library. Reference and barcode requirements depend on the analysis.",
    "attachment.fastqLibrary": "FASTQ library",
    "attachment.fileCountLimit": "Up to 16 files per message",
    "attachment.fileEncoding": "File encoding",
    "attachment.fileLimits": "Up to 16 files per message · {size} per file",
    "attachment.fileRegistered": "{name} · {role} · registered",
    "attachment.fileSelected": "{file} · selected. Upload this file before sending your request.",
    "attachment.fileTypeToRegister": "File type to register",
    "attachment.files": "Files",
    "attachment.fragmentChoice": "Choose approved fragments declarations",
    "attachment.fragmentDefault": "Use explicitly configured fragments default",
    "attachment.fragmentHelp": "Choose an approved fragments declaration set with a reference, source profile and namespace. Missing prerequisites are reported when you send the request.",
    "attachment.fragments": "Fragments",
    "attachment.gzipFastq": "gzip FASTQ",
    "attachment.h5adMatrix": "H5AD matrix",
    "attachment.help": "Attach a file or choose a registered input. Uploading does not start an analysis.",
    "attachment.i1OptionalIndex": "I1 (optional index)",
    "attachment.i2BarcodeLayoutB": "I2 (barcode, layout B)",
    "attachment.indexedFragments": "Fragments + TBI",
    "attachment.inputRoles": "Describe how each selected input should be used. Configured inputs may provide related settings.",
    "attachment.interrupted": "The upload was interrupted. Retry the same file to recover its registration.",
    "attachment.interruptedRetry": "Upload interrupted. Retry this file.",
    "attachment.lane": "Lane",
    "attachment.libraryName": "Library name",
    "attachment.libraryReady": "{name} · library registered. Describe the analysis in your message. Fragment production requires qualified context.",
    "attachment.libraryUnselected": "{name} · library registered, not selected. Remove the current selected inputs before choosing this library.",
    "attachment.limit": "Exceeds this server’s {limit} per-file limit. Remove this file or ask the operator to raise the limit, then retry.",
    "attachment.memberIdentity": "{name} · {library} · {role} · lane {lane} / chunk {chunk}",
    "attachment.memberReady": "{name} · member registered. Upload the remaining declared roles, then complete the FASTQ library.",
    "attachment.missingSubmission": "No durable turn was found. Reopen the session to continue.",
    "attachment.mixedInputs": "New H5AD attachments and previously selected inputs are both present. Remove the earlier input selection or the new H5AD attachments before sending.",
    "attachment.ncbiTaxonomyIdForANewSpecies": "NCBI taxonomy ID for a new species",
    "attachment.noRetained": "No uploaded files are available in this session.",
    "attachment.noStructuredInputs": "No structured inputs",
    "attachment.noUploadedInputSelected": "No uploaded input selected",
    "attachment.orderedInputs": "Select inputs in order, then describe their roles in your message. Select up to 8 H5AD or exact grouping TSV files. Selecting inputs does not start an analysis.",
    "attachment.pairedTbiIndexOptional": "Paired TBI index (optional)",
    "attachment.parameterScope": "Specify the value and the operation it applies to.",
    "attachment.plainFastq": "Plain FASTQ",
    "attachment.progress": "Upload progress for {file}",
    "attachment.r1Genomic": "R1 (genomic)",
    "attachment.r2ABarcodeBGenomic": "R2 (A: barcode / B: genomic)",
    "attachment.r3GenomicLayoutA": "R3 (genomic, layout A)",
    "attachment.readLayout": "Read layout",
    "attachment.refreshLost": "Transfer unavailable after refresh. Remove and select the file again.",
    "attachment.registered": "{name} · registered. Describe what you want Agent to do, then send your message.",
    "attachment.registeredEligibility": "Uploaded · eligibility checked during analysis",
    "attachment.registeredInputs": "Registered inputs",
    "attachment.registeredUnselected": "{name} · registered, not selected. Remove the current selected inputs before choosing this file.",
    "attachment.registering": "Transfer complete. Waiting for registration…",
    "attachment.registrationFailed": "The file could not be registered.",
    "attachment.remove": "Remove",
    "attachment.removeAttachment": "Remove attachment",
    "attachment.removeFile": "Remove file",
    "attachment.removeIndex": "Remove index",
    "attachment.removeSelected": "Remove {name} from selected inputs",
    "attachment.reopenReference": "Reopen the pending reference request.",
    "attachment.requestRejected": "Request rejected",
    "attachment.retry": "Retry",
    "attachment.retryUpload": "Retry upload",
    "attachment.roleOfTheNextFile": "Role of the next file",
    "attachment.scatacSeqBam": "scATAC-seq BAM",
    "attachment.scatacSeqFastqLibrary": "scATAC-seq FASTQ library",
    "attachment.selectLibraryMembers": "Select completed members of one declared library. Complete the library before selecting it for a chat request.",
    "attachment.serverUploadsDisabled": "File uploads are not configured on this server.",
    "attachment.share": "Share for future laboratory analyses",
    "attachment.shared": "Available in the shared library",
    "attachment.sharedDisabled": "A shared reference library is not configured.",
    "attachment.sharedEmpty": "This session has no reusable references yet.",
    "attachment.sharedOpen": "Open a session to see its references.",
    "attachment.sharedReferenceHelp": "Uploaded references stay private. Share only references you intend others in this laboratory to use for future analyses. Experimental datasets are never added to the shared library.",
    "attachment.sourceSelected": "{files} · selected. Upload this source before sending your request.",
    "attachment.title": "Attach data",
    "attachment.tooMany": "Attach at most 16 files to one message. Remove a file before adding more.",
    "attachment.transferCompleteRegistering": "Transfer complete · registering…",
    "attachment.unavailable": "Attachments are unavailable on this server.",
    "attachment.unconfirmed": "Cannot confirm this attachment. Reopen the session to retry, or remove it.",
    "attachment.unknownSubmission": "Submission status unavailable. Retry the same submission or reopen the session.",
    "attachment.unreadable": "The upload response could not be read. Retry the same file to recover its registration.",
    "attachment.unspecified": "unspecified",
    "attachment.upload": "Upload",
    "attachment.uploadFailed": "Upload failed",
    "attachment.uploadGeneIdentifierMapping": "Upload gene identifier mapping",
    "attachment.uploadGoAnnotations": "Upload GO annotations",
    "attachment.uploadGoOntology": "Upload GO ontology",
    "attachment.uploadNewFiles": "Upload new files",
    "attachment.uploadProgress": "Uploading {file} · {percent}%",
    "attachment.uploadReusableGeneAnnotation": "Upload reusable gene annotation",
    "attachment.uploadReusableGeneRelationships": "Upload reusable gene relationships",
    "attachment.uploadReusableLiftoverChain": "Upload reusable liftOver chain",
    "attachment.uploadReusableReferenceFasta": "Upload reusable reference FASTA",
    "attachment.uploadStart": "Uploading {file}…",
    "attachment.uploading": "Uploading",
    "attachment.verifyReference": "Reference uploaded. Verifying the selected scientific resource…",
    "attachment.waitForUploads": "Wait for uploads to finish, or retry/remove failed files before sending.",
    "attachment.waitingToUpload": "Waiting to upload",
    "clarification.continue": "Confirm and continue",
    "clarification.correct": "Correct information",
    "clarification.pending": "Clarification needed",
    "clarification.plotField": "Which observation field should color this figure?",
    "clarification.plotFieldCount": "{field} ({count} observed categories)",
    "clarification.previousReference": "Previously used as reference",
    "clarification.provideDetails": "More information needed",
    "clarification.roleFile": "{role} file",
    "clustering.actualCount": "Actual cluster count",
    "clustering.aswStrategy": "ASW selection",
    "clustering.binarySearch": "Binary search",
    "clustering.candidate": "Retained candidate",
    "clustering.candidateAccepted": "Retained candidate accepted",
    "clustering.candidateLabel": "{count} clusters · resolution {resolution}",
    "clustering.conflictQuestion": "Which settings should clustering use?",
    "clustering.countSource": "Target count source",
    "clustering.directCount": "Direct native count",
    "clustering.explicitCount": "Use a specified count",
    "clustering.explicitSettings": "Use the requested native settings",
    "clustering.fixedCount": "Fixed cluster count",
    "clustering.fixedResolution": "Fixed resolution",
    "clustering.lowerResolution": "Lower resolution bound",
    "clustering.matchStatus": "Match status",
    "clustering.matched": "Exact match",
    "clustering.maxTrials": "Maximum search trials",
    "clustering.nativeDefaults": "Native defaults",
    "clustering.observedCategories": "Categories · {count}",
    "clustering.recordedValue": "Recorded value {value}",
    "clustering.referenceCount": "Count observed reference categories",
    "clustering.referenceField": "Reference label field",
    "clustering.referenceQuestion": "Which reference label field should determine the target cluster count? The numbers beside the fields count observed categories.",
    "clustering.selectedResolution": "Selected resolution",
    "clustering.strategy": "Clustering parameter strategy",
    "clustering.targetCount": "Target cluster count",
    "clustering.targetStrategy": "Target cluster count search",
    "clustering.trials": "Search trials",
    "clustering.unmatched": "No exact match found",
    "clustering.upperResolution": "Upper resolution bound",
    "composer.hint": "Describe an analysis, ask about a result, or answer Agent’s question…",
    "composer.keyboardHelp": "Enter to send · Shift+Enter for a new line",
    "composer.resizeHeight": "Resize message height",
    "conversation.acceptedContinuation": "Accepted continuation result. Earlier interruption notices describe prior attempts.",
    "conversation.attachAFile": "Attach a file",
    "conversation.attachedToThisRequest": "Attached to this request",
    "conversation.awaitingInputSelection": "Awaiting input selection",
    "conversation.checkpoint": "Captured base revision: {revision} · Generation: {generation}",
    "conversation.chooseATissueScope": "Choose a tissue scope",
    "conversation.chooseFile": "Choose file",
    "conversation.continueFromThisResult": "Continue from this result",
    "conversation.emptyHistory": "No turns yet.",
    "conversation.exactCitations": "Exact citations",
    "conversation.explanation": "Explanation",
    "conversation.missingTargets": "Result reference details were not saved for this turn.",
    "conversation.modelProfile": "Model identity is the captured turn profile.",
    "conversation.no": "No",
    "conversation.noneSpecified": "None specified",
    "conversation.notUsedByThisRequest": "Not used by this request",
    "conversation.openingWorkspace": "Opening workspace…",
    "conversation.output": "Output",
    "conversation.readyToRun": "The analysis is ready. Start it when you’re ready to proceed.",
    "conversation.recoverSavedProgress": "Recover saved progress",
    "conversation.recoveringSavedProgress": "Recovering saved progress…",
    "conversation.refreshAnalysisInputs": "Refresh available inputs",
    "conversation.researcher": "You",
    "conversation.resultReference": "Result reference",
    "conversation.resumeAnalysis": "Resume analysis",
    "conversation.revision": "Revision",
    "conversation.runPreparedAnalysis": "Run prepared analysis",
    "conversation.savedResponse": "Saved response",
    "conversation.selectedForAnalysis": "Selected for analysis",
    "conversation.startWithYourDataOrAQuestion": "Start with your data or a question.",
    "conversation.subject": "Subject",
    "conversation.title": "Conversation",
    "conversation.turn": "Turn",
    "conversation.turnDetails": "Turn details",
    "conversation.turnHistory": "Turn history",
    "conversation.unusedAttachments": "Some attachments were not used by this request",
    "conversation.useThisFile": "Use this file",
    "conversation.useUploadedFiles": "Use uploaded files",
    "conversation.usedInTheAcceptedAnalysis": "Used in the accepted analysis",
    "conversation.viewResultDetails": "View result details",
    "conversation.welcomeHelp": "Attach files or describe what you want to learn.",
    "conversation.yes": "Yes",
    "downloadError.compact": "You may continue using the compact results if an integrated export is unavailable.",
    "downloadError.heading": "Download could not be prepared",
    "downloadError.retry": "Return to the analysis tab and retry the download. Accepted scientific results remain available.",
    "downloadError.title": "Scientific download",
    "downloads.png": "Download original PNG",
    "editor.advancedParameters": "Advanced parameters",
    "editor.annotationMethod": "Annotation method",
    "editor.applyAndContinue": "Apply and continue",
    "editor.boolean": "Boolean",
    "editor.cellTypeAnnotation": "Cell type annotation",
    "editor.choice": "Choice",
    "editor.chooseFunction": "Choose the function for this value",
    "editor.chooseTrueOrFalse": "Choose true or false.",
    "editor.cluster": "Cluster",
    "editor.enterAJsonArray": "Enter a JSON array.",
    "editor.enterAJsonObject": "Enter a JSON object.",
    "editor.enterAValueOfAtLeastMinimum": "Enter a value of at least {minimum}.",
    "editor.enterCommaSeparatedNumbers": "Enter comma-separated numbers.",
    "editor.functionRequested": "Requested native function",
    "editor.functionRequired": "Choose the requested native function for this parameter.",
    "editor.geneActivityFunction": "Gene Activity function",
    "editor.geneActivityUseX": "Gene Activity use_x",
    "editor.jsonArray": "JSON array",
    "editor.jsonObject": "JSON object",
    "editor.keepRecorded": "Enter {name}, or keep its recorded value unchanged.",
    "editor.markerReference": "Marker reference",
    "editor.maximumAnnotationDepth": "Maximum annotation depth",
    "editor.noChanges": "Change at least one parameter before running.",
    "editor.noParams": "No adjustable parameters for this step.",
    "editor.number": "Number",
    "editor.numberList": "Number list",
    "editor.numberOrText": "Number or text",
    "editor.parameterNameRequiresANumber": "Parameter {name} requires a number.",
    "editor.parameterNameRequiresAWholeNumber": "Parameter {name} requires a whole number.",
    "editor.pendingValue": "Supply the requested value to continue your pending request.",
    "editor.population": "Population",
    "editor.preserveOmission": " · Value not recorded; leave empty to preserve omission.",
    "editor.previousValue": " · Recorded previous value: {value}",
    "editor.readOnly": "Read only",
    "editor.recordedDefault": " · Native/default when omitted: {value}",
    "editor.recordedExecutionDetails": "Recorded execution details",
    "editor.recordedSettings": "Recorded settings",
    "editor.resolveQuestion": " · Enter a value to resolve this question.",
    "editor.run": "Run with changes",
    "editor.selectAll": "Select all",
    "editor.selectedAnalysis": "Selected analysis {selected} · Only changes are submitted. Unchanged steps are reused where supported.",
    "editor.set": "Set {name}",
    "editor.setNull": "Set {name} to explicit null",
    "editor.sharedPreparation": "Shared preparation",
    "editor.staleDialog": "The conversation changed. Reopen the parameter dialog for the result you want.",
    "editor.supplyRequestedParameter": "Supply requested parameter",
    "editor.text": "Text",
    "editor.textList": "Text list",
    "editor.tissueContext": "Tissue context",
    "editor.title": "Adjust parameters",
    "editor.valueType": "{step} {argument} value type",
    "editor.youCanSupplyThisValueInYourReply": "You can supply this value in your reply.",
    "error.applicationFailed": "The application could not complete this turn.",
    "error.attachmentsDisabled": "Scientific attachments are not configured.",
    "error.bamLibraryContextRequired": "Select an approved paired-ATAC library context with established corrected-CB declarations for this exact BAM.",
    "error.bamProfileRequired": "Select the qualified paired-ATAC BAM source profile before preparing fragments.",
    "error.bamReferenceRequired": "Select an approved human/hg38 or mouse/mm10 reference bundle compatible with this BAM.",
    "error.bamResourceAmbiguous": "More than one BAM context default is configured. Select the qualified context explicitly before preparing fragments.",
    "error.bamSourceMismatch": "The plan does not consume the selected registered BAM and qualified context.",
    "error.bamSourceRequired": "Upload and select a BAM source before using this qualified context.",
    "error.binaryStream": "Send the file as a binary stream.",
    "error.changedSession": "The session changed. Reopen it before submitting a new turn.",
    "error.downloadBusy": "Download capacity is busy. Let an active download finish, then retry this file.",
    "error.epizooResourceConsumptionMismatch": "The plan does not consume the selected EpiZoo resource and declarations.",
    "error.epizooResourceRequired": "Select the accepted EpiZoo target model for inference.",
    "error.fastqCollectionIncomplete": "The FASTQ library is missing required read roles.",
    "error.fastqCollectionInvalid": "The FASTQ library declarations conflict or use an unsupported layout or role.",
    "error.fastqCollectionRequired": "Complete and select the FASTQ library before requesting a scientific operation on its members.",
    "error.fastqLibraryContextRequired": "Select an approved library context binding these exact FASTQ sources, barcode policy, namespace and applicable whitelist.",
    "error.fastqReferenceRequired": "Select an approved human/hg38 or mouse/mm10 reference bundle compatible with this FASTQ library.",
    "error.fastqResourceAmbiguous": "More than one FASTQ context default is configured. Select the qualified context explicitly before preparing fragments.",
    "error.fastqSourceMismatch": "The plan does not consume the selected registered FASTQ library and qualified context.",
    "error.fastqSourceRequired": "Upload and complete a FASTQ library before using this qualified context.",
    "error.fileLimit": "The accepted scientific file exceeds the configured download limit.",
    "error.fileUnavailable": "The accepted scientific file is unavailable or ineligible for download.",
    "error.fragmentsNamespaceRequired": "Declare the processing namespace for this fragments source.",
    "error.fragmentsProfileRequired": "Declare the supported external fragments source profile.",
    "error.fragmentsReferenceRequired": "Select an approved reference bundle for the declared species and assembly.",
    "error.fragmentsResourceAmbiguous": "More than one fragments default is configured. Select the reference and source declarations explicitly.",
    "error.fragmentsResourceRequired": "Select approved fragments reference and source declarations, or ask the operator to configure them.",
    "error.fragmentsSourceMismatch": "The plan does not consume the selected registered fragments source and declarations.",
    "error.fragmentsSourceRequired": "Upload and select an external fragments source before using these declarations.",
    "error.genericRequest": "Agent could not complete this request.",
    "error.h5adSourceMismatch": "The plan does not consume the selected registered H5AD.",
    "error.h5adSpeciesRequired": "Declare the dataset species for target-model inference.",
    "error.httpOperation": "The requested HTTP operation is unavailable.",
    "error.incompleteIndex": "The paired index transfer is incomplete.",
    "error.intentBinding": "The interpreted request could not be matched to the offered data or results. No new analysis was started.",
    "error.interruptedRecovery": "This interaction stopped before a response was saved. Submit a new message to continue. Scientific execution has not been resumed.",
    "error.invalidHttp": "The HTTP request is invalid.",
    "error.invalidInput": "The interactive request is invalid.",
    "error.invalidSession": "The session is unavailable or invalid.",
    "error.localResourceAccessInvalid": "The local source is unavailable or outside the approved source policy.",
    "error.localResourceBindingInvalid": "The registered input binding or its explicit scientific declarations are invalid.",
    "error.localResourceConflict": "This registration identity already belongs to a different source record.",
    "error.localResourceConsumptionMismatch": "The plan does not consume the exact selected scientific resource bindings.",
    "error.localResourceDeclarationRequired": "Required explicit scientific input declarations are missing.",
    "error.localResourceDiscoveryLimit": "The registered resource listing exceeds its supported bound.",
    "error.localResourceIntegrityInvalid": "The local source no longer matches its registered byte identity.",
    "error.localResourceOperationUnsupported": "This operation is not supported by the local resource binding boundary.",
    "error.localResourceRecordInvalid": "The local resource record is incomplete, corrupt, or invalid.",
    "error.localResourceTypeUnsupported": "The declared local input type is not supported.",
    "error.localResourceUnavailable": "The registered local resource is unavailable.",
    "error.matrixLimit": "The accepted matrix exceeds the configured download limit.",
    "error.matrixUnavailable": "The accepted matrix is unavailable or ineligible for download.",
    "error.missingArtifact": "The accepted presentation artifact is unavailable.",
    "error.missingPresentation": "No stored displayed response is available for this historical turn.",
    "error.missingReference": "The requested turn, revision, or reference is unavailable.",
    "error.missingScientificFile": "The accepted scientific file is unavailable.",
    "error.missingSession": "This conversation no longer exists on this server.",
    "error.modelLimit": "The accepted model checkpoint exceeds the configured download capacity.",
    "error.modelUnavailable": "The requested model profile is not offered or is unavailable.",
    "error.multiInputRoleInvalid": "The selected inputs need distinct, supported scientific roles.",
    "error.multiInputSourceMismatch": "The plan does not consume the exact selected inputs in their declared scientific roles.",
    "error.nativeExecutionBusy": "The configured native execution slot is occupied. No additional task was started; ask the operator to check execution availability.",
    "error.nativeExecutionFailed": "The isolated native task failed. Operator diagnostics were retained; no scientific conclusion or automatic retry was produced.",
    "error.nativeExecutionTimeout": "The native task exceeded the configured execution time. Its owned process subtree was stopped; no automatic retry was performed.",
    "error.nativeExecutionUnavailable": "The configured native execution backend is unavailable or could not confirm cleanup. Ask the operator to inspect the execution diagnostic. No automatic retry was performed.",
    "error.nativeMemoryExhausted": "The native task exhausted its configured memory resources. No scientific result was accepted and no automatic retry or data reduction was performed.",
    "error.nativeScientificRuntime": "The isolated scientific runtime is unavailable or incompatible. Ask the operator to repair it before retrying.",
    "error.nativeScientificRuntimeNamed": "The isolated scientific runtime {runtime} is unavailable or incompatible. Ask the operator to repair it before retrying.",
    "error.planningInterrupted": "Planning was interrupted before a resumable plan was persisted.",
    "error.pngType": "This artifact is not a supported PNG figure.",
    "error.processing": "This turn is already being processed.",
    "error.processingInterrupted": "Processing stopped before the response was saved. Existing scientific results are preserved. Reopening or retrying does not repeat execution.",
    "error.referenceQualification": "Reference qualification failed. Check the FASTA, optional FAI, and exact feature contigs and coordinates.",
    "error.requestFailed": "The application could not complete this request.",
    "error.requestSize": "The request is too large.",
    "error.runCancelled": "Run cancellation was observed at a cooperative checkpoint.",
    "error.sameOrigin": "Use the same-origin Agent application.",
    "error.savedEvidence": "The saved evidence required for this answer is unavailable or invalid.",
    "error.scientificArgumentsInvalid": "Scientific tool arguments are invalid.",
    "error.sendJson": "Send a valid JSON request.",
    "error.stepCancelled": "The step was not started because run cancellation took effect.",
    "error.turnConflict": "This turn identifier already belongs to a different submission.",
    "error.unreachable": "Agent could not be reached. Your submitted turn ID is retained for polling or an exact retry.",
    "error.unreadable": "Agent returned an unreadable response.",
    "error.uploadBusy": "The bounded upload capacity is busy. Retry the same attachment.",
    "error.uploadConflict": "This upload identity already belongs to different file bytes or metadata.",
    "error.uploadInterrupted": "The file transfer did not complete. Retry the same attachment.",
    "error.uploadRequest": "The upload request is invalid.",
    "error.uploadRequestInvalid": "Send one file with a valid upload identity and filename.",
    "error.uploadStorageExhausted": "Upload storage is full or its disk quota has been reached. Ask the operator to free space, then retry the same attachment.",
    "error.uploadStorageInvalid": "The controlled upload location is unavailable or unsafe.",
    "error.uploadStorageLimit": "The controlled upload location has reached its file limit.",
    "error.uploadTooLarge": "The attachment exceeds the configured upload size limit.",
    "error.uploadTooLargeDetailed": "The configured per-file upload limit is {max_bytes} bytes. Ask the operator to review upload_max_bytes for this input.",
    "error.workersBusy": "All local turn workers are busy. Retry this submission shortly.",
    "evidence.authorityScope": "Authority scope",
    "evidence.availability": "Availability: {status}\nScope: {scope} · Generation: {generation}",
    "evidence.backgroundHits": "Background hits (K)",
    "evidence.backgroundSize": "Background (N)",
    "evidence.checks": "Accepted verification checks",
    "evidence.chooseField": "Choose an accepted field and select Show evidence to read its exact value.",
    "evidence.contract": "Result contract",
    "evidence.coverage": "Coverage",
    "evidence.dependency": "Step dependency: {step}",
    "evidence.derivation": "Descriptive read sources & coverage",
    "evidence.digest": "Evidence SHA",
    "evidence.displayFailure": "Accepted evidence was received, but this browser could not display it. Reload the page to try again.",
    "evidence.downloadReport": "Download evidence report",
    "evidence.facts": "Accepted bounded facts",
    "evidence.limitations": "Limitations",
    "evidence.lineage": "Accepted lineage",
    "evidence.missingAuthority": "Reusable scientific authority is unavailable for this accepted result.",
    "evidence.missingValue": "No accepted value",
    "evidence.noSections": "No reviewed detailed-evidence section is offered for this output.",
    "evidence.noValue": "No accepted value is available.",
    "evidence.notRecorded": "Not recorded",
    "evidence.omitted": "Omitted",
    "evidence.operation": "Accepted operation: {operation}.",
    "evidence.output": "Source output",
    "evidence.partialCoverage": "Partial coverage — omitted records do not establish absence.",
    "evidence.priorInput": "Prior accepted input consumed: {argument}. This binding identifies historical input reuse.",
    "evidence.reading": "Reading accepted evidence…",
    "evidence.recordedNull": "Recorded null",
    "evidence.recovery": "Recovery contract",
    "evidence.renderFailure": "Accepted evidence rendering failed.",
    "evidence.reportHelp": "Download the complete evidence record, including accepted facts, sources and limitations.",
    "evidence.reportTitle": "Evidence and provenance",
    "evidence.run": "Source run",
    "evidence.runSha": "Run result SHA",
    "evidence.show": "Show evidence",
    "evidence.step": "Source step",
    "evidence.stepSha": "Accepted step SHA",
    "evidence.targetHits": "Target hits (O)",
    "evidence.targetSize": "Target (n)",
    "evidence.tool": "Tool",
    "evidence.unavailable": "Unavailable",
    "evidence.unsupported": "Unsupported",
    "evidence.verification": "Verification & provenance",
    "figure.ambiguousMarkers": " {count} repeated selected names omitted because native ranks do not identify a unique feature column; see the complete marker evidence.",
    "figure.analysisFigure": "Analysis figure",
    "figure.annotationLevel": "Annotation level",
    "figure.annotationUmapCaption": "Accepted UMAP colored by hierarchical annotations using exact original-source ancestry and ordered cells. Final labels may be inherited; annotation_status retains current-round evidence. Gray = unassigned. Coordinates were reused.",
    "figure.attributionCaption": "Signed nucleotide contributions on a common axis for the selected cell groups. Grey spans mark unencoded bases.",
    "figure.categoricalCaption": "Accepted UMAP coordinates colored by the recorded categorical field. Supplied or predicted labels are not independent validation.",
    "figure.clusterUmapCaption": "UMAP colored by accepted native clustering groups. Separation is descriptive, not independent validation of cell identity.",
    "figure.clusteringCaption": "Clustering agreement with the recorded reference labels. Interpretation depends on the reference's provenance and independence.",
    "figure.clusteringMetrics": "Clustering agreement",
    "figure.compositionCaption": "Final cell_type_final labels may be inherited from an ancestor. Current-round annotation_status retains ambiguous or unresolved evidence; inherited labels are not independent confident subtype assignments. Branch IDs identify computational populations, not biological truth.",
    "figure.coordinateCaption": "Accepted UMAP coordinates. No cluster or cell-type assignment is implied by this coordinate plot.",
    "figure.figures": "Figures",
    "figure.finalAnnotation": "Final annotation",
    "figure.genericCaption": "Published figure. See source details below.",
    "figure.hierarchyCaption": "Accepted branch relationships and actual stopping outcomes. Computational subdivisions are not independently validated cell types.",
    "figure.historicalCaption": "Accepted historical PNG. Figure subject metadata is unavailable; no association with the selected field is asserted.",
    "figure.inspect": "Open full-size PNG",
    "figure.inspectAction": "Inspect",
    "figure.markerDotCaption": "Accepted Gene Activity: color = log1p(mean Gene Activity), size = fraction activity > 0. Representative positive native markers; accessibility-derived activity, not measured RNA expression or independent validation.",
    "figure.markerHeatmapCaption": "Color = log1p(mean accepted Gene Activity). Representative positive native markers; accessibility-derived activity, not measured RNA expression. Bounded groups and genes are named on the plot.",
    "figure.markerUmapCaption": "Color = log1p(Gene Activity), without additional normalization. All cells use the same accepted UMAP. Accessibility-derived activity is not measured RNA expression. Native markers can help inspect candidate annotations and within-cluster heterogeneity; they are dependent evidence, not independent biological validation.",
    "figure.missingUmap": "No compatible accepted UMAP was available for this publication.",
    "figure.motifWindowCaption": "Shading marks candidate windows. Bottom bars mark the aligned segment of the first reported Tomtom match. The report contains every match.",
    "figure.previewUnavailable": "Figure preview unavailable. Download the saved PNG to inspect it; no analysis was rerun.",
    "figure.qcCaption": "Saved native QC measurements and recorded producer populations. Missing values are explicit; profiles are not recomputed after filtering. Thresholds describe the selected filtering result.",
    "figure.reusedCoordinates": "Accepted UMAP coordinates from {coordinateSource}. Categories: {field}, from {labelSource}. No UMAP fit was performed to render this figure; exact sources are saved in the technical report.",
    "figure.technicalReport": "Technical report",
    "guidance.candidateIdentity": "{capability} · Candidate {candidate} · Origin turn {turn}",
    "guidance.details": "Details",
    "guidance.evidenceHandles": "Evidence handles",
    "guidance.explicitInputs": "Explicit inputs",
    "guidance.guidanceScope": "Guidance scope",
    "guidance.historical": "Captured revision: {id}",
    "guidance.missingReadiness": "Readiness metadata was not stored for this historical candidate.",
    "guidance.missingRevision": "Captured revision metadata was not stored in this historical display.",
    "guidance.option": "Option",
    "guidance.planNotes": "Plan notes",
    "guidance.planPreparation": "Plan notes and prerequisites",
    "guidance.readiness": "Readiness",
    "guidance.registered": "Registered",
    "guidance.requestScope": "Request scope",
    "guidance.requiredParameters": "Required parameters",
    "guidance.requiredPorts": "Required ports",
    "guidance.requirements": "Analysis requirements",
    "guidance.start": "Start this analysis",
    "guidance.title": "Suggested analyses",
    "native.acceptedResult": "Accepted result",
    "native.argumentAcceptedResult": "{name} accepted result",
    "native.argumentBoolean": "{name} boolean",
    "native.argumentChoice": "{name} choice",
    "native.argumentColumn": "{name} column",
    "native.argumentInputType": "{name} input type",
    "native.argumentMatrixOrientation": "{name} matrix orientation",
    "native.argumentSource": "{name} source",
    "native.argumentSparseFormat": "{name} sparse format",
    "native.argumentTableFormat": "{name} table format",
    "native.argumentUpload": "{name} upload",
    "native.argumentValue": "{name} value",
    "native.awaitingAcceptance": "Awaiting acceptance",
    "native.callDetails": "Call details",
    "native.callDetailsUnavailable": "Call details unavailable.",
    "native.callId": "Call ID",
    "native.cellsFeatures": "Cells × features",
    "native.chooseAFunction": "Choose a function…",
    "native.chooseAPackage": "Choose a package…",
    "native.chooseAnAcceptedOutput": "Choose an accepted output…",
    "native.chooseAnUploadedFile": "Choose an uploaded file…",
    "native.chooseFile": "Choose a file for {name}",
    "native.classes": "Classes",
    "native.completed": "Completed",
    "native.completedWithoutADataResult": "Completed without a data result.",
    "native.configuration": "Configuration",
    "native.constructor": "GOEnrichmentStudyNS constructor options",
    "native.constructorHint": "Optional constructor JSON (namespaces, propagate_counts, alpha, methods)",
    "native.csvCommaSeparated": "CSV (comma separated)",
    "native.csvTsvColumnList": "CSV / TSV column → list",
    "native.csvTsvDataframe": "CSV / TSV → DataFrame",
    "native.csvTsvMatrix": "CSV / TSV → matrix",
    "native.datasetDimensions": "CellDataset defaults · human_num_ccres={human}, mouse_num_ccres={mouse}. Editable values use the pretrained model dimensions.",
    "native.default": "Default",
    "native.disabledByNativeOptions": "Disabled by native options",
    "native.documentation": "Native documentation",
    "native.downloadUnavailable": "Download unavailable.",
    "native.downloads": "Downloads",
    "native.empty": "No saved calls yet",
    "native.emptyCollection": "Empty collection.",
    "native.emptyHelp": "Returned values, modified inputs and files will appear here.",
    "native.emptyString": "Supplied · empty string",
    "native.epizooTrainer": "EpiZoo trainer",
    "native.exactColumnName": "Exact column name",
    "native.executionDiagnostic": "Native execution: {execution}. {diagnostic}",
    "native.explicitNull": "Supplied · explicit null",
    "native.featuresCellsTranspose": "Features × cells (transpose)",
    "native.figurePreviewOnly": "The saved image preserves the figure. Python Figure and Axes objects cannot be restored.",
    "native.finalizing": "Finalizing",
    "native.finishSavedResult": "Finish saved result",
    "native.function": "Function",
    "native.functionCall": "Function call",
    "native.goAnnotation": "GO annotation",
    "native.goOntology": "GO ontology",
    "native.h5adAnndata": "H5AD → AnnData",
    "native.h5adRMatrix": "H5AD → R matrix",
    "native.handle": "Handle",
    "native.heading": "Saved outputs",
    "native.incompleteNativeComponents": "Incomplete native components",
    "native.index": "Index",
    "native.indexedReferenceGenome": "Indexed reference genome",
    "native.inputs": "Inputs",
    "native.integerRange": "{name}: enter an integer representable exactly by this browser",
    "native.jsonValueListOrObject": "JSON value, list or object",
    "native.latest": "Latest",
    "native.length": "Length",
    "native.libraryCheckpointStateDictionary": "Library checkpoint state dictionary",
    "native.libraryGoStudy": "GOEnrichmentStudyNS from library references",
    "native.loading": "Loading…",
    "native.managedOutputFilename": "Managed output filename",
    "native.member": "Member",
    "native.model": "Pretrained model",
    "native.modelFromLibrary": "Model from library",
    "native.modelOptions": "Model construction options. Select EpiAgent_MSE or EpiZooDI for continuous reconstruction.",
    "native.modifiedArgument": "Modified {name}",
    "native.modifiedInput": "Modified input",
    "native.names": "Names",
    "native.nativeDataloader": "Native DataLoader",
    "native.nativeDefault": "Native default",
    "native.nativeFileInput": "Native file input",
    "native.nativeWorkspaceView": "Native workspace view",
    "native.newWorkspace": "New workspace",
    "native.noFunctionMetadataAvailable": "No function metadata available.",
    "native.noFunctionsAvailable": "No functions available.",
    "native.noInstalledPackagesAvailable": "No installed packages available.",
    "native.noSignature": "The installed callable has no inspectable signature.",
    "native.nullOption": "Explicit null",
    "native.number": "Enter a finite number.",
    "native.numericArray": "Numeric array",
    "native.numpyArrayFile": "NumPy array file",
    "native.omitted": "Omitted",
    "native.package": "Package",
    "native.parameterValue": "Parameter value",
    "native.parameters": "Parameters",
    "native.partialScientificResult": "Partial scientific result",
    "native.pinnedDnabert2Tokenizer": "Pinned DNABERT2 tokenizer",
    "native.pinnedSeamConfiguration": "Pinned SEAM configuration",
    "native.populationGeneIdsAsAJsonList": "Population gene IDs as a JSON list",
    "native.populationIds": "Population gene IDs",
    "native.previewRows": "Preview rows",
    "native.previewUnavailable": "Preview unavailable.",
    "native.producedFiles": "Produced files",
    "native.rType": "R type",
    "native.rdsRestoration": "The installed R runtime verified a saveRDS/readRDS round trip. Portability was not tested.",
    "native.readingFunctionMetadata": "Reading function metadata…",
    "native.readingInstalledFunctions": "Reading installed functions…",
    "native.readingInstalledPackages": "Reading installed packages…",
    "native.recordedArguments": "Recorded arguments",
    "native.recovering": "Recovering…",
    "native.reference": "Reference genome",
    "native.required": "Required",
    "native.returnValue": "Return value",
    "native.run": "Run function",
    "native.runIdentity": "Run",
    "native.savedCalls": "Saved calls",
    "native.seamCheckpointFromLibrary": "SEAM checkpoint from library",
    "native.selectGenome": "Choose the indexed reference genome",
    "native.selectGoAnnotation": "Select GO annotation",
    "native.selectGoOntology": "Select GO ontology",
    "native.selectReferenceGenome": "Select reference genome…",
    "native.session": "Session",
    "native.slots": "Slots",
    "native.sourceBytes": "Source bytes",
    "native.sourceMime": "Source MIME",
    "native.sourceSha256": "Source SHA-256",
    "native.sparseMatrix": "Sparse matrix",
    "native.submitted": "Submitted",
    "native.submittingFunction": "Submitting function…",
    "native.supplied": "Supplied",
    "native.tsvTabSeparated": "TSV (tab separated)",
    "native.uploadedCheckpointStateDictionary": "Uploaded checkpoint state dictionary",
    "native.uploading": "Uploading…",
    "native.validated": "Validated",
    "native.value": "Value",
    "parameterHelp.clusterCount": "Number of clusters passed to the native function.",
    "parameterHelp.components": "Number of principal components used to build the neighbor graph.",
    "parameterHelp.countingStrategy": "Choose whether to count fragments, insertions, or paired insertions.",
    "parameterHelp.directedGraph": "Treat graph edges as directed.",
    "parameterHelp.distanceMetric": "Distance metric used to compare cells.",
    "parameterHelp.edgeWeights": "Use the weights of graph edges in clustering.",
    "parameterHelp.hardNeighborCutoff": "Limit each cell to the nearest neighbors requested.",
    "parameterHelp.iterations": "Number of iterations passed to the native function.",
    "parameterHelp.metricOptions": "Options specific to the selected distance metric.",
    "parameterHelp.neighbors": "Number of nearest neighbors considered for each cell.",
    "parameterHelp.neighborsKey": "Key of the stored neighbor graph to use.",
    "parameterHelp.neighborsMethod": "Method for turning neighbor distances into graph connectivities.",
    "parameterHelp.pairwiseKey": "Key of the pairwise adjacency matrix in {slot}.",
    "parameterHelp.randomSeed": "Seed for reproducible random choices.",
    "parameterHelp.representation": "Use the exact representation key from the input data.",
    "parameterHelp.resolution": "Resolution controls how finely the graph is partitioned.",
    "parameterHelp.restrictGroups": "Limit clustering to selected categories in an observation field.",
    "parameterHelp.resultKey": "Data key under which this function stores its result.",
    "parameterHelp.returnCopy": "Request a copy from the native function.",
    "preparation.addPopulation": "Add each population to the pending list, then finish the selection.",
    "preparation.additionalMatrix": "additional training matrix",
    "preparation.allCategories": "All categories",
    "preparation.analyzeIndependently": "Analyze independently",
    "preparation.anatomy": "Current anatomical description: {anatomy}.",
    "preparation.anchorSpeciesGeneAnnotation": "anchor species gene annotation",
    "preparation.annotationSource": "Supply and identify the original count dataset to annotate.",
    "preparation.associationScopes": "Supply trait-associated genomic coordinates for {scopes}.",
    "preparation.backgroundGeneIdentifierColumn": "background gene identifier column",
    "preparation.barcodeExtraction": "barcode extraction",
    "preparation.barcodeRegex": "barcode regex",
    "preparation.barcodeRegexChoice": "Extract barcodes using a regular expression",
    "preparation.barcodeTag": "barcode tag",
    "preparation.barcodeTagChoice": "Extract barcodes from a BAM tag",
    "preparation.barcodesFromMultipleSamples": "Barcodes from multiple samples",
    "preparation.basisForTheEffectiveGenomeSize": "basis for the effective genome size",
    "preparation.binaryAccessibility": "Binary accessibility (0 or 1)",
    "preparation.ccreGroups": "Select one or more {label}. Each option shows the counts of shared and species-specific cCRE tokens.",
    "preparation.cellGroupingField": "cell grouping field",
    "preparation.cellSelectionHistory": "cell selection history",
    "preparation.cellsAlreadySelectedByTheStudy": "Cells already selected by the study",
    "preparation.chooseOperand": "Which {label} should be used for this analysis?",
    "preparation.chooseOperandForTask": "Which {label} should be used for {purpose}?",
    "preparation.chooseStep": "Which analysis step should use this {label} setting?",
    "preparation.chromosomeSizesReference": "chromosome sizes reference",
    "preparation.configuredResource": "Which configured scientific resource should be used for this source?",
    "preparation.confirmOperand": "Please confirm {value} for the {label}.",
    "preparation.contextChanged": "The captured scientific context is unavailable or changed.",
    "preparation.continueComposition": "Continue with clustering and composition",
    "preparation.continuePairs": "Continue with cCRE pairing",
    "preparation.controlCoordinateConvention": "control coordinate convention",
    "preparation.controlGroupingField": "control grouping field",
    "preparation.controlPopulations": "control populations",
    "preparation.coordinateConflict": "The selected input has conflicting information for {label}. What is the correct value?",
    "preparation.coordinateConvention": "coordinate convention",
    "preparation.crossSpeciesGeneRelationships": "cross-species gene relationships",
    "preparation.deNovo": "Switch to de novo transfer",
    "preparation.declarationDetails": "{label}: {details}",
    "preparation.depthFiltered": "Barcodes already filtered by fragment count",
    "preparation.dnaRecords": "DNA records",
    "preparation.effectiveGenomeSize": "effective genome size",
    "preparation.fragmentCounts": "Fragment counts",
    "preparation.geneAnnotationReference": "gene annotation reference",
    "preparation.generateUmap": "Generate UMAP",
    "preparation.genomeSizeQuestion": "What effective genome size in bases should MACS3 use for this assembly and analysis scope?",
    "preparation.goOperands": "Select one or more {label} for GO enrichment.",
    "preparation.groupingField": "grouping field",
    "preparation.human": "Human",
    "preparation.incompatibleRepresentation": "The requested {method} model is incompatible with the selected input ({species}). Use {alternative} instead?",
    "preparation.inputAssembly": "reference genome assembly",
    "preparation.inputMatrix": "input matrix",
    "preparation.inputMatrixQuestion": "What do the values in the {matrix} represent?",
    "preparation.inputMatrixTfidfQuestion": "What do the values in the {matrix} represent? This determines whether the analysis applies TF-IDF or uses the supplied normalized values.",
    "preparation.inputOrganism": "organism of the input cells",
    "preparation.insertionCounts": "Insertion counts",
    "preparation.interrupted": "Preparation stopped before analysis started. Your answer was saved.",
    "preparation.louvainClusters": "Louvain clusters",
    "preparation.macroCcreGroups": "macro-cCRE groups",
    "preparation.motifOperand": "Select the {label} for motif enrichment.",
    "preparation.mouse": "Mouse",
    "preparation.nativeTfidf": "Accessibility already normalized with native TF-IDF",
    "preparation.numberOfClusters": "number of clusters",
    "preparation.oneBasedClosed": "One-based, closed",
    "preparation.orientedGenomicWindows": "oriented genomic windows",
    "preparation.pairedInsertionCounts": "Paired-end insertion counts",
    "preparation.pairingDirections": "pairing directions",
    "preparation.partnerMatrix": "partner-species matrix",
    "preparation.partnerSpeciesGeneAnnotation": "partner species gene annotation",
    "preparation.peakCounts": "Counts per peak",
    "preparation.poolSelectedPopulations": "Pool selected populations",
    "preparation.populationAnalysis": "population analysis",
    "preparation.populationQuestion": "How were the cell barcodes in this source selected?",
    "preparation.predictionGenes": "Select one or more genes for independent predictions. Each label shows its training role.",
    "preparation.previousReferenceField": "{field} · Previously used as reference",
    "preparation.primaryPopulations": "primary populations",
    "preparation.provideOperand": "Please provide the {label} for this analysis.",
    "preparation.publishedGroups": "Published the confirmed grouping ({before} → {after} groups).",
    "preparation.publishedGroupsAndPairs": "Published the confirmed grouping ({before} → {after} groups). Macro-cCRE pairs were published.",
    "preparation.questionStale": "This question has changed or already been answered.",
    "preparation.readGroupChoice": "Use BAM read-group tag (barcode_tag=RG)",
    "preparation.referenceAnnotationField": "reference annotation field",
    "preparation.referenceGenome": "reference genome",
    "preparation.referenceGroups": "Select the reference cell groups to evaluate.",
    "preparation.referenceMatrix": "reference matrix",
    "preparation.refinedGroups": "refined groups",
    "preparation.regulatoryCategory": "regulatory category",
    "preparation.regulatoryGroups": "regulatory groups",
    "preparation.representationMethod": "representation method",
    "preparation.resumeUnavailable": "This analysis has no preparation that can be resumed.",
    "preparation.retainedGroups": "Retained the selected grouping ({before} groups).",
    "preparation.retainedPairs": "Retained the selected grouping and published macro-cCRE pairs.",
    "preparation.scalarQuestion": "What value should be used for {label}?",
    "preparation.searchTraits": "Search and add traits, then finish the selection.",
    "preparation.secondCoordinates": "second input coordinate convention",
    "preparation.secondInputGroupingField": "second input grouping field",
    "preparation.secondInputPopulations": "second input populations",
    "preparation.selectControls": "Select a control population for each primary population.",
    "preparation.selectModelGroups": "Select model cell groups. Each group will be analyzed with every selected DNA record.",
    "preparation.selectOneOrMoreLabel": "Select one or more {label}.",
    "preparation.selectTheGroupingField": "Select the grouping field.",
    "preparation.selectedControls": "Selected controls",
    "preparation.selectedPopulations": "Selected populations",
    "preparation.selectedValues": "{title}: {values}",
    "preparation.sequenceAndGroupAttributions": "sequence and group attributions",
    "preparation.sequenceAndGroupPairs": "sequence and group pairs",
    "preparation.shared": "Shared",
    "preparation.shuffledControl": "Native shuffled control",
    "preparation.skipUmap": "Skip UMAP",
    "preparation.sourceField": "source field",
    "preparation.species": "species",
    "preparation.speciesSpecific": "Species-specific",
    "preparation.stateBMatrix": "State B matrix",
    "preparation.studyGeneIdentifierColumn": "study gene identifier column",
    "preparation.summedPeakSignal": "Accessibility signal summed across overlapping peaks",
    "preparation.tissueHelp": "A tissue scope narrows the search for candidate identities. If the tissue is unknown, you can use marker evidence from all tissues.",
    "preparation.tissueQuestion": "Choose the tissue scope for cell-type annotation.",
    "preparation.tissueScope": "tissue scope",
    "preparation.tissueUnrestricted": "Unknown tissue / No tissue restriction",
    "preparation.trainedSequenceModel": "trained sequence model",
    "preparation.trainingGenes": "Select the perturbations to train on. Counts show measured cells. Uncheck a gene to hold out all its perturbed cells.",
    "preparation.trainingGroups": "Select the groups that contribute to both the embeddings and peak accessibility.",
    "preparation.umapQuestion": "Generate UMAP? No compatible UMAP coordinates were found. Would you like to compute UMAP for visualization? This will run an additional scientific analysis.",
    "preparation.unavailableControl": "A supplied control has no usable sequences. Choose an available control population or explicitly choose native shuffled controls. To replace the control file, attach the replacement to a new request.",
    "preparation.uncalledSample": "One sample with no previous cell calling",
    "preparation.ungrouped": "Use the entire input without grouping",
    "preparation.uploadAnnotation": "Upload a reusable GTF or GFF for {species} ({assembly}).",
    "preparation.uploadArgument": "Upload {argument}",
    "preparation.uploadChain": "Upload a reusable liftOver chain from {assembly} to {destination_assembly} for mapped transfer.",
    "preparation.uploadGeneMapping": "NCBI gene_info or a versioned mapping TSV",
    "preparation.uploadGenome": "Upload a reusable reference FASTA for {species} ({assembly}).",
    "preparation.uploadGo": "Add a reusable {format} reference for {species}.",
    "preparation.uploadIndexed": "Add an indexed reference for {species} ({assembly}).",
    "preparation.uploadRelationships": "Upload a versioned gene relationship TSV for {species} and {partner_species}.",
    "preparation.validationMatrix": "validation matrix",
    "preparation.zeroBasedHalfOpen": "Zero-based, half-open",
    "progress.alsoRunning": "Also running: ",
    "progress.branch": "Branch: ",
    "progress.childSteps": "Native child steps completed: {completed_children}",
    "progress.elapsed": "{elapsed_seconds} s elapsed",
    "progress.embeddingInference": "Cell embedding extraction",
    "progress.evaluatingReference": "Evaluating reference",
    "progress.failed": "Failed",
    "progress.figuresDelivered": "Figures delivered",
    "progress.inferenceCells": "{completed}/{total} cells",
    "progress.interruptedNoAutomaticRetry": "Interrupted. No automatic retry.",
    "progress.iterations": "{completed}/{total} iterations",
    "progress.level": "Level {level}",
    "progress.loadingModel": "Loading model",
    "progress.mostRecentNativeOperation": "Most recent native operation: ",
    "progress.nativeOperationRunning": "Native operation running: ",
    "progress.nativeUnitActive": "Native unit active",
    "progress.operationId": "Operation ID: ",
    "progress.optimizerUpdates": "{updates} optimizer updates",
    "progress.pending": "Pending",
    "progress.pendingBranches": "Known pending branches: {pending_branches}",
    "progress.preparingData": "Preparing data",
    "progress.preparingOptimalTransport": "Preparing optimal transport",
    "progress.ready": "Ready",
    "progress.recordedOutcome": "Recorded outcome: ",
    "progress.running": "Running",
    "progress.runningOperation": "Running: ",
    "progress.savingCheckpoint": "Saving checkpoint",
    "progress.savingResult": "Saving result",
    "progress.skipped": "Skipped",
    "progress.skippedUpdates": "{skipped} skipped",
    "progress.stepDetails": "Execution steps",
    "progress.stepProgress": "Step progress",
    "progress.stepsCompleted": "Steps completed",
    "progress.submittingRequest": "Submitting request…",
    "progress.succeeded": "Succeeded",
    "progress.training": "Training",
    "progress.trainingFinalizing": "Iterations complete · finalizing training",
    "progress.trainingIterations": "Training iterations",
    "progress.verifyingPublication": "Verifying publication",
    "reasoning.high": "High",
    "reasoning.low": "Low",
    "reasoning.max": "Max",
    "reasoning.medium": "Medium",
    "reasoning.none": "None",
    "reasoning.xhigh": "Extra High",
    "recent.byId": "Open by ID",
    "recent.clear": "Clear recent history",
    "recent.clearHelp": "Clears this browser’s list. The open conversation and saved analyses remain available by ID.",
    "recent.hint": "Enter a known session ID",
    "recent.noRecentConversations": "No recent conversations",
    "results.acceptedAndEffective": "Accepted and effective",
    "results.acceptedArgument": "Accepted argument",
    "results.acceptedArtifact": "Accepted artifact",
    "results.additionalFiles": "Additional files",
    "results.annotationHierarchy": "Annotation hierarchy",
    "results.branchCoverage": "Recorded branch summary; omitted branches do not establish absence. Full results remain available in downloads.",
    "results.cellTypeComposition": "Cell-type composition",
    "results.cells": "Cells",
    "results.createdRevision": "View created result revision {revision}",
    "results.current": "Current",
    "results.download": "Download",
    "results.earlierResult": "Earlier result",
    "results.empty": "Your accepted results will appear here. Start with a question or attach data in the conversation.",
    "results.emptyPicker": "No results yet",
    "results.executionDuration": "Execution time",
    "results.executionStepsForThisRevision": "Execution steps for this revision",
    "results.explicitValue": "Explicit value",
    "results.features": "Features",
    "results.fileAnalysis": "Compact analysis result",
    "results.fileAnnotated": "Annotated data",
    "results.fileData": "Scientific data and tables",
    "results.fileIntegrated": "Original measurements with analysis",
    "results.fileStatistics": "Statistical results",
    "results.inspectField": "Select an accepted field to inspect its exact value and provenance.",
    "results.inventoryOnly": "Inventory only",
    "results.item": "Result",
    "results.levelsReached": "Levels reached",
    "results.loadingResults": "Loading results…",
    "results.markerActivityDotPlot": "Marker activity dot plot",
    "results.markerActivityHeatmap": "Marker activity heatmap",
    "results.missingEvidence": "Accepted evidence is unavailable for these output names.",
    "results.missingSummary": "Accepted summary unavailable. Detailed historical outputs remain accessible.",
    "results.nBranches": "N branches",
    "results.noAcceptedSummaryIsAvailable": "No accepted summary is available.",
    "results.noDownloads": "No downloads are available for this result.",
    "results.noParametersRecordedForThisStep": "No parameters recorded for this step.",
    "results.operations": "Operations",
    "results.parentMethods": "Earlier operations remain in their own results",
    "results.peaks": "Peaks",
    "results.previewUnavailable": "Preview unavailable",
    "results.qcInputBarcodes": "QC input barcodes",
    "results.qcMeasurements": "QC measurements",
    "results.qcRetainedBarcodes": "QC retained barcodes",
    "results.qualifications": "Evidence scope & technical qualifications",
    "results.recentResult": "Recent result",
    "results.recordedEffectiveValue": "Recorded effective value",
    "results.recordedInvocation": "Recorded invocation",
    "results.recordedNativeDefault": "Recorded native default",
    "results.requestedRetryIfNeeded": "Requested — retry if needed",
    "results.resultIdentity": "Result identity",
    "results.resultOutsideAvailableHistory": "Result outside available history",
    "results.retainedFittedValue": "Retained fitted value",
    "results.reusedActivity": "Accepted Gene Activity on reused UMAP coordinates; no fitting or additional normalization. Accessibility-derived activity is not RNA expression or independent validation.",
    "results.sameResult": "Same result",
    "results.seeAcceptedFieldsInDetails": "The evidence report lists available accepted fields.",
    "results.selectedByAgent": "Selected by Agent",
    "results.selectedByAsw": "Selected by ASW",
    "results.sharedCount": "Recorded for {count} accepted outputs: {sources}. Equal counts alone do not establish shared cells.",
    "results.sourceRuns": "Source runs",
    "results.structuredAcceptedRecords": "Structured accepted records",
    "results.summary": "Summary",
    "results.summaryBounded": "This view omits the summary. The evidence report lists available accepted fields.",
    "results.terminalPopulations": "Terminal populations",
    "results.theRegisteredInput": "the registered input",
    "results.title": "Results",
    "results.umapCategoricalField": "UMAP · categorical field",
    "results.umapCellTypeAnnotation": "UMAP · cell-type annotation",
    "results.umapClusters": "UMAP · clusters",
    "results.umapCoordinates": "UMAP coordinates",
    "results.umapMarkerActivity": "UMAP · marker activity",
    "results.viewRevision": "View revision {revision}",
    "selection.acceptAgentProposal": "Accept Agent proposal",
    "selection.add": "Add",
    "selection.addOrMove": "Add or move",
    "selection.agentProposal": "Agent proposal",
    "selection.agentRationale": "Agent rationale",
    "selection.associations": "Associations",
    "selection.category": "Category",
    "selection.centroidCosine": "Centroid cosine",
    "selection.chooseACluster": "Choose a cluster",
    "selection.chooseAClusterToAddOrMove": "Choose a cluster to add or move",
    "selection.chooseValue": "Choose value",
    "selection.citedObservations": "Cited observations",
    "selection.confirmEditedGrouping": "Confirm edited grouping",
    "selection.downloadReviewedEvidence": "Download reviewed evidence",
    "selection.exact": "Exact",
    "selection.finalGroupName": "Final group name",
    "selection.finish": "Finish",
    "selection.giveEachGroupADistinctNameAndAt": "Give each group a distinct name and at least one cluster.",
    "selection.group": "Group",
    "selection.groups": "Groups",
    "selection.includeDescendants": "Include descendants",
    "selection.independentClusters": "Independent clusters",
    "selection.keepCurrentGrouping": "Keep current grouping",
    "selection.loadMore": "Load more",
    "selection.mappedLoci": "Mapped loci",
    "selection.newGroup": "New group",
    "selection.noMatchingTraits": "No matching traits",
    "selection.none": "None",
    "selection.normalizedGraphWeight": "Normalized graph weight",
    "selection.originalAgentRationale": "Original Agent rationale",
    "selection.removeCluster": "Remove cluster",
    "selection.removeGroup": "Remove group",
    "selection.researcherEditedMembership": "Researcher-edited membership",
    "selection.researcherEdits": "Researcher edits",
    "selection.restoreAgentProposal": "Restore Agent proposal",
    "selection.search": "Search",
    "selection.searchTraits": "Search traits",
    "selection.species": "Species",
    "selection.studies": "Studies",
    "selection.umapCentroidDistance": "UMAP centroid distance",
    "sequence.alignedAttribution": "Aligned attribution",
    "sequence.alignedGroups": "Aligned groups",
    "sequence.alignedSequenceSegment": "Aligned sequence segment",
    "sequence.attribution": "Attribution",
    "sequence.attributionAndCandidateWindows": "Attribution and candidate windows",
    "sequence.candidateOverview": "Candidate overview",
    "sequence.candidateWindow": "Candidate window",
    "sequence.cellGroup": "Cell group",
    "sequence.dnaRecord": "DNA record",
    "sequence.downloadNativeAlignment": "Download native alignment",
    "sequence.downloadPng": "Download PNG",
    "sequence.eValue": "E-value",
    "sequence.individualScale": "Individual vertical scale. Values retain their recorded signs and magnitudes.",
    "sequence.loadingAcceptedSequenceResults": "Loading accepted sequence results…",
    "sequence.missingDetail": "Accepted sequence detail is unavailable.",
    "sequence.motifMatches": "Motif matches",
    "sequence.nativeReportOrder": "Native report order",
    "sequence.nativeTomtomAlignment": "native Tomtom alignment",
    "sequence.negative": "Negative",
    "sequence.next": "Next",
    "sequence.nextCandidates": "Next candidates",
    "sequence.nextOverview": "Next overview",
    "sequence.noMatches": "No matches met the recorded reporting rule for this candidate.",
    "sequence.noPeaks": "No informative candidate peaks were published for this profile.",
    "sequence.optimalOffset": "Optimal offset",
    "sequence.overlap": "Overlap",
    "sequence.pValue": "P-value",
    "sequence.positive": "Positive",
    "sequence.previous": "Previous",
    "sequence.previousCandidates": "Previous candidates",
    "sequence.previousOverview": "Previous overview",
    "sequence.qValue": "Q-value",
    "sequence.rebuildView": "Rebuild view",
    "sequence.regulatorySequenceResults": "Regulatory sequence results",
    "sequence.reportedMatches": "reported matches",
    "sequence.reportingRule": "Reporting rule",
    "sequence.rowsReportMotifSimilarityPEAndQ": "Rows report motif similarity. P, E and Q values describe statistical support for the match. Binding and regulatory activity require experimental evidence.",
    "sequence.sharedScale": "Groups share a vertical scale and an aligned sequence axis. Choose one group for its individual scale.",
    "sequence.tfAndAccession": "TF and accession",
    "sequence.thisSavedFigureIsUnavailable": "This saved figure is unavailable.",
    "sequence.tomtomOrientation": "Tomtom orientation",
    "sequence.window": "Window",
    "status.analysisCompleted": "Analysis completed",
    "status.analysisCompletedHistoricalResult": "Analysis completed · Historical result",
    "status.analysisFailed": "Analysis failed",
    "status.analysisInProgress": "Analysis in progress",
    "status.answerAvailable": "Answer available",
    "status.answerUnavailable": "Answer unavailable",
    "status.cancelled": "Cancelled",
    "status.interrupted": "Interrupted",
    "status.planPrepared": "Plan prepared",
    "status.planning": "Planning",
    "status.preparingResponse": "Preparing response…",
    "status.preparingResults": "Analysis completed. Preparing the results and explanation.",
    "status.readyForExecution": "Ready for execution",
    "status.requestFailedBeforeAnalysisStarted": "Request failed before analysis started",
    "status.requestReceived": "Request received",
    "status.resultUnavailable": "Result unavailable",
    "status.revisionSelected": "Revision selected",
    "status.savedProgressRequiresRecovery": "Saved progress requires recovery",
    "status.unavailable": "Unavailable",
    "summary.field.adjustedRandIndex": "ARI",
    "summary.field.ampSkippedUpdates": "Updates skipped by AMP",
    "summary.field.assignmentRate": "Assignment rate",
    "summary.field.averageMethod": "Metric averaging",
    "summary.field.cellOrderPreserved": "Cell order preserved",
    "summary.field.checkpointOptimizerUpdates": "Successful optimizer updates during checkpoint training",
    "summary.field.classifierAmpSkippedUpdates": "Classifier updates skipped by AMP",
    "summary.field.classifierOptimizerUpdates": "Successful classifier optimizer updates",
    "summary.field.completeness": "Completeness",
    "summary.field.density": "Density",
    "summary.field.embeddingDim": "Embedding dimensions",
    "summary.field.executedIterations": "Executed training iterations",
    "summary.field.homogeneity": "Homogeneity",
    "summary.field.mappedFraction": "Mapped fraction",
    "summary.field.measurement": "Scientific measurement",
    "summary.field.metricBackend": "Metric backend",
    "summary.field.modelState": "Model training state",
    "summary.field.nConditions": "Conditions",
    "summary.field.nEvaluatedCells": "Evaluated cells",
    "summary.field.nFeatures": "Features",
    "summary.field.nGroups": "Groups",
    "summary.field.nLists": "Submitted lists",
    "summary.field.nNeighbors": "Neighbors",
    "summary.field.nPeaks": "Peaks",
    "summary.field.nPredictedClusters": "Predicted clusters",
    "summary.field.nReferenceCategories": "Reference categories",
    "summary.field.nReferenceClasses": "Reference classes",
    "summary.field.nReported": "Reported records",
    "summary.field.nSequences": "Sequences",
    "summary.field.nTests": "Requested tests",
    "summary.field.nValidTests": "Valid tests",
    "summary.field.nnz": "Nonzero entries",
    "summary.field.normalizedMutualInformation": "NMI",
    "summary.field.optimizerUpdates": "Successful optimizer updates",
    "summary.field.preparation": "Model input preparation",
    "summary.field.referenceCategoryCount": "Observed reference categories",
    "summary.field.requestedIterations": "Requested training iterations",
    "summary.field.species": "Species",
    "summary.field.targetMatched": "Target reached",
    "summary.field.vMeasure": "V-measure",
    "summary.value.averageMethod.arithmetic": "Arithmetic mean",
    "summary.value.modelState.fineTuned": "Fine-tuned",
    "summary.value.modelState.initialized": "Initialized",
    "summary.value.modelState.posttrained": "Post-trained",
    "summary.value.modelState.pretrained": "Pretrained",
    "summary.value.preparation.fragmentOverlapCounts": "Fragment overlap counts",
    "summary.value.preparation.orderedCcreMatrix": "Ordered cCRE matrix",
    "summary.value.preparation.reorderedCcreMatrix": "Reordered cCRE matrix",
    "task.analysis": "Scientific analysis",
    "task.analyzeGoEnrichment": "Gene Ontology enrichment",
    "task.analyzeGwasEnrichment": "GWAS association-locus enrichment",
    "task.analyzeMotifEnrichment": "Motif discovery and enrichment",
    "task.analyzeTfTargetEnrichment": "Transcription factor target enrichment",
    "task.buildReplicatePseudobulk": "Replicate-aware pseudobulk",
    "task.buildScatacCellByFeatures": "Regulatory feature matrix",
    "task.callScatacPeaks": "Accessible peaks",
    "task.clustering": "Clustering",
    "task.clusteringUmap": "Clustering and UMAP",
    "task.computeScatacQc": "scATAC quality control",
    "task.differentialAccessibility": "Differential accessibility",
    "task.evaluateCellClustering": "Clustering evaluation",
    "task.evaluateCellPredictions": "Cell prediction evaluation",
    "task.extractCellEmbeddings": "Cell embeddings",
    "task.fineTuneFoundationModel": "Model training",
    "task.imputeAccessibility": "Accessibility imputation",
    "task.inspectScatac": "Dataset inspection",
    "task.inspectScatacFragments": "Fragment inspection",
    "task.nativeFunction": "{package} function",
    "task.predictCellTypes": "Cell type predictions",
    "task.prepareScatacFragments": "Fragment preparation",
    "task.transferCellLabels": "Cell-label transfer",
    "toolbar.automatic": "Automatic",
    "toolbar.dark": "Switch to dark appearance",
    "toolbar.language": "Language",
    "toolbar.light": "Switch to light appearance",
    "toolbar.mode": "Agent mode",
    "toolbar.model": "Conversation model",
    "toolbar.new": "New conversation",
    "toolbar.reasoning": "Reasoning effort",
    "toolbar.recent": "Recent",
    "workspace.aUsefulLabelForThisLibrary": "A useful label for this library",
    "workspace.acceptedFieldDetails": "Accepted field (details)",
    "workspace.addAnotherInput": "Add another input",
    "workspace.advancedFileRegistration": "Advanced file registration",
    "workspace.askAgent": "Ask Agent",
    "workspace.attachFiles": "Attach files",
    "workspace.bamDefaultSuffix": " (BAM default)",
    "workspace.browseAResult": "Browse a result",
    "workspace.cancelTurn": "Cancel turn",
    "workspace.close": "Close",
    "workspace.configuredResources": "Configured resources",
    "workspace.conversationAndMessageComposer": "Conversation and message composer",
    "workspace.conversationMessages": "Conversation messages",
    "workspace.createASessionOrReopenOneToBegin": "Create a session or reopen one to begin.",
    "workspace.default": " (default)",
    "workspace.detailSection": "Detail section",
    "workspace.detailedEvidence": "Detailed evidence",
    "workspace.eG001": "e.g. 001",
    "workspace.enterForANewLineCtrlEnterTo": "Enter for a new line · Ctrl / ⌘ + Enter to send",
    "workspace.exactCategoricalField": "Exact categorical field",
    "workspace.exactSubjectId": "Exact subject ID",
    "workspace.fileTransferProgress": "File transfer progress",
    "workspace.forAContingencyTable": "For a contingency table",
    "workspace.fragmentDefaultSuffix": " (fragments default)",
    "workspace.inputsAndDeclarations": "Inputs and declarations",
    "workspace.loadEarlierMessages": "Load earlier messages",
    "workspace.loadingFigure": "Loading figure…",
    "workspace.loadingModelChoices": "Loading model choices…",
    "workspace.maximumRecords": "Maximum records",
    "workspace.messageAttachments": "Message attachments",
    "workspace.methodsParameters": "Methods & parameters",
    "workspace.oneExplicitlyDeclaredLibrary": "One explicitly declared library",
    "workspace.recentConversationsThisBrowser": "Recent conversations · this browser",
    "workspace.recordOffset": "Record offset",
    "workspace.registeredInput": "Registered input",
    "workspace.reopen": "Reopen",
    "workspace.resizePanes": "Resize workspace panes",
    "workspace.retrySameSubmission": "Retry same submission",
    "workspace.reusableReferences": "Reusable references",
    "workspace.secondAcceptedResult": "Second accepted result",
    "workspace.secondCategoricalField": "Second categorical field",
    "workspace.selectAcceptedInputs": "Select the accepted results needed for this request. Then describe your task.",
    "workspace.selectedInputOrder": "Selected input order",
    "workspace.showSupportedDetail": "Show supported detail",
    "workspace.stepProvenance": "Step provenance",
    "workspace.subjectWhenRequired": "Subject, when required",
    "workspace.supportedDetailedEvidence": "Supported detailed evidence",
    "workspace.title": "Agent — Research workspace",
    "workspace.useAcceptedResultsAsInputs": "Use accepted results as inputs",
    "workspace.useRegisteredInputs": "Use registered inputs",
    "workspace.workspaceView": "Workspace view",
    "workspace.writeARequest": "Write a request"
  },
  "es": {
    "action.cancel": "Cancelar",
    "action.done": "Listo",
    "action.send": "Enviar",
    "attachment.aR1R2BarcodeR3": "A: R1 + código de barras R2 + R3",
    "attachment.addAReferenceGenome": "Añadir un genoma de referencia",
    "attachment.addAReusableLiftoverChain": "Añadir una cadena liftOver reutilizable",
    "attachment.addGeneIdentifierMapping": "Añadir una correspondencia de identificadores de genes",
    "attachment.addGoAnnotations": "Añadir anotaciones GO",
    "attachment.addGoOntology": "Añadir una ontología GO",
    "attachment.addReferenceFasta": "Añadir un FASTA de referencia",
    "attachment.addReusableGeneAnnotation": "Añadir una anotación génica reutilizable",
    "attachment.addReusableGeneRelationships": "Añadir relaciones entre genes reutilizables",
    "attachment.addSelected": "Añadir los archivos seleccionados",
    "attachment.bR1R2I2Barcode": "B: R1 + R2 + código de barras I2",
    "attachment.bamChoice": "Elegir entradas BAM configuradas",
    "attachment.bamDefault": "Usar el contexto BAM configurado explícitamente",
    "attachment.bamHelp": "Describa cómo quiere procesar este BAM. Antes del análisis se le pedirán las entradas que falten.",
    "attachment.cellGroupingTsvCellIdGroup": "TSV de grupos celulares (cell_id, group)",
    "attachment.cellGroups": "Grupos celulares",
    "attachment.changedReference": "La solicitud de referencia pendiente ha cambiado. Vuelva a abrir la pregunta.",
    "attachment.checking": "Comprobando los archivos declarados y completando la biblioteca…",
    "attachment.choose": "Elegir archivos",
    "attachment.chooseASupportedLayout": "Elegir una disposición compatible",
    "attachment.chooseChain": "Elegir cadena",
    "attachment.chooseFasta": "Elegir FASTA",
    "attachment.chooseFileToRegister": "Elegir archivo para registrar",
    "attachment.chooseGene2GoFile": "Elegir archivo gene2go",
    "attachment.chooseGtfOrGff": "Elegir GTF o GFF",
    "attachment.chooseMappingFile": "Elegir archivo de correspondencias",
    "attachment.chooseOboFile": "Elegir archivo OBO",
    "attachment.chooseRelationshipsTsv": "Elegir TSV de relaciones",
    "attachment.chooseTheEncoding": "Elegir la codificación",
    "attachment.chooseTheReadRole": "Elegir la función de la lectura",
    "attachment.chooseUploaded": "Elegir archivos ya subidos",
    "attachment.chunk": "Bloque",
    "attachment.completeFastqLibrary": "Completar biblioteca FASTQ",
    "attachment.completedLibraryLabel": "Etiqueta de la biblioteca completa",
    "attachment.completingLibrary": "Completando la biblioteca…",
    "attachment.configuredHint": "Elija entradas o declaraciones configuradas para una fuente cargada.",
    "attachment.declareFastq": "Declare la función y la codificación de cada archivo antes de cargarlo. El nombre de archivo no determina su función. Para cada combinación de carril y bloque, cargue un archivo por cada función obligatoria. I1 es opcional. Para sustituir un archivo registrado, declare un nombre de biblioteca nuevo.",
    "attachment.eligibilityNotice": "Los archivos acompañan a este mensaje. La carga por sí sola no valida el archivo ni completa el análisis.",
    "attachment.emptyQueue": "No hay archivos pendientes de carga. Puede enviar el mensaje sin adjuntar archivos.",
    "attachment.externalFragments": "Fragmentos externos",
    "attachment.failedRetry": "Error al cargar. Vuelva a intentar la carga de este archivo.",
    "attachment.fastaIndex": "Índice FAI (opcional, se genera si se omite)",
    "attachment.fastqChoice": "Elegir entradas FASTQ configuradas",
    "attachment.fastqDefault": "Usar el contexto FASTQ configurado explícitamente",
    "attachment.fastqHelp": "Describa cómo quiere procesar esta biblioteca FASTQ. Los requisitos de referencia y de códigos de barras dependen del análisis.",
    "attachment.fastqLibrary": "Biblioteca FASTQ",
    "attachment.fileCountLimit": "Hasta 16 archivos por mensaje",
    "attachment.fileEncoding": "Codificación del archivo",
    "attachment.fileLimits": "Hasta 16 archivos por mensaje · {size} por archivo",
    "attachment.fileRegistered": "{name} · {role} · registrado",
    "attachment.fileSelected": "{file} · seleccionado. Cargue el archivo antes de enviar la solicitud.",
    "attachment.fileTypeToRegister": "Tipo de archivo que se va a registrar",
    "attachment.files": "Archivos",
    "attachment.fragmentChoice": "Elegir declaraciones de fragmentos aprobadas",
    "attachment.fragmentDefault": "Usar el valor predeterminado de fragmentos configurado explícitamente",
    "attachment.fragmentHelp": "Elija un conjunto aprobado de declaraciones de fragmentos con referencia, perfil de origen y espacio de nombres. Al enviar la solicitud se indicarán los requisitos que falten.",
    "attachment.fragments": "Fragmentos",
    "attachment.gzipFastq": "FASTQ comprimido con gzip",
    "attachment.h5adMatrix": "Matriz H5AD",
    "attachment.help": "Adjunte un archivo o elija una entrada registrada. La carga no inicia ningún análisis.",
    "attachment.i1OptionalIndex": "I1 (índice opcional)",
    "attachment.i2BarcodeLayoutB": "I2 (código de barras, disposición B)",
    "attachment.indexedFragments": "Fragmentos + TBI",
    "attachment.inputRoles": "Describa cómo se debe usar cada entrada seleccionada. Las entradas configuradas pueden aportar ajustes relacionados.",
    "attachment.interrupted": "La carga se interrumpió. Vuelva a cargar el mismo archivo para recuperar su registro.",
    "attachment.interruptedRetry": "Carga interrumpida. Vuelva a cargar este archivo.",
    "attachment.lane": "Carril",
    "attachment.libraryName": "Nombre de la biblioteca",
    "attachment.libraryReady": "{name} · biblioteca registrada. Describa el análisis en su mensaje. Para generar fragmentos se necesita un contexto validado.",
    "attachment.libraryUnselected": "{name} · biblioteca registrada sin seleccionar. Quite las entradas seleccionadas antes de elegir esta biblioteca.",
    "attachment.limit": "Supera el límite de {limit} por archivo de este servidor. Quite el archivo o pida al administrador que aumente el límite y vuelva a intentarlo.",
    "attachment.memberIdentity": "{name} · {library} · {role} · carril {lane} / bloque {chunk}",
    "attachment.memberReady": "{name} · archivo registrado. Cargue los demás archivos declarados y complete la biblioteca FASTQ.",
    "attachment.missingSubmission": "No se encontró ningún turno guardado. Vuelva a abrir la sesión para continuar.",
    "attachment.mixedInputs": "Hay archivos H5AD adjuntos nuevos y entradas seleccionadas anteriormente. Antes de enviar, quite la selección anterior o los nuevos adjuntos H5AD.",
    "attachment.ncbiTaxonomyIdForANewSpecies": "ID taxonómico del NCBI para una especie nueva",
    "attachment.noRetained": "No hay archivos subidos disponibles en esta sesión.",
    "attachment.noStructuredInputs": "Sin entradas estructuradas",
    "attachment.noUploadedInputSelected": "No se ha seleccionado ninguna entrada cargada",
    "attachment.orderedInputs": "Seleccione las entradas en orden y describa sus funciones en el mensaje. Puede seleccionar hasta 8 archivos H5AD o TSV con los grupos exactos. La selección no inicia el análisis.",
    "attachment.pairedTbiIndexOptional": "Índice TBI asociado (opcional)",
    "attachment.parameterScope": "Especifique el valor y la operación a la que se aplica.",
    "attachment.plainFastq": "FASTQ sin comprimir",
    "attachment.progress": "Progreso de carga de {file}",
    "attachment.r1Genomic": "R1 (genómica)",
    "attachment.r2ABarcodeBGenomic": "R2 (A: código de barras / B: genómica)",
    "attachment.r3GenomicLayoutA": "R3 (genómica, disposición A)",
    "attachment.readLayout": "Disposición de las lecturas",
    "attachment.refreshLost": "La transferencia ya no está disponible tras actualizar la página. Quite el archivo y vuelva a seleccionarlo.",
    "attachment.registered": "{name} · registrado. Describa lo que quiere que haga Agent y envíe el mensaje.",
    "attachment.registeredEligibility": "Cargado · se comprobará su idoneidad durante el análisis",
    "attachment.registeredInputs": "Entradas registradas",
    "attachment.registeredUnselected": "{name} · registrado sin seleccionar. Quite las entradas seleccionadas antes de elegir este archivo.",
    "attachment.registering": "Transferencia completa. Esperando el registro…",
    "attachment.registrationFailed": "No se pudo registrar el archivo.",
    "attachment.remove": "Quitar",
    "attachment.removeAttachment": "Quitar adjunto",
    "attachment.removeFile": "Quitar archivo",
    "attachment.removeIndex": "Quitar índice",
    "attachment.removeSelected": "Quitar {name} de las entradas seleccionadas",
    "attachment.reopenReference": "Vuelva a abrir la solicitud de referencia pendiente.",
    "attachment.requestRejected": "Solicitud rechazada",
    "attachment.retry": "Reintentar",
    "attachment.retryUpload": "Reintentar la carga",
    "attachment.roleOfTheNextFile": "Función del siguiente archivo",
    "attachment.scatacSeqBam": "BAM de scATAC-seq",
    "attachment.scatacSeqFastqLibrary": "Biblioteca FASTQ de scATAC-seq",
    "attachment.selectLibraryMembers": "Seleccione los archivos completos de una misma biblioteca declarada. Complete la biblioteca antes de seleccionarla para una solicitud en la conversación.",
    "attachment.serverUploadsDisabled": "Este servidor no tiene configurada la carga de archivos.",
    "attachment.share": "Compartir para futuros análisis del laboratorio",
    "attachment.shared": "Disponible en la biblioteca compartida",
    "attachment.sharedDisabled": "No se ha configurado una biblioteca de referencias compartida.",
    "attachment.sharedEmpty": "Esta sesión aún no tiene referencias reutilizables.",
    "attachment.sharedOpen": "Abra una sesión para ver sus referencias.",
    "attachment.sharedReferenceHelp": "Las referencias cargadas son privadas. Comparta solo las que desee poner a disposición de otras personas del laboratorio para análisis futuros. Los datos experimentales nunca se añaden a la biblioteca compartida.",
    "attachment.sourceSelected": "{files} · selección realizada. Cargue esta fuente antes de enviar la solicitud.",
    "attachment.title": "Adjuntar datos",
    "attachment.tooMany": "Puede adjuntar hasta 16 archivos a un mensaje. Quite un archivo antes de añadir otro.",
    "attachment.transferCompleteRegistering": "Transferencia completa · registrando…",
    "attachment.unavailable": "Este servidor no admite adjuntos.",
    "attachment.unconfirmed": "No se puede confirmar el adjunto. Vuelva a abrir la sesión para reintentarlo o quite el adjunto.",
    "attachment.unknownSubmission": "Estado del envío no disponible. Reintente el mismo envío o vuelva a abrir la sesión.",
    "attachment.unreadable": "No se pudo leer la respuesta de la carga. Vuelva a cargar el mismo archivo para recuperar su registro.",
    "attachment.unspecified": "sin especificar",
    "attachment.upload": "Cargar",
    "attachment.uploadFailed": "Error de carga",
    "attachment.uploadGeneIdentifierMapping": "Cargar correspondencias de identificadores de genes",
    "attachment.uploadGoAnnotations": "Cargar anotaciones GO",
    "attachment.uploadGoOntology": "Cargar una ontología GO",
    "attachment.uploadNewFiles": "Cargar archivos nuevos",
    "attachment.uploadProgress": "Cargando {file} · {percent}%",
    "attachment.uploadReusableGeneAnnotation": "Cargar una anotación génica reutilizable",
    "attachment.uploadReusableGeneRelationships": "Cargar relaciones entre genes reutilizables",
    "attachment.uploadReusableLiftoverChain": "Cargar una cadena liftOver reutilizable",
    "attachment.uploadReusableReferenceFasta": "Cargar un FASTA de referencia reutilizable",
    "attachment.uploadStart": "Cargando {file}…",
    "attachment.uploading": "Cargando",
    "attachment.verifyReference": "Referencia cargada. Verificando el recurso científico seleccionado…",
    "attachment.waitForUploads": "Antes de enviar, espere a que finalicen las cargas o reintente o quite los archivos que hayan fallado.",
    "attachment.waitingToUpload": "En espera de carga",
    "clarification.continue": "Confirmar y continuar",
    "clarification.correct": "Corregir información",
    "clarification.pending": "Se necesita una aclaración",
    "clarification.plotField": "¿Qué campo de observación debe usarse para colorear esta figura?",
    "clarification.plotFieldCount": "{field} ({count} categorías observadas)",
    "clarification.previousReference": "Usado antes como referencia",
    "clarification.provideDetails": "Se necesita más información",
    "clarification.roleFile": "Archivo de {role}",
    "clustering.actualCount": "Número real de grupos",
    "clustering.aswStrategy": "Selección mediante ASW",
    "clustering.binarySearch": "Búsqueda binaria",
    "clustering.candidate": "Candidato conservado",
    "clustering.candidateAccepted": "Se aceptó el candidato conservado",
    "clustering.candidateLabel": "{count} grupos · resolución {resolution}",
    "clustering.conflictQuestion": "¿Qué configuración debe usar el agrupamiento?",
    "clustering.countSource": "Origen del número objetivo",
    "clustering.directCount": "Número nativo directo",
    "clustering.explicitCount": "Usar un número definido",
    "clustering.explicitSettings": "Usar la configuración nativa solicitada",
    "clustering.fixedCount": "Número fijo de grupos",
    "clustering.fixedResolution": "Resolución fija",
    "clustering.lowerResolution": "Límite inferior de resolución",
    "clustering.matchStatus": "Estado de coincidencia",
    "clustering.matched": "Coincidencia exacta",
    "clustering.maxTrials": "Máximo de intentos",
    "clustering.nativeDefaults": "Valores nativos predeterminados",
    "clustering.observedCategories": "Categorías · {count}",
    "clustering.recordedValue": "Valor registrado {value}",
    "clustering.referenceCount": "Contar las categorías de referencia observadas",
    "clustering.referenceField": "Campo de etiquetas de referencia",
    "clustering.referenceQuestion": "¿Qué campo de etiquetas de referencia determina el número objetivo? Los números indican las categorías observadas.",
    "clustering.selectedResolution": "Resolución seleccionada",
    "clustering.strategy": "Estrategia de agrupamiento",
    "clustering.targetCount": "Número objetivo de grupos",
    "clustering.targetStrategy": "Búsqueda por número objetivo de grupos",
    "clustering.trials": "Intentos de búsqueda",
    "clustering.unmatched": "No se encontró una coincidencia exacta",
    "clustering.upperResolution": "Límite superior de resolución",
    "composer.hint": "Describa un análisis, pregunte por un resultado o responda a la pregunta de Agent…",
    "composer.keyboardHelp": "Intro para enviar · Mayús+Intro para un salto de línea",
    "composer.resizeHeight": "Ajustar la altura del campo del mensaje",
    "conversation.acceptedContinuation": "Resultado de la continuación aceptado. Los avisos de interrupción anteriores corresponden a intentos previos.",
    "conversation.attachAFile": "Adjuntar un archivo",
    "conversation.attachedToThisRequest": "Adjunto a esta solicitud",
    "conversation.awaitingInputSelection": "En espera de la selección de entradas",
    "conversation.checkpoint": "Revisión base registrada: {revision} · Generación: {generation}",
    "conversation.chooseATissueScope": "Elegir ámbito de tejidos",
    "conversation.chooseFile": "Elegir archivo",
    "conversation.continueFromThisResult": "Continuar desde este resultado",
    "conversation.emptyHistory": "Todavía no hay turnos.",
    "conversation.exactCitations": "Citas exactas",
    "conversation.explanation": "Explicación",
    "conversation.missingTargets": "No se guardaron los detalles de las referencias al resultado de este turno.",
    "conversation.modelProfile": "La identidad del modelo corresponde al perfil registrado en el turno.",
    "conversation.no": "No",
    "conversation.noneSpecified": "Sin especificar",
    "conversation.notUsedByThisRequest": "Esta solicitud no lo utiliza",
    "conversation.openingWorkspace": "Abriendo el espacio de trabajo…",
    "conversation.output": "Salida",
    "conversation.readyToRun": "El análisis está preparado. Inícielo cuando quiera continuar.",
    "conversation.recoverSavedProgress": "Recuperar el progreso guardado",
    "conversation.recoveringSavedProgress": "Recuperando el progreso guardado…",
    "conversation.refreshAnalysisInputs": "Actualizar entradas disponibles",
    "conversation.researcher": "Usted",
    "conversation.resultReference": "Referencia al resultado",
    "conversation.resumeAnalysis": "Reanudar el análisis",
    "conversation.revision": "Revisión",
    "conversation.runPreparedAnalysis": "Ejecutar el análisis preparado",
    "conversation.savedResponse": "Respuesta guardada",
    "conversation.selectedForAnalysis": "Seleccionado para el análisis",
    "conversation.startWithYourDataOrAQuestion": "Empiece con sus datos o con una pregunta.",
    "conversation.subject": "Asunto",
    "conversation.title": "Conversación",
    "conversation.turn": "Turno",
    "conversation.turnDetails": "Detalles del turno",
    "conversation.turnHistory": "Historial de turnos",
    "conversation.unusedAttachments": "Algunos adjuntos no se utilizaron en esta solicitud",
    "conversation.useThisFile": "Usar este archivo",
    "conversation.useUploadedFiles": "Usar archivos cargados",
    "conversation.usedInTheAcceptedAnalysis": "Utilizado en el análisis aceptado",
    "conversation.viewResultDetails": "Ver detalles del resultado",
    "conversation.welcomeHelp": "Adjunte archivos o describa qué quiere averiguar.",
    "conversation.yes": "Sí",
    "downloadError.compact": "Si la exportación integrada no está disponible, puede seguir utilizando los resultados compactos.",
    "downloadError.heading": "No se pudo preparar la descarga",
    "downloadError.retry": "Vuelva a la pestaña del análisis y reintente la descarga. Los resultados científicos aceptados siguen disponibles.",
    "downloadError.title": "Descarga científica",
    "downloads.png": "Descargar PNG original",
    "editor.advancedParameters": "Parámetros avanzados",
    "editor.annotationMethod": "Método de anotación",
    "editor.applyAndContinue": "Aplicar y continuar",
    "editor.boolean": "Booleano",
    "editor.cellTypeAnnotation": "Anotación de tipos celulares",
    "editor.choice": "Opción",
    "editor.chooseFunction": "Elegir la función para este valor",
    "editor.chooseTrueOrFalse": "Elija verdadero o falso.",
    "editor.cluster": "Clúster",
    "editor.enterAJsonArray": "Introduce una matriz JSON.",
    "editor.enterAJsonObject": "Introduzca un objeto JSON.",
    "editor.enterAValueOfAtLeastMinimum": "Introduzca un valor mayor o igual que {minimum}.",
    "editor.enterCommaSeparatedNumbers": "Introduzca números separados por comas.",
    "editor.functionRequested": "Función nativa solicitada",
    "editor.functionRequired": "Elija la función nativa solicitada para este parámetro.",
    "editor.geneActivityFunction": "Función de actividad génica",
    "editor.geneActivityUseX": "use_x de actividad génica",
    "editor.jsonArray": "Matriz JSON",
    "editor.jsonObject": "Objeto JSON",
    "editor.keepRecorded": "Introduzca {name} o conserve el valor registrado.",
    "editor.markerReference": "Referencia de marcadores",
    "editor.maximumAnnotationDepth": "Profundidad máxima de anotación",
    "editor.noChanges": "Cambie al menos un parámetro antes de ejecutar.",
    "editor.noParams": "Este paso no tiene parámetros ajustables.",
    "editor.number": "Número",
    "editor.numberList": "Lista de números",
    "editor.numberOrText": "Número o texto",
    "editor.parameterNameRequiresANumber": "El parámetro {name} requiere un número.",
    "editor.parameterNameRequiresAWholeNumber": "El parámetro {name} requiere un número entero.",
    "editor.pendingValue": "Indique el valor solicitado para continuar con la solicitud pendiente.",
    "editor.population": "Población",
    "editor.preserveOmission": " · Valor sin registrar. Deje el campo vacío para mantener la omisión.",
    "editor.previousValue": " · Valor anterior registrado: {value}",
    "editor.readOnly": "Solo lectura",
    "editor.recordedDefault": " · Valor nativo o predeterminado al omitirlo: {value}",
    "editor.recordedExecutionDetails": "Detalles de ejecución registrados",
    "editor.recordedSettings": "Ajustes registrados",
    "editor.resolveQuestion": " · Introduzca un valor para resolver esta pregunta.",
    "editor.run": "Ejecutar con los cambios",
    "editor.selectAll": "Seleccionar todo",
    "editor.selectedAnalysis": "Análisis seleccionado: {selected} · Solo se envían los cambios. Los pasos sin cambios se reutilizan cuando es posible.",
    "editor.set": "Establecer {name}",
    "editor.setNull": "Establecer {name} en null explícitamente",
    "editor.sharedPreparation": "Preparación compartida",
    "editor.staleDialog": "La conversación ha cambiado. Vuelva a abrir el diálogo de parámetros del resultado deseado.",
    "editor.supplyRequestedParameter": "Indicar el parámetro solicitado",
    "editor.text": "Texto",
    "editor.textList": "Lista de textos",
    "editor.tissueContext": "Contexto tisular",
    "editor.title": "Ajustar parámetros",
    "editor.valueType": "Tipo de valor de {argument} en {step}",
    "editor.youCanSupplyThisValueInYourReply": "Puede indicar este valor en su respuesta.",
    "error.applicationFailed": "La aplicación no pudo completar este turno.",
    "error.attachmentsDisabled": "No se han configurado los adjuntos científicos.",
    "error.bamLibraryContextRequired": "Seleccione un contexto de biblioteca paired-ATAC aprobado con declaraciones corrected-CB establecidas para este archivo BAM concreto.",
    "error.bamProfileRequired": "Seleccione el perfil de origen BAM de paired-ATAC validado antes de preparar los fragmentos.",
    "error.bamReferenceRequired": "Seleccione un paquete de referencia aprobado de humano/hg38 o ratón/mm10 compatible con este BAM.",
    "error.bamResourceAmbiguous": "Hay más de un contexto BAM predeterminado configurado. Seleccione explícitamente el contexto validado antes de preparar los fragmentos.",
    "error.bamSourceMismatch": "El plan no utiliza el BAM registrado seleccionado y su contexto validado.",
    "error.bamSourceRequired": "Cargue y seleccione una fuente BAM antes de usar este contexto validado.",
    "error.binaryStream": "Envíe el archivo como flujo binario.",
    "error.changedSession": "La sesión ha cambiado. Vuelva a abrirla antes de enviar otro turno.",
    "error.downloadBusy": "La capacidad de descarga está ocupada. Espere a que finalice una descarga y vuelva a intentarlo.",
    "error.epizooResourceConsumptionMismatch": "El plan no utiliza el recurso EpiZoo seleccionado y sus declaraciones.",
    "error.epizooResourceRequired": "Seleccione el modelo de destino EpiZoo aceptado para la inferencia.",
    "error.fastqCollectionIncomplete": "Faltan funciones de lectura obligatorias en la biblioteca FASTQ.",
    "error.fastqCollectionInvalid": "Las declaraciones de la biblioteca FASTQ son incompatibles entre sí o usan una disposición o función no admitida.",
    "error.fastqCollectionRequired": "Complete y seleccione la biblioteca FASTQ antes de solicitar una operación científica sobre sus archivos.",
    "error.fastqLibraryContextRequired": "Seleccione un contexto de biblioteca aprobado que vincule estas fuentes FASTQ exactas, la política de códigos de barras, el espacio de nombres y la lista de permitidos correspondiente.",
    "error.fastqReferenceRequired": "Seleccione un paquete de referencia aprobado de humano/hg38 o ratón/mm10 compatible con esta biblioteca FASTQ.",
    "error.fastqResourceAmbiguous": "Hay más de un contexto FASTQ predeterminado configurado. Seleccione explícitamente el contexto validado antes de preparar los fragmentos.",
    "error.fastqSourceMismatch": "El plan no utiliza la biblioteca FASTQ registrada seleccionada y su contexto validado.",
    "error.fastqSourceRequired": "Cargue y complete una biblioteca FASTQ antes de usar este contexto validado.",
    "error.fileLimit": "El archivo científico aceptado supera el límite de descarga configurado.",
    "error.fileUnavailable": "El archivo científico aceptado no está disponible o no cumple los requisitos de descarga.",
    "error.fragmentsNamespaceRequired": "Declare el espacio de nombres de procesamiento de esta fuente de fragmentos.",
    "error.fragmentsProfileRequired": "Declare el perfil de origen de fragmentos externos compatible.",
    "error.fragmentsReferenceRequired": "Seleccione un paquete de referencia aprobado para la especie y el ensamblaje declarados.",
    "error.fragmentsResourceAmbiguous": "Hay varios valores predeterminados de fragmentos configurados. Seleccione explícitamente la referencia y las declaraciones de origen.",
    "error.fragmentsResourceRequired": "Seleccione declaraciones aprobadas de referencia y origen para los fragmentos o pida al administrador que las configure.",
    "error.fragmentsSourceMismatch": "El plan no utiliza la fuente de fragmentos registrada seleccionada y sus declaraciones.",
    "error.fragmentsSourceRequired": "Cargue y seleccione una fuente de fragmentos externos antes de usar estas declaraciones.",
    "error.genericRequest": "Agent no pudo completar esta solicitud.",
    "error.h5adSourceMismatch": "El plan no utiliza el H5AD registrado seleccionado.",
    "error.h5adSpeciesRequired": "Declare la especie del conjunto de datos para la inferencia con el modelo de destino.",
    "error.httpOperation": "La operación HTTP solicitada no está disponible.",
    "error.incompleteIndex": "La transferencia del índice asociado está incompleta.",
    "error.intentBinding": "No se pudo asociar la solicitud interpretada a los datos o resultados ofrecidos. No se inició ningún análisis nuevo.",
    "error.interruptedRecovery": "La interacción se detuvo antes de guardar la respuesta. Envíe un mensaje nuevo para continuar. La ejecución científica no se ha reanudado.",
    "error.invalidHttp": "La solicitud HTTP no es válida.",
    "error.invalidInput": "La solicitud interactiva no es válida.",
    "error.invalidSession": "La sesión no está disponible o no es válida.",
    "error.localResourceAccessInvalid": "La fuente local no está disponible o queda fuera de la política de fuentes aprobada.",
    "error.localResourceBindingInvalid": "La vinculación de la entrada registrada o sus declaraciones científicas explícitas no son válidas.",
    "error.localResourceConflict": "Esta identidad de registro ya pertenece a otro registro de origen.",
    "error.localResourceConsumptionMismatch": "El plan no utiliza las vinculaciones exactas de los recursos científicos seleccionados.",
    "error.localResourceDeclarationRequired": "Faltan declaraciones científicas explícitas obligatorias para la entrada.",
    "error.localResourceDiscoveryLimit": "La lista de recursos registrados supera el límite admitido.",
    "error.localResourceIntegrityInvalid": "Los bytes de la fuente local ya no coinciden con los registrados.",
    "error.localResourceOperationUnsupported": "La vinculación de recursos locales no admite esta operación.",
    "error.localResourceRecordInvalid": "El registro del recurso local está incompleto, dañado o no es válido.",
    "error.localResourceTypeUnsupported": "El tipo de entrada local declarado no es compatible.",
    "error.localResourceUnavailable": "El recurso local registrado no está disponible.",
    "error.matrixLimit": "La matriz aceptada supera el límite de descarga configurado.",
    "error.matrixUnavailable": "La matriz aceptada no está disponible o no cumple los requisitos de descarga.",
    "error.missingArtifact": "El artefacto de presentación aceptado no está disponible.",
    "error.missingPresentation": "No hay una copia guardada de la respuesta mostrada en este turno histórico.",
    "error.missingReference": "El turno, la revisión o la referencia solicitados no están disponibles.",
    "error.missingScientificFile": "El archivo científico aceptado no está disponible.",
    "error.missingSession": "Esta conversación ya no existe en este servidor.",
    "error.modelLimit": "El punto de control del modelo aceptado supera la capacidad de descarga configurada.",
    "error.modelUnavailable": "El perfil de modelo solicitado no se ofrece o no está disponible.",
    "error.multiInputRoleInvalid": "Las entradas seleccionadas necesitan funciones científicas distintas y compatibles.",
    "error.multiInputSourceMismatch": "El plan no utiliza las entradas exactas seleccionadas con las funciones científicas declaradas.",
    "error.nativeExecutionBusy": "La plaza de ejecución nativa configurada está ocupada. No se inició otra tarea. Pida al operador que compruebe la disponibilidad.",
    "error.nativeExecutionFailed": "La tarea nativa aislada falló. Se conservaron los diagnósticos del operador. No hubo una conclusión científica ni un reintento automático.",
    "error.nativeExecutionTimeout": "La tarea nativa superó el tiempo de ejecución configurado. Se detuvo su árbol de procesos y no hubo un reintento automático.",
    "error.nativeExecutionUnavailable": "El motor de ejecución nativo configurado no está disponible o no pudo confirmar la limpieza. Pida al operador que consulte el diagnóstico. No hubo un reintento automático.",
    "error.nativeMemoryExhausted": "La tarea nativa agotó la memoria configurada. No se aceptó un resultado científico ni se reintentó la tarea o se redujeron los datos automáticamente.",
    "error.nativeScientificRuntime": "El entorno científico aislado no está disponible o es incompatible. Pida al operador que lo repare antes de volver a intentarlo.",
    "error.nativeScientificRuntimeNamed": "El entorno científico aislado {runtime} no está disponible o es incompatible. Pida al operador que lo repare antes de volver a intentarlo.",
    "error.planningInterrupted": "La planificación se interrumpió antes de guardar un plan que pudiera reanudarse.",
    "error.pngType": "El artefacto no es una figura PNG compatible.",
    "error.processing": "Este turno ya se está procesando.",
    "error.processingInterrupted": "El procesamiento se detuvo antes de guardar la respuesta. Se conservan los resultados científicos existentes. Reabrir o reintentar no repite la ejecución.",
    "error.referenceQualification": "La referencia no superó la validación. Revise el FASTA, el FAI opcional y los cóntigs y coordenadas exactos de las características.",
    "error.requestFailed": "La aplicación no pudo completar esta solicitud.",
    "error.requestSize": "La solicitud es demasiado grande.",
    "error.runCancelled": "La ejecución se canceló en un punto de control.",
    "error.sameOrigin": "Use la aplicación Agent del mismo origen.",
    "error.savedEvidence": "La evidencia guardada que requiere esta respuesta no está disponible o no es válida.",
    "error.scientificArgumentsInvalid": "Los argumentos de la herramienta científica no son válidos.",
    "error.sendJson": "Envíe una solicitud JSON válida.",
    "error.stepCancelled": "La ejecución se canceló antes de que comenzara este paso.",
    "error.turnConflict": "Este identificador de turno ya pertenece a otro envío.",
    "error.unreachable": "No se pudo contactar con Agent. Se conserva el ID del turno enviado para consultar su estado o reintentar el mismo envío.",
    "error.unreadable": "Agent devolvió una respuesta ilegible.",
    "error.uploadBusy": "La capacidad de carga está ocupada. Reintente la carga del mismo adjunto.",
    "error.uploadConflict": "Esta identidad de carga ya pertenece a un archivo con otros bytes o metadatos.",
    "error.uploadInterrupted": "La transferencia del archivo no se completó. Vuelva a cargar el mismo adjunto.",
    "error.uploadRequest": "La solicitud de carga no es válida.",
    "error.uploadRequestInvalid": "Envíe un solo archivo con una identidad de carga y un nombre de archivo válidos.",
    "error.uploadStorageExhausted": "El almacenamiento de cargas está lleno o ha alcanzado su cuota de disco. Pida al administrador que libere espacio y vuelva a cargar el mismo adjunto.",
    "error.uploadStorageInvalid": "La ubicación controlada de carga no está disponible o no es segura.",
    "error.uploadStorageLimit": "La ubicación controlada de carga ha alcanzado su límite de archivos.",
    "error.uploadTooLarge": "El adjunto supera el límite de tamaño de carga configurado.",
    "error.uploadTooLargeDetailed": "Límite de carga configurado por archivo (bytes): {max_bytes}. Pida al administrador que revise upload_max_bytes para esta entrada.",
    "error.workersBusy": "Todos los procesos locales que atienden los turnos están ocupados. Reintente este envío en breve.",
    "evidence.authorityScope": "Ámbito de autoridad",
    "evidence.availability": "Disponibilidad: {status}\nÁmbito: {scope} · Generación: {generation}",
    "evidence.backgroundHits": "Aciertos en el fondo (K)",
    "evidence.backgroundSize": "Fondo (N)",
    "evidence.checks": "Comprobaciones de verificación aceptadas",
    "evidence.chooseField": "Elija un campo aceptado y seleccione «Mostrar evidencia» para leer su valor exacto.",
    "evidence.contract": "Contrato del resultado",
    "evidence.coverage": "Cobertura",
    "evidence.dependency": "Dependencia del paso: {step}",
    "evidence.derivation": "Fuentes de lectura descriptiva y cobertura",
    "evidence.digest": "SHA de la evidencia",
    "evidence.displayFailure": "Se recibió la evidencia aceptada, pero el navegador no pudo mostrarla. Recargue la página para volver a intentarlo.",
    "evidence.downloadReport": "Descargar el informe de evidencia",
    "evidence.facts": "Hechos aceptados dentro del alcance",
    "evidence.limitations": "Limitaciones",
    "evidence.lineage": "Linaje aceptado",
    "evidence.missingAuthority": "Este resultado aceptado no tiene respaldo científico disponible para su reutilización.",
    "evidence.missingValue": "Sin valor aceptado",
    "evidence.noSections": "Para esta salida no se ofrece una sección de evidencia detallada revisada.",
    "evidence.noValue": "No hay ningún valor aceptado disponible.",
    "evidence.notRecorded": "Sin registrar",
    "evidence.omitted": "Omitido",
    "evidence.operation": "Operación aceptada: {operation}.",
    "evidence.output": "Salida de origen",
    "evidence.partialCoverage": "Cobertura parcial. Los registros omitidos no demuestran ausencia.",
    "evidence.priorInput": "Entrada aceptada anteriormente utilizada: {argument}. Esta vinculación identifica una entrada histórica reutilizada.",
    "evidence.reading": "Leyendo la evidencia aceptada…",
    "evidence.recordedNull": "null registrado",
    "evidence.recovery": "Contrato de recuperación",
    "evidence.renderFailure": "No se pudo mostrar la evidencia aceptada.",
    "evidence.reportHelp": "Descargue el registro completo con los hechos aceptados, sus fuentes y limitaciones.",
    "evidence.reportTitle": "Evidencia y procedencia",
    "evidence.run": "Ejecución de origen",
    "evidence.runSha": "SHA del resultado de la ejecución",
    "evidence.show": "Mostrar evidencia",
    "evidence.step": "Paso de origen",
    "evidence.stepSha": "SHA del paso aceptado",
    "evidence.targetHits": "Aciertos en el grupo objetivo (O)",
    "evidence.targetSize": "Grupo objetivo (n)",
    "evidence.tool": "Herramienta",
    "evidence.unavailable": "No disponible",
    "evidence.unsupported": "No compatible",
    "evidence.verification": "Verificación y procedencia",
    "figure.ambiguousMarkers": " Nombres seleccionados repetidos que se omitieron: {count}. Las posiciones en la clasificación nativa no identifican de forma unívoca la columna de la característica. Consulte la evidencia completa de los marcadores.",
    "figure.analysisFigure": "Figura del análisis",
    "figure.annotationLevel": "Nivel de anotación",
    "figure.annotationUmapCaption": "UMAP aceptado coloreado según anotaciones jerárquicas, con trazabilidad exacta hasta la fuente original y el orden celular. Las etiquetas finales pueden ser heredadas. annotation_status conserva la evidencia de la ronda actual. El gris indica células sin asignar. Se reutilizaron las coordenadas.",
    "figure.attributionCaption": "Contribuciones con signo de los nucleótidos en un eje común para los grupos celulares seleccionados. Las franjas grises indican bases sin codificar.",
    "figure.categoricalCaption": "Coordenadas UMAP aceptadas, coloreadas según el campo categórico registrado. Las etiquetas proporcionadas o predichas no constituyen una validación independiente.",
    "figure.clusterUmapCaption": "UMAP coloreado según los grupos aceptados del agrupamiento nativo. La separación es descriptiva y no valida de forma independiente la identidad celular.",
    "figure.clusteringCaption": "Concordancia del agrupamiento con las etiquetas de referencia registradas. La interpretación depende de la procedencia e independencia de la referencia.",
    "figure.clusteringMetrics": "Concordancia del agrupamiento",
    "figure.compositionCaption": "Las etiquetas finales de cell_type_final pueden heredarse de un ancestro. El campo annotation_status de la ronda actual conserva la evidencia ambigua o sin resolver. Las etiquetas heredadas no son asignaciones independientes de subtipo de alta confianza. Los identificadores de rama distinguen poblaciones computacionales y no demuestran su identidad biológica.",
    "figure.coordinateCaption": "Coordenadas UMAP aceptadas. Este gráfico de coordenadas no implica una asignación de clúster ni de tipo celular.",
    "figure.figures": "Figuras",
    "figure.finalAnnotation": "Anotación final",
    "figure.genericCaption": "Figura publicada. Consulte los detalles de origen a continuación.",
    "figure.hierarchyCaption": "Relaciones entre ramas aceptadas y motivos efectivos de finalización. Las subdivisiones computacionales no son tipos celulares validados independientemente.",
    "figure.historicalCaption": "PNG histórico aceptado. No hay metadatos sobre el contenido de la figura que permitan asociarla al campo seleccionado.",
    "figure.inspect": "Abrir PNG a tamaño completo",
    "figure.inspectAction": "Inspeccionar",
    "figure.markerDotCaption": "Actividad génica aceptada: el color indica log1p(actividad génica media) y el tamaño, la fracción con actividad > 0. Se muestran marcadores nativos positivos representativos. La actividad se deriva de la accesibilidad y no mide la expresión de RNA ni constituye una validación independiente.",
    "figure.markerHeatmapCaption": "El color indica log1p(media de la actividad génica aceptada). Se muestran marcadores nativos positivos representativos. La actividad se deriva de la accesibilidad y no mide la expresión de RNA. El gráfico identifica los grupos y genes incluidos.",
    "figure.markerUmapCaption": "El color indica log1p(actividad génica), sin normalización adicional. Todas las células comparten el mismo UMAP aceptado. La actividad derivada de la accesibilidad no mide la expresión de RNA. Los marcadores nativos permiten examinar anotaciones candidatas y heterogeneidad intraclúster, pero son evidencia dependiente y no validan de forma independiente la interpretación biológica.",
    "figure.missingUmap": "No había ningún UMAP aceptado compatible para esta publicación.",
    "figure.motifWindowCaption": "El sombreado indica ventanas candidatas. Las barras inferiores señalan el segmento alineado de la primera coincidencia de Tomtom notificada. El informe contiene todas las coincidencias.",
    "figure.previewUnavailable": "Vista previa no disponible. Descargue el PNG guardado para examinar la figura. No se ha vuelto a ejecutar el análisis.",
    "figure.qcCaption": "Mediciones nativas de control de calidad guardadas y poblaciones de origen registradas. Los valores ausentes se indican explícitamente. Los perfiles no se recalculan tras el filtrado. Los umbrales describen el resultado del filtrado seleccionado.",
    "figure.reusedCoordinates": "Coordenadas UMAP aceptadas de {coordinateSource}. Categorías: {field}, de {labelSource}. Para representar esta figura no se ajustó ningún UMAP. Las fuentes exactas se conservan en el informe técnico.",
    "figure.technicalReport": "Informe técnico",
    "guidance.candidateIdentity": "{capability} · Candidato {candidate} · Turno de origen {turn}",
    "guidance.details": "Detalles",
    "guidance.evidenceHandles": "Identificadores de evidencia",
    "guidance.explicitInputs": "Entradas explícitas",
    "guidance.guidanceScope": "Ámbito de las sugerencias",
    "guidance.historical": "Revisión registrada: {id}",
    "guidance.missingReadiness": "No se guardaron metadatos de disponibilidad para este candidato histórico.",
    "guidance.missingRevision": "En esta vista histórica no se guardaron los metadatos de la revisión registrada.",
    "guidance.option": "Opción",
    "guidance.planNotes": "Descripción del plan",
    "guidance.planPreparation": "Descripción del plan y requisitos",
    "guidance.readiness": "Estado de preparación",
    "guidance.registered": "Registrado",
    "guidance.requestScope": "Ámbito de la solicitud",
    "guidance.requiredParameters": "Parámetros obligatorios",
    "guidance.requiredPorts": "Puertos obligatorios",
    "guidance.requirements": "Requisitos del análisis",
    "guidance.start": "Iniciar este análisis",
    "guidance.title": "Análisis sugeridos",
    "native.acceptedResult": "Resultado aceptado",
    "native.argumentAcceptedResult": "Resultado aceptado para {name}",
    "native.argumentBoolean": "Valor booleano de {name}",
    "native.argumentChoice": "Opción de {name}",
    "native.argumentColumn": "Columna de {name}",
    "native.argumentInputType": "Tipo de entrada de {name}",
    "native.argumentMatrixOrientation": "Orientación de la matriz de {name}",
    "native.argumentSource": "Fuente de {name}",
    "native.argumentSparseFormat": "Formato disperso de {name}",
    "native.argumentTableFormat": "Formato de tabla de {name}",
    "native.argumentUpload": "Carga de {name}",
    "native.argumentValue": "Valor de {name}",
    "native.awaitingAcceptance": "Pendiente de aceptación",
    "native.callDetails": "Detalles de la llamada",
    "native.callDetailsUnavailable": "Detalles de la llamada no disponibles.",
    "native.callId": "ID de llamada",
    "native.cellsFeatures": "Células × características",
    "native.chooseAFunction": "Elija una función…",
    "native.chooseAPackage": "Elija un paquete…",
    "native.chooseAnAcceptedOutput": "Elija una salida aceptada…",
    "native.chooseAnUploadedFile": "Elija un archivo cargado…",
    "native.chooseFile": "Elegir un archivo para {name}",
    "native.classes": "Clases",
    "native.completed": "Completado",
    "native.completedWithoutADataResult": "Completado sin un resultado de datos.",
    "native.configuration": "Configuración",
    "native.constructor": "Opciones del constructor GOEnrichmentStudyNS",
    "native.constructorHint": "JSON opcional del constructor (namespaces, propagate_counts, alpha, methods)",
    "native.csvCommaSeparated": "CSV (separado por comas)",
    "native.csvTsvColumnList": "Columna CSV / TSV → lista",
    "native.csvTsvDataframe": "CSV / TSV → DataFrame",
    "native.csvTsvMatrix": "CSV / TSV → matriz",
    "native.datasetDimensions": "Valores predeterminados de CellDataset · human_num_ccres={human}, mouse_num_ccres={mouse}. Los valores editables usan las dimensiones del modelo preentrenado.",
    "native.default": "Predeterminado",
    "native.disabledByNativeOptions": "Desactivado por las opciones nativas",
    "native.documentation": "Documentación nativa",
    "native.downloadUnavailable": "Descarga no disponible.",
    "native.downloads": "Descargas",
    "native.empty": "Aún no hay llamadas guardadas",
    "native.emptyCollection": "Colección vacía.",
    "native.emptyHelp": "Aquí aparecerán los valores devueltos, las entradas modificadas y los archivos.",
    "native.emptyString": "Proporcionado · cadena vacía",
    "native.epizooTrainer": "Entrenador de EpiZoo",
    "native.exactColumnName": "Nombre exacto de la columna",
    "native.executionDiagnostic": "Ejecución nativa: {execution}. {diagnostic}",
    "native.explicitNull": "Proporcionado · null explícito",
    "native.featuresCellsTranspose": "Características × células (transponer)",
    "native.figurePreviewOnly": "La imagen guardada conserva la figura. Los objetos Figure y Axes de Python no se pueden restaurar.",
    "native.finalizing": "Finalizando",
    "native.finishSavedResult": "Finalizar el resultado guardado",
    "native.function": "Función",
    "native.functionCall": "Llamada a función",
    "native.goAnnotation": "Anotación GO",
    "native.goOntology": "Ontología GO",
    "native.h5adAnndata": "H5AD → AnnData",
    "native.h5adRMatrix": "H5AD → matriz de R",
    "native.handle": "Identificador",
    "native.heading": "Salidas guardadas",
    "native.incompleteNativeComponents": "Componentes nativos incompletos",
    "native.index": "Índice",
    "native.indexedReferenceGenome": "Genoma de referencia indexado",
    "native.inputs": "Entradas",
    "native.integerRange": "{name}: introduzca un entero que este navegador pueda representar con exactitud",
    "native.jsonValueListOrObject": "Valor, lista u objeto JSON",
    "native.latest": "Más reciente",
    "native.length": "Longitud",
    "native.libraryCheckpointStateDictionary": "Diccionario de estado del punto de control de la biblioteca",
    "native.libraryGoStudy": "GOEnrichmentStudyNS a partir de referencias de la biblioteca",
    "native.loading": "Cargando…",
    "native.managedOutputFilename": "Nombre del archivo de salida administrado",
    "native.member": "Miembro",
    "native.model": "Modelo preentrenado",
    "native.modelFromLibrary": "Modelo de la biblioteca",
    "native.modelOptions": "Opciones de construcción del modelo. Seleccione EpiAgent_MSE o EpiZooDI para la reconstrucción continua.",
    "native.modifiedArgument": "{name} tras la modificación",
    "native.modifiedInput": "Entrada modificada",
    "native.names": "Nombres",
    "native.nativeDataloader": "DataLoader nativo",
    "native.nativeDefault": "Valor nativo predeterminado",
    "native.nativeFileInput": "Entrada de archivo nativa",
    "native.nativeWorkspaceView": "Vista del espacio de trabajo nativo",
    "native.newWorkspace": "Nuevo espacio de trabajo",
    "native.noFunctionMetadataAvailable": "No hay metadatos de la función disponibles.",
    "native.noFunctionsAvailable": "No hay funciones disponibles.",
    "native.noInstalledPackagesAvailable": "No hay paquetes instalados disponibles.",
    "native.noSignature": "No se puede inspeccionar la firma de la función instalada.",
    "native.nullOption": "null explícito",
    "native.number": "Introduzca un número finito.",
    "native.numericArray": "Matriz numérica",
    "native.numpyArrayFile": "Archivo de matriz NumPy",
    "native.omitted": "Omitido",
    "native.package": "Paquete",
    "native.parameterValue": "Valor del parámetro",
    "native.parameters": "Parámetros",
    "native.partialScientificResult": "Resultado científico parcial",
    "native.pinnedDnabert2Tokenizer": "Tokenizador DNABERT2 de versión fijada",
    "native.pinnedSeamConfiguration": "Configuración de SEAM fijada",
    "native.populationGeneIdsAsAJsonList": "Identificadores de genes de la población como lista JSON",
    "native.populationIds": "Identificadores de genes de la población",
    "native.previewRows": "Filas de vista previa",
    "native.previewUnavailable": "Vista previa no disponible.",
    "native.producedFiles": "Archivos generados",
    "native.rType": "Tipo de R",
    "native.rdsRestoration": "El entorno instalado de R verificó el guardado y la lectura con saveRDS/readRDS. No se probó la portabilidad.",
    "native.readingFunctionMetadata": "Leyendo metadatos de la función…",
    "native.readingInstalledFunctions": "Leyendo las funciones instaladas…",
    "native.readingInstalledPackages": "Leyendo los paquetes instalados…",
    "native.recordedArguments": "Argumentos registrados",
    "native.recovering": "Recuperando…",
    "native.reference": "Genoma de referencia",
    "native.required": "Obligatorio",
    "native.returnValue": "Valor devuelto",
    "native.run": "Ejecutar función",
    "native.runIdentity": "Ejecución",
    "native.savedCalls": "Llamadas guardadas",
    "native.seamCheckpointFromLibrary": "Punto de control SEAM de la biblioteca",
    "native.selectGenome": "Elegir el genoma de referencia indexado",
    "native.selectGoAnnotation": "Seleccionar anotación GO",
    "native.selectGoOntology": "Seleccionar ontología GO",
    "native.selectReferenceGenome": "Seleccionar genoma de referencia…",
    "native.session": "Sesión",
    "native.slots": "Ranuras",
    "native.sourceBytes": "Bytes de origen",
    "native.sourceMime": "MIME de origen",
    "native.sourceSha256": "SHA-256 de origen",
    "native.sparseMatrix": "Matriz dispersa",
    "native.submitted": "Enviado",
    "native.submittingFunction": "Enviando la función…",
    "native.supplied": "Proporcionado",
    "native.tsvTabSeparated": "TSV (separado por tabulaciones)",
    "native.uploadedCheckpointStateDictionary": "Diccionario de estado del punto de control cargado",
    "native.uploading": "Cargando archivo…",
    "native.validated": "Validado",
    "native.value": "Valor",
    "parameterHelp.clusterCount": "Número de grupos que se pasa a la función nativa.",
    "parameterHelp.components": "Número de componentes principales para construir el grafo de vecinos.",
    "parameterHelp.countingStrategy": "Elige si se cuentan fragmentos, inserciones o inserciones pareadas.",
    "parameterHelp.directedGraph": "Trata las aristas del grafo como dirigidas.",
    "parameterHelp.distanceMetric": "Métrica de distancia usada para comparar células.",
    "parameterHelp.edgeWeights": "Usa los pesos de las aristas del grafo para el agrupamiento.",
    "parameterHelp.hardNeighborCutoff": "Limita cada célula al número solicitado de vecinos más cercanos.",
    "parameterHelp.iterations": "Número de iteraciones que se pasa a la función nativa.",
    "parameterHelp.metricOptions": "Opciones propias de la métrica de distancia seleccionada.",
    "parameterHelp.neighbors": "Número de vecinos más cercanos que se consideran para cada célula.",
    "parameterHelp.neighborsKey": "Clave del grafo de vecinos guardado que se va a usar.",
    "parameterHelp.neighborsMethod": "Método para convertir las distancias entre vecinos en conexiones del grafo.",
    "parameterHelp.pairwiseKey": "Clave de la matriz de adyacencia por pares en {slot}.",
    "parameterHelp.randomSeed": "Semilla para reproducir las decisiones aleatorias.",
    "parameterHelp.representation": "Usa la clave exacta de la representación en los datos de entrada.",
    "parameterHelp.resolution": "La resolución controla el nivel de detalle de la partición del grafo.",
    "parameterHelp.restrictGroups": "Limita el agrupamiento a las categorías seleccionadas de un campo de observación.",
    "parameterHelp.resultKey": "Clave de datos con la que esta función guarda su resultado.",
    "parameterHelp.returnCopy": "Solicita una copia a la función nativa.",
    "preparation.addPopulation": "Añada cada población a la lista pendiente y después finalice la selección.",
    "preparation.additionalMatrix": "matriz adicional de entrenamiento",
    "preparation.allCategories": "Todas las categorías",
    "preparation.analyzeIndependently": "Analizar por separado",
    "preparation.anatomy": "Descripción anatómica actual: {anatomy}.",
    "preparation.anchorSpeciesGeneAnnotation": "anotación génica de la especie de anclaje",
    "preparation.annotationSource": "Proporcione e identifique el conjunto original de datos de recuento que desea anotar.",
    "preparation.associationScopes": "Proporcione las coordenadas genómicas asociadas a rasgos para {scopes}.",
    "preparation.backgroundGeneIdentifierColumn": "columna de identificadores de genes del fondo",
    "preparation.barcodeExtraction": "extracción de códigos de barras",
    "preparation.barcodeRegex": "expresión regular del código de barras",
    "preparation.barcodeRegexChoice": "Extraer códigos de barras mediante una expresión regular",
    "preparation.barcodeTag": "etiqueta del código de barras",
    "preparation.barcodeTagChoice": "Extraer códigos de barras de una etiqueta BAM",
    "preparation.barcodesFromMultipleSamples": "Códigos de barras de varias muestras",
    "preparation.basisForTheEffectiveGenomeSize": "criterio para el tamaño efectivo del genoma",
    "preparation.binaryAccessibility": "Accesibilidad binaria (0 o 1)",
    "preparation.ccreGroups": "Seleccione una o más opciones de {label}. Cada opción indica el número de tokens cCRE compartidos y específicos de especie.",
    "preparation.cellGroupingField": "campo de agrupación celular",
    "preparation.cellSelectionHistory": "historial de selección celular",
    "preparation.cellsAlreadySelectedByTheStudy": "Células ya seleccionadas por el estudio",
    "preparation.chooseOperand": "¿Qué opción de «{label}» debe usarse en este análisis?",
    "preparation.chooseOperandForTask": "¿Qué campo de tipo «{label}» se debe usar para «{purpose}»?",
    "preparation.chooseStep": "¿En qué paso del análisis debe aplicarse el ajuste «{label}»?",
    "preparation.chromosomeSizesReference": "referencia de tamaños cromosómicos",
    "preparation.configuredResource": "¿Qué recurso científico configurado debe usarse para esta fuente?",
    "preparation.confirmOperand": "Confirma {value} como valor de {label}.",
    "preparation.contextChanged": "El contexto científico registrado ya no está disponible o ha cambiado.",
    "preparation.continueComposition": "Continuar con el agrupamiento y el análisis de composición",
    "preparation.continuePairs": "Continuar con el emparejamiento de cCRE",
    "preparation.controlCoordinateConvention": "convención de coordenadas del control",
    "preparation.controlGroupingField": "campo de agrupación del control",
    "preparation.controlPopulations": "poblaciones de control",
    "preparation.coordinateConflict": "La entrada seleccionada contiene información contradictoria para {label}. ¿Cuál es el valor correcto?",
    "preparation.coordinateConvention": "convención de coordenadas",
    "preparation.crossSpeciesGeneRelationships": "relaciones entre genes de especies distintas",
    "preparation.deNovo": "Cambiar a transferencia de novo",
    "preparation.declarationDetails": "{label}: {details}",
    "preparation.depthFiltered": "Códigos de barras ya filtrados por número de fragmentos",
    "preparation.dnaRecords": "registros de DNA",
    "preparation.effectiveGenomeSize": "tamaño efectivo del genoma",
    "preparation.fragmentCounts": "Recuentos de fragmentos",
    "preparation.geneAnnotationReference": "referencia de anotación génica",
    "preparation.generateUmap": "Generar UMAP",
    "preparation.genomeSizeQuestion": "¿Qué tamaño efectivo del genoma, en bases, debe usar MACS3 para este ensamblaje y ámbito de análisis?",
    "preparation.goOperands": "Seleccione una o más opciones de {label} para el enriquecimiento GO.",
    "preparation.groupingField": "campo de agrupación",
    "preparation.human": "Humano",
    "preparation.incompatibleRepresentation": "El modelo solicitado {method} es incompatible con la entrada seleccionada ({species}). ¿Usar {alternative} en su lugar?",
    "preparation.inputAssembly": "ensamblaje del genoma de referencia",
    "preparation.inputMatrix": "matriz de entrada",
    "preparation.inputMatrixQuestion": "¿Qué representan los valores de la {matrix}?",
    "preparation.inputMatrixTfidfQuestion": "¿Qué representan los valores de la {matrix}? Esto determina si el análisis aplica TF-IDF o utiliza los valores ya normalizados.",
    "preparation.inputOrganism": "organismo de las células de entrada",
    "preparation.insertionCounts": "Recuentos de inserciones",
    "preparation.interrupted": "La preparación se interrumpió antes de comenzar el análisis. Se guardó tu respuesta.",
    "preparation.louvainClusters": "clústeres de Louvain",
    "preparation.macroCcreGroups": "grupos de macro-cCRE",
    "preparation.motifOperand": "Seleccione la opción de {label} para el enriquecimiento de motivos.",
    "preparation.mouse": "Ratón",
    "preparation.nativeTfidf": "Accesibilidad ya normalizada con TF-IDF nativo",
    "preparation.numberOfClusters": "número de clústeres",
    "preparation.oneBasedClosed": "Base uno, intervalo cerrado",
    "preparation.orientedGenomicWindows": "ventanas genómicas orientadas",
    "preparation.pairedInsertionCounts": "Recuentos de inserciones de extremos pareados",
    "preparation.pairingDirections": "direcciones de emparejamiento",
    "preparation.partnerMatrix": "matriz de la especie asociada",
    "preparation.partnerSpeciesGeneAnnotation": "anotación génica de la especie asociada",
    "preparation.peakCounts": "Recuentos por pico",
    "preparation.poolSelectedPopulations": "Combinar las poblaciones seleccionadas",
    "preparation.populationAnalysis": "análisis de poblaciones",
    "preparation.populationQuestion": "¿Cómo se seleccionaron los códigos de barras celulares de esta fuente?",
    "preparation.predictionGenes": "Seleccione uno o más genes para predicciones independientes. Cada etiqueta indica su función en el entrenamiento.",
    "preparation.previousReferenceField": "{field} · Usado antes como referencia",
    "preparation.primaryPopulations": "poblaciones principales",
    "preparation.provideOperand": "Indique el ajuste «{label}» para este análisis.",
    "preparation.publishedGroups": "Se publicó la agrupación confirmada (número de grupos: {before} → {after}).",
    "preparation.publishedGroupsAndPairs": "Se publicó la agrupación confirmada (número de grupos: {before} → {after}) junto con los pares de macro-cCRE.",
    "preparation.questionStale": "Esta pregunta ha cambiado o ya se ha respondido.",
    "preparation.readGroupChoice": "Usar la etiqueta de grupo de lecturas BAM (barcode_tag=RG)",
    "preparation.referenceAnnotationField": "campo de anotación de referencia",
    "preparation.referenceGenome": "genoma de referencia",
    "preparation.referenceGroups": "Seleccione los grupos celulares de referencia que desea evaluar.",
    "preparation.referenceMatrix": "matriz de referencia",
    "preparation.refinedGroups": "grupos refinados",
    "preparation.regulatoryCategory": "categoría reguladora",
    "preparation.regulatoryGroups": "grupos reguladores",
    "preparation.representationMethod": "método de representación",
    "preparation.resumeUnavailable": "No hay ninguna preparación de este análisis que se pueda reanudar.",
    "preparation.retainedGroups": "Se conservó la agrupación seleccionada (número de grupos: {before}).",
    "preparation.retainedPairs": "Se conservó la agrupación seleccionada y se publicaron los pares de macro-cCRE.",
    "preparation.scalarQuestion": "¿Qué valor debe usarse para {label}?",
    "preparation.searchTraits": "Busque y añada los rasgos y después finalice la selección.",
    "preparation.secondCoordinates": "convención de coordenadas de la segunda entrada",
    "preparation.secondInputGroupingField": "campo de agrupación de la segunda entrada",
    "preparation.secondInputPopulations": "poblaciones de la segunda entrada",
    "preparation.selectControls": "Seleccione una población de control para cada población principal.",
    "preparation.selectModelGroups": "Seleccione los grupos celulares del modelo. Cada grupo se analizará con cada registro de DNA seleccionado.",
    "preparation.selectOneOrMoreLabel": "Seleccione una o más opciones de {label}.",
    "preparation.selectTheGroupingField": "Seleccione el campo de agrupación.",
    "preparation.selectedControls": "Controles seleccionados",
    "preparation.selectedPopulations": "Poblaciones seleccionadas",
    "preparation.selectedValues": "{title}: {values}",
    "preparation.sequenceAndGroupAttributions": "atribuciones por secuencia y grupo",
    "preparation.sequenceAndGroupPairs": "pares de secuencia y grupo",
    "preparation.shared": "Compartido",
    "preparation.shuffledControl": "Control con reordenación aleatoria nativa",
    "preparation.skipUmap": "Omitir UMAP",
    "preparation.sourceField": "campo de los datos de origen",
    "preparation.species": "especie",
    "preparation.speciesSpecific": "Específico de especie",
    "preparation.stateBMatrix": "matriz del estado B",
    "preparation.studyGeneIdentifierColumn": "columna de identificadores de genes del estudio",
    "preparation.summedPeakSignal": "Suma de la señal de accesibilidad de picos solapados",
    "preparation.tissueHelp": "Especificar un tejido acota la búsqueda de identidades candidatas. Si no se conoce el tejido, puede usar evidencia de marcadores de todos los tejidos.",
    "preparation.tissueQuestion": "Elija el ámbito de tejidos para la anotación de tipos celulares.",
    "preparation.tissueScope": "ámbito de tejidos",
    "preparation.tissueUnrestricted": "Tejido desconocido / Sin restricción de tejido",
    "preparation.trainedSequenceModel": "modelo de secuencias entrenado",
    "preparation.trainingGenes": "Seleccione las perturbaciones para el entrenamiento. Los recuentos indican las células medidas. Desmarque un gen para excluir del entrenamiento todas sus células perturbadas.",
    "preparation.trainingGroups": "Seleccione los grupos que contribuyen tanto a las representaciones vectoriales como a la accesibilidad de los picos.",
    "preparation.umapQuestion": "¿Generar UMAP? No se encontraron coordenadas UMAP compatibles. ¿Desea calcular UMAP para la visualización? Se ejecutará un análisis científico adicional.",
    "preparation.unavailableControl": "Un control proporcionado no contiene secuencias utilizables. Elija una población de control disponible o seleccione explícitamente controles nativos con reordenación aleatoria. Para sustituir el archivo de control, adjunte el nuevo archivo a una solicitud nueva.",
    "preparation.uncalledSample": "Una muestra sin identificación previa de células",
    "preparation.ungrouped": "Usar toda la entrada sin agrupar",
    "preparation.uploadAnnotation": "Cargue un archivo GTF o GFF reutilizable para {species} ({assembly}).",
    "preparation.uploadArgument": "Cargar {argument}",
    "preparation.uploadChain": "Cargue una cadena liftOver reutilizable de {assembly} a {destination_assembly} para la transferencia por correspondencia.",
    "preparation.uploadGeneMapping": "gene_info de NCBI o un TSV de correspondencias con versión",
    "preparation.uploadGenome": "Cargue un FASTA de referencia reutilizable para {species} ({assembly}).",
    "preparation.uploadGo": "Añada una referencia {format} reutilizable para {species}.",
    "preparation.uploadIndexed": "Añada una referencia indexada para {species} ({assembly}).",
    "preparation.uploadRelationships": "Cargue un TSV con versión que relacione los genes de {species} y {partner_species}.",
    "preparation.validationMatrix": "matriz de validación",
    "preparation.zeroBasedHalfOpen": "Base cero, intervalo semiabierto",
    "progress.alsoRunning": "También en ejecución: ",
    "progress.branch": "Rama: ",
    "progress.childSteps": "Pasos nativos secundarios completados: {completed_children}",
    "progress.elapsed": "Tiempo transcurrido: {elapsed_seconds} s",
    "progress.embeddingInference": "Extracción de representaciones celulares",
    "progress.evaluatingReference": "Evaluando la referencia",
    "progress.failed": "Fallido",
    "progress.figuresDelivered": "Figuras entregadas",
    "progress.inferenceCells": "{completed}/{total} células",
    "progress.interruptedNoAutomaticRetry": "Interrumpido. No se reintentará automáticamente.",
    "progress.iterations": "Iteraciones: {completed}/{total}",
    "progress.level": "Nivel {level}",
    "progress.loadingModel": "Cargando el modelo",
    "progress.mostRecentNativeOperation": "Operación nativa más reciente: ",
    "progress.nativeOperationRunning": "Operación nativa en curso: ",
    "progress.nativeUnitActive": "Unidad nativa activa",
    "progress.operationId": "ID de operación: ",
    "progress.optimizerUpdates": "Actualizaciones del optimizador: {updates}",
    "progress.pending": "Pendiente",
    "progress.pendingBranches": "Ramas pendientes conocidas: {pending_branches}",
    "progress.preparingData": "Preparando los datos",
    "progress.preparingOptimalTransport": "Preparando el transporte óptimo",
    "progress.ready": "Listo",
    "progress.recordedOutcome": "Resultado registrado: ",
    "progress.running": "En ejecución",
    "progress.runningOperation": "En ejecución: ",
    "progress.savingCheckpoint": "Guardando el punto de control",
    "progress.savingResult": "Guardando el resultado",
    "progress.skipped": "Omitido en la ejecución",
    "progress.skippedUpdates": "Omisiones: {skipped}",
    "progress.stepDetails": "Pasos de ejecución",
    "progress.stepProgress": "Progreso del paso",
    "progress.stepsCompleted": "Pasos completados",
    "progress.submittingRequest": "Enviando la solicitud…",
    "progress.succeeded": "Correcto",
    "progress.training": "Entrenando",
    "progress.trainingFinalizing": "Iteraciones completas · finalizando el entrenamiento",
    "progress.trainingIterations": "Iteraciones de entrenamiento",
    "progress.verifyingPublication": "Verificando la publicación",
    "reasoning.high": "Alto",
    "reasoning.low": "Bajo",
    "reasoning.max": "Máximo",
    "reasoning.medium": "Medio",
    "reasoning.none": "Ninguno",
    "reasoning.xhigh": "Muy alto",
    "recent.byId": "Abrir por ID",
    "recent.clear": "Borrar historial reciente",
    "recent.clearHelp": "Borra la lista de este navegador. La conversación abierta y los análisis guardados seguirán disponibles por ID.",
    "recent.hint": "Introduzca un ID de sesión conocido",
    "recent.noRecentConversations": "Sin conversaciones recientes",
    "results.acceptedAndEffective": "Aceptado y efectivo",
    "results.acceptedArgument": "Argumento aceptado",
    "results.acceptedArtifact": "Artefacto aceptado",
    "results.additionalFiles": "Archivos adicionales",
    "results.annotationHierarchy": "Jerarquía de anotación",
    "results.branchCoverage": "Resumen de ramas registrado. La omisión de una rama no demuestra su ausencia. Los resultados completos siguen disponibles en las descargas.",
    "results.cellTypeComposition": "Composición de tipos celulares",
    "results.cells": "Células",
    "results.createdRevision": "Ver la revisión {revision} del resultado creado",
    "results.current": "Actual",
    "results.download": "Descargar",
    "results.earlierResult": "Resultado anterior",
    "results.empty": "Sus resultados aceptados aparecerán aquí. Haga una pregunta o adjunte datos en la conversación para empezar.",
    "results.emptyPicker": "Aún no hay resultados",
    "results.executionDuration": "Tiempo de ejecución",
    "results.executionStepsForThisRevision": "Pasos de ejecución de esta revisión",
    "results.explicitValue": "Valor explícito",
    "results.features": "Características",
    "results.fileAnalysis": "Resultado de análisis compacto",
    "results.fileAnnotated": "Datos anotados",
    "results.fileData": "Datos y tablas científicas",
    "results.fileIntegrated": "Mediciones originales con análisis",
    "results.fileStatistics": "Resultados estadísticos",
    "results.inspectField": "Seleccione un campo aceptado para examinar su valor exacto y su procedencia.",
    "results.inventoryOnly": "Solo inventario",
    "results.item": "Resultado",
    "results.levelsReached": "Niveles alcanzados",
    "results.loadingResults": "Cargando resultados…",
    "results.markerActivityDotPlot": "Diagrama de puntos de la actividad de marcadores",
    "results.markerActivityHeatmap": "Mapa de calor de la actividad de marcadores",
    "results.missingEvidence": "No hay evidencia aceptada disponible para estos nombres de salida.",
    "results.missingSummary": "Resumen aceptado no disponible. Se puede seguir accediendo a las salidas históricas detalladas.",
    "results.nBranches": "N de ramas",
    "results.noAcceptedSummaryIsAvailable": "No hay ningún resumen aceptado disponible.",
    "results.noDownloads": "No hay descargas disponibles para este resultado.",
    "results.noParametersRecordedForThisStep": "No se registraron parámetros para este paso.",
    "results.operations": "Operaciones",
    "results.parentMethods": "Las operaciones anteriores se conservan en sus respectivos resultados",
    "results.peaks": "Picos",
    "results.previewUnavailable": "Vista previa no disponible",
    "results.qcInputBarcodes": "Códigos de barras de entrada al control de calidad",
    "results.qcMeasurements": "Mediciones de control de calidad",
    "results.qcRetainedBarcodes": "Códigos de barras conservados tras el control de calidad",
    "results.qualifications": "Alcance de la evidencia y salvedades técnicas",
    "results.recentResult": "Resultado reciente",
    "results.recordedEffectiveValue": "Valor efectivo registrado",
    "results.recordedInvocation": "Invocación registrada",
    "results.recordedNativeDefault": "Valor nativo predeterminado registrado",
    "results.requestedRetryIfNeeded": "Solicitado. Reintente si es necesario",
    "results.resultIdentity": "Identidad del resultado",
    "results.resultOutsideAvailableHistory": "Resultado fuera del historial disponible",
    "results.retainedFittedValue": "Valor ajustado conservado",
    "results.reusedActivity": "Actividad génica aceptada en coordenadas UMAP reutilizadas, sin ajuste ni normalización adicional. La actividad derivada de la accesibilidad no mide la expresión de RNA ni constituye una validación independiente.",
    "results.sameResult": "Mismo resultado",
    "results.seeAcceptedFieldsInDetails": "El informe de evidencia enumera los campos aceptados disponibles.",
    "results.selectedByAgent": "Seleccionado por Agent",
    "results.selectedByAsw": "Seleccionado mediante ASW",
    "results.sharedCount": "Fuentes registradas de las salidas aceptadas (total: {count}): {sources}. La igualdad de los recuentos por sí sola no demuestra que las células sean las mismas.",
    "results.sourceRuns": "Ejecuciones de origen",
    "results.structuredAcceptedRecords": "Registros estructurados aceptados",
    "results.summary": "Resumen",
    "results.summaryBounded": "Esta vista omite el resumen. El informe de evidencia enumera los campos aceptados disponibles.",
    "results.terminalPopulations": "Poblaciones terminales",
    "results.theRegisteredInput": "la entrada registrada",
    "results.title": "Resultados",
    "results.umapCategoricalField": "UMAP · campo categórico",
    "results.umapCellTypeAnnotation": "UMAP · anotación de tipos celulares",
    "results.umapClusters": "UMAP · clústeres",
    "results.umapCoordinates": "Coordenadas UMAP",
    "results.umapMarkerActivity": "UMAP · actividad de marcadores",
    "results.viewRevision": "Ver revisión {revision}",
    "selection.acceptAgentProposal": "Aceptar la propuesta de Agent",
    "selection.add": "Añadir",
    "selection.addOrMove": "Añadir o mover",
    "selection.agentProposal": "Propuesta de Agent",
    "selection.agentRationale": "Justificación de Agent",
    "selection.associations": "Asociaciones",
    "selection.category": "Categoría",
    "selection.centroidCosine": "Similitud del coseno entre centroides",
    "selection.chooseACluster": "Elegir un clúster",
    "selection.chooseAClusterToAddOrMove": "Elegir un clúster para añadirlo o moverlo",
    "selection.chooseValue": "Elegir valor",
    "selection.citedObservations": "Observaciones citadas",
    "selection.confirmEditedGrouping": "Confirmar la agrupación editada",
    "selection.downloadReviewedEvidence": "Descargar la evidencia revisada",
    "selection.exact": "Exacto",
    "selection.finalGroupName": "Nombre final del grupo",
    "selection.finish": "Finalizar",
    "selection.giveEachGroupADistinctNameAndAt": "Asigne a cada grupo un nombre distinto y al menos un clúster.",
    "selection.group": "Grupo",
    "selection.groups": "Grupos",
    "selection.includeDescendants": "Incluir descendientes",
    "selection.independentClusters": "Clústeres independientes",
    "selection.keepCurrentGrouping": "Conservar la agrupación actual",
    "selection.loadMore": "Cargar más",
    "selection.mappedLoci": "Loci mapeados",
    "selection.newGroup": "Nuevo grupo",
    "selection.noMatchingTraits": "No hay rasgos coincidentes",
    "selection.none": "Ninguno",
    "selection.normalizedGraphWeight": "Peso normalizado del grafo",
    "selection.originalAgentRationale": "Justificación original de Agent",
    "selection.removeCluster": "Quitar clúster",
    "selection.removeGroup": "Quitar grupo",
    "selection.researcherEditedMembership": "Pertenencia a grupos editada por el investigador",
    "selection.researcherEdits": "Cambios del investigador",
    "selection.restoreAgentProposal": "Restaurar la propuesta de Agent",
    "selection.search": "Buscar",
    "selection.searchTraits": "Buscar rasgos",
    "selection.species": "Especie",
    "selection.studies": "Estudios",
    "selection.umapCentroidDistance": "Distancia entre centroides UMAP",
    "sequence.alignedAttribution": "Atribución alineada",
    "sequence.alignedGroups": "Grupos alineados",
    "sequence.alignedSequenceSegment": "Segmento de secuencia alineado",
    "sequence.attribution": "Atribución",
    "sequence.attributionAndCandidateWindows": "Atribución y ventanas candidatas",
    "sequence.candidateOverview": "Vista general de candidatos",
    "sequence.candidateWindow": "Ventana candidata",
    "sequence.cellGroup": "Grupo celular",
    "sequence.dnaRecord": "Registro de DNA",
    "sequence.downloadNativeAlignment": "Descargar alineamiento nativo",
    "sequence.downloadPng": "Descargar PNG",
    "sequence.eValue": "Valor E",
    "sequence.individualScale": "Escala vertical individual. Se conservan el signo y la magnitud registrados de los valores.",
    "sequence.loadingAcceptedSequenceResults": "Cargando resultados de secuencias aceptados…",
    "sequence.missingDetail": "No hay detalles de secuencia aceptados disponibles.",
    "sequence.motifMatches": "Coincidencias de motivos",
    "sequence.nativeReportOrder": "Orden del informe nativo",
    "sequence.nativeTomtomAlignment": "alineamiento nativo de Tomtom",
    "sequence.negative": "Negativo",
    "sequence.next": "Siguiente",
    "sequence.nextCandidates": "Candidatos siguientes",
    "sequence.nextOverview": "Vista general siguiente",
    "sequence.noMatches": "Ninguna coincidencia cumplió la regla de inclusión registrada para este candidato.",
    "sequence.noPeaks": "No se publicaron picos candidatos informativos para este perfil.",
    "sequence.optimalOffset": "Desplazamiento óptimo",
    "sequence.overlap": "Solapamiento",
    "sequence.pValue": "Valor p",
    "sequence.positive": "Positivo",
    "sequence.previous": "Anterior",
    "sequence.previousCandidates": "Candidatos anteriores",
    "sequence.previousOverview": "Vista general anterior",
    "sequence.qValue": "Valor Q",
    "sequence.rebuildView": "Reconstruir la vista",
    "sequence.regulatorySequenceResults": "Resultados de secuencias reguladoras",
    "sequence.reportedMatches": "coincidencias notificadas",
    "sequence.reportingRule": "Regla de inclusión en el informe",
    "sequence.rowsReportMotifSimilarityPEAndQ": "Las filas muestran similitud entre motivos. Los valores P, E y Q describen el respaldo estadístico de la coincidencia. La unión y la actividad reguladora requieren evidencia experimental.",
    "sequence.sharedScale": "Los grupos comparten la escala vertical y un eje de secuencia alineado. Elija un grupo para ver su escala individual.",
    "sequence.tfAndAccession": "Factor de transcripción y número de acceso",
    "sequence.thisSavedFigureIsUnavailable": "Esta figura guardada no está disponible.",
    "sequence.tomtomOrientation": "Orientación de Tomtom",
    "sequence.window": "Ventana",
    "status.analysisCompleted": "Análisis completado",
    "status.analysisCompletedHistoricalResult": "Análisis completado · Resultado histórico",
    "status.analysisFailed": "Error de análisis",
    "status.analysisInProgress": "Análisis en curso",
    "status.answerAvailable": "Respuesta disponible",
    "status.answerUnavailable": "Respuesta no disponible",
    "status.cancelled": "Cancelado",
    "status.interrupted": "Interrumpido",
    "status.planPrepared": "Plan preparado",
    "status.planning": "Planificando",
    "status.preparingResponse": "Preparando la respuesta…",
    "status.preparingResults": "Análisis completado. Preparando los resultados y la explicación.",
    "status.readyForExecution": "Análisis listo para ejecutar",
    "status.requestFailedBeforeAnalysisStarted": "La solicitud falló antes de iniciar el análisis",
    "status.requestReceived": "Solicitud recibida",
    "status.resultUnavailable": "Resultado no disponible",
    "status.revisionSelected": "Revisión seleccionada",
    "status.savedProgressRequiresRecovery": "Es necesario recuperar el progreso guardado",
    "status.unavailable": "No disponible",
    "summary.field.adjustedRandIndex": "ARI",
    "summary.field.ampSkippedUpdates": "Actualizaciones omitidas por AMP",
    "summary.field.assignmentRate": "Tasa de asignación",
    "summary.field.averageMethod": "Promedio de las métricas",
    "summary.field.cellOrderPreserved": "Orden de las células conservado",
    "summary.field.checkpointOptimizerUpdates": "Actualizaciones exitosas del optimizador durante el entrenamiento del punto de control",
    "summary.field.classifierAmpSkippedUpdates": "Actualizaciones del clasificador omitidas por AMP",
    "summary.field.classifierOptimizerUpdates": "Actualizaciones exitosas del optimizador del clasificador",
    "summary.field.completeness": "Completitud",
    "summary.field.density": "Densidad",
    "summary.field.embeddingDim": "Dimensiones de la representación",
    "summary.field.executedIterations": "Iteraciones de entrenamiento ejecutadas",
    "summary.field.homogeneity": "Homogeneidad",
    "summary.field.mappedFraction": "Fracción mapeada",
    "summary.field.measurement": "Medición científica",
    "summary.field.metricBackend": "Motor de cálculo de métricas",
    "summary.field.modelState": "Estado de entrenamiento del modelo",
    "summary.field.nConditions": "Condiciones",
    "summary.field.nEvaluatedCells": "Células evaluadas",
    "summary.field.nFeatures": "Características",
    "summary.field.nGroups": "Grupos",
    "summary.field.nLists": "Listas enviadas",
    "summary.field.nNeighbors": "Vecinos",
    "summary.field.nPeaks": "Picos",
    "summary.field.nPredictedClusters": "Grupos predichos",
    "summary.field.nReferenceCategories": "Categorías de referencia",
    "summary.field.nReferenceClasses": "Clases de referencia",
    "summary.field.nReported": "Registros informados",
    "summary.field.nSequences": "Secuencias",
    "summary.field.nTests": "Pruebas solicitadas",
    "summary.field.nValidTests": "Pruebas válidas",
    "summary.field.nnz": "Entradas no nulas",
    "summary.field.normalizedMutualInformation": "NMI",
    "summary.field.optimizerUpdates": "Actualizaciones exitosas del optimizador",
    "summary.field.preparation": "Preparación de la entrada del modelo",
    "summary.field.referenceCategoryCount": "Categorías de referencia observadas",
    "summary.field.requestedIterations": "Iteraciones de entrenamiento solicitadas",
    "summary.field.species": "Especie",
    "summary.field.targetMatched": "Objetivo alcanzado",
    "summary.field.vMeasure": "V-measure",
    "summary.value.averageMethod.arithmetic": "Media aritmética",
    "summary.value.modelState.fineTuned": "Ajustado",
    "summary.value.modelState.initialized": "Inicializado",
    "summary.value.modelState.posttrained": "Con entrenamiento posterior",
    "summary.value.modelState.pretrained": "Preentrenado",
    "summary.value.preparation.fragmentOverlapCounts": "Recuentos de solapamiento de fragmentos",
    "summary.value.preparation.orderedCcreMatrix": "Matriz de cCRE ordenada",
    "summary.value.preparation.reorderedCcreMatrix": "Matriz de cCRE reordenada",
    "task.analysis": "Análisis científico",
    "task.analyzeGoEnrichment": "Enriquecimiento de Gene Ontology",
    "task.analyzeGwasEnrichment": "Enriquecimiento de loci asociados de GWAS",
    "task.analyzeMotifEnrichment": "Descubrimiento y enriquecimiento de motivos",
    "task.analyzeTfTargetEnrichment": "Enriquecimiento de dianas de factores de transcripción",
    "task.buildReplicatePseudobulk": "Pseudobulk con réplicas",
    "task.buildScatacCellByFeatures": "Matriz de características reguladoras",
    "task.callScatacPeaks": "Picos accesibles",
    "task.clustering": "Agrupamiento",
    "task.clusteringUmap": "Agrupamiento y UMAP",
    "task.computeScatacQc": "Control de calidad de scATAC",
    "task.differentialAccessibility": "Accesibilidad diferencial",
    "task.evaluateCellClustering": "Evaluación del agrupamiento",
    "task.evaluateCellPredictions": "Evaluación de predicciones celulares",
    "task.extractCellEmbeddings": "Representaciones celulares",
    "task.fineTuneFoundationModel": "Entrenamiento del modelo",
    "task.imputeAccessibility": "Imputación de accesibilidad",
    "task.inspectScatac": "Inspección del conjunto de datos",
    "task.inspectScatacFragments": "Inspección de fragmentos",
    "task.nativeFunction": "Función de {package}",
    "task.predictCellTypes": "Predicciones de tipos celulares",
    "task.prepareScatacFragments": "Preparación de fragmentos",
    "task.transferCellLabels": "Transferencia de etiquetas celulares",
    "toolbar.automatic": "Automático",
    "toolbar.dark": "Cambiar a apariencia oscura",
    "toolbar.language": "Idioma",
    "toolbar.light": "Cambiar a apariencia clara",
    "toolbar.mode": "Modo de Agent",
    "toolbar.model": "Modelo de conversación",
    "toolbar.new": "Nueva conversación",
    "toolbar.reasoning": "Esfuerzo de razonamiento",
    "toolbar.recent": "Recientes",
    "workspace.aUsefulLabelForThisLibrary": "Una etiqueta descriptiva para esta biblioteca",
    "workspace.acceptedFieldDetails": "Campo aceptado (detalles)",
    "workspace.addAnotherInput": "Añadir otra entrada",
    "workspace.advancedFileRegistration": "Registro avanzado de archivos",
    "workspace.askAgent": "Preguntar a Agent",
    "workspace.attachFiles": "Adjuntar archivos",
    "workspace.bamDefaultSuffix": " (valor BAM predeterminado)",
    "workspace.browseAResult": "Explorar un resultado",
    "workspace.cancelTurn": "Cancelar turno",
    "workspace.close": "Cerrar",
    "workspace.configuredResources": "Recursos configurados",
    "workspace.conversationAndMessageComposer": "Conversación y editor de mensajes",
    "workspace.conversationMessages": "Mensajes de la conversación",
    "workspace.createASessionOrReopenOneToBegin": "Cree una sesión o vuelva a abrir una para empezar.",
    "workspace.default": " (predeterminado)",
    "workspace.detailSection": "Sección de detalles",
    "workspace.detailedEvidence": "Evidencia detallada",
    "workspace.eG001": "p. ej., 001",
    "workspace.enterForANewLineCtrlEnterTo": "Intro para una línea nueva · Ctrl / ⌘ + Intro para enviar",
    "workspace.exactCategoricalField": "Campo categórico exacto",
    "workspace.exactSubjectId": "ID exacto del sujeto",
    "workspace.fileTransferProgress": "Progreso de transferencia de archivos",
    "workspace.forAContingencyTable": "Para una tabla de contingencia",
    "workspace.fragmentDefaultSuffix": " (valor predeterminado de fragmentos)",
    "workspace.inputsAndDeclarations": "Entradas y declaraciones",
    "workspace.loadEarlierMessages": "Cargar mensajes anteriores",
    "workspace.loadingFigure": "Cargando la figura…",
    "workspace.loadingModelChoices": "Cargando las opciones de modelo…",
    "workspace.maximumRecords": "Máximo de registros",
    "workspace.messageAttachments": "Adjuntos del mensaje",
    "workspace.methodsParameters": "Métodos y parámetros",
    "workspace.oneExplicitlyDeclaredLibrary": "Una biblioteca declarada explícitamente",
    "workspace.recentConversationsThisBrowser": "Conversaciones recientes · este navegador",
    "workspace.recordOffset": "Desplazamiento de registros",
    "workspace.registeredInput": "Entrada registrada",
    "workspace.reopen": "Volver a abrir",
    "workspace.resizePanes": "Ajustar el ancho de los paneles",
    "workspace.retrySameSubmission": "Reintentar el mismo envío",
    "workspace.reusableReferences": "Referencias reutilizables",
    "workspace.secondAcceptedResult": "Segundo resultado aceptado",
    "workspace.secondCategoricalField": "Segundo campo categórico",
    "workspace.selectAcceptedInputs": "Seleccione los resultados aceptados necesarios para esta solicitud. Después, describa la tarea.",
    "workspace.selectedInputOrder": "Orden de las entradas seleccionadas",
    "workspace.showSupportedDetail": "Mostrar detalles disponibles",
    "workspace.stepProvenance": "Procedencia del paso",
    "workspace.subjectWhenRequired": "Sujeto, si se requiere",
    "workspace.supportedDetailedEvidence": "Evidencia detallada disponible",
    "workspace.title": "Agent — Espacio de investigación",
    "workspace.useAcceptedResultsAsInputs": "Usar resultados aceptados como entradas",
    "workspace.useRegisteredInputs": "Usar entradas registradas",
    "workspace.workspaceView": "Vista del espacio de trabajo",
    "workspace.writeARequest": "Escribir una solicitud"
  },
  "fr": {
    "action.cancel": "Annuler",
    "action.done": "Terminé",
    "action.send": "Envoyer",
    "attachment.aR1R2BarcodeR3": "A : R1 + code-barres R2 + R3",
    "attachment.addAReferenceGenome": "Ajouter un génome de référence",
    "attachment.addAReusableLiftoverChain": "Ajouter une chaîne liftOver réutilisable",
    "attachment.addGeneIdentifierMapping": "Ajouter une table de correspondance des identifiants de gènes",
    "attachment.addGoAnnotations": "Ajouter des annotations GO",
    "attachment.addGoOntology": "Ajouter une ontologie GO",
    "attachment.addReferenceFasta": "Ajouter un fichier FASTA de référence",
    "attachment.addReusableGeneAnnotation": "Ajouter une annotation de gènes réutilisable",
    "attachment.addReusableGeneRelationships": "Ajouter des relations entre gènes réutilisables",
    "attachment.addSelected": "Ajouter les fichiers sélectionnés",
    "attachment.bR1R2I2Barcode": "B : R1 + R2 + code-barres I2",
    "attachment.bamChoice": "Choisir les entrées BAM configurées",
    "attachment.bamDefault": "Utiliser le contexte BAM explicitement configuré",
    "attachment.bamHelp": "Indiquez comment traiter ce BAM. Les entrées manquantes vous seront demandées avant l’analyse.",
    "attachment.cellGroupingTsvCellIdGroup": "Groupes de cellules au format TSV (cell_id, group)",
    "attachment.cellGroups": "Groupes de cellules",
    "attachment.changedReference": "La demande de référence en attente a changé. Rouvrez la question correspondante.",
    "attachment.checking": "Vérification des fichiers déclarés et finalisation de la bibliothèque…",
    "attachment.choose": "Choisir des fichiers",
    "attachment.chooseASupportedLayout": "Choisir une structure prise en charge",
    "attachment.chooseChain": "Choisir une chaîne",
    "attachment.chooseFasta": "Choisir un fichier FASTA",
    "attachment.chooseFileToRegister": "Choisir le fichier à enregistrer",
    "attachment.chooseGene2GoFile": "Choisir un fichier gene2go",
    "attachment.chooseGtfOrGff": "Choisir un fichier GTF ou GFF",
    "attachment.chooseMappingFile": "Choisir une table de correspondance",
    "attachment.chooseOboFile": "Choisir un fichier OBO",
    "attachment.chooseRelationshipsTsv": "Choisir un fichier TSV de relations",
    "attachment.chooseTheEncoding": "Choisir l’encodage",
    "attachment.chooseTheReadRole": "Choisir le rôle de la lecture",
    "attachment.chooseUploaded": "Choisir des fichiers déjà importés",
    "attachment.chunk": "Segment",
    "attachment.completeFastqLibrary": "Finaliser la bibliothèque FASTQ",
    "attachment.completedLibraryLabel": "Libellé de la bibliothèque finalisée",
    "attachment.completingLibrary": "Finalisation de la bibliothèque…",
    "attachment.configuredHint": "Choisissez des entrées configurées ou des déclarations pour une source téléversée.",
    "attachment.declareFastq": "Déclarez le rôle et l’encodage de chaque fichier avant le téléversement. Le nom du fichier ne détermine pas son rôle. Pour chaque piste et segment, téléversez un fichier par rôle requis. I1 est facultatif. Pour remplacer un fichier enregistré, déclarez un nouveau nom de bibliothèque.",
    "attachment.eligibilityNotice": "Les fichiers accompagnent ce message. Le téléversement ne valide pas un fichier et n’achève pas son analyse.",
    "attachment.emptyQueue": "Aucun fichier en attente de téléversement. Vous pouvez envoyer un message sans pièce jointe.",
    "attachment.externalFragments": "Fragments externes",
    "attachment.failedRetry": "Échec du téléversement. Réessayez avec ce fichier.",
    "attachment.fastaIndex": "Index FAI (facultatif, généré en son absence)",
    "attachment.fastqChoice": "Choisir les entrées FASTQ configurées",
    "attachment.fastqDefault": "Utiliser le contexte FASTQ explicitement configuré",
    "attachment.fastqHelp": "Indiquez comment traiter cette bibliothèque FASTQ. La référence et les codes-barres requis dépendent de l’analyse.",
    "attachment.fastqLibrary": "Bibliothèque FASTQ",
    "attachment.fileCountLimit": "Jusqu’à 16 fichiers par message",
    "attachment.fileEncoding": "Encodage du fichier",
    "attachment.fileLimits": "Jusqu’à 16 fichiers par message · {size} par fichier",
    "attachment.fileRegistered": "{name} · {role} · enregistré",
    "attachment.fileSelected": "{file} · sélectionné. Téléversez ce fichier avant d’envoyer votre demande.",
    "attachment.fileTypeToRegister": "Type de fichier à enregistrer",
    "attachment.files": "Fichiers",
    "attachment.fragmentChoice": "Choisir des déclarations de fragments approuvées",
    "attachment.fragmentDefault": "Utiliser les valeurs par défaut explicitement configurées pour les fragments",
    "attachment.fragmentHelp": "Choisissez un ensemble de déclarations de fragments approuvé comprenant une référence, un profil source et un espace de noms. Tout prérequis manquant sera signalé à l’envoi de la demande.",
    "attachment.fragments": "Fragments",
    "attachment.gzipFastq": "FASTQ compressé avec gzip",
    "attachment.h5adMatrix": "Matrice H5AD",
    "attachment.help": "Joignez un fichier ou choisissez une entrée enregistrée. Le téléversement ne lance pas d’analyse.",
    "attachment.i1OptionalIndex": "I1 (index facultatif)",
    "attachment.i2BarcodeLayoutB": "I2 (code-barres, structure B)",
    "attachment.indexedFragments": "Fragments + TBI",
    "attachment.inputRoles": "Indiquez comment utiliser chaque entrée sélectionnée. Des paramètres associés peuvent être disponibles pour les entrées configurées.",
    "attachment.interrupted": "Le téléversement a été interrompu. Réessayez avec le même fichier pour récupérer son enregistrement.",
    "attachment.interruptedRetry": "Téléversement interrompu. Réessayez avec ce fichier.",
    "attachment.lane": "Piste",
    "attachment.libraryName": "Nom de la bibliothèque",
    "attachment.libraryReady": "{name} · bibliothèque enregistrée. Décrivez l’analyse dans votre message. La production de fragments nécessite un contexte qualifié.",
    "attachment.libraryUnselected": "{name} · bibliothèque enregistrée, non sélectionnée. Retirez les entrées sélectionnées avant de choisir cette bibliothèque.",
    "attachment.limit": "La taille dépasse la limite de {limit} par fichier sur ce serveur. Retirez le fichier ou demandez à l’administrateur de relever la limite, puis réessayez.",
    "attachment.memberIdentity": "{name} · {library} · {role} · piste {lane} / segment {chunk}",
    "attachment.memberReady": "{name} · fichier enregistré. Téléversez les autres fichiers correspondant aux rôles déclarés, puis finalisez la bibliothèque FASTQ.",
    "attachment.missingSubmission": "Aucun tour de conversation enregistré. Rouvrez la session pour continuer.",
    "attachment.mixedInputs": "De nouvelles pièces jointes H5AD et des entrées sélectionnées précédemment sont présentes. Retirez les entrées précédentes ou les nouvelles pièces jointes H5AD avant l’envoi.",
    "attachment.ncbiTaxonomyIdForANewSpecies": "ID taxonomique NCBI de la nouvelle espèce",
    "attachment.noRetained": "Aucun fichier importé disponible dans cette session.",
    "attachment.noStructuredInputs": "Aucune entrée structurée",
    "attachment.noUploadedInputSelected": "Aucune entrée téléversée sélectionnée",
    "attachment.orderedInputs": "Sélectionnez les entrées dans l’ordre, puis précisez leur rôle dans votre message. Choisissez jusqu’à 8 fichiers H5AD ou fichiers TSV de regroupement exact. La sélection ne lance pas d’analyse.",
    "attachment.pairedTbiIndexOptional": "Index TBI associé (facultatif)",
    "attachment.parameterScope": "Précisez la valeur et l’opération à laquelle elle s’applique.",
    "attachment.plainFastq": "FASTQ non compressé",
    "attachment.progress": "Progression du téléversement de {file}",
    "attachment.r1Genomic": "R1 (génomique)",
    "attachment.r2ABarcodeBGenomic": "R2 (A : code-barres / B : génomique)",
    "attachment.r3GenomicLayoutA": "R3 (génomique, structure A)",
    "attachment.readLayout": "Structure des lectures",
    "attachment.refreshLost": "Transfert indisponible après actualisation. Retirez le fichier et sélectionnez-le à nouveau.",
    "attachment.registered": "{name} · enregistré. Décrivez ce que vous attendez d’Agent, puis envoyez votre message.",
    "attachment.registeredEligibility": "Téléversé · admissibilité vérifiée lors de l’analyse",
    "attachment.registeredInputs": "Entrées enregistrées",
    "attachment.registeredUnselected": "{name} · fichier enregistré, non sélectionné. Retirez les entrées sélectionnées avant de choisir ce fichier.",
    "attachment.registering": "Transfert terminé. En attente de l’enregistrement…",
    "attachment.registrationFailed": "Impossible d’enregistrer le fichier.",
    "attachment.remove": "Retirer",
    "attachment.removeAttachment": "Retirer la pièce jointe",
    "attachment.removeFile": "Retirer le fichier",
    "attachment.removeIndex": "Retirer l’index",
    "attachment.removeSelected": "Retirer {name} des entrées sélectionnées",
    "attachment.reopenReference": "Rouvrez la demande de référence en attente.",
    "attachment.requestRejected": "Demande rejetée",
    "attachment.retry": "Réessayer",
    "attachment.retryUpload": "Réessayer le téléversement",
    "attachment.roleOfTheNextFile": "Rôle du prochain fichier",
    "attachment.scatacSeqBam": "BAM de scATAC-seq",
    "attachment.scatacSeqFastqLibrary": "Bibliothèque FASTQ de scATAC-seq",
    "attachment.selectLibraryMembers": "Sélectionnez les fichiers finalisés d’une même bibliothèque déclarée. Finalisez la bibliothèque avant de la sélectionner pour une demande dans la conversation.",
    "attachment.serverUploadsDisabled": "Le téléversement de fichiers n’est pas configuré sur ce serveur.",
    "attachment.share": "Partager pour de futures analyses du laboratoire",
    "attachment.shared": "Disponible dans la bibliothèque partagée",
    "attachment.sharedDisabled": "Aucune bibliothèque de références partagée n’est configurée.",
    "attachment.sharedEmpty": "Cette session ne contient pas encore de référence réutilisable.",
    "attachment.sharedOpen": "Ouvrez une session pour consulter ses références.",
    "attachment.sharedReferenceHelp": "Les références téléversées restent privées. Partagez uniquement celles que vous souhaitez mettre à disposition du laboratoire pour de futures analyses. Les jeux de données expérimentales ne sont jamais ajoutés à la bibliothèque partagée.",
    "attachment.sourceSelected": "{files} · sélection effectuée. Téléversez cette source avant d’envoyer votre demande.",
    "attachment.title": "Joindre des données",
    "attachment.tooMany": "Vous pouvez joindre au plus 16 fichiers par message. Retirez un fichier avant d’en ajouter un autre.",
    "attachment.transferCompleteRegistering": "Transfert terminé · enregistrement en cours…",
    "attachment.unavailable": "Les pièces jointes ne sont pas disponibles sur ce serveur.",
    "attachment.unconfirmed": "Impossible de confirmer cette pièce jointe. Rouvrez la session pour réessayer ou retirez la pièce jointe.",
    "attachment.unknownSubmission": "État de l’envoi indisponible. Réessayez le même envoi ou rouvrez la session.",
    "attachment.unreadable": "Réponse au téléversement illisible. Réessayez avec le même fichier pour récupérer son enregistrement.",
    "attachment.unspecified": "non précisé",
    "attachment.upload": "Téléverser",
    "attachment.uploadFailed": "Échec du téléversement",
    "attachment.uploadGeneIdentifierMapping": "Téléverser une table de correspondance des identifiants de gènes",
    "attachment.uploadGoAnnotations": "Téléverser des annotations GO",
    "attachment.uploadGoOntology": "Téléverser une ontologie GO",
    "attachment.uploadNewFiles": "Téléverser de nouveaux fichiers",
    "attachment.uploadProgress": "Téléversement de {file} · {percent} %",
    "attachment.uploadReusableGeneAnnotation": "Téléverser une annotation de gènes réutilisable",
    "attachment.uploadReusableGeneRelationships": "Téléverser des relations entre gènes réutilisables",
    "attachment.uploadReusableLiftoverChain": "Téléverser une chaîne liftOver réutilisable",
    "attachment.uploadReusableReferenceFasta": "Téléverser un fichier FASTA de référence réutilisable",
    "attachment.uploadStart": "Téléversement de {file}…",
    "attachment.uploading": "Téléversement en cours",
    "attachment.verifyReference": "Référence téléversée. Vérification de la ressource scientifique sélectionnée…",
    "attachment.waitForUploads": "Avant l’envoi, attendez la fin des téléversements et réessayez ou retirez les fichiers en échec.",
    "attachment.waitingToUpload": "En attente de téléversement",
    "clarification.continue": "Confirmer et continuer",
    "clarification.correct": "Corriger les informations",
    "clarification.pending": "Précision nécessaire",
    "clarification.plotField": "Quel champ d’observation doit servir à colorer cette figure ?",
    "clarification.plotFieldCount": "{field} ({count} catégories observées)",
    "clarification.previousReference": "Déjà utilisé comme référence",
    "clarification.provideDetails": "Informations nécessaires",
    "clarification.roleFile": "Fichier pour {role}",
    "clustering.actualCount": "Nombre réel de groupes",
    "clustering.aswStrategy": "Sélection par ASW",
    "clustering.binarySearch": "Recherche dichotomique",
    "clustering.candidate": "Candidat conservé",
    "clustering.candidateAccepted": "Candidat conservé accepté",
    "clustering.candidateLabel": "{count} groupes · résolution {resolution}",
    "clustering.conflictQuestion": "Quels paramètres de regroupement utiliser ?",
    "clustering.countSource": "Source du nombre cible",
    "clustering.directCount": "Nombre natif direct",
    "clustering.explicitCount": "Utiliser un nombre spécifié",
    "clustering.explicitSettings": "Utiliser les paramètres natifs demandés",
    "clustering.fixedCount": "Nombre fixe de groupes",
    "clustering.fixedResolution": "Résolution fixe",
    "clustering.lowerResolution": "Borne inférieure de résolution",
    "clustering.matchStatus": "État de correspondance",
    "clustering.matched": "Correspondance exacte",
    "clustering.maxTrials": "Nombre maximal d’essais",
    "clustering.nativeDefaults": "Valeurs natives par défaut",
    "clustering.observedCategories": "Catégories · {count}",
    "clustering.recordedValue": "Valeur enregistrée {value}",
    "clustering.referenceCount": "Compter les catégories de référence observées",
    "clustering.referenceField": "Champ des étiquettes de référence",
    "clustering.referenceQuestion": "Quel champ d’étiquettes de référence doit déterminer le nombre cible ? Les nombres indiquent les catégories observées.",
    "clustering.selectedResolution": "Résolution choisie",
    "clustering.strategy": "Stratégie de paramétrage du regroupement",
    "clustering.targetCount": "Nombre cible de groupes",
    "clustering.targetStrategy": "Recherche du nombre cible de groupes",
    "clustering.trials": "Essais de recherche",
    "clustering.unmatched": "Aucune correspondance exacte trouvée",
    "clustering.upperResolution": "Borne supérieure de résolution",
    "composer.hint": "Décrivez une analyse, posez une question sur un résultat ou répondez à la question d’Agent…",
    "composer.keyboardHelp": "Entrée pour envoyer · Maj+Entrée pour un saut de ligne",
    "composer.resizeHeight": "Ajuster la hauteur du champ de message",
    "conversation.acceptedContinuation": "Résultat de la reprise accepté. Les avis d’interruption antérieurs concernent les tentatives précédentes.",
    "conversation.attachAFile": "Joindre un fichier",
    "conversation.attachedToThisRequest": "Joint à cette demande",
    "conversation.awaitingInputSelection": "En attente de la sélection des entrées",
    "conversation.checkpoint": "Révision de base enregistrée : {revision} · Génération : {generation}",
    "conversation.chooseATissueScope": "Choisir les tissus à prendre en compte",
    "conversation.chooseFile": "Choisir un fichier",
    "conversation.continueFromThisResult": "Continuer à partir de ce résultat",
    "conversation.emptyHistory": "Aucun échange pour le moment.",
    "conversation.exactCitations": "Citations exactes",
    "conversation.explanation": "Explication",
    "conversation.missingTargets": "Les détails de la référence au résultat n’ont pas été conservés pour ce tour de conversation.",
    "conversation.modelProfile": "Le profil enregistré pour ce tour identifie le modèle.",
    "conversation.no": "Non",
    "conversation.noneSpecified": "Aucun élément précisé",
    "conversation.notUsedByThisRequest": "Non utilisé pour cette demande",
    "conversation.openingWorkspace": "Ouverture de l’espace de travail…",
    "conversation.output": "Sortie",
    "conversation.readyToRun": "L’analyse est prête. Lancez-la lorsque vous souhaitez continuer.",
    "conversation.recoverSavedProgress": "Récupérer l’avancement enregistré",
    "conversation.recoveringSavedProgress": "Récupération de l’avancement enregistré…",
    "conversation.refreshAnalysisInputs": "Actualiser les entrées disponibles",
    "conversation.researcher": "Vous",
    "conversation.resultReference": "Référence au résultat",
    "conversation.resumeAnalysis": "Reprendre l’analyse",
    "conversation.revision": "Révision",
    "conversation.runPreparedAnalysis": "Lancer l’analyse préparée",
    "conversation.savedResponse": "Réponse enregistrée",
    "conversation.selectedForAnalysis": "Sélectionné pour l’analyse",
    "conversation.startWithYourDataOrAQuestion": "Commencez par vos données ou une question.",
    "conversation.subject": "Sujet",
    "conversation.title": "Conversation",
    "conversation.turn": "Tour de conversation",
    "conversation.turnDetails": "Détails du tour de conversation",
    "conversation.turnHistory": "Historique des échanges",
    "conversation.unusedAttachments": "Certaines pièces jointes n’ont pas été utilisées pour cette demande",
    "conversation.useThisFile": "Utiliser ce fichier",
    "conversation.useUploadedFiles": "Utiliser les fichiers téléversés",
    "conversation.usedInTheAcceptedAnalysis": "Utilisé dans l’analyse acceptée",
    "conversation.viewResultDetails": "Afficher les détails du résultat",
    "conversation.welcomeHelp": "Joignez des fichiers ou indiquez ce que vous souhaitez savoir.",
    "conversation.yes": "Oui",
    "downloadError.compact": "Vous pouvez continuer à utiliser les résultats compacts si l’export intégré est indisponible.",
    "downloadError.heading": "Impossible de préparer le téléchargement",
    "downloadError.retry": "Revenez à l’onglet d’analyse et réessayez le téléchargement. Les résultats scientifiques acceptés restent disponibles.",
    "downloadError.title": "Téléchargement scientifique",
    "downloads.png": "Télécharger le PNG original",
    "editor.advancedParameters": "Paramètres avancés",
    "editor.annotationMethod": "Méthode d’annotation",
    "editor.applyAndContinue": "Appliquer et continuer",
    "editor.boolean": "Booléen",
    "editor.cellTypeAnnotation": "Annotation des types cellulaires",
    "editor.choice": "Choix",
    "editor.chooseFunction": "Choisir la fonction pour cette valeur",
    "editor.chooseTrueOrFalse": "Choisissez vrai ou faux.",
    "editor.cluster": "Cluster",
    "editor.enterAJsonArray": "Saisissez un tableau JSON.",
    "editor.enterAJsonObject": "Saisissez un objet JSON.",
    "editor.enterAValueOfAtLeastMinimum": "Saisissez une valeur supérieure ou égale à {minimum}.",
    "editor.enterCommaSeparatedNumbers": "Saisissez des nombres séparés par des virgules.",
    "editor.functionRequested": "Fonction native demandée",
    "editor.functionRequired": "Choisissez la fonction native demandée pour ce paramètre.",
    "editor.geneActivityFunction": "Fonction Gene Activity",
    "editor.geneActivityUseX": "Option use_x de Gene Activity",
    "editor.jsonArray": "Tableau JSON",
    "editor.jsonObject": "Objet JSON",
    "editor.keepRecorded": "Saisissez {name} ou conservez la valeur enregistrée.",
    "editor.markerReference": "Référence de marqueurs",
    "editor.maximumAnnotationDepth": "Profondeur maximale d’annotation",
    "editor.noChanges": "Modifiez au moins un paramètre avant de lancer l’analyse.",
    "editor.noParams": "Aucun paramètre ajustable pour cette étape.",
    "editor.number": "Nombre",
    "editor.numberList": "Liste de nombres",
    "editor.numberOrText": "Nombre ou texte",
    "editor.parameterNameRequiresANumber": "Le paramètre {name} requiert un nombre.",
    "editor.parameterNameRequiresAWholeNumber": "Le paramètre {name} requiert un entier.",
    "editor.pendingValue": "Indiquez la valeur demandée pour poursuivre votre demande en attente.",
    "editor.population": "Population",
    "editor.preserveOmission": " · Valeur non enregistrée. Laissez le champ vide pour conserver l’omission.",
    "editor.previousValue": " · Valeur précédente enregistrée : {value}",
    "editor.readOnly": "Lecture seule",
    "editor.recordedDefault": " · Valeur native ou par défaut en cas d’omission : {value}",
    "editor.recordedExecutionDetails": "Détails d’exécution enregistrés",
    "editor.recordedSettings": "Réglages enregistrés",
    "editor.resolveQuestion": " · Saisissez une valeur pour répondre à cette question.",
    "editor.run": "Exécuter avec les modifications",
    "editor.selectAll": "Tout sélectionner",
    "editor.selectedAnalysis": "Analyse sélectionnée : {selected} · Seules les modifications sont envoyées. Les étapes inchangées sont réutilisées lorsque cela est possible.",
    "editor.set": "Définir {name}",
    "editor.setNull": "Définir explicitement {name} sur null",
    "editor.sharedPreparation": "Préparation commune",
    "editor.staleDialog": "La conversation a changé. Rouvrez les paramètres du résultat souhaité.",
    "editor.supplyRequestedParameter": "Indiquer le paramètre demandé",
    "editor.text": "Texte",
    "editor.textList": "Liste de textes",
    "editor.tissueContext": "Contexte tissulaire",
    "editor.title": "Ajuster les paramètres",
    "editor.valueType": "Type de valeur de {argument} pour {step}",
    "editor.youCanSupplyThisValueInYourReply": "Vous pouvez indiquer cette valeur dans votre réponse.",
    "error.applicationFailed": "L’application n’a pas pu terminer ce tour de conversation.",
    "error.attachmentsDisabled": "Les pièces jointes scientifiques ne sont pas configurées.",
    "error.bamLibraryContextRequired": "Sélectionnez pour ce BAM précis un contexte de bibliothèque ATAC appariée approuvé avec des déclarations établies pour les codes-barres cellulaires corrigés (CB).",
    "error.bamProfileRequired": "Sélectionnez le profil source BAM ATAC apparié qualifié avant de préparer les fragments.",
    "error.bamReferenceRequired": "Sélectionnez un ensemble de références approuvé humain/hg38 ou souris/mm10 compatible avec ce BAM.",
    "error.bamResourceAmbiguous": "Plusieurs contextes BAM par défaut sont configurés. Sélectionnez explicitement le contexte qualifié avant de préparer les fragments.",
    "error.bamSourceMismatch": "Le plan n’utilise pas le BAM enregistré sélectionné avec son contexte qualifié.",
    "error.bamSourceRequired": "Téléversez et sélectionnez une source BAM avant d’utiliser ce contexte qualifié.",
    "error.binaryStream": "Envoyez le fichier sous forme de flux binaire.",
    "error.changedSession": "La session a changé. Rouvrez-la avant d’envoyer un nouveau tour de conversation.",
    "error.downloadBusy": "La capacité de téléchargement est atteinte. Attendez la fin d’un téléchargement, puis réessayez avec ce fichier.",
    "error.epizooResourceConsumptionMismatch": "Le plan n’utilise pas la ressource EpiZoo sélectionnée avec les déclarations indiquées.",
    "error.epizooResourceRequired": "Sélectionnez le modèle cible EpiZoo accepté pour l’inférence.",
    "error.fastqCollectionIncomplete": "Des rôles de lecture requis manquent dans la bibliothèque FASTQ.",
    "error.fastqCollectionInvalid": "Les déclarations de la bibliothèque FASTQ sont contradictoires ou spécifient une structure ou un rôle non pris en charge.",
    "error.fastqCollectionRequired": "Finalisez et sélectionnez la bibliothèque FASTQ avant de demander une opération scientifique sur ses fichiers.",
    "error.fastqLibraryContextRequired": "Sélectionnez un contexte de bibliothèque approuvé associant précisément ces sources FASTQ, les règles de codes-barres, l’espace de noms et la liste d’autorisation applicable.",
    "error.fastqReferenceRequired": "Sélectionnez un ensemble de références approuvé humain/hg38 ou souris/mm10 compatible avec cette bibliothèque FASTQ.",
    "error.fastqResourceAmbiguous": "Plusieurs contextes FASTQ par défaut sont configurés. Sélectionnez explicitement le contexte qualifié avant de préparer les fragments.",
    "error.fastqSourceMismatch": "Le plan n’utilise pas la bibliothèque FASTQ enregistrée sélectionnée avec son contexte qualifié.",
    "error.fastqSourceRequired": "Téléversez et finalisez une bibliothèque FASTQ avant d’utiliser ce contexte qualifié.",
    "error.fileLimit": "Le fichier scientifique accepté dépasse la limite de téléchargement configurée.",
    "error.fileUnavailable": "Le fichier scientifique accepté est indisponible ou ne peut pas être téléchargé.",
    "error.fragmentsNamespaceRequired": "Déclarez l’espace de noms de traitement pour cette source de fragments.",
    "error.fragmentsProfileRequired": "Déclarez le profil source pris en charge pour les fragments externes.",
    "error.fragmentsReferenceRequired": "Sélectionnez un ensemble de références approuvé pour l’espèce et l’assemblage déclarés.",
    "error.fragmentsResourceAmbiguous": "Plusieurs configurations par défaut existent pour les fragments. Sélectionnez explicitement les déclarations de référence et de source.",
    "error.fragmentsResourceRequired": "Sélectionnez des déclarations de référence et de source approuvées pour les fragments ou demandez à l’administrateur de les configurer.",
    "error.fragmentsSourceMismatch": "Le plan n’utilise pas la source de fragments enregistrée sélectionnée avec les déclarations indiquées.",
    "error.fragmentsSourceRequired": "Téléversez et sélectionnez une source de fragments externes avant d’utiliser ces déclarations.",
    "error.genericRequest": "Agent n’a pas pu traiter cette demande.",
    "error.h5adSourceMismatch": "Le plan n’utilise pas le fichier H5AD enregistré sélectionné.",
    "error.h5adSpeciesRequired": "Déclarez l’espèce du jeu de données pour l’inférence avec le modèle cible.",
    "error.httpOperation": "L’opération HTTP demandée est indisponible.",
    "error.incompleteIndex": "Le transfert de l’index associé est incomplet.",
    "error.intentBinding": "Impossible de relier la demande interprétée aux données ou résultats proposés. Aucune nouvelle analyse n’a été lancée.",
    "error.interruptedRecovery": "Cette interaction s’est interrompue avant l’enregistrement d’une réponse. Envoyez un nouveau message pour continuer. L’exécution scientifique n’a pas repris.",
    "error.invalidHttp": "La requête HTTP est invalide.",
    "error.invalidInput": "La demande interactive est invalide.",
    "error.invalidSession": "La session est indisponible ou invalide.",
    "error.localResourceAccessInvalid": "La source locale est indisponible ou ne respecte pas les règles d’accès approuvées.",
    "error.localResourceBindingInvalid": "L’association de l’entrée enregistrée ou ses déclarations scientifiques explicites sont invalides.",
    "error.localResourceConflict": "Cet identifiant d’enregistrement correspond déjà à une autre source.",
    "error.localResourceConsumptionMismatch": "Le plan n’utilise pas les associations exactes des ressources scientifiques sélectionnées.",
    "error.localResourceDeclarationRequired": "Des déclarations scientifiques explicites requises pour les entrées manquent.",
    "error.localResourceDiscoveryLimit": "La liste des ressources enregistrées dépasse la limite prise en charge.",
    "error.localResourceIntegrityInvalid": "Les octets de la source locale ne correspondent plus à ceux de la source enregistrée.",
    "error.localResourceOperationUnsupported": "Cette opération n’est pas prise en charge pour l’association à une ressource locale.",
    "error.localResourceRecordInvalid": "L’enregistrement de la ressource locale est incomplet, endommagé ou invalide.",
    "error.localResourceTypeUnsupported": "Le type d’entrée locale déclaré n’est pas pris en charge.",
    "error.localResourceUnavailable": "La ressource locale enregistrée est indisponible.",
    "error.matrixLimit": "La matrice acceptée dépasse la limite de téléchargement configurée.",
    "error.matrixUnavailable": "La matrice acceptée est indisponible ou ne peut pas être téléchargée.",
    "error.missingArtifact": "L’artefact de présentation accepté est indisponible.",
    "error.missingPresentation": "Aucune réponse affichée n’a été conservée pour cet ancien tour de conversation.",
    "error.missingReference": "Le tour de conversation, la révision ou la référence demandée est indisponible.",
    "error.missingScientificFile": "Le fichier scientifique accepté est indisponible.",
    "error.missingSession": "Cette conversation n’existe plus sur ce serveur.",
    "error.modelLimit": "Le point de contrôle du modèle accepté dépasse la capacité de téléchargement configurée.",
    "error.modelUnavailable": "Le profil de modèle demandé n’est pas proposé ou est indisponible.",
    "error.multiInputRoleInvalid": "Les entrées sélectionnées doivent avoir des rôles scientifiques distincts et pris en charge.",
    "error.multiInputSourceMismatch": "Le plan n’utilise pas précisément les entrées sélectionnées dans les rôles scientifiques déclarés.",
    "error.nativeExecutionBusy": "Le créneau d’exécution native configuré est occupé. Aucune autre tâche n’a démarré. Demandez à l’opérateur de vérifier la disponibilité.",
    "error.nativeExecutionFailed": "La tâche native isolée a échoué. Le diagnostic opérateur a été conservé. Aucune conclusion scientifique ni nouvelle tentative automatique.",
    "error.nativeExecutionTimeout": "La tâche native a dépassé la durée d’exécution configurée. Son arbre de processus a été arrêté. Aucune nouvelle tentative automatique.",
    "error.nativeExecutionUnavailable": "Le moteur d’exécution natif configuré est indisponible ou n’a pas pu confirmer le nettoyage. Demandez à l’opérateur de consulter le diagnostic. Aucune nouvelle tentative automatique.",
    "error.nativeMemoryExhausted": "La tâche native a épuisé la mémoire configurée. Aucun résultat scientifique n’a été accepté, et aucun nouvel essai ou réduction de données automatique n’a été effectué.",
    "error.nativeScientificRuntime": "L’environnement scientifique isolé est indisponible ou incompatible. Demandez à l’opérateur de le réparer avant de réessayer.",
    "error.nativeScientificRuntimeNamed": "L’environnement scientifique isolé {runtime} est indisponible ou incompatible. Demandez à l’opérateur de le réparer avant de réessayer.",
    "error.planningInterrupted": "La planification a été interrompue avant l’enregistrement d’un plan réutilisable.",
    "error.pngType": "Cet artefact n’est pas une figure PNG prise en charge.",
    "error.processing": "Ce tour de conversation est déjà en cours de traitement.",
    "error.processingInterrupted": "Le traitement s’est arrêté avant l’enregistrement de la réponse. Les résultats scientifiques existants sont conservés. Rouvrir la session ou réessayer ne relance pas l’exécution.",
    "error.referenceQualification": "Échec de la qualification de la référence. Vérifiez le fichier FASTA, l’index FAI facultatif, ainsi que les contigs et les coordonnées exactes des éléments.",
    "error.requestFailed": "L’application n’a pas pu traiter cette demande.",
    "error.requestSize": "La demande est trop volumineuse.",
    "error.runCancelled": "L’exécution a été annulée à un point de contrôle.",
    "error.sameOrigin": "Utilisez l’application Agent de la même origine.",
    "error.savedEvidence": "Les éléments probants enregistrés nécessaires à cette réponse sont indisponibles ou invalides.",
    "error.scientificArgumentsInvalid": "Les arguments de l’outil scientifique sont invalides.",
    "error.sendJson": "Envoyez une requête JSON valide.",
    "error.stepCancelled": "L’exécution a été annulée avant le début de cette étape.",
    "error.turnConflict": "Cet identifiant de tour de conversation correspond déjà à un autre envoi.",
    "error.unreachable": "Agent est injoignable. L’ID du tour envoyé est conservé pour vérifier son état ou répéter exactement l’envoi.",
    "error.unreadable": "Agent a renvoyé une réponse illisible.",
    "error.uploadBusy": "La capacité de téléversement est atteinte. Réessayez avec la même pièce jointe.",
    "error.uploadConflict": "Cet identifiant de téléversement correspond déjà à un contenu ou à des métadonnées différents.",
    "error.uploadInterrupted": "Le transfert du fichier n’a pas abouti. Réessayez avec la même pièce jointe.",
    "error.uploadRequest": "La demande de téléversement est invalide.",
    "error.uploadRequestInvalid": "Envoyez un seul fichier avec un identifiant de téléversement et un nom de fichier valides.",
    "error.uploadStorageExhausted": "L’espace de téléversement est plein ou son quota disque est atteint. Demandez à l’administrateur de libérer de l’espace, puis réessayez avec la même pièce jointe.",
    "error.uploadStorageInvalid": "L’emplacement de téléversement contrôlé est indisponible ou ne satisfait pas aux exigences de sécurité.",
    "error.uploadStorageLimit": "Le nombre maximal de fichiers est atteint dans l’emplacement de téléversement contrôlé.",
    "error.uploadTooLarge": "La pièce jointe dépasse la taille maximale de téléversement configurée.",
    "error.uploadTooLargeDetailed": "Taille maximale de téléversement par fichier (en octets) : {max_bytes}. Demandez à l’administrateur de vérifier upload_max_bytes pour cette entrée.",
    "error.workersBusy": "Tous les processus locaux de traitement des tours sont occupés. Réessayez cet envoi dans quelques instants.",
    "evidence.authorityScope": "Portée de validité",
    "evidence.availability": "Disponibilité : {status}\nPortée : {scope} · Génération : {generation}",
    "evidence.backgroundHits": "Correspondances dans le fond (K)",
    "evidence.backgroundSize": "Fond (N)",
    "evidence.checks": "Contrôles de vérification acceptés",
    "evidence.chooseField": "Choisissez un champ accepté puis « Afficher les éléments probants » pour lire sa valeur exacte.",
    "evidence.contract": "Contrat du résultat",
    "evidence.coverage": "Couverture",
    "evidence.dependency": "Dépendance de l’étape : {step}",
    "evidence.derivation": "Sources de lecture descriptives et couverture",
    "evidence.digest": "Empreinte SHA des éléments probants",
    "evidence.displayFailure": "Les éléments probants acceptés ont été reçus, mais le navigateur n’a pas pu les afficher. Rechargez la page pour réessayer.",
    "evidence.downloadReport": "Télécharger le rapport de preuves",
    "evidence.facts": "Faits acceptés dans le périmètre retenu",
    "evidence.limitations": "Limites",
    "evidence.lineage": "Filiation acceptée",
    "evidence.missingAuthority": "Aucune base scientifique réutilisable n’est disponible pour ce résultat accepté.",
    "evidence.missingValue": "Aucune valeur acceptée",
    "evidence.noSections": "Aucune rubrique d’éléments probants détaillés et vérifiés n’est proposée pour cette sortie.",
    "evidence.noValue": "Aucune valeur acceptée n’est disponible.",
    "evidence.notRecorded": "Non enregistré",
    "evidence.omitted": "Omis",
    "evidence.operation": "Opération acceptée : {operation}.",
    "evidence.output": "Sortie source",
    "evidence.partialCoverage": "Couverture partielle : les enregistrements omis ne permettent pas de conclure à une absence.",
    "evidence.priorInput": "Entrée acceptée antérieure réutilisée : {argument}. Cette association indique la réutilisation d’une entrée historique.",
    "evidence.reading": "Lecture des éléments probants acceptés…",
    "evidence.recordedNull": "Valeur null enregistrée",
    "evidence.recovery": "Contrat de récupération",
    "evidence.renderFailure": "Échec de l’affichage des éléments probants acceptés.",
    "evidence.reportHelp": "Téléchargez le dossier complet avec les faits acceptés, leurs sources et leurs limites.",
    "evidence.reportTitle": "Éléments probants et provenance",
    "evidence.run": "Exécution source",
    "evidence.runSha": "Empreinte SHA du résultat d’exécution",
    "evidence.show": "Afficher les éléments probants",
    "evidence.step": "Étape source",
    "evidence.stepSha": "Empreinte SHA de l’étape acceptée",
    "evidence.targetHits": "Correspondances dans la cible (O)",
    "evidence.targetSize": "Cible (n)",
    "evidence.tool": "Outil",
    "evidence.unavailable": "Indisponible",
    "evidence.unsupported": "Non pris en charge",
    "evidence.verification": "Vérification et provenance",
    "figure.ambiguousMarkers": " Noms sélectionnés en double omis : {count}. Les rangs natifs ne permettent pas d’identifier sans ambiguïté la colonne de caractéristique correspondante. Consultez les données complètes sur les marqueurs.",
    "figure.analysisFigure": "Figure d’analyse",
    "figure.annotationLevel": "Niveau d’annotation",
    "figure.annotationUmapCaption": "UMAP accepté, coloré selon les annotations hiérarchiques à partir de la filiation exacte de la source originale et de l’ordre des cellules. Les étiquettes finales peuvent être héritées ; annotation_status conserve les éléments probants de l’itération courante. Le gris indique les cellules non attribuées. Les coordonnées ont été réutilisées.",
    "figure.attributionCaption": "Contributions signées des nucléotides sur un axe commun pour les groupes de cellules sélectionnés. Les plages grises indiquent les bases non encodées.",
    "figure.categoricalCaption": "Coordonnées UMAP acceptées, colorées selon le champ catégoriel enregistré. Les étiquettes fournies ou prédites ne constituent pas une validation indépendante.",
    "figure.clusterUmapCaption": "UMAP coloré selon les groupes de partitionnement natif acceptés. La séparation observée est descriptive et ne valide pas indépendamment l’identité cellulaire.",
    "figure.clusteringCaption": "Concordance du partitionnement avec les étiquettes de référence enregistrées. Son interprétation dépend de la provenance et de l’indépendance de la référence.",
    "figure.clusteringMetrics": "Concordance du clustering",
    "figure.compositionCaption": "Les étiquettes cell_type_final peuvent provenir d’un ancêtre. Le champ annotation_status conserve les éléments ambigus ou non résolus de l’itération courante. Une étiquette héritée n’est pas une attribution indépendante et certaine du sous-type. Les identifiants de branche désignent des populations définies par le calcul, sans établir leur validité biologique.",
    "figure.coordinateCaption": "Coordonnées UMAP acceptées. Ce tracé de coordonnées n’implique aucune attribution de cluster ou de type cellulaire.",
    "figure.figures": "Figures",
    "figure.finalAnnotation": "Annotation finale",
    "figure.genericCaption": "Figure publiée. Consultez les détails de la source ci-dessous.",
    "figure.hierarchyCaption": "Relations entre branches acceptées et résultats effectifs des arrêts. Les subdivisions calculées ne sont pas des types cellulaires validés indépendamment.",
    "figure.historicalCaption": "PNG historique accepté. Les métadonnées sur le sujet de la figure sont indisponibles. Aucun lien avec le champ sélectionné n’est établi.",
    "figure.inspect": "Ouvrir le PNG en taille réelle",
    "figure.inspectAction": "Examiner",
    "figure.markerDotCaption": "Gene Activity acceptée : couleur = log1p(activité génique moyenne), taille = proportion de cellules dont l’activité est > 0. Marqueurs natifs positifs représentatifs. Cette activité est dérivée de l’accessibilité ; ce n’est ni une mesure d’expression RNA ni une validation indépendante.",
    "figure.markerHeatmapCaption": "Couleur = log1p(activité génique acceptée moyenne). Marqueurs natifs positifs représentatifs ; l’activité dérive de l’accessibilité et non d’une mesure d’expression RNA. Les groupes et les gènes retenus sont nommés sur le graphique.",
    "figure.markerUmapCaption": "Couleur = log1p(Gene Activity), sans normalisation supplémentaire. Toutes les cellules utilisent le même UMAP accepté. L’activité déduite de l’accessibilité n’est pas une mesure d’expression RNA. Les marqueurs natifs aident à examiner les annotations candidates et l’hétérogénéité au sein des clusters, sans fournir de validation biologique indépendante.",
    "figure.missingUmap": "Aucun UMAP accepté compatible n’était disponible pour cette publication.",
    "figure.motifWindowCaption": "Les zones ombrées indiquent les fenêtres candidates. Les barres du bas délimitent le segment aligné de la première correspondance Tomtom rapportée. Le rapport contient toutes les correspondances.",
    "figure.previewUnavailable": "Aperçu de la figure indisponible. Téléchargez le PNG enregistré pour l’examiner. Aucune analyse n’a été relancée.",
    "figure.qcCaption": "Mesures de contrôle qualité natives enregistrées, avec les populations dont elles proviennent. Les valeurs manquantes sont signalées. Les profils ne sont pas recalculés après filtrage. Les seuils décrivent le résultat de filtrage sélectionné.",
    "figure.reusedCoordinates": "Coordonnées UMAP acceptées issues de {coordinateSource}. Catégories : {field}, issues de {labelSource}. Aucun ajustement UMAP n’a été effectué pour tracer la figure. Les sources exactes figurent dans le rapport technique.",
    "figure.technicalReport": "Rapport technique",
    "guidance.candidateIdentity": "{capability} · Proposition {candidate} · Tour d’origine {turn}",
    "guidance.details": "Détails",
    "guidance.evidenceHandles": "Identifiants des éléments probants",
    "guidance.explicitInputs": "Entrées explicites",
    "guidance.guidanceScope": "Portée des suggestions",
    "guidance.historical": "Révision enregistrée : {id}",
    "guidance.missingReadiness": "Les métadonnées sur les conditions d’exécution n’ont pas été conservées pour cette ancienne proposition.",
    "guidance.missingRevision": "Les métadonnées de la révision enregistrée n’ont pas été conservées dans cet affichage historique.",
    "guidance.option": "Option",
    "guidance.planNotes": "Détails du plan",
    "guidance.planPreparation": "Détails du plan et prérequis",
    "guidance.readiness": "État de préparation",
    "guidance.registered": "Enregistré",
    "guidance.requestScope": "Portée de la demande",
    "guidance.requiredParameters": "Paramètres requis",
    "guidance.requiredPorts": "Ports requis",
    "guidance.requirements": "Prérequis de l’analyse",
    "guidance.start": "Lancer cette analyse",
    "guidance.title": "Analyses suggérées",
    "native.acceptedResult": "Résultat accepté",
    "native.argumentAcceptedResult": "Résultat accepté pour {name}",
    "native.argumentBoolean": "Valeur booléenne de {name}",
    "native.argumentChoice": "Choix pour {name}",
    "native.argumentColumn": "Colonne de {name}",
    "native.argumentInputType": "Type d’entrée de {name}",
    "native.argumentMatrixOrientation": "Orientation de la matrice de {name}",
    "native.argumentSource": "Source de {name}",
    "native.argumentSparseFormat": "Format creux de {name}",
    "native.argumentTableFormat": "Format de table de {name}",
    "native.argumentUpload": "Téléversement pour {name}",
    "native.argumentValue": "Valeur de {name}",
    "native.awaitingAcceptance": "En attente d’acceptation",
    "native.callDetails": "Détails de l’appel",
    "native.callDetailsUnavailable": "Détails de l’appel indisponibles.",
    "native.callId": "ID de l’appel",
    "native.cellsFeatures": "Cellules × éléments",
    "native.chooseAFunction": "Choisir une fonction…",
    "native.chooseAPackage": "Choisir un paquet…",
    "native.chooseAnAcceptedOutput": "Choisir une sortie acceptée…",
    "native.chooseAnUploadedFile": "Choisir un fichier téléversé…",
    "native.chooseFile": "Choisir un fichier pour {name}",
    "native.classes": "Classes",
    "native.completed": "Terminé",
    "native.completedWithoutADataResult": "Exécution terminée sans résultat de données.",
    "native.configuration": "Configuration",
    "native.constructor": "Options du constructeur GOEnrichmentStudyNS",
    "native.constructorHint": "Objet JSON facultatif du constructeur (namespaces, propagate_counts, alpha, methods)",
    "native.csvCommaSeparated": "CSV (séparateur : virgule)",
    "native.csvTsvColumnList": "Colonne CSV / TSV → liste",
    "native.csvTsvDataframe": "CSV / TSV → DataFrame",
    "native.csvTsvMatrix": "CSV / TSV → matrice",
    "native.datasetDimensions": "Valeurs par défaut de CellDataset · human_num_ccres={human}, mouse_num_ccres={mouse}. Les valeurs modifiables utilisent les dimensions du modèle préentraîné.",
    "native.default": "Par défaut",
    "native.disabledByNativeOptions": "Désactivé par les options natives",
    "native.documentation": "Documentation native",
    "native.downloadUnavailable": "Téléchargement indisponible.",
    "native.downloads": "Téléchargements",
    "native.empty": "Aucun appel enregistré pour le moment",
    "native.emptyCollection": "Collection vide.",
    "native.emptyHelp": "Les valeurs renvoyées, les entrées modifiées et les fichiers apparaîtront ici.",
    "native.emptyString": "Fourni · chaîne vide",
    "native.epizooTrainer": "Module d’entraînement EpiZoo",
    "native.exactColumnName": "Nom exact de la colonne",
    "native.executionDiagnostic": "Exécution native : {execution}. {diagnostic}",
    "native.explicitNull": "Fourni · null explicite",
    "native.featuresCellsTranspose": "Éléments × cellules (transposition)",
    "native.figurePreviewOnly": "L’image enregistrée conserve la figure. Les objets Python Figure et Axes ne peuvent pas être restaurés.",
    "native.finalizing": "Finalisation",
    "native.finishSavedResult": "Finaliser le résultat enregistré",
    "native.function": "Fonction",
    "native.functionCall": "Appel de fonction",
    "native.goAnnotation": "Annotation GO",
    "native.goOntology": "Ontologie GO",
    "native.h5adAnndata": "H5AD → AnnData",
    "native.h5adRMatrix": "H5AD → matrice R",
    "native.handle": "Identifiant de ressource",
    "native.heading": "Sorties enregistrées",
    "native.incompleteNativeComponents": "Composants natifs incomplets",
    "native.index": "Index",
    "native.indexedReferenceGenome": "Génome de référence indexé",
    "native.inputs": "Entrées",
    "native.integerRange": "{name} : saisissez un entier que ce navigateur peut représenter exactement",
    "native.jsonValueListOrObject": "Valeur, liste ou objet JSON",
    "native.latest": "Dernier",
    "native.length": "Longueur",
    "native.libraryCheckpointStateDictionary": "Dictionnaire d’état du point de contrôle de la bibliothèque",
    "native.libraryGoStudy": "GOEnrichmentStudyNS à partir des références de la bibliothèque",
    "native.loading": "Chargement…",
    "native.managedOutputFilename": "Nom du fichier de sortie géré",
    "native.member": "Membre",
    "native.model": "Modèle préentraîné",
    "native.modelFromLibrary": "Modèle de la bibliothèque",
    "native.modelOptions": "Options de construction du modèle. Sélectionnez EpiAgent_MSE ou EpiZooDI pour la reconstruction continue.",
    "native.modifiedArgument": "{name} modifié",
    "native.modifiedInput": "Entrée modifiée",
    "native.names": "Noms",
    "native.nativeDataloader": "DataLoader natif",
    "native.nativeDefault": "Valeur native par défaut",
    "native.nativeFileInput": "Entrée de fichier native",
    "native.nativeWorkspaceView": "Vue de l’espace de travail natif",
    "native.newWorkspace": "Nouvel espace de travail",
    "native.noFunctionMetadataAvailable": "Métadonnées de fonction indisponibles.",
    "native.noFunctionsAvailable": "Aucune fonction disponible.",
    "native.noInstalledPackagesAvailable": "Aucun paquet installé disponible.",
    "native.noSignature": "La signature de la fonction installée ne peut pas être inspectée.",
    "native.nullOption": "Valeur null explicite",
    "native.number": "Saisissez un nombre fini.",
    "native.numericArray": "Tableau numérique",
    "native.numpyArrayFile": "Fichier de tableau NumPy",
    "native.omitted": "Omis",
    "native.package": "Paquet",
    "native.parameterValue": "Valeur du paramètre",
    "native.parameters": "Paramètres",
    "native.partialScientificResult": "Résultat scientifique partiel",
    "native.pinnedDnabert2Tokenizer": "Segmenteur DNABERT2 à version fixée",
    "native.pinnedSeamConfiguration": "Configuration SEAM à version fixée",
    "native.populationGeneIdsAsAJsonList": "Identifiants des gènes de la population sous forme de liste JSON",
    "native.populationIds": "Identifiants des gènes de la population",
    "native.previewRows": "Lignes d’aperçu",
    "native.previewUnavailable": "Aperçu indisponible.",
    "native.producedFiles": "Fichiers produits",
    "native.rType": "Type R",
    "native.rdsRestoration": "L’environnement R installé a vérifié l’écriture et la lecture avec saveRDS/readRDS. La portabilité n’a pas été testée.",
    "native.readingFunctionMetadata": "Lecture des métadonnées de la fonction…",
    "native.readingInstalledFunctions": "Lecture des fonctions installées…",
    "native.readingInstalledPackages": "Lecture des paquets installés…",
    "native.recordedArguments": "Arguments enregistrés",
    "native.recovering": "Récupération…",
    "native.reference": "Génome de référence",
    "native.required": "Requis",
    "native.returnValue": "Valeur de retour",
    "native.run": "Exécuter la fonction",
    "native.runIdentity": "Exécution",
    "native.savedCalls": "Appels enregistrés",
    "native.seamCheckpointFromLibrary": "Point de contrôle SEAM de la bibliothèque",
    "native.selectGenome": "Choisir le génome de référence indexé",
    "native.selectGoAnnotation": "Sélectionner l’annotation GO",
    "native.selectGoOntology": "Sélectionner l’ontologie GO",
    "native.selectReferenceGenome": "Sélectionner le génome de référence…",
    "native.session": "Session",
    "native.slots": "Emplacements",
    "native.sourceBytes": "Taille de la source en octets",
    "native.sourceMime": "Type MIME de la source",
    "native.sourceSha256": "Empreinte SHA-256 de la source",
    "native.sparseMatrix": "Matrice creuse",
    "native.submitted": "Envoyé",
    "native.submittingFunction": "Envoi de l’appel de fonction…",
    "native.supplied": "Fourni",
    "native.tsvTabSeparated": "TSV (séparateur : tabulation)",
    "native.uploadedCheckpointStateDictionary": "Dictionnaire d’état du point de contrôle téléversé",
    "native.uploading": "Téléversement…",
    "native.validated": "Validé",
    "native.value": "Valeur",
    "parameterHelp.clusterCount": "Nombre de groupes transmis à la fonction native.",
    "parameterHelp.components": "Nombre de composantes principales utilisées pour construire le graphe de voisinage.",
    "parameterHelp.countingStrategy": "Choisissez de compter les fragments, les insertions ou les insertions appariées.",
    "parameterHelp.directedGraph": "Traite les arêtes du graphe comme orientées.",
    "parameterHelp.distanceMetric": "Métrique de distance utilisée pour comparer les cellules.",
    "parameterHelp.edgeWeights": "Utilise les poids des arêtes du graphe pour le regroupement.",
    "parameterHelp.hardNeighborCutoff": "Limite chaque cellule au nombre demandé de plus proches voisins.",
    "parameterHelp.iterations": "Nombre d’itérations transmis à la fonction native.",
    "parameterHelp.metricOptions": "Options propres à la métrique de distance sélectionnée.",
    "parameterHelp.neighbors": "Nombre de plus proches voisins pris en compte pour chaque cellule.",
    "parameterHelp.neighborsKey": "Clé du graphe de voisinage enregistré à utiliser.",
    "parameterHelp.neighborsMethod": "Méthode de conversion des distances entre voisins en connexions du graphe.",
    "parameterHelp.pairwiseKey": "Clé de la matrice d’adjacence par paires dans {slot}.",
    "parameterHelp.randomSeed": "Graine pour rendre les choix aléatoires reproductibles.",
    "parameterHelp.representation": "Utilisez la clé exacte de la représentation dans les données d’entrée.",
    "parameterHelp.resolution": "La résolution règle la finesse du partitionnement du graphe.",
    "parameterHelp.restrictGroups": "Limite le regroupement aux catégories sélectionnées d’un champ d’observation.",
    "parameterHelp.resultKey": "Clé des données sous laquelle la fonction enregistre son résultat.",
    "parameterHelp.returnCopy": "Demande une copie à la fonction native.",
    "preparation.addPopulation": "Ajoutez chaque population à la liste en attente, puis terminez la sélection.",
    "preparation.additionalMatrix": "matrice d’entraînement supplémentaire",
    "preparation.allCategories": "Toutes les catégories",
    "preparation.analyzeIndependently": "Analyser séparément",
    "preparation.anatomy": "Description anatomique actuelle : {anatomy}.",
    "preparation.anchorSpeciesGeneAnnotation": "annotation des gènes de l’espèce d’ancrage",
    "preparation.annotationSource": "Fournissez et identifiez le jeu de données de comptages original à annoter.",
    "preparation.associationScopes": "Fournissez les coordonnées génomiques associées aux caractères pour {scopes}.",
    "preparation.backgroundGeneIdentifierColumn": "colonne des identifiants de gènes du fond",
    "preparation.barcodeExtraction": "extraction des codes-barres",
    "preparation.barcodeRegex": "expression régulière du code-barres",
    "preparation.barcodeRegexChoice": "Extraire les codes-barres à l’aide d’une expression régulière",
    "preparation.barcodeTag": "balise du code-barres",
    "preparation.barcodeTagChoice": "Extraire les codes-barres d’une balise BAM",
    "preparation.barcodesFromMultipleSamples": "Codes-barres de plusieurs échantillons",
    "preparation.basisForTheEffectiveGenomeSize": "base de calcul de la taille effective du génome",
    "preparation.binaryAccessibility": "Accessibilité binaire (0 ou 1)",
    "preparation.ccreGroups": "Faites votre sélection pour « {label} » (un ou plusieurs choix). Chaque option indique le nombre de jetons cCRE partagés et spécifiques à l’espèce.",
    "preparation.cellGroupingField": "champ de regroupement des cellules",
    "preparation.cellSelectionHistory": "historique de sélection des cellules",
    "preparation.cellsAlreadySelectedByTheStudy": "Cellules déjà sélectionnées dans l’étude",
    "preparation.chooseOperand": "Quel choix utiliser pour « {label} » dans cette analyse ?",
    "preparation.chooseOperandForTask": "Quel champ (« {label} ») utiliser pour « {purpose} » ?",
    "preparation.chooseStep": "À quelle étape de l’analyse appliquer le réglage « {label} » ?",
    "preparation.chromosomeSizesReference": "référence des tailles de chromosomes",
    "preparation.configuredResource": "Quelle ressource scientifique configurée utiliser pour cette source ?",
    "preparation.confirmOperand": "Veuillez confirmer {value} pour {label}.",
    "preparation.contextChanged": "Le contexte scientifique enregistré est indisponible ou a changé.",
    "preparation.continueComposition": "Continuer le partitionnement et la composition",
    "preparation.continuePairs": "Continuer l’appariement des cCRE",
    "preparation.controlCoordinateConvention": "convention des coordonnées des témoins",
    "preparation.controlGroupingField": "champ de regroupement des témoins",
    "preparation.controlPopulations": "populations témoins",
    "preparation.coordinateConflict": "Les informations sur {label} sont contradictoires pour l’entrée sélectionnée. Quelle est la valeur correcte ?",
    "preparation.coordinateConvention": "convention des coordonnées",
    "preparation.crossSpeciesGeneRelationships": "relations entre gènes de différentes espèces",
    "preparation.deNovo": "Passer au transfert de novo",
    "preparation.declarationDetails": "{label} : {details}",
    "preparation.depthFiltered": "Codes-barres déjà filtrés selon le nombre de fragments",
    "preparation.dnaRecords": "enregistrements DNA",
    "preparation.effectiveGenomeSize": "taille effective du génome",
    "preparation.fragmentCounts": "Comptages de fragments",
    "preparation.geneAnnotationReference": "référence d’annotation des gènes",
    "preparation.generateUmap": "Générer une projection UMAP",
    "preparation.genomeSizeQuestion": "Quelle taille effective du génome, en bases, MACS3 doit-il utiliser pour cet assemblage et ce périmètre d’analyse ?",
    "preparation.goOperands": "Faites votre sélection pour « {label} » en vue de l’enrichissement GO (un ou plusieurs choix).",
    "preparation.groupingField": "champ de regroupement",
    "preparation.human": "Humain",
    "preparation.incompatibleRepresentation": "Le modèle demandé {method} est incompatible avec l’entrée sélectionnée ({species}). Utiliser {alternative} à la place ?",
    "preparation.inputAssembly": "assemblage du génome de référence",
    "preparation.inputMatrix": "matrice d’entrée",
    "preparation.inputMatrixQuestion": "Que représentent les valeurs de la {matrix} ?",
    "preparation.inputMatrixTfidfQuestion": "Que représentent les valeurs de la {matrix} ? Cela détermine si l’analyse applique TF-IDF ou utilise les valeurs déjà normalisées.",
    "preparation.inputOrganism": "organisme des cellules d’entrée",
    "preparation.insertionCounts": "Comptages d’insertions",
    "preparation.interrupted": "La préparation s’est interrompue avant le début de l’analyse. Votre réponse a été enregistrée.",
    "preparation.louvainClusters": "clusters de Louvain",
    "preparation.macroCcreGroups": "groupes de macro-cCRE",
    "preparation.motifOperand": "Faites votre sélection pour « {label} » en vue de l’enrichissement en motifs.",
    "preparation.mouse": "Souris",
    "preparation.nativeTfidf": "Accessibilité déjà normalisée avec le TF-IDF natif",
    "preparation.numberOfClusters": "nombre de clusters",
    "preparation.oneBasedClosed": "Indexation à partir de 1, intervalle fermé",
    "preparation.orientedGenomicWindows": "fenêtres génomiques orientées",
    "preparation.pairedInsertionCounts": "Comptages d’insertions en lecture appariée",
    "preparation.pairingDirections": "directions d’appariement",
    "preparation.partnerMatrix": "matrice de l’espèce partenaire",
    "preparation.partnerSpeciesGeneAnnotation": "annotation des gènes de l’espèce partenaire",
    "preparation.peakCounts": "Comptages par pic",
    "preparation.poolSelectedPopulations": "Regrouper les populations sélectionnées",
    "preparation.populationAnalysis": "analyse de populations",
    "preparation.populationQuestion": "Comment les codes-barres cellulaires de cette source ont-ils été sélectionnés ?",
    "preparation.predictionGenes": "Sélectionnez un ou plusieurs gènes pour des prédictions indépendantes. Chaque libellé indique le rôle du gène dans l’entraînement.",
    "preparation.previousReferenceField": "{field} · Déjà utilisé comme référence",
    "preparation.primaryPopulations": "populations principales",
    "preparation.provideOperand": "Indiquez votre choix pour « {label} » dans cette analyse.",
    "preparation.publishedGroups": "Regroupement confirmé publié (nombre de groupes : {before} → {after}).",
    "preparation.publishedGroupsAndPairs": "Regroupement confirmé publié (nombre de groupes : {before} → {after}). Les paires de macro-cCRE ont été publiées.",
    "preparation.questionStale": "Cette question a changé ou a déjà reçu une réponse.",
    "preparation.readGroupChoice": "Utiliser la balise de groupe de lectures BAM (barcode_tag=RG)",
    "preparation.referenceAnnotationField": "champ d’annotation de référence",
    "preparation.referenceGenome": "génome de référence",
    "preparation.referenceGroups": "Sélectionnez les groupes de cellules de référence à évaluer.",
    "preparation.referenceMatrix": "matrice de référence",
    "preparation.refinedGroups": "groupes affinés",
    "preparation.regulatoryCategory": "catégorie régulatrice",
    "preparation.regulatoryGroups": "groupes régulateurs",
    "preparation.representationMethod": "méthode de représentation",
    "preparation.resumeUnavailable": "Aucune préparation de cette analyse ne peut être reprise.",
    "preparation.retainedGroups": "Regroupement sélectionné conservé (nombre de groupes : {before}).",
    "preparation.retainedPairs": "Regroupement sélectionné conservé et paires de macro-cCRE publiées.",
    "preparation.scalarQuestion": "Quelle valeur utiliser pour « {label} » ?",
    "preparation.searchTraits": "Recherchez et ajoutez les caractères, puis terminez la sélection.",
    "preparation.secondCoordinates": "convention des coordonnées de la deuxième entrée",
    "preparation.secondInputGroupingField": "champ de regroupement de la deuxième entrée",
    "preparation.secondInputPopulations": "populations de la deuxième entrée",
    "preparation.selectControls": "Sélectionnez une population témoin pour chaque population principale.",
    "preparation.selectModelGroups": "Sélectionnez les groupes de cellules du modèle. Chaque groupe sera analysé avec chaque enregistrement DNA sélectionné.",
    "preparation.selectOneOrMoreLabel": "Faites votre sélection pour « {label} » (un ou plusieurs choix).",
    "preparation.selectTheGroupingField": "Sélectionnez le champ de regroupement.",
    "preparation.selectedControls": "Témoins sélectionnés",
    "preparation.selectedPopulations": "Populations sélectionnées",
    "preparation.selectedValues": "{title} : {values}",
    "preparation.sequenceAndGroupAttributions": "attributions par séquence et par groupe",
    "preparation.sequenceAndGroupPairs": "paires séquence-groupe",
    "preparation.shared": "Partagé",
    "preparation.shuffledControl": "Témoin mélangé par la méthode native",
    "preparation.skipUmap": "Ignorer l’UMAP",
    "preparation.sourceField": "champ des données source",
    "preparation.species": "espèce",
    "preparation.speciesSpecific": "Spécifique à l’espèce",
    "preparation.stateBMatrix": "matrice de l’état B",
    "preparation.studyGeneIdentifierColumn": "colonne des identifiants de gènes de l’étude",
    "preparation.summedPeakSignal": "Somme des signaux d’accessibilité des pics chevauchants",
    "preparation.tissueHelp": "Restreindre les tissus permet de cibler la recherche d’identités candidates. Si le tissu est inconnu, vous pouvez utiliser les données sur les marqueurs de tous les tissus.",
    "preparation.tissueQuestion": "Choisissez les tissus à prendre en compte pour l’annotation des types cellulaires.",
    "preparation.tissueScope": "tissus pris en compte",
    "preparation.tissueUnrestricted": "Tissu inconnu / Aucune restriction tissulaire",
    "preparation.trainedSequenceModel": "modèle de séquence entraîné",
    "preparation.trainingGenes": "Sélectionnez les perturbations à utiliser pour l’entraînement. Les effectifs indiquent le nombre de cellules mesurées. Décochez un gène pour exclure de l’entraînement toutes les cellules où il est perturbé.",
    "preparation.trainingGroups": "Sélectionnez les groupes qui contribuent à la fois aux plongements et à l’accessibilité des pics.",
    "preparation.umapQuestion": "Générer une projection UMAP ? Aucune coordonnée UMAP compatible n’a été trouvée. Souhaitez-vous calculer une projection UMAP pour la visualisation ? Cela lancera une analyse scientifique supplémentaire.",
    "preparation.unavailableControl": "Un témoin fourni ne contient aucune séquence utilisable. Choisissez une population témoin disponible ou sélectionnez explicitement les témoins mélangés par la méthode native. Pour remplacer le fichier témoin, joignez le nouveau fichier à une nouvelle demande.",
    "preparation.uncalledSample": "Un échantillon sans identification préalable des cellules",
    "preparation.ungrouped": "Utiliser l’intégralité de l’entrée sans regroupement",
    "preparation.uploadAnnotation": "Téléversez un fichier GTF ou GFF réutilisable pour {species} ({assembly}).",
    "preparation.uploadArgument": "Téléverser {argument}",
    "preparation.uploadChain": "Téléversez une chaîne liftOver réutilisable allant de {assembly} vers {destination_assembly} pour le transfert par correspondance.",
    "preparation.uploadGeneMapping": "Fichier gene_info de NCBI ou table de correspondance TSV versionnée",
    "preparation.uploadGenome": "Téléversez un fichier FASTA de référence réutilisable pour {species} ({assembly}).",
    "preparation.uploadGo": "Ajoutez une référence réutilisable au format {format} pour {species}.",
    "preparation.uploadIndexed": "Ajoutez une référence indexée pour {species} ({assembly}).",
    "preparation.uploadRelationships": "Téléversez un fichier TSV versionné décrivant les relations entre gènes de {species} et {partner_species}.",
    "preparation.validationMatrix": "matrice de validation",
    "preparation.zeroBasedHalfOpen": "Indexation à partir de 0, intervalle semi-ouvert",
    "progress.alsoRunning": "Également en cours : ",
    "progress.branch": "Branche : ",
    "progress.childSteps": "Sous-étapes natives terminées : {completed_children}",
    "progress.elapsed": "Temps écoulé : {elapsed_seconds} s",
    "progress.embeddingInference": "Extraction des représentations cellulaires",
    "progress.evaluatingReference": "Évaluation de la référence",
    "progress.failed": "Échec",
    "progress.figuresDelivered": "Figures livrées",
    "progress.inferenceCells": "{completed}/{total} cellules",
    "progress.interruptedNoAutomaticRetry": "Interruption. Aucun nouvel essai automatique.",
    "progress.iterations": "Itérations : {completed}/{total}",
    "progress.level": "Niveau {level}",
    "progress.loadingModel": "Chargement du modèle",
    "progress.mostRecentNativeOperation": "Dernière opération native : ",
    "progress.nativeOperationRunning": "Opération native en cours : ",
    "progress.nativeUnitActive": "Unité native active",
    "progress.operationId": "ID de l’opération : ",
    "progress.optimizerUpdates": "Mises à jour de l’optimiseur : {updates}",
    "progress.pending": "En attente",
    "progress.pendingBranches": "Branches en attente connues : {pending_branches}",
    "progress.preparingData": "Préparation des données",
    "progress.preparingOptimalTransport": "Préparation du transport optimal",
    "progress.ready": "Prêt",
    "progress.recordedOutcome": "Issue enregistrée : ",
    "progress.running": "En cours",
    "progress.runningOperation": "En cours : ",
    "progress.savingCheckpoint": "Enregistrement du point de contrôle",
    "progress.savingResult": "Enregistrement du résultat",
    "progress.skipped": "Ignoré",
    "progress.skippedUpdates": "Éléments ignorés : {skipped}",
    "progress.stepDetails": "Étapes d’exécution",
    "progress.stepProgress": "Progression de l’étape",
    "progress.stepsCompleted": "Étapes terminées",
    "progress.submittingRequest": "Envoi de la demande…",
    "progress.succeeded": "Réussite",
    "progress.training": "Entraînement",
    "progress.trainingFinalizing": "Itérations terminées · finalisation de l’entraînement",
    "progress.trainingIterations": "Itérations d’entraînement",
    "progress.verifyingPublication": "Vérification de la publication",
    "reasoning.high": "Élevé",
    "reasoning.low": "Faible",
    "reasoning.max": "Maximum",
    "reasoning.medium": "Moyen",
    "reasoning.none": "Aucun",
    "reasoning.xhigh": "Très élevé",
    "recent.byId": "Ouvrir par ID",
    "recent.clear": "Effacer l’historique récent",
    "recent.clearHelp": "Efface la liste dans ce navigateur. La conversation ouverte et les analyses enregistrées restent accessibles par ID.",
    "recent.hint": "Saisir un ID de session connu",
    "recent.noRecentConversations": "Aucune conversation récente",
    "results.acceptedAndEffective": "Accepté et appliqué",
    "results.acceptedArgument": "Argument accepté",
    "results.acceptedArtifact": "Artefact accepté",
    "results.additionalFiles": "Fichiers supplémentaires",
    "results.annotationHierarchy": "Hiérarchie d’annotation",
    "results.branchCoverage": "Résumé enregistré des branches. L’omission d’une branche ne prouve pas son absence. Les résultats complets restent disponibles au téléchargement.",
    "results.cellTypeComposition": "Composition en types cellulaires",
    "results.cells": "Cellules",
    "results.createdRevision": "Afficher la révision de résultat créée {revision}",
    "results.current": "Actuel",
    "results.download": "Télécharger",
    "results.earlierResult": "Résultat antérieur",
    "results.empty": "Vos résultats acceptés apparaîtront ici. Posez une question ou joignez des données dans la conversation.",
    "results.emptyPicker": "Aucun résultat pour le moment",
    "results.executionDuration": "Temps d’exécution",
    "results.executionStepsForThisRevision": "Étapes d’exécution de cette révision",
    "results.explicitValue": "Valeur explicite",
    "results.features": "Éléments mesurés",
    "results.fileAnalysis": "Résultat d’analyse compact",
    "results.fileAnnotated": "Données annotées",
    "results.fileData": "Données et tableaux scientifiques",
    "results.fileIntegrated": "Mesures d’origine avec analyse",
    "results.fileStatistics": "Résultats statistiques",
    "results.inspectField": "Sélectionnez un champ accepté pour examiner sa valeur exacte et sa provenance.",
    "results.inventoryOnly": "Inventaire uniquement",
    "results.item": "Résultat",
    "results.levelsReached": "Niveaux atteints",
    "results.loadingResults": "Chargement des résultats…",
    "results.markerActivityDotPlot": "Diagramme à points de l’activité des marqueurs",
    "results.markerActivityHeatmap": "Carte thermique de l’activité des marqueurs",
    "results.missingEvidence": "Les éléments probants acceptés sont indisponibles pour ces noms de sortie.",
    "results.missingSummary": "Résumé accepté indisponible. Les anciennes sorties détaillées restent accessibles.",
    "results.nBranches": "Nombre de branches",
    "results.noAcceptedSummaryIsAvailable": "Aucun résumé accepté n’est disponible.",
    "results.noDownloads": "Aucun fichier à télécharger pour ce résultat.",
    "results.noParametersRecordedForThisStep": "Aucun paramètre enregistré pour cette étape.",
    "results.operations": "Opérations",
    "results.parentMethods": "Les opérations antérieures figurent dans leurs résultats respectifs",
    "results.peaks": "Pics",
    "results.previewUnavailable": "Aperçu indisponible",
    "results.qcInputBarcodes": "Codes-barres en entrée du contrôle qualité",
    "results.qcMeasurements": "Mesures de contrôle qualité",
    "results.qcRetainedBarcodes": "Codes-barres retenus après contrôle qualité",
    "results.qualifications": "Portée des éléments probants et réserves techniques",
    "results.recentResult": "Résultat récent",
    "results.recordedEffectiveValue": "Valeur effective enregistrée",
    "results.recordedInvocation": "Appel enregistré",
    "results.recordedNativeDefault": "Valeur native par défaut enregistrée",
    "results.requestedRetryIfNeeded": "Demandé — réessayer si nécessaire",
    "results.resultIdentity": "Identité du résultat",
    "results.resultOutsideAvailableHistory": "Résultat hors de l’historique disponible",
    "results.retainedFittedValue": "Valeur ajustée conservée",
    "results.reusedActivity": "Gene Activity acceptée sur les coordonnées UMAP réutilisées, sans ajustement ni normalisation supplémentaire. L’activité dérivée de l’accessibilité ne mesure pas l’expression RNA et ne constitue pas une validation indépendante.",
    "results.sameResult": "Même résultat",
    "results.seeAcceptedFieldsInDetails": "Le rapport de preuves liste les champs acceptés disponibles.",
    "results.selectedByAgent": "Sélectionné par Agent",
    "results.selectedByAsw": "Sélectionné par ASW",
    "results.sharedCount": "Nombre de sorties acceptées documentées : {count}. Sources : {sources}. Des effectifs égaux ne suffisent pas à établir qu’il s’agit des mêmes cellules.",
    "results.sourceRuns": "Exécutions sources",
    "results.structuredAcceptedRecords": "Enregistrements structurés acceptés",
    "results.summary": "Résumé",
    "results.summaryBounded": "Le résumé est omis dans cette vue. Le rapport de preuves liste les champs acceptés disponibles.",
    "results.terminalPopulations": "Populations terminales",
    "results.theRegisteredInput": "l’entrée enregistrée",
    "results.title": "Résultats",
    "results.umapCategoricalField": "UMAP · champ catégoriel",
    "results.umapCellTypeAnnotation": "UMAP · annotation des types cellulaires",
    "results.umapClusters": "UMAP · clusters",
    "results.umapCoordinates": "Coordonnées UMAP",
    "results.umapMarkerActivity": "UMAP · activité des marqueurs",
    "results.viewRevision": "Afficher la révision {revision}",
    "selection.acceptAgentProposal": "Accepter la proposition d’Agent",
    "selection.add": "Ajouter",
    "selection.addOrMove": "Ajouter ou déplacer",
    "selection.agentProposal": "Proposition d’Agent",
    "selection.agentRationale": "Justification d’Agent",
    "selection.associations": "Associations",
    "selection.category": "Catégorie",
    "selection.centroidCosine": "Similarité cosinus des centroïdes",
    "selection.chooseACluster": "Choisir un cluster",
    "selection.chooseAClusterToAddOrMove": "Choisir un cluster à ajouter ou déplacer",
    "selection.chooseValue": "Choisir une valeur",
    "selection.citedObservations": "Observations citées",
    "selection.confirmEditedGrouping": "Confirmer le regroupement modifié",
    "selection.downloadReviewedEvidence": "Télécharger les éléments probants examinés",
    "selection.exact": "Exact",
    "selection.finalGroupName": "Nom final du groupe",
    "selection.finish": "Terminer",
    "selection.giveEachGroupADistinctNameAndAt": "Attribuez à chaque groupe un nom distinct et au moins un cluster.",
    "selection.group": "Groupe",
    "selection.groups": "Groupes",
    "selection.includeDescendants": "Inclure les descendants",
    "selection.independentClusters": "Clusters indépendants",
    "selection.keepCurrentGrouping": "Conserver le regroupement actuel",
    "selection.loadMore": "Charger la suite",
    "selection.mappedLoci": "Loci mis en correspondance",
    "selection.newGroup": "Nouveau groupe",
    "selection.noMatchingTraits": "Aucun caractère correspondant",
    "selection.none": "Aucun",
    "selection.normalizedGraphWeight": "Poids normalisé du graphe",
    "selection.originalAgentRationale": "Justification initiale d’Agent",
    "selection.removeCluster": "Retirer le cluster",
    "selection.removeGroup": "Retirer le groupe",
    "selection.researcherEditedMembership": "Appartenance aux groupes modifiée par le chercheur",
    "selection.researcherEdits": "Modifications du chercheur",
    "selection.restoreAgentProposal": "Rétablir la proposition d’Agent",
    "selection.search": "Rechercher",
    "selection.searchTraits": "Rechercher des caractères",
    "selection.species": "Espèce",
    "selection.studies": "Études",
    "selection.umapCentroidDistance": "Distance entre centroïdes UMAP",
    "sequence.alignedAttribution": "Attribution alignée",
    "sequence.alignedGroups": "Groupes alignés",
    "sequence.alignedSequenceSegment": "Segment de séquence aligné",
    "sequence.attribution": "Attribution",
    "sequence.attributionAndCandidateWindows": "Attribution et fenêtres candidates",
    "sequence.candidateOverview": "Vue d’ensemble des candidats",
    "sequence.candidateWindow": "Fenêtre candidate",
    "sequence.cellGroup": "Groupe de cellules",
    "sequence.dnaRecord": "Enregistrement DNA",
    "sequence.downloadNativeAlignment": "Télécharger l’alignement natif",
    "sequence.downloadPng": "Télécharger le PNG",
    "sequence.eValue": "Valeur E",
    "sequence.individualScale": "Échelle verticale individuelle. Les valeurs conservent leur signe et leur amplitude enregistrés.",
    "sequence.loadingAcceptedSequenceResults": "Chargement des résultats de séquence acceptés…",
    "sequence.missingDetail": "Les détails de séquence acceptés sont indisponibles.",
    "sequence.motifMatches": "Correspondances de motifs",
    "sequence.nativeReportOrder": "Ordre du rapport natif",
    "sequence.nativeTomtomAlignment": "alignement natif Tomtom",
    "sequence.negative": "Négatif",
    "sequence.next": "Suivant",
    "sequence.nextCandidates": "Candidats suivants",
    "sequence.nextOverview": "Vue d’ensemble suivante",
    "sequence.noMatches": "Aucune correspondance n’a satisfait au critère de signalement enregistré pour ce candidat.",
    "sequence.noPeaks": "Aucun pic candidat informatif n’a été publié pour ce profil.",
    "sequence.optimalOffset": "Décalage optimal",
    "sequence.overlap": "Chevauchement",
    "sequence.pValue": "Valeur p",
    "sequence.positive": "Positif",
    "sequence.previous": "Précédent",
    "sequence.previousCandidates": "Candidats précédents",
    "sequence.previousOverview": "Vue d’ensemble précédente",
    "sequence.qValue": "Valeur Q",
    "sequence.rebuildView": "Reconstruire la vue",
    "sequence.regulatorySequenceResults": "Résultats sur les séquences régulatrices",
    "sequence.reportedMatches": "correspondances signalées",
    "sequence.reportingRule": "Critère de signalement",
    "sequence.rowsReportMotifSimilarityPEAndQ": "Les lignes indiquent la similarité des motifs. Les valeurs P, E et Q décrivent le soutien statistique à la correspondance. La liaison et l’activité régulatrice nécessitent des preuves expérimentales.",
    "sequence.sharedScale": "Les groupes partagent une échelle verticale et un axe de séquence aligné. Choisissez un groupe pour afficher son échelle individuelle.",
    "sequence.tfAndAccession": "Facteur de transcription et numéro d’accession",
    "sequence.thisSavedFigureIsUnavailable": "Cette figure enregistrée est indisponible.",
    "sequence.tomtomOrientation": "Orientation Tomtom",
    "sequence.window": "Fenêtre",
    "status.analysisCompleted": "Analyse terminée",
    "status.analysisCompletedHistoricalResult": "Analyse terminée · Résultat historique",
    "status.analysisFailed": "Échec de l’analyse",
    "status.analysisInProgress": "Analyse en cours",
    "status.answerAvailable": "Réponse disponible",
    "status.answerUnavailable": "Réponse indisponible",
    "status.cancelled": "Annulé",
    "status.interrupted": "Interrompu",
    "status.planPrepared": "Plan préparé",
    "status.planning": "Planification",
    "status.preparingResponse": "Préparation de la réponse…",
    "status.preparingResults": "Analyse terminée. Préparation des résultats et de l’explication.",
    "status.readyForExecution": "Prêt pour l’exécution",
    "status.requestFailedBeforeAnalysisStarted": "Échec de la demande avant le lancement de l’analyse",
    "status.requestReceived": "Demande reçue",
    "status.resultUnavailable": "Résultat indisponible",
    "status.revisionSelected": "Révision sélectionnée",
    "status.savedProgressRequiresRecovery": "L’avancement enregistré doit être récupéré",
    "status.unavailable": "Indisponible",
    "summary.field.adjustedRandIndex": "ARI",
    "summary.field.ampSkippedUpdates": "Mises à jour ignorées par AMP",
    "summary.field.assignmentRate": "Taux d’affectation",
    "summary.field.averageMethod": "Calcul de la moyenne",
    "summary.field.cellOrderPreserved": "Ordre des cellules préservé",
    "summary.field.checkpointOptimizerUpdates": "Mises à jour réussies de l’optimiseur pendant l’entraînement du point de contrôle",
    "summary.field.classifierAmpSkippedUpdates": "Mises à jour du classifieur ignorées par AMP",
    "summary.field.classifierOptimizerUpdates": "Mises à jour réussies de l’optimiseur du classifieur",
    "summary.field.completeness": "Exhaustivité",
    "summary.field.density": "Densité",
    "summary.field.embeddingDim": "Dimensions de la représentation",
    "summary.field.executedIterations": "Itérations d’entraînement effectuées",
    "summary.field.homogeneity": "Homogénéité",
    "summary.field.mappedFraction": "Fraction mise en correspondance",
    "summary.field.measurement": "Mesure scientifique",
    "summary.field.metricBackend": "Moteur de calcul des métriques",
    "summary.field.modelState": "État d’entraînement du modèle",
    "summary.field.nConditions": "Conditions",
    "summary.field.nEvaluatedCells": "Cellules évaluées",
    "summary.field.nFeatures": "Caractéristiques",
    "summary.field.nGroups": "Groupes",
    "summary.field.nLists": "Listes soumises",
    "summary.field.nNeighbors": "Voisins",
    "summary.field.nPeaks": "Pics",
    "summary.field.nPredictedClusters": "Groupes prédits",
    "summary.field.nReferenceCategories": "Catégories de référence",
    "summary.field.nReferenceClasses": "Classes de référence",
    "summary.field.nReported": "Enregistrements rapportés",
    "summary.field.nSequences": "Séquences",
    "summary.field.nTests": "Tests demandés",
    "summary.field.nValidTests": "Tests valides",
    "summary.field.nnz": "Entrées non nulles",
    "summary.field.normalizedMutualInformation": "NMI",
    "summary.field.optimizerUpdates": "Mises à jour réussies de l’optimiseur",
    "summary.field.preparation": "Préparation de l’entrée du modèle",
    "summary.field.referenceCategoryCount": "Catégories de référence observées",
    "summary.field.requestedIterations": "Itérations d’entraînement demandées",
    "summary.field.species": "Espèce",
    "summary.field.targetMatched": "Objectif atteint",
    "summary.field.vMeasure": "V-measure",
    "summary.value.averageMethod.arithmetic": "Moyenne arithmétique",
    "summary.value.modelState.fineTuned": "Affiné",
    "summary.value.modelState.initialized": "Initialisé",
    "summary.value.modelState.posttrained": "Post-entraîné",
    "summary.value.modelState.pretrained": "Préentraîné",
    "summary.value.preparation.fragmentOverlapCounts": "Comptages de chevauchements de fragments",
    "summary.value.preparation.orderedCcreMatrix": "Matrice de cCRE ordonnée",
    "summary.value.preparation.reorderedCcreMatrix": "Matrice de cCRE réordonnée",
    "task.analysis": "Analyse scientifique",
    "task.analyzeGoEnrichment": "Enrichissement de Gene Ontology",
    "task.analyzeGwasEnrichment": "Enrichissement des loci associés de GWAS",
    "task.analyzeMotifEnrichment": "Découverte et enrichissement de motifs",
    "task.analyzeTfTargetEnrichment": "Enrichissement des cibles de facteurs de transcription",
    "task.buildReplicatePseudobulk": "Pseudobulk par réplicat",
    "task.buildScatacCellByFeatures": "Matrice de caractéristiques régulatrices",
    "task.callScatacPeaks": "Pics accessibles",
    "task.clustering": "Clustering",
    "task.clusteringUmap": "Clustering et UMAP",
    "task.computeScatacQc": "Contrôle qualité scATAC",
    "task.differentialAccessibility": "Accessibilité différentielle",
    "task.evaluateCellClustering": "Évaluation du clustering",
    "task.evaluateCellPredictions": "Évaluation des prédictions cellulaires",
    "task.extractCellEmbeddings": "Plongements cellulaires",
    "task.fineTuneFoundationModel": "Entraînement du modèle",
    "task.imputeAccessibility": "Imputation de l’accessibilité",
    "task.inspectScatac": "Inspection du jeu de données",
    "task.inspectScatacFragments": "Inspection des fragments",
    "task.nativeFunction": "Fonction {package}",
    "task.predictCellTypes": "Prédictions des types cellulaires",
    "task.prepareScatacFragments": "Préparation des fragments",
    "task.transferCellLabels": "Transfert des étiquettes cellulaires",
    "toolbar.automatic": "Automatique",
    "toolbar.dark": "Passer à l’apparence sombre",
    "toolbar.language": "Langue",
    "toolbar.light": "Passer à l’apparence claire",
    "toolbar.mode": "Mode d’Agent",
    "toolbar.model": "Modèle de conversation",
    "toolbar.new": "Nouvelle conversation",
    "toolbar.reasoning": "Effort de raisonnement",
    "toolbar.recent": "Récentes",
    "workspace.aUsefulLabelForThisLibrary": "Un libellé descriptif pour cette bibliothèque",
    "workspace.acceptedFieldDetails": "Champ accepté (détails)",
    "workspace.addAnotherInput": "Ajouter une autre entrée",
    "workspace.advancedFileRegistration": "Enregistrement avancé de fichiers",
    "workspace.askAgent": "Interroger Agent",
    "workspace.attachFiles": "Joindre des fichiers",
    "workspace.bamDefaultSuffix": " (BAM par défaut)",
    "workspace.browseAResult": "Parcourir un résultat",
    "workspace.cancelTurn": "Annuler le tour de conversation",
    "workspace.close": "Fermer",
    "workspace.configuredResources": "Ressources configurées",
    "workspace.conversationAndMessageComposer": "Conversation et zone de rédaction",
    "workspace.conversationMessages": "Messages de la conversation",
    "workspace.createASessionOrReopenOneToBegin": "Créez une session ou rouvrez-en une pour commencer.",
    "workspace.default": " (par défaut)",
    "workspace.detailSection": "Rubrique détaillée",
    "workspace.detailedEvidence": "Éléments probants détaillés",
    "workspace.eG001": "p. ex. 001",
    "workspace.enterForANewLineCtrlEnterTo": "Entrée pour un saut de ligne · Ctrl / ⌘ + Entrée pour envoyer",
    "workspace.exactCategoricalField": "Champ catégoriel exact",
    "workspace.exactSubjectId": "ID exact du sujet",
    "workspace.fileTransferProgress": "Progression du transfert de fichier",
    "workspace.forAContingencyTable": "Pour une table de contingence",
    "workspace.fragmentDefaultSuffix": " (fragments par défaut)",
    "workspace.inputsAndDeclarations": "Entrées et déclarations",
    "workspace.loadEarlierMessages": "Charger les messages antérieurs",
    "workspace.loadingFigure": "Chargement de la figure…",
    "workspace.loadingModelChoices": "Chargement des modèles disponibles…",
    "workspace.maximumRecords": "Nombre maximal d’enregistrements",
    "workspace.messageAttachments": "Pièces jointes au message",
    "workspace.methodsParameters": "Méthodes et paramètres",
    "workspace.oneExplicitlyDeclaredLibrary": "Une bibliothèque explicitement déclarée",
    "workspace.recentConversationsThisBrowser": "Conversations récentes · ce navigateur",
    "workspace.recordOffset": "Décalage dans les enregistrements",
    "workspace.registeredInput": "Entrée enregistrée",
    "workspace.reopen": "Rouvrir",
    "workspace.resizePanes": "Ajuster la largeur des volets",
    "workspace.retrySameSubmission": "Réessayer le même envoi",
    "workspace.reusableReferences": "Références réutilisables",
    "workspace.secondAcceptedResult": "Deuxième résultat accepté",
    "workspace.secondCategoricalField": "Deuxième champ catégoriel",
    "workspace.selectAcceptedInputs": "Sélectionnez les résultats acceptés requis pour cette demande, puis décrivez votre tâche.",
    "workspace.selectedInputOrder": "Ordre des entrées sélectionnées",
    "workspace.showSupportedDetail": "Afficher les détails disponibles",
    "workspace.stepProvenance": "Provenance de l’étape",
    "workspace.subjectWhenRequired": "Sujet, si nécessaire",
    "workspace.supportedDetailedEvidence": "Éléments probants détaillés disponibles",
    "workspace.title": "Agent — Espace de recherche",
    "workspace.useAcceptedResultsAsInputs": "Utiliser des résultats acceptés comme entrées",
    "workspace.useRegisteredInputs": "Utiliser des entrées enregistrées",
    "workspace.workspaceView": "Vue de l’espace de travail",
    "workspace.writeARequest": "Rédiger une demande"
  },
  "ja": {
    "action.cancel": "キャンセル",
    "action.done": "完了",
    "action.send": "送信",
    "attachment.aR1R2BarcodeR3": "A：R1 + R2 バーコード + R3",
    "attachment.addAReferenceGenome": "参照ゲノムを追加",
    "attachment.addAReusableLiftoverChain": "再利用できる liftOver チェーンを追加",
    "attachment.addGeneIdentifierMapping": "遺伝子識別子の対応表を追加",
    "attachment.addGoAnnotations": "GO アノテーションを追加",
    "attachment.addGoOntology": "GO オントロジーを追加",
    "attachment.addReferenceFasta": "参照 FASTA を追加",
    "attachment.addReusableGeneAnnotation": "再利用できる遺伝子アノテーションを追加",
    "attachment.addReusableGeneRelationships": "再利用できる遺伝子間関係を追加",
    "attachment.addSelected": "選択したファイルを追加",
    "attachment.bR1R2I2Barcode": "B：R1 + R2 + I2 バーコード",
    "attachment.bamChoice": "設定済みの BAM 入力を選択",
    "attachment.bamDefault": "明示的に設定された BAM コンテキストを使用",
    "attachment.bamHelp": "この BAM の処理方法を記述してください。必要な入力が不足している場合は、解析前に確認します。",
    "attachment.cellGroupingTsvCellIdGroup": "細胞グループの TSV（cell_id, group）",
    "attachment.cellGroups": "細胞グループ",
    "attachment.changedReference": "保留中の参照データの要求が変更されました。質問を開き直してください。",
    "attachment.checking": "宣言されたファイルを確認し、ライブラリを完成させています…",
    "attachment.choose": "ファイルを選択",
    "attachment.chooseASupportedLayout": "対応するレイアウトを選択",
    "attachment.chooseChain": "チェーンを選択",
    "attachment.chooseFasta": "FASTA を選択",
    "attachment.chooseFileToRegister": "登録するファイルを選択",
    "attachment.chooseGene2GoFile": "gene2go ファイルを選択",
    "attachment.chooseGtfOrGff": "GTF または GFF を選択",
    "attachment.chooseMappingFile": "対応表ファイルを選択",
    "attachment.chooseOboFile": "OBO ファイルを選択",
    "attachment.chooseRelationshipsTsv": "関係を記録した TSV を選択",
    "attachment.chooseTheEncoding": "エンコーディングを選択",
    "attachment.chooseTheReadRole": "リードの役割を選択",
    "attachment.chooseUploaded": "アップロード済みファイルを選択",
    "attachment.chunk": "チャンク",
    "attachment.completeFastqLibrary": "FASTQ ライブラリの構成を完了",
    "attachment.completedLibraryLabel": "完成したライブラリのラベル",
    "attachment.completingLibrary": "ライブラリの構成を完了しています…",
    "attachment.configuredHint": "アップロードしたソースに使う設定済み入力または宣言を選択してください。",
    "attachment.declareFastq": "アップロード前に各ファイルの役割とエンコーディングを宣言してください。役割はファイル名からは決まりません。レーンとチャンクごとに必要な役割のファイルをすべてアップロードしてください。オプションの I1 にも対応しています。登録済みファイルを置き換えるには、新しいライブラリ名を宣言します。",
    "attachment.eligibilityNotice": "ファイルはこのメッセージに添付されます。アップロードだけでは、ファイルの適格性は確認されず、解析も完了しません。",
    "attachment.emptyQueue": "アップロード待ちのファイルはありません。添付なしでもメッセージを送信できます。",
    "attachment.externalFragments": "外部フラグメント",
    "attachment.failedRetry": "アップロードできませんでした。このファイルを再試行してください。",
    "attachment.fastaIndex": "FAI インデックス（任意、省略時に生成）",
    "attachment.fastqChoice": "設定済みの FASTQ 入力を選択",
    "attachment.fastqDefault": "明示的に設定された FASTQ コンテキストを使用",
    "attachment.fastqHelp": "この FASTQ ライブラリの処理方法を記述してください。必要な参照データとバーコードは解析によって異なります。",
    "attachment.fastqLibrary": "FASTQ ライブラリ",
    "attachment.fileCountLimit": "メッセージごとに最大16ファイル",
    "attachment.fileEncoding": "ファイルのエンコーディング",
    "attachment.fileLimits": "メッセージごとに最大16ファイル · 1ファイルあたり {size}",
    "attachment.fileRegistered": "{name} · {role} · 登録済み",
    "attachment.fileSelected": "{file} · 選択済み。要求を送信する前に、このファイルをアップロードしてください。",
    "attachment.fileTypeToRegister": "登録するファイルの種類",
    "attachment.files": "ファイル",
    "attachment.fragmentChoice": "承認済みのフラグメント宣言を選択",
    "attachment.fragmentDefault": "明示的に設定されたフラグメントの既定値を使用",
    "attachment.fragmentHelp": "参照データ、ソースプロファイル、名前空間を含む承認済みのフラグメント宣言一式を選択してください。不足している前提条件は、要求の送信時に表示されます。",
    "attachment.fragments": "フラグメント",
    "attachment.gzipFastq": "gzip 圧縮 FASTQ",
    "attachment.h5adMatrix": "H5AD 行列",
    "attachment.help": "ファイルを添付するか、登録済みの入力を選択してください。アップロードしても解析は開始されません。",
    "attachment.i1OptionalIndex": "I1（任意のインデックス）",
    "attachment.i2BarcodeLayoutB": "I2（バーコード、レイアウト B）",
    "attachment.indexedFragments": "フラグメント + TBI",
    "attachment.inputRoles": "選択した各入力の用途を記述してください。関連する設定は、構成済みの入力から取得できる場合があります。",
    "attachment.interrupted": "アップロードが中断されました。登録を復旧するには、同じファイルで再試行してください。",
    "attachment.interruptedRetry": "アップロードが中断されました。このファイルを再試行してください。",
    "attachment.lane": "レーン",
    "attachment.libraryName": "ライブラリ名",
    "attachment.libraryReady": "{name} · ライブラリを登録しました。メッセージに解析内容を記述してください。フラグメントの生成には適格性を確認したコンテキストが必要です。",
    "attachment.libraryUnselected": "{name} · ライブラリは登録済みですが未選択です。このライブラリを選ぶには、現在の入力の選択を解除してください。",
    "attachment.limit": "このサーバーの1ファイルあたりの上限 {limit} を超えています。ファイルを削除するか、管理者に上限の引き上げを依頼してから再試行してください。",
    "attachment.memberIdentity": "{name} · {library} · {role} · レーン {lane} / チャンク {chunk}",
    "attachment.memberReady": "{name} · 構成ファイルを登録しました。宣言した残りの役割のファイルをアップロードしてから、FASTQ ライブラリの構成を完了してください。",
    "attachment.missingSubmission": "保存されたターンが見つかりませんでした。続けるにはセッションを開き直してください。",
    "attachment.mixedInputs": "新しい H5AD 添付ファイルと以前選択した入力が混在しています。送信前に、以前の入力の選択を解除するか、新しい H5AD 添付ファイルを削除してください。",
    "attachment.ncbiTaxonomyIdForANewSpecies": "新しい生物種の NCBI taxonomy ID",
    "attachment.noRetained": "このセッションで利用できるアップロード済みファイルはありません。",
    "attachment.noStructuredInputs": "構造化入力なし",
    "attachment.noUploadedInputSelected": "アップロード済みの入力が未選択です",
    "attachment.orderedInputs": "順番に入力を選択し、メッセージに各入力の役割を記述してください。H5AD または正確なグループ対応表の TSV を最大8ファイル選択できます。入力を選択しても解析は開始されません。",
    "attachment.pairedTbiIndexOptional": "対応する TBI インデックス（任意）",
    "attachment.parameterScope": "値と、その値を適用する操作を指定してください。",
    "attachment.plainFastq": "非圧縮 FASTQ",
    "attachment.progress": "{file} のアップロード進捗",
    "attachment.r1Genomic": "R1（ゲノムリード）",
    "attachment.r2ABarcodeBGenomic": "R2（A：バーコード / B：ゲノムリード）",
    "attachment.r3GenomicLayoutA": "R3（ゲノムリード、レイアウト A）",
    "attachment.readLayout": "リードのレイアウト",
    "attachment.refreshLost": "再読み込み後は転送を再開できません。ファイルを削除して選択し直してください。",
    "attachment.registered": "{name} · 登録済み。Agent に依頼する内容を記述して、メッセージを送信してください。",
    "attachment.registeredEligibility": "アップロード済み · 適格性は解析時に確認",
    "attachment.registeredInputs": "登録済みの入力",
    "attachment.registeredUnselected": "{name} · 登録済みですが未選択です。このファイルを選ぶには、現在の入力の選択を解除してください。",
    "attachment.registering": "転送が完了しました。登録を待っています…",
    "attachment.registrationFailed": "ファイルを登録できませんでした。",
    "attachment.remove": "削除",
    "attachment.removeAttachment": "添付ファイルを削除",
    "attachment.removeFile": "ファイルを削除",
    "attachment.removeIndex": "インデックスを削除",
    "attachment.removeSelected": "選択した入力から {name} を除外",
    "attachment.reopenReference": "保留中の参照データの要求を開き直してください。",
    "attachment.requestRejected": "要求が拒否されました",
    "attachment.retry": "再試行",
    "attachment.retryUpload": "アップロードを再試行",
    "attachment.roleOfTheNextFile": "次のファイルの役割",
    "attachment.scatacSeqBam": "scATAC-seq BAM",
    "attachment.scatacSeqFastqLibrary": "scATAC-seq FASTQ ライブラリ",
    "attachment.selectLibraryMembers": "宣言した1つのライブラリの登録済み構成ファイルを選択してください。会話の要求に使用する前に、ライブラリの構成を完了してください。",
    "attachment.serverUploadsDisabled": "このサーバーではファイルのアップロードが設定されていません。",
    "attachment.share": "今後の研究室での解析用に共有",
    "attachment.shared": "共有ライブラリで利用可能",
    "attachment.sharedDisabled": "共有参照ライブラリが設定されていません。",
    "attachment.sharedEmpty": "このセッションには再利用できる参照データがまだありません。",
    "attachment.sharedOpen": "参照データを表示するにはセッションを開いてください。",
    "attachment.sharedReferenceHelp": "アップロードした参照データは非公開です。研究室の他の利用者に今後の解析で使ってもらいたい参照データのみ共有してください。実験データセットが共有ライブラリに追加されることはありません。",
    "attachment.sourceSelected": "{files} · 選択済み。要求を送信する前にこのソースをアップロードしてください。",
    "attachment.title": "データを添付",
    "attachment.tooMany": "1件のメッセージには最大16ファイルを添付できます。追加する前にファイルを削除してください。",
    "attachment.transferCompleteRegistering": "転送完了 · 登録中…",
    "attachment.unavailable": "このサーバーでは添付ファイルを利用できません。",
    "attachment.unconfirmed": "この添付ファイルを確認できません。セッションを開き直して再試行するか、添付ファイルを削除してください。",
    "attachment.unknownSubmission": "送信状況を確認できません。同じ内容で再試行するか、セッションを開き直してください。",
    "attachment.unreadable": "アップロードの応答を読み取れませんでした。登録を復旧するには、同じファイルで再試行してください。",
    "attachment.unspecified": "未指定",
    "attachment.upload": "アップロード",
    "attachment.uploadFailed": "アップロード失敗",
    "attachment.uploadGeneIdentifierMapping": "遺伝子識別子の対応表をアップロード",
    "attachment.uploadGoAnnotations": "GO アノテーションをアップロード",
    "attachment.uploadGoOntology": "GO オントロジーをアップロード",
    "attachment.uploadNewFiles": "新しいファイルをアップロード",
    "attachment.uploadProgress": "{file} をアップロード中 · {percent}%",
    "attachment.uploadReusableGeneAnnotation": "再利用できる遺伝子アノテーションをアップロード",
    "attachment.uploadReusableGeneRelationships": "再利用できる遺伝子間関係をアップロード",
    "attachment.uploadReusableLiftoverChain": "再利用できる liftOver チェーンをアップロード",
    "attachment.uploadReusableReferenceFasta": "再利用できる参照 FASTA をアップロード",
    "attachment.uploadStart": "{file} をアップロードしています…",
    "attachment.uploading": "アップロード中",
    "attachment.verifyReference": "参照データをアップロードしました。選択した科学リソースを検証しています…",
    "attachment.waitForUploads": "アップロードが完了するまでお待ちください。失敗したファイルは送信前に再試行するか、削除してください。",
    "attachment.waitingToUpload": "アップロード待ち",
    "clarification.continue": "確認して続行",
    "clarification.correct": "情報を訂正",
    "clarification.pending": "追加の確認が必要です",
    "clarification.plotField": "この図の色分けに使用する観測フィールドを選択してください。",
    "clarification.plotFieldCount": "{field}（観測カテゴリ数 {count}）",
    "clarification.previousReference": "以前に参照として使用",
    "clarification.provideDetails": "追加情報が必要です",
    "clarification.roleFile": "{role} ファイル",
    "clustering.actualCount": "実際のクラスター数",
    "clustering.aswStrategy": "ASW による選択",
    "clustering.binarySearch": "二分探索",
    "clustering.candidate": "保存された候補",
    "clustering.candidateAccepted": "保存された候補を採用しました",
    "clustering.candidateLabel": "{count} クラスター · 解像度 {resolution}",
    "clustering.conflictQuestion": "どのクラスタリング設定を使いますか？",
    "clustering.countSource": "目標数の指定方法",
    "clustering.directCount": "ネイティブのクラスター数を直接指定",
    "clustering.explicitCount": "指定した数を使う",
    "clustering.explicitSettings": "指定されたネイティブ設定を使う",
    "clustering.fixedCount": "固定クラスター数",
    "clustering.fixedResolution": "固定解像度",
    "clustering.lowerResolution": "解像度の下限",
    "clustering.matchStatus": "一致状況",
    "clustering.matched": "完全一致",
    "clustering.maxTrials": "最大試行回数",
    "clustering.nativeDefaults": "ネイティブの既定値",
    "clustering.observedCategories": "カテゴリ数 {count}",
    "clustering.recordedValue": "記録値 {value}",
    "clustering.referenceCount": "観測された参照カテゴリを数える",
    "clustering.referenceField": "参照ラベルのフィールド",
    "clustering.referenceQuestion": "どの参照ラベルのフィールドで目標数を決定しますか？各フィールドの横に観測されたカテゴリ数が表示されます。",
    "clustering.selectedResolution": "選択した解像度",
    "clustering.strategy": "クラスタリングのパラメーター選択",
    "clustering.targetCount": "目標クラスター数",
    "clustering.targetStrategy": "目標クラスター数の探索",
    "clustering.trials": "探索の試行回数",
    "clustering.unmatched": "完全一致は見つかりませんでした",
    "clustering.upperResolution": "解像度の上限",
    "composer.hint": "解析内容を記述するか、結果について質問するか、Agent の質問に回答してください…",
    "composer.keyboardHelp": "Enter で送信 · Shift+Enter で改行",
    "composer.resizeHeight": "メッセージ入力欄の高さを調整",
    "conversation.acceptedContinuation": "継続後の結果を受理しました。以前の中断通知は過去の試行に関するものです。",
    "conversation.attachAFile": "ファイルを添付",
    "conversation.attachedToThisRequest": "この要求に添付",
    "conversation.awaitingInputSelection": "入力の選択待ち",
    "conversation.checkpoint": "記録された基準リビジョン：{revision} · 世代：{generation}",
    "conversation.chooseATissueScope": "組織の範囲を選択",
    "conversation.chooseFile": "ファイルを選択",
    "conversation.continueFromThisResult": "この結果から続ける",
    "conversation.emptyHistory": "まだ履歴はありません。",
    "conversation.exactCitations": "正確な引用元",
    "conversation.explanation": "説明",
    "conversation.missingTargets": "このターンの結果参照の詳細は保存されていません。",
    "conversation.modelProfile": "モデルは、このターンに記録されたプロファイルで特定されます。",
    "conversation.no": "いいえ",
    "conversation.noneSpecified": "指定なし",
    "conversation.notUsedByThisRequest": "この要求では未使用",
    "conversation.openingWorkspace": "ワークスペースを開いています…",
    "conversation.output": "出力",
    "conversation.readyToRun": "解析の準備ができました。続行するには解析を開始してください。",
    "conversation.recoverSavedProgress": "保存された進捗を復旧",
    "conversation.recoveringSavedProgress": "保存された進捗を復旧しています…",
    "conversation.refreshAnalysisInputs": "利用可能な入力を更新",
    "conversation.researcher": "あなた",
    "conversation.resultReference": "参照した結果",
    "conversation.resumeAnalysis": "解析を再開",
    "conversation.revision": "リビジョン",
    "conversation.runPreparedAnalysis": "準備済みの解析を実行",
    "conversation.savedResponse": "保存された応答",
    "conversation.selectedForAnalysis": "解析対象に選択済み",
    "conversation.startWithYourDataOrAQuestion": "データや質問から始めましょう。",
    "conversation.subject": "対象",
    "conversation.title": "会話",
    "conversation.turn": "ターン",
    "conversation.turnDetails": "ターンの詳細",
    "conversation.turnHistory": "ターン履歴",
    "conversation.unusedAttachments": "この要求で使用しなかった添付ファイルがあります",
    "conversation.useThisFile": "このファイルを使用",
    "conversation.useUploadedFiles": "アップロード済みファイルを使用",
    "conversation.usedInTheAcceptedAnalysis": "受理された解析で使用",
    "conversation.viewResultDetails": "結果の詳細を表示",
    "conversation.welcomeHelp": "ファイルを添付するか、調べたいことを記述してください。",
    "conversation.yes": "はい",
    "downloadError.compact": "統合エクスポートを利用できない場合も、コンパクトな結果を引き続き使用できます。",
    "downloadError.heading": "ダウンロードを準備できませんでした",
    "downloadError.retry": "解析タブに戻り、ダウンロードを再試行してください。受理された科学的結果は引き続き利用できます。",
    "downloadError.title": "解析ファイルのダウンロード",
    "downloads.png": "元の PNG をダウンロード",
    "editor.advancedParameters": "詳細パラメーター",
    "editor.annotationMethod": "アノテーション手法",
    "editor.applyAndContinue": "適用して続行",
    "editor.boolean": "ブール値",
    "editor.cellTypeAnnotation": "細胞型アノテーション",
    "editor.choice": "選択肢",
    "editor.chooseFunction": "この値を適用する関数を選択",
    "editor.chooseTrueOrFalse": "true または false を選んでください。",
    "editor.cluster": "クラスター",
    "editor.enterAJsonArray": "JSON 配列を入力してください。",
    "editor.enterAJsonObject": "JSON オブジェクトを入力してください。",
    "editor.enterAValueOfAtLeastMinimum": "{minimum} 以上の値を入力してください。",
    "editor.enterCommaSeparatedNumbers": "数値をコンマ区切りで入力してください。",
    "editor.functionRequested": "要求されたネイティブ関数",
    "editor.functionRequired": "このパラメーターに対応する要求済みのネイティブ関数を選択してください。",
    "editor.geneActivityFunction": "Gene Activity 関数",
    "editor.geneActivityUseX": "Gene Activity の use_x",
    "editor.jsonArray": "JSON 配列",
    "editor.jsonObject": "JSON オブジェクト",
    "editor.keepRecorded": "{name} を入力するか、記録された値をそのまま使用してください。",
    "editor.markerReference": "マーカー参照データ",
    "editor.maximumAnnotationDepth": "アノテーションの最大深度",
    "editor.noChanges": "実行する前に少なくとも1つのパラメーターを変更してください。",
    "editor.noParams": "このステップには調整可能なパラメーターがありません。",
    "editor.number": "数値",
    "editor.numberList": "数値リスト",
    "editor.numberOrText": "数値またはテキスト",
    "editor.parameterNameRequiresANumber": "パラメーター {name} には数値が必要です。",
    "editor.parameterNameRequiresAWholeNumber": "パラメーター {name} には整数が必要です。",
    "editor.pendingValue": "保留中の要求を続行するには、求められた値を指定してください。",
    "editor.population": "集団",
    "editor.preserveOmission": " · 値は記録されていません。省略のままにするには空欄にしてください。",
    "editor.previousValue": " · 記録された以前の値：{value}",
    "editor.readOnly": "読み取り専用",
    "editor.recordedDefault": " · 省略時のネイティブ値または既定値：{value}",
    "editor.recordedExecutionDetails": "記録された実行の詳細",
    "editor.recordedSettings": "記録された設定",
    "editor.resolveQuestion": " · この質問に回答するには値を入力してください。",
    "editor.run": "変更して実行",
    "editor.selectAll": "すべて選択",
    "editor.selectedAnalysis": "選択した解析 {selected} · 変更点のみ送信します。対応する場合は未変更のステップを再利用します。",
    "editor.set": "{name} を設定",
    "editor.setNull": "{name} を明示的な null に設定",
    "editor.sharedPreparation": "共通の準備",
    "editor.staleDialog": "会話が変更されました。対象の結果でパラメーターダイアログを開き直してください。",
    "editor.supplyRequestedParameter": "要求されたパラメーターを指定",
    "editor.text": "テキスト",
    "editor.textList": "テキストリスト",
    "editor.tissueContext": "組織コンテキスト",
    "editor.title": "パラメーターを調整",
    "editor.valueType": "{step} の {argument} の値の型",
    "editor.youCanSupplyThisValueInYourReply": "この値は返信でも指定できます。",
    "error.applicationFailed": "このターンを完了できませんでした。",
    "error.attachmentsDisabled": "解析用の添付ファイルが設定されていません。",
    "error.bamLibraryContextRequired": "この BAM に対応する補正済み CB の宣言を確認した、承認済みの paired-ATAC ライブラリコンテキストを選択してください。",
    "error.bamProfileRequired": "フラグメントを準備する前に、適格性を確認した paired-ATAC BAM ソースプロファイルを選択してください。",
    "error.bamReferenceRequired": "この BAM と互換性のある承認済みのヒト/hg38 またはマウス/mm10 参照バンドルを選択してください。",
    "error.bamResourceAmbiguous": "BAM コンテキストの既定値が複数あります。フラグメントを準備する前に、適格性を確認したコンテキストを明示的に選択してください。",
    "error.bamSourceMismatch": "計画では、選択した登録済み BAM と適格性を確認したコンテキストを使用しません。",
    "error.bamSourceRequired": "この適格性確認済みコンテキストを使う前に、BAM ソースをアップロードして選択してください。",
    "error.binaryStream": "ファイルをバイナリストリームとして送信してください。",
    "error.changedSession": "セッションが変更されました。新しいターンを送信する前に開き直してください。",
    "error.downloadBusy": "ダウンロードの同時実行数が上限に達しています。進行中のダウンロードが終わってから、このファイルを再試行してください。",
    "error.epizooResourceConsumptionMismatch": "計画では、選択した EpiZoo リソースと宣言を使用しません。",
    "error.epizooResourceRequired": "推論に使用する受理済みの EpiZoo 対象モデルを選択してください。",
    "error.fastqCollectionIncomplete": "FASTQ ライブラリに必要なリードの役割が不足しています。",
    "error.fastqCollectionInvalid": "FASTQ ライブラリの宣言が矛盾しているか、非対応のレイアウトまたは役割を使用しています。",
    "error.fastqCollectionRequired": "構成ファイルに対する解析操作を要求する前に、FASTQ ライブラリの構成を完了して選択してください。",
    "error.fastqLibraryContextRequired": "これらの FASTQ ソース、バーコードポリシー、名前空間、適用するホワイトリストを関連付ける承認済みのライブラリコンテキストを選択してください。",
    "error.fastqReferenceRequired": "この FASTQ ライブラリと互換性のある承認済みのヒト/hg38 またはマウス/mm10 参照バンドルを選択してください。",
    "error.fastqResourceAmbiguous": "FASTQ コンテキストの既定値が複数あります。フラグメントを準備する前に、適格性を確認したコンテキストを明示的に選択してください。",
    "error.fastqSourceMismatch": "計画では、選択した登録済み FASTQ ライブラリと適格性を確認したコンテキストを使用しません。",
    "error.fastqSourceRequired": "この適格性確認済みコンテキストを使う前に、FASTQ ライブラリをアップロードし、構成を完了してください。",
    "error.fileLimit": "受理された解析ファイルが設定済みのダウンロード上限を超えています。",
    "error.fileUnavailable": "受理された解析ファイルを利用できないか、ダウンロード対象外です。",
    "error.fragmentsNamespaceRequired": "このフラグメントソースの処理に使用する名前空間を宣言してください。",
    "error.fragmentsProfileRequired": "対応する外部フラグメントソースのプロファイルを宣言してください。",
    "error.fragmentsReferenceRequired": "宣言した生物種とアセンブリに対応する承認済みの参照バンドルを選択してください。",
    "error.fragmentsResourceAmbiguous": "フラグメントの既定値が複数あります。参照データとソースの宣言を明示的に選択してください。",
    "error.fragmentsResourceRequired": "承認済みのフラグメント参照データとソースの宣言を選択するか、管理者に設定を依頼してください。",
    "error.fragmentsSourceMismatch": "計画では、選択した登録済みフラグメントソースと宣言を使用しません。",
    "error.fragmentsSourceRequired": "これらの宣言を使用する前に、外部フラグメントソースをアップロードして選択してください。",
    "error.genericRequest": "Agent はこの要求を完了できませんでした。",
    "error.h5adSourceMismatch": "計画では、選択した登録済み H5AD を使用しません。",
    "error.h5adSpeciesRequired": "対象モデルで推論するため、データセットの生物種を宣言してください。",
    "error.httpOperation": "要求された HTTP 操作は利用できません。",
    "error.incompleteIndex": "対応するインデックスの転送が完了していません。",
    "error.intentBinding": "解釈した要求を、提示されたデータや結果に対応付けられませんでした。新しい解析は開始されていません。",
    "error.interruptedRecovery": "応答を保存する前にやり取りが中断されました。続けるには新しいメッセージを送信してください。解析の実行は再開されていません。",
    "error.invalidHttp": "HTTP 要求が無効です。",
    "error.invalidInput": "対話要求が無効です。",
    "error.invalidSession": "セッションが利用できないか無効です。",
    "error.localResourceAccessInvalid": "ローカルソースを利用できないか、承認済みのソースポリシーの範囲外です。",
    "error.localResourceBindingInvalid": "登録済み入力の関連付け、または明示された科学的な宣言が無効です。",
    "error.localResourceConflict": "この登録識別子は別のソースレコードに使用されています。",
    "error.localResourceConsumptionMismatch": "計画では、選択した科学リソースの関連付けを正確に使用していません。",
    "error.localResourceDeclarationRequired": "解析入力に必要な明示的宣言が不足しています。",
    "error.localResourceDiscoveryLimit": "登録済みリソースの一覧が対応する上限を超えています。",
    "error.localResourceIntegrityInvalid": "ローカルソースのバイト列が登録時の内容と一致しません。",
    "error.localResourceOperationUnsupported": "ローカルリソースの関連付けではこの操作に対応していません。",
    "error.localResourceRecordInvalid": "ローカルリソースのレコードが不完全、破損、または無効です。",
    "error.localResourceTypeUnsupported": "宣言されたローカル入力の種類には対応していません。",
    "error.localResourceUnavailable": "登録済みのローカルリソースを利用できません。",
    "error.matrixLimit": "受理された行列が設定済みのダウンロード上限を超えています。",
    "error.matrixUnavailable": "受理された行列を利用できないか、ダウンロード対象外です。",
    "error.missingArtifact": "受理された表示用の成果物を利用できません。",
    "error.missingPresentation": "この過去のターンには、表示された応答の保存記録がありません。",
    "error.missingReference": "要求したターン、リビジョン、または参照を利用できません。",
    "error.missingScientificFile": "受理された解析ファイルを利用できません。",
    "error.missingSession": "この会話はこのサーバーに存在しません。",
    "error.modelLimit": "受理されたモデルのチェックポイントが設定済みのダウンロード容量を超えています。",
    "error.modelUnavailable": "要求したモデルプロファイルが提供されていないか、利用できません。",
    "error.multiInputRoleInvalid": "選択した入力には、それぞれ異なる、対応済みの解析上の役割が必要です。",
    "error.multiInputSourceMismatch": "計画では、選択した入力を宣言された解析上の役割どおりに使用していません。",
    "error.nativeExecutionBusy": "設定されたネイティブ実行枠は使用中です。追加のタスクは開始されていません。管理者に空き状況の確認を依頼してください。",
    "error.nativeExecutionFailed": "分離されたネイティブタスクが失敗しました。管理者向けの診断を保存しました。科学的な結論の生成や自動再試行は行われていません。",
    "error.nativeExecutionTimeout": "ネイティブタスクが設定された実行時間を超えました。タスクのプロセスツリーは停止され、自動再試行は行われていません。",
    "error.nativeExecutionUnavailable": "設定されたネイティブ実行基盤が使えないか、プロセスの後処理を確認できませんでした。管理者に実行診断の確認を依頼してください。自動再試行は行われていません。",
    "error.nativeMemoryExhausted": "ネイティブタスクが設定されたメモリを使い切りました。科学的な結果の承認、自動再試行、データの縮小は行われていません。",
    "error.nativeScientificRuntime": "分離された科学解析用の実行環境が使用できないか、互換性がありません。管理者に修復を依頼してから再試行してください。",
    "error.nativeScientificRuntimeNamed": "分離された科学解析用の実行環境 {runtime} が使用できないか、互換性がありません。管理者に修復を依頼してから再試行してください。",
    "error.planningInterrupted": "再開可能な計画が保存される前に、計画の作成が中断されました。",
    "error.pngType": "この成果物は対応する PNG 図ではありません。",
    "error.processing": "このターンはすでに処理中です。",
    "error.processingInterrupted": "応答を保存する前に処理が停止しました。既存の解析結果は保持されています。開き直したり再試行したりしても、解析は再実行されません。",
    "error.referenceQualification": "参照データの適格性を確認できませんでした。FASTA、任意の FAI、各特徴量の正確なコンティグと座標を確認してください。",
    "error.requestFailed": "アプリケーションがこの要求を完了できませんでした。",
    "error.requestSize": "要求のサイズが大きすぎます。",
    "error.runCancelled": "実行はチェックポイントでキャンセルされました。",
    "error.sameOrigin": "同一オリジンの Agent アプリケーションを使用してください。",
    "error.savedEvidence": "この回答に必要な保存済みの根拠を利用できないか、根拠が無効です。",
    "error.scientificArgumentsInvalid": "科学ツールの引数が無効です。",
    "error.sendJson": "有効な JSON 要求を送信してください。",
    "error.stepCancelled": "実行がキャンセルされたため、このステップは開始されませんでした。",
    "error.turnConflict": "このターンの識別子は別の送信に使用されています。",
    "error.unreachable": "Agent に接続できません。状態確認または同一要求の再試行のため、送信したターンの ID を保持しています。",
    "error.unreadable": "Agent からの応答を読み取れませんでした。",
    "error.uploadBusy": "アップロードの処理容量が上限に達しています。同じ添付ファイルで再試行してください。",
    "error.uploadConflict": "このアップロード識別子は、バイト列またはメタデータが異なるファイルに使用されています。",
    "error.uploadInterrupted": "ファイルの転送が完了しませんでした。同じ添付ファイルで再試行してください。",
    "error.uploadRequest": "アップロード要求が無効です。",
    "error.uploadRequestInvalid": "有効なアップロード識別子とファイル名を指定して、1ファイルを送信してください。",
    "error.uploadStorageExhausted": "アップロード領域の空き容量がないか、ディスク割り当ての上限に達しました。管理者に空き容量の確保を依頼し、同じ添付ファイルで再試行してください。",
    "error.uploadStorageInvalid": "管理対象のアップロード先を利用できないか、安全性を確認できません。",
    "error.uploadStorageLimit": "管理対象のアップロード先がファイル数の上限に達しました。",
    "error.uploadTooLarge": "添付ファイルが設定済みのアップロードサイズ上限を超えています。",
    "error.uploadTooLargeDetailed": "設定されている1ファイルあたりのアップロード上限は {max_bytes} バイトです。この入力に対する upload_max_bytes の設定を管理者に確認してください。",
    "error.workersBusy": "すべてのローカルターンワーカーが処理中です。少し待ってから、この送信を再試行してください。",
    "evidence.authorityScope": "根拠が適用される範囲",
    "evidence.availability": "利用状況：{status}\n範囲：{scope} · 世代：{generation}",
    "evidence.backgroundHits": "背景集合のヒット数（K）",
    "evidence.backgroundSize": "背景集合（N）",
    "evidence.checks": "受理された検証項目",
    "evidence.chooseField": "受理されたフィールドを選択し、「根拠を表示」で正確な値を確認してください。",
    "evidence.contract": "結果の仕様",
    "evidence.coverage": "対象範囲",
    "evidence.dependency": "依存するステップ：{step}",
    "evidence.derivation": "記述に使用した読み取り元と対象範囲",
    "evidence.digest": "根拠の SHA",
    "evidence.displayFailure": "受理された根拠を受信しましたが、このブラウザーでは表示できませんでした。ページを再読み込みしてお試しください。",
    "evidence.downloadReport": "エビデンスレポートをダウンロード",
    "evidence.facts": "受理された範囲内の事実",
    "evidence.limitations": "制限事項",
    "evidence.lineage": "受理された系譜情報",
    "evidence.missingAuthority": "この受理済み結果には再利用可能な科学的根拠がありません。",
    "evidence.missingValue": "受理された値なし",
    "evidence.noSections": "この出力にはレビュー済みの詳細な根拠セクションがありません。",
    "evidence.noValue": "利用可能な受理済みの値はありません。",
    "evidence.notRecorded": "記録なし",
    "evidence.omitted": "省略",
    "evidence.operation": "受理された操作：{operation}。",
    "evidence.output": "出典となる出力",
    "evidence.partialCoverage": "一部のみを表示しています。省略された記録が存在しないとは限りません。",
    "evidence.priorInput": "以前に受理された入力を使用：{argument}。この関連付けは過去の入力の再利用を示します。",
    "evidence.reading": "受理された根拠を読み込んでいます…",
    "evidence.recordedNull": "記録された null",
    "evidence.recovery": "復旧の仕様",
    "evidence.renderFailure": "受理された根拠を表示できませんでした。",
    "evidence.reportHelp": "受理済みの事実、出典、制約を含むエビデンス記録全体をダウンロードできます。",
    "evidence.reportTitle": "エビデンスと来歴",
    "evidence.run": "出典となる実行",
    "evidence.runSha": "実行結果の SHA",
    "evidence.show": "根拠を表示",
    "evidence.step": "出典となるステップ",
    "evidence.stepSha": "受理されたステップの SHA",
    "evidence.targetHits": "対象集合のヒット数（O）",
    "evidence.targetSize": "対象集合（n）",
    "evidence.tool": "ツール",
    "evidence.unavailable": "利用不可",
    "evidence.unsupported": "非対応",
    "evidence.verification": "検証と来歴",
    "figure.ambiguousMarkers": " ネイティブの順位から特徴量の列を一意に特定できないため、選択した重複名 {count} 件の表示を省略しました。全マーカーの根拠を参照してください。",
    "figure.analysisFigure": "解析図",
    "figure.annotationLevel": "アノテーション階層",
    "figure.annotationUmapCaption": "元のソースまでの正確な系譜と細胞順を用い、受理された UMAP を階層アノテーションで色分けしました。最終ラベルは継承される場合があります。今回のラウンドの根拠は annotation_status に記録されています。灰色は未割り当てです。座標は再利用しています。",
    "figure.attributionCaption": "選択した細胞グループの塩基ごとの符号付き寄与度を共通の軸に示します。灰色の帯はエンコードされていない塩基です。",
    "figure.categoricalCaption": "受理された UMAP 座標を、記録されたカテゴリーフィールドで色分けしています。指定または予測されたラベルは独立した検証にはなりません。",
    "figure.clusterUmapCaption": "受理されたネイティブクラスタリングのグループで UMAP を色分けしています。分離は記述的なもので、細胞の同一性を独立に検証するものではありません。",
    "figure.clusteringCaption": "記録された参照ラベルとクラスタリングの一致度です。解釈は参照ラベルの由来と独立性に依存します。",
    "figure.clusteringMetrics": "クラスタリングの一致度",
    "figure.compositionCaption": "最終的な cell_type_final ラベルは上位の分岐から継承される場合があります。今回の annotation_status は曖昧または未解決の根拠を保持します。継承ラベルは独立した高確度のサブタイプ判定ではありません。分岐識別子は計算上の集団を示し、生物学的な真値を示すものではありません。",
    "figure.coordinateCaption": "受理された UMAP 座標です。この座標図からクラスターや細胞型の割り当てを推定することはできません。",
    "figure.figures": "図",
    "figure.finalAnnotation": "最終アノテーション",
    "figure.genericCaption": "公開された図です。下記の出典の詳細を参照してください。",
    "figure.hierarchyCaption": "受理された分岐関係と実際の停止結果です。計算上の細分は、独立に検証された細胞型ではありません。",
    "figure.historicalCaption": "受理された過去の PNG です。図の対象に関するメタデータがないため、選択したフィールドとの対応は示していません。",
    "figure.inspect": "原寸の PNG を開く",
    "figure.inspectAction": "詳しく見る",
    "figure.markerDotCaption": "受理された Gene Activity を表示しています。色は log1p（平均 Gene Activity）、サイズは活性が 0 を超える細胞の割合です。代表的な正のネイティブマーカーを示します。アクセシビリティに由来する活性であり、実測の RNA 発現や独立した検証ではありません。",
    "figure.markerHeatmapCaption": "色は log1p（受理された Gene Activity の平均）です。代表的な正のネイティブマーカーを示します。アクセシビリティに由来する活性であり、実測の RNA 発現ではありません。表示範囲に含まれるグループと遺伝子の名前は図中に示します。",
    "figure.markerUmapCaption": "色は追加の正規化を行わない log1p(Gene Activity) です。全細胞で同じ受理済み UMAP を使用しています。アクセシビリティに由来する活性は実測の RNA 発現ではありません。ネイティブマーカーは候補アノテーションやクラスター内の不均一性の検討に役立ちますが、根拠として独立しておらず、独立した生物学的検証にはなりません。",
    "figure.missingUmap": "この公開時点では、互換性のある受理済み UMAP がありませんでした。",
    "figure.motifWindowCaption": "網掛けは候補ウィンドウを、下のバーは最初に報告された Tomtom 一致のアラインメント区間を示します。すべての一致はレポートで確認できます。",
    "figure.previewUnavailable": "図のプレビューを利用できません。保存された PNG をダウンロードして確認してください。解析は再実行されていません。",
    "figure.qcCaption": "保存されたネイティブ QC 測定値と、それを生成した記録済みの集団です。欠測値は明示しています。フィルタリング後にプロファイルは再計算していません。閾値は選択したフィルタリング結果のものです。",
    "figure.reusedCoordinates": "受理された UMAP 座標の出典：{coordinateSource}。カテゴリー：{field}（出典：{labelSource}）。この図を描画するための UMAP フィッティングは行っていません。正確な出典は技術レポートに保存されています。",
    "figure.technicalReport": "技術レポート",
    "guidance.candidateIdentity": "{capability} · 候補 {candidate} · 提案元のターン {turn}",
    "guidance.details": "詳細",
    "guidance.evidenceHandles": "根拠のハンドル",
    "guidance.explicitInputs": "明示された入力",
    "guidance.guidanceScope": "提案の範囲",
    "guidance.historical": "記録されたリビジョン：{id}",
    "guidance.missingReadiness": "この過去の候補については、実行準備状況のメタデータが保存されていません。",
    "guidance.missingRevision": "この過去の表示には、記録時のリビジョンメタデータが保存されていません。",
    "guidance.option": "選択肢",
    "guidance.planNotes": "プランの説明",
    "guidance.planPreparation": "プランの説明と前提条件",
    "guidance.readiness": "実行準備状況",
    "guidance.registered": "登録済み",
    "guidance.requestScope": "要求の範囲",
    "guidance.requiredParameters": "必須パラメーター",
    "guidance.requiredPorts": "必須ポート",
    "guidance.requirements": "解析の要件",
    "guidance.start": "この解析を開始",
    "guidance.title": "推奨される解析",
    "native.acceptedResult": "受理された結果",
    "native.argumentAcceptedResult": "{name} の受理済み結果",
    "native.argumentBoolean": "{name} のブール値",
    "native.argumentChoice": "{name} の選択肢",
    "native.argumentColumn": "{name} の列",
    "native.argumentInputType": "{name} の入力型",
    "native.argumentMatrixOrientation": "{name} の行列の向き",
    "native.argumentSource": "{name} のソース",
    "native.argumentSparseFormat": "{name} の疎行列形式",
    "native.argumentTableFormat": "{name} の表形式",
    "native.argumentUpload": "{name} のアップロード",
    "native.argumentValue": "{name} の値",
    "native.awaitingAcceptance": "受理待ち",
    "native.callDetails": "呼び出しの詳細",
    "native.callDetailsUnavailable": "呼び出しの詳細を利用できません。",
    "native.callId": "呼び出し ID",
    "native.cellsFeatures": "細胞 × 特徴量",
    "native.chooseAFunction": "関数を選択…",
    "native.chooseAPackage": "パッケージを選択…",
    "native.chooseAnAcceptedOutput": "受理された出力を選択…",
    "native.chooseAnUploadedFile": "アップロード済みのファイルを選択…",
    "native.chooseFile": "{name} に使用するファイルを選択",
    "native.classes": "クラス",
    "native.completed": "完了",
    "native.completedWithoutADataResult": "データ結果を返さずに完了しました。",
    "native.configuration": "設定",
    "native.constructor": "GOEnrichmentStudyNS コンストラクターのオプション",
    "native.constructorHint": "任意のコンストラクター JSON（namespaces, propagate_counts, alpha, methods）",
    "native.csvCommaSeparated": "CSV（コンマ区切り）",
    "native.csvTsvColumnList": "CSV / TSV の列 → リスト",
    "native.csvTsvDataframe": "CSV / TSV → DataFrame",
    "native.csvTsvMatrix": "CSV / TSV → 行列",
    "native.datasetDimensions": "CellDataset の既定値 · human_num_ccres={human}、mouse_num_ccres={mouse}。編集可能な値には事前学習済みモデルの次元を使用します。",
    "native.default": "既定値",
    "native.disabledByNativeOptions": "ネイティブオプションにより無効",
    "native.documentation": "ネイティブドキュメント",
    "native.downloadUnavailable": "ダウンロードを利用できません。",
    "native.downloads": "ダウンロード",
    "native.empty": "保存された呼び出しはまだありません",
    "native.emptyCollection": "空のコレクションです。",
    "native.emptyHelp": "ここに戻り値、変更された入力、ファイルが表示されます。",
    "native.emptyString": "指定済み · 空文字列",
    "native.epizooTrainer": "EpiZoo トレーナー",
    "native.exactColumnName": "正確な列名",
    "native.executionDiagnostic": "ネイティブ実行：{execution}。{diagnostic}",
    "native.explicitNull": "指定済み · 明示的な null",
    "native.featuresCellsTranspose": "特徴量 × 細胞（転置）",
    "native.figurePreviewOnly": "保存画像には図が保持されます。Python の Figure と Axes オブジェクトは復元できません。",
    "native.finalizing": "完了処理中",
    "native.finishSavedResult": "保存された結果の処理を完了",
    "native.function": "関数",
    "native.functionCall": "関数呼び出し",
    "native.goAnnotation": "GO アノテーション",
    "native.goOntology": "GO オントロジー",
    "native.h5adAnndata": "H5AD → AnnData",
    "native.h5adRMatrix": "H5AD → R 行列",
    "native.handle": "ハンドル",
    "native.heading": "保存された出力",
    "native.incompleteNativeComponents": "未完了のネイティブコンポーネント",
    "native.index": "インデックス",
    "native.indexedReferenceGenome": "インデックス付き参照ゲノム",
    "native.inputs": "入力",
    "native.integerRange": "{name}：このブラウザーで正確に表現できる整数を入力してください",
    "native.jsonValueListOrObject": "JSON 値、リスト、またはオブジェクト",
    "native.latest": "最新",
    "native.length": "長さ",
    "native.libraryCheckpointStateDictionary": "ライブラリのチェックポイントの状態辞書",
    "native.libraryGoStudy": "ライブラリの参照データを使用する GOEnrichmentStudyNS",
    "native.loading": "読み込み中…",
    "native.managedOutputFilename": "管理対象の出力ファイル名",
    "native.member": "構成要素",
    "native.model": "事前学習済みモデル",
    "native.modelFromLibrary": "ライブラリのモデル",
    "native.modelOptions": "モデル構築オプションです。連続値の再構成には EpiAgent_MSE または EpiZooDI を選択してください。",
    "native.modifiedArgument": "変更された {name}",
    "native.modifiedInput": "変更された入力",
    "native.names": "名前",
    "native.nativeDataloader": "ネイティブ DataLoader",
    "native.nativeDefault": "ネイティブの既定値",
    "native.nativeFileInput": "ネイティブファイル入力",
    "native.nativeWorkspaceView": "ネイティブワークスペースの表示",
    "native.newWorkspace": "新規ワークスペース",
    "native.noFunctionMetadataAvailable": "利用可能な関数メタデータがありません。",
    "native.noFunctionsAvailable": "利用可能な関数がありません。",
    "native.noInstalledPackagesAvailable": "利用可能なインストール済みパッケージがありません。",
    "native.noSignature": "インストール済み関数のシグネチャを取得できません。",
    "native.nullOption": "明示的な null",
    "native.number": "有限の数値を入力してください。",
    "native.numericArray": "数値配列",
    "native.numpyArrayFile": "NumPy 配列ファイル",
    "native.omitted": "省略",
    "native.package": "パッケージ",
    "native.parameterValue": "パラメーター値",
    "native.parameters": "パラメーター",
    "native.partialScientificResult": "部分的な解析結果",
    "native.pinnedDnabert2Tokenizer": "バージョン固定の DNABERT2 トークナイザー",
    "native.pinnedSeamConfiguration": "固定された SEAM 設定",
    "native.populationGeneIdsAsAJsonList": "集団の遺伝子 ID を JSON リスト形式で指定",
    "native.populationIds": "集団の遺伝子 ID",
    "native.previewRows": "行のプレビュー",
    "native.previewUnavailable": "プレビューを利用できません。",
    "native.producedFiles": "生成されたファイル",
    "native.rType": "R の型",
    "native.rdsRestoration": "インストール済みの R で saveRDS/readRDS の往復を確認しました。移植性はテストしていません。",
    "native.readingFunctionMetadata": "関数メタデータを読み込んでいます…",
    "native.readingInstalledFunctions": "インストール済みの関数を読み込んでいます…",
    "native.readingInstalledPackages": "インストール済みのパッケージを読み込んでいます…",
    "native.recordedArguments": "記録された引数",
    "native.recovering": "復旧中…",
    "native.reference": "参照ゲノム",
    "native.required": "必須",
    "native.returnValue": "戻り値",
    "native.run": "関数を実行",
    "native.runIdentity": "実行",
    "native.savedCalls": "保存された呼び出し",
    "native.seamCheckpointFromLibrary": "ライブラリの SEAM チェックポイント",
    "native.selectGenome": "インデックス付き参照ゲノムを選択",
    "native.selectGoAnnotation": "GO アノテーションを選択",
    "native.selectGoOntology": "GO オントロジーを選択",
    "native.selectReferenceGenome": "参照ゲノムを選択…",
    "native.session": "セッション",
    "native.slots": "スロット",
    "native.sourceBytes": "ソースのバイト数",
    "native.sourceMime": "ソースの MIME",
    "native.sourceSha256": "ソースの SHA-256",
    "native.sparseMatrix": "疎行列",
    "native.submitted": "送信済み",
    "native.submittingFunction": "関数呼び出しを送信しています…",
    "native.supplied": "指定済み",
    "native.tsvTabSeparated": "TSV（タブ区切り）",
    "native.uploadedCheckpointStateDictionary": "アップロードされたチェックポイントの状態辞書",
    "native.uploading": "アップロードしています…",
    "native.validated": "検証済み",
    "native.value": "値",
    "parameterHelp.clusterCount": "ネイティブ関数に渡すクラスタ数です。",
    "parameterHelp.components": "近傍グラフの作成に使用する主成分の数です。",
    "parameterHelp.countingStrategy": "フラグメント、挿入、ペア挿入のどれを数えるかを選びます。",
    "parameterHelp.directedGraph": "グラフの辺を有向として扱います。",
    "parameterHelp.distanceMetric": "細胞間の比較に使用する距離尺度です。",
    "parameterHelp.edgeWeights": "クラスタリングでグラフの辺の重みを使用します。",
    "parameterHelp.hardNeighborCutoff": "各細胞について指定した数の最近傍に限定します。",
    "parameterHelp.iterations": "ネイティブ関数に渡す反復回数です。",
    "parameterHelp.metricOptions": "選択した距離尺度に固有のオプションです。",
    "parameterHelp.neighbors": "各細胞について考慮する最近傍の数です。",
    "parameterHelp.neighborsKey": "使用する保存済み近傍グラフのキーです。",
    "parameterHelp.neighborsMethod": "近傍間の距離をグラフの接続に変換する方法です。",
    "parameterHelp.pairwiseKey": "{slot} にあるペアごとの隣接行列のキーです。",
    "parameterHelp.randomSeed": "乱数による選択を再現するためのシードです。",
    "parameterHelp.representation": "入力データにある表現のキーを正確に指定します。",
    "parameterHelp.resolution": "解像度はグラフをどの程度細かく分割するかを制御します。",
    "parameterHelp.restrictGroups": "指定した観測フィールドのカテゴリだけをクラスタリングします。",
    "parameterHelp.resultKey": "関数が結果を保存するデータキーです。",
    "parameterHelp.returnCopy": "ネイティブ関数にコピーを返すよう指定します。",
    "preparation.addPopulation": "各集団を候補リストに追加し、選択を完了してください。",
    "preparation.additionalMatrix": "追加学習行列",
    "preparation.allCategories": "すべてのカテゴリー",
    "preparation.analyzeIndependently": "個別に解析",
    "preparation.anatomy": "現在の解剖学的記述：{anatomy}。",
    "preparation.anchorSpeciesGeneAnnotation": "基準種の遺伝子アノテーション",
    "preparation.annotationSource": "アノテーション対象の元のカウントデータセットを提供し、どのデータかを指定してください。",
    "preparation.associationScopes": "{scopes} の形質に関連するゲノム座標を指定してください。",
    "preparation.backgroundGeneIdentifierColumn": "背景遺伝子の識別子列",
    "preparation.barcodeExtraction": "バーコードの抽出",
    "preparation.barcodeRegex": "バーコードの正規表現",
    "preparation.barcodeRegexChoice": "正規表現でバーコードを抽出",
    "preparation.barcodeTag": "バーコードタグ",
    "preparation.barcodeTagChoice": "BAM タグからバーコードを抽出",
    "preparation.barcodesFromMultipleSamples": "複数サンプルのバーコード",
    "preparation.basisForTheEffectiveGenomeSize": "有効ゲノムサイズの根拠",
    "preparation.binaryAccessibility": "二値のアクセシビリティ（0 または 1）",
    "preparation.ccreGroups": "{label} を1つ以上選択してください。各選択肢には、共有および種特異的な cCRE トークンの数を示しています。",
    "preparation.cellGroupingField": "細胞グループのフィールド",
    "preparation.cellSelectionHistory": "細胞選択の履歴",
    "preparation.cellsAlreadySelectedByTheStudy": "研究で選択済みの細胞",
    "preparation.chooseOperand": "この解析ではどの {label} を使用しますか？",
    "preparation.chooseOperandForTask": "「{purpose}」にはどの{label}を使用しますか？",
    "preparation.chooseStep": "この {label} 設定をどの解析ステップに適用しますか？",
    "preparation.chromosomeSizesReference": "染色体サイズの参照データ",
    "preparation.configuredResource": "このソースに使用する設定済みの科学リソースを選択してください。",
    "preparation.confirmOperand": "{label}が{value}であることを確認してください。",
    "preparation.contextChanged": "記録された科学的な条件が変更されたか、利用できません。",
    "preparation.continueComposition": "クラスタリングと構成解析を続行",
    "preparation.continuePairs": "cCRE のペアリングを続行",
    "preparation.controlCoordinateConvention": "対照の座標規約",
    "preparation.controlGroupingField": "対照のグループ化フィールド",
    "preparation.controlPopulations": "対照集団",
    "preparation.coordinateConflict": "選択した入力で{label}の情報が一致しません。正しい値を指定してください。",
    "preparation.coordinateConvention": "座標規約",
    "preparation.crossSpeciesGeneRelationships": "種間の遺伝子関係",
    "preparation.deNovo": "de novo 転移に切り替え",
    "preparation.declarationDetails": "{label}：{details}",
    "preparation.depthFiltered": "フラグメント数でフィルタリング済みのバーコード",
    "preparation.dnaRecords": "DNA レコード",
    "preparation.effectiveGenomeSize": "有効ゲノムサイズ",
    "preparation.fragmentCounts": "フラグメントのカウント",
    "preparation.geneAnnotationReference": "遺伝子アノテーション参照データ",
    "preparation.generateUmap": "UMAP を生成",
    "preparation.genomeSizeQuestion": "このアセンブリと解析範囲に対し、MACS3 に指定する有効ゲノムサイズは何塩基ですか？",
    "preparation.goOperands": "GO エンリッチメントに使用する {label} を1つ以上選択してください。",
    "preparation.groupingField": "グループ化フィールド",
    "preparation.human": "ヒト",
    "preparation.incompatibleRepresentation": "要求された {method} モデルは選択された入力（{species}）に対応していません。代わりに {alternative} を使用しますか？",
    "preparation.inputAssembly": "参照ゲノムのアセンブリ",
    "preparation.inputMatrix": "入力行列",
    "preparation.inputMatrixQuestion": "{matrix}の値は何を表していますか？",
    "preparation.inputMatrixTfidfQuestion": "{matrix}の値は何を表していますか？回答によって、TF-IDF 正規化を行うか、正規化済みの値を使うかが決まります。",
    "preparation.inputOrganism": "入力細胞の生物種",
    "preparation.insertionCounts": "挿入部位のカウント",
    "preparation.interrupted": "解析の開始前に準備が中断されました。回答は保存されています。",
    "preparation.louvainClusters": "Louvain クラスター",
    "preparation.macroCcreGroups": "macro-cCRE グループ",
    "preparation.motifOperand": "モチーフエンリッチメントに使用する {label} を選択してください。",
    "preparation.mouse": "マウス",
    "preparation.nativeTfidf": "ネイティブの TF-IDF で正規化済みのアクセシビリティ",
    "preparation.numberOfClusters": "クラスター数",
    "preparation.oneBasedClosed": "1始まりの閉区間",
    "preparation.orientedGenomicWindows": "向きを考慮したゲノムウィンドウ",
    "preparation.pairedInsertionCounts": "ペアエンド挿入のカウント",
    "preparation.pairingDirections": "ペアリングの方向",
    "preparation.partnerMatrix": "ペア種の行列",
    "preparation.partnerSpeciesGeneAnnotation": "相手種の遺伝子アノテーション",
    "preparation.peakCounts": "ピークごとのカウント",
    "preparation.poolSelectedPopulations": "選択した集団をまとめる",
    "preparation.populationAnalysis": "集団の解析",
    "preparation.populationQuestion": "このソースの細胞バーコードはどのように選択しましたか？",
    "preparation.predictionGenes": "独立した予測に使用する遺伝子を1つ以上選択してください。各ラベルに学習での役割を示しています。",
    "preparation.previousReferenceField": "{field} · 以前に参照として使用",
    "preparation.primaryPopulations": "主解析集団",
    "preparation.provideOperand": "この解析に使用する {label} を指定してください。",
    "preparation.publishedGroups": "確認済みのグループ分けを公開しました（{before} → {after} グループ）。",
    "preparation.publishedGroupsAndPairs": "確認済みのグループ分けを公開しました（{before} → {after} グループ）。macro-cCRE ペアも公開しました。",
    "preparation.questionStale": "この質問は変更されたか、すでに回答済みです。",
    "preparation.readGroupChoice": "BAM のリードグループタグを使用（barcode_tag=RG）",
    "preparation.referenceAnnotationField": "参照アノテーションのフィールド",
    "preparation.referenceGenome": "参照ゲノム",
    "preparation.referenceGroups": "評価する参照細胞グループを選択してください。",
    "preparation.referenceMatrix": "参照行列",
    "preparation.refinedGroups": "細分化したグループ",
    "preparation.regulatoryCategory": "制御カテゴリー",
    "preparation.regulatoryGroups": "制御グループ",
    "preparation.representationMethod": "表現学習の手法",
    "preparation.resumeUnavailable": "この解析には再開できる準備がありません。",
    "preparation.retainedGroups": "選択したグループ分けを保持しました（{before} グループ）。",
    "preparation.retainedPairs": "選択したグループ分けを保持し、macro-cCRE ペアを公開しました。",
    "preparation.scalarQuestion": "{label} に使用する値を指定してください。",
    "preparation.searchTraits": "形質を検索して追加し、選択を完了してください。",
    "preparation.secondCoordinates": "2番目の入力の座標規約",
    "preparation.secondInputGroupingField": "2番目の入力のグループ化フィールド",
    "preparation.secondInputPopulations": "2番目の入力の集団",
    "preparation.selectControls": "各主解析集団に対応する対照集団を選択してください。",
    "preparation.selectModelGroups": "モデルの細胞グループを選択してください。各グループは、選択したすべての DNA レコードと組み合わせて解析します。",
    "preparation.selectOneOrMoreLabel": "{label} を1つ以上選択してください。",
    "preparation.selectTheGroupingField": "グループ化フィールドを選択してください。",
    "preparation.selectedControls": "選択した対照",
    "preparation.selectedPopulations": "選択した集団",
    "preparation.selectedValues": "{title}：{values}",
    "preparation.sequenceAndGroupAttributions": "配列とグループの寄与度",
    "preparation.sequenceAndGroupPairs": "配列とグループのペア",
    "preparation.shared": "共有",
    "preparation.shuffledControl": "ネイティブのシャッフル対照",
    "preparation.skipUmap": "UMAP をスキップ",
    "preparation.sourceField": "元データのフィールド",
    "preparation.species": "生物種",
    "preparation.speciesSpecific": "種特異的",
    "preparation.stateBMatrix": "状態 B の行列",
    "preparation.studyGeneIdentifierColumn": "解析対象遺伝子の識別子列",
    "preparation.summedPeakSignal": "重複ピークのアクセシビリティ信号の合計",
    "preparation.tissueHelp": "組織の範囲を指定すると、候補となる細胞型を絞り込めます。組織が不明な場合は、全組織のマーカー情報を使用できます。",
    "preparation.tissueQuestion": "細胞型アノテーションに使用する組織の範囲を選択してください。",
    "preparation.tissueScope": "組織の範囲",
    "preparation.tissueUnrestricted": "組織不明 / 組織による制限なし",
    "preparation.trainedSequenceModel": "学習済み配列モデル",
    "preparation.trainingGenes": "学習に使用する摂動を選択してください。件数は測定した細胞数です。遺伝子の選択を外すと、その遺伝子への摂動を受けた全細胞を学習から除外します。",
    "preparation.trainingGroups": "埋め込みとピークアクセシビリティの両方に寄与するグループを選択してください。",
    "preparation.umapQuestion": "UMAP を生成しますか？互換性のある UMAP 座標が見つかりませんでした。可視化用に UMAP を計算する場合は、追加の解析を実行します。",
    "preparation.unavailableControl": "指定された対照に使用可能な配列がありません。使用可能な対照集団を選ぶか、ネイティブのシャッフル対照を明示的に選んでください。対照ファイルを置き換えるには、新しい要求に代わりのファイルを添付してください。",
    "preparation.uncalledSample": "セルコーリングをまだ行っていない単一サンプル",
    "preparation.ungrouped": "グループ分けせず入力全体を使用",
    "preparation.uploadAnnotation": "{species}（{assembly}）の再利用可能な GTF または GFF をアップロードしてください。",
    "preparation.uploadArgument": "{argument} をアップロード",
    "preparation.uploadChain": "マッピングを用いる転移に使用する、{assembly} から {destination_assembly} への再利用可能な liftOver チェーンをアップロードしてください。",
    "preparation.uploadGeneMapping": "NCBI gene_info またはバージョン付き対応表 TSV",
    "preparation.uploadGenome": "{species}（{assembly}）の再利用可能な参照 FASTA をアップロードしてください。",
    "preparation.uploadGo": "{species} の再利用可能な {format} 参照データを追加してください。",
    "preparation.uploadIndexed": "{species}（{assembly}）のインデックス付き参照データを追加してください。",
    "preparation.uploadRelationships": "{species} と {partner_species} のバージョン付き遺伝子関係 TSV をアップロードしてください。",
    "preparation.validationMatrix": "検証行列",
    "preparation.zeroBasedHalfOpen": "0始まりの半開区間",
    "progress.alsoRunning": "同時に実行中：",
    "progress.branch": "分岐：",
    "progress.childSteps": "完了したネイティブの子ステップ：{completed_children}",
    "progress.elapsed": "経過時間：{elapsed_seconds} 秒",
    "progress.embeddingInference": "細胞埋め込みの抽出",
    "progress.evaluatingReference": "参照データを評価中",
    "progress.failed": "失敗",
    "progress.figuresDelivered": "図を提供済み",
    "progress.inferenceCells": "{completed}/{total} 細胞",
    "progress.interruptedNoAutomaticRetry": "中断されました。自動再試行は行いません。",
    "progress.iterations": "反復：{completed}/{total} 回",
    "progress.level": "階層 {level}",
    "progress.loadingModel": "モデルを読み込み中",
    "progress.mostRecentNativeOperation": "直近のネイティブ操作：",
    "progress.nativeOperationRunning": "実行中のネイティブ操作：",
    "progress.nativeUnitActive": "ネイティブ処理が実行中",
    "progress.operationId": "操作 ID：",
    "progress.optimizerUpdates": "オプティマイザーの更新：{updates} 回",
    "progress.pending": "待機中",
    "progress.pendingBranches": "把握されている保留中の分岐：{pending_branches}",
    "progress.preparingData": "データを準備中",
    "progress.preparingOptimalTransport": "最適輸送を準備中",
    "progress.ready": "準備完了",
    "progress.recordedOutcome": "記録された結果：",
    "progress.running": "実行中",
    "progress.runningOperation": "実行中：",
    "progress.savingCheckpoint": "チェックポイントを保存中",
    "progress.savingResult": "結果を保存中",
    "progress.skipped": "スキップ済み",
    "progress.skippedUpdates": "スキップ：{skipped} 回",
    "progress.stepDetails": "実行ステップ",
    "progress.stepProgress": "ステップの進捗",
    "progress.stepsCompleted": "完了したステップ",
    "progress.submittingRequest": "要求を送信しています…",
    "progress.succeeded": "成功",
    "progress.training": "学習中",
    "progress.trainingFinalizing": "反復完了 · 学習の完了処理中",
    "progress.trainingIterations": "学習の反復回数",
    "progress.verifyingPublication": "公開結果を検証中",
    "reasoning.high": "高",
    "reasoning.low": "低",
    "reasoning.max": "最大",
    "reasoning.medium": "中",
    "reasoning.none": "なし",
    "reasoning.xhigh": "非常に高い",
    "recent.byId": "ID で開く",
    "recent.clear": "最近の履歴を消去",
    "recent.clearHelp": "このブラウザーの一覧を消去します。開いている会話と保存済みの解析は引き続き ID で利用できます。",
    "recent.hint": "既知のセッション ID を入力",
    "recent.noRecentConversations": "最近の会話はありません",
    "results.acceptedAndEffective": "受理された値と実際に使用した値",
    "results.acceptedArgument": "受理された引数",
    "results.acceptedArtifact": "受理された成果物",
    "results.additionalFiles": "その他のファイル",
    "results.annotationHierarchy": "アノテーションの階層構造",
    "results.branchCoverage": "記録された分岐の要約です。省略された分岐が存在しないとは限りません。完全な結果はダウンロードできます。",
    "results.cellTypeComposition": "細胞型の構成",
    "results.cells": "細胞",
    "results.createdRevision": "作成された結果リビジョン {revision} を表示",
    "results.current": "現在",
    "results.download": "ダウンロード",
    "results.earlierResult": "以前の結果",
    "results.empty": "受理された結果はここに表示されます。会話で質問するか、データを添付して始めてください。",
    "results.emptyPicker": "結果はまだありません",
    "results.executionDuration": "実行時間",
    "results.executionStepsForThisRevision": "このリビジョンの実行ステップ",
    "results.explicitValue": "明示された値",
    "results.features": "特徴量",
    "results.fileAnalysis": "コンパクトな解析結果",
    "results.fileAnnotated": "注釈付きデータ",
    "results.fileData": "科学データと表",
    "results.fileIntegrated": "解析結果付きの元の測定値",
    "results.fileStatistics": "統計結果",
    "results.inspectField": "受理されたフィールドを選択し、その正確な値と来歴を確認してください。",
    "results.inventoryOnly": "一覧のみ",
    "results.item": "結果",
    "results.levelsReached": "到達した階層",
    "results.loadingResults": "結果を読み込んでいます…",
    "results.markerActivityDotPlot": "マーカー活性のドットプロット",
    "results.markerActivityHeatmap": "マーカー活性のヒートマップ",
    "results.missingEvidence": "これらの出力名に対応する受理済みの根拠は利用できません。",
    "results.missingSummary": "受理された要約は利用できません。過去の詳細な出力は引き続き参照できます。",
    "results.nBranches": "分岐数",
    "results.noAcceptedSummaryIsAvailable": "利用可能な受理済みの要約はありません。",
    "results.noDownloads": "この結果にはダウンロードできるファイルがありません。",
    "results.noParametersRecordedForThisStep": "このステップに記録されたパラメーターはありません。",
    "results.operations": "操作",
    "results.parentMethods": "以前の操作はそれぞれの結果で確認できます",
    "results.peaks": "ピーク",
    "results.previewUnavailable": "プレビューを利用できません",
    "results.qcInputBarcodes": "QC 入力バーコード",
    "results.qcMeasurements": "QC 測定値",
    "results.qcRetainedBarcodes": "QC で保持されたバーコード",
    "results.qualifications": "根拠の範囲と技術上の留意点",
    "results.recentResult": "最近の結果",
    "results.recordedEffectiveValue": "記録された実効値",
    "results.recordedInvocation": "記録された呼び出し",
    "results.recordedNativeDefault": "記録されたネイティブの既定値",
    "results.requestedRetryIfNeeded": "要求済み · 必要に応じて再試行",
    "results.resultIdentity": "結果の識別情報",
    "results.resultOutsideAvailableHistory": "参照可能な履歴の範囲外の結果",
    "results.retainedFittedValue": "保持されたフィット値",
    "results.reusedActivity": "受理された Gene Activity を再利用した UMAP 座標に表示しています。フィッティングや追加の正規化は行っていません。アクセシビリティに由来する活性は RNA 発現や独立した検証ではありません。",
    "results.sameResult": "同じ結果",
    "results.seeAcceptedFieldsInDetails": "利用できる受理済みフィールドはエビデンスレポートで確認できます。",
    "results.selectedByAgent": "Agent による選択",
    "results.selectedByAsw": "ASW による選択",
    "results.sharedCount": "受理された {count} 件の出力に記録：{sources}。件数が等しいだけでは、同じ細胞を共有するとはいえません。",
    "results.sourceRuns": "出典となる実行",
    "results.structuredAcceptedRecords": "構造化された受理済みレコード",
    "results.summary": "要約",
    "results.summaryBounded": "この表示では要約を省略しています。利用できる受理済みフィールドはエビデンスレポートで確認できます。",
    "results.terminalPopulations": "末端集団",
    "results.theRegisteredInput": "登録済みの入力",
    "results.title": "結果",
    "results.umapCategoricalField": "UMAP · カテゴリーフィールド",
    "results.umapCellTypeAnnotation": "UMAP · 細胞型アノテーション",
    "results.umapClusters": "UMAP · クラスター",
    "results.umapCoordinates": "UMAP 座標",
    "results.umapMarkerActivity": "UMAP · マーカー活性",
    "results.viewRevision": "リビジョン {revision} を表示",
    "selection.acceptAgentProposal": "Agent の提案を採用",
    "selection.add": "追加",
    "selection.addOrMove": "追加または移動",
    "selection.agentProposal": "Agent の提案",
    "selection.agentRationale": "Agent の判断理由",
    "selection.associations": "関連",
    "selection.category": "カテゴリー",
    "selection.centroidCosine": "重心間のコサイン類似度",
    "selection.chooseACluster": "クラスターを選択",
    "selection.chooseAClusterToAddOrMove": "追加または移動するクラスターを選択",
    "selection.chooseValue": "値を選択",
    "selection.citedObservations": "引用された観察結果",
    "selection.confirmEditedGrouping": "編集したグループ分けを確定",
    "selection.downloadReviewedEvidence": "レビュー済みの根拠をダウンロード",
    "selection.exact": "完全一致",
    "selection.finalGroupName": "最終グループ名",
    "selection.finish": "完了",
    "selection.giveEachGroupADistinctNameAndAt": "各グループに異なる名前を付け、少なくとも1つのクラスターを割り当ててください。",
    "selection.group": "グループ",
    "selection.groups": "グループ一覧",
    "selection.includeDescendants": "下位項目を含める",
    "selection.independentClusters": "独立したクラスター",
    "selection.keepCurrentGrouping": "現在のグループ分けを保持",
    "selection.loadMore": "さらに読み込む",
    "selection.mappedLoci": "マッピングされた遺伝子座",
    "selection.newGroup": "新規グループ",
    "selection.noMatchingTraits": "一致する形質はありません",
    "selection.none": "なし",
    "selection.normalizedGraphWeight": "正規化したグラフの重み",
    "selection.originalAgentRationale": "元の Agent の判断理由",
    "selection.removeCluster": "クラスターを削除",
    "selection.removeGroup": "グループを削除",
    "selection.researcherEditedMembership": "研究者が編集したグループ所属",
    "selection.researcherEdits": "研究者による編集",
    "selection.restoreAgentProposal": "Agent の提案に戻す",
    "selection.search": "検索",
    "selection.searchTraits": "形質を検索",
    "selection.species": "生物種",
    "selection.studies": "研究",
    "selection.umapCentroidDistance": "UMAP 重心間距離",
    "sequence.alignedAttribution": "整列した寄与度",
    "sequence.alignedGroups": "整列したグループ",
    "sequence.alignedSequenceSegment": "整列した配列区間",
    "sequence.attribution": "寄与度",
    "sequence.attributionAndCandidateWindows": "寄与度と候補ウィンドウ",
    "sequence.candidateOverview": "候補の概要",
    "sequence.candidateWindow": "候補ウィンドウ",
    "sequence.cellGroup": "細胞グループ",
    "sequence.dnaRecord": "DNA レコード",
    "sequence.downloadNativeAlignment": "ネイティブアラインメントをダウンロード",
    "sequence.downloadPng": "PNG をダウンロード",
    "sequence.eValue": "E 値",
    "sequence.individualScale": "個別の縦軸スケールです。値の符号と大きさは記録どおりです。",
    "sequence.loadingAcceptedSequenceResults": "受理された配列結果を読み込んでいます…",
    "sequence.missingDetail": "受理された配列の詳細を利用できません。",
    "sequence.motifMatches": "モチーフの一致",
    "sequence.nativeReportOrder": "ネイティブレポートの順序",
    "sequence.nativeTomtomAlignment": "ネイティブ Tomtom アラインメント",
    "sequence.negative": "負",
    "sequence.next": "次へ",
    "sequence.nextCandidates": "次の候補",
    "sequence.nextOverview": "次の概要",
    "sequence.noMatches": "この候補には、記録された報告基準を満たす一致がありません。",
    "sequence.noPeaks": "このプロファイルについて、有用な情報を持つ候補ピークは公開されていません。",
    "sequence.optimalOffset": "最適オフセット",
    "sequence.overlap": "重なり",
    "sequence.pValue": "P 値",
    "sequence.positive": "正",
    "sequence.previous": "前へ",
    "sequence.previousCandidates": "前の候補",
    "sequence.previousOverview": "前の概要",
    "sequence.qValue": "Q 値",
    "sequence.rebuildView": "表示を再構築",
    "sequence.regulatorySequenceResults": "制御配列の結果",
    "sequence.reportedMatches": "報告された一致",
    "sequence.reportingRule": "報告基準",
    "sequence.rowsReportMotifSimilarityPEAndQ": "各行はモチーフの類似性を示します。P、E、Q 値は一致の統計的な裏付けを表します。結合や制御活性の確認には実験的な根拠が必要です。",
    "sequence.sharedScale": "各グループは共通の縦軸スケールと整列済みの配列軸を使用します。個別のスケールで表示するにはグループを1つ選択してください。",
    "sequence.tfAndAccession": "転写因子とアクセッション",
    "sequence.thisSavedFigureIsUnavailable": "この保存済みの図は利用できません。",
    "sequence.tomtomOrientation": "Tomtom の向き",
    "sequence.window": "ウィンドウ",
    "status.analysisCompleted": "解析完了",
    "status.analysisCompletedHistoricalResult": "解析完了 · 過去の結果",
    "status.analysisFailed": "解析失敗",
    "status.analysisInProgress": "解析中",
    "status.answerAvailable": "回答あり",
    "status.answerUnavailable": "回答を利用できません",
    "status.cancelled": "キャンセル済み",
    "status.interrupted": "中断",
    "status.planPrepared": "計画が準備できました",
    "status.planning": "計画中",
    "status.preparingResponse": "応答を準備しています…",
    "status.preparingResults": "解析が完了しました。結果と説明を準備しています。",
    "status.readyForExecution": "実行準備完了",
    "status.requestFailedBeforeAnalysisStarted": "解析開始前に要求が失敗しました",
    "status.requestReceived": "要求を受け付けました",
    "status.resultUnavailable": "結果を利用できません",
    "status.revisionSelected": "リビジョンを選択しました",
    "status.savedProgressRequiresRecovery": "保存された進捗の復旧が必要です",
    "status.unavailable": "利用不可",
    "summary.field.adjustedRandIndex": "ARI",
    "summary.field.ampSkippedUpdates": "AMP による更新スキップ回数",
    "summary.field.assignmentRate": "割り当て率",
    "summary.field.averageMethod": "指標の平均方法",
    "summary.field.cellOrderPreserved": "細胞順序を保持",
    "summary.field.checkpointOptimizerUpdates": "チェックポイント学習時のオプティマイザー更新成功回数",
    "summary.field.classifierAmpSkippedUpdates": "AMP による分類器の更新スキップ回数",
    "summary.field.classifierOptimizerUpdates": "分類器のオプティマイザー更新成功回数",
    "summary.field.completeness": "完全性",
    "summary.field.density": "密度",
    "summary.field.embeddingDim": "埋め込み次元数",
    "summary.field.executedIterations": "実行した学習反復回数",
    "summary.field.homogeneity": "均質性",
    "summary.field.mappedFraction": "マッピング割合",
    "summary.field.measurement": "科学的測定",
    "summary.field.metricBackend": "指標計算のバックエンド",
    "summary.field.modelState": "モデルの学習状態",
    "summary.field.nConditions": "条件数",
    "summary.field.nEvaluatedCells": "評価対象細胞数",
    "summary.field.nFeatures": "特徴数",
    "summary.field.nGroups": "グループ数",
    "summary.field.nLists": "提出されたリスト数",
    "summary.field.nNeighbors": "近傍数",
    "summary.field.nPeaks": "ピーク数",
    "summary.field.nPredictedClusters": "予測クラスター数",
    "summary.field.nReferenceCategories": "参照カテゴリ数",
    "summary.field.nReferenceClasses": "参照クラス数",
    "summary.field.nReported": "報告されたレコード数",
    "summary.field.nSequences": "配列数",
    "summary.field.nTests": "指定された検定数",
    "summary.field.nValidTests": "有効な検定数",
    "summary.field.nnz": "非ゼロ要素数",
    "summary.field.normalizedMutualInformation": "NMI",
    "summary.field.optimizerUpdates": "オプティマイザーの更新成功回数",
    "summary.field.preparation": "モデル入力の準備",
    "summary.field.referenceCategoryCount": "観測された参照カテゴリ数",
    "summary.field.requestedIterations": "要求された学習反復回数",
    "summary.field.species": "種",
    "summary.field.targetMatched": "目標を達成",
    "summary.field.vMeasure": "V-measure",
    "summary.value.averageMethod.arithmetic": "算術平均",
    "summary.value.modelState.fineTuned": "ファインチューニング済み",
    "summary.value.modelState.initialized": "初期化済み",
    "summary.value.modelState.posttrained": "事後学習済み",
    "summary.value.modelState.pretrained": "事前学習済み",
    "summary.value.preparation.fragmentOverlapCounts": "フラグメントの重複数",
    "summary.value.preparation.orderedCcreMatrix": "順序付き cCRE 行列",
    "summary.value.preparation.reorderedCcreMatrix": "並べ替え済み cCRE 行列",
    "task.analysis": "科学解析",
    "task.analyzeGoEnrichment": "Gene Ontology の濃縮",
    "task.analyzeGwasEnrichment": "GWAS 関連座位の濃縮",
    "task.analyzeMotifEnrichment": "モチーフ探索と濃縮",
    "task.analyzeTfTargetEnrichment": "転写因子標的の濃縮",
    "task.buildReplicatePseudobulk": "反復を考慮した擬似バルク",
    "task.buildScatacCellByFeatures": "調節特徴量マトリクス",
    "task.callScatacPeaks": "アクセシブルなピーク",
    "task.clustering": "クラスタリング",
    "task.clusteringUmap": "クラスタリングと UMAP",
    "task.computeScatacQc": "scATAC 品質管理",
    "task.differentialAccessibility": "差次的アクセシビリティ",
    "task.evaluateCellClustering": "クラスタリング評価",
    "task.evaluateCellPredictions": "細胞予測の評価",
    "task.extractCellEmbeddings": "細胞埋め込み",
    "task.fineTuneFoundationModel": "モデル学習",
    "task.imputeAccessibility": "アクセシビリティ補完",
    "task.inspectScatac": "データセットの確認",
    "task.inspectScatacFragments": "フラグメントの確認",
    "task.nativeFunction": "{package} 関数",
    "task.predictCellTypes": "細胞型の予測",
    "task.prepareScatacFragments": "フラグメントの準備",
    "task.transferCellLabels": "細胞ラベル転移",
    "toolbar.automatic": "自動",
    "toolbar.dark": "ダーク表示に切り替え",
    "toolbar.language": "言語",
    "toolbar.light": "ライト表示に切り替え",
    "toolbar.mode": "Agent のモード",
    "toolbar.model": "会話モデル",
    "toolbar.new": "新しい会話",
    "toolbar.reasoning": "推論の強度",
    "toolbar.recent": "最近の会話",
    "workspace.aUsefulLabelForThisLibrary": "このライブラリを識別しやすいラベル",
    "workspace.acceptedFieldDetails": "受理されたフィールド（詳細）",
    "workspace.addAnotherInput": "別の入力を追加",
    "workspace.advancedFileRegistration": "詳細なファイル登録",
    "workspace.askAgent": "Agent に質問",
    "workspace.attachFiles": "ファイルを添付",
    "workspace.bamDefaultSuffix": " （BAM の既定値）",
    "workspace.browseAResult": "結果を参照",
    "workspace.cancelTurn": "ターンをキャンセル",
    "workspace.close": "閉じる",
    "workspace.configuredResources": "設定済みのリソース",
    "workspace.conversationAndMessageComposer": "会話とメッセージ入力欄",
    "workspace.conversationMessages": "会話のメッセージ",
    "workspace.createASessionOrReopenOneToBegin": "セッションを新しく作成するか、開き直して始めてください。",
    "workspace.default": " （既定値）",
    "workspace.detailSection": "詳細セクション",
    "workspace.detailedEvidence": "詳細な根拠",
    "workspace.eG001": "例：001",
    "workspace.enterForANewLineCtrlEnterTo": "Enter で改行 · Ctrl / ⌘ + Enter で送信",
    "workspace.exactCategoricalField": "正確なカテゴリーフィールド",
    "workspace.exactSubjectId": "正確な対象 ID",
    "workspace.fileTransferProgress": "ファイル転送の進捗",
    "workspace.forAContingencyTable": "分割表用",
    "workspace.fragmentDefaultSuffix": " （フラグメントの既定値）",
    "workspace.inputsAndDeclarations": "入力と宣言",
    "workspace.loadEarlierMessages": "以前のメッセージを読み込む",
    "workspace.loadingFigure": "図を読み込んでいます…",
    "workspace.loadingModelChoices": "モデルの選択肢を読み込んでいます…",
    "workspace.maximumRecords": "最大レコード数",
    "workspace.messageAttachments": "メッセージの添付ファイル",
    "workspace.methodsParameters": "手法とパラメーター",
    "workspace.oneExplicitlyDeclaredLibrary": "明示的に宣言された単一のライブラリ",
    "workspace.recentConversationsThisBrowser": "最近の会話 · このブラウザー",
    "workspace.recordOffset": "レコードのオフセット",
    "workspace.registeredInput": "登録済みの入力",
    "workspace.reopen": "開き直す",
    "workspace.resizePanes": "ペインの幅を調整",
    "workspace.retrySameSubmission": "同じ送信を再試行",
    "workspace.reusableReferences": "再利用できる参照データ",
    "workspace.secondAcceptedResult": "2番目の受理済み結果",
    "workspace.secondCategoricalField": "2番目のカテゴリーフィールド",
    "workspace.selectAcceptedInputs": "この要求に必要な受理済みの結果を選択し、タスクを記述してください。",
    "workspace.selectedInputOrder": "選択した入力の順序",
    "workspace.showSupportedDetail": "対応する詳細を表示",
    "workspace.stepProvenance": "ステップの来歴",
    "workspace.subjectWhenRequired": "対象（必要な場合）",
    "workspace.supportedDetailedEvidence": "表示可能な詳細な根拠",
    "workspace.title": "Agent — 研究ワークスペース",
    "workspace.useAcceptedResultsAsInputs": "受理された結果を入力として使用",
    "workspace.useRegisteredInputs": "登録済みの入力を使用",
    "workspace.workspaceView": "ワークスペースの表示",
    "workspace.writeARequest": "要求を入力"
  },
  "ko": {
    "action.cancel": "취소",
    "action.done": "완료",
    "action.send": "보내기",
    "attachment.aR1R2BarcodeR3": "A: R1 + R2 바코드 + R3",
    "attachment.addAReferenceGenome": "참조 유전체 추가",
    "attachment.addAReusableLiftoverChain": "재사용 가능한 liftOver 체인 추가",
    "attachment.addGeneIdentifierMapping": "유전자 식별자 매핑 추가",
    "attachment.addGoAnnotations": "GO 주석 추가",
    "attachment.addGoOntology": "GO 온톨로지 추가",
    "attachment.addReferenceFasta": "참조 FASTA 추가",
    "attachment.addReusableGeneAnnotation": "재사용 가능한 유전자 주석 추가",
    "attachment.addReusableGeneRelationships": "재사용 가능한 유전자 관계 추가",
    "attachment.addSelected": "선택한 파일 추가",
    "attachment.bR1R2I2Barcode": "B: R1 + R2 + I2 바코드",
    "attachment.bamChoice": "설정된 BAM 입력 선택",
    "attachment.bamDefault": "명시적으로 설정된 BAM 컨텍스트 사용",
    "attachment.bamHelp": "이 BAM을 어떻게 처리할지 설명하세요. 필요한 입력이 부족하면 분석 전에 요청합니다.",
    "attachment.cellGroupingTsvCellIdGroup": "세포 그룹 TSV (cell_id, group)",
    "attachment.cellGroups": "세포 그룹",
    "attachment.changedReference": "대기 중인 참조 데이터 요청이 변경되었습니다. 해당 질문을 다시 여세요.",
    "attachment.checking": "선언된 구성 파일을 확인하고 라이브러리 구성을 마무리하는 중…",
    "attachment.choose": "파일 선택",
    "attachment.chooseASupportedLayout": "지원하는 레이아웃 선택",
    "attachment.chooseChain": "체인 선택",
    "attachment.chooseFasta": "FASTA 선택",
    "attachment.chooseFileToRegister": "등록할 파일 선택",
    "attachment.chooseGene2GoFile": "gene2go 파일 선택",
    "attachment.chooseGtfOrGff": "GTF 또는 GFF 선택",
    "attachment.chooseMappingFile": "매핑 파일 선택",
    "attachment.chooseOboFile": "OBO 파일 선택",
    "attachment.chooseRelationshipsTsv": "관계 TSV 선택",
    "attachment.chooseTheEncoding": "인코딩 선택",
    "attachment.chooseTheReadRole": "리드 역할 선택",
    "attachment.chooseUploaded": "업로드한 파일 선택",
    "attachment.chunk": "청크",
    "attachment.completeFastqLibrary": "FASTQ 라이브러리 구성 완료",
    "attachment.completedLibraryLabel": "구성이 완료된 라이브러리의 레이블",
    "attachment.completingLibrary": "라이브러리 구성을 마무리하는 중…",
    "attachment.configuredHint": "업로드한 소스에 사용할 설정된 입력 또는 선언을 선택하세요.",
    "attachment.declareFastq": "업로드 전에 각 파일의 역할과 인코딩을 선언하세요. 파일 이름으로 역할을 지정하지 않습니다. 레인과 청크별로 필요한 역할의 파일을 모두 업로드하세요. 선택 사항인 I1도 지원합니다. 등록된 파일을 교체하려면 새 라이브러리 이름을 선언하세요.",
    "attachment.eligibilityNotice": "파일이 이 메시지에 첨부됩니다. 업로드만으로 파일의 적격성이 확인되거나 분석이 완료되지는 않습니다.",
    "attachment.emptyQueue": "업로드를 기다리는 파일이 없습니다. 첨부 파일 없이 메시지를 보낼 수 있습니다.",
    "attachment.externalFragments": "외부 단편",
    "attachment.failedRetry": "업로드하지 못했습니다. 이 파일의 업로드를 다시 시도하세요.",
    "attachment.fastaIndex": "FAI 인덱스(선택 사항, 생략 시 생성)",
    "attachment.fastqChoice": "설정된 FASTQ 입력 선택",
    "attachment.fastqDefault": "명시적으로 설정된 FASTQ 컨텍스트 사용",
    "attachment.fastqHelp": "이 FASTQ 라이브러리를 어떻게 처리할지 설명하세요. 필요한 참조 데이터와 바코드는 분석에 따라 달라집니다.",
    "attachment.fastqLibrary": "FASTQ 라이브러리",
    "attachment.fileCountLimit": "메시지당 최대 16개 파일",
    "attachment.fileEncoding": "파일 인코딩",
    "attachment.fileLimits": "메시지당 최대 16개 파일 · 파일당 {size}",
    "attachment.fileRegistered": "{name} · {role} · 등록됨",
    "attachment.fileSelected": "{file} · 선택됨. 요청을 보내기 전에 이 파일을 업로드하세요.",
    "attachment.fileTypeToRegister": "등록할 파일 형식",
    "attachment.files": "파일",
    "attachment.fragmentChoice": "승인된 단편 선언 선택",
    "attachment.fragmentDefault": "명시적으로 설정된 단편 기본값 사용",
    "attachment.fragmentHelp": "참조 데이터, 소스 프로필, 네임스페이스를 포함하는 승인된 단편 선언 세트를 선택하세요. 충족되지 않은 전제 조건은 요청을 보낼 때 표시합니다.",
    "attachment.fragments": "단편",
    "attachment.gzipFastq": "gzip 압축 FASTQ",
    "attachment.h5adMatrix": "H5AD 행렬",
    "attachment.help": "파일을 첨부하거나 등록된 입력을 선택하세요. 업로드해도 분석이 시작되지 않습니다.",
    "attachment.i1OptionalIndex": "I1 (선택적 인덱스)",
    "attachment.i2BarcodeLayoutB": "I2 (바코드, 레이아웃 B)",
    "attachment.indexedFragments": "단편 + TBI",
    "attachment.inputRoles": "선택한 각 입력의 용도를 설명하세요. 설정된 입력에서 관련 설정을 가져올 수 있습니다.",
    "attachment.interrupted": "업로드가 중단되었습니다. 등록을 복구하려면 같은 파일로 다시 시도하세요.",
    "attachment.interruptedRetry": "업로드가 중단되었습니다. 이 파일의 업로드를 다시 시도하세요.",
    "attachment.lane": "레인",
    "attachment.libraryName": "라이브러리 이름",
    "attachment.libraryReady": "{name} · 라이브러리가 등록되었습니다. 메시지에 분석 내용을 설명하세요. 단편을 생성하려면 적격성이 확인된 컨텍스트가 필요합니다.",
    "attachment.libraryUnselected": "{name} · 라이브러리가 등록되었으나 선택되지 않았습니다. 이 라이브러리를 선택하려면 현재 입력 선택을 해제하세요.",
    "attachment.limit": "이 서버의 파일당 한도 {limit}을 초과합니다. 이 파일을 제거하거나 운영자에게 한도 상향을 요청한 뒤 다시 시도하세요.",
    "attachment.memberIdentity": "{name} · {library} · {role} · 레인 {lane} / 청크 {chunk}",
    "attachment.memberReady": "{name} · 구성 파일이 등록되었습니다. 선언한 나머지 역할의 파일을 업로드한 뒤 FASTQ 라이브러리 구성을 완료하세요.",
    "attachment.missingSubmission": "저장된 턴을 찾을 수 없습니다. 계속하려면 세션을 다시 여세요.",
    "attachment.mixedInputs": "새 H5AD 첨부 파일과 이전에 선택한 입력이 함께 있습니다. 보내기 전에 이전 입력 선택을 해제하거나 새 H5AD 첨부 파일을 제거하세요.",
    "attachment.ncbiTaxonomyIdForANewSpecies": "새 종의 NCBI 분류군 ID",
    "attachment.noRetained": "이 세션에 사용할 수 있는 업로드 파일이 없습니다.",
    "attachment.noStructuredInputs": "구조화된 입력 없음",
    "attachment.noUploadedInputSelected": "선택된 업로드 입력 없음",
    "attachment.orderedInputs": "입력을 순서대로 선택하고 메시지에 각 입력의 역할을 설명하세요. H5AD 또는 정확한 그룹 대응표 TSV 파일을 최대 8개 선택할 수 있습니다. 입력을 선택해도 분석이 시작되지 않습니다.",
    "attachment.pairedTbiIndexOptional": "대응하는 TBI 인덱스(선택 사항)",
    "attachment.parameterScope": "값과 그 값을 적용할 작업을 지정하세요.",
    "attachment.plainFastq": "비압축 FASTQ",
    "attachment.progress": "{file} 업로드 진행률",
    "attachment.r1Genomic": "R1 (유전체 리드)",
    "attachment.r2ABarcodeBGenomic": "R2 (A: 바코드 / B: 유전체 리드)",
    "attachment.r3GenomicLayoutA": "R3 (유전체 리드, 레이아웃 A)",
    "attachment.readLayout": "리드 레이아웃",
    "attachment.refreshLost": "새로고침 후에는 전송을 재개할 수 없습니다. 파일을 제거한 뒤 다시 선택하세요.",
    "attachment.registered": "{name} · 등록됨. Agent에 요청할 내용을 작성한 뒤 메시지를 보내세요.",
    "attachment.registeredEligibility": "업로드됨 · 분석 시 적격성 확인",
    "attachment.registeredInputs": "등록된 입력",
    "attachment.registeredUnselected": "{name} · 등록되었으나 선택되지 않았습니다. 이 파일을 선택하려면 현재 입력 선택을 해제하세요.",
    "attachment.registering": "전송이 완료되었습니다. 등록 대기 중…",
    "attachment.registrationFailed": "파일을 등록하지 못했습니다.",
    "attachment.remove": "제거",
    "attachment.removeAttachment": "첨부 파일 제거",
    "attachment.removeFile": "파일 제거",
    "attachment.removeIndex": "인덱스 제거",
    "attachment.removeSelected": "선택한 입력에서 {name} 제거",
    "attachment.reopenReference": "대기 중인 참조 데이터 요청을 다시 여세요.",
    "attachment.requestRejected": "요청이 거부되었습니다",
    "attachment.retry": "다시 시도",
    "attachment.retryUpload": "업로드 다시 시도",
    "attachment.roleOfTheNextFile": "다음 파일의 역할",
    "attachment.scatacSeqBam": "scATAC-seq BAM",
    "attachment.scatacSeqFastqLibrary": "scATAC-seq FASTQ 라이브러리",
    "attachment.selectLibraryMembers": "선언한 라이브러리 하나에서 등록이 완료된 구성 파일을 선택하세요. 대화 요청에서 선택하기 전에 라이브러리 구성을 완료하세요.",
    "attachment.serverUploadsDisabled": "이 서버에는 파일 업로드가 설정되어 있지 않습니다.",
    "attachment.share": "향후 연구실 분석을 위해 공유",
    "attachment.shared": "공유 라이브러리에서 사용 가능",
    "attachment.sharedDisabled": "공유 참조 라이브러리가 설정되어 있지 않습니다.",
    "attachment.sharedEmpty": "이 세션에는 아직 재사용할 수 있는 참조 데이터가 없습니다.",
    "attachment.sharedOpen": "참조 데이터를 보려면 세션을 여세요.",
    "attachment.sharedReferenceHelp": "업로드한 참조 데이터는 비공개입니다. 향후 분석에서 연구실 동료가 사용해도 되는 참조 데이터만 공유하세요. 실험 데이터 세트는 공유 라이브러리에 추가되지 않습니다.",
    "attachment.sourceSelected": "{files} · 선택됨. 요청을 보내기 전에 이 소스를 업로드하세요.",
    "attachment.title": "데이터 첨부",
    "attachment.tooMany": "메시지 하나에 최대 16개 파일을 첨부할 수 있습니다. 더 추가하려면 파일을 제거하세요.",
    "attachment.transferCompleteRegistering": "전송 완료 · 등록 중…",
    "attachment.unavailable": "이 서버에서는 첨부 파일을 사용할 수 없습니다.",
    "attachment.unconfirmed": "이 첨부 파일을 확인할 수 없습니다. 세션을 다시 열어 다시 시도하거나 첨부 파일을 제거하세요.",
    "attachment.unknownSubmission": "제출 상태를 확인할 수 없습니다. 같은 요청으로 다시 시도하거나 세션을 다시 여세요.",
    "attachment.unreadable": "업로드 응답을 읽을 수 없습니다. 등록을 복구하려면 같은 파일로 다시 시도하세요.",
    "attachment.unspecified": "지정되지 않음",
    "attachment.upload": "업로드",
    "attachment.uploadFailed": "업로드 실패",
    "attachment.uploadGeneIdentifierMapping": "유전자 식별자 매핑 업로드",
    "attachment.uploadGoAnnotations": "GO 주석 업로드",
    "attachment.uploadGoOntology": "GO 온톨로지 업로드",
    "attachment.uploadNewFiles": "새 파일 업로드",
    "attachment.uploadProgress": "{file} 업로드 중 · {percent}%",
    "attachment.uploadReusableGeneAnnotation": "재사용 가능한 유전자 주석 업로드",
    "attachment.uploadReusableGeneRelationships": "재사용 가능한 유전자 관계 업로드",
    "attachment.uploadReusableLiftoverChain": "재사용 가능한 liftOver 체인 업로드",
    "attachment.uploadReusableReferenceFasta": "재사용 가능한 참조 FASTA 업로드",
    "attachment.uploadStart": "{file} 업로드 중…",
    "attachment.uploading": "업로드 중",
    "attachment.verifyReference": "참조 데이터를 업로드했습니다. 선택한 과학 리소스를 검증하는 중…",
    "attachment.waitForUploads": "업로드가 끝날 때까지 기다리세요. 실패한 파일은 보내기 전에 다시 시도하거나 제거하세요.",
    "attachment.waitingToUpload": "업로드 대기 중",
    "clarification.continue": "확인하고 계속",
    "clarification.correct": "정보 수정",
    "clarification.pending": "추가 확인 필요",
    "clarification.plotField": "이 그림의 색상에 사용할 관측 필드를 선택하세요.",
    "clarification.plotFieldCount": "{field} (관측 범주 {count}개)",
    "clarification.previousReference": "이전에 참조로 사용",
    "clarification.provideDetails": "추가 정보 필요",
    "clarification.roleFile": "{role} 파일",
    "clustering.actualCount": "실제 클러스터 수",
    "clustering.aswStrategy": "ASW 선택",
    "clustering.binarySearch": "이진 탐색",
    "clustering.candidate": "보관한 후보",
    "clustering.candidateAccepted": "보관한 후보를 채택함",
    "clustering.candidateLabel": "클러스터 {count}개 · 해상도 {resolution}",
    "clustering.conflictQuestion": "어떤 클러스터링 설정을 사용할까요?",
    "clustering.countSource": "목표 수의 출처",
    "clustering.directCount": "네이티브 클러스터 수 직접 지정",
    "clustering.explicitCount": "지정한 수 사용",
    "clustering.explicitSettings": "요청한 네이티브 설정 사용",
    "clustering.fixedCount": "고정 클러스터 수",
    "clustering.fixedResolution": "고정 해상도",
    "clustering.lowerResolution": "해상도 하한",
    "clustering.matchStatus": "일치 상태",
    "clustering.matched": "정확히 일치",
    "clustering.maxTrials": "최대 시도 횟수",
    "clustering.nativeDefaults": "네이티브 기본값",
    "clustering.observedCategories": "범주 {count}개",
    "clustering.recordedValue": "기록된 값 {value}",
    "clustering.referenceCount": "관찰된 참조 범주 수 계산",
    "clustering.referenceField": "참조 레이블 필드",
    "clustering.referenceQuestion": "목표 수를 결정할 참조 레이블 필드를 선택하세요. 필드 옆 숫자는 관찰된 범주 수입니다.",
    "clustering.selectedResolution": "선택된 해상도",
    "clustering.strategy": "클러스터링 매개변수 전략",
    "clustering.targetCount": "목표 클러스터 수",
    "clustering.targetStrategy": "목표 클러스터 수 탐색",
    "clustering.trials": "탐색 시도 횟수",
    "clustering.unmatched": "정확히 일치하는 결과를 찾지 못함",
    "clustering.upperResolution": "해상도 상한",
    "composer.hint": "분석 내용을 설명하거나 결과에 관해 질문하거나 Agent의 질문에 답하세요…",
    "composer.keyboardHelp": "Enter로 전송 · Shift+Enter로 줄 바꿈",
    "composer.resizeHeight": "메시지 입력란 높이 조절",
    "conversation.acceptedContinuation": "이어서 진행한 결과가 승인되었습니다. 이전 중단 알림은 앞선 시도에 관한 것입니다.",
    "conversation.attachAFile": "파일 첨부",
    "conversation.attachedToThisRequest": "이 요청에 첨부됨",
    "conversation.awaitingInputSelection": "입력 선택 대기 중",
    "conversation.checkpoint": "기록된 기준 리비전: {revision} · 세대: {generation}",
    "conversation.chooseATissueScope": "조직 범위 선택",
    "conversation.chooseFile": "파일 선택",
    "conversation.continueFromThisResult": "이 결과에서 계속",
    "conversation.emptyHistory": "아직 턴 기록이 없습니다.",
    "conversation.exactCitations": "정확한 인용 출처",
    "conversation.explanation": "설명",
    "conversation.missingTargets": "이 턴에서 참조한 결과의 세부 정보가 저장되지 않았습니다.",
    "conversation.modelProfile": "모델은 이 턴에 기록된 프로필로 식별합니다.",
    "conversation.no": "아니요",
    "conversation.noneSpecified": "지정된 항목 없음",
    "conversation.notUsedByThisRequest": "이 요청에서 사용하지 않음",
    "conversation.openingWorkspace": "작업 공간 여는 중…",
    "conversation.output": "출력",
    "conversation.readyToRun": "분석 준비가 끝났습니다. 진행할 준비가 되면 시작하세요.",
    "conversation.recoverSavedProgress": "저장된 진행 상태 복구",
    "conversation.recoveringSavedProgress": "저장된 진행 상태 복구 중…",
    "conversation.refreshAnalysisInputs": "사용 가능한 입력 새로고침",
    "conversation.researcher": "나",
    "conversation.resultReference": "참조한 결과",
    "conversation.resumeAnalysis": "분석 재개",
    "conversation.revision": "리비전",
    "conversation.runPreparedAnalysis": "준비된 분석 실행",
    "conversation.savedResponse": "저장된 응답",
    "conversation.selectedForAnalysis": "분석용으로 선택됨",
    "conversation.startWithYourDataOrAQuestion": "데이터나 질문으로 시작하세요.",
    "conversation.subject": "대상",
    "conversation.title": "대화",
    "conversation.turn": "턴",
    "conversation.turnDetails": "턴 세부 정보",
    "conversation.turnHistory": "턴 기록",
    "conversation.unusedAttachments": "이 요청에서 사용하지 않은 첨부 파일이 있습니다",
    "conversation.useThisFile": "이 파일 사용",
    "conversation.useUploadedFiles": "업로드한 파일 사용",
    "conversation.usedInTheAcceptedAnalysis": "승인된 분석에 사용됨",
    "conversation.viewResultDetails": "결과 세부 정보 보기",
    "conversation.welcomeHelp": "파일을 첨부하거나 알아보고 싶은 내용을 작성하세요.",
    "conversation.yes": "예",
    "downloadError.compact": "통합 내보내기를 사용할 수 없어도 간략한 결과는 계속 이용할 수 있습니다.",
    "downloadError.heading": "다운로드를 준비하지 못했습니다",
    "downloadError.retry": "분석 탭으로 돌아가 다운로드를 다시 시도하세요. 승인된 과학적 결과는 계속 이용할 수 있습니다.",
    "downloadError.title": "분석 파일 다운로드",
    "downloads.png": "원본 PNG 다운로드",
    "editor.advancedParameters": "고급 매개변수",
    "editor.annotationMethod": "주석 방법",
    "editor.applyAndContinue": "적용하고 계속",
    "editor.boolean": "불리언",
    "editor.cellTypeAnnotation": "세포 유형 주석",
    "editor.choice": "선택 항목",
    "editor.chooseFunction": "이 값을 적용할 함수 선택",
    "editor.chooseTrueOrFalse": "true 또는 false를 선택하세요.",
    "editor.cluster": "클러스터",
    "editor.enterAJsonArray": "JSON 배열을 입력하세요.",
    "editor.enterAJsonObject": "JSON 객체를 입력하세요.",
    "editor.enterAValueOfAtLeastMinimum": "{minimum} 이상의 값을 입력하세요.",
    "editor.enterCommaSeparatedNumbers": "숫자를 쉼표로 구분해 입력하세요.",
    "editor.functionRequested": "요청된 네이티브 함수",
    "editor.functionRequired": "이 매개변수에 해당하는 요청된 네이티브 함수를 선택하세요.",
    "editor.geneActivityFunction": "Gene Activity 함수",
    "editor.geneActivityUseX": "Gene Activity의 use_x",
    "editor.jsonArray": "JSON 배열",
    "editor.jsonObject": "JSON 객체",
    "editor.keepRecorded": "{name} 값을 입력하거나 기록된 값을 그대로 두세요.",
    "editor.markerReference": "마커 참조 데이터",
    "editor.maximumAnnotationDepth": "최대 주석 깊이",
    "editor.noChanges": "실행하기 전에 매개변수를 하나 이상 변경하세요.",
    "editor.noParams": "이 단계에는 조정할 수 있는 매개변수가 없습니다.",
    "editor.number": "숫자",
    "editor.numberList": "숫자 목록",
    "editor.numberOrText": "숫자 또는 텍스트",
    "editor.parameterNameRequiresANumber": "매개변수 {name}에는 숫자가 필요합니다.",
    "editor.parameterNameRequiresAWholeNumber": "매개변수 {name}에는 정수가 필요합니다.",
    "editor.pendingValue": "대기 중인 요청을 계속하려면 요청된 값을 입력하세요.",
    "editor.population": "집단",
    "editor.preserveOmission": " · 값이 기록되지 않았습니다. 생략 상태를 유지하려면 비워 두세요.",
    "editor.previousValue": " · 기록된 이전 값: {value}",
    "editor.readOnly": "읽기 전용",
    "editor.recordedDefault": " · 생략 시 네이티브 값 또는 기본값: {value}",
    "editor.recordedExecutionDetails": "기록된 실행 세부 정보",
    "editor.recordedSettings": "기록된 설정",
    "editor.resolveQuestion": " · 이 질문에 답하려면 값을 입력하세요.",
    "editor.run": "변경 사항으로 실행",
    "editor.selectAll": "모두 선택",
    "editor.selectedAnalysis": "선택한 분석 {selected} · 변경 사항만 제출합니다. 지원되는 경우 변경하지 않은 단계를 재사용합니다.",
    "editor.set": "{name} 설정",
    "editor.setNull": "{name}을(를) 명시적 null로 설정",
    "editor.sharedPreparation": "공통 준비",
    "editor.staleDialog": "대화가 변경되었습니다. 원하는 결과의 매개변수 대화 상자를 다시 여세요.",
    "editor.supplyRequestedParameter": "요청된 매개변수 입력",
    "editor.text": "텍스트",
    "editor.textList": "텍스트 목록",
    "editor.tissueContext": "조직 컨텍스트",
    "editor.title": "매개변수 조정",
    "editor.valueType": "{step}의 {argument} 값 유형",
    "editor.youCanSupplyThisValueInYourReply": "답변에서 이 값을 지정할 수도 있습니다.",
    "error.applicationFailed": "애플리케이션이 이 턴을 완료하지 못했습니다.",
    "error.attachmentsDisabled": "분석용 첨부 파일이 설정되어 있지 않습니다.",
    "error.bamLibraryContextRequired": "이 BAM에 대한 보정된 CB 선언이 확인된 승인된 paired-ATAC 라이브러리 컨텍스트를 선택하세요.",
    "error.bamProfileRequired": "단편을 준비하기 전에 적격성이 확인된 paired-ATAC BAM 소스 프로필을 선택하세요.",
    "error.bamReferenceRequired": "이 BAM과 호환되는 승인된 사람/hg38 또는 생쥐/mm10 참조 번들을 선택하세요.",
    "error.bamResourceAmbiguous": "BAM 컨텍스트 기본값이 여러 개 설정되어 있습니다. 단편을 준비하기 전에 적격성이 확인된 컨텍스트를 명시적으로 선택하세요.",
    "error.bamSourceMismatch": "계획에서 선택한 등록 BAM 및 적격성이 확인된 컨텍스트를 사용하지 않습니다.",
    "error.bamSourceRequired": "이 적격성 확인 컨텍스트를 사용하기 전에 BAM 소스를 업로드하고 선택하세요.",
    "error.binaryStream": "파일을 바이너리 스트림으로 보내세요.",
    "error.changedSession": "세션이 변경되었습니다. 새 턴을 제출하기 전에 세션을 다시 여세요.",
    "error.downloadBusy": "다운로드 처리 용량이 가득 찼습니다. 진행 중인 다운로드가 끝나면 이 파일을 다시 시도하세요.",
    "error.epizooResourceConsumptionMismatch": "계획에서 선택한 EpiZoo 리소스와 선언을 사용하지 않습니다.",
    "error.epizooResourceRequired": "추론에 사용할 승인된 EpiZoo 대상 모델을 선택하세요.",
    "error.fastqCollectionIncomplete": "FASTQ 라이브러리에 필요한 리드 역할이 누락되었습니다.",
    "error.fastqCollectionInvalid": "FASTQ 라이브러리 선언이 서로 충돌하거나 지원하지 않는 레이아웃 또는 역할을 사용합니다.",
    "error.fastqCollectionRequired": "구성 파일에 대한 분석 작업을 요청하기 전에 FASTQ 라이브러리 구성을 완료하고 선택하세요.",
    "error.fastqLibraryContextRequired": "이 FASTQ 소스, 바코드 정책, 네임스페이스와 해당 허용 목록을 연결하는 승인된 라이브러리 컨텍스트를 선택하세요.",
    "error.fastqReferenceRequired": "이 FASTQ 라이브러리와 호환되는 승인된 사람/hg38 또는 생쥐/mm10 참조 번들을 선택하세요.",
    "error.fastqResourceAmbiguous": "FASTQ 컨텍스트 기본값이 여러 개 설정되어 있습니다. 단편을 준비하기 전에 적격성이 확인된 컨텍스트를 명시적으로 선택하세요.",
    "error.fastqSourceMismatch": "계획에서 선택한 등록 FASTQ 라이브러리 및 적격성이 확인된 컨텍스트를 사용하지 않습니다.",
    "error.fastqSourceRequired": "이 적격성 확인 컨텍스트를 사용하기 전에 FASTQ 라이브러리를 업로드하고 구성을 완료하세요.",
    "error.fileLimit": "승인된 분석 파일이 설정된 다운로드 한도를 초과합니다.",
    "error.fileUnavailable": "승인된 분석 파일을 사용할 수 없거나 다운로드 대상이 아닙니다.",
    "error.fragmentsNamespaceRequired": "이 단편 소스의 처리 네임스페이스를 선언하세요.",
    "error.fragmentsProfileRequired": "지원되는 외부 단편 소스 프로필을 선언하세요.",
    "error.fragmentsReferenceRequired": "선언한 종 및 어셈블리에 맞는 승인된 참조 번들을 선택하세요.",
    "error.fragmentsResourceAmbiguous": "단편 기본값이 여러 개 설정되어 있습니다. 참조 및 소스 선언을 명시적으로 선택하세요.",
    "error.fragmentsResourceRequired": "승인된 단편 참조 및 소스 선언을 선택하거나 운영자에게 설정을 요청하세요.",
    "error.fragmentsSourceMismatch": "계획에서 선택한 등록 단편 소스와 선언을 사용하지 않습니다.",
    "error.fragmentsSourceRequired": "이 선언을 사용하기 전에 외부 단편 소스를 업로드하고 선택하세요.",
    "error.genericRequest": "Agent가 이 요청을 완료하지 못했습니다.",
    "error.h5adSourceMismatch": "계획에서 선택한 등록 H5AD를 사용하지 않습니다.",
    "error.h5adSpeciesRequired": "대상 모델 추론을 위해 데이터 세트의 종을 선언하세요.",
    "error.httpOperation": "요청한 HTTP 작업을 사용할 수 없습니다.",
    "error.incompleteIndex": "대응하는 인덱스의 전송이 완료되지 않았습니다.",
    "error.intentBinding": "해석한 요청을 제시된 데이터나 결과에 연결하지 못했습니다. 새 분석은 시작되지 않았습니다.",
    "error.interruptedRecovery": "응답을 저장하기 전에 상호작용이 중단되었습니다. 계속하려면 새 메시지를 보내세요. 분석 실행은 재개되지 않았습니다.",
    "error.invalidHttp": "HTTP 요청이 유효하지 않습니다.",
    "error.invalidInput": "대화형 요청이 유효하지 않습니다.",
    "error.invalidSession": "세션을 사용할 수 없거나 세션이 유효하지 않습니다.",
    "error.localResourceAccessInvalid": "로컬 소스를 사용할 수 없거나 승인된 소스 정책의 범위를 벗어났습니다.",
    "error.localResourceBindingInvalid": "등록된 입력의 연결 또는 명시된 과학적 선언이 유효하지 않습니다.",
    "error.localResourceConflict": "이 등록 식별자는 이미 다른 소스 레코드에 사용되었습니다.",
    "error.localResourceConsumptionMismatch": "계획에서 선택한 과학 리소스 연결을 그대로 사용하지 않습니다.",
    "error.localResourceDeclarationRequired": "분석 입력에 필요한 명시적 선언이 누락되었습니다.",
    "error.localResourceDiscoveryLimit": "등록 리소스 목록이 지원 한도를 초과합니다.",
    "error.localResourceIntegrityInvalid": "로컬 소스의 바이트가 등록 당시의 내용과 일치하지 않습니다.",
    "error.localResourceOperationUnsupported": "로컬 리소스 연결에서는 이 작업을 지원하지 않습니다.",
    "error.localResourceRecordInvalid": "로컬 리소스 레코드가 불완전하거나 손상되었거나 유효하지 않습니다.",
    "error.localResourceTypeUnsupported": "선언된 로컬 입력 유형을 지원하지 않습니다.",
    "error.localResourceUnavailable": "등록된 로컬 리소스를 사용할 수 없습니다.",
    "error.matrixLimit": "승인된 행렬이 설정된 다운로드 한도를 초과합니다.",
    "error.matrixUnavailable": "승인된 행렬을 사용할 수 없거나 다운로드 대상이 아닙니다.",
    "error.missingArtifact": "승인된 표시용 산출물을 사용할 수 없습니다.",
    "error.missingPresentation": "이 과거 턴에는 표시된 응답의 저장 기록이 없습니다.",
    "error.missingReference": "요청한 턴, 리비전 또는 참조를 사용할 수 없습니다.",
    "error.missingScientificFile": "승인된 분석 파일을 사용할 수 없습니다.",
    "error.missingSession": "이 대화는 더 이상 이 서버에 없습니다.",
    "error.modelLimit": "승인된 모델 체크포인트가 설정된 다운로드 용량을 초과합니다.",
    "error.modelUnavailable": "요청한 모델 프로필이 제공되지 않거나 사용할 수 없습니다.",
    "error.multiInputRoleInvalid": "선택한 입력마다 지원되는 서로 다른 분석 역할이 필요합니다.",
    "error.multiInputSourceMismatch": "계획에서 선택한 입력을 선언된 분석 역할에 맞게 사용하지 않습니다.",
    "error.nativeExecutionBusy": "설정된 네이티브 실행 슬롯이 사용 중입니다. 추가 작업은 시작되지 않았습니다. 운영자에게 가용 여부를 확인해 달라고 요청하세요.",
    "error.nativeExecutionFailed": "격리된 네이티브 작업이 실패했습니다. 운영자 진단이 보존되었습니다. 과학적 결론이나 자동 재시도는 생성되지 않았습니다.",
    "error.nativeExecutionTimeout": "네이티브 작업이 설정된 실행 시간을 초과했습니다. 작업의 프로세스 트리를 중지했으며 자동 재시도는 수행되지 않았습니다.",
    "error.nativeExecutionUnavailable": "설정된 네이티브 실행 백엔드를 사용할 수 없거나 정리 여부를 확인하지 못했습니다. 운영자에게 실행 진단을 확인해 달라고 요청하세요. 자동 재시도는 수행되지 않았습니다.",
    "error.nativeMemoryExhausted": "네이티브 작업이 설정된 메모리 리소스를 소진했습니다. 과학적 결과의 승인, 자동 재시도 및 데이터 축소는 수행되지 않았습니다.",
    "error.nativeScientificRuntime": "격리된 과학 런타임을 사용할 수 없거나 호환되지 않습니다. 운영자에게 복구를 요청한 후 다시 시도하세요.",
    "error.nativeScientificRuntimeNamed": "격리된 과학 런타임 {runtime}을 사용할 수 없거나 호환되지 않습니다. 운영자에게 복구를 요청한 후 다시 시도하세요.",
    "error.planningInterrupted": "재개할 수 있는 계획이 저장되기 전에 계획 수립이 중단되었습니다.",
    "error.pngType": "이 산출물은 지원되는 PNG 그림이 아닙니다.",
    "error.processing": "이 턴은 이미 처리 중입니다.",
    "error.processingInterrupted": "응답을 저장하기 전에 처리가 중단되었습니다. 기존 분석 결과는 보존되었습니다. 다시 열거나 재시도해도 분석을 다시 실행하지 않습니다.",
    "error.referenceQualification": "참조 데이터 적격성 확인에 실패했습니다. FASTA, 선택 사항인 FAI, 각 특성의 정확한 콘티그와 좌표를 확인하세요.",
    "error.requestFailed": "애플리케이션이 이 요청을 완료하지 못했습니다.",
    "error.requestSize": "요청 크기가 너무 큽니다.",
    "error.runCancelled": "체크포인트에서 실행이 취소되었습니다.",
    "error.sameOrigin": "동일 출처의 Agent 애플리케이션을 사용하세요.",
    "error.savedEvidence": "이 답변에 필요한 저장된 근거를 사용할 수 없거나 근거가 유효하지 않습니다.",
    "error.scientificArgumentsInvalid": "과학 도구의 인수가 유효하지 않습니다.",
    "error.sendJson": "유효한 JSON 요청을 보내세요.",
    "error.stepCancelled": "실행이 취소되어 이 단계가 시작되지 않았습니다.",
    "error.turnConflict": "이 턴 식별자는 이미 다른 제출에 사용되었습니다.",
    "error.unreachable": "Agent에 연결할 수 없습니다. 상태 조회 또는 동일한 요청의 재시도를 위해 제출한 턴 ID를 보관합니다.",
    "error.unreadable": "Agent가 보낸 응답을 읽을 수 없습니다.",
    "error.uploadBusy": "업로드 처리 용량이 가득 찼습니다. 같은 첨부 파일로 다시 시도하세요.",
    "error.uploadConflict": "이 업로드 식별자는 이미 바이트나 메타데이터가 다른 파일에 사용되었습니다.",
    "error.uploadInterrupted": "파일 전송이 완료되지 않았습니다. 같은 첨부 파일로 다시 시도하세요.",
    "error.uploadRequest": "업로드 요청이 유효하지 않습니다.",
    "error.uploadRequestInvalid": "유효한 업로드 식별자와 파일 이름을 지정해 파일 하나를 보내세요.",
    "error.uploadStorageExhausted": "업로드 공간이 가득 찼거나 디스크 할당량에 도달했습니다. 운영자에게 공간 확보를 요청한 뒤 같은 첨부 파일로 다시 시도하세요.",
    "error.uploadStorageInvalid": "관리되는 업로드 위치를 사용할 수 없거나 안전하지 않습니다.",
    "error.uploadStorageLimit": "관리되는 업로드 위치가 파일 수 한도에 도달했습니다.",
    "error.uploadTooLarge": "첨부 파일이 설정된 업로드 크기 한도를 초과합니다.",
    "error.uploadTooLargeDetailed": "설정된 파일당 업로드 한도는 {max_bytes}바이트입니다. 이 입력에 대한 upload_max_bytes 설정을 운영자에게 확인하세요.",
    "error.workersBusy": "로컬 턴 작업자가 모두 사용 중입니다. 잠시 후 이 요청을 다시 제출하세요.",
    "evidence.authorityScope": "근거의 적용 범위",
    "evidence.availability": "이용 가능 상태: {status}\n범위: {scope} · 세대: {generation}",
    "evidence.backgroundHits": "배경 집합의 적중 수(K)",
    "evidence.backgroundSize": "배경 집합(N)",
    "evidence.checks": "승인된 검증 항목",
    "evidence.chooseField": "승인된 필드를 선택한 뒤 ‘근거 보기’를 눌러 정확한 값을 확인하세요.",
    "evidence.contract": "결과 규약",
    "evidence.coverage": "포함 범위",
    "evidence.dependency": "의존 단계: {step}",
    "evidence.derivation": "기술에 사용한 자료 출처와 포함 범위",
    "evidence.digest": "근거 SHA",
    "evidence.displayFailure": "승인된 근거를 받았으나 이 브라우저에서 표시하지 못했습니다. 페이지를 새로고침해 다시 시도하세요.",
    "evidence.downloadReport": "근거 보고서 다운로드",
    "evidence.facts": "승인된 범위 내 사실",
    "evidence.limitations": "제한 사항",
    "evidence.lineage": "승인된 계보 정보",
    "evidence.missingAuthority": "이 승인된 결과에는 재사용 가능한 과학적 근거가 없습니다.",
    "evidence.missingValue": "승인된 값 없음",
    "evidence.noSections": "이 출력에는 검토된 상세 근거 섹션이 없습니다.",
    "evidence.noValue": "이용 가능한 승인된 값이 없습니다.",
    "evidence.notRecorded": "기록 없음",
    "evidence.omitted": "생략됨",
    "evidence.operation": "승인된 작업: {operation}.",
    "evidence.output": "원본 출력",
    "evidence.partialCoverage": "일부 범위만 포함합니다. 생략된 기록이 없다는 뜻은 아닙니다.",
    "evidence.priorInput": "이전에 승인된 입력 사용: {argument}. 이 연결은 이전 입력의 재사용을 나타냅니다.",
    "evidence.reading": "승인된 근거를 읽는 중…",
    "evidence.recordedNull": "기록된 null",
    "evidence.recovery": "복구 규약",
    "evidence.renderFailure": "승인된 근거를 표시하지 못했습니다.",
    "evidence.reportHelp": "승인된 사실, 출처 및 한계가 포함된 전체 근거 기록을 다운로드합니다.",
    "evidence.reportTitle": "근거 및 출처",
    "evidence.run": "원본 실행",
    "evidence.runSha": "실행 결과 SHA",
    "evidence.show": "근거 보기",
    "evidence.step": "원본 단계",
    "evidence.stepSha": "승인된 단계 SHA",
    "evidence.targetHits": "대상 집합의 적중 수(O)",
    "evidence.targetSize": "대상 집합(n)",
    "evidence.tool": "도구",
    "evidence.unavailable": "사용 불가",
    "evidence.unsupported": "지원되지 않음",
    "evidence.verification": "검증 및 출처",
    "figure.ambiguousMarkers": " 네이티브 순위로 특성 열을 고유하게 식별할 수 없어 선택한 중복 이름 {count}개를 생략했습니다. 전체 마커 근거를 확인하세요.",
    "figure.analysisFigure": "분석 그림",
    "figure.annotationLevel": "주석 수준",
    "figure.annotationUmapCaption": "원본 소스 계보와 세포 순서를 정확히 반영해 승인된 UMAP을 계층 주석에 따라 색으로 구분했습니다. 최종 레이블은 상속될 수 있으며 annotation_status에 이번 회차의 근거가 기록되어 있습니다. 회색은 미할당을 뜻합니다. 기존 좌표를 재사용했습니다.",
    "figure.attributionCaption": "선택한 세포 그룹의 염기별 부호 있는 기여도를 공통 축에 표시합니다. 회색 구간은 인코딩되지 않은 염기입니다.",
    "figure.categoricalCaption": "승인된 UMAP 좌표를 기록된 범주형 필드에 따라 색으로 구분했습니다. 제공되거나 예측된 레이블은 독립적인 검증 자료가 아닙니다.",
    "figure.clusterUmapCaption": "승인된 네이티브 군집화 그룹에 따라 UMAP을 색으로 구분했습니다. 분리는 관찰된 양상이며 세포 정체성에 대한 독립적 검증이 아닙니다.",
    "figure.clusteringCaption": "기록된 참조 레이블과 군집화의 일치도입니다. 해석은 참조 레이블의 출처와 독립성에 따라 달라집니다.",
    "figure.clusteringMetrics": "클러스터링 일치도",
    "figure.compositionCaption": "최종 cell_type_final 레이블은 상위 분기에서 상속될 수 있습니다. 이번 회차의 annotation_status에는 모호하거나 미해결인 근거가 남습니다. 상속된 레이블은 독립적이고 확신도 높은 아형 판정이 아닙니다. 분기 식별자는 계산상 집단을 가리키며 생물학적 참값을 나타내지 않습니다.",
    "figure.coordinateCaption": "승인된 UMAP 좌표입니다. 이 좌표 그림 자체가 클러스터나 세포 유형 할당을 의미하지는 않습니다.",
    "figure.figures": "그림",
    "figure.finalAnnotation": "최종 주석",
    "figure.genericCaption": "게시된 그림입니다. 아래 출처 정보를 확인하세요.",
    "figure.hierarchyCaption": "승인된 분기 관계와 실제 중단 결과입니다. 계산상 세분된 집단은 독립적으로 검증된 세포 유형이 아닙니다.",
    "figure.historicalCaption": "승인된 이전 PNG입니다. 그림 대상의 메타데이터가 없어 선택한 필드와의 연관성을 확인할 수 없습니다.",
    "figure.inspect": "원래 크기의 PNG 열기",
    "figure.inspectAction": "자세히 보기",
    "figure.markerDotCaption": "승인된 Gene Activity입니다. 색은 log1p(평균 Gene Activity), 크기는 활성이 0보다 큰 세포의 비율입니다. 대표적인 양성 네이티브 마커를 표시합니다. 접근성에서 도출한 활성으로, 측정한 RNA 발현이나 독립적인 검증이 아닙니다.",
    "figure.markerHeatmapCaption": "색은 log1p(승인된 Gene Activity의 평균)입니다. 대표적인 양성 네이티브 마커를 표시합니다. 접근성에서 도출한 활성으로, 측정한 RNA 발현이 아닙니다. 표시 범위에 포함된 그룹과 유전자 이름은 그림에서 확인할 수 있습니다.",
    "figure.markerUmapCaption": "색은 추가 정규화 없는 log1p(Gene Activity)입니다. 모든 세포가 같은 승인된 UMAP을 사용합니다. 접근성에서 도출한 활성은 측정한 RNA 발현이 아닙니다. 네이티브 마커는 후보 주석과 클러스터 내 이질성을 살피는 데 유용하지만 독립적인 근거가 아니며 독립적인 생물학적 검증을 제공하지 않습니다.",
    "figure.missingUmap": "이 결과를 게시할 때 호환되는 승인된 UMAP이 없었습니다.",
    "figure.motifWindowCaption": "음영은 후보 구간을, 아래 막대는 처음 보고된 Tomtom 일치의 정렬 구간을 나타냅니다. 보고서에는 모든 일치 항목이 있습니다.",
    "figure.previewUnavailable": "그림 미리 보기를 사용할 수 없습니다. 저장된 PNG를 다운로드해 확인하세요. 분석은 다시 실행되지 않았습니다.",
    "figure.qcCaption": "저장된 네이티브 QC 측정값과 이를 산출한 집단의 기록입니다. 결측값을 명시하며 필터링 후에 프로필을 다시 계산하지 않습니다. 임곗값은 선택한 필터링 결과에 해당합니다.",
    "figure.reusedCoordinates": "승인된 UMAP 좌표 출처: {coordinateSource}. 범주: {field}(출처: {labelSource}). 이 그림을 그리기 위해 UMAP을 적합하지 않았습니다. 정확한 출처는 기술 보고서에 저장되어 있습니다.",
    "figure.technicalReport": "기술 보고서",
    "guidance.candidateIdentity": "{capability} · 후보 {candidate} · 제안된 턴 {turn}",
    "guidance.details": "세부 정보",
    "guidance.evidenceHandles": "근거 핸들",
    "guidance.explicitInputs": "명시된 입력",
    "guidance.guidanceScope": "제안 범위",
    "guidance.historical": "기록된 리비전: {id}",
    "guidance.missingReadiness": "이 과거 후보에는 실행 준비 상태 메타데이터가 저장되지 않았습니다.",
    "guidance.missingRevision": "이 과거 표시 기록에는 당시 리비전 메타데이터가 저장되지 않았습니다.",
    "guidance.option": "선택 항목",
    "guidance.planNotes": "계획 설명",
    "guidance.planPreparation": "계획 설명 및 준비 조건",
    "guidance.readiness": "실행 준비 상태",
    "guidance.registered": "등록됨",
    "guidance.requestScope": "요청 범위",
    "guidance.requiredParameters": "필수 매개변수",
    "guidance.requiredPorts": "필수 포트",
    "guidance.requirements": "분석 요건",
    "guidance.start": "이 분석 시작",
    "guidance.title": "제안된 분석",
    "native.acceptedResult": "승인된 결과",
    "native.argumentAcceptedResult": "{name}의 승인된 결과",
    "native.argumentBoolean": "{name} 불리언",
    "native.argumentChoice": "{name} 선택 항목",
    "native.argumentColumn": "{name} 열",
    "native.argumentInputType": "{name} 입력 유형",
    "native.argumentMatrixOrientation": "{name} 행렬 방향",
    "native.argumentSource": "{name} 소스",
    "native.argumentSparseFormat": "{name} 희소 형식",
    "native.argumentTableFormat": "{name} 표 형식",
    "native.argumentUpload": "{name} 업로드",
    "native.argumentValue": "{name} 값",
    "native.awaitingAcceptance": "승인 대기 중",
    "native.callDetails": "호출 세부 정보",
    "native.callDetailsUnavailable": "호출 세부 정보를 사용할 수 없습니다.",
    "native.callId": "호출 ID",
    "native.cellsFeatures": "세포 × 특성",
    "native.chooseAFunction": "함수 선택…",
    "native.chooseAPackage": "패키지 선택…",
    "native.chooseAnAcceptedOutput": "승인된 출력 선택…",
    "native.chooseAnUploadedFile": "업로드된 파일 선택…",
    "native.chooseFile": "{name}에 사용할 파일 선택",
    "native.classes": "클래스",
    "native.completed": "완료됨",
    "native.completedWithoutADataResult": "반환된 데이터 결과 없이 완료되었습니다.",
    "native.configuration": "설정",
    "native.constructor": "GOEnrichmentStudyNS 생성자 옵션",
    "native.constructorHint": "선택적 생성자 JSON (namespaces, propagate_counts, alpha, methods)",
    "native.csvCommaSeparated": "CSV (쉼표 구분)",
    "native.csvTsvColumnList": "CSV / TSV 열 → 목록",
    "native.csvTsvDataframe": "CSV / TSV → DataFrame",
    "native.csvTsvMatrix": "CSV / TSV → 행렬",
    "native.datasetDimensions": "CellDataset 기본값 · human_num_ccres={human}, mouse_num_ccres={mouse}. 편집 가능한 값은 사전 학습 모델의 차원을 사용합니다.",
    "native.default": "기본값",
    "native.disabledByNativeOptions": "네이티브 옵션에 의해 비활성화됨",
    "native.documentation": "네이티브 문서",
    "native.downloadUnavailable": "다운로드할 수 없습니다.",
    "native.downloads": "다운로드",
    "native.empty": "저장된 호출이 아직 없습니다",
    "native.emptyCollection": "빈 컬렉션입니다.",
    "native.emptyHelp": "반환값, 변경된 입력 및 파일이 여기에 표시됩니다.",
    "native.emptyString": "지정됨 · 빈 문자열",
    "native.epizooTrainer": "EpiZoo 트레이너",
    "native.exactColumnName": "정확한 열 이름",
    "native.executionDiagnostic": "네이티브 실행: {execution}. {diagnostic}",
    "native.explicitNull": "지정됨 · 명시적 null",
    "native.featuresCellsTranspose": "특성 × 세포(전치)",
    "native.figurePreviewOnly": "저장 이미지에 그림이 보존됩니다. Python Figure 및 Axes 객체는 복원할 수 없습니다.",
    "native.finalizing": "마무리 중",
    "native.finishSavedResult": "저장된 결과 처리 마무리",
    "native.function": "함수",
    "native.functionCall": "함수 호출",
    "native.goAnnotation": "GO 주석",
    "native.goOntology": "GO 온톨로지",
    "native.h5adAnndata": "H5AD → AnnData",
    "native.h5adRMatrix": "H5AD → R 행렬",
    "native.handle": "핸들",
    "native.heading": "저장된 출력",
    "native.incompleteNativeComponents": "완료되지 않은 네이티브 구성 요소",
    "native.index": "인덱스",
    "native.indexedReferenceGenome": "인덱싱된 참조 유전체",
    "native.inputs": "입력",
    "native.integerRange": "{name}: 이 브라우저가 정확히 표현할 수 있는 정수를 입력하세요",
    "native.jsonValueListOrObject": "JSON 값, 목록 또는 객체",
    "native.latest": "최신",
    "native.length": "길이",
    "native.libraryCheckpointStateDictionary": "라이브러리 체크포인트 상태 딕셔너리",
    "native.libraryGoStudy": "라이브러리 참조 데이터로 생성한 GOEnrichmentStudyNS",
    "native.loading": "불러오는 중…",
    "native.managedOutputFilename": "관리되는 출력 파일 이름",
    "native.member": "구성 요소",
    "native.model": "사전 학습된 모델",
    "native.modelFromLibrary": "라이브러리의 모델",
    "native.modelOptions": "모델 구성 옵션입니다. 연속값 재구성에는 EpiAgent_MSE 또는 EpiZooDI를 선택하세요.",
    "native.modifiedArgument": "변경된 {name}",
    "native.modifiedInput": "변경된 입력",
    "native.names": "이름",
    "native.nativeDataloader": "네이티브 DataLoader",
    "native.nativeDefault": "네이티브 기본값",
    "native.nativeFileInput": "네이티브 파일 입력",
    "native.nativeWorkspaceView": "네이티브 작업 공간 보기",
    "native.newWorkspace": "새 작업 공간",
    "native.noFunctionMetadataAvailable": "이용 가능한 함수 메타데이터가 없습니다.",
    "native.noFunctionsAvailable": "이용 가능한 함수가 없습니다.",
    "native.noInstalledPackagesAvailable": "사용할 수 있는 설치된 패키지가 없습니다.",
    "native.noSignature": "설치된 함수의 시그니처를 확인할 수 없습니다.",
    "native.nullOption": "명시적 null",
    "native.number": "유한한 숫자를 입력하세요.",
    "native.numericArray": "수치 배열",
    "native.numpyArrayFile": "NumPy 배열 파일",
    "native.omitted": "생략됨",
    "native.package": "패키지",
    "native.parameterValue": "매개변수 값",
    "native.parameters": "매개변수",
    "native.partialScientificResult": "부분 분석 결과",
    "native.pinnedDnabert2Tokenizer": "버전이 고정된 DNABERT2 토크나이저",
    "native.pinnedSeamConfiguration": "고정된 SEAM 설정",
    "native.populationGeneIdsAsAJsonList": "집단 유전자 ID를 JSON 목록으로 지정",
    "native.populationIds": "집단 유전자 ID",
    "native.previewRows": "행 미리 보기",
    "native.previewUnavailable": "미리 보기를 사용할 수 없습니다.",
    "native.producedFiles": "생성된 파일",
    "native.rType": "R 유형",
    "native.rdsRestoration": "설치된 R에서 saveRDS/readRDS 왕복을 확인했습니다. 이식성은 테스트하지 않았습니다.",
    "native.readingFunctionMetadata": "함수 메타데이터 읽는 중…",
    "native.readingInstalledFunctions": "설치된 함수 읽는 중…",
    "native.readingInstalledPackages": "설치된 패키지 읽는 중…",
    "native.recordedArguments": "기록된 인수",
    "native.recovering": "복구 중…",
    "native.reference": "참조 유전체",
    "native.required": "필수",
    "native.returnValue": "반환값",
    "native.run": "함수 실행",
    "native.runIdentity": "실행",
    "native.savedCalls": "저장된 호출",
    "native.seamCheckpointFromLibrary": "라이브러리의 SEAM 체크포인트",
    "native.selectGenome": "인덱싱된 참조 유전체 선택",
    "native.selectGoAnnotation": "GO 주석 선택",
    "native.selectGoOntology": "GO 온톨로지 선택",
    "native.selectReferenceGenome": "참조 유전체 선택…",
    "native.session": "세션",
    "native.slots": "슬롯",
    "native.sourceBytes": "소스 바이트 수",
    "native.sourceMime": "소스 MIME",
    "native.sourceSha256": "소스 SHA-256",
    "native.sparseMatrix": "희소 행렬",
    "native.submitted": "제출됨",
    "native.submittingFunction": "함수 호출 제출 중…",
    "native.supplied": "지정됨",
    "native.tsvTabSeparated": "TSV (탭 구분)",
    "native.uploadedCheckpointStateDictionary": "업로드한 체크포인트 상태 딕셔너리",
    "native.uploading": "업로드 중…",
    "native.validated": "검증됨",
    "native.value": "값",
    "parameterHelp.clusterCount": "네이티브 함수에 전달되는 클러스터 수입니다.",
    "parameterHelp.components": "이웃 그래프를 구성하는 데 사용할 주성분 수입니다.",
    "parameterHelp.countingStrategy": "절편, 삽입 또는 쌍을 이룬 삽입 중 무엇을 집계할지 선택합니다.",
    "parameterHelp.directedGraph": "그래프의 간선을 방향이 있는 것으로 처리합니다.",
    "parameterHelp.distanceMetric": "세포를 비교하는 데 사용하는 거리 척도입니다.",
    "parameterHelp.edgeWeights": "클러스터링에 그래프의 간선 가중치를 사용합니다.",
    "parameterHelp.hardNeighborCutoff": "각 세포의 이웃을 지정한 수의 최근접 이웃으로 제한합니다.",
    "parameterHelp.iterations": "네이티브 함수에 전달되는 반복 횟수입니다.",
    "parameterHelp.metricOptions": "선택한 거리 척도에 적용할 옵션입니다.",
    "parameterHelp.neighbors": "각 세포에서 고려할 최근접 이웃 수입니다.",
    "parameterHelp.neighborsKey": "사용할 저장된 이웃 그래프의 키입니다.",
    "parameterHelp.neighborsMethod": "이웃 간 거리를 그래프 연결로 변환하는 방법입니다.",
    "parameterHelp.pairwiseKey": "{slot}에 있는 쌍별 인접 행렬의 키입니다.",
    "parameterHelp.randomSeed": "무작위 선택을 재현하기 위한 시드입니다.",
    "parameterHelp.representation": "입력 데이터에 있는 표현의 정확한 키를 사용하세요.",
    "parameterHelp.resolution": "해상도는 그래프를 얼마나 세밀하게 분할할지 제어합니다.",
    "parameterHelp.restrictGroups": "관측 필드에서 선택한 범주에만 클러스터링을 적용합니다.",
    "parameterHelp.resultKey": "함수가 결과를 저장할 데이터 키입니다.",
    "parameterHelp.returnCopy": "네이티브 함수에 복사본을 요청합니다.",
    "preparation.addPopulation": "각 집단을 대기 목록에 추가한 뒤 선택을 완료하세요.",
    "preparation.additionalMatrix": "추가 학습 행렬",
    "preparation.allCategories": "모든 범주",
    "preparation.analyzeIndependently": "개별 분석",
    "preparation.anatomy": "현재 해부학적 설명: {anatomy}.",
    "preparation.anchorSpeciesGeneAnnotation": "기준 종의 유전자 주석",
    "preparation.annotationSource": "주석을 달 원본 카운트 데이터 세트를 제공하고 식별하세요.",
    "preparation.associationScopes": "{scopes}에 대해 형질과 연관된 유전체 좌표를 제공하세요.",
    "preparation.backgroundGeneIdentifierColumn": "배경 유전자 식별자 열",
    "preparation.barcodeExtraction": "바코드 추출",
    "preparation.barcodeRegex": "바코드 정규식",
    "preparation.barcodeRegexChoice": "정규식으로 바코드 추출",
    "preparation.barcodeTag": "바코드 태그",
    "preparation.barcodeTagChoice": "BAM 태그에서 바코드 추출",
    "preparation.barcodesFromMultipleSamples": "여러 시료의 바코드",
    "preparation.basisForTheEffectiveGenomeSize": "유효 유전체 크기 산정 근거",
    "preparation.binaryAccessibility": "이진 접근성(0 또는 1)",
    "preparation.ccreGroups": "{label} 항목을 하나 이상 선택하세요. 각 선택 항목에는 공유 및 종 특이적 cCRE 토큰 수가 표시됩니다.",
    "preparation.cellGroupingField": "세포 그룹 필드",
    "preparation.cellSelectionHistory": "세포 선택 이력",
    "preparation.cellsAlreadySelectedByTheStudy": "연구에서 이미 선택한 세포",
    "preparation.chooseOperand": "이 분석에서 어떤 {label} 항목을 사용할까요?",
    "preparation.chooseOperandForTask": "「{purpose}」에 어떤 {label}을 사용할까요?",
    "preparation.chooseStep": "이 {label} 설정을 어느 분석 단계에 적용할까요?",
    "preparation.chromosomeSizesReference": "염색체 크기 참조 데이터",
    "preparation.configuredResource": "이 소스에 어떤 설정된 과학 리소스를 사용할까요?",
    "preparation.confirmOperand": "{label} 항목의 값이 {value}인지 확인해 주세요.",
    "preparation.contextChanged": "기록된 과학적 맥락이 변경되었거나 사용할 수 없습니다.",
    "preparation.continueComposition": "군집화 및 구성 분석 계속",
    "preparation.continuePairs": "cCRE 짝짓기 계속",
    "preparation.controlCoordinateConvention": "대조군 좌표 규약",
    "preparation.controlGroupingField": "대조군 그룹화 필드",
    "preparation.controlPopulations": "대조 집단",
    "preparation.coordinateConflict": "선택한 입력의 {label} 정보가 서로 다릅니다. 올바른 값을 알려 주세요.",
    "preparation.coordinateConvention": "좌표 규약",
    "preparation.crossSpeciesGeneRelationships": "종 간 유전자 관계",
    "preparation.deNovo": "de novo 전이로 전환",
    "preparation.declarationDetails": "{label}: {details}",
    "preparation.depthFiltered": "단편 수로 이미 필터링한 바코드",
    "preparation.dnaRecords": "DNA 레코드",
    "preparation.effectiveGenomeSize": "유효 유전체 크기",
    "preparation.fragmentCounts": "절편 카운트",
    "preparation.geneAnnotationReference": "유전자 주석 참조 데이터",
    "preparation.generateUmap": "UMAP 생성",
    "preparation.genomeSizeQuestion": "이 어셈블리와 분석 범위에서 MACS3에 사용할 유효 유전체 크기는 몇 염기인가요?",
    "preparation.goOperands": "GO 풍부도 분석에 사용할 {label} 항목을 하나 이상 선택하세요.",
    "preparation.groupingField": "그룹화 필드",
    "preparation.human": "사람",
    "preparation.incompatibleRepresentation": "요청한 {method} 모델은 선택한 입력({species})과 호환되지 않습니다. 대신 {alternative}을 사용하시겠습니까?",
    "preparation.inputAssembly": "참조 유전체 어셈블리",
    "preparation.inputMatrix": "입력 행렬",
    "preparation.inputMatrixQuestion": "{matrix}의 값은 무엇을 나타내나요?",
    "preparation.inputMatrixTfidfQuestion": "{matrix}의 값은 무엇을 나타내나요? 이 답변에 따라 TF-IDF를 적용할지, 이미 정규화된 값을 사용할지 결정됩니다.",
    "preparation.inputOrganism": "입력 세포의 생물종",
    "preparation.insertionCounts": "삽입 위치 카운트",
    "preparation.interrupted": "분석이 시작되기 전에 준비가 중단되었습니다. 답변은 저장되었습니다.",
    "preparation.louvainClusters": "Louvain 클러스터",
    "preparation.macroCcreGroups": "macro-cCRE 그룹",
    "preparation.motifOperand": "모티프 풍부도 분석에 사용할 {label} 항목을 선택하세요.",
    "preparation.mouse": "생쥐",
    "preparation.nativeTfidf": "기본 TF-IDF로 이미 정규화된 접근성",
    "preparation.numberOfClusters": "클러스터 수",
    "preparation.oneBasedClosed": "1부터 시작하는 닫힌 구간",
    "preparation.orientedGenomicWindows": "방향을 고려한 유전체 구간",
    "preparation.pairedInsertionCounts": "쌍끝 삽입 카운트",
    "preparation.pairingDirections": "짝짓기 방향",
    "preparation.partnerMatrix": "짝을 이루는 종의 행렬",
    "preparation.partnerSpeciesGeneAnnotation": "상대 종의 유전자 주석",
    "preparation.peakCounts": "피크별 카운트",
    "preparation.poolSelectedPopulations": "선택한 집단 합치기",
    "preparation.populationAnalysis": "집단 분석",
    "preparation.populationQuestion": "이 소스의 세포 바코드는 어떻게 선택했나요?",
    "preparation.predictionGenes": "독립적인 예측에 사용할 유전자를 하나 이상 선택하세요. 각 레이블에 학습 시 역할이 표시됩니다.",
    "preparation.previousReferenceField": "{field} · 이전에 참조로 사용",
    "preparation.primaryPopulations": "주 분석 집단",
    "preparation.provideOperand": "이 분석에 사용할 {label} 항목을 제공하세요.",
    "preparation.publishedGroups": "확인된 그룹 구성을 게시했습니다({before} → {after}개 그룹).",
    "preparation.publishedGroupsAndPairs": "확인된 그룹 구성을 게시했습니다({before} → {after}개 그룹). macro-cCRE 쌍도 게시했습니다.",
    "preparation.questionStale": "이 질문이 변경되었거나 이미 답변했습니다.",
    "preparation.readGroupChoice": "BAM 리드 그룹 태그 사용(barcode_tag=RG)",
    "preparation.referenceAnnotationField": "참조 주석 필드",
    "preparation.referenceGenome": "참조 유전체",
    "preparation.referenceGroups": "평가할 참조 세포 그룹을 선택하세요.",
    "preparation.referenceMatrix": "참조 행렬",
    "preparation.refinedGroups": "세분화된 그룹",
    "preparation.regulatoryCategory": "조절 범주",
    "preparation.regulatoryGroups": "조절 그룹",
    "preparation.representationMethod": "표현 학습 방법",
    "preparation.resumeUnavailable": "이 분석에는 재개할 수 있는 준비 작업이 없습니다.",
    "preparation.retainedGroups": "선택한 그룹 구성을 유지했습니다({before}개 그룹).",
    "preparation.retainedPairs": "선택한 그룹 구성을 유지하고 macro-cCRE 쌍을 게시했습니다.",
    "preparation.scalarQuestion": "{label}에 어떤 값을 사용할까요?",
    "preparation.searchTraits": "형질을 검색해 추가한 뒤 선택을 완료하세요.",
    "preparation.secondCoordinates": "두 번째 입력의 좌표 규약",
    "preparation.secondInputGroupingField": "두 번째 입력의 그룹화 필드",
    "preparation.secondInputPopulations": "두 번째 입력의 집단",
    "preparation.selectControls": "각 주 분석 집단에 대응하는 대조 집단을 선택하세요.",
    "preparation.selectModelGroups": "모델 세포 그룹을 선택하세요. 각 그룹을 선택한 모든 DNA 레코드와 조합해 분석합니다.",
    "preparation.selectOneOrMoreLabel": "{label} 항목을 하나 이상 선택하세요.",
    "preparation.selectTheGroupingField": "그룹화 필드를 선택하세요.",
    "preparation.selectedControls": "선택한 대조군",
    "preparation.selectedPopulations": "선택한 집단",
    "preparation.selectedValues": "{title}: {values}",
    "preparation.sequenceAndGroupAttributions": "서열 및 그룹 기여도",
    "preparation.sequenceAndGroupPairs": "서열과 그룹 쌍",
    "preparation.shared": "공유",
    "preparation.shuffledControl": "네이티브 셔플 대조군",
    "preparation.skipUmap": "UMAP 건너뛰기",
    "preparation.sourceField": "원본 데이터 필드",
    "preparation.species": "종",
    "preparation.speciesSpecific": "종 특이적",
    "preparation.stateBMatrix": "상태 B 행렬",
    "preparation.studyGeneIdentifierColumn": "연구 대상 유전자 식별자 열",
    "preparation.summedPeakSignal": "겹치는 피크의 접근성 신호 합계",
    "preparation.tissueHelp": "조직 범위를 지정하면 후보 세포 정체성의 검색 범위를 좁힐 수 있습니다. 조직을 모르면 모든 조직의 마커 근거를 사용할 수 있습니다.",
    "preparation.tissueQuestion": "세포 유형 주석에 사용할 조직 범위를 선택하세요.",
    "preparation.tissueScope": "조직 범위",
    "preparation.tissueUnrestricted": "조직 미상 / 조직 제한 없음",
    "preparation.trainedSequenceModel": "학습된 서열 모델",
    "preparation.trainingGenes": "학습할 교란을 선택하세요. 수치는 측정한 세포 수입니다. 유전자 선택을 해제하면 해당 유전자가 교란된 모든 세포를 학습에서 제외합니다.",
    "preparation.trainingGroups": "임베딩과 피크 접근성 모두에 기여하는 그룹을 선택하세요.",
    "preparation.umapQuestion": "UMAP을 생성할까요? 호환되는 UMAP 좌표를 찾을 수 없습니다. 시각화를 위해 UMAP을 계산하면 추가 분석이 실행됩니다.",
    "preparation.unavailableControl": "제공된 대조군에 사용할 수 있는 서열이 없습니다. 이용 가능한 대조 집단을 선택하거나 네이티브 셔플 대조군을 명시적으로 선택하세요. 대조 파일을 교체하려면 새 요청에 교체 파일을 첨부하세요.",
    "preparation.uncalledSample": "세포 판별을 아직 수행하지 않은 단일 시료",
    "preparation.ungrouped": "그룹화 없이 전체 입력 사용",
    "preparation.uploadAnnotation": "{species}({assembly})에 대해 재사용 가능한 GTF 또는 GFF를 업로드하세요.",
    "preparation.uploadArgument": "{argument} 업로드",
    "preparation.uploadChain": "매핑 기반 전이에 사용할 수 있도록 {assembly}에서 {destination_assembly}(으)로 변환하는 재사용 가능한 liftOver 체인을 업로드하세요.",
    "preparation.uploadGeneMapping": "NCBI gene_info 또는 버전이 명시된 매핑 TSV",
    "preparation.uploadGenome": "{species}({assembly})에 대해 재사용 가능한 참조 FASTA를 업로드하세요.",
    "preparation.uploadGo": "{species}에 대해 재사용 가능한 {format} 참조 데이터를 추가하세요.",
    "preparation.uploadIndexed": "{species}({assembly})의 인덱싱된 참조 데이터를 추가하세요.",
    "preparation.uploadRelationships": "{species} 및 {partner_species}의 버전이 명시된 유전자 관계 TSV를 업로드하세요.",
    "preparation.validationMatrix": "검증 행렬",
    "preparation.zeroBasedHalfOpen": "0부터 시작하는 반열린 구간",
    "progress.alsoRunning": "함께 실행 중: ",
    "progress.branch": "분기: ",
    "progress.childSteps": "완료된 네이티브 하위 단계: {completed_children}",
    "progress.elapsed": "경과 시간: {elapsed_seconds}초",
    "progress.embeddingInference": "세포 임베딩 추출",
    "progress.evaluatingReference": "참조 데이터 평가 중",
    "progress.failed": "실패",
    "progress.figuresDelivered": "그림 제공 완료",
    "progress.inferenceCells": "{completed}/{total}개 세포",
    "progress.interruptedNoAutomaticRetry": "중단되었습니다. 자동으로 다시 시도하지 않습니다.",
    "progress.iterations": "반복: {completed}/{total}회",
    "progress.level": "수준 {level}",
    "progress.loadingModel": "모델 불러오는 중",
    "progress.mostRecentNativeOperation": "최근 네이티브 작업: ",
    "progress.nativeOperationRunning": "실행 중인 네이티브 작업: ",
    "progress.nativeUnitActive": "네이티브 단위 작업 실행 중",
    "progress.operationId": "작업 ID: ",
    "progress.optimizerUpdates": "옵티마이저 업데이트 {updates}회",
    "progress.pending": "대기 중",
    "progress.pendingBranches": "확인된 대기 분기: {pending_branches}",
    "progress.preparingData": "데이터 준비 중",
    "progress.preparingOptimalTransport": "최적 수송 준비 중",
    "progress.ready": "준비됨",
    "progress.recordedOutcome": "기록된 결과: ",
    "progress.running": "실행 중",
    "progress.runningOperation": "실행 중: ",
    "progress.savingCheckpoint": "체크포인트 저장 중",
    "progress.savingResult": "결과 저장 중",
    "progress.skipped": "건너뜀",
    "progress.skippedUpdates": "건너뜀: {skipped}회",
    "progress.stepDetails": "실행 단계",
    "progress.stepProgress": "단계 진행 상태",
    "progress.stepsCompleted": "완료된 단계",
    "progress.submittingRequest": "요청 제출 중…",
    "progress.succeeded": "성공",
    "progress.training": "학습 중",
    "progress.trainingFinalizing": "반복 완료 · 학습 마무리 중",
    "progress.trainingIterations": "학습 반복 횟수",
    "progress.verifyingPublication": "게시 결과 검증 중",
    "reasoning.high": "높음",
    "reasoning.low": "낮음",
    "reasoning.max": "최대",
    "reasoning.medium": "중간",
    "reasoning.none": "없음",
    "reasoning.xhigh": "매우 높음",
    "recent.byId": "ID로 열기",
    "recent.clear": "최근 기록 지우기",
    "recent.clearHelp": "이 브라우저의 목록을 지웁니다. 열려 있는 대화와 저장된 분석은 ID로 계속 이용할 수 있습니다.",
    "recent.hint": "알고 있는 세션 ID 입력",
    "recent.noRecentConversations": "최근 대화 없음",
    "results.acceptedAndEffective": "승인된 값 및 실제 적용값",
    "results.acceptedArgument": "승인된 인수",
    "results.acceptedArtifact": "승인된 산출물",
    "results.additionalFiles": "추가 파일",
    "results.annotationHierarchy": "주석 계층 구조",
    "results.branchCoverage": "기록된 분기 요약입니다. 생략된 분기가 존재하지 않는다는 의미는 아닙니다. 전체 결과는 다운로드에서 확인할 수 있습니다.",
    "results.cellTypeComposition": "세포 유형 구성",
    "results.cells": "세포",
    "results.createdRevision": "생성된 결과 리비전 {revision} 보기",
    "results.current": "현재",
    "results.download": "다운로드",
    "results.earlierResult": "이전 결과",
    "results.empty": "승인된 결과가 여기에 표시됩니다. 대화에서 질문하거나 데이터를 첨부해 시작하세요.",
    "results.emptyPicker": "아직 결과 없음",
    "results.executionDuration": "실행 시간",
    "results.executionStepsForThisRevision": "이 리비전의 실행 단계",
    "results.explicitValue": "명시된 값",
    "results.features": "특성",
    "results.fileAnalysis": "간결한 분석 결과",
    "results.fileAnnotated": "주석이 추가된 데이터",
    "results.fileData": "과학 데이터 및 표",
    "results.fileIntegrated": "분석 결과가 포함된 원본 측정값",
    "results.fileStatistics": "통계 결과",
    "results.inspectField": "승인된 필드를 선택해 정확한 값과 출처를 확인하세요.",
    "results.inventoryOnly": "목록만",
    "results.item": "결과",
    "results.levelsReached": "도달한 수준",
    "results.loadingResults": "결과 불러오는 중…",
    "results.markerActivityDotPlot": "마커 활성 점도표",
    "results.markerActivityHeatmap": "마커 활성 히트맵",
    "results.missingEvidence": "이 출력 이름에 해당하는 승인된 근거를 사용할 수 없습니다.",
    "results.missingSummary": "승인된 요약을 사용할 수 없습니다. 이전 상세 출력은 계속 볼 수 있습니다.",
    "results.nBranches": "분기 수",
    "results.noAcceptedSummaryIsAvailable": "이용 가능한 승인된 요약이 없습니다.",
    "results.noDownloads": "이 결과에는 다운로드할 파일이 없습니다.",
    "results.noParametersRecordedForThisStep": "이 단계에 기록된 매개변수가 없습니다.",
    "results.operations": "작업",
    "results.parentMethods": "이전 작업은 각각의 결과에서 확인할 수 있습니다",
    "results.peaks": "피크",
    "results.previewUnavailable": "미리보기 사용 불가",
    "results.qcInputBarcodes": "QC 입력 바코드",
    "results.qcMeasurements": "QC 측정값",
    "results.qcRetainedBarcodes": "QC에서 유지된 바코드",
    "results.qualifications": "근거 범위 및 기술적 유의 사항",
    "results.recentResult": "최근 결과",
    "results.recordedEffectiveValue": "기록된 실제 적용값",
    "results.recordedInvocation": "기록된 호출",
    "results.recordedNativeDefault": "기록된 네이티브 기본값",
    "results.requestedRetryIfNeeded": "요청됨 · 필요시 다시 시도",
    "results.resultIdentity": "결과 식별 정보",
    "results.resultOutsideAvailableHistory": "조회 가능한 기록 범위 밖의 결과",
    "results.retainedFittedValue": "유지된 적합값",
    "results.reusedActivity": "승인된 Gene Activity를 재사용한 UMAP 좌표에 표시합니다. 적합이나 추가 정규화는 수행하지 않았습니다. 접근성에서 도출한 활성은 RNA 발현이나 독립적인 검증이 아닙니다.",
    "results.sameResult": "같은 결과",
    "results.seeAcceptedFieldsInDetails": "사용 가능한 승인 필드는 근거 보고서에서 확인할 수 있습니다.",
    "results.selectedByAgent": "Agent가 선택함",
    "results.selectedByAsw": "ASW로 선택함",
    "results.sharedCount": "승인된 출력 {count}개에 기록됨: {sources}. 개수가 같다는 사실만으로 동일한 세포를 공유한다고 볼 수 없습니다.",
    "results.sourceRuns": "원본 실행",
    "results.structuredAcceptedRecords": "구조화된 승인 레코드",
    "results.summary": "요약",
    "results.summaryBounded": "이 보기에서는 요약이 생략됩니다. 사용 가능한 승인 필드는 근거 보고서에서 확인할 수 있습니다.",
    "results.terminalPopulations": "말단 집단",
    "results.theRegisteredInput": "등록된 입력",
    "results.title": "결과",
    "results.umapCategoricalField": "UMAP · 범주형 필드",
    "results.umapCellTypeAnnotation": "UMAP · 세포 유형 주석",
    "results.umapClusters": "UMAP · 클러스터",
    "results.umapCoordinates": "UMAP 좌표",
    "results.umapMarkerActivity": "UMAP · 마커 활성",
    "results.viewRevision": "리비전 {revision} 보기",
    "selection.acceptAgentProposal": "Agent 제안 수락",
    "selection.add": "추가",
    "selection.addOrMove": "추가 또는 이동",
    "selection.agentProposal": "Agent 제안",
    "selection.agentRationale": "Agent 판단 근거",
    "selection.associations": "연관성",
    "selection.category": "범주",
    "selection.centroidCosine": "중심점 코사인 유사도",
    "selection.chooseACluster": "클러스터 선택",
    "selection.chooseAClusterToAddOrMove": "추가하거나 이동할 클러스터 선택",
    "selection.chooseValue": "값 선택",
    "selection.citedObservations": "인용된 관찰 결과",
    "selection.confirmEditedGrouping": "편집한 그룹 구성 확인",
    "selection.downloadReviewedEvidence": "검토한 근거 다운로드",
    "selection.exact": "정확히 일치",
    "selection.finalGroupName": "최종 그룹 이름",
    "selection.finish": "완료",
    "selection.giveEachGroupADistinctNameAndAt": "각 그룹에 서로 다른 이름을 지정하고 클러스터를 하나 이상 배정하세요.",
    "selection.group": "그룹",
    "selection.groups": "그룹 목록",
    "selection.includeDescendants": "하위 항목 포함",
    "selection.independentClusters": "독립 클러스터",
    "selection.keepCurrentGrouping": "현재 그룹 구성 유지",
    "selection.loadMore": "더 불러오기",
    "selection.mappedLoci": "매핑된 유전체 좌위",
    "selection.newGroup": "새 그룹",
    "selection.noMatchingTraits": "일치하는 형질 없음",
    "selection.none": "없음",
    "selection.normalizedGraphWeight": "정규화된 그래프 가중치",
    "selection.originalAgentRationale": "Agent의 원래 판단 근거",
    "selection.removeCluster": "클러스터 제거",
    "selection.removeGroup": "그룹 제거",
    "selection.researcherEditedMembership": "연구자가 편집한 그룹 소속",
    "selection.researcherEdits": "연구자 편집 사항",
    "selection.restoreAgentProposal": "Agent 제안 복원",
    "selection.search": "검색",
    "selection.searchTraits": "형질 검색",
    "selection.species": "종",
    "selection.studies": "연구",
    "selection.umapCentroidDistance": "UMAP 중심점 거리",
    "sequence.alignedAttribution": "정렬된 기여도",
    "sequence.alignedGroups": "정렬된 그룹",
    "sequence.alignedSequenceSegment": "정렬된 서열 구간",
    "sequence.attribution": "기여도",
    "sequence.attributionAndCandidateWindows": "기여도 및 후보 구간",
    "sequence.candidateOverview": "후보 개요",
    "sequence.candidateWindow": "후보 구간",
    "sequence.cellGroup": "세포 그룹",
    "sequence.dnaRecord": "DNA 레코드",
    "sequence.downloadNativeAlignment": "네이티브 정렬 다운로드",
    "sequence.downloadPng": "PNG 다운로드",
    "sequence.eValue": "E값",
    "sequence.individualScale": "개별 세로축 척도입니다. 값의 부호와 크기는 기록된 그대로 유지됩니다.",
    "sequence.loadingAcceptedSequenceResults": "승인된 서열 결과 불러오는 중…",
    "sequence.missingDetail": "승인된 서열 세부 정보를 사용할 수 없습니다.",
    "sequence.motifMatches": "모티프 일치",
    "sequence.nativeReportOrder": "네이티브 보고서 순서",
    "sequence.nativeTomtomAlignment": "네이티브 Tomtom 정렬",
    "sequence.negative": "음수",
    "sequence.next": "다음",
    "sequence.nextCandidates": "다음 후보",
    "sequence.nextOverview": "다음 개요",
    "sequence.noMatches": "이 후보에는 기록된 보고 기준을 충족하는 일치 항목이 없습니다.",
    "sequence.noPeaks": "이 프로필에 대해 유의미한 정보를 제공하는 후보 피크가 게시되지 않았습니다.",
    "sequence.optimalOffset": "최적 오프셋",
    "sequence.overlap": "겹침",
    "sequence.pValue": "P값",
    "sequence.positive": "양수",
    "sequence.previous": "이전",
    "sequence.previousCandidates": "이전 후보",
    "sequence.previousOverview": "이전 개요",
    "sequence.qValue": "Q값",
    "sequence.rebuildView": "보기 재구성",
    "sequence.regulatorySequenceResults": "조절 서열 결과",
    "sequence.reportedMatches": "보고된 일치 항목",
    "sequence.reportingRule": "보고 기준",
    "sequence.rowsReportMotifSimilarityPEAndQ": "각 행은 모티프 유사성을 보여 줍니다. P, E, Q 값은 일치에 대한 통계적 근거를 나타냅니다. 결합 및 조절 활성을 확인하려면 실험적 근거가 필요합니다.",
    "sequence.sharedScale": "그룹은 공통 세로축 척도와 정렬된 서열 축을 사용합니다. 개별 척도로 보려면 그룹 하나를 선택하세요.",
    "sequence.tfAndAccession": "전사 인자 및 등록 번호",
    "sequence.thisSavedFigureIsUnavailable": "이 저장된 그림을 사용할 수 없습니다.",
    "sequence.tomtomOrientation": "Tomtom 방향",
    "sequence.window": "구간",
    "status.analysisCompleted": "분석 완료",
    "status.analysisCompletedHistoricalResult": "분석 완료 · 이전 결과",
    "status.analysisFailed": "분석 실패",
    "status.analysisInProgress": "분석 진행 중",
    "status.answerAvailable": "답변 있음",
    "status.answerUnavailable": "답변을 사용할 수 없음",
    "status.cancelled": "취소됨",
    "status.interrupted": "중단됨",
    "status.planPrepared": "계획 준비 완료",
    "status.planning": "계획 중",
    "status.preparingResponse": "응답 준비 중…",
    "status.preparingResults": "분석이 완료되었습니다. 결과와 설명을 준비하고 있습니다.",
    "status.readyForExecution": "실행 준비 완료",
    "status.requestFailedBeforeAnalysisStarted": "분석 시작 전에 요청이 실패했습니다",
    "status.requestReceived": "요청 접수됨",
    "status.resultUnavailable": "결과를 사용할 수 없음",
    "status.revisionSelected": "리비전이 선택됨",
    "status.savedProgressRequiresRecovery": "저장된 진행 상태를 복구해야 합니다",
    "status.unavailable": "이용 불가",
    "summary.field.adjustedRandIndex": "ARI",
    "summary.field.ampSkippedUpdates": "AMP가 건너뛴 업데이트 횟수",
    "summary.field.assignmentRate": "할당률",
    "summary.field.averageMethod": "지표 평균 방식",
    "summary.field.cellOrderPreserved": "세포 순서 유지",
    "summary.field.checkpointOptimizerUpdates": "체크포인트 학습 중 옵티마이저 업데이트 성공 횟수",
    "summary.field.classifierAmpSkippedUpdates": "AMP가 건너뛴 분류기 업데이트 횟수",
    "summary.field.classifierOptimizerUpdates": "분류기 옵티마이저 업데이트 성공 횟수",
    "summary.field.completeness": "완전성",
    "summary.field.density": "밀도",
    "summary.field.embeddingDim": "임베딩 차원 수",
    "summary.field.executedIterations": "실행한 학습 반복 횟수",
    "summary.field.homogeneity": "동질성",
    "summary.field.mappedFraction": "매핑 비율",
    "summary.field.measurement": "과학적 측정",
    "summary.field.metricBackend": "지표 계산 백엔드",
    "summary.field.modelState": "모델 학습 상태",
    "summary.field.nConditions": "조건 수",
    "summary.field.nEvaluatedCells": "평가된 세포 수",
    "summary.field.nFeatures": "특징 수",
    "summary.field.nGroups": "그룹 수",
    "summary.field.nLists": "제출한 목록 수",
    "summary.field.nNeighbors": "이웃 수",
    "summary.field.nPeaks": "피크 수",
    "summary.field.nPredictedClusters": "예측 군집 수",
    "summary.field.nReferenceCategories": "참조 범주 수",
    "summary.field.nReferenceClasses": "참조 클래스 수",
    "summary.field.nReported": "보고된 레코드 수",
    "summary.field.nSequences": "서열 수",
    "summary.field.nTests": "요청한 검정 수",
    "summary.field.nValidTests": "유효한 검정 수",
    "summary.field.nnz": "0이 아닌 항목 수",
    "summary.field.normalizedMutualInformation": "NMI",
    "summary.field.optimizerUpdates": "옵티마이저 업데이트 성공 횟수",
    "summary.field.preparation": "모델 입력 준비",
    "summary.field.referenceCategoryCount": "관측된 참조 범주 수",
    "summary.field.requestedIterations": "요청한 학습 반복 횟수",
    "summary.field.species": "종",
    "summary.field.targetMatched": "목표 달성",
    "summary.field.vMeasure": "V-measure",
    "summary.value.averageMethod.arithmetic": "산술 평균",
    "summary.value.modelState.fineTuned": "미세 조정 완료",
    "summary.value.modelState.initialized": "초기화 완료",
    "summary.value.modelState.posttrained": "후속 학습 완료",
    "summary.value.modelState.pretrained": "사전 학습 완료",
    "summary.value.preparation.fragmentOverlapCounts": "절편 겹침 수",
    "summary.value.preparation.orderedCcreMatrix": "정렬된 cCRE 행렬",
    "summary.value.preparation.reorderedCcreMatrix": "재정렬된 cCRE 행렬",
    "task.analysis": "과학 분석",
    "task.analyzeGoEnrichment": "Gene Ontology 농축",
    "task.analyzeGwasEnrichment": "GWAS 연관 좌위 농축",
    "task.analyzeMotifEnrichment": "모티프 탐색 및 농축",
    "task.analyzeTfTargetEnrichment": "전사 인자 표적 농축",
    "task.buildReplicatePseudobulk": "반복을 고려한 의사 벌크",
    "task.buildScatacCellByFeatures": "조절 특징 행렬",
    "task.callScatacPeaks": "접근 가능한 피크",
    "task.clustering": "클러스터링",
    "task.clusteringUmap": "클러스터링 및 UMAP",
    "task.computeScatacQc": "scATAC 품질 관리",
    "task.differentialAccessibility": "차등 접근성",
    "task.evaluateCellClustering": "클러스터링 평가",
    "task.evaluateCellPredictions": "세포 예측 평가",
    "task.extractCellEmbeddings": "세포 임베딩",
    "task.fineTuneFoundationModel": "모델 학습",
    "task.imputeAccessibility": "접근성 대치",
    "task.inspectScatac": "데이터 세트 검사",
    "task.inspectScatacFragments": "프래그먼트 검사",
    "task.nativeFunction": "{package} 함수",
    "task.predictCellTypes": "세포 유형 예측",
    "task.prepareScatacFragments": "프래그먼트 준비",
    "task.transferCellLabels": "세포 레이블 전이",
    "toolbar.automatic": "자동",
    "toolbar.dark": "어두운 테마로 전환",
    "toolbar.language": "언어",
    "toolbar.light": "밝은 테마로 전환",
    "toolbar.mode": "Agent 모드",
    "toolbar.model": "대화 모델",
    "toolbar.new": "새 대화",
    "toolbar.reasoning": "추론 강도",
    "toolbar.recent": "최근 대화",
    "workspace.aUsefulLabelForThisLibrary": "이 라이브러리를 알아보기 쉬운 레이블",
    "workspace.acceptedFieldDetails": "승인된 필드(세부 정보)",
    "workspace.addAnotherInput": "다른 입력 추가",
    "workspace.advancedFileRegistration": "고급 파일 등록",
    "workspace.askAgent": "Agent에 질문",
    "workspace.attachFiles": "파일 첨부",
    "workspace.bamDefaultSuffix": " (BAM 기본값)",
    "workspace.browseAResult": "결과 찾아보기",
    "workspace.cancelTurn": "턴 취소",
    "workspace.close": "닫기",
    "workspace.configuredResources": "설정된 리소스",
    "workspace.conversationAndMessageComposer": "대화 및 메시지 작성란",
    "workspace.conversationMessages": "대화 메시지",
    "workspace.createASessionOrReopenOneToBegin": "세션을 새로 만들거나 기존 세션을 다시 열어 시작하세요.",
    "workspace.default": " (기본값)",
    "workspace.detailSection": "세부 정보 섹션",
    "workspace.detailedEvidence": "상세 근거",
    "workspace.eG001": "예: 001",
    "workspace.enterForANewLineCtrlEnterTo": "Enter로 줄 바꿈 · Ctrl / ⌘ + Enter로 보내기",
    "workspace.exactCategoricalField": "정확한 범주형 필드",
    "workspace.exactSubjectId": "정확한 대상 ID",
    "workspace.fileTransferProgress": "파일 전송 진행률",
    "workspace.forAContingencyTable": "분할표용",
    "workspace.fragmentDefaultSuffix": " (단편 기본값)",
    "workspace.inputsAndDeclarations": "입력 및 선언",
    "workspace.loadEarlierMessages": "이전 메시지 불러오기",
    "workspace.loadingFigure": "그림 불러오는 중…",
    "workspace.loadingModelChoices": "모델 선택 항목 불러오는 중…",
    "workspace.maximumRecords": "최대 레코드 수",
    "workspace.messageAttachments": "메시지 첨부 파일",
    "workspace.methodsParameters": "방법 및 매개변수",
    "workspace.oneExplicitlyDeclaredLibrary": "명시적으로 선언된 단일 라이브러리",
    "workspace.recentConversationsThisBrowser": "최근 대화 · 이 브라우저",
    "workspace.recordOffset": "레코드 오프셋",
    "workspace.registeredInput": "등록된 입력",
    "workspace.reopen": "다시 열기",
    "workspace.resizePanes": "작업 영역 너비 조절",
    "workspace.retrySameSubmission": "같은 요청 다시 제출",
    "workspace.reusableReferences": "재사용 가능한 참조 데이터",
    "workspace.secondAcceptedResult": "두 번째 승인된 결과",
    "workspace.secondCategoricalField": "두 번째 범주형 필드",
    "workspace.selectAcceptedInputs": "이 요청에 필요한 승인된 결과를 선택한 뒤 작업을 설명하세요.",
    "workspace.selectedInputOrder": "선택한 입력 순서",
    "workspace.showSupportedDetail": "지원되는 세부 정보 보기",
    "workspace.stepProvenance": "단계 출처",
    "workspace.subjectWhenRequired": "대상(필요한 경우)",
    "workspace.supportedDetailedEvidence": "지원되는 상세 근거",
    "workspace.title": "Agent — 연구 작업 공간",
    "workspace.useAcceptedResultsAsInputs": "승인된 결과를 입력으로 사용",
    "workspace.useRegisteredInputs": "등록된 입력 사용",
    "workspace.workspaceView": "작업 공간 보기",
    "workspace.writeARequest": "요청 작성"
  },
  "zh-CN": {
    "action.cancel": "取消",
    "action.done": "完成",
    "action.send": "发送",
    "attachment.aR1R2BarcodeR3": "A：R1 + R2 条形码 + R3",
    "attachment.addAReferenceGenome": "添加参考基因组",
    "attachment.addAReusableLiftoverChain": "添加可复用的 liftOver chain",
    "attachment.addGeneIdentifierMapping": "添加基因标识符映射",
    "attachment.addGoAnnotations": "添加 GO 注释",
    "attachment.addGoOntology": "添加 GO 本体",
    "attachment.addReferenceFasta": "添加参考 FASTA",
    "attachment.addReusableGeneAnnotation": "添加可复用基因注释",
    "attachment.addReusableGeneRelationships": "添加可复用基因关系表",
    "attachment.addSelected": "添加所选文件",
    "attachment.bR1R2I2Barcode": "B：R1 + R2 + I2 条形码",
    "attachment.bamChoice": "选择已配置的 BAM 输入",
    "attachment.bamDefault": "使用明确配置的 BAM 背景信息",
    "attachment.bamHelp": "请说明如何处理此 BAM 文件。分析前会提示补充缺少的输入。",
    "attachment.cellGroupingTsvCellIdGroup": "细胞分组 TSV（cell_id, group）",
    "attachment.cellGroups": "细胞分组",
    "attachment.changedReference": "待处理的参考资源请求已更改。请重新打开相应问题。",
    "attachment.checking": "正在检查已声明的成员并完成文库登记…",
    "attachment.choose": "选择文件",
    "attachment.chooseASupportedLayout": "选择支持的布局",
    "attachment.chooseChain": "选择 chain 文件",
    "attachment.chooseFasta": "选择 FASTA",
    "attachment.chooseFileToRegister": "选择要登记的文件",
    "attachment.chooseGene2GoFile": "选择 gene2go 文件",
    "attachment.chooseGtfOrGff": "选择 GTF 或 GFF",
    "attachment.chooseMappingFile": "选择映射文件",
    "attachment.chooseOboFile": "选择 OBO 文件",
    "attachment.chooseRelationshipsTsv": "选择基因关系 TSV",
    "attachment.chooseTheEncoding": "选择编码",
    "attachment.chooseTheReadRole": "选择读段角色",
    "attachment.chooseUploaded": "选择已有文件",
    "attachment.chunk": "分块",
    "attachment.completeFastqLibrary": "完成 FASTQ 文库登记",
    "attachment.completedLibraryLabel": "已完成的文库标签",
    "attachment.completingLibrary": "正在完成文库登记…",
    "attachment.configuredHint": "为已上传的数据选择配置好的输入或声明。",
    "attachment.declareFastq": "上传前请声明各文件的角色和编码。文件名不决定角色。请为每个测序通道和分块上传所有必需角色的文件，也可提供 I1。要替换已登记文件，请声明新的文库名称。",
    "attachment.eligibilityNotice": "附件将随本条消息发送，分析时会检查文件是否适用。",
    "attachment.emptyQueue": "没有待上传的文件。也可直接发送无附件的消息。",
    "attachment.externalFragments": "外部片段文件",
    "attachment.failedRetry": "上传失败，请重试此文件。",
    "attachment.fastaIndex": "FAI 索引（可选，省略时生成）",
    "attachment.fastqChoice": "选择已配置的 FASTQ 输入",
    "attachment.fastqDefault": "使用明确配置的 FASTQ 背景信息",
    "attachment.fastqHelp": "请说明如何处理此 FASTQ 文库。所需的参考资源和条形码信息取决于分析任务。",
    "attachment.fastqLibrary": "FASTQ 文库",
    "attachment.fileCountLimit": "每条消息最多可附加 16 个文件",
    "attachment.fileEncoding": "文件编码",
    "attachment.fileLimits": "每条消息最多可附加 16 个文件 · 每个文件不超过 {size}",
    "attachment.fileRegistered": "{name} · {role} · 已登记",
    "attachment.fileSelected": "{file} · 已选中。发送请求前请上传此文件。",
    "attachment.fileTypeToRegister": "要登记的文件类型",
    "attachment.files": "已有文件",
    "attachment.fragmentChoice": "选择已批准的片段声明",
    "attachment.fragmentDefault": "使用明确配置的片段默认设置",
    "attachment.fragmentHelp": "选择包含参考资源、来源配置及命名空间的已批准片段声明。发送请求后将提示缺少的先决条件。",
    "attachment.fragments": "片段",
    "attachment.gzipFastq": "gzip FASTQ",
    "attachment.h5adMatrix": "H5AD 矩阵",
    "attachment.help": "添加文件或选择已登记的输入。上传文件不会启动分析。",
    "attachment.i1OptionalIndex": "I1（可选索引）",
    "attachment.i2BarcodeLayoutB": "I2（布局 B 的条形码）",
    "attachment.indexedFragments": "片段 + TBI",
    "attachment.inputRoles": "请说明每个所选输入的用途。已配置的输入可以提供相关设置。",
    "attachment.interrupted": "上传中断。请重试同一文件以恢复登记。",
    "attachment.interruptedRetry": "上传中断，请重试此文件。",
    "attachment.lane": "测序通道",
    "attachment.libraryName": "文库名称",
    "attachment.libraryReady": "{name} · 文库已登记。请在消息中描述分析需求。生成片段需要符合条件的背景信息。",
    "attachment.libraryUnselected": "{name} · 文库已登记，尚未选中。请先移除当前所选输入，再选择此文库。",
    "attachment.limit": "超过此服务器的单文件大小上限 {limit}。请移除此文件，或联系管理员提高上限后重试。",
    "attachment.memberIdentity": "{name} · {library} · {role} · 测序通道 {lane} / 分块 {chunk}",
    "attachment.memberReady": "{name} · 成员已登记。请上传其余已声明角色的文件，再完成 FASTQ 文库登记。",
    "attachment.missingSubmission": "找不到已保存的回合。请重新打开会话后继续。",
    "attachment.mixedInputs": "同时存在新附加的 H5AD 和先前所选输入。请在发送前移除先前的选择或新的 H5AD 附件。",
    "attachment.ncbiTaxonomyIdForANewSpecies": "新物种的 NCBI 分类 ID",
    "attachment.noRetained": "此会话中没有可用的已上传文件。",
    "attachment.noStructuredInputs": "无结构化输入",
    "attachment.noUploadedInputSelected": "未选择已上传的输入",
    "attachment.orderedInputs": "请依次选择输入，再在消息中说明各自的用途。最多可选择 8 个 H5AD 或符合格式的分组 TSV 文件。选择输入不会启动分析。",
    "attachment.pairedTbiIndexOptional": "配对的 TBI 索引（可选）",
    "attachment.parameterScope": "请说明参数值及其适用的操作。",
    "attachment.plainFastq": "未压缩的 FASTQ",
    "attachment.progress": "{file} 的上传进度",
    "attachment.r1Genomic": "R1（基因组读段）",
    "attachment.r2ABarcodeBGenomic": "R2（布局 A 为条形码，布局 B 为基因组读段）",
    "attachment.r3GenomicLayoutA": "R3（布局 A 的基因组读段）",
    "attachment.readLayout": "读段布局",
    "attachment.refreshLost": "刷新后无法恢复传输。请移除并重新选择文件。",
    "attachment.registered": "{name} · 已登记。请描述需要 Agent 执行的任务，然后发送消息。",
    "attachment.registeredEligibility": "已上传 · 分析时检查文件是否适用",
    "attachment.registeredInputs": "已登记输入",
    "attachment.registeredUnselected": "{name} · 已登记，尚未选中。请先移除当前所选输入，再选择此文件。",
    "attachment.registering": "传输完成，正在等待登记…",
    "attachment.registrationFailed": "无法登记此文件。",
    "attachment.remove": "移除",
    "attachment.removeAttachment": "移除附件",
    "attachment.removeFile": "移除文件",
    "attachment.removeIndex": "移除索引",
    "attachment.removeSelected": "从所选输入中移除{name}",
    "attachment.reopenReference": "请重新打开待处理的参考资源请求。",
    "attachment.requestRejected": "请求被拒绝",
    "attachment.retry": "重试",
    "attachment.retryUpload": "重新上传",
    "attachment.roleOfTheNextFile": "下一个文件的角色",
    "attachment.scatacSeqBam": "scATAC-seq BAM",
    "attachment.scatacSeqFastqLibrary": "scATAC-seq FASTQ 文库",
    "attachment.selectLibraryMembers": "请选择同一已声明文库中已上传完成的文件。完成文库登记后即可在对话请求中选择它。",
    "attachment.serverUploadsDisabled": "此服务未配置文件上传。",
    "attachment.share": "共享以供实验室后续分析使用",
    "attachment.shared": "已加入共享资源库",
    "attachment.sharedDisabled": "尚未配置共享参考资源库。",
    "attachment.sharedEmpty": "此会话尚无可复用的参考资源。",
    "attachment.sharedOpen": "打开会话以查看其中的参考资源。",
    "attachment.sharedReferenceHelp": "上传的参考资源保持私有。仅共享你希望本实验室其他成员在后续分析中使用的参考资源。实验数据集不会加入共享库。",
    "attachment.sourceSelected": "{files} · 已选中。发送请求前请上传此数据。",
    "attachment.title": "添加数据",
    "attachment.tooMany": "每条消息最多附加 16 个文件。请先移除文件再继续添加。",
    "attachment.transferCompleteRegistering": "传输完成 · 正在登记…",
    "attachment.unavailable": "此服务暂不支持附件。",
    "attachment.unconfirmed": "无法确认此附件。请重新打开会话重试，或移除附件。",
    "attachment.unknownSubmission": "暂无法确认提交状态。可重试同一提交或重新打开会话。",
    "attachment.unreadable": "无法读取上传响应。请重试同一文件以恢复登记。",
    "attachment.unspecified": "未指定",
    "attachment.upload": "上传",
    "attachment.uploadFailed": "上传失败",
    "attachment.uploadGeneIdentifierMapping": "上传基因标识符映射",
    "attachment.uploadGoAnnotations": "上传 GO 注释",
    "attachment.uploadGoOntology": "上传 GO 本体",
    "attachment.uploadNewFiles": "上传新文件",
    "attachment.uploadProgress": "正在上传 {file} · {percent}%",
    "attachment.uploadReusableGeneAnnotation": "上传可复用基因注释",
    "attachment.uploadReusableGeneRelationships": "上传可复用基因关系表",
    "attachment.uploadReusableLiftoverChain": "上传可复用的 liftOver chain",
    "attachment.uploadReusableReferenceFasta": "上传可复用的参考 FASTA",
    "attachment.uploadStart": "正在上传 {file}…",
    "attachment.uploading": "正在上传",
    "attachment.verifyReference": "参考资源已上传。正在验证所选科学资源…",
    "attachment.waitForUploads": "请等待文件上传完成。若上传失败，请重试或移除该文件后再发送。",
    "attachment.waitingToUpload": "等待上传",
    "clarification.continue": "确认并继续",
    "clarification.correct": "更正信息",
    "clarification.pending": "需要补充信息",
    "clarification.plotField": "请选择为这张图着色的观测字段。",
    "clarification.plotFieldCount": "{field}（{count} 个观测类别）",
    "clarification.previousReference": "曾用作参考",
    "clarification.provideDetails": "请补充信息",
    "clarification.roleFile": "{role}文件",
    "clustering.actualCount": "实际聚类数",
    "clustering.aswStrategy": "ASW 选参",
    "clustering.binarySearch": "二分搜索",
    "clustering.candidate": "保留的候选结果",
    "clustering.candidateAccepted": "已接受保留的候选结果",
    "clustering.candidateLabel": "{count} 个聚类 · 分辨率 {resolution}",
    "clustering.conflictQuestion": "使用哪种聚类设置？",
    "clustering.countSource": "目标数量来源",
    "clustering.directCount": "直接传入原生簇数参数",
    "clustering.explicitCount": "使用指定数量",
    "clustering.explicitSettings": "使用指定的原生设置",
    "clustering.fixedCount": "固定聚类数",
    "clustering.fixedResolution": "固定分辨率",
    "clustering.lowerResolution": "分辨率下限",
    "clustering.matchStatus": "匹配状态",
    "clustering.matched": "精确匹配",
    "clustering.maxTrials": "最大试验次数",
    "clustering.nativeDefaults": "原生默认值",
    "clustering.observedCategories": "{count} 个类别",
    "clustering.recordedValue": "已记录的值 {value}",
    "clustering.referenceCount": "统计参考标签的实际类别",
    "clustering.referenceField": "参考标签字段",
    "clustering.referenceQuestion": "使用哪个参考标签字段确定目标聚类数？字段旁的数字表示实际出现的类别数。",
    "clustering.selectedResolution": "所选分辨率",
    "clustering.strategy": "聚类参数策略",
    "clustering.targetCount": "目标聚类数",
    "clustering.targetStrategy": "目标聚类数搜索",
    "clustering.trials": "搜索试验次数",
    "clustering.unmatched": "未找到精确匹配",
    "clustering.upperResolution": "分辨率上限",
    "composer.hint": "描述分析任务、询问结果，或回答 Agent 的问题…",
    "composer.keyboardHelp": "Enter 发送 · Shift+Enter 换行",
    "composer.resizeHeight": "调整消息输入框高度",
    "conversation.acceptedContinuation": "续接结果已验收。之前的中断提示对应先前的尝试。",
    "conversation.attachAFile": "添加文件",
    "conversation.attachedToThisRequest": "已随本次请求提交",
    "conversation.awaitingInputSelection": "等待确定输入用途",
    "conversation.checkpoint": "记录时的基础版本：{revision} · 代次：{generation}",
    "conversation.chooseATissueScope": "选择组织范围",
    "conversation.chooseFile": "选择文件",
    "conversation.continueFromThisResult": "从此结果继续",
    "conversation.emptyHistory": "暂无回合。",
    "conversation.exactCitations": "确切引用",
    "conversation.explanation": "说明",
    "conversation.missingTargets": "此回合未保存结果引用详情。",
    "conversation.modelProfile": "模型以该回合记录的配置为准。",
    "conversation.no": "否",
    "conversation.noneSpecified": "未指定",
    "conversation.notUsedByThisRequest": "本次分析未使用",
    "conversation.openingWorkspace": "正在打开工作台…",
    "conversation.output": "输出",
    "conversation.readyToRun": "分析已准备就绪，可以开始运行。",
    "conversation.recoverSavedProgress": "恢复已保存的进度",
    "conversation.recoveringSavedProgress": "正在恢复已保存的进度…",
    "conversation.refreshAnalysisInputs": "刷新可用输入",
    "conversation.researcher": "你",
    "conversation.resultReference": "结果引用",
    "conversation.resumeAnalysis": "继续分析",
    "conversation.revision": "版本",
    "conversation.runPreparedAnalysis": "运行已准备的分析",
    "conversation.savedResponse": "已保存的回复",
    "conversation.selectedForAnalysis": "已选为分析输入",
    "conversation.startWithYourDataOrAQuestion": "可以先上传数据或提出问题。",
    "conversation.subject": "对象",
    "conversation.title": "对话",
    "conversation.turn": "回合",
    "conversation.turnDetails": "回合详情",
    "conversation.turnHistory": "回合历史",
    "conversation.unusedAttachments": "本次分析有部分附件未使用",
    "conversation.useThisFile": "使用此文件",
    "conversation.useUploadedFiles": "使用已上传的文件",
    "conversation.usedInTheAcceptedAnalysis": "已用于验收通过的分析",
    "conversation.viewResultDetails": "查看结果详情",
    "conversation.welcomeHelp": "添加文件或描述你想了解的问题。",
    "conversation.yes": "是",
    "downloadError.compact": "如果无法导出整合文件，你仍可使用精简结果。",
    "downloadError.heading": "无法准备下载文件",
    "downloadError.retry": "请返回分析标签页重试下载。已验收的科学结果仍可查看。",
    "downloadError.title": "科学结果下载",
    "downloads.png": "下载原始 PNG",
    "editor.advancedParameters": "高级参数",
    "editor.annotationMethod": "注释方法",
    "editor.applyAndContinue": "应用并继续",
    "editor.boolean": "布尔值",
    "editor.cellTypeAnnotation": "细胞类型注释",
    "editor.choice": "选项",
    "editor.chooseFunction": "选择此值对应的函数",
    "editor.chooseTrueOrFalse": "请选择 true 或 false。",
    "editor.cluster": "簇",
    "editor.enterAJsonArray": "请输入 JSON 数组。",
    "editor.enterAJsonObject": "请输入 JSON 对象。",
    "editor.enterAValueOfAtLeastMinimum": "请输入不小于 {minimum} 的值。",
    "editor.enterCommaSeparatedNumbers": "请输入用逗号分隔的数字。",
    "editor.functionRequested": "所请求的原生函数",
    "editor.functionRequired": "请选择此参数对应的原生函数。",
    "editor.geneActivityFunction": "Gene Activity 函数",
    "editor.geneActivityUseX": "Gene Activity 的 use_x 设置",
    "editor.jsonArray": "JSON 数组",
    "editor.jsonObject": "JSON 对象",
    "editor.keepRecorded": "请输入 {name}，或保留已记录的值。",
    "editor.markerReference": "标志参考",
    "editor.maximumAnnotationDepth": "最大注释深度",
    "editor.noChanges": "运行前请至少修改一个参数。",
    "editor.noParams": "此步骤没有可调整的参数。",
    "editor.number": "数字",
    "editor.numberList": "数字列表",
    "editor.numberOrText": "数字或文本",
    "editor.parameterNameRequiresANumber": "参数 {name} 需要数值。",
    "editor.parameterNameRequiresAWholeNumber": "参数 {name} 需要整数。",
    "editor.pendingValue": "请输入所需的值以继续此请求。",
    "editor.population": "群体",
    "editor.preserveOmission": " · 未记录值，留空可保持省略状态。",
    "editor.previousValue": " · 已记录的先前值：{value}",
    "editor.readOnly": "只读",
    "editor.recordedDefault": " · 省略时的原生默认值：{value}",
    "editor.recordedExecutionDetails": "已记录的执行详情",
    "editor.recordedSettings": "已记录的设置",
    "editor.resolveQuestion": " · 请输入值以回答此问题。",
    "editor.run": "使用修改后的参数运行",
    "editor.selectAll": "全选",
    "editor.selectedAnalysis": "所选分析 {selected} · 提交修改项，支持复用的步骤将沿用原结果。",
    "editor.set": "设置 {name}",
    "editor.setNull": "将 {name} 设为显式 null",
    "editor.sharedPreparation": "共享准备",
    "editor.staleDialog": "对话已更改。请为所需结果重新打开参数对话框。",
    "editor.supplyRequestedParameter": "提供所需参数",
    "editor.text": "文本",
    "editor.textList": "文本列表",
    "editor.tissueContext": "解剖背景",
    "editor.title": "调整参数",
    "editor.valueType": "{step} {argument} 的值类型",
    "editor.youCanSupplyThisValueInYourReply": "也可以在对话中回复这个值。",
    "error.applicationFailed": "应用未能完成此次请求。",
    "error.attachmentsDisabled": "尚未配置科学附件。",
    "error.bamLibraryContextRequired": "请为此 BAM 选择获准的双端 ATAC 文库上下文，其中须包含经确认的校正 CB 声明。",
    "error.bamProfileRequired": "请选择已验证的双端 ATAC BAM 来源配置。",
    "error.bamReferenceRequired": "请选择与此 BAM 兼容的获准人类 hg38 或小鼠 mm10 参考包。",
    "error.bamResourceAmbiguous": "配置了多个 BAM 默认上下文。请在制备 fragments 前明确选择已验证的上下文。",
    "error.bamSourceMismatch": "计划没有使用所选的已登记 BAM 和已验证的上下文。",
    "error.bamSourceRequired": "请先上传并选择 BAM 来源，再使用此已验证的上下文。",
    "error.binaryStream": "请以二进制流形式发送文件。",
    "error.changedSession": "会话已更改。请重新打开会话后再提交新回合。",
    "error.downloadBusy": "下载容量已满。请等待当前下载完成，再重试此文件。",
    "error.epizooResourceConsumptionMismatch": "计划没有使用所选的 EpiZoo 资源及其声明。",
    "error.epizooResourceRequired": "请选择用于推断的已验收 EpiZoo 目标模型。",
    "error.fastqCollectionIncomplete": "FASTQ 文库缺少必要的读段角色。",
    "error.fastqCollectionInvalid": "FASTQ 文库声明存在冲突，或使用了不支持的布局或角色。",
    "error.fastqCollectionRequired": "请先补全并选择 FASTQ 文库，再请求对其成员执行科学操作。",
    "error.fastqLibraryContextRequired": "请选择获准的文库上下文，绑定这些确切的 FASTQ 来源、条形码策略、命名空间和适用的白名单。",
    "error.fastqReferenceRequired": "请选择与此 FASTQ 文库兼容的获准人类 hg38 或小鼠 mm10 参考包。",
    "error.fastqResourceAmbiguous": "配置了多个 FASTQ 默认上下文。请在制备 fragments 前明确选择已验证的上下文。",
    "error.fastqSourceMismatch": "计划没有使用所选的已登记 FASTQ 文库和已验证的上下文。",
    "error.fastqSourceRequired": "请先上传并补全 FASTQ 文库，再使用此已验证的上下文。",
    "error.fileLimit": "已验收的科学文件超出配置的下载限制。",
    "error.fileUnavailable": "已验收的科学文件不可用或不符合下载条件。",
    "error.fragmentsNamespaceRequired": "请声明此 fragments 来源的处理命名空间。",
    "error.fragmentsProfileRequired": "请声明受支持的外部 fragments 来源配置。",
    "error.fragmentsReferenceRequired": "请为声明的物种和组装版本选择获准的参考包。",
    "error.fragmentsResourceAmbiguous": "配置了多个 fragments 默认项。请明确选择参考和来源声明。",
    "error.fragmentsResourceRequired": "请选择获准的 fragments 参考和来源声明，或请操作员完成配置。",
    "error.fragmentsSourceMismatch": "计划没有使用所选的已登记 fragments 来源及其声明。",
    "error.fragmentsSourceRequired": "请先上传并选择外部 fragments 来源，再使用这些声明。",
    "error.genericRequest": "Agent 未能完成此请求。",
    "error.h5adSourceMismatch": "计划没有使用所选的已登记 H5AD。",
    "error.h5adSpeciesRequired": "请声明用于目标模型推断的数据集物种。",
    "error.httpOperation": "请求的 HTTP 操作不可用。",
    "error.incompleteIndex": "配套索引传输不完整。",
    "error.intentBinding": "无法将请求匹配到可用的数据或结果，分析尚未开始。",
    "error.interruptedRecovery": "此交互在保存回复前中断。请提交新消息以继续。科学计算尚未恢复。",
    "error.invalidHttp": "HTTP 请求无效。",
    "error.invalidInput": "交互请求无效。",
    "error.invalidSession": "会话不可用或无效。",
    "error.localResourceAccessInvalid": "本地来源不可用或超出允许的来源范围。",
    "error.localResourceBindingInvalid": "已登记的输入绑定或其显式科学声明无效。",
    "error.localResourceConflict": "此登记标识已用于其他来源记录。",
    "error.localResourceConsumptionMismatch": "计划没有使用确切选定的科学资源绑定。",
    "error.localResourceDeclarationRequired": "缺少必要的显式科学输入声明。",
    "error.localResourceDiscoveryLimit": "已登记的资源列表超出支持的范围。",
    "error.localResourceIntegrityInvalid": "本地来源的字节内容与登记时不一致。",
    "error.localResourceOperationUnsupported": "本地资源绑定不支持此操作。",
    "error.localResourceRecordInvalid": "本地资源记录不完整、已损坏或无效。",
    "error.localResourceTypeUnsupported": "不支持所声明的本地输入类型。",
    "error.localResourceUnavailable": "已登记的本地资源不可用。",
    "error.matrixLimit": "已验收的矩阵超出配置的下载限制。",
    "error.matrixUnavailable": "已验收的矩阵不可用或不符合下载条件。",
    "error.missingArtifact": "已验收的展示文件不可用。",
    "error.missingPresentation": "该历史回合没有已保存的显示回复。",
    "error.missingReference": "所请求的回合、版本或引用不可用。",
    "error.missingScientificFile": "已验收的科学文件不可用。",
    "error.missingSession": "此服务器上已无此对话。",
    "error.modelLimit": "已验收的模型检查点超出配置的下载容量。",
    "error.modelUnavailable": "所请求的模型配置未提供或不可用。",
    "error.multiInputRoleInvalid": "所选输入需要各自独立且受支持的科学角色。",
    "error.multiInputSourceMismatch": "计划没有按声明的科学角色使用所选输入。",
    "error.nativeExecutionBusy": "配置的原生执行槽正在使用。系统未启动其他任务，请联系运维确认何时可用。",
    "error.nativeExecutionFailed": "隔离的原生任务执行失败。已保留运维诊断。系统未生成科学结论或自动重试。",
    "error.nativeExecutionTimeout": "原生任务超过配置的执行时间。该任务的进程树已停止，系统未自动重试。",
    "error.nativeExecutionUnavailable": "配置的原生执行后端不可用，或无法确认进程已清理。请联系运维查看执行诊断。系统未自动重试。",
    "error.nativeMemoryExhausted": "原生任务耗尽了配置的内存资源。系统未验收科学结果、自动重试或缩减数据。",
    "error.nativeScientificRuntime": "所需的隔离科学运行环境不可用或不兼容。请联系运维修复后重试。",
    "error.nativeScientificRuntimeNamed": "所需的隔离科学运行环境 {runtime} 不可用或不兼容。请联系运维修复后重试。",
    "error.planningInterrupted": "规划在保存可继续的计划前中断。",
    "error.pngType": "此文件不是受支持的 PNG 图像。",
    "error.processing": "此回合正在处理中。",
    "error.processingInterrupted": "回复保存前处理中断。已有科学结果仍然保留。重新打开或重试不会重复执行。",
    "error.referenceQualification": "参考文件验证失败。请检查 FASTA、可选的 FAI，以及特征所在的 contig 和确切坐标。",
    "error.requestFailed": "应用未能完成此次请求。",
    "error.requestSize": "请求过大。",
    "error.runCancelled": "运行已在检查点取消。",
    "error.sameOrigin": "请使用同源的 Agent 应用。",
    "error.savedEvidence": "回复所需的已保存证据不可用或无效。",
    "error.scientificArgumentsInvalid": "科研工具的参数无效。",
    "error.sendJson": "请发送有效的 JSON 请求。",
    "error.stepCancelled": "运行已取消，此步骤未启动。",
    "error.turnConflict": "此回合标识已用于另一项提交。",
    "error.unreachable": "无法连接 Agent。已保留提交的回合 ID，可继续查询或重试同一提交。",
    "error.unreadable": "无法读取 Agent 返回的响应。",
    "error.uploadBusy": "上传容量已满。请重试同一附件。",
    "error.uploadConflict": "此上传标识已用于内容或元数据不同的文件。",
    "error.uploadInterrupted": "文件传输未完成。请重试同一附件。",
    "error.uploadRequest": "上传请求无效。",
    "error.uploadRequestInvalid": "请发送一个具有有效上传标识和文件名的文件。",
    "error.uploadStorageExhausted": "上传存储空间已满或已达到磁盘配额。请联系操作员释放空间后重试同一附件。",
    "error.uploadStorageInvalid": "受控上传位置不可用或不安全。",
    "error.uploadStorageLimit": "受控上传位置已达到文件数上限。",
    "error.uploadTooLarge": "附件超出配置的上传大小限制。",
    "error.uploadTooLargeDetailed": "当前配置的单个文件上传上限为 {max_bytes} 字节。请联系运维人员核对此输入的 upload_max_bytes 设置。",
    "error.workersBusy": "本地处理进程均在忙碌，请稍后重试本次提交。",
    "evidence.authorityScope": "依据的适用范围",
    "evidence.availability": "可用性：{status}\n范围：{scope} · 代次：{generation}",
    "evidence.backgroundHits": "背景命中数 (K)",
    "evidence.backgroundSize": "背景总数 (N)",
    "evidence.checks": "已验收的验证检查",
    "evidence.chooseField": "选择已验收字段，再选择“查看证据”以读取其确切值。",
    "evidence.contract": "结果契约",
    "evidence.coverage": "覆盖范围",
    "evidence.dependency": "依赖步骤：{step}",
    "evidence.derivation": "描述性信息的读取来源及覆盖范围",
    "evidence.digest": "证据 SHA",
    "evidence.displayFailure": "已收到验收证据，但浏览器无法显示。请重新加载页面再试。",
    "evidence.downloadReport": "下载证据报告",
    "evidence.facts": "范围内已验收的事实",
    "evidence.limitations": "局限性",
    "evidence.lineage": "已验收的来源关系",
    "evidence.missingAuthority": "此已验收结果缺少可复用的科学依据。",
    "evidence.missingValue": "无已验收的值",
    "evidence.noSections": "此输出没有经过审核的详细证据部分。",
    "evidence.noValue": "暂无已验收的值。",
    "evidence.notRecorded": "未记录",
    "evidence.omitted": "未提供",
    "evidence.operation": "已验收操作：{operation}。",
    "evidence.output": "来源输出",
    "evidence.partialCoverage": "仅显示部分记录，未列出不代表不存在。",
    "evidence.priorInput": "已使用先前验收的输入：{argument}。此绑定记录了历史输入的复用。",
    "evidence.reading": "正在读取已验收证据…",
    "evidence.recordedNull": "已记录的 null",
    "evidence.recovery": "恢复契约",
    "evidence.renderFailure": "已验收证据显示失败。",
    "evidence.reportHelp": "下载完整证据记录，包括已验收的事实、来源和局限性。",
    "evidence.reportTitle": "证据与溯源",
    "evidence.run": "来源运行",
    "evidence.runSha": "运行结果 SHA",
    "evidence.show": "查看证据",
    "evidence.step": "来源步骤",
    "evidence.stepSha": "已验收步骤的 SHA",
    "evidence.targetHits": "目标命中数 (O)",
    "evidence.targetSize": "目标总数 (n)",
    "evidence.tool": "工具",
    "evidence.unavailable": "不可用",
    "evidence.unsupported": "不支持",
    "evidence.verification": "验证和来源",
    "figure.ambiguousMarkers": " 已省略 {count} 个重名标志，因为原生排名无法唯一确定特征列。详情见完整标志证据。",
    "figure.analysisFigure": "分析图",
    "figure.annotationLevel": "注释层级",
    "figure.annotationUmapCaption": "按层级注释着色的 UMAP，沿用来源与细胞顺序均已核对的坐标。最终标签可继承，annotation_status 保留本轮证据。灰色表示未分配。",
    "figure.attributionCaption": "在共同坐标轴上显示所选细胞组中各核苷酸的带符号贡献值。灰色区间表示未编码的碱基。",
    "figure.categoricalCaption": "按记录的分类字段对已验收的 UMAP 坐标着色。给定或预测的标签仍需独立验证。",
    "figure.clusterUmapCaption": "按已验收的原生聚类着色的 UMAP。群体分离为描述性结果，细胞身份需要独立验证。",
    "figure.clusteringCaption": "聚类与已记录参考标签的一致性。解读取决于参考标签的来源及独立性。",
    "figure.clusteringMetrics": "聚类一致性",
    "figure.compositionCaption": "cell_type_final 可继承祖先标签。annotation_status 保留本轮的歧义或未决状态。继承标签缺少独立的亚型判定证据，分支 ID 标识计算所得群体。",
    "figure.coordinateCaption": "已验收的 UMAP 坐标图，仅展示坐标。",
    "figure.figures": "图表",
    "figure.finalAnnotation": "最终注释",
    "figure.genericCaption": "已发布的图表。确切来源见下方。",
    "figure.hierarchyCaption": "已验收的分支关系与实际停止结果。细分群体仍需独立的细胞类型验证。",
    "figure.historicalCaption": "已验收的历史 PNG。图表主题的元数据不可用，因此无法确认与所选字段的关联。",
    "figure.inspect": "打开原始尺寸的 PNG",
    "figure.inspectAction": "查看原图",
    "figure.markerDotCaption": "已验收的 Gene Activity。颜色为 log1p（平均 Gene Activity），点大小为活性大于 0 的细胞比例。代表性原生正向标志反映可及性，与实测 RNA 表达和独立验证是不同的证据。",
    "figure.markerHeatmapCaption": "颜色为 log1p（已验收的平均 Gene Activity）。代表性原生正向标志反映基因区域可及性。图中标出纳入显示的群和基因。此处未测量 RNA 表达。",
    "figure.markerUmapCaption": "颜色为 log1p（Gene Activity），沿用原有归一化和同一套已验收的 UMAP 坐标。活性来自可及性。原生标志可用于查看候选注释及簇内异质性，独立生物学验证需要其他证据。此处未测量 RNA 表达。",
    "figure.missingUmap": "此结果没有兼容的已验收 UMAP。",
    "figure.motifWindowCaption": "阴影标出候选窗口。底部横条表示首个报告的 Tomtom 匹配的比对片段。完整报告包含所有匹配。",
    "figure.previewUnavailable": "暂无法预览，可下载已保存的 PNG 查看。",
    "figure.qcCaption": "图中为保存的原生 QC 指标及相应群体。缺失值单独标记，过滤后沿用已有指标。阈值对应本次选定的筛选结果。",
    "figure.reusedCoordinates": "沿用{coordinateSource}中已验收的 UMAP 坐标。分类字段 {field} 来自{labelSource}。绘图时未重新拟合 UMAP，确切来源见技术报告。",
    "figure.technicalReport": "技术报告",
    "guidance.candidateIdentity": "{capability} · 候选项 {candidate} · 来源回合 {turn}",
    "guidance.details": "详情",
    "guidance.evidenceHandles": "证据标识",
    "guidance.explicitInputs": "明确指定的输入",
    "guidance.guidanceScope": "建议的适用范围",
    "guidance.historical": "记录时的版本：{id}",
    "guidance.missingReadiness": "此历史候选项未保存就绪信息。",
    "guidance.missingRevision": "此历史记录未保存当时的版本信息。",
    "guidance.option": "方案",
    "guidance.planNotes": "方案说明",
    "guidance.planPreparation": "方案说明与准备条件",
    "guidance.readiness": "就绪状态",
    "guidance.registered": "已注册",
    "guidance.requestScope": "请求范围",
    "guidance.requiredParameters": "必需参数",
    "guidance.requiredPorts": "必需端口",
    "guidance.requirements": "分析所需条件",
    "guidance.start": "启动此项分析",
    "guidance.title": "建议的分析",
    "native.acceptedResult": "已验收的结果",
    "native.argumentAcceptedResult": "{name} 已验收结果",
    "native.argumentBoolean": "{name} 布尔值",
    "native.argumentChoice": "{name} 选项",
    "native.argumentColumn": "{name} 列",
    "native.argumentInputType": "{name} 输入类型",
    "native.argumentMatrixOrientation": "{name} 矩阵方向",
    "native.argumentSource": "{name} 来源",
    "native.argumentSparseFormat": "{name} 稀疏格式",
    "native.argumentTableFormat": "{name} 表格格式",
    "native.argumentUpload": "{name} 上传",
    "native.argumentValue": "{name} 值",
    "native.awaitingAcceptance": "等待验收",
    "native.callDetails": "调用详情",
    "native.callDetailsUnavailable": "无法读取调用详情。",
    "native.callId": "调用 ID",
    "native.cellsFeatures": "细胞 × 特征",
    "native.chooseAFunction": "选择函数…",
    "native.chooseAPackage": "选择软件包…",
    "native.chooseAnAcceptedOutput": "选择已验收的输出…",
    "native.chooseAnUploadedFile": "选择已上传的文件…",
    "native.chooseFile": "为 {name} 选择文件",
    "native.classes": "类",
    "native.completed": "已完成",
    "native.completedWithoutADataResult": "调用已完成，无数据返回。",
    "native.configuration": "配置",
    "native.constructor": "GOEnrichmentStudyNS 构造选项",
    "native.constructorHint": "可选的构造参数 JSON（namespaces、propagate_counts、alpha、methods）",
    "native.csvCommaSeparated": "CSV（逗号分隔）",
    "native.csvTsvColumnList": "CSV / TSV 列 → list",
    "native.csvTsvDataframe": "CSV / TSV → DataFrame",
    "native.csvTsvMatrix": "CSV / TSV → 矩阵",
    "native.datasetDimensions": "CellDataset 默认值 · human_num_ccres={human}，mouse_num_ccres={mouse}。可编辑值采用预训练模型的维度。",
    "native.default": "默认值",
    "native.disabledByNativeOptions": "原生选项已禁用",
    "native.documentation": "原生文档",
    "native.downloadUnavailable": "无法下载。",
    "native.downloads": "下载",
    "native.empty": "暂无已保存的调用",
    "native.emptyCollection": "空集合。",
    "native.emptyHelp": "返回值、已修改的输入和生成的文件将显示在这里。",
    "native.emptyString": "已提供 · 空字符串",
    "native.epizooTrainer": "EpiZoo 训练器",
    "native.exactColumnName": "确切列名",
    "native.executionDiagnostic": "原生执行：{execution}。{diagnostic}",
    "native.explicitNull": "已提供 · 显式 null",
    "native.featuresCellsTranspose": "特征 × 细胞（转置）",
    "native.figurePreviewOnly": "保存的图像保留绘图内容。无法还原 Python Figure 和 Axes 对象。",
    "native.finalizing": "正在完成",
    "native.finishSavedResult": "完成已保存的结果",
    "native.function": "函数",
    "native.functionCall": "函数调用",
    "native.goAnnotation": "GO 注释",
    "native.goOntology": "GO 本体",
    "native.h5adAnndata": "H5AD → AnnData",
    "native.h5adRMatrix": "H5AD → R 矩阵",
    "native.handle": "句柄",
    "native.heading": "已保存的输出",
    "native.incompleteNativeComponents": "未完成的原生组件",
    "native.index": "索引",
    "native.indexedReferenceGenome": "已建立索引的参考基因组",
    "native.inputs": "输入",
    "native.integerRange": "{name}：请输入此浏览器能够精确表示的整数",
    "native.jsonValueListOrObject": "JSON 值、列表或对象",
    "native.latest": "最新",
    "native.length": "长度",
    "native.libraryCheckpointStateDictionary": "资源库检查点的状态字典",
    "native.libraryGoStudy": "从资源库参考构建 GOEnrichmentStudyNS",
    "native.loading": "正在加载…",
    "native.managedOutputFilename": "托管输出文件名",
    "native.member": "成员",
    "native.model": "预训练模型",
    "native.modelFromLibrary": "资源库中的模型",
    "native.modelOptions": "模型构建选项。连续值重建请选择 EpiAgent_MSE 或 EpiZooDI。",
    "native.modifiedArgument": "已修改 {name}",
    "native.modifiedInput": "已修改的输入",
    "native.names": "名称",
    "native.nativeDataloader": "原生 DataLoader",
    "native.nativeDefault": "原生默认值",
    "native.nativeFileInput": "原生文件输入",
    "native.nativeWorkspaceView": "原生工作区视图",
    "native.newWorkspace": "新建工作区",
    "native.noFunctionMetadataAvailable": "无法获取函数元数据。",
    "native.noFunctionsAvailable": "没有可用的函数。",
    "native.noInstalledPackagesAvailable": "没有可用的软件包。",
    "native.noSignature": "无法读取已安装函数的签名。",
    "native.nullOption": "显式 null",
    "native.number": "请输入有限数值。",
    "native.numericArray": "数值数组",
    "native.numpyArrayFile": "NumPy 数组文件",
    "native.omitted": "未提供",
    "native.package": "软件包",
    "native.parameterValue": "参数值",
    "native.parameters": "参数",
    "native.partialScientificResult": "部分科学结果",
    "native.pinnedDnabert2Tokenizer": "已固定版本的 DNABERT2 分词器",
    "native.pinnedSeamConfiguration": "已固定版本的 SEAM 配置",
    "native.populationGeneIdsAsAJsonList": "以 JSON 列表提供背景基因 ID",
    "native.populationIds": "群体基因 ID",
    "native.previewRows": "预览行数",
    "native.previewUnavailable": "无法预览。",
    "native.producedFiles": "生成的文件",
    "native.rType": "R 类型",
    "native.rdsRestoration": "已在安装的 R 运行时验证 saveRDS/readRDS 往返读取。未验证可移植性。",
    "native.readingFunctionMetadata": "正在读取函数元数据…",
    "native.readingInstalledFunctions": "正在读取已安装的函数…",
    "native.readingInstalledPackages": "正在读取已安装的软件包…",
    "native.recordedArguments": "已记录的参数",
    "native.recovering": "正在恢复…",
    "native.reference": "参考基因组",
    "native.required": "必填",
    "native.returnValue": "返回值",
    "native.run": "运行函数",
    "native.runIdentity": "运行",
    "native.savedCalls": "已保存的调用",
    "native.seamCheckpointFromLibrary": "资源库中的 SEAM 检查点",
    "native.selectGenome": "请选择已建立索引的参考基因组",
    "native.selectGoAnnotation": "选择 GO 注释",
    "native.selectGoOntology": "选择 GO 本体",
    "native.selectReferenceGenome": "选择参考基因组…",
    "native.session": "会话",
    "native.slots": "槽",
    "native.sourceBytes": "源文件字节数",
    "native.sourceMime": "源文件 MIME 类型",
    "native.sourceSha256": "源文件 SHA-256",
    "native.sparseMatrix": "稀疏矩阵",
    "native.submitted": "已提交",
    "native.submittingFunction": "正在提交函数调用…",
    "native.supplied": "已提供",
    "native.tsvTabSeparated": "TSV（制表符分隔）",
    "native.uploadedCheckpointStateDictionary": "已上传检查点的状态字典",
    "native.uploading": "正在上传…",
    "native.validated": "已验证",
    "native.value": "值",
    "parameterHelp.clusterCount": "传给原生函数的聚类数。",
    "parameterHelp.components": "构建邻居图时使用的主成分数量。",
    "parameterHelp.countingStrategy": "选择统计片段、插入位点还是成对插入位点。",
    "parameterHelp.directedGraph": "将图中的边视为有向边。",
    "parameterHelp.distanceMetric": "比较细胞时使用的距离度量。",
    "parameterHelp.edgeWeights": "聚类时使用图的边权重。",
    "parameterHelp.hardNeighborCutoff": "将每个细胞的邻居限制为指定数量的最近邻。",
    "parameterHelp.iterations": "传给原生函数的迭代次数。",
    "parameterHelp.metricOptions": "所选距离度量专用的选项。",
    "parameterHelp.neighbors": "为每个细胞考虑的最近邻数量。",
    "parameterHelp.neighborsKey": "指定要使用的已保存邻居图键名。",
    "parameterHelp.neighborsMethod": "从邻居距离计算图连接的方法。",
    "parameterHelp.pairwiseKey": "{slot} 中成对邻接矩阵的键名。",
    "parameterHelp.randomSeed": "用于复现随机选择的种子。",
    "parameterHelp.representation": "使用输入数据中的表示键名，保留原有拼写。",
    "parameterHelp.resolution": "分辨率控制图划分的细致程度。",
    "parameterHelp.restrictGroups": "仅对观测字段中选定的类别执行聚类。",
    "parameterHelp.resultKey": "此函数保存结果所用的数据键名。",
    "parameterHelp.returnCopy": "请求原生函数返回副本。",
    "preparation.addPopulation": "请逐项添加要分析的群体，然后确认列表。",
    "preparation.additionalMatrix": "补充训练矩阵",
    "preparation.allCategories": "所有类别",
    "preparation.analyzeIndependently": "分别分析",
    "preparation.anatomy": "当前数据的组织描述：{anatomy}。",
    "preparation.anchorSpeciesGeneAnnotation": "锚物种基因注释",
    "preparation.annotationSource": "请提供并指明要注释的原始计数数据集。",
    "preparation.associationScopes": "请提供适用于 {scopes} 的性状关联基因组坐标。",
    "preparation.backgroundGeneIdentifierColumn": "背景基因标识符列",
    "preparation.barcodeExtraction": "条形码提取方式",
    "preparation.barcodeRegex": "条形码正则表达式",
    "preparation.barcodeRegexChoice": "用正则表达式提取条形码",
    "preparation.barcodeTag": "BAM 条形码标签",
    "preparation.barcodeTagChoice": "从 BAM 标签提取条形码",
    "preparation.barcodesFromMultipleSamples": "条形码来自多个样本",
    "preparation.basisForTheEffectiveGenomeSize": "有效基因组大小的依据",
    "preparation.binaryAccessibility": "二值可及性（0 或 1）",
    "preparation.ccreGroups": "请选择一个或多个{label}。每项列出共享与物种特异 cCRE token 的数量。",
    "preparation.cellGroupingField": "细胞分组字段",
    "preparation.cellSelectionHistory": "细胞筛选历史",
    "preparation.cellsAlreadySelectedByTheStudy": "细胞已由原研究选定",
    "preparation.chooseOperand": "本次分析应使用哪个{label}？",
    "preparation.chooseOperandForTask": "「{purpose}」应使用哪个{label}？",
    "preparation.chooseStep": "应在哪个分析步骤使用「{label}」这一设置？",
    "preparation.chromosomeSizesReference": "染色体长度参考",
    "preparation.configuredResource": "此输入应使用哪一个已配置的科学资源？",
    "preparation.confirmOperand": "请确认{label}为{value}。",
    "preparation.contextChanged": "先前记录的科学分析上下文已变更或不可用。",
    "preparation.continueComposition": "继续聚类和组成分析",
    "preparation.continuePairs": "继续进行 cCRE 配对",
    "preparation.controlCoordinateConvention": "对照坐标约定",
    "preparation.controlGroupingField": "对照分组字段",
    "preparation.controlPopulations": "对照序列组",
    "preparation.coordinateConflict": "所选输入的{label}信息存在冲突。请提供正确值。",
    "preparation.coordinateConvention": "坐标约定",
    "preparation.crossSpeciesGeneRelationships": "跨物种基因关系表",
    "preparation.deNovo": "切换为从头迁移",
    "preparation.declarationDetails": "{label}：{details}",
    "preparation.depthFiltered": "条形码已按片段数预筛选",
    "preparation.dnaRecords": "DNA 序列记录",
    "preparation.effectiveGenomeSize": "有效基因组大小",
    "preparation.fragmentCounts": "片段计数",
    "preparation.geneAnnotationReference": "基因注释参考",
    "preparation.generateUmap": "生成 UMAP",
    "preparation.genomeSizeQuestion": "在此组装和分析范围内，MACS3 应使用多少碱基作为有效基因组大小？",
    "preparation.goOperands": "请选择用于 GO 富集分析的一个或多个{label}。",
    "preparation.groupingField": "分组字段",
    "preparation.human": "人类",
    "preparation.incompatibleRepresentation": "所请求的 {method} 模型与所选输入（{species}）不兼容。是否改用 {alternative}？",
    "preparation.inputAssembly": "参考基因组版本",
    "preparation.inputMatrix": "输入矩阵",
    "preparation.inputMatrixQuestion": "{matrix}中的数值代表什么？",
    "preparation.inputMatrixTfidfQuestion": "{matrix}中的数值代表什么？这将决定分析是进行 TF-IDF 归一化，还是直接使用已有的归一化数值。",
    "preparation.inputOrganism": "输入细胞的物种",
    "preparation.insertionCounts": "插入位点计数",
    "preparation.interrupted": "分析开始前，准备工作中断。已保存你的回答。",
    "preparation.louvainClusters": "Louvain 簇",
    "preparation.macroCcreGroups": "宏观 cCRE 分组",
    "preparation.motifOperand": "请选择用于 motif 富集分析的{label}。",
    "preparation.mouse": "小鼠",
    "preparation.nativeTfidf": "已使用原生 TF-IDF 归一化的可及性",
    "preparation.numberOfClusters": "聚类数",
    "preparation.oneBasedClosed": "一基闭区间",
    "preparation.orientedGenomicWindows": "带方向的基因组窗口",
    "preparation.pairedInsertionCounts": "双端插入计数",
    "preparation.pairingDirections": "配对方向",
    "preparation.partnerMatrix": "配对物种的矩阵",
    "preparation.partnerSpeciesGeneAnnotation": "伙伴物种基因注释",
    "preparation.peakCounts": "各峰的计数",
    "preparation.poolSelectedPopulations": "合并所选序列组",
    "preparation.populationAnalysis": "序列组的分析方式",
    "preparation.populationQuestion": "这份数据中的细胞条形码是如何筛选的？",
    "preparation.predictionGenes": "请选择要独立预测的一个或多个基因。括号内为各基因的训练角色。",
    "preparation.previousReferenceField": "{field} · 此前用作参考",
    "preparation.primaryPopulations": "主要序列组",
    "preparation.provideOperand": "请提供本次分析所用的「{label}」。",
    "preparation.publishedGroups": "已发布确认的分组（{before} → {after} 组）。",
    "preparation.publishedGroupsAndPairs": "已发布确认的分组（{before} → {after} 组）。已发布 macro-cCRE 配对。",
    "preparation.questionStale": "此问题已更改或已回答。",
    "preparation.readGroupChoice": "使用 BAM 读段组标签（barcode_tag=RG）",
    "preparation.referenceAnnotationField": "参考注释字段",
    "preparation.referenceGenome": "参考基因组",
    "preparation.referenceGroups": "请选择要评估的参考细胞群体。",
    "preparation.referenceMatrix": "参考矩阵",
    "preparation.refinedGroups": "细化分组",
    "preparation.regulatoryCategory": "调控元件类别",
    "preparation.regulatoryGroups": "调控元件分组",
    "preparation.representationMethod": "表征方法",
    "preparation.resumeUnavailable": "此分析没有可继续的准备工作。",
    "preparation.retainedGroups": "已保留原分组（{before} 组）。",
    "preparation.retainedPairs": "已保留原分组并发布 macro-cCRE 配对。",
    "preparation.scalarQuestion": "请提供本次分析所用的「{label}」。",
    "preparation.searchTraits": "请搜索并添加性状，然后确认列表。",
    "preparation.secondCoordinates": "第二个输入的坐标约定",
    "preparation.secondInputGroupingField": "第二个输入的分组字段",
    "preparation.secondInputPopulations": "第二个输入的序列组",
    "preparation.selectControls": "请为每个分析组选择一个对照。",
    "preparation.selectModelGroups": "请选择模型细胞群体。每个所选群体都将对每条所选 DNA 序列单独计算归因。",
    "preparation.selectOneOrMoreLabel": "请选择一个或多个{label}。",
    "preparation.selectTheGroupingField": "请选择分组字段。",
    "preparation.selectedControls": "已选对照",
    "preparation.selectedPopulations": "已选群体",
    "preparation.selectedValues": "{title}：{values}",
    "preparation.sequenceAndGroupAttributions": "序列与群体归因结果",
    "preparation.sequenceAndGroupPairs": "序列与群体组合",
    "preparation.shared": "共享",
    "preparation.shuffledControl": "原生随机打乱对照",
    "preparation.skipUmap": "跳过 UMAP",
    "preparation.sourceField": "源数据字段",
    "preparation.species": "物种",
    "preparation.speciesSpecific": "物种特异",
    "preparation.stateBMatrix": "状态 B 矩阵",
    "preparation.studyGeneIdentifierColumn": "目标基因标识符列",
    "preparation.summedPeakSignal": "重叠峰的可及性信号之和",
    "preparation.tissueHelp": "组织范围可以缩小 marker 候选身份的搜索范围。如果不知道组织，可以使用全部组织的 marker 证据。",
    "preparation.tissueQuestion": "请选择细胞类型注释的组织范围。",
    "preparation.tissueScope": "组织范围",
    "preparation.tissueUnrestricted": "不知道组织 / 不限制组织范围",
    "preparation.trainedSequenceModel": "训练好的序列模型",
    "preparation.trainingGenes": "请选择参与训练的扰动基因。括号内为实测细胞数，取消勾选会留出该基因的全部扰动细胞。",
    "preparation.trainingGroups": "请选择同时用于细胞嵌入和峰可及性的群体。",
    "preparation.umapQuestion": "是否生成 UMAP？未找到兼容的 UMAP 坐标。是否计算 UMAP 以进行可视化？这会额外运行一次科学分析。",
    "preparation.unavailableControl": "供给的对照至少有一个没有可用序列。请选择可用的对照组或明确使用原生随机打乱对照。若要更换对照文件，请将替换文件附加到新请求中。",
    "preparation.uncalledSample": "单个样本，尚未筛选细胞条形码",
    "preparation.ungrouped": "分析全部输入，不分组",
    "preparation.uploadAnnotation": "请上传可重复使用的 {species}（{assembly}）GTF 或 GFF 文件。",
    "preparation.uploadArgument": "上传 {argument}",
    "preparation.uploadChain": "请上传从 {assembly} 到 {destination_assembly} 的可复用 liftOver chain 文件，以进行映射迁移。",
    "preparation.uploadGeneMapping": "NCBI gene_info 或带版本信息的映射 TSV",
    "preparation.uploadGenome": "请上传可重复使用的 {species}（{assembly}）参考 FASTA。",
    "preparation.uploadGo": "请为 {species} 添加可重复使用的 {format} 参考文件。",
    "preparation.uploadIndexed": "请添加带索引的 {species}（{assembly}）参考序列。",
    "preparation.uploadRelationships": "请上传 {species} 和 {partner_species} 的带版本信息的基因关系 TSV。",
    "preparation.validationMatrix": "验证矩阵",
    "preparation.zeroBasedHalfOpen": "零基半开区间",
    "progress.alsoRunning": "同时运行：",
    "progress.branch": "分支：",
    "progress.childSteps": "已完成 {completed_children} 个原生子步骤",
    "progress.elapsed": "已用 {elapsed_seconds} 秒",
    "progress.embeddingInference": "细胞嵌入提取",
    "progress.evaluatingReference": "评估参考数据",
    "progress.failed": "失败",
    "progress.figuresDelivered": "已交付图件",
    "progress.inferenceCells": "{completed}/{total} 个细胞",
    "progress.interruptedNoAutomaticRetry": "已中断。不会自动重试。",
    "progress.iterations": "迭代 {completed}/{total}",
    "progress.level": "第 {level} 层",
    "progress.loadingModel": "加载模型",
    "progress.mostRecentNativeOperation": "最近记录的原生操作：",
    "progress.nativeOperationRunning": "正在运行的原生操作：",
    "progress.nativeUnitActive": "原生执行单元运行中",
    "progress.operationId": "操作 ID：",
    "progress.optimizerUpdates": "更新 {updates} 次",
    "progress.pending": "待运行",
    "progress.pendingBranches": "已知待处理分支 {pending_branches} 个",
    "progress.preparingData": "准备数据",
    "progress.preparingOptimalTransport": "准备最优传输",
    "progress.ready": "就绪",
    "progress.recordedOutcome": "记录结果：",
    "progress.running": "正在运行",
    "progress.runningOperation": "正在运行：",
    "progress.savingCheckpoint": "保存检查点",
    "progress.savingResult": "正在保存结果",
    "progress.skipped": "已跳过",
    "progress.skippedUpdates": "跳过 {skipped} 次",
    "progress.stepDetails": "执行步骤",
    "progress.stepProgress": "步骤进度",
    "progress.stepsCompleted": "分析步骤已完成",
    "progress.submittingRequest": "正在提交请求…",
    "progress.succeeded": "已完成",
    "progress.training": "训练",
    "progress.trainingFinalizing": "迭代已完成 · 正在完成训练",
    "progress.trainingIterations": "训练迭代",
    "progress.verifyingPublication": "验证发布",
    "reasoning.high": "高",
    "reasoning.low": "低",
    "reasoning.max": "最高",
    "reasoning.medium": "中",
    "reasoning.none": "无",
    "reasoning.xhigh": "极高",
    "recent.byId": "通过 ID 打开",
    "recent.clear": "清除最近记录",
    "recent.clearHelp": "仅清空此浏览器的列表。仍可通过 ID 打开当前对话和已保存的分析。",
    "recent.hint": "输入已知的会话 ID",
    "recent.noRecentConversations": "暂无最近对话",
    "results.acceptedAndEffective": "已验收且实际生效",
    "results.acceptedArgument": "已验收参数",
    "results.acceptedArtifact": "已验收产物",
    "results.additionalFiles": "其他文件",
    "results.annotationHierarchy": "注释层级结构",
    "results.branchCoverage": "此处为已记录的分支摘要。完整分支结果可在下载区获取。",
    "results.cellTypeComposition": "细胞类型组成",
    "results.cells": "细胞数",
    "results.createdRevision": "查看已创建的结果版本 {revision}",
    "results.current": "当前",
    "results.download": "下载",
    "results.earlierResult": "历史结果",
    "results.empty": "已验收的结果会显示在这里。可先在对话中提问或添加数据。",
    "results.emptyPicker": "暂无结果",
    "results.executionDuration": "运行用时",
    "results.executionStepsForThisRevision": "此版本的执行步骤",
    "results.explicitValue": "显式指定值",
    "results.features": "特征数",
    "results.fileAnalysis": "精简分析结果",
    "results.fileAnnotated": "已注释的数据",
    "results.fileData": "科学数据与表格",
    "results.fileIntegrated": "含分析结果的原始测量数据",
    "results.fileStatistics": "统计结果",
    "results.inspectField": "选择已验收的字段以查看确切值及其来源。",
    "results.inventoryOnly": "仅列于清单",
    "results.item": "结果",
    "results.levelsReached": "达到层级",
    "results.loadingResults": "正在加载结果…",
    "results.markerActivityDotPlot": "标志基因活性点图",
    "results.markerActivityHeatmap": "标志基因活性热图",
    "results.missingEvidence": "这些输出暂无可查看的已验收证据。",
    "results.missingSummary": "暂无已验收的摘要，仍可查看历史结果详情。",
    "results.nBranches": "分支数",
    "results.noAcceptedSummaryIsAvailable": "暂无已验收的摘要。",
    "results.noDownloads": "此结果暂无可下载文件。",
    "results.noParametersRecordedForThisStep": "此步骤无已记录参数。",
    "results.operations": "操作",
    "results.parentMethods": "先前操作见其对应结果",
    "results.peaks": "峰数",
    "results.previewUnavailable": "预览不可用",
    "results.qcInputBarcodes": "QC 输入条形码",
    "results.qcMeasurements": "QC 指标",
    "results.qcRetainedBarcodes": "QC 保留条形码",
    "results.qualifications": "证据范围与技术说明",
    "results.recentResult": "近期结果",
    "results.recordedEffectiveValue": "记录的生效值",
    "results.recordedInvocation": "记录的调用参数",
    "results.recordedNativeDefault": "记录的原生默认值",
    "results.requestedRetryIfNeeded": "已请求下载，可按需重试",
    "results.resultIdentity": "结果标识",
    "results.resultOutsideAvailableHistory": "此结果超出当前加载的历史范围",
    "results.retainedFittedValue": "沿用已拟合值",
    "results.reusedActivity": "使用已验收的 Gene Activity 和已有 UMAP 坐标，沿用现有归一化结果。活性来自可及性，独立生物学验证需要其他证据。此处未测量 RNA 表达。",
    "results.sameResult": "同一结果",
    "results.seeAcceptedFieldsInDetails": "证据报告列出了可用的已验收字段。",
    "results.selectedByAgent": "Agent 选定",
    "results.selectedByAsw": "ASW 选定",
    "results.sharedCount": "已在 {count} 项已验收输出中记录：{sources}。仅凭计数相同无法确定细胞相同。",
    "results.sourceRuns": "来源运行",
    "results.structuredAcceptedRecords": "已验收的结构化记录",
    "results.summary": "结果摘要",
    "results.summaryBounded": "此视图省略了摘要。证据报告列出了可用的已验收字段。",
    "results.terminalPopulations": "终末群体数",
    "results.theRegisteredInput": "已登记的输入",
    "results.title": "结果",
    "results.umapCategoricalField": "UMAP · 分类字段",
    "results.umapCellTypeAnnotation": "UMAP · 细胞类型注释",
    "results.umapClusters": "UMAP · 聚类",
    "results.umapCoordinates": "UMAP 坐标",
    "results.umapMarkerActivity": "UMAP · 标志基因活性",
    "results.viewRevision": "查看版本 {revision}",
    "selection.acceptAgentProposal": "接受Agent 建议",
    "selection.add": "添加",
    "selection.addOrMove": "添加或移动",
    "selection.agentProposal": "Agent 建议",
    "selection.agentRationale": "Agent 建议依据",
    "selection.associations": "关联数",
    "selection.category": "类别",
    "selection.centroidCosine": "高维质心余弦",
    "selection.chooseACluster": "选择簇",
    "selection.chooseAClusterToAddOrMove": "选择要添加或移动的簇",
    "selection.chooseValue": "选择一个值",
    "selection.citedObservations": "引用的观测",
    "selection.confirmEditedGrouping": "确认编辑后的分组",
    "selection.downloadReviewedEvidence": "下载审查证据",
    "selection.exact": "仅所选性状",
    "selection.finalGroupName": "最终分组名称",
    "selection.finish": "完成",
    "selection.giveEachGroupADistinctNameAndAt": "请为每个分组填写独立名称，并至少添加一个簇。",
    "selection.group": "分组",
    "selection.groups": "分组数",
    "selection.includeDescendants": "包括后代性状",
    "selection.independentClusters": "单独保留的簇",
    "selection.keepCurrentGrouping": "保留当前分组",
    "selection.loadMore": "加载更多",
    "selection.mappedLoci": "已定位位点",
    "selection.newGroup": "新分组",
    "selection.noMatchingTraits": "无匹配性状",
    "selection.none": "无",
    "selection.normalizedGraphWeight": "归一化图权重",
    "selection.originalAgentRationale": "Agent 原建议依据",
    "selection.removeCluster": "移除簇",
    "selection.removeGroup": "移除分组",
    "selection.researcherEditedMembership": "研究者编辑了组成员",
    "selection.researcherEdits": "研究者编辑",
    "selection.restoreAgentProposal": "恢复Agent 建议",
    "selection.search": "搜索",
    "selection.searchTraits": "搜索性状",
    "selection.species": "物种",
    "selection.studies": "研究数",
    "selection.umapCentroidDistance": "UMAP 质心距离",
    "sequence.alignedAttribution": "对齐归因",
    "sequence.alignedGroups": "群体对齐比较",
    "sequence.alignedSequenceSegment": "实际对齐的序列区段",
    "sequence.attribution": "序列归因",
    "sequence.attributionAndCandidateWindows": "归因与候选窗口",
    "sequence.candidateOverview": "候选窗口总览",
    "sequence.candidateWindow": "候选窗口",
    "sequence.cellGroup": "细胞群体",
    "sequence.dnaRecord": "DNA 序列",
    "sequence.downloadNativeAlignment": "下载原生对齐图",
    "sequence.downloadPng": "下载 PNG",
    "sequence.eValue": "E 值",
    "sequence.individualScale": "纵轴使用该群体的独立刻度，贡献值保留原始正负和大小。",
    "sequence.loadingAcceptedSequenceResults": "正在读取已保存的序列结果…",
    "sequence.missingDetail": "已保存的序列详情暂不可用。",
    "sequence.motifMatches": "基序匹配",
    "sequence.nativeReportOrder": "原生报告顺序",
    "sequence.nativeTomtomAlignment": "Tomtom 原生对齐图",
    "sequence.negative": "负向贡献",
    "sequence.next": "下一页",
    "sequence.nextCandidates": "下一页候选",
    "sequence.nextOverview": "下一张总览",
    "sequence.noMatches": "此候选窗口无满足报告阈值的匹配。",
    "sequence.noPeaks": "此归因结果没有可报告的有效候选峰。",
    "sequence.optimalOffset": "最优偏移",
    "sequence.overlap": "重叠长度",
    "sequence.pValue": "P 值",
    "sequence.positive": "正向贡献",
    "sequence.previous": "上一页",
    "sequence.previousCandidates": "上一页候选",
    "sequence.previousOverview": "上一张总览",
    "sequence.qValue": "Q 值",
    "sequence.rebuildView": "重建视图",
    "sequence.regulatorySequenceResults": "调控序列结果",
    "sequence.reportedMatches": "条报告匹配",
    "sequence.reportingRule": "报告阈值",
    "sequence.rowsReportMotifSimilarityPEAndQ": "各行表示基序相似性。P、E、Q 值反映匹配的统计支持。转录因子结合与调控活性需要实验证据。",
    "sequence.sharedScale": "各群体共用贡献刻度和对齐的序列坐标。选择单个群体可以查看该群体的独立刻度。",
    "sequence.tfAndAccession": "转录因子及登录号",
    "sequence.thisSavedFigureIsUnavailable": "此已保存图表暂不可用。",
    "sequence.tomtomOrientation": "Tomtom 方向",
    "sequence.window": "窗口",
    "status.analysisCompleted": "分析已完成",
    "status.analysisCompletedHistoricalResult": "分析已完成 · 历史结果",
    "status.analysisFailed": "分析失败",
    "status.analysisInProgress": "正在运行分析",
    "status.answerAvailable": "回复已就绪",
    "status.answerUnavailable": "回复暂不可用",
    "status.cancelled": "已取消",
    "status.interrupted": "已中断",
    "status.planPrepared": "规划已完成",
    "status.planning": "正在规划",
    "status.preparingResponse": "正在准备回复…",
    "status.preparingResults": "分析已完成，正在准备结果和说明。",
    "status.readyForExecution": "已准备运行",
    "status.requestFailedBeforeAnalysisStarted": "请求失败，分析尚未开始",
    "status.requestReceived": "已收到请求",
    "status.resultUnavailable": "结果暂不可用",
    "status.revisionSelected": "已选定结果版本",
    "status.savedProgressRequiresRecovery": "需要恢复已保存的进度",
    "status.unavailable": "不可用",
    "summary.field.adjustedRandIndex": "ARI",
    "summary.field.ampSkippedUpdates": "AMP 跳过次数",
    "summary.field.assignmentRate": "分配率",
    "summary.field.averageMethod": "指标平均方式",
    "summary.field.cellOrderPreserved": "细胞顺序一致",
    "summary.field.checkpointOptimizerUpdates": "检查点训练成功更新次数",
    "summary.field.classifierAmpSkippedUpdates": "分类器 AMP 跳过次数",
    "summary.field.classifierOptimizerUpdates": "分类器成功更新次数",
    "summary.field.completeness": "完整性",
    "summary.field.density": "密度",
    "summary.field.embeddingDim": "嵌入维度",
    "summary.field.executedIterations": "训练迭代次数",
    "summary.field.homogeneity": "同质性",
    "summary.field.mappedFraction": "映射比例",
    "summary.field.measurement": "科研测量",
    "summary.field.metricBackend": "指标计算后端",
    "summary.field.modelState": "模型训练状态",
    "summary.field.nConditions": "条件数",
    "summary.field.nEvaluatedCells": "参与评估的细胞数",
    "summary.field.nFeatures": "特征数",
    "summary.field.nGroups": "分组数",
    "summary.field.nLists": "提交的列表数",
    "summary.field.nNeighbors": "近邻数",
    "summary.field.nPeaks": "峰数",
    "summary.field.nPredictedClusters": "预测簇数",
    "summary.field.nReferenceCategories": "参考类别数",
    "summary.field.nReferenceClasses": "参考类别数",
    "summary.field.nReported": "报告的记录数",
    "summary.field.nSequences": "序列数",
    "summary.field.nTests": "请求的检验数",
    "summary.field.nValidTests": "有效检验数",
    "summary.field.nnz": "非零项数",
    "summary.field.normalizedMutualInformation": "NMI",
    "summary.field.optimizerUpdates": "成功更新次数",
    "summary.field.preparation": "模型输入准备",
    "summary.field.referenceCategoryCount": "观察到的参考类别数",
    "summary.field.requestedIterations": "请求的训练迭代次数",
    "summary.field.species": "物种",
    "summary.field.targetMatched": "达到目标",
    "summary.field.vMeasure": "V-measure",
    "summary.value.averageMethod.arithmetic": "算术平均",
    "summary.value.modelState.fineTuned": "已微调",
    "summary.value.modelState.initialized": "已初始化",
    "summary.value.modelState.posttrained": "已后训练",
    "summary.value.modelState.pretrained": "已预训练",
    "summary.value.preparation.fragmentOverlapCounts": "片段重叠计数",
    "summary.value.preparation.orderedCcreMatrix": "已排序的 cCRE 矩阵",
    "summary.value.preparation.reorderedCcreMatrix": "重新排序的 cCRE 矩阵",
    "task.analysis": "科学分析",
    "task.analyzeGoEnrichment": "Gene Ontology 富集",
    "task.analyzeGwasEnrichment": "GWAS 关联位点富集",
    "task.analyzeMotifEnrichment": "基序发现与富集",
    "task.analyzeTfTargetEnrichment": "转录因子靶标富集",
    "task.buildReplicatePseudobulk": "考虑重复样本的伪批量分析",
    "task.buildScatacCellByFeatures": "调控特征矩阵",
    "task.callScatacPeaks": "可及性峰",
    "task.clustering": "聚类",
    "task.clusteringUmap": "聚类与 UMAP",
    "task.computeScatacQc": "scATAC 质量控制",
    "task.differentialAccessibility": "差异可及性",
    "task.evaluateCellClustering": "聚类评估",
    "task.evaluateCellPredictions": "细胞预测评估",
    "task.extractCellEmbeddings": "细胞嵌入",
    "task.fineTuneFoundationModel": "模型训练",
    "task.imputeAccessibility": "可及性插补",
    "task.inspectScatac": "数据集检查",
    "task.inspectScatacFragments": "片段检查",
    "task.nativeFunction": "{package} 函数",
    "task.predictCellTypes": "细胞类型预测",
    "task.prepareScatacFragments": "片段制备",
    "task.transferCellLabels": "细胞标签转移",
    "toolbar.automatic": "自动",
    "toolbar.dark": "切换至深色外观",
    "toolbar.language": "语言",
    "toolbar.light": "切换到浅色外观",
    "toolbar.mode": "Agent 工作模式",
    "toolbar.model": "对话模型",
    "toolbar.new": "新建对话",
    "toolbar.reasoning": "推理强度",
    "toolbar.recent": "最近对话",
    "workspace.aUsefulLabelForThisLibrary": "便于识别此文库的标签",
    "workspace.acceptedFieldDetails": "已验收字段（详情）",
    "workspace.addAnotherInput": "添加另一个输入",
    "workspace.advancedFileRegistration": "高级文件登记",
    "workspace.askAgent": "向 Agent 提问",
    "workspace.attachFiles": "添加文件",
    "workspace.bamDefaultSuffix": "（BAM 默认设置）",
    "workspace.browseAResult": "浏览结果",
    "workspace.cancelTurn": "取消当前请求",
    "workspace.close": "关闭",
    "workspace.configuredResources": "已配置资源",
    "workspace.conversationAndMessageComposer": "对话和消息编辑区",
    "workspace.conversationMessages": "对话消息",
    "workspace.createASessionOrReopenOneToBegin": "创建或重新打开会话以开始。",
    "workspace.default": "（默认）",
    "workspace.detailSection": "详情部分",
    "workspace.detailedEvidence": "详细证据",
    "workspace.eG001": "例如 001",
    "workspace.enterForANewLineCtrlEnterTo": "Enter 换行 · Ctrl / ⌘ + Enter 发送",
    "workspace.exactCategoricalField": "确切的分类字段",
    "workspace.exactSubjectId": "确切的对象 ID",
    "workspace.fileTransferProgress": "文件传输进度",
    "workspace.forAContingencyTable": "用于列联表",
    "workspace.fragmentDefaultSuffix": "（片段默认设置）",
    "workspace.inputsAndDeclarations": "输入与声明",
    "workspace.loadEarlierMessages": "加载更早的消息",
    "workspace.loadingFigure": "正在加载图表…",
    "workspace.loadingModelChoices": "正在加载模型…",
    "workspace.maximumRecords": "最多记录数",
    "workspace.messageAttachments": "消息附件",
    "workspace.methodsParameters": "方法与参数",
    "workspace.oneExplicitlyDeclaredLibrary": "一个明确声明的文库",
    "workspace.recentConversationsThisBrowser": "最近对话 · 此浏览器",
    "workspace.recordOffset": "记录偏移量",
    "workspace.registeredInput": "已登记输入",
    "workspace.reopen": "打开",
    "workspace.resizePanes": "调整工作区面板宽度",
    "workspace.retrySameSubmission": "重试同一提交",
    "workspace.reusableReferences": "可复用的参考资源",
    "workspace.secondAcceptedResult": "第二个已验收结果",
    "workspace.secondCategoricalField": "第二个分类字段",
    "workspace.selectAcceptedInputs": "选择本次请求所需的已验收结果，再描述任务。",
    "workspace.selectedInputOrder": "所选输入的顺序",
    "workspace.showSupportedDetail": "显示支持的详情",
    "workspace.stepProvenance": "步骤来源记录",
    "workspace.subjectWhenRequired": "对象（如需要）",
    "workspace.supportedDetailedEvidence": "支持查看的详细证据",
    "workspace.title": "Agent — 科研工作台",
    "workspace.useAcceptedResultsAsInputs": "使用已验收结果作为输入",
    "workspace.useRegisteredInputs": "使用已登记输入",
    "workspace.workspaceView": "工作区视图",
    "workspace.writeARequest": "编写请求"
  },
  "zh-TW": {
    "action.cancel": "取消",
    "action.done": "完成",
    "action.send": "傳送",
    "attachment.aR1R2BarcodeR3": "A：R1 + R2 條碼 + R3",
    "attachment.addAReferenceGenome": "新增參考基因組",
    "attachment.addAReusableLiftoverChain": "新增可重複使用的 liftOver 鏈",
    "attachment.addGeneIdentifierMapping": "新增基因識別碼對照表",
    "attachment.addGoAnnotations": "新增 GO 註釋",
    "attachment.addGoOntology": "新增 GO 本體",
    "attachment.addReferenceFasta": "新增參考 FASTA",
    "attachment.addReusableGeneAnnotation": "新增可重複使用的基因註釋",
    "attachment.addReusableGeneRelationships": "新增可重複使用的基因關係資料",
    "attachment.addSelected": "加入所選檔案",
    "attachment.bR1R2I2Barcode": "B：R1 + R2 + I2 條碼",
    "attachment.bamChoice": "選擇已設定的 BAM 輸入",
    "attachment.bamDefault": "使用明確設定的 BAM 脈絡",
    "attachment.bamHelp": "請說明要如何處理這個 BAM 檔案。分析前會請您補齊缺少的輸入。",
    "attachment.cellGroupingTsvCellIdGroup": "細胞分組 TSV（cell_id、group）",
    "attachment.cellGroups": "細胞分組",
    "attachment.changedReference": "待處理的參考資料要求已變更。請重新開啟該問題。",
    "attachment.checking": "正在檢查已宣告的成員檔案並完成定序文庫…",
    "attachment.choose": "選擇檔案",
    "attachment.chooseASupportedLayout": "選擇支援的讀序配置",
    "attachment.chooseChain": "選擇鏈檔",
    "attachment.chooseFasta": "選擇 FASTA",
    "attachment.chooseFileToRegister": "選擇要登錄的檔案",
    "attachment.chooseGene2GoFile": "選擇 gene2go 檔案",
    "attachment.chooseGtfOrGff": "選擇 GTF 或 GFF",
    "attachment.chooseMappingFile": "選擇對照檔",
    "attachment.chooseOboFile": "選擇 OBO 檔案",
    "attachment.chooseRelationshipsTsv": "選擇關係 TSV 檔",
    "attachment.chooseTheEncoding": "選擇編碼",
    "attachment.chooseTheReadRole": "選擇讀序用途",
    "attachment.chooseUploaded": "選擇已有檔案",
    "attachment.chunk": "分塊",
    "attachment.completeFastqLibrary": "完成 FASTQ 文庫",
    "attachment.completedLibraryLabel": "完成後的文庫標籤",
    "attachment.completingLibrary": "正在完成文庫…",
    "attachment.configuredHint": "為已上傳的來源選擇預先設定的輸入或宣告。",
    "attachment.declareFastq": "請先宣告各檔案的用途與編碼，再上傳檔案。系統不會依檔名指定用途。每個泳道及分塊都須上傳所有必要用途的檔案，I1 為選用。如需取代已登錄的檔案，請宣告新的文庫名稱。",
    "attachment.eligibilityNotice": "檔案會隨訊息送出。上傳後仍須確認檔案是否適用並執行分析。",
    "attachment.emptyQueue": "目前沒有待上傳的檔案。您可以直接傳送訊息。",
    "attachment.externalFragments": "外部片段",
    "attachment.failedRetry": "上傳失敗，請重試這個檔案。",
    "attachment.fastaIndex": "FAI 索引（選用，省略時會自動產生）",
    "attachment.fastqChoice": "選擇已設定的 FASTQ 輸入",
    "attachment.fastqDefault": "使用明確設定的 FASTQ 脈絡",
    "attachment.fastqHelp": "請說明要如何處理這個 FASTQ 文庫。所需參考資料和條碼資訊取決於分析方式。",
    "attachment.fastqLibrary": "FASTQ 文庫",
    "attachment.fileCountLimit": "每則訊息最多可附加 16 個檔案",
    "attachment.fileEncoding": "檔案編碼",
    "attachment.fileLimits": "每則訊息最多 16 個檔案 · 每個檔案上限 {size}",
    "attachment.fileRegistered": "{name} · {role} · 已登錄",
    "attachment.fileSelected": "{file} · 已選取。請先上傳檔案，再送出要求。",
    "attachment.fileTypeToRegister": "要登錄的檔案類型",
    "attachment.files": "已有檔案",
    "attachment.fragmentChoice": "選擇已核准的片段宣告",
    "attachment.fragmentDefault": "使用明確設定的片段預設值",
    "attachment.fragmentHelp": "請選擇包含參考資料、來源設定檔及命名空間的已核准片段宣告組。送出要求時會顯示尚缺的先決條件。",
    "attachment.fragments": "片段",
    "attachment.gzipFastq": "gzip 壓縮的 FASTQ",
    "attachment.h5adMatrix": "H5AD 矩陣",
    "attachment.help": "請附加檔案或選擇已登錄的輸入。上傳檔案不會啟動分析。",
    "attachment.i1OptionalIndex": "I1（選用索引）",
    "attachment.i2BarcodeLayoutB": "I2（條碼，配置 B）",
    "attachment.indexedFragments": "片段 + TBI",
    "attachment.inputRoles": "請說明各項所選輸入的用途。已設定的輸入可能包含相關設定。",
    "attachment.interrupted": "上傳中斷。請重新上傳同一個檔案以還原登錄。",
    "attachment.interruptedRetry": "上傳中斷。請重新上傳這個檔案。",
    "attachment.lane": "泳道",
    "attachment.libraryName": "文庫名稱",
    "attachment.libraryReady": "{name} · 文庫已登錄。請在訊息中說明分析內容。產生片段前須確認文庫脈絡符合要求。",
    "attachment.libraryUnselected": "{name} · 文庫已登錄，尚未選取。請先移除目前所選的輸入，再選取此文庫。",
    "attachment.limit": "超過此伺服器的單檔上限 {limit}。請移除檔案，或請管理員提高上限後再試一次。",
    "attachment.memberIdentity": "{name} · {library} · {role} · 泳道 {lane}／分塊 {chunk}",
    "attachment.memberReady": "{name} · 成員檔案已登錄。請上傳其餘已宣告用途的檔案，再完成 FASTQ 文庫。",
    "attachment.missingSubmission": "找不到已儲存的回合。請重新開啟工作階段以繼續。",
    "attachment.mixedInputs": "同時有新附加的 H5AD 檔案和先前選取的輸入。請先移除先前的選取項目或新附加的 H5AD 檔案，再傳送訊息。",
    "attachment.ncbiTaxonomyIdForANewSpecies": "新物種的 NCBI 分類 ID",
    "attachment.noRetained": "此工作階段沒有可用的已上傳檔案。",
    "attachment.noStructuredInputs": "沒有結構化輸入",
    "attachment.noUploadedInputSelected": "尚未選取已上傳的輸入",
    "attachment.orderedInputs": "請依序選取輸入，並在訊息中說明各輸入的用途。最多可選取 8 個 H5AD 或具有確切分組的 TSV 檔案。選取輸入不會啟動分析。",
    "attachment.pairedTbiIndexOptional": "配對的 TBI 索引（選用）",
    "attachment.parameterScope": "請指定數值及其適用的操作。",
    "attachment.plainFastq": "未壓縮的 FASTQ",
    "attachment.progress": "{file} 的上傳進度",
    "attachment.r1Genomic": "R1（基因組讀序）",
    "attachment.r2ABarcodeBGenomic": "R2（A：條碼／B：基因組讀序）",
    "attachment.r3GenomicLayoutA": "R3（基因組讀序，配置 A）",
    "attachment.readLayout": "讀序配置",
    "attachment.refreshLost": "重新整理頁面後無法繼續傳輸。請移除檔案後重新選取。",
    "attachment.registered": "{name} · 已登錄。請說明希望 Agent 執行的工作，再傳送訊息。",
    "attachment.registeredEligibility": "已上傳 · 分析時會檢查是否適用",
    "attachment.registeredInputs": "已登錄的輸入",
    "attachment.registeredUnselected": "{name} · 已登錄，尚未選取。請先移除目前所選的輸入，再選取此檔案。",
    "attachment.registering": "傳輸完成，正在等待登錄…",
    "attachment.registrationFailed": "無法登錄檔案。",
    "attachment.remove": "移除",
    "attachment.removeAttachment": "移除附件",
    "attachment.removeFile": "移除檔案",
    "attachment.removeIndex": "移除索引",
    "attachment.removeSelected": "從所選輸入中移除 {name}",
    "attachment.reopenReference": "請重新開啟待處理的參考資料要求。",
    "attachment.requestRejected": "要求遭拒",
    "attachment.retry": "再試一次",
    "attachment.retryUpload": "重試上傳",
    "attachment.roleOfTheNextFile": "下一個檔案的用途",
    "attachment.scatacSeqBam": "scATAC-seq BAM",
    "attachment.scatacSeqFastqLibrary": "scATAC-seq FASTQ 文庫",
    "attachment.selectLibraryMembers": "請選取同一個已宣告文庫中已完成的成員檔案。文庫完成後，才能選取並用於對話要求。",
    "attachment.serverUploadsDisabled": "此伺服器尚未設定檔案上傳功能。",
    "attachment.share": "分享給實驗室日後分析使用",
    "attachment.shared": "可在共用資料庫中使用",
    "attachment.sharedDisabled": "尚未設定共用參考資料庫。",
    "attachment.sharedEmpty": "此工作階段尚無可重複使用的參考資料。",
    "attachment.sharedOpen": "開啟工作階段即可查看其參考資料。",
    "attachment.sharedReferenceHelp": "上傳的參考資料預設為私人。請只分享您希望實驗室其他成員日後用於分析的參考資料。實驗資料集不會加入共用資料庫。",
    "attachment.sourceSelected": "{files} · 已選取。請先上傳此來源，再送出要求。",
    "attachment.title": "附加資料",
    "attachment.tooMany": "每則訊息最多可附加 16 個檔案。請先移除檔案再新增。",
    "attachment.transferCompleteRegistering": "傳輸完成 · 正在登錄…",
    "attachment.unavailable": "此伺服器無法使用附件。",
    "attachment.unconfirmed": "無法確認此附件。請重新開啟工作階段再試一次，或移除附件。",
    "attachment.unknownSubmission": "無法取得送出狀態。請重試同一筆送出作業，或重新開啟工作階段。",
    "attachment.unreadable": "無法讀取上傳回應。請重新上傳同一個檔案以還原登錄。",
    "attachment.unspecified": "未指定",
    "attachment.upload": "上傳",
    "attachment.uploadFailed": "上傳失敗",
    "attachment.uploadGeneIdentifierMapping": "上傳基因識別碼對照表",
    "attachment.uploadGoAnnotations": "上傳 GO 註釋",
    "attachment.uploadGoOntology": "上傳 GO 本體",
    "attachment.uploadNewFiles": "上傳新檔案",
    "attachment.uploadProgress": "正在上傳 {file} · {percent}%",
    "attachment.uploadReusableGeneAnnotation": "上傳可重複使用的基因註釋",
    "attachment.uploadReusableGeneRelationships": "上傳可重複使用的基因關係資料",
    "attachment.uploadReusableLiftoverChain": "上傳可重複使用的 liftOver 鏈",
    "attachment.uploadReusableReferenceFasta": "上傳可重複使用的參考 FASTA",
    "attachment.uploadStart": "正在上傳 {file}…",
    "attachment.uploading": "上傳中",
    "attachment.verifyReference": "參考資料已上傳。正在驗證所選科學資源…",
    "attachment.waitForUploads": "請等候上傳完成，或重試、移除上傳失敗的檔案，再傳送訊息。",
    "attachment.waitingToUpload": "等待上傳",
    "clarification.continue": "確認並繼續",
    "clarification.correct": "更正資訊",
    "clarification.pending": "需要補充說明",
    "clarification.plotField": "請選擇為這張圖著色的觀測欄位。",
    "clarification.plotFieldCount": "{field}（{count} 個觀測類別）",
    "clarification.previousReference": "曾用作參考",
    "clarification.provideDetails": "請補充資訊",
    "clarification.roleFile": "{role} 檔案",
    "clustering.actualCount": "實際分群數",
    "clustering.aswStrategy": "ASW 選參",
    "clustering.binarySearch": "二分搜尋",
    "clustering.candidate": "保留的候選結果",
    "clustering.candidateAccepted": "已接受保留的候選結果",
    "clustering.candidateLabel": "{count} 個分群 · 解析度 {resolution}",
    "clustering.conflictQuestion": "要使用哪種分群設定？",
    "clustering.countSource": "目標數量來源",
    "clustering.directCount": "直接傳入原生分群數參數",
    "clustering.explicitCount": "使用指定數量",
    "clustering.explicitSettings": "使用指定的原生設定",
    "clustering.fixedCount": "固定分群數",
    "clustering.fixedResolution": "固定解析度",
    "clustering.lowerResolution": "解析度下限",
    "clustering.matchStatus": "相符狀態",
    "clustering.matched": "精確相符",
    "clustering.maxTrials": "最多試驗次數",
    "clustering.nativeDefaults": "原生預設值",
    "clustering.observedCategories": "{count} 個類別",
    "clustering.recordedValue": "已記錄的值 {value}",
    "clustering.referenceCount": "統計參考標籤的實際類別",
    "clustering.referenceField": "參考標籤欄位",
    "clustering.referenceQuestion": "要用哪個參考標籤欄位來決定目標分群數？欄位旁的數字表示實際出現的類別數。",
    "clustering.selectedResolution": "所選解析度",
    "clustering.strategy": "分群參數策略",
    "clustering.targetCount": "目標分群數",
    "clustering.targetStrategy": "目標分群數搜尋",
    "clustering.trials": "搜尋試驗次數",
    "clustering.unmatched": "未找到精確相符的結果",
    "clustering.upperResolution": "解析度上限",
    "composer.hint": "請說明分析需求、詢問結果，或回答 Agent 的問題…",
    "composer.keyboardHelp": "Enter 傳送 · Shift+Enter 換行",
    "composer.resizeHeight": "調整訊息輸入框高度",
    "conversation.acceptedContinuation": "已接納接續執行的結果。先前的中斷通知屬於較早的嘗試。",
    "conversation.attachAFile": "附加檔案",
    "conversation.attachedToThisRequest": "已附加至此要求",
    "conversation.awaitingInputSelection": "等待選取輸入",
    "conversation.checkpoint": "記錄的基礎版本：{revision} · 世代：{generation}",
    "conversation.chooseATissueScope": "選擇組織範圍",
    "conversation.chooseFile": "選擇檔案",
    "conversation.continueFromThisResult": "從此結果繼續",
    "conversation.emptyHistory": "尚無回合。",
    "conversation.exactCitations": "確切引文",
    "conversation.explanation": "說明",
    "conversation.missingTargets": "此回合未儲存結果參照的詳細資料。",
    "conversation.modelProfile": "模型身分以此回合記錄的設定檔為準。",
    "conversation.no": "否",
    "conversation.noneSpecified": "未指定",
    "conversation.notUsedByThisRequest": "此要求未使用",
    "conversation.openingWorkspace": "正在開啟工作區…",
    "conversation.output": "輸出",
    "conversation.readyToRun": "分析已準備就緒。準備好繼續時即可啟動。",
    "conversation.recoverSavedProgress": "還原已儲存的進度",
    "conversation.recoveringSavedProgress": "正在還原已儲存的進度…",
    "conversation.refreshAnalysisInputs": "重新整理可用輸入",
    "conversation.researcher": "您",
    "conversation.resultReference": "結果參照",
    "conversation.resumeAnalysis": "繼續分析",
    "conversation.revision": "版本",
    "conversation.runPreparedAnalysis": "執行已備妥的分析",
    "conversation.savedResponse": "已儲存的回應",
    "conversation.selectedForAnalysis": "已選取供分析使用",
    "conversation.startWithYourDataOrAQuestion": "從您的資料或問題開始。",
    "conversation.subject": "主題",
    "conversation.title": "對話",
    "conversation.turn": "回合",
    "conversation.turnDetails": "回合詳細資料",
    "conversation.turnHistory": "回合歷程",
    "conversation.unusedAttachments": "此要求未使用部分附件",
    "conversation.useThisFile": "使用此檔案",
    "conversation.useUploadedFiles": "使用已上傳的檔案",
    "conversation.usedInTheAcceptedAnalysis": "已用於獲接納的分析",
    "conversation.viewResultDetails": "檢視結果詳細資料",
    "conversation.welcomeHelp": "請附加檔案，或說明您想瞭解的問題。",
    "conversation.yes": "是",
    "downloadError.compact": "如無法匯出整合檔案，仍可繼續使用精簡結果。",
    "downloadError.heading": "無法準備下載檔案",
    "downloadError.retry": "請返回分析分頁重新下載。已接納的科學結果仍可使用。",
    "downloadError.title": "科學資料下載",
    "downloads.png": "下載原始 PNG",
    "editor.advancedParameters": "進階參數",
    "editor.annotationMethod": "註釋方法",
    "editor.applyAndContinue": "套用並繼續",
    "editor.boolean": "布林值",
    "editor.cellTypeAnnotation": "細胞類型註釋",
    "editor.choice": "選項",
    "editor.chooseFunction": "為此值選擇函式",
    "editor.chooseTrueOrFalse": "請選擇真或假。",
    "editor.cluster": "群集",
    "editor.enterAJsonArray": "請輸入 JSON 陣列。",
    "editor.enterAJsonObject": "請輸入 JSON 物件。",
    "editor.enterAValueOfAtLeastMinimum": "請輸入大於或等於 {minimum} 的值。",
    "editor.enterCommaSeparatedNumbers": "請輸入數字並以逗號分隔。",
    "editor.functionRequested": "要求的原生函式",
    "editor.functionRequired": "請為此參數選擇要求的原生函式。",
    "editor.geneActivityFunction": "基因活性函式",
    "editor.geneActivityUseX": "基因活性 use_x",
    "editor.jsonArray": "JSON 陣列",
    "editor.jsonObject": "JSON 物件",
    "editor.keepRecorded": "請輸入 {name}，或保留原先記錄的值。",
    "editor.markerReference": "標記參考資料",
    "editor.maximumAnnotationDepth": "註釋深度上限",
    "editor.noChanges": "請先變更至少一個參數，再執行。",
    "editor.noParams": "此步驟沒有可調整的參數。",
    "editor.number": "數字",
    "editor.numberList": "數字清單",
    "editor.numberOrText": "數字或文字",
    "editor.parameterNameRequiresANumber": "參數 {name} 須為數字。",
    "editor.parameterNameRequiresAWholeNumber": "參數 {name} 須為整數。",
    "editor.pendingValue": "請提供所需的值，以繼續處理待辦要求。",
    "editor.population": "族群",
    "editor.preserveOmission": " · 未記錄值；留白即可維持省略狀態。",
    "editor.previousValue": " · 先前記錄的值：{value}",
    "editor.readOnly": "唯讀",
    "editor.recordedDefault": " · 省略時的原生值或預設值：{value}",
    "editor.recordedExecutionDetails": "已記錄的執行詳細資料",
    "editor.recordedSettings": "已記錄的設定",
    "editor.resolveQuestion": " · 請輸入值以回答此問題。",
    "editor.run": "套用變更並執行",
    "editor.selectAll": "全選",
    "editor.selectedAnalysis": "所選分析：{selected} · 僅送出變更。支援重複使用的未變更步驟將沿用。",
    "editor.set": "設定 {name}",
    "editor.setNull": "將 {name} 設為顯式 null",
    "editor.sharedPreparation": "共用準備作業",
    "editor.staleDialog": "對話已變更。請為所需的結果重新開啟參數對話框。",
    "editor.supplyRequestedParameter": "提供所要求的參數",
    "editor.text": "文字",
    "editor.textList": "文字清單",
    "editor.tissueContext": "組織脈絡",
    "editor.title": "調整參數",
    "editor.valueType": "{step} 中 {argument} 的值類型",
    "editor.youCanSupplyThisValueInYourReply": "您可以在回覆中提供此值。",
    "error.applicationFailed": "應用程式無法完成此回合。",
    "error.attachmentsDisabled": "尚未設定科學資料附件。",
    "error.bamLibraryContextRequired": "請為這個 BAM 檔案選取已核准的 paired-ATAC 文庫脈絡，且須已明確宣告校正後的細胞條碼（corrected-CB）。",
    "error.bamProfileRequired": "準備片段前，請先選取符合要求的 paired-ATAC BAM 來源設定檔。",
    "error.bamReferenceRequired": "請選取與此 BAM 相容且已核准的人類/hg38 或小鼠/mm10 參考資料套件。",
    "error.bamResourceAmbiguous": "目前已設定多個 BAM 預設脈絡。準備片段前，請明確選取符合要求的脈絡。",
    "error.bamSourceMismatch": "此計畫未使用所選已登錄的 BAM 與符合要求的脈絡。",
    "error.bamSourceRequired": "使用此脈絡前，請先上傳並選取 BAM 來源。",
    "error.binaryStream": "請以二進位串流傳送檔案。",
    "error.changedSession": "工作階段已變更。請重新開啟後再送出新回合。",
    "error.downloadBusy": "下載作業已滿。請等待進行中的下載完成，再重試此檔案。",
    "error.epizooResourceConsumptionMismatch": "此計畫未使用所選 EpiZoo 資源與宣告。",
    "error.epizooResourceRequired": "請選取已接納的 EpiZoo 目標模型以執行推論。",
    "error.fastqCollectionIncomplete": "此 FASTQ 文庫缺少必要用途的讀序。",
    "error.fastqCollectionInvalid": "FASTQ 文庫宣告彼此衝突，或使用了不支援的配置或用途。",
    "error.fastqCollectionRequired": "如要對成員檔案執行科學操作，請先完成並選取 FASTQ 文庫。",
    "error.fastqLibraryContextRequired": "請選取已核准的文庫脈絡，其中須繫結這些確切的 FASTQ 來源、條碼規則、命名空間及適用的允許清單。",
    "error.fastqReferenceRequired": "請選取與此 FASTQ 文庫相容且已核准的人類/hg38 或小鼠/mm10 參考資料套件。",
    "error.fastqResourceAmbiguous": "目前已設定多個 FASTQ 預設脈絡。準備片段前，請明確選取符合要求的脈絡。",
    "error.fastqSourceMismatch": "此計畫未使用所選已登錄的 FASTQ 文庫與符合要求的脈絡。",
    "error.fastqSourceRequired": "使用此脈絡前，請先上傳並完成 FASTQ 文庫。",
    "error.fileLimit": "已接納的科學檔案超過設定的下載上限。",
    "error.fileUnavailable": "已接納的科學檔案無法使用或不符合下載條件。",
    "error.fragmentsNamespaceRequired": "請宣告此片段來源用於處理的命名空間。",
    "error.fragmentsProfileRequired": "請宣告支援的外部片段來源設定檔。",
    "error.fragmentsReferenceRequired": "請為宣告的物種和組裝版本選取已核准的參考資料套件。",
    "error.fragmentsResourceAmbiguous": "目前有多組片段預設值。請明確選取參考資料與來源宣告。",
    "error.fragmentsResourceRequired": "請選取已核准的片段參考資料與來源宣告，或請管理員設定。",
    "error.fragmentsSourceMismatch": "此計畫未使用所選已登錄的片段來源與宣告。",
    "error.fragmentsSourceRequired": "使用這些宣告前，請先上傳並選取外部片段來源。",
    "error.genericRequest": "Agent 無法完成此要求。",
    "error.h5adSourceMismatch": "此計畫未使用所選已登錄的 H5AD。",
    "error.h5adSpeciesRequired": "請宣告資料集的物種，供目標模型推論使用。",
    "error.httpOperation": "要求的 HTTP 操作無法使用。",
    "error.incompleteIndex": "配對索引尚未傳輸完畢。",
    "error.intentBinding": "無法將解讀後的要求對應至提供的資料或結果。尚未啟動新的分析。",
    "error.interruptedRecovery": "本次互動在儲存回應前已停止。請傳送新訊息以繼續。科學運算尚未恢復執行。",
    "error.invalidHttp": "HTTP 要求無效。",
    "error.invalidInput": "互動要求無效。",
    "error.invalidSession": "工作階段無法使用或無效。",
    "error.localResourceAccessInvalid": "本機來源無法使用，或不符合核准的來源規範。",
    "error.localResourceBindingInvalid": "已登錄輸入的繫結或其明示的科學宣告無效。",
    "error.localResourceConflict": "此登錄識別碼已屬於其他來源紀錄。",
    "error.localResourceConsumptionMismatch": "此計畫未使用所選科學資源的確切繫結。",
    "error.localResourceDeclarationRequired": "輸入缺少必要的明示科學宣告。",
    "error.localResourceDiscoveryLimit": "已登錄資源清單超過支援的上限。",
    "error.localResourceIntegrityInvalid": "本機來源的位元組內容已與登錄時不符。",
    "error.localResourceOperationUnsupported": "本機資源繫結不支援此操作。",
    "error.localResourceRecordInvalid": "本機資源紀錄不完整、已毀損或無效。",
    "error.localResourceTypeUnsupported": "不支援宣告的本機輸入類型。",
    "error.localResourceUnavailable": "已登錄的本機資源無法使用。",
    "error.matrixLimit": "已接納的矩陣超過設定的下載上限。",
    "error.matrixUnavailable": "已接納的矩陣無法使用或不符合下載條件。",
    "error.missingArtifact": "已接納的呈現產物無法使用。",
    "error.missingPresentation": "此歷史回合沒有已儲存的顯示回應。",
    "error.missingReference": "所要求的回合、版本或參照無法使用。",
    "error.missingScientificFile": "已接納的科學檔案無法使用。",
    "error.missingSession": "此伺服器上已無這段對話。",
    "error.modelLimit": "已接納的模型檢查點超過設定的下載容量。",
    "error.modelUnavailable": "所要求的模型設定檔未列為選項或無法使用。",
    "error.multiInputRoleInvalid": "各項所選輸入須有相異且支援的科學用途。",
    "error.multiInputSourceMismatch": "此計畫未依宣告的科學用途使用確切的所選輸入。",
    "error.nativeExecutionBusy": "設定的原生執行槽正在使用。系統未啟動其他工作，請聯絡維運確認何時可用。",
    "error.nativeExecutionFailed": "隔離的原生工作執行失敗。已保留維運診斷。系統未產生科學結論或自動重試。",
    "error.nativeExecutionTimeout": "原生工作超出設定的執行時間。該工作的程序樹已停止，系統未自動重試。",
    "error.nativeExecutionUnavailable": "設定的原生執行後端無法使用，或無法確認程序已清理。請聯絡維運查閱執行診斷。系統未自動重試。",
    "error.nativeMemoryExhausted": "原生工作耗盡了設定的記憶體資源。系統未驗收科學結果、自動重試或縮減資料。",
    "error.nativeScientificRuntime": "所需的隔離科學執行環境無法使用或不相容。請聯絡維運修復後重試。",
    "error.nativeScientificRuntimeNamed": "所需的隔離科學執行環境 {runtime} 無法使用或不相容。請聯絡維運修復後重試。",
    "error.planningInterrupted": "規劃在儲存可繼續的計畫前中斷。",
    "error.pngType": "此產物不是支援的 PNG 圖片。",
    "error.processing": "此回合正在處理中。",
    "error.processingInterrupted": "處理作業在儲存回應前已停止。現有科學結果已保留。重新開啟或重試都不會重新執行分析。",
    "error.referenceQualification": "參考資料未通過資格檢查。請確認 FASTA、選用的 FAI，以及各特徵的確切重疊群和座標。",
    "error.requestFailed": "應用程式無法完成此要求。",
    "error.requestSize": "要求內容過大。",
    "error.runCancelled": "執行已在檢查點取消。",
    "error.sameOrigin": "請使用同源的 Agent 應用程式。",
    "error.savedEvidence": "此回答所需的已儲存證據無法使用或無效。",
    "error.scientificArgumentsInvalid": "科研工具的參數無效。",
    "error.sendJson": "請送出有效的 JSON 要求。",
    "error.stepCancelled": "執行已取消，此步驟未啟動。",
    "error.turnConflict": "此回合識別碼已屬於另一筆送出作業。",
    "error.unreachable": "無法連線至 Agent。已保留送出回合的 ID，以便查詢狀態或重試同一筆送出作業。",
    "error.unreadable": "無法讀取 Agent 傳回的回應。",
    "error.uploadBusy": "上傳作業已滿。請重試同一個附件。",
    "error.uploadConflict": "此上傳識別碼已屬於位元組內容或中繼資料不同的檔案。",
    "error.uploadInterrupted": "檔案傳輸未完成。請重新上傳同一個附件。",
    "error.uploadRequest": "上傳要求無效。",
    "error.uploadRequestInvalid": "請傳送一個具有有效上傳識別碼及檔名的檔案。",
    "error.uploadStorageExhausted": "上傳儲存空間已滿或已達磁碟配額。請管理員釋放空間後，再重試同一個附件。",
    "error.uploadStorageInvalid": "受控的上傳位置無法使用或不安全。",
    "error.uploadStorageLimit": "受控的上傳位置已達檔案數量上限。",
    "error.uploadTooLarge": "附件超過設定的上傳大小限制。",
    "error.uploadTooLargeDetailed": "設定的單檔上傳上限為 {max_bytes} 位元組。請管理員檢查此輸入的 upload_max_bytes 設定。",
    "error.workersBusy": "本機處理回合的工作程序皆在忙碌中。請稍後重試此筆送出作業。",
    "evidence.authorityScope": "權限範圍",
    "evidence.availability": "可用狀態：{status}\n範圍：{scope} · 世代：{generation}",
    "evidence.backgroundHits": "背景命中數（K）",
    "evidence.backgroundSize": "背景（N）",
    "evidence.checks": "已接納的驗證檢查",
    "evidence.chooseField": "請選擇已接納的欄位，再選取「顯示證據」以查看確切值。",
    "evidence.contract": "結果契約",
    "evidence.coverage": "涵蓋範圍",
    "evidence.dependency": "相依步驟：{step}",
    "evidence.derivation": "描述性讀取的來源與涵蓋範圍",
    "evidence.digest": "證據 SHA",
    "evidence.displayFailure": "已收到接納的證據，但瀏覽器無法顯示。請重新整理頁面再試一次。",
    "evidence.downloadReport": "下載證據報告",
    "evidence.facts": "範圍內已接納的事實",
    "evidence.limitations": "限制",
    "evidence.lineage": "已接納的沿革",
    "evidence.missingAuthority": "此已接納的結果缺少可供後續科學作業使用的授權依據。",
    "evidence.missingValue": "無已接納的值",
    "evidence.noSections": "此輸出沒有經審查的詳細證據區段。",
    "evidence.noValue": "沒有可用的已接納值。",
    "evidence.notRecorded": "未記錄",
    "evidence.omitted": "已省略",
    "evidence.operation": "已接納的操作：{operation}。",
    "evidence.output": "來源輸出",
    "evidence.partialCoverage": "僅涵蓋部分資料。省略紀錄無法證明其不存在。",
    "evidence.priorInput": "使用先前已接納的輸入：{argument}。此繫結可識別重複使用的歷史輸入。",
    "evidence.reading": "正在讀取已接納的證據…",
    "evidence.recordedNull": "已記錄 null",
    "evidence.recovery": "復原契約",
    "evidence.renderFailure": "無法顯示已接納的證據。",
    "evidence.reportHelp": "下載完整證據記錄，包含已驗收的事實、來源與限制。",
    "evidence.reportTitle": "證據與溯源",
    "evidence.run": "來源執行",
    "evidence.runSha": "執行結果 SHA",
    "evidence.show": "顯示證據",
    "evidence.step": "來源步驟",
    "evidence.stepSha": "已接納步驟的 SHA",
    "evidence.targetHits": "目標命中數（O）",
    "evidence.targetSize": "目標（n）",
    "evidence.tool": "工具",
    "evidence.unavailable": "無法使用",
    "evidence.unsupported": "不支援",
    "evidence.verification": "驗證與來源",
    "figure.ambiguousMarkers": " 已略過 {count} 個重複的所選名稱，因為原生排名無法唯一識別特徵欄。請參閱完整的標記證據。",
    "figure.analysisFigure": "分析圖表",
    "figure.annotationLevel": "註釋層級",
    "figure.annotationUmapCaption": "已接納的 UMAP 依階層註釋著色，採用可精確追溯的原始來源與依序排列的細胞。最終標籤可能繼承自上層；annotation_status 保留本輪證據。灰色代表未指派。座標沿用既有結果。",
    "figure.attributionCaption": "所選細胞分組的核苷酸貢獻值以正負號表示，並使用相同座標軸。灰色區段代表未編碼的鹼基。",
    "figure.categoricalCaption": "已接納的 UMAP 座標依記錄的類別欄位著色。提供或預測的標籤無法作為獨立驗證。",
    "figure.clusterUmapCaption": "UMAP 依已接納的原生分群著色。群間區隔僅供描述，無法獨立驗證細胞身分。",
    "figure.clusteringCaption": "分群與已記錄參考標籤的一致程度。解讀時須考量參考資料的來源與獨立性。",
    "figure.clusteringMetrics": "分群一致性",
    "figure.compositionCaption": "最終的 cell_type_final 標籤可繼承自上層。本輪的 annotation_status 保留模稜兩可或尚待釐清的證據；繼承的標籤不足以獨立、高信度地判定亞型。分支識別碼用來辨識運算所得的族群，無法證實生物學身分。",
    "figure.coordinateCaption": "已接納的 UMAP 座標。此座標圖未指定群集或細胞類型。",
    "figure.figures": "圖表",
    "figure.finalAnnotation": "最終註釋",
    "figure.genericCaption": "已發布的圖表。來源詳情見下方。",
    "figure.hierarchyCaption": "已接納的分支關係及實際停止結果。運算劃分出的子群並未經獨立驗證為細胞類型。",
    "figure.historicalCaption": "已接納的歷史 PNG。缺少圖表主題的中繼資料，無從認定此圖與所選欄位相關。",
    "figure.inspect": "開啟原尺寸 PNG",
    "figure.inspectAction": "檢視",
    "figure.markerDotCaption": "已接納的基因活性：顏色表示 log1p（平均基因活性），大小表示活性 > 0 的比例。圖中列出具代表性的原生正向標記。活性由可及性推得，並非實測的 RNA 表現量，也不能作為獨立驗證。",
    "figure.markerHeatmapCaption": "顏色表示 log1p（已接納的平均基因活性）。圖中顯示具代表性的原生正向標記。活性由可及性推得，並非實測的 RNA 表現量。圖上標示了所涵蓋的分組與基因名稱。",
    "figure.markerUmapCaption": "顏色表示 log1p（基因活性），未做額外正規化。所有細胞使用同一份已接納的 UMAP。由可及性推得的活性並非實測的 RNA 表現量。原生標記可協助檢視候選註釋和群集內異質性；這些證據彼此相依，無法作為獨立的生物學驗證。",
    "figure.missingUmap": "這次發布沒有可用且相容的已接納 UMAP。",
    "figure.motifWindowCaption": "陰影標示候選視窗。下方長條標示第一筆回報的 Tomtom 匹配所對齊的區段。報告包含所有匹配結果。",
    "figure.previewUnavailable": "無法預覽圖表。請下載已儲存的 PNG 以檢視；分析未重新執行。",
    "figure.qcCaption": "已儲存的原生品管量測值，以及記錄的來源族群。缺失值已明確標示；篩選後未重新計算分布概況。門檻值描述所選的篩選結果。",
    "figure.reusedCoordinates": "已接納的 UMAP 座標來自 {coordinateSource}。類別：{field}，來源為 {labelSource}。繪製此圖時未重新擬合 UMAP；確切來源已儲存於技術報告。",
    "figure.technicalReport": "技術報告",
    "guidance.candidateIdentity": "{capability} · 候選項目 {candidate} · 來源回合 {turn}",
    "guidance.details": "詳細資料",
    "guidance.evidenceHandles": "證據控點",
    "guidance.explicitInputs": "明示的輸入",
    "guidance.guidanceScope": "建議範圍",
    "guidance.historical": "記錄的版本：{id}",
    "guidance.missingReadiness": "此歷史候選項目未儲存就緒狀態的中繼資料。",
    "guidance.missingRevision": "此歷史畫面未儲存當時版本的中繼資料。",
    "guidance.option": "選項",
    "guidance.planNotes": "方案說明",
    "guidance.planPreparation": "方案說明與準備條件",
    "guidance.readiness": "就緒狀態",
    "guidance.registered": "已登錄",
    "guidance.requestScope": "要求範圍",
    "guidance.requiredParameters": "必要參數",
    "guidance.requiredPorts": "必要連接埠",
    "guidance.requirements": "分析需求",
    "guidance.start": "啟動此分析",
    "guidance.title": "建議的分析",
    "native.acceptedResult": "已接納的結果",
    "native.argumentAcceptedResult": "{name} 的已接納結果",
    "native.argumentBoolean": "{name} 的布林值",
    "native.argumentChoice": "{name} 的選項",
    "native.argumentColumn": "{name} 的欄位",
    "native.argumentInputType": "{name} 的輸入類型",
    "native.argumentMatrixOrientation": "{name} 的矩陣方向",
    "native.argumentSource": "{name} 的來源",
    "native.argumentSparseFormat": "{name} 的稀疏格式",
    "native.argumentTableFormat": "{name} 的表格格式",
    "native.argumentUpload": "上傳 {name}",
    "native.argumentValue": "{name} 的值",
    "native.awaitingAcceptance": "等待接納",
    "native.callDetails": "呼叫詳細資料",
    "native.callDetailsUnavailable": "無法取得呼叫詳細資料。",
    "native.callId": "呼叫 ID",
    "native.cellsFeatures": "細胞 × 特徵",
    "native.chooseAFunction": "選擇函式…",
    "native.chooseAPackage": "選擇套件…",
    "native.chooseAnAcceptedOutput": "選擇已接納的輸出…",
    "native.chooseAnUploadedFile": "選擇已上傳的檔案…",
    "native.chooseFile": "為 {name} 選擇檔案",
    "native.classes": "類別",
    "native.completed": "已完成",
    "native.completedWithoutADataResult": "已完成，未產生資料結果。",
    "native.configuration": "設定",
    "native.constructor": "GOEnrichmentStudyNS 建構式選項",
    "native.constructorHint": "建構式的選用 JSON（namespaces、propagate_counts、alpha、methods）",
    "native.csvCommaSeparated": "CSV（以逗號分隔）",
    "native.csvTsvColumnList": "CSV／TSV 欄位 → 清單",
    "native.csvTsvDataframe": "CSV／TSV → DataFrame",
    "native.csvTsvMatrix": "CSV／TSV → 矩陣",
    "native.datasetDimensions": "CellDataset 預設值 · human_num_ccres={human}，mouse_num_ccres={mouse}。可編輯值採用預訓練模型的維度。",
    "native.default": "預設值",
    "native.disabledByNativeOptions": "已由原生選項停用",
    "native.documentation": "原生文件",
    "native.downloadUnavailable": "無法下載。",
    "native.downloads": "下載",
    "native.empty": "尚無已儲存的呼叫",
    "native.emptyCollection": "集合為空。",
    "native.emptyHelp": "傳回值、已修改的輸入及檔案會顯示在這裡。",
    "native.emptyString": "已提供 · 空字串",
    "native.epizooTrainer": "EpiZoo 訓練器",
    "native.exactColumnName": "確切的欄名",
    "native.executionDiagnostic": "原生執行：{execution}。{diagnostic}",
    "native.explicitNull": "已提供 · 明確指定 null",
    "native.featuresCellsTranspose": "特徵 × 細胞（轉置）",
    "native.figurePreviewOnly": "儲存的影像保留繪圖內容。無法還原 Python Figure 和 Axes 物件。",
    "native.finalizing": "正在完成",
    "native.finishSavedResult": "完成已儲存的結果",
    "native.function": "函式",
    "native.functionCall": "函式呼叫",
    "native.goAnnotation": "GO 註釋",
    "native.goOntology": "GO 本體",
    "native.h5adAnndata": "H5AD → AnnData",
    "native.h5adRMatrix": "H5AD → R 矩陣",
    "native.handle": "控點",
    "native.heading": "已儲存的輸出",
    "native.incompleteNativeComponents": "不完整的原生元件",
    "native.index": "索引",
    "native.indexedReferenceGenome": "已建立索引的參考基因組",
    "native.inputs": "輸入",
    "native.integerRange": "{name}：請輸入此瀏覽器能精確表示的整數",
    "native.jsonValueListOrObject": "JSON 值、清單或物件",
    "native.latest": "最新",
    "native.length": "長度",
    "native.libraryCheckpointStateDictionary": "資料庫檢查點的狀態字典",
    "native.libraryGoStudy": "以資料庫參考資料建立 GOEnrichmentStudyNS",
    "native.loading": "正在載入…",
    "native.managedOutputFilename": "受管理的輸出檔名",
    "native.member": "成員",
    "native.model": "預訓練模型",
    "native.modelFromLibrary": "資料庫中的模型",
    "native.modelOptions": "模型建構選項。若要重建連續值，請選擇 EpiAgent_MSE 或 EpiZooDI。",
    "native.modifiedArgument": "修改後的 {name}",
    "native.modifiedInput": "已修改的輸入",
    "native.names": "名稱",
    "native.nativeDataloader": "原生 DataLoader",
    "native.nativeDefault": "原生預設值",
    "native.nativeFileInput": "原生檔案輸入",
    "native.nativeWorkspaceView": "原生工作區檢視",
    "native.newWorkspace": "新增工作區",
    "native.noFunctionMetadataAvailable": "無可用的函式中繼資料。",
    "native.noFunctionsAvailable": "無可用的函式。",
    "native.noInstalledPackagesAvailable": "無可用的已安裝套件。",
    "native.noSignature": "無法讀取已安裝函式的簽章。",
    "native.nullOption": "明確指定 null",
    "native.number": "請輸入有限數值。",
    "native.numericArray": "數值陣列",
    "native.numpyArrayFile": "NumPy 陣列檔",
    "native.omitted": "已省略",
    "native.package": "套件",
    "native.parameterValue": "參數值",
    "native.parameters": "參數",
    "native.partialScientificResult": "部分科學結果",
    "native.pinnedDnabert2Tokenizer": "固定版本的 DNABERT2 詞元化工具",
    "native.pinnedSeamConfiguration": "固定的 SEAM 設定",
    "native.populationGeneIdsAsAJsonList": "以 JSON 清單表示的母體基因識別碼",
    "native.populationIds": "母體基因識別碼",
    "native.previewRows": "預覽資料列",
    "native.previewUnavailable": "無法預覽。",
    "native.producedFiles": "產生的檔案",
    "native.rType": "R 型別",
    "native.rdsRestoration": "已在安裝的 R 執行環境驗證 saveRDS/readRDS 往返讀取。未驗證可攜性。",
    "native.readingFunctionMetadata": "正在讀取函式中繼資料…",
    "native.readingInstalledFunctions": "正在讀取已安裝的函式…",
    "native.readingInstalledPackages": "正在讀取已安裝的套件…",
    "native.recordedArguments": "已記錄的引數",
    "native.recovering": "正在復原…",
    "native.reference": "參考基因組",
    "native.required": "必填",
    "native.returnValue": "傳回值",
    "native.run": "執行函式",
    "native.runIdentity": "執行",
    "native.savedCalls": "已儲存的呼叫",
    "native.seamCheckpointFromLibrary": "資料庫中的 SEAM 檢查點",
    "native.selectGenome": "選擇已建立索引的參考基因組",
    "native.selectGoAnnotation": "選擇 GO 註釋",
    "native.selectGoOntology": "選擇 GO 本體",
    "native.selectReferenceGenome": "選擇參考基因組…",
    "native.session": "工作階段",
    "native.slots": "插槽",
    "native.sourceBytes": "來源位元組",
    "native.sourceMime": "來源 MIME 類型",
    "native.sourceSha256": "來源 SHA-256",
    "native.sparseMatrix": "稀疏矩陣",
    "native.submitted": "已送出",
    "native.submittingFunction": "正在送出函式…",
    "native.supplied": "已提供",
    "native.tsvTabSeparated": "TSV（以定位字元分隔）",
    "native.uploadedCheckpointStateDictionary": "已上傳的檢查點狀態字典",
    "native.uploading": "正在上傳…",
    "native.validated": "已驗證",
    "native.value": "值",
    "parameterHelp.clusterCount": "傳給原生函式的分群數。",
    "parameterHelp.components": "建立鄰居圖時使用的主成分數量。",
    "parameterHelp.countingStrategy": "選擇統計片段、插入位點或成對插入位點。",
    "parameterHelp.directedGraph": "將圖中的邊視為有向邊。",
    "parameterHelp.distanceMetric": "比較細胞時使用的距離度量。",
    "parameterHelp.edgeWeights": "分群時使用圖的邊權重。",
    "parameterHelp.hardNeighborCutoff": "將每個細胞的鄰居限制為指定數量的最近鄰。",
    "parameterHelp.iterations": "傳給原生函式的迭代次數。",
    "parameterHelp.metricOptions": "所選距離度量專用的選項。",
    "parameterHelp.neighbors": "每個細胞納入考量的最近鄰數量。",
    "parameterHelp.neighborsKey": "指定要使用的已儲存鄰居圖鍵名。",
    "parameterHelp.neighborsMethod": "從鄰居距離計算圖連接的方法。",
    "parameterHelp.pairwiseKey": "{slot} 中成對鄰接矩陣的鍵名。",
    "parameterHelp.randomSeed": "用於重現隨機選擇的種子。",
    "parameterHelp.representation": "使用輸入資料中的表示鍵名，保留原有拼寫。",
    "parameterHelp.resolution": "解析度控制圖分割的細緻程度。",
    "parameterHelp.restrictGroups": "僅對觀測欄位中選定的類別執行分群。",
    "parameterHelp.resultKey": "此函式儲存結果所用的資料鍵名。",
    "parameterHelp.returnCopy": "要求原生函式傳回副本。",
    "preparation.addPopulation": "請將各族群加入待選清單，再完成選取。",
    "preparation.additionalMatrix": "補充訓練矩陣",
    "preparation.allCategories": "所有類別",
    "preparation.analyzeIndependently": "分別分析",
    "preparation.anatomy": "目前的解剖構造描述：{anatomy}。",
    "preparation.anchorSpeciesGeneAnnotation": "錨定物種的基因註釋",
    "preparation.annotationSource": "請提供並指明要註釋的原始計數資料集。",
    "preparation.associationScopes": "請提供 {scopes} 中與性狀相關的基因組座標。",
    "preparation.backgroundGeneIdentifierColumn": "背景基因識別碼欄位",
    "preparation.barcodeExtraction": "條碼擷取",
    "preparation.barcodeRegex": "條碼規則運算式",
    "preparation.barcodeRegexChoice": "使用規則運算式擷取條碼",
    "preparation.barcodeTag": "條碼標記",
    "preparation.barcodeTagChoice": "從 BAM 標記擷取條碼",
    "preparation.barcodesFromMultipleSamples": "來自多個樣本的條碼",
    "preparation.basisForTheEffectiveGenomeSize": "有效基因組大小的依據",
    "preparation.binaryAccessibility": "二值可及性（0 或 1）",
    "preparation.ccreGroups": "請選取一或多個「{label}」選項。每個選項都會顯示共有及物種特有的 cCRE 詞元數。",
    "preparation.cellGroupingField": "細胞分組欄位",
    "preparation.cellSelectionHistory": "細胞篩選歷程",
    "preparation.cellsAlreadySelectedByTheStudy": "研究中已選取的細胞",
    "preparation.chooseOperand": "此分析要使用哪個「{label}」選項？",
    "preparation.chooseOperandForTask": "「{purpose}」應使用哪個{label}？",
    "preparation.chooseStep": "哪個分析步驟應套用「{label}」設定？",
    "preparation.chromosomeSizesReference": "染色體大小參考資料",
    "preparation.configuredResource": "此來源應使用哪個已設定的科學資源？",
    "preparation.confirmOperand": "請確認{label}為{value}。",
    "preparation.contextChanged": "先前記錄的科學分析脈絡已變更或無法使用。",
    "preparation.continueComposition": "繼續進行分群與組成分析",
    "preparation.continuePairs": "繼續進行 cCRE 配對",
    "preparation.controlCoordinateConvention": "對照組座標慣例",
    "preparation.controlGroupingField": "對照組分組欄位",
    "preparation.controlPopulations": "對照族群",
    "preparation.coordinateConflict": "所選輸入的{label}資訊互相衝突。請提供正確值。",
    "preparation.coordinateConvention": "座標慣例",
    "preparation.crossSpeciesGeneRelationships": "跨物種基因關係",
    "preparation.deNovo": "切換為 de novo 轉移",
    "preparation.declarationDetails": "{label}：{details}",
    "preparation.depthFiltered": "已依片段數篩選的條碼",
    "preparation.dnaRecords": "DNA 紀錄",
    "preparation.effectiveGenomeSize": "有效基因組大小",
    "preparation.fragmentCounts": "片段計數",
    "preparation.geneAnnotationReference": "基因註釋參考資料",
    "preparation.generateUmap": "產生 UMAP",
    "preparation.genomeSizeQuestion": "針對此組裝版本和分析範圍，MACS3 應採用多少個鹼基作為有效基因組大小？",
    "preparation.goOperands": "請為 GO 富集分析選取一或多個「{label}」選項。",
    "preparation.groupingField": "分組欄位",
    "preparation.human": "人類",
    "preparation.incompatibleRepresentation": "所要求的 {method} 模型與所選輸入（{species}）不相容。是否改用 {alternative}？",
    "preparation.inputAssembly": "參考基因組版本",
    "preparation.inputMatrix": "輸入矩陣",
    "preparation.inputMatrixQuestion": "{matrix}中的數值代表什麼？",
    "preparation.inputMatrixTfidfQuestion": "{matrix}中的數值代表什麼？這將決定分析是進行 TF-IDF 正規化，還是直接使用已有的正規化數值。",
    "preparation.inputOrganism": "輸入細胞的物種",
    "preparation.insertionCounts": "插入位點計數",
    "preparation.interrupted": "分析開始前，準備工作中斷。已儲存你的回答。",
    "preparation.louvainClusters": "Louvain 群集",
    "preparation.macroCcreGroups": "macro-cCRE 分組",
    "preparation.motifOperand": "請為序列基序富集分析選取「{label}」。",
    "preparation.mouse": "小鼠",
    "preparation.nativeTfidf": "已使用原生 TF-IDF 正規化的可及性",
    "preparation.numberOfClusters": "群集數",
    "preparation.oneBasedClosed": "從 1 起算的閉區間",
    "preparation.orientedGenomicWindows": "具方向性的基因組視窗",
    "preparation.pairedInsertionCounts": "雙端插入計數",
    "preparation.pairingDirections": "配對方向",
    "preparation.partnerMatrix": "配對物種的矩陣",
    "preparation.partnerSpeciesGeneAnnotation": "配對物種的基因註釋",
    "preparation.peakCounts": "各峰的計數",
    "preparation.poolSelectedPopulations": "合併所選族群",
    "preparation.populationAnalysis": "族群分析",
    "preparation.populationQuestion": "此來源的細胞條碼是如何選取的？",
    "preparation.predictionGenes": "請選取一或多個基因，分別進行預測。各標籤皆會標示該基因在訓練中的角色。",
    "preparation.previousReferenceField": "{field} · 此前用作參考",
    "preparation.primaryPopulations": "主要族群",
    "preparation.provideOperand": "請提供此分析的「{label}」。",
    "preparation.publishedGroups": "已發布確認的分組（群組數：{before} → {after}）。",
    "preparation.publishedGroupsAndPairs": "已發布確認的分組（群組數：{before} → {after}）及 macro-cCRE 配對。",
    "preparation.questionStale": "此問題已變更或已回答。",
    "preparation.readGroupChoice": "使用 BAM 讀序群組標記（barcode_tag=RG）",
    "preparation.referenceAnnotationField": "參考註釋欄位",
    "preparation.referenceGenome": "參考基因組",
    "preparation.referenceGroups": "請選取要評估的參考細胞分組。",
    "preparation.referenceMatrix": "參考矩陣",
    "preparation.refinedGroups": "細分後的分組",
    "preparation.regulatoryCategory": "調控類別",
    "preparation.regulatoryGroups": "調控分組",
    "preparation.representationMethod": "表徵方法",
    "preparation.resumeUnavailable": "此分析沒有可繼續的準備工作。",
    "preparation.retainedGroups": "已保留所選分組（群組數：{before}）。",
    "preparation.retainedPairs": "已保留所選分組並發布 macro-cCRE 配對。",
    "preparation.scalarQuestion": "「{label}」應使用什麼值？",
    "preparation.searchTraits": "請搜尋並新增性狀，再完成選取。",
    "preparation.secondCoordinates": "第二項輸入的座標慣例",
    "preparation.secondInputGroupingField": "第二項輸入的分組欄位",
    "preparation.secondInputPopulations": "第二項輸入的族群",
    "preparation.selectControls": "請為每個主要族群選取一個對照族群。",
    "preparation.selectModelGroups": "請選取模型的細胞分組。每個分組都會與每筆所選 DNA 紀錄一起分析。",
    "preparation.selectOneOrMoreLabel": "請選取一或多個「{label}」選項。",
    "preparation.selectTheGroupingField": "請選取分組欄位。",
    "preparation.selectedControls": "所選對照組",
    "preparation.selectedPopulations": "所選族群",
    "preparation.selectedValues": "{title}：{values}",
    "preparation.sequenceAndGroupAttributions": "序列與分組的歸因",
    "preparation.sequenceAndGroupPairs": "序列與分組配對",
    "preparation.shared": "共有",
    "preparation.shuffledControl": "原生隨機重排對照",
    "preparation.skipUmap": "略過 UMAP",
    "preparation.sourceField": "來源資料欄位",
    "preparation.species": "物種",
    "preparation.speciesSpecific": "物種特有",
    "preparation.stateBMatrix": "狀態 B 矩陣",
    "preparation.studyGeneIdentifierColumn": "研究基因識別碼欄位",
    "preparation.summedPeakSignal": "重疊峰的可及性訊號總和",
    "preparation.tissueHelp": "限定組織範圍可縮小候選細胞身分的搜尋範圍。若組織未知，可使用所有組織的標記證據。",
    "preparation.tissueQuestion": "請選擇細胞類型註釋的組織範圍。",
    "preparation.tissueScope": "組織範圍",
    "preparation.tissueUnrestricted": "組織未知／不限組織",
    "preparation.trainedSequenceModel": "已訓練的序列模型",
    "preparation.trainingGenes": "請選取要用於訓練的擾動條件。數量代表實際量測的細胞數。取消勾選基因即可將該基因受擾動的所有細胞排除於訓練之外。",
    "preparation.trainingGroups": "請選取同時用於嵌入表示與峰區可及性分析的分組。",
    "preparation.umapQuestion": "要產生 UMAP 嗎？找不到相容的 UMAP 座標。是否計算 UMAP 供視覺化使用？這將額外執行一次科學分析。",
    "preparation.unavailableControl": "提供的對照組沒有可用的序列。請選擇可用的對照族群，或明確選擇原生隨機重排對照。如要更換對照檔，請在新要求中附上替代檔案。",
    "preparation.uncalledSample": "尚未進行細胞判定的單一樣本",
    "preparation.ungrouped": "使用整份輸入，不分組",
    "preparation.uploadAnnotation": "請上傳可重複使用的 {species}（{assembly}）GTF 或 GFF 檔案。",
    "preparation.uploadArgument": "上傳 {argument}",
    "preparation.uploadChain": "請上傳可重複使用的 liftOver 鏈，將 {assembly} 對應到 {destination_assembly} 以進行轉移。",
    "preparation.uploadGeneMapping": "NCBI gene_info 或附版本的對照 TSV",
    "preparation.uploadGenome": "請上傳可重複使用的 {species}（{assembly}）參考 FASTA。",
    "preparation.uploadGo": "請為 {species} 新增可重複使用的 {format} 參考資料。",
    "preparation.uploadIndexed": "請為 {species}（{assembly}）新增已建立索引的參考資料。",
    "preparation.uploadRelationships": "請上傳附版本的 TSV，記錄 {species} 與 {partner_species} 之間的基因關係。",
    "preparation.validationMatrix": "驗證矩陣",
    "preparation.zeroBasedHalfOpen": "從 0 起算的半開區間",
    "progress.alsoRunning": "同時執行中：",
    "progress.branch": "分支：",
    "progress.childSteps": "已完成的原生子步驟：{completed_children}",
    "progress.elapsed": "經過時間：{elapsed_seconds} 秒",
    "progress.embeddingInference": "細胞嵌入擷取",
    "progress.evaluatingReference": "正在評估參考資料",
    "progress.failed": "失敗",
    "progress.figuresDelivered": "已交付圖件",
    "progress.inferenceCells": "{completed}/{total} 個細胞",
    "progress.interruptedNoAutomaticRetry": "已中斷，不會自動重試。",
    "progress.iterations": "迭代次數：{completed}/{total}",
    "progress.level": "層級 {level}",
    "progress.loadingModel": "正在載入模型",
    "progress.mostRecentNativeOperation": "最近一次原生操作：",
    "progress.nativeOperationRunning": "執行中的原生操作：",
    "progress.nativeUnitActive": "原生單元執行中",
    "progress.operationId": "操作 ID：",
    "progress.optimizerUpdates": "最佳化器更新次數：{updates}",
    "progress.pending": "待處理",
    "progress.pendingBranches": "已知待處理的分支：{pending_branches}",
    "progress.preparingData": "正在準備資料",
    "progress.preparingOptimalTransport": "正在準備最優傳輸",
    "progress.ready": "就緒",
    "progress.recordedOutcome": "已記錄的結果：",
    "progress.running": "執行中",
    "progress.runningOperation": "執行中：",
    "progress.savingCheckpoint": "正在儲存檢查點",
    "progress.savingResult": "正在儲存結果",
    "progress.skipped": "已略過",
    "progress.skippedUpdates": "略過次數：{skipped}",
    "progress.stepDetails": "執行步驟",
    "progress.stepProgress": "步驟進度",
    "progress.stepsCompleted": "已完成的步驟",
    "progress.submittingRequest": "正在送出要求…",
    "progress.succeeded": "成功",
    "progress.training": "訓練中",
    "progress.trainingFinalizing": "迭代已完成 · 正在完成訓練",
    "progress.trainingIterations": "訓練迭代次數",
    "progress.verifyingPublication": "正在驗證發布結果",
    "reasoning.high": "高",
    "reasoning.low": "低",
    "reasoning.max": "最高",
    "reasoning.medium": "中",
    "reasoning.none": "無",
    "reasoning.xhigh": "極高",
    "recent.byId": "依 ID 開啟",
    "recent.clear": "清除最近紀錄",
    "recent.clearHelp": "清除此瀏覽器的清單。您仍可透過 ID 開啟目前的對話和已儲存的分析。",
    "recent.hint": "輸入已知的工作階段 ID",
    "recent.noRecentConversations": "沒有最近的對話",
    "results.acceptedAndEffective": "已接納且已生效",
    "results.acceptedArgument": "已接納的引數",
    "results.acceptedArtifact": "已接納的產物",
    "results.additionalFiles": "其他檔案",
    "results.annotationHierarchy": "註釋階層",
    "results.branchCoverage": "已記錄的分支摘要。略過的分支不代表不存在。完整結果仍可在下載區取得。",
    "results.cellTypeComposition": "細胞類型組成",
    "results.cells": "細胞",
    "results.createdRevision": "檢視已建立結果的版本 {revision}",
    "results.current": "目前",
    "results.download": "下載",
    "results.earlierResult": "先前的結果",
    "results.empty": "已接納的結果會顯示在這裡。請在對話中提出問題或附加資料以開始。",
    "results.emptyPicker": "尚無結果",
    "results.executionDuration": "執行時間",
    "results.executionStepsForThisRevision": "此版本的執行步驟",
    "results.explicitValue": "明確指定的值",
    "results.features": "特徵",
    "results.fileAnalysis": "精簡分析結果",
    "results.fileAnnotated": "已註釋的資料",
    "results.fileData": "科學資料與表格",
    "results.fileIntegrated": "含分析結果的原始測量資料",
    "results.fileStatistics": "統計結果",
    "results.inspectField": "選取已接納的欄位，即可檢視確切值與來源。",
    "results.inventoryOnly": "僅列清單",
    "results.item": "結果",
    "results.levelsReached": "已達層級",
    "results.loadingResults": "正在載入結果…",
    "results.markerActivityDotPlot": "標記活性點圖",
    "results.markerActivityHeatmap": "標記活性熱圖",
    "results.missingEvidence": "這些輸出名稱沒有可用的已接納證據。",
    "results.missingSummary": "無法取得已接納的摘要。仍可存取歷史輸出的詳細資料。",
    "results.nBranches": "分支數",
    "results.noAcceptedSummaryIsAvailable": "沒有可用的已接納摘要。",
    "results.noDownloads": "此結果沒有可下載的檔案。",
    "results.noParametersRecordedForThisStep": "此步驟未記錄參數。",
    "results.operations": "操作",
    "results.parentMethods": "先前的操作保留在各自的結果中",
    "results.peaks": "峰區",
    "results.previewUnavailable": "預覽無法使用",
    "results.qcInputBarcodes": "品管輸入條碼",
    "results.qcMeasurements": "品管量測值",
    "results.qcRetainedBarcodes": "品管後保留的條碼",
    "results.qualifications": "證據範圍與技術限制",
    "results.recentResult": "最近的結果",
    "results.recordedEffectiveValue": "已記錄的生效值",
    "results.recordedInvocation": "已記錄的呼叫",
    "results.recordedNativeDefault": "已記錄的原生預設值",
    "results.requestedRetryIfNeeded": "已要求；必要時可重試",
    "results.resultIdentity": "結果識別資訊",
    "results.resultOutsideAvailableHistory": "結果超出可用的歷程範圍",
    "results.retainedFittedValue": "保留的擬合值",
    "results.reusedActivity": "已接納的基因活性顯示在沿用的 UMAP 座標上，未重新擬合或額外正規化。由可及性推得的活性並非 RNA 表現量，也不能作為獨立驗證。",
    "results.sameResult": "相同結果",
    "results.seeAcceptedFieldsInDetails": "證據報告列出可用的已接納欄位。",
    "results.selectedByAgent": "由 Agent 選取",
    "results.selectedByAsw": "由 ASW 選取",
    "results.sharedCount": "已為 {count} 項接納的輸出記錄來源：{sources}。僅憑數量相同無法證明使用相同細胞。",
    "results.sourceRuns": "來源執行",
    "results.structuredAcceptedRecords": "已接納的結構化紀錄",
    "results.summary": "摘要",
    "results.summaryBounded": "此檢視省略了摘要。證據報告列出可用的已接納欄位。",
    "results.terminalPopulations": "末端族群",
    "results.theRegisteredInput": "已登錄的輸入",
    "results.title": "結果",
    "results.umapCategoricalField": "UMAP · 類別欄位",
    "results.umapCellTypeAnnotation": "UMAP · 細胞類型註釋",
    "results.umapClusters": "UMAP · 群集",
    "results.umapCoordinates": "UMAP 座標",
    "results.umapMarkerActivity": "UMAP · 標記活性",
    "results.viewRevision": "檢視版本 {revision}",
    "selection.acceptAgentProposal": "接受 Agent 的提案",
    "selection.add": "新增",
    "selection.addOrMove": "新增或移動",
    "selection.agentProposal": "Agent 的提案",
    "selection.agentRationale": "Agent 的理由",
    "selection.associations": "關聯",
    "selection.category": "類別",
    "selection.centroidCosine": "群中心餘弦相似度",
    "selection.chooseACluster": "選擇群集",
    "selection.chooseAClusterToAddOrMove": "選擇要新增或移動的群集",
    "selection.chooseValue": "選擇值",
    "selection.citedObservations": "引用的觀測結果",
    "selection.confirmEditedGrouping": "確認修改後的分組",
    "selection.downloadReviewedEvidence": "下載已審查的證據",
    "selection.exact": "完全相符",
    "selection.finalGroupName": "最終群組名稱",
    "selection.finish": "完成",
    "selection.giveEachGroupADistinctNameAndAt": "請為每個群組指定不同的名稱，並至少加入一個群集。",
    "selection.group": "群組",
    "selection.groups": "群組",
    "selection.includeDescendants": "包含下層項目",
    "selection.independentClusters": "獨立群集",
    "selection.keepCurrentGrouping": "保留目前分組",
    "selection.loadMore": "載入更多",
    "selection.mappedLoci": "已對應的基因座",
    "selection.newGroup": "新增群組",
    "selection.noMatchingTraits": "沒有相符的性狀",
    "selection.none": "無",
    "selection.normalizedGraphWeight": "正規化圖權重",
    "selection.originalAgentRationale": "Agent 原先提出的理由",
    "selection.removeCluster": "移除群集",
    "selection.removeGroup": "移除群組",
    "selection.researcherEditedMembership": "研究者修改後的群組成員",
    "selection.researcherEdits": "研究者的修改",
    "selection.restoreAgentProposal": "還原 Agent 的提案",
    "selection.search": "搜尋",
    "selection.searchTraits": "搜尋性狀",
    "selection.species": "物種",
    "selection.studies": "研究",
    "selection.umapCentroidDistance": "UMAP 群中心距離",
    "sequence.alignedAttribution": "對齊的歸因",
    "sequence.alignedGroups": "對齊的群組",
    "sequence.alignedSequenceSegment": "對齊的序列區段",
    "sequence.attribution": "歸因",
    "sequence.attributionAndCandidateWindows": "歸因與候選視窗",
    "sequence.candidateOverview": "候選項目總覽",
    "sequence.candidateWindow": "候選視窗",
    "sequence.cellGroup": "細胞分組",
    "sequence.dnaRecord": "DNA 紀錄",
    "sequence.downloadNativeAlignment": "下載原生比對結果",
    "sequence.downloadPng": "下載 PNG",
    "sequence.eValue": "E 值",
    "sequence.individualScale": "使用個別縱軸刻度。數值保留記錄的正負號與大小。",
    "sequence.loadingAcceptedSequenceResults": "正在載入已接納的序列結果…",
    "sequence.missingDetail": "無法取得已接納的序列詳細資料。",
    "sequence.motifMatches": "序列基序匹配",
    "sequence.nativeReportOrder": "原生報告順序",
    "sequence.nativeTomtomAlignment": "Tomtom 原生比對",
    "sequence.negative": "負向",
    "sequence.next": "下一項",
    "sequence.nextCandidates": "下一批候選項目",
    "sequence.nextOverview": "下一個總覽",
    "sequence.noMatches": "此候選項目沒有符合已記錄回報規則的匹配結果。",
    "sequence.noPeaks": "此分布概況未發布具資訊價值的候選峰區。",
    "sequence.optimalOffset": "最佳位移",
    "sequence.overlap": "重疊",
    "sequence.pValue": "P 值",
    "sequence.positive": "正向",
    "sequence.previous": "上一項",
    "sequence.previousCandidates": "上一批候選項目",
    "sequence.previousOverview": "上一個總覽",
    "sequence.qValue": "Q 值",
    "sequence.rebuildView": "重建檢視",
    "sequence.regulatorySequenceResults": "調控序列結果",
    "sequence.reportedMatches": "已回報的匹配結果",
    "sequence.reportingRule": "回報規則",
    "sequence.rowsReportMotifSimilarityPEAndQ": "各列顯示序列基序的相似性。P、E 和 Q 值描述該匹配的統計支持程度。結合與調控活性仍需實驗證據。",
    "sequence.sharedScale": "各群組共用縱軸刻度及已對齊的序列軸。選取單一群組即可檢視個別刻度。",
    "sequence.tfAndAccession": "轉錄因子與登錄號",
    "sequence.thisSavedFigureIsUnavailable": "無法取得此已儲存的圖表。",
    "sequence.tomtomOrientation": "Tomtom 方向",
    "sequence.window": "視窗",
    "status.analysisCompleted": "分析完成",
    "status.analysisCompletedHistoricalResult": "分析完成 · 歷史結果",
    "status.analysisFailed": "分析失敗",
    "status.analysisInProgress": "分析中",
    "status.answerAvailable": "已有回答",
    "status.answerUnavailable": "無法取得回答",
    "status.cancelled": "已取消",
    "status.interrupted": "已中斷",
    "status.planPrepared": "計畫已備妥",
    "status.planning": "正在規劃",
    "status.preparingResponse": "正在準備回應…",
    "status.preparingResults": "分析已完成。正在準備結果與說明。",
    "status.readyForExecution": "已可執行",
    "status.requestFailedBeforeAnalysisStarted": "分析開始前要求即告失敗",
    "status.requestReceived": "已收到要求",
    "status.resultUnavailable": "無法取得結果",
    "status.revisionSelected": "已選取版本",
    "status.savedProgressRequiresRecovery": "需要還原已儲存的進度",
    "status.unavailable": "無法使用",
    "summary.field.adjustedRandIndex": "ARI",
    "summary.field.ampSkippedUpdates": "AMP 略過次數",
    "summary.field.assignmentRate": "分配率",
    "summary.field.averageMethod": "指標平均方式",
    "summary.field.cellOrderPreserved": "細胞順序一致",
    "summary.field.checkpointOptimizerUpdates": "檢查點訓練成功更新次數",
    "summary.field.classifierAmpSkippedUpdates": "分類器 AMP 略過次數",
    "summary.field.classifierOptimizerUpdates": "分類器成功更新次數",
    "summary.field.completeness": "完整性",
    "summary.field.density": "密度",
    "summary.field.embeddingDim": "嵌入維度",
    "summary.field.executedIterations": "訓練迭代次數",
    "summary.field.homogeneity": "同質性",
    "summary.field.mappedFraction": "映射比例",
    "summary.field.measurement": "科學測量",
    "summary.field.metricBackend": "指標運算後端",
    "summary.field.modelState": "模型訓練狀態",
    "summary.field.nConditions": "條件數",
    "summary.field.nEvaluatedCells": "參與評估的細胞數",
    "summary.field.nFeatures": "特徵數",
    "summary.field.nGroups": "分組數",
    "summary.field.nLists": "提交的清單數",
    "summary.field.nNeighbors": "近鄰數",
    "summary.field.nPeaks": "峰數",
    "summary.field.nPredictedClusters": "預測群集數",
    "summary.field.nReferenceCategories": "參考類別數",
    "summary.field.nReferenceClasses": "參考類別數",
    "summary.field.nReported": "報告的記錄數",
    "summary.field.nSequences": "序列數",
    "summary.field.nTests": "請求的檢定數",
    "summary.field.nValidTests": "有效檢定數",
    "summary.field.nnz": "非零項數",
    "summary.field.normalizedMutualInformation": "NMI",
    "summary.field.optimizerUpdates": "成功更新次數",
    "summary.field.preparation": "模型輸入準備",
    "summary.field.referenceCategoryCount": "觀察到的參考類別數",
    "summary.field.requestedIterations": "要求的訓練迭代次數",
    "summary.field.species": "物種",
    "summary.field.targetMatched": "達到目標",
    "summary.field.vMeasure": "V-measure",
    "summary.value.averageMethod.arithmetic": "算術平均",
    "summary.value.modelState.fineTuned": "已微調",
    "summary.value.modelState.initialized": "已初始化",
    "summary.value.modelState.posttrained": "已後訓練",
    "summary.value.modelState.pretrained": "已預訓練",
    "summary.value.preparation.fragmentOverlapCounts": "片段重疊計數",
    "summary.value.preparation.orderedCcreMatrix": "已排序的 cCRE 矩陣",
    "summary.value.preparation.reorderedCcreMatrix": "重新排序的 cCRE 矩陣",
    "task.analysis": "科學分析",
    "task.analyzeGoEnrichment": "Gene Ontology 富集",
    "task.analyzeGwasEnrichment": "GWAS 關聯位點富集",
    "task.analyzeMotifEnrichment": "基序探索與富集",
    "task.analyzeTfTargetEnrichment": "轉錄因子標靶富集",
    "task.buildReplicatePseudobulk": "考量重複樣本的偽批量分析",
    "task.buildScatacCellByFeatures": "調控特徵矩陣",
    "task.callScatacPeaks": "可及性峰",
    "task.clustering": "分群",
    "task.clusteringUmap": "分群與 UMAP",
    "task.computeScatacQc": "scATAC 品質控制",
    "task.differentialAccessibility": "差異可及性",
    "task.evaluateCellClustering": "分群評估",
    "task.evaluateCellPredictions": "細胞預測評估",
    "task.extractCellEmbeddings": "細胞嵌入",
    "task.fineTuneFoundationModel": "模型訓練",
    "task.imputeAccessibility": "可及性插補",
    "task.inspectScatac": "資料集檢查",
    "task.inspectScatacFragments": "片段檢查",
    "task.nativeFunction": "{package} 函式",
    "task.predictCellTypes": "細胞類型預測",
    "task.prepareScatacFragments": "片段製備",
    "task.transferCellLabels": "細胞標籤轉移",
    "toolbar.automatic": "自動",
    "toolbar.dark": "切換為深色外觀",
    "toolbar.language": "語言",
    "toolbar.light": "切換為淺色外觀",
    "toolbar.mode": "Agent 模式",
    "toolbar.model": "對話模型",
    "toolbar.new": "新增對話",
    "toolbar.reasoning": "推理強度",
    "toolbar.recent": "最近使用",
    "workspace.aUsefulLabelForThisLibrary": "方便辨識此文庫的標籤",
    "workspace.acceptedFieldDetails": "已接納的欄位（詳細資料）",
    "workspace.addAnotherInput": "新增其他輸入",
    "workspace.advancedFileRegistration": "進階檔案登錄",
    "workspace.askAgent": "詢問 Agent",
    "workspace.attachFiles": "附加檔案",
    "workspace.bamDefaultSuffix": "（BAM 預設值）",
    "workspace.browseAResult": "瀏覽結果",
    "workspace.cancelTurn": "取消回合",
    "workspace.close": "關閉",
    "workspace.configuredResources": "已設定的資源",
    "workspace.conversationAndMessageComposer": "對話與訊息編輯區",
    "workspace.conversationMessages": "對話訊息",
    "workspace.createASessionOrReopenOneToBegin": "請建立或重新開啟工作階段以開始。",
    "workspace.default": "（預設）",
    "workspace.detailSection": "詳細資料區段",
    "workspace.detailedEvidence": "詳細證據",
    "workspace.eG001": "例如 001",
    "workspace.enterForANewLineCtrlEnterTo": "按 Enter 換行 · 按 Ctrl／⌘ + Enter 傳送",
    "workspace.exactCategoricalField": "確切的類別欄位",
    "workspace.exactSubjectId": "確切的對象 ID",
    "workspace.fileTransferProgress": "檔案傳輸進度",
    "workspace.forAContingencyTable": "用於列聯表",
    "workspace.fragmentDefaultSuffix": "（片段預設值）",
    "workspace.inputsAndDeclarations": "輸入與宣告",
    "workspace.loadEarlierMessages": "載入較早的訊息",
    "workspace.loadingFigure": "正在載入圖表…",
    "workspace.loadingModelChoices": "正在載入模型選項…",
    "workspace.maximumRecords": "紀錄筆數上限",
    "workspace.messageAttachments": "訊息附件",
    "workspace.methodsParameters": "方法與參數",
    "workspace.oneExplicitlyDeclaredLibrary": "一個明確宣告的文庫",
    "workspace.recentConversationsThisBrowser": "最近的對話 · 此瀏覽器",
    "workspace.recordOffset": "紀錄起始偏移量",
    "workspace.registeredInput": "已登錄的輸入",
    "workspace.reopen": "重新開啟",
    "workspace.resizePanes": "調整工作區面板寬度",
    "workspace.retrySameSubmission": "重試同一筆送出作業",
    "workspace.reusableReferences": "可重複使用的參考資料",
    "workspace.secondAcceptedResult": "第二個已接納的結果",
    "workspace.secondCategoricalField": "第二個類別欄位",
    "workspace.selectAcceptedInputs": "請選取此要求所需的已接納結果，再說明您的工作內容。",
    "workspace.selectedInputOrder": "所選輸入的順序",
    "workspace.showSupportedDetail": "顯示支援的詳細資料",
    "workspace.stepProvenance": "步驟來源",
    "workspace.subjectWhenRequired": "對象（如需要）",
    "workspace.supportedDetailedEvidence": "支援的詳細證據",
    "workspace.title": "Agent — 研究工作區",
    "workspace.useAcceptedResultsAsInputs": "使用已接納的結果作為輸入",
    "workspace.useRegisteredInputs": "使用已登錄的輸入",
    "workspace.workspaceView": "工作區檢視",
    "workspace.writeARequest": "撰寫要求"
  }
};
const PUBLIC_ERROR_IDS = {"MULTI_INPUT_ROLE_INVALID": ["error.multiInputRoleInvalid"], "MULTI_INPUT_SOURCE_MISMATCH": ["error.multiInputSourceMismatch"], "LOCAL_RESOURCE_UNAVAILABLE": ["error.localResourceUnavailable"], "LOCAL_RESOURCE_ACCESS_INVALID": ["error.localResourceAccessInvalid"], "LOCAL_RESOURCE_INTEGRITY_INVALID": ["error.localResourceIntegrityInvalid"], "LOCAL_RESOURCE_TYPE_UNSUPPORTED": ["error.localResourceTypeUnsupported"], "LOCAL_RESOURCE_RECORD_INVALID": ["error.localResourceRecordInvalid"], "LOCAL_RESOURCE_CONFLICT": ["error.localResourceConflict"], "LOCAL_RESOURCE_BINDING_INVALID": ["error.localResourceBindingInvalid"], "LOCAL_RESOURCE_CONSUMPTION_MISMATCH": ["error.localResourceConsumptionMismatch"], "LOCAL_RESOURCE_OPERATION_UNSUPPORTED": ["error.localResourceOperationUnsupported"], "LOCAL_RESOURCE_DECLARATION_REQUIRED": ["error.localResourceDeclarationRequired"], "LOCAL_RESOURCE_DISCOVERY_LIMIT": ["error.localResourceDiscoveryLimit"], "FRAGMENTS_SOURCE_REQUIRED": ["error.fragmentsSourceRequired"], "FRAGMENTS_RESOURCE_REQUIRED": ["error.fragmentsResourceRequired"], "FRAGMENTS_RESOURCE_AMBIGUOUS": ["error.fragmentsResourceAmbiguous"], "FRAGMENTS_REFERENCE_REQUIRED": ["error.fragmentsReferenceRequired"], "FRAGMENTS_PROFILE_REQUIRED": ["error.fragmentsProfileRequired"], "FRAGMENTS_NAMESPACE_REQUIRED": ["error.fragmentsNamespaceRequired"], "FRAGMENTS_SOURCE_MISMATCH": ["error.fragmentsSourceMismatch"], "BAM_SOURCE_REQUIRED": ["error.bamSourceRequired"], "BAM_RESOURCE_AMBIGUOUS": ["error.bamResourceAmbiguous"], "BAM_LIBRARY_CONTEXT_REQUIRED": ["error.bamLibraryContextRequired"], "BAM_REFERENCE_REQUIRED": ["error.bamReferenceRequired"], "BAM_PROFILE_REQUIRED": ["error.bamProfileRequired"], "BAM_SOURCE_MISMATCH": ["error.bamSourceMismatch"], "FASTQ_SOURCE_REQUIRED": ["error.fastqSourceRequired"], "FASTQ_COLLECTION_REQUIRED": ["error.fastqCollectionRequired"], "FASTQ_COLLECTION_INVALID": ["error.fastqCollectionInvalid"], "FASTQ_COLLECTION_INCOMPLETE": ["error.fastqCollectionIncomplete"], "FASTQ_RESOURCE_AMBIGUOUS": ["error.fastqResourceAmbiguous"], "FASTQ_LIBRARY_CONTEXT_REQUIRED": ["error.fastqLibraryContextRequired"], "FASTQ_REFERENCE_REQUIRED": ["error.fastqReferenceRequired"], "FASTQ_SOURCE_MISMATCH": ["error.fastqSourceMismatch"], "H5AD_SPECIES_REQUIRED": ["error.h5adSpeciesRequired"], "H5AD_SOURCE_MISMATCH": ["error.h5adSourceMismatch"], "EPIZOO_RESOURCE_REQUIRED": ["error.epizooResourceRequired"], "EPIZOO_RESOURCE_CONSUMPTION_MISMATCH": ["error.epizooResourceConsumptionMismatch"], "MATRIX_DOWNLOAD_UNAVAILABLE": ["error.matrixUnavailable"], "MATRIX_DOWNLOAD_LIMIT": ["error.matrixLimit"], "MATRIX_DOWNLOAD_BUSY": ["error.downloadBusy"], "SCIENTIFIC_DOWNLOAD_UNAVAILABLE": ["error.fileUnavailable"], "SCIENTIFIC_DOWNLOAD_LIMIT": ["error.fileLimit"], "MODEL_DOWNLOAD_LIMIT": ["error.modelLimit"], "SCIENTIFIC_DOWNLOAD_BUSY": ["error.downloadBusy"], "UPLOAD_REQUEST_INVALID": ["error.uploadRequestInvalid"], "UPLOAD_TOO_LARGE": ["error.uploadTooLarge"], "UPLOAD_INTERRUPTED": ["error.uploadInterrupted"], "UPLOAD_CONFLICT": ["error.uploadConflict"], "UPLOAD_BUSY": ["error.uploadBusy"], "UPLOAD_STORAGE_INVALID": ["error.uploadStorageInvalid"], "UPLOAD_STORAGE_EXHAUSTED": ["error.uploadStorageExhausted"], "UPLOAD_STORAGE_LIMIT": ["error.uploadStorageLimit"], "INTERACTIVE_INPUT_INVALID": ["error.invalidInput"], "INTERACTIVE_SESSION_INVALID": ["error.invalidSession"], "INTERACTIVE_SESSION_NOT_FOUND": ["error.missingSession"], "INTERACTIVE_GENERATION_CONFLICT": ["error.changedSession"], "INTERACTIVE_TURN_CONFLICT": ["error.turnConflict"], "INTERACTIVE_REFERENCE_INVALID": ["error.missingReference", "error.savedEvidence"], "INTERACTIVE_MODEL_UNAVAILABLE": ["error.modelUnavailable"], "INTERACTIVE_OPERATION_ACTIVE": ["error.processing"], "INTERACTIVE_PROCESSING_INTERRUPTED": ["error.processingInterrupted"], "INTERACTIVE_APPLICATION_FAILED": ["error.applicationFailed", "error.requestFailed"], "INTERACTIVE_PRESENTATION_UNAVAILABLE": ["error.missingPresentation"], "INTERACTIVE_ARTIFACT_UNAVAILABLE": ["error.missingArtifact"], "INTERACTIVE_SCIENTIFIC_ARTIFACT_UNAVAILABLE": ["error.missingScientificFile"], "PREPARATION_QUESTION_STALE": ["preparation.questionStale"], "PREPARATION_INTERRUPTED": ["preparation.interrupted"], "PREPARATION_RESUME_UNAVAILABLE": ["preparation.resumeUnavailable"], "PREPARATION_CONTEXT_CHANGED": ["preparation.contextChanged"], "RESPONSE_UNAVAILABLE": ["error.unreadable"], "CONNECTION_UNAVAILABLE": ["error.unreachable"], "WEB_WORKERS_BUSY": ["error.workersBusy"], "WEB_REQUEST_INVALID": ["error.invalidHttp", "error.sendJson", "error.requestSize", "error.httpOperation"], "INTERACTIVE_INTENT_BINDING_INVALID": ["error.intentBinding"], "WEB_ORIGIN_INVALID": ["error.sameOrigin"], "WEB_UPLOAD_UNAVAILABLE": ["error.attachmentsDisabled"], "WEB_UPLOAD_REQUEST_INVALID": ["error.uploadRequest", "error.binaryStream", "error.incompleteIndex"], "INVALID_ARGUMENT": ["error.scientificArgumentsInvalid"], "RUN_CANCELLED": ["error.runCancelled"], "EXECUTION_CANCELLED": ["error.stepCancelled"], "NATIVE_SCIENTIFIC_RUNTIME_UNAVAILABLE": ["error.nativeScientificRuntime"], "NATIVE_EXECUTION_UNAVAILABLE": ["error.nativeExecutionUnavailable"], "NATIVE_EXECUTION_BUSY": ["error.nativeExecutionBusy"], "NATIVE_EXECUTION_FAILED": ["error.nativeExecutionFailed"], "NATIVE_EXECUTION_TIMEOUT": ["error.nativeExecutionTimeout"], "NATIVE_MEMORY_EXHAUSTED": ["error.nativeMemoryExhausted"], "PLANNING_INTERRUPTED_BEFORE_PLAN_AVAILABLE": ["error.planningInterrupted"], "REFERENCE_ARTIFACT_UNAVAILABLE": ["error.referenceQualification"], "REFERENCE_BED_INVALID": ["error.referenceQualification"], "REFERENCE_CONTRACT_INVALID": ["error.referenceQualification"], "REFERENCE_DIGEST_MISMATCH": ["error.referenceQualification"], "REFERENCE_EXPECTATION_MISMATCH": ["error.referenceQualification"], "REFERENCE_FAI_INVALID": ["error.referenceQualification"], "REFERENCE_JSON_INVALID": ["error.referenceQualification"], "REFERENCE_OUTPUT_CONFLICT": ["error.referenceQualification"], "REFERENCE_PUBLICATION_FAILED": ["error.referenceQualification"], "REFERENCE_SOURCE_CHANGED": ["error.referenceQualification"], "REFERENCE_SOURCE_INVALID": ["error.referenceQualification"], "REFERENCE_SOURCE_UNAVAILABLE": ["error.referenceQualification"]};
const UI_ALIASES = {"zh-CN": "zh(?:-Hans(?:-[a-z]{2}|-[0-9]{3})?|-CN|-SG)?", "zh-TW": "zh(?:-Hant(?:-[a-z]{2}|-[0-9]{3})?|-TW|-HK|-MO)"};
const UI_LOCALE_TAG = new RegExp("^([a-z]{2,8}(?:-[a-z]{4})?(?:-[a-z]{2}|-[0-9]{3})?)((?:-(?:[a-z0-9]{5,8}|[0-9][a-z0-9]{3}))*)((?:-[0-9a-wy-z](?:-[a-z0-9]{2,8})+)*)(?:-x(?:-[a-z0-9]{1,8})+)?$", "i");
const UI_RULES = {"de": {"terms": [["^Accepted\\ artifact$", "Akzeptiertes Artefakt"], ["^Accepted\\ result$", "Akzeptiertes Ergebnis"], ["^Analysis\\ requirements$", "Analysevoraussetzungen"], ["^Automatic$", "Automatisch"], ["^Clarification\\ needed$", "Rückfrage"], ["^Conversation$", "Gespräch"], ["^Downloads$", "Downloads"], ["^Explicit\\ null$", "Explizites null"], ["^Figures$", "Abbildungen"], ["^Function$", "Funktion"], ["^GO\\ annotation$", "GO-Annotation"], ["^GO\\ ontology$", "GO-Ontologie"], ["^Gene\\ Activity\\ function$", "Gene-Activity-Funktion"], ["^Gene\\ Activity\\ use_x$", "Gene Activity: use_x"], ["^Guidance\\ scope$", "Geltungsbereich der Vorschläge"], ["^Language$", "Sprache"], ["^Marker\\ activity\\ heatmap$", "Heatmap der Markeraktivität"], ["^Omitted$", "Ausgelassen"], ["^Parameters$", "Parameter"], ["^Registered\\ inputs$", "Registrierte Eingaben"], ["^Revision$", "Revision"], ["^Run$", "Ausführung"], ["^Saved\\ outputs$", "Gespeicherte Ausgaben"], ["^Session$", "Sitzung"], ["^Show\\ evidence$", "Belege anzeigen"], ["^Supplied$", "Angegeben"], ["^Technical\\ report$", "Technischer Bericht"], ["^Turn$", "Gesprächsschritt"], ["^Turn\\ details$", "Details zum Gesprächsschritt"]], "protected": "(?<![A-Za-z0-9_])(?:PNG|ID|NCBI|FASTA|FASTQ|BAM|H5AD|TSV|CSV|GO|MACS3|GTF|GFF|TBI|OBO|DNA|RNA|UMAP|Tomtom|R1|R2|R3|I1|I2|cCRE|cell_type_final|annotation_status|use_x|log1p|sha256|SHA\\-256|DNABERT2|GOEnrichmentStudyNS|NumPy|DataFrame|AnnData|SEAM|DataLoader|EpiZoo|cell_id|gene2go|gzip|null|Agent|EpiAgent|AI\\ Research|Native\\ Functions|Ctrl|liftOver|EpiAgent_MSE|EpiZooDI|upload_max_bytes|barcode_tag|gene_info|namespaces|propagate_counts|alpha)(?![A-Za-z0-9_])"}, "es": {"terms": [["^Accepted\\ result$", "Resultado aceptado"], ["^Analysis\\ requirements$", "Requisitos del análisis"], ["^Automatic$", "Automático"], ["^Clarification\\ needed$", "Se necesita una aclaración"], ["^Conversation$", "Conversación"], ["^Downloads$", "Descargas"], ["^Explicit\\ null$", "null explícito"], ["^Figures$", "Figuras"], ["^Function$", "Función"], ["^GO\\ ontology$", "Ontología GO"], ["^Guidance\\ scope$", "Ámbito de las sugerencias"], ["^Language$", "Idioma"], ["^Methods\\ \\&\\ parameters$", "Métodos y parámetros"], ["^Omitted$", "Omitido"], ["^Registered\\ inputs$", "Entradas registradas"], ["^Revision$", "Revisión"], ["^Run$", "Ejecución"], ["^Saved\\ outputs$", "Salidas guardadas"], ["^Session$", "Sesión"], ["^Turn$", "Turno"], ["^UMAP\\ coordinates$", "Coordenadas UMAP"]], "protected": "(?<![A-Za-z0-9_])(?:PNG|ID|NCBI|FASTA|FASTQ|BAM|H5AD|TSV|CSV|GO|MACS3|GTF|GFF|TBI|OBO|DNA|RNA|UMAP|Tomtom|R1|R2|R3|I1|I2|cCRE|cell_type_final|annotation_status|use_x|log1p|sha256|SHA\\-256|DNABERT2|GOEnrichmentStudyNS|NumPy|DataFrame|AnnData|SEAM|DataLoader|EpiZoo|cell_id|gene2go|gzip|null|Agent|EpiAgent|AI\\ Research|Native\\ Functions|Ctrl|FAI|liftOver|RG|EpiAgent_MSE|EpiZooDI|upload_max_bytes|propagate_counts|namespaces|alpha|gene_info|barcode_tag|hg38|mm10|scATAC\\-seq|ASW|Louvain|JSON)(?![A-Za-z0-9_])"}, "fr": {"terms": [["^Accepted\\ artifact$", "Artefact accepté"], ["^Accepted\\ result$", "Résultat accepté"], ["^Analysis\\ requirements$", "Prérequis de l’analyse"], ["^Automatic$", "Automatique"], ["^Clarification\\ needed$", "Précision nécessaire"], ["^Conversation$", "Conversation"], ["^Downloads$", "Téléchargements"], ["^Explicit\\ null$", "Valeur null explicite"], ["^Figures$", "Figures"], ["^Function$", "Fonction"], ["^GO\\ annotation$", "Annotation GO"], ["^GO\\ ontology$", "Ontologie GO"], ["^Gene\\ Activity\\ function$", "Fonction Gene Activity"], ["^Gene\\ Activity\\ use_x$", "Option use_x de Gene Activity"], ["^Guidance\\ scope$", "Portée des suggestions"], ["^Language$", "Langue"], ["^Marker\\ activity\\ heatmap$", "Carte thermique de l’activité des marqueurs"], ["^Omitted$", "Omis"], ["^Parameters$", "Paramètres"], ["^Registered\\ inputs$", "Entrées enregistrées"], ["^Revision$", "Révision"], ["^Run$", "Exécution"], ["^Saved\\ outputs$", "Sorties enregistrées"], ["^Session$", "Session"], ["^Show\\ evidence$", "Afficher les éléments probants"], ["^Supplied$", "Fourni"], ["^Technical\\ report$", "Rapport technique"], ["^Turn$", "Tour de conversation"], ["^Turn\\ details$", "Détails du tour de conversation"]], "protected": "(?<![A-Za-z0-9_])(?:PNG|ID|NCBI|FASTA|FASTQ|BAM|H5AD|TSV|CSV|GO|MACS3|GTF|GFF|TBI|OBO|DNA|RNA|UMAP|Tomtom|R1|R2|R3|I1|I2|cCRE|cell_type_final|annotation_status|use_x|log1p|sha256|SHA\\-256|DNABERT2|GOEnrichmentStudyNS|NumPy|DataFrame|AnnData|SEAM|DataLoader|EpiZoo|cell_id|gene2go|gzip|null|Agent|EpiAgent|AI\\ Research|Native\\ Functions|Ctrl|liftOver|EpiAgent_MSE|EpiZooDI|upload_max_bytes|barcode_tag|gene_info|namespaces|propagate_counts|alpha)(?![A-Za-z0-9_])"}, "ja": {"terms": [["^Conversation$", "会話"], ["^Turn$", "ターン"], ["^Revision$", "リビジョン"], ["^Session$", "セッション"], ["^Run$", "実行"], ["^Guidance scope$", "提案の範囲"], ["^Function$", "関数"], ["^Saved outputs$", "保存された出力"], ["^Accepted result$", "受理された結果"], ["^Registered inputs?$", "登録済みの入力"], ["^Supplied\\b", "指定済み"], ["^Omitted$", "省略"], ["explicit null", "明示的な null"], ["^Parameters$", "パラメーター"], ["^Figures$", "図"], ["^Downloads$", "ダウンロード"], ["^Analysis requirements$", "解析の要件"], ["^Clarification needed$", "追加の確認が必要です"], ["^Reference genome$", "参照ゲノム"], ["^Scientific Results$", "科学的結果"], ["^Native Functions$", "Native Functions"], ["^AI Research$", "AI Research"]], "protected": "(?<![A-Za-z0-9_])(?:PNG|ID|NCBI|FASTA|FASTQ|BAM|H5AD|TSV|CSV|GO|MACS3|GTF|GFF|TBI|OBO|DNA|RNA|UMAP|Tomtom|R1|R2|R3|I1|I2|cCRE|cell_type_final|annotation_status|use_x|log1p|sha256|SHA\\-256|DNABERT2|GOEnrichmentStudyNS|NumPy|DataFrame|AnnData|SEAM|DataLoader|EpiZoo|cell_id|gene2go|gzip|null|Agent|EpiAgent|AI\\ Research|Native\\ Functions|Ctrl|Leiden|TF\\-IDF|Gene\\ Ontology|barcode_tag|gene_info|upload_max_bytes|EpiAgent_MSE|EpiZooDI|propagate_counts)(?![A-Za-z0-9_])"}, "ko": {"terms": [["^Conversation$", "대화"], ["^Turn$", "턴"], ["^Revision$", "리비전"], ["^Session$", "세션"], ["^Run$", "실행"], ["^Guidance scope$", "제안 범위"], ["^Function$", "함수"], ["^Saved outputs$", "저장된 출력"], ["^Accepted result$", "승인된 결과"], ["^Registered inputs?$", "등록된 입력"], ["^Supplied\\b", "지정됨"], ["^Omitted$", "생략됨"], ["explicit null", "명시적 null"], ["^Parameters$", "매개변수"], ["^Figures$", "그림"], ["^Downloads$", "다운로드"], ["^Analysis requirements$", "분석 요건"], ["^Clarification needed$", "추가 확인 필요"], ["^Reference genome$", "참조 유전체"], ["^Scientific Results$", "과학적 결과"], ["^Native Functions$", "Native Functions"], ["^AI Research$", "AI Research"]], "protected": "(?<![A-Za-z0-9_])(?:PNG|ID|NCBI|FASTA|FASTQ|BAM|H5AD|TSV|CSV|GO|MACS3|GTF|GFF|TBI|OBO|DNA|RNA|UMAP|Tomtom|R1|R2|R3|I1|I2|cCRE|cell_type_final|annotation_status|use_x|log1p|sha256|SHA\\-256|DNABERT2|GOEnrichmentStudyNS|NumPy|DataFrame|AnnData|SEAM|DataLoader|EpiZoo|cell_id|gene2go|gzip|null|Agent|EpiAgent|AI\\ Research|Native\\ Functions|Ctrl|Leiden|TF\\-IDF|Gene\\ Ontology|barcode_tag|gene_info|upload_max_bytes|EpiAgent_MSE|EpiZooDI|propagate_counts)(?![A-Za-z0-9_])"}, "zh-CN": {"terms": [["\\bsessions?\\b", "会话"], ["\\brevision\\b", "版本"], ["\\bregistered inputs?\\b", "已登记"], ["\\baccepted results?\\b", "已验收"], ["^Guidance scope$", "建议"], ["^Supplied\\b", "已提供"], ["^Omitted$", "未提供"], ["\\bexplicit null\\b", "显式 null"], ["\\bempty string\\b", "空字符串"], ["^Conversation$", "对话"], ["^Function$", "函数"], ["^Analysis requirements$", "分析所需条件"], ["^Clarification needed$", "需要补充信息"], ["^Scientific Results$", "科学结果"], ["^Native Functions$", "Native Functions"], ["^Saved outputs$", "已保存的输出"], ["\\bparameters?\\b", "参数"], ["\\bconversations?\\b", "对话"], ["\\bevidence\\b", "证据"], ["\\bGuidance\\b", "建议"]], "protected": "(?<![A-Za-z0-9_])(?:PNG|ID|NCBI|FASTA|FASTQ|BAM|H5AD|TSV|CSV|GO|MACS3|GTF|GFF|TBI|OBO|DNA|RNA|UMAP|Tomtom|R1|R2|R3|I1|I2|cCRE|cell_type_final|annotation_status|use_x|log1p|sha256|SHA\\-256|DNABERT2|GOEnrichmentStudyNS|NumPy|DataFrame|AnnData|SEAM|DataLoader|EpiZoo|cell_id|gene2go|gzip|null|Agent|EpiAgent|AI\\ Research|Native\\ Functions|Ctrl)(?![A-Za-z0-9_])"}, "zh-TW": {"terms": [["^Accepted\\ result$", "已接納的結果"], ["^Analysis\\ requirements$", "分析需求"], ["^Automatic$", "自動"], ["^Clarification\\ needed$", "需要補充說明"], ["^Conversation$", "對話"], ["^Downloads$", "下載"], ["^Explicit\\ null$", "明確指定 null"], ["^Figures$", "圖表"], ["^Function$", "函式"], ["^GO\\ ontology$", "GO 本體"], ["^Guidance\\ scope$", "建議範圍"], ["^Language$", "語言"], ["^Methods\\ \\&\\ parameters$", "方法與參數"], ["^Omitted$", "已省略"], ["^Registered\\ inputs$", "已登錄的輸入"], ["^Revision$", "版本"], ["^Run$", "執行"], ["^Saved\\ outputs$", "已儲存的輸出"], ["^Session$", "工作階段"], ["^Turn$", "回合"], ["^UMAP\\ coordinates$", "UMAP 座標"]], "protected": "(?<![A-Za-z0-9_])(?:PNG|ID|NCBI|FASTA|FASTQ|BAM|H5AD|TSV|CSV|GO|MACS3|GTF|GFF|TBI|OBO|DNA|RNA|UMAP|Tomtom|R1|R2|R3|I1|I2|cCRE|cell_type_final|annotation_status|use_x|log1p|sha256|SHA\\-256|DNABERT2|GOEnrichmentStudyNS|NumPy|DataFrame|AnnData|SEAM|DataLoader|EpiZoo|cell_id|gene2go|gzip|null|Agent|EpiAgent|AI\\ Research|Native\\ Functions|Ctrl|FAI|liftOver|RG|EpiAgent_MSE|EpiZooDI|upload_max_bytes|propagate_counts|namespaces|alpha|gene_info|barcode_tag|hg38|mm10|scATAC\\-seq|ASW|Louvain|JSON)(?![A-Za-z0-9_])"}};
for (const rule of Object.values(UI_RULES)) {
  rule.terms = rule.terms.map(([pattern, term]) => [new RegExp(pattern, "i"), term]);
  rule.protected = new RegExp(rule.protected, "g");
}
// END generated UI catalog

function resolveLocale(language, previous = "en") {
  if (!language || typeof language !== "string" || language.toLowerCase() === "und") {
    return Object.hasOwn(UI_CATALOG, previous) ? previous : "en";
  }
  const tag = language.toLowerCase();
  const exact = Object.keys(UI_CATALOG).find(locale => locale.toLowerCase() === tag);
  if (exact) return exact;
  const match = UI_LOCALE_TAG.exec(tag);
  if (!match || match[0] !== tag) return "en";
  const variants = match[2].split("-").slice(1);
  const extensions = match[3].split("-").filter(part => part.length === 1);
  if (new Set(variants).size !== variants.length || new Set(extensions).size !== extensions.length) return "en";
  const prefix = Object.keys(UI_CATALOG).find(locale => locale.toLowerCase() === match[1]);
  if (prefix) return prefix;
  for (const [locale, pattern] of Object.entries(UI_ALIASES)) {
    if (Object.hasOwn(UI_CATALOG, locale) && new RegExp("^(?:" + pattern + ")$", "i").test(match[1])) return locale;
  }
  const base = tag.split("-")[0];
  return Object.hasOwn(UI_CATALOG, base) ? base : "en";
}

const UI_LOCALE_KEY = "agent.web.ui-locale.v1";
function installedPreference(value) {
  return typeof value === "string" && Object.hasOwn(UI_CATALOG, value) ? value : null;
}
function readLocalePreference() {
  try { return installedPreference(localStorage.getItem(UI_LOCALE_KEY)); }
  catch (_) { return null; }
}
let manualLocale = readLocalePreference();
function saveLocalePreference(value) {
  if (value !== "" && !installedPreference(value)) return false;
  manualLocale = value || null;
  try {
    if (manualLocale) localStorage.setItem(UI_LOCALE_KEY, manualLocale);
    else localStorage.removeItem(UI_LOCALE_KEY);
  } catch (_) { /* The page keeps the selected preference in memory. */ }
  return true;
}
function displayLocale(language) {
  return manualLocale || resolveLocale(language);
}

function uiMessage(language, id, slots = {}) {
  const source = UI_CATALOG.en[id];
  if (typeof source !== "string") throw new Error("Unknown UI message: " + id);
  const format = /\{([a-zA-Z][a-zA-Z0-9_]*)\}/g;
  let value = source;
  const locale = displayLocale(language);
  if (locale !== "en") {
    const translated = UI_CATALOG[locale]?.[id];
    const signature = (text, pattern) => (text.match(pattern) || []).sort().join("|");
    const rules = UI_RULES[locale];
    const protectedSource = rules ? source.match(rules.protected) || [] : [];
    const tags = text => (text.match(/<\/?[A-Za-z][^<>]*>/g) || []).join("|");
    if (rules && typeof translated === "string" && translated.trim() && !/[{}]/.test(translated.replace(format, ""))
        && rules.terms.every(([pattern, term]) => !pattern.test(source) || translated.includes(term))
        && signature(translated, format) === signature(source, format) && tags(translated) === tags(source)
        && (translated.match(rules.protected) || []).filter(token => protectedSource.includes(token)).sort().join("|") === protectedSource.sort().join("|")) value = translated;
  }
  return value.replace(format, (_, name) => {
    if (!Object.hasOwn(slots, name)) throw new Error("Missing UI message slot: " + id + "." + name);
    return String(slots[name]);
  });
}

// Keep mounted controls, inputs and scientific content in place during a locale change.
function bindMessage(node, id, language, slots) {
  node.dataset.presentationText = id;
  node.presentationSlots = slots;
  node.textContent = uiMessage(language, id, slots);
  return node;
}

function bindLocaleText(node, language, format) {
  node.dataset.localeText = "";
  node.localeText = format;
  node.textContent = format(language);
  return node;
}

function bindMessageLabel(node, id, language, slots, suffix = "") {
  node.dataset.presentationLabel = id;
  node.presentationLabelSlots = slots;
  node.presentationLabelSuffix = suffix;
  node.setAttribute("aria-label", uiMessage(language, id, slots) + (typeof suffix === "function" ? suffix(language) : suffix));
}

function bindPlaceholder(node, id, language) {
  node.dataset.presentationPlaceholder = id;
  node.placeholder = uiMessage(language, id);
}

function chromeMessage(id, slots) {
  return uiMessage(document.documentElement.lang, id, slots);
}

function publicErrorIdentity(error) {
  const candidates = Object.hasOwn(PUBLIC_ERROR_IDS, error.code) ? PUBLIC_ERROR_IDS[error.code] : [];
  return candidates.find(key => UI_CATALOG.en[key] === error.message);
}

function publicErrorMessage(error, language = document.documentElement.lang) {
  const id = publicErrorIdentity(error);
  if (id) return uiMessage(language, id);
  if (error.code === "NATIVE_SCIENTIFIC_RUNTIME_UNAVAILABLE" && typeof error.message === "string") {
    const named = "error.nativeScientificRuntimeNamed";
    const [prefix, suffix] = UI_CATALOG.en[named].split("{runtime}");
    if (error.message.startsWith(prefix) && error.message.endsWith(suffix)) {
      const runtime = error.message.slice(prefix.length, suffix ? -suffix.length : undefined);
      if (/^[a-zA-Z][a-zA-Z0-9]{0,31} [0-9]{1,4}(?:\.[0-9]{1,4}){1,3}$/.test(runtime)) {
        return uiMessage(language, named, {runtime});
      }
    }
  }
  if (error.code === "UPLOAD_TOO_LARGE" && typeof error.message === "string") {
    const detailed = "error.uploadTooLargeDetailed";
    const [prefix, suffix] = UI_CATALOG.en[detailed].split("{max_bytes}");
    if (error.message.startsWith(prefix) && error.message.endsWith(suffix)) {
      const maxBytes = error.message.slice(prefix.length, error.message.length - suffix.length);
      if (/^[1-9][0-9]*$/.test(maxBytes)) return uiMessage(language, detailed, {max_bytes: maxBytes});
    }
  }
  return error.message;
}

function diagnosticCodeText(text, code) {
  const value = text.replace(/^Response unavailable: /, "");
  return /^[A-Z][A-Z0-9_]+(?:; [A-Z][A-Z0-9_]+)*$/.test(value) && value.split("; ").includes(code);
}

function recordedErrorText(text, language, error) {
  if (!text || !error) return false;
  text = text.trim();
  const identity = publicErrorIdentity(error);
  const localized = UI_CATALOG[resolveLocale(language)]?.[identity];
  return text === error.message || text === localized || text === `${error.code}: ${error.message}`
    || diagnosticCodeText(text, error.code);
}

function turnDiagnostics(turn) {
  const entries = [turn.error, turn.response?.error, ...(turn.execution_errors || [])].filter(Boolean);
  const messages = entries.map(error => `${error.code}: ${error.message}`);
  const code = entries[0]?.code;
  const saved = turn.response?.text?.trim();
  if (saved && saved !== code && diagnosticCodeText(saved, code)) messages.push(saved);
  return [...new Set(messages)];
}

function stepStatusText(status, wording) {
  const ids = {
    "PENDING": "progress.pending",
    "RUNNING": "progress.running",
    "SUCCEEDED": "progress.succeeded",
    "FAILED": "progress.failed",
    "CANCELLED": "status.cancelled",
    "INTERRUPTED": "status.interrupted",
    "NATIVE_UNIT_ACTIVE": "progress.nativeUnitActive",
    "SKIPPED": "progress.skipped"
  };
  return Object.hasOwn(ids, status) ? wording(ids[status]) : readableLabel(status.toLowerCase());
}

// Native endonyms also provide display order. Only validated bundle keys become options.
const nativeNames = {en: "English", "zh-CN": "简体中文", "zh-TW": "繁體中文", ja: "日本語",
  ko: "한국어", fr: "Français", de: "Deutsch", es: "Español"};
function nativeLocaleName(tag) {
  if (Object.hasOwn(nativeNames, tag)) return nativeNames[tag];
  try {
    const locale = new Intl.Locale(tag);
    const nameTag = locale.region && Object.hasOwn(UI_ALIASES, tag)
      ? locale.language + "-" + locale.maximize().script : tag;
    const name = new Intl.DisplayNames([tag], {type: "language"}).of(nameTag);
    return name.charAt(0).toLocaleUpperCase(tag) + name.slice(1);
  } catch (_) { return nativeNames[tag] || tag; }
}
function labelAppearance(language) {
  const destination = document.documentElement.dataset.theme === "dark" ? "toolbar.light" : "toolbar.dark";
  const button = element("appearance");
  button.title = uiMessage(language, destination);
  button.setAttribute("aria-label", button.title);
}

function localizeChrome(language, refreshBindings = false) {
  const locale = displayLocale(language);
  const changed = document.documentElement.lang !== locale;
  document.documentElement.lang = locale;
  labelAppearance(language);
  const languageButton = element("language-toggle");
  const name = manualLocale ? nativeLocaleName(manualLocale) : uiMessage(language, "toolbar.automatic");
  element("language-value").textContent = name;
  languageButton.title = [uiMessage(language, "toolbar.language"), name,
    ...(manualLocale ? [] : [nativeLocaleName(locale)])].join(" · ");
  languageButton.setAttribute("aria-label", languageButton.title);
  if (changed || refreshBindings) {
    for (const turn of document.querySelectorAll(".turn[data-control-language]")) {
      turn.lang = displayLocale(turn.dataset.controlLanguage);
    }
  }
  for (const node of document.querySelectorAll("[data-presentation-text]")) {
    const scope = node.closest?.(".turn")?.lang || locale;
    const text = uiMessage(scope, node.dataset.presentationText, node.presentationSlots);
    if (node.textContent !== text) node.textContent = text;
  }
  for (const node of document.querySelectorAll("[data-presentation-label]")) {
    const scope = node.closest?.(".turn")?.lang || locale;
    const suffix = node.presentationLabelSuffix;
    const label = uiMessage(scope, node.dataset.presentationLabel, node.presentationLabelSlots)
      + (typeof suffix === "function" ? suffix(scope) : suffix || "");
    if (node.getAttribute("aria-label") !== label) node.setAttribute("aria-label", label);
  }
  for (const node of document.querySelectorAll("[data-presentation-title]")) {
    const title = uiMessage(node.closest?.(".turn")?.lang || locale, node.dataset.presentationTitle,
      node.presentationTitleSlots);
    if (node.title !== title) node.title = title;
  }
  for (const input of document.querySelectorAll("[data-presentation-placeholder]")) {
    input.placeholder = uiMessage(input.closest?.(".turn")?.lang || locale, input.dataset.presentationPlaceholder);
  }
  if (changed || refreshBindings) {
    for (const node of document.querySelectorAll("[data-locale-text]")) {
      const text = node.localeText(node.closest?.(".turn")?.lang || locale);
      if (node.textContent !== text) node.textContent = text;
    }
  }
}

function preparationButton(turn, label) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "secondary";
  bindMessage(button, label, turn.language || state.session?.language);
  button.dataset.actionKey = "resume-preparation";
  button.disabled = state.posting || Boolean(state.activeTurn && !terminal(state.activeTurn));
  button.addEventListener("click", () => recheckPreparation(turn));
  return button;
}

function preparationActionMessage(action) {
  if (action === "execute") return "conversation.runPreparedAnalysis";
  return action === "resume" ? "conversation.resumeAnalysis" : "conversation.refreshAnalysisInputs";
}

function localSubmission() {
  const submission = state.submission;
  return submission && submission.sessionId === state.session?.session_id && !state.durableTurnIds.has(submission.body.turn_id)
    ? submission : null;
}

function turnArticle(turnId, sessionId) {
  const article = document.createElement("article");
  article.className = "turn";
  article.dataset.turnId = turnId;
  article.dataset.sessionId = sessionId;
  return article;
}

function submittedReferenceRow(reference, language) {
  const {revision_id, revision_number, output_name, label} = reference;
  if (!revision_id) return {...reference, caption: uiMessage(language, "conversation.attachedToThisRequest")};
  const caption = revision_number ? `${uiMessage(language, "results.item")} ${revision_number}` : shortIdentity(revision_id);
  return {resource_id: JSON.stringify([revision_id, output_name]), label, caption, revision_id};
}

function renderResearcher(article, text, language, contentLanguage, files) {
  let user = article.querySelector(":scope > .user");
  let list = (user || article).querySelector(":scope > .message-attachments");
  if (text) {
    const label = uiMessage(language, "conversation.researcher");
    if (user) {
      updateProgressText(user.querySelector(".message-label").lastChild, label);
      const content = user.querySelector(".message-text");
      updateProgressText(content, text);
      if (content.lang !== contentLanguage) content.lang = contentLanguage;
    } else {
      user = messageNode(label, text, "user", contentLanguage);
      article.prepend(user);
    }
  } else if (user) {
    user.remove();
    user = null;
  }
  if (!files.length) {
    list?.remove();
    return;
  }
  if (!list) {
    list = document.createElement("ul");
    list.className = "message-attachments";
  }
  const rows = new Map(Array.from(list.children, row => [row.dataset.resourceId, row]));
  files.forEach(({resource_id, label, caption, revision_id}, index) => {
    let row = rows.get(resource_id);
    if (!row) {
      row = document.createElement("li");
      row.dataset.resourceId = resource_id;
      const filename = document.createElement("strong"); filename.lang = "";
      row.append(filename, document.createTextNode(""));
    }
    updateProgressText(row.firstChild, label);
    updateProgressText(row.lastChild, " · " + caption);
    if (revision_id) row.title = revision_id;
    if (list.children[index] !== row) list.insertBefore(row, list.children[index] || null);
    rows.delete(resource_id);
  });
  for (const row of rows.values()) row.remove();
  if (list.parentElement !== (user || article)) (user || article).append(list);
}

function localSubmissionArticle(submission, mounted) {
  const article = mounted?.dataset.sessionId === submission.sessionId ? mounted
    : turnArticle(submission.body.turn_id, submission.sessionId);
  const language = state.session.language;
  article.lang = displayLocale(language);
  article.dataset.localSubmission = "";
  renderResearcher(article, submission.body.utterance || submission.answer, language, "",
    submission.files.map(file => submittedReferenceRow(file, language)));
  let note = article.querySelector(":scope > .turn-status-note");
  const inactive = state.activeTurn?.turn_id !== submission.body.turn_id || terminal(state.activeTurn);
  if (inactive) {
    if (!note) {
      note = document.createElement("p");
      note.className = "turn-status-note";
      article.append(note);
    }
    updateProgressText(note, uiMessage(language, submission.rejected ? "attachment.requestRejected" : "attachment.unknownSubmission"));
  } else note?.remove();
  return article;
}

function appendLocalSubmission(submission) {
  const history = element("conversation-history");
  history.querySelector(":scope > .empty-history, :scope > [data-local-submission]")?.remove();
  history.append(localSubmissionArticle(submission));
}

function followingConversation(history) {
  return history.scrollHeight - history.scrollTop - history.clientHeight < 80;
}

function submittedClarification(turnId) {
  const submission = state.submission;
  return submission?.sessionId === state.session?.session_id && !submission?.rejected
    && submission?.body.clarification_choice?.question_turn_id === turnId;
}

function clarificationAnswerText(answers, wording) {
  return answers.map(({text, label, value}) => {
    if (text != null) return text;
    const scalar = ["string", "number", "boolean"].includes(typeof value);
    const rendered = typeof value === "boolean" ? wording(value ? "conversation.yes" : "conversation.no")
      : typeof value === "string" ? value : JSON.stringify(value);
    return answers.length === 1 && scalar ? rendered : `${label} · ${rendered}`;
  }).join("\n");
}

function renderHistory({presentationOnly = false} = {}) {
  const language = state.session?.language;
  const wording = (id) => uiMessage(language, id);
  const history = element("conversation-history");
  const previousTurns = new Map(Array.from(history.children, node => [node.dataset.turnId, node]));
  const captured = captureConversationUi(history);
  const focusedControl = history.contains(document.activeElement) ? document.activeElement : null;
  const previousQuestions = new Map(Array.from(history.querySelectorAll(".clarification-choices"), choices =>
    [choices.closest(".turn").dataset.turnId, choices]));
  const followLatest = followingConversation(history);
  const scrollTop = history.scrollTop;
  const previousLast = history.lastElementChild?.dataset.turnId;
  const stages = inlineActivity.querySelector(".activity-stages");
  const previousProgress = stages.querySelector(".execution-steps");
  stages.replaceChildren();
  const turns = state.session ? state.session.turns.filter((turn) => turn.utterance || turn.response || turn.rerun_revision_id
    || turn.run_id || turn.preparation_answers?.length || turn.preparation_action || turn.preparation_question
    || turn.turn_id === state.submission?.body.turn_id && !terminal(turn)) : [];
  const pending = localSubmission();
  const acceptedInputs = new Map(turns.filter((turn) => turn.revision_id && turn.preparation_task_id)
    .map((turn) => [turn.preparation_task_id, new Map((turn.attachments || []).map((a) => [a.resource_id, a.use]))]));
  const visibleFileKeys = new Set(turns.map(turn => requestedArtifactKey(state.session.session_id, turn)));
  for (const key of state.scientificFiles.keys()) {
    if (!visibleFileKeys.has(key)) state.scientificFiles.delete(key);
  }
  if (!turns.length && !pending) {
    const empty = document.createElement("p");
    empty.className = "empty-history";
    const welcome = document.createElement("strong");
    welcome.textContent = wording(state.session ? "conversation.startWithYourDataOrAQuestion" : "conversation.openingWorkspace");
    const help = document.createElement("span");
    help.textContent = wording("conversation.welcomeHelp");
    empty.append(welcome, help);
    history.replaceChildren(empty);
    placeActivity();
    return;
  }
  const articles = turns.map((turn) => {
    const language = turn.language || state.session?.language;
    const liveHere = state.activeTurn?.turn_id === turn.turn_id && !terminal(turn);
    const question = turn.preparation_question;
    const currentQuestion = question && turn.turn_id === state.session.active_preparation_turn_id;
    const accepted = acceptedInputs.get(turn.preparation_task_id);
    const continuation = state.continuationRevision && turn.result_actions?.continue === state.continuationRevision;
    const filesAffectQuestion = currentQuestion && (question.kind === "input_role"
      || turn.clarification_choices?.some(option => option.action === "upload_source"));
    const key = JSON.stringify([turn, displayLocale(language), Boolean(currentQuestion), liveHere,
      accepted ? Array.from(accepted) : null,
      continuation ? [state.requestOptions?.results, state.selectedResults] : null,
      filesAffectQuestion ? state.attachments.map(file => [file.resource?.resource_id, file.status]) : null]);
    const previous = previousTurns.get(turn.turn_id);
    const mounted = previous?.dataset.sessionId === state.session.session_id ? previous : null;
    if (!liveHere && mounted?.renderKey === key) return mounted;
    const article = mounted || turnArticle(turn.turn_id, state.session.session_id);
    delete article.dataset.localSubmission;
    article.renderKey = key;
    // Each historical turn keeps its recorded control context independently of the workspace.
    const wording = id => uiMessage(language, id);
    article.dataset.controlLanguage = language || "";
    article.lang = displayLocale(language);
    let researcherText = turn.utterance;
    if (!researcherText && turn.preparation_answers?.length) researcherText = clarificationAnswerText(turn.preparation_answers, wording);
    if (!researcherText && turn.preparation_action) researcherText = wording(preparationActionMessage(turn.preparation_action));
    if (!researcherText && turn.rerun_revision_id) researcherText = wording("editor.run");
    if (!researcherText && liveHere && state.submission?.body.turn_id === turn.turn_id) researcherText = state.submission.answer;
    const submittedAttachments = (turn.attachments || []).filter((a) =>
      turn.submitted_attachment_ids === undefined || turn.submitted_attachment_ids.includes(a.resource_id));
    let unused = false;
    const files = submittedAttachments.map(a => {
      const finalUse = accepted?.get(a.resource_id) || (turn.revision_id ? a.use : null);
      unused ||= finalUse === "staged";
      let display = "conversation.attachedToThisRequest";
      if (finalUse === "consumed") display = "conversation.usedInTheAcceptedAnalysis";
      else if (finalUse === "staged") display = "conversation.notUsedByThisRequest";
      else if (a.use === "offered_for_analysis") display = "conversation.selectedForAnalysis";
      else if (!terminal(turn) || turn.status === "clarification") display = "conversation.awaitingInputSelection";
      return {resource_id: a.resource_id, label: a.label, caption: wording(display)};
    });
    files.push(...(turn.submitted_references || []).map(reference => submittedReferenceRow(reference, language)));
    renderResearcher(article, researcherText, language, turn.language_source === "authored" ? turn.language : "", files);
    let response = null;
    const referenceUpload = currentQuestion && question.reference_upload;
    let options = turn.clarification_choices || [];
    if (question) options = currentQuestion ? options.filter((option) => option.requirement_id === question.requirement_id) : [];
    else if (options.length && ["input_role", "parameter"].includes(options[0].action)) options = options.slice(0, 1);
    const savedText = turn.response?.text?.trim() ? turn.response.text : "";
    const savedLanguage = turn.response?.language === "other" ? "" : turn.response?.language || "";
    const error = turn.error || turn.response?.error;
    const archivedQuestion = Boolean(question && turn.response?.clarification?.choices?.length > 1);
    const explanation = archivedQuestion || recordedErrorText(savedText, savedLanguage, error) ? "" : savedText;
    const errorFallback = error && !explanation && !question?.text;
    const failureText = locale => !error.message || diagnosticCodeText(error.message, error.code)
      ? uiMessage(locale, "status.resultUnavailable") : publicErrorMessage(error, locale);
    const text = explanation || question?.text || (errorFallback ? failureText(language)
      : options.some((o) => o.action === "execute_preparation") ? wording("conversation.readyToRun") : "");
    const confirming = currentQuestion && question.mode === "confirm" && options.length === 1;
    const needsSourceUpload = currentQuestion && question.kind === "input_role" && turn.preparation_recheck;
    const stagedSource = question && (needsSourceUpload || options.some((o) => o.action === "upload_source"))
      && state.attachments.some((a) => a.status === "uploaded") && state.attachments.every((a) => a.status === "uploaded");
    const questionMessage = question?.question_message
      || ((turn.response?.visualization_options?.length || options.some(option => option.action === "visualization_field"))
        && "clarification.plotField");
    const promptKey = JSON.stringify([text, savedLanguage, language, errorFallback, questionMessage,
      question?.operand_message, question?.purpose_message, question?.confirmation_value]);
    const previousResponse = article.querySelector(":scope > .assistant");
    const reusePrompt = text && (question || questionMessage || turn.response?.kind === "clarify")
      && previousResponse?.promptKey === promptKey;
    for (const child of Array.from(article.children)) {
      if (child !== inlineActivity && !child.matches(".user, .message-attachments")
          && !(reusePrompt && child === previousResponse)) child.remove();
    }
    if (text || options.length || referenceUpload || turn.response?.guidance || turn.response?.artifacts?.length) {
      if (reusePrompt) {
        response = previousResponse;
        for (const child of Array.from(response.children)) {
          if (!child.matches(".message-label, .message-text")) child.remove();
        }
      } else {
        response = messageNode("Agent", text, "assistant", text === savedText ? savedLanguage : question ? "" : displayLocale(language));
        response.promptKey = promptKey;
        if (!text) response.querySelector(".message-text").remove();
        if (text && (errorFallback || questionMessage)) {
          const node = response.querySelector(".message-text");
          if (errorFallback) node.classList.add("turn-error");
          node.removeAttribute("lang");
          bindLocaleText(node.querySelector("p") || node, language, errorFallback ? failureText
            : locale => savedLanguage && resolveLocale(locale) === resolveLocale(savedLanguage)
                && question && savedText && !archivedQuestion ? savedText
              : question?.confirmation_value != null
              ? uiMessage(locale, "preparation.confirmOperand",
                {label: uiMessage(locale, question.operand_message), value: question.confirmation_value})
              : uiMessage(locale, questionMessage, question?.operand_message
                ? {label: uiMessage(locale, question.operand_message),
                  purpose: question.purpose_message ? uiMessage(locale, question.purpose_message) : ""} : {}));
        }
        article.append(response);
      }
      if (currentQuestion && question.mode === "provide") {
        const heading = document.createElement("h3");
        heading.className = "question-heading";
        heading.textContent = wording("clarification.provideDetails");
        response.querySelector(".message-label").after(heading);
      }
      if (archivedQuestion && savedText) {
        const original = assistantText(savedText, savedLanguage);
        response.append(parameterDetails(wording("conversation.savedResponse"), () => [original]));
      }
      if (turn.response?.guidance) response.append(guidanceNode(turn.response.guidance, language, savedLanguage));
      if (turn.response?.cluster_refinement) response.append(clusterRefinementControl(turn));
      if (options.length || referenceUpload || needsSourceUpload) {
        const key = JSON.stringify([state.session.session_id, question, options,
          referenceUpload, needsSourceUpload, stagedSource, filesAffectQuestion ? state.attachments.map(file => [file.resource?.resource_id, file.status]) : null,
          language]);
        const previous = previousQuestions.get(turn.turn_id);
        if (previous && mounted?.dataset.sessionId === state.session.session_id && (presentationOnly || previous.bindingKey === key)) {
          response.append(previous);
        } else if (!presentationOnly) {
          const choices = document.createElement("div"); choices.className = "clarification-choices";
          const oneClick = !referenceUpload && !needsSourceUpload && !question?.single_selection
            && options.every(option => !["parameter", "input_role", "upload_source"].includes(option.action));
          const list = oneClick && !confirming;
          choices.hidden = submittedClarification(turn.turn_id);
          if (list) choices.classList.add("clarification-list");
          const actions = confirming ? document.createElement("div") : choices;
          if (confirming) {
            actions.className = "clarification-actions";
            choices.append(actions);
          }
          if (question?.single_selection && options.length) {
            const select = document.createElement("select");
            select.setAttribute("aria-label", question.label);
            selectOptions(select, [["", wording("conversation.chooseATissueScope")],
              ...options.map((option) => [option.handle, option.display_label || option.label, option.display_label ? resolveLocale(language) : ""])]);
            const confirm = document.createElement("button");
            confirm.type = "button";
            confirm.dataset.requiresSelection = "true";
            bindMessage(select.options[0], "conversation.chooseATissueScope", language);
            bindMessage(confirm, "clarification.continue", language);
            confirm.disabled = true;
            select.disabled = state.posting || Boolean(state.activeTurn && !terminal(state.activeTurn));
            select.addEventListener("change", () => { confirm.disabled = select.disabled || !select.value; });
            confirm.addEventListener("click", () => {
              if (!confirm.disabled) submitRequest("", null, {question_turn_id: turn.turn_id, handle: select.value},
                null, select.selectedOptions[0].textContent);
            });
            choices.classList.add("clarification-select");
            choices.append(select, confirm);
          }
          for (const option of question?.single_selection ? [] : options) {
            if (option.action === "input_role") {
              const label = document.createElement("label"); label.textContent = (question?.label || option.port) + " ";
              const select = document.createElement("select");
              bindMessageLabel(select, "clarification.roleFile", language, {role: label.textContent.trim()});
              const files = new Map((option.sources || []).map((row) => [row.resource_id, row.label]));
              state.attachments.filter((row) => row.status === "uploaded").forEach((row) => files.set(row.resource.resource_id, row.resource.label));
              selectOptions(select, [["", wording("conversation.chooseFile")], ...files]);
              bindMessage(select.options[0], "conversation.chooseFile", language);
              const apply = document.createElement("button"); apply.type = "button";
              apply.dataset.requiresSelection = "true";
              bindMessage(apply, "conversation.useThisFile", language);
              select.disabled = state.posting || Boolean(state.activeTurn && !terminal(state.activeTurn)) || !files.size;
              apply.disabled = true;
              select.addEventListener("change", () => { apply.disabled = select.disabled || !select.value; });
              apply.addEventListener("click", () => { if (select.value) submitRequest("", null,
                {question_turn_id: turn.turn_id, handle: option.handle + ":" + select.value}, null, files.get(select.value)); });
              label.append(select, apply); choices.append(label);
              continue;
            }
            if (option.action === "parameter") {
              const fields = document.createElement("fieldset");
              if (question?.operand_message) bindMessageLabel(fields, question.operand_message, language);
              else fields.setAttribute("aria-label", question?.label || option.member || option.argument);
              fields.append(requestedParameterControl(option, turn.turn_id, question?.label, language, question?.operand_message));
              choices.append(fields);
              continue;
            }
            const button = document.createElement("button"); button.type = "button";
            if (list && choices.childElementCount) {
              const divider = document.createElement("hr");
              divider.setAttribute("aria-hidden", "true");
              choices.append(divider);
            }
            actions.append(button);
            if (!list && !confirming && option.action !== "execute_preparation") button.className = "secondary";
            if (option.action === "upload_source") button.classList.add("preparation-upload");
            button.textContent = option.display_label || option.description || (option.action === "upload_source" ? wording("conversation.attachAFile")
              : option.action === "execute_preparation" ? wording("conversation.runPreparedAnalysis") : option.label);
            const field = option.field_presentation;
            if (confirming) {
              button.classList.add("clarification-confirm");
              const label = button.textContent;
              button.replaceChildren(bindMessage(document.createElement("span"), "clarification.continue", language));
              bindMessageLabel(button, "clarification.continue", language, {}, " · " + label);
              if (label && question.confirmation_value == null && !text.includes(label)) {
                const value = document.createElement("span");
                value.className = "clarification-value";
                value.textContent = label;
                choices.append(value);
              }
            } else if (field) {
              const name = document.createElement("span");
              name.textContent = field.label;
              button.replaceChildren(name);
            } else if (option.display_label) button.lang = resolveLocale(language);
            else if (!option.action || option.description) button.lang = "";
            if (field && (!confirming || question.confirmation_value != null)) {
              const metadata = document.createElement("span");
              metadata.className = "clarification-value";
              if (field.count != null) {
                bindMessage(metadata.appendChild(document.createElement("span")),
                  "clustering.observedCategories", language, {count: field.count});
              }
              if (field.previous_reference) {
                bindMessage(metadata.appendChild(document.createElement("span")), "clarification.previousReference", language);
              }
              if (metadata.hasChildNodes()) (confirming ? choices : button).append(metadata);
            }
            button.dataset.actionKey = `clarification-choice:${option.handle}`;
            button.dataset.handle = option.handle;
            button.disabled = state.posting || Boolean(state.activeTurn && !terminal(state.activeTurn));
            button.addEventListener("click", () => {
              if (option.action === "upload_source") {
                openAttachments(null, button, turn);
              } else {
                const value = option.field_presentation?.label ?? option.display_label ?? option.label;
                const answer = option.action === "execute_preparation" ? wording("conversation.runPreparedAnalysis")
                  : clarificationAnswerText([{value}], wording);
                submitRequest("", null, {question_turn_id: turn.turn_id, handle: option.handle}, null, answer);
              }
            });
          }
          if (confirming && question.correction_handle) {
            const correct = document.createElement("button");
            correct.type = "button";
            correct.className = "secondary clarification-confirm";
            correct.dataset.actionKey = "correct-clarification";
            correct.dataset.handle = question.correction_handle;
            bindMessage(correct, "clarification.correct", language);
            correct.addEventListener("click", () => {
              const composer = element("utterance");
              composer.correctionQuestion = {
                sessionId: state.session.session_id,
                question_turn_id: turn.turn_id, handle: question.correction_handle
              };
              composer.focus();
            });
            actions.append(correct);
          }
          if (referenceUpload) {
            const upload = document.createElement("button");
            upload.type = "button"; upload.className = "secondary preparation-upload"; upload.textContent = wording(question.reference_kind ? referenceUploadKind(turn)[3] : "attachment.addReferenceFasta");
            upload.dataset.actionKey = "reference-upload";
            upload.disabled = state.posting || Boolean(state.activeTurn && !terminal(state.activeTurn));
            upload.addEventListener("click", () => openAttachments(turn, upload));
            choices.append(upload);
          }
          if (needsSourceUpload && !stagedSource) {
            const upload = document.createElement("button");
            upload.type = "button"; upload.className = "secondary preparation-upload"; upload.textContent = wording("conversation.attachAFile");
            upload.dataset.actionKey = "source-upload";
            upload.disabled = element("attach-chat-files").disabled;
            upload.addEventListener("click", () => openAttachments(null, upload, turn));
            choices.append(upload);
          }
          choices.bindingKey = key;
          response.append(choices);
        }
      }
      if (stagedSource) response.append(preparationButton(turn, "conversation.useUploadedFiles"));
      if (turn.response && !presentationOnly) loadRequestedArtifacts(turn);
    }
    const status = document.createElement("p");
    status.className = "turn-status-note";
    const delivered = ["activated", "succeeded"].includes(turn.status) && turn.revision_id
      && turn.response && !turn.error && !turn.response.error;
    const notes = [];
    if (!liveHere && !delivered && (!response || ["failed", "cancelled", "interrupted", "unavailable", "stale", "finalizing"].includes(turn.status))) {
      const label = statusLabel(wording, turn.status, turn.response?.kind, turn.revision_id, turn.run_id, turn.steps);
      if (label.replace(/[.。]$/, "") !== text.trim().replace(/[.。]$/, "")) notes.push(label);
    }
    if (unused) notes.push(wording("conversation.unusedAttachments"));
    if (turn.revision_id && turn.steps?.some((step) => step.status === "SUCCEEDED" && step.annotation_progress?.continued_from_run_id)) {
      notes.push(wording("conversation.acceptedContinuation"));
    }
    status.textContent = notes.join(" · ");
    const retry = turn.preparation_recheck && ["failed", "interrupted"].includes(turn.status);
    const refresh = turn.preparation_recheck && !options.length && !referenceUpload && !needsSourceUpload
      && (!currentQuestion || ["resource", "input_resource"].includes(question.kind));
    if (retry || refresh) {
      (response || article).append(preparationButton(turn, retry ? "conversation.resumeAnalysis" : "conversation.refreshAnalysisInputs"));
    }
    const targets = turn.result_actions;
    const actions = document.createElement("div");
    actions.className = "response-actions";
    if (targets?.details) {
      const buttons = document.createElement("div");
      buttons.className = "result-buttons";
      actions.append(buttons);
      const result = document.createElement("button");
      result.className = "secondary view-result";
      result.type = "button";
      result.dataset.actionKey = "view-result";
      result.textContent = wording("conversation.viewResultDetails");
      result.title = resultLabel(targets.details);
      result.addEventListener("click", () => {
        showWorkspacePanel("results");
        element("artifact-panel").open = true;
        loadRevision(targets.details);
        const details = element("scientific-details");
        details.focus({ preventScroll: true });
      });
      buttons.append(result);
      for (const [label, revisionId, action, key] of [
        ["conversation.continueFromThisResult", targets.continue, continueFromResult, "continue-result"],
        ["editor.title", targets.adjust, openResultParameters, "adjust-parameters"],
      ]) {
        if (!revisionId) continue;
        const button = document.createElement("button"); button.type = "button"; button.className = "secondary result-action";
        button.textContent = wording(label); button.dataset.actionKey = key;
        if (key === "continue-result") button.setAttribute("aria-expanded", String(Boolean(continuation)));
        button.addEventListener("click", () => (key === "continue-result" ? action(revisionId) : action(revisionId, button)).catch(showError));
        buttons.append(button);
      }
      if (continuation) {
        const resultRevision = targets.continue;
        const outputs = (state.requestOptions?.results || []).filter(result => result.identity.revision_id === resultRevision);
        const choices = document.createElement("fieldset");
        choices.className = "continuation-outputs";
        bindMessage(choices.appendChild(document.createElement("legend")), "workspace.selectAcceptedInputs", language);
        if (!outputs.length) bindMessage(choices.appendChild(document.createElement("p")), "evidence.missingAuthority", language);
        for (const {identity, label} of outputs) {
          const row = document.createElement("label"), input = document.createElement("input");
          input.type = "checkbox";
          input.checked = state.selectedResults.some(result => result.revision_id === resultRevision && result.output_name === identity.output_name);
          input.disabled = Boolean(state.posting || state.activeTurn && !terminal(state.activeTurn));
          input.addEventListener("change", () => {
            state.selectedResults = state.selectedResults.filter(result => result.revision_id !== resultRevision || result.output_name !== identity.output_name);
            if (input.checked) state.selectedResults.push(identity);
            inputContext();
          });
          row.append(input, document.createTextNode(label));
          choices.append(row);
        }
        const close = document.createElement("button"); close.type = "button"; close.className = "secondary continuation-close";
        bindMessage(close, "workspace.close", language);
        close.addEventListener("click", () => closeContinuation(turn.turn_id));
        choices.append(close);
        actions.append(choices);
      }
    }
    if (notes.length && !(notes.length === 1 && turn.status === "clarification" && response?.querySelector(".question-heading"))) {
      article.append(status);
    }
    const progressSteps = liveHere || ["failed", "cancelled", "interrupted", "unavailable"].includes(turn.status)
      ? turn.steps : turn.request_steps;
    if (progressSteps?.length) {
      const key = JSON.stringify([turn.session_id, turn.turn_id]);
      if (liveHere && previousProgress?.dataset.interaction === key) {
        previousProgress.updateSteps(progressSteps, turn.status, language);
        stages.append(previousProgress);
      } else {
        const progress = stepProgress(progressSteps, turn.status, false, language);
        progress.dataset.interaction = key;
        (liveHere ? stages : actions).append(progress);
      }
    }
    if (actions.childElementCount) {
      if (liveHere) stages.append(actions);
      else {
        if (!response) {
          response = messageNode("Agent", "", "assistant", language);
          response.querySelector(".message-text").remove(); article.append(response);
        }
        response.append(actions);
      }
    }
    if (error) {
      if (!retry && ((!turn.response && ["interrupted", "cancelled"].includes(turn.status)) || error.code === "INTERACTIVE_PROCESSING_INTERRUPTED" || (turn.status === "finalizing" && turn.response))) {
        const recover = document.createElement("button");
        recover.type = "button"; recover.className = "secondary";
        recover.textContent = wording("conversation.recoverSavedProgress");
        recover.addEventListener("click", async () => {
          recover.disabled = true;
          recover.textContent = wording("conversation.recoveringSavedProgress");
          const sessionId = state.session.session_id, epoch = state.epoch;
          try {
            await api(`${turnPath(sessionId, turn.turn_id)}/recover`, "POST");
            await refreshCurrentSession(sessionId, epoch);
          } catch (failure) { showError(failure); }
          finally {
            recover.disabled = false;
            recover.textContent = wording("conversation.recoverSavedProgress");
          }
        });
        article.append(recover);
      }
    }
    return article;
  });
  if (pending) articles.push(localSubmissionArticle(pending, previousTurns.get(pending.body.turn_id)));
  const kept = new Set(articles);
  for (const child of Array.from(history.children)) {
    if (!kept.has(child) && child !== inlineActivity) child.remove();
  }
  articles.forEach((article, index) => {
    const current = history.children[index];
    if (current !== article) history.insertBefore(article, current || null);
  });
  if (!pending && followLatest && previousLast && turns.at(-2)?.turn_id === previousLast
      && turns.at(-2).response?.kind !== "clarify" && !turns.at(-2).preparation_question
      && !turns.at(-1).preparation_question && !turns.at(-1).preparation_answers?.length) {
    articles.at(-1).classList.add("turn-arrived");
  }
  placeActivity();
  restoreConversationUi(history, captured);
  if (focusedControl?.isConnected && document.activeElement !== focusedControl) focusedControl.focus({preventScroll: true});
  history.scrollTop = followLatest ? history.scrollHeight : scrollTop;
}

function updateControls() {
  const busy = state.posting || Boolean(state.activeTurn && !terminal(state.activeTurn));
  const cannotSubmit = !state.session || !state.models.length || busy || state.opening || state.restoringAttachments || state.attachments.some((a) => a.status !== "uploaded") || Boolean(state.upload) || Boolean(state.fastqCompletion && state.fastqCompletion.pending);
  element("submit-turn").disabled = cannotSubmit;
  element("attach-chat-files").disabled = !state.session || !state.resourcesEnabled || busy || state.opening || state.restoringAttachments;
  element("choose-uploads").disabled = element("attach-chat-files").disabled;
  document.querySelectorAll(".preparation-upload").forEach((button) => { button.disabled = element("attach-chat-files").disabled; });
  document.querySelectorAll("#chat-attachments button").forEach((button) => { button.disabled = busy; });
  const pending = busy && state.submission?.body;
  document.querySelectorAll(".guidance-select").forEach((button) => {
    button.disabled = cannotSubmit;
    const choice = pending?.candidate_selection;
    if (choice && choice.origin_turn_id === button.dataset.originTurnId &&
        choice.candidate_id === button.closest(".guidance-candidate").dataset.candidateId) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  });
  const history = element("conversation-history");
  history.querySelectorAll(".clarification-choices").forEach(choices => {
    const hide = submittedClarification(choices.closest(".turn").dataset.turnId);
    if (choices.hidden !== hide) {
      if (hide && choices.contains(document.activeElement)) history.focus({preventScroll: true});
      choices.hidden = hide;
    }
  });
  history.querySelectorAll(".clarification-choices button[data-handle]").forEach(button => {
    if (!button.classList.contains("preparation-upload")) button.disabled = cannotSubmit || button.closest(".clarification-choices").hidden;
  });
  document.querySelectorAll('[data-action-key="resume-preparation"]').forEach(button => { button.disabled = cannotSubmit; });
  document.querySelectorAll(".clarification-choices fieldset").forEach((fields) => { fields.disabled = cannotSubmit; });
  document.querySelectorAll(".clarification-choices [data-requires-selection]").forEach(button => {
    const select = button.parentElement.querySelector("select");
    select.disabled = cannotSubmit || select.options.length < 2;
    button.disabled = select.disabled || !select.value;
  });
  element("utterance").disabled = !state.session;
  document.querySelectorAll(".result-action").forEach((button) => { button.disabled = cannotSubmit; });
  element("open-history").disabled = !state.session;
  element("new-session").disabled = state.opening || state.posting;
  element("reopen-session").disabled = state.opening;
  for (const button of element("recent-sessions").children) button.disabled = state.opening || state.posting;
  const cancel = element("cancel-turn");
  cancel.hidden = !(state.activeTurn && state.activeTurn.run_id &&
    ["planning", "validated", "running"].includes(state.activeTurn.status) && !terminal(state.activeTurn));
  cancel.disabled = cancel.hidden || state.posting;
  const uploading = Boolean(state.upload && state.upload.status === "uploading")
    || Boolean(state.fastqCompletion && state.fastqCompletion.pending);
  element("typed-upload-choices").hidden = !state.resourcesEnabled || !state.resources.length;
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
  const declared = state.upload;
  const validFile = file => file?.size > 0 && (!state.uploadMaxBytes || file.size <= state.uploadMaxBytes);
  const validSelection = declared ? validFile(declared.file) && (!declared.index || validFile(declared.index))
    && (!declared.fastq || Object.values(declared.fastq).every(Boolean))
    : element("upload-selection").childElementCount > 0;
  element("upload-file-button").disabled = !state.resourcesEnabled || !validSelection || uploading || busy;
  bindMessage(element("upload-file-button"), declared?.status === "failed" ? "attachment.retryUpload" : "attachment.upload", state.session?.language);
  element("clear-upload").hidden = !state.upload;
  element("input-choice").disabled = !element("input-choice").options.length || element("input-choice").options.length === 1 || uploading;
  const completing = Boolean(state.fastqCompletion && state.fastqCompletion.pending);
  for (const id of ["fastq-library", "fastq-layout", "fastq-role", "fastq-lane", "fastq-chunk", "fastq-compression", "fastq-collection-label"]) {
    element(id).disabled = !state.resourcesEnabled || uploading || completing;
  }
  document.querySelectorAll(".fastq-member input").forEach((node) => { node.disabled = uploading || completing; });
  element("complete-fastq-collection").disabled = !state.resourcesEnabled || !state.fastqMembers.length || uploading || completing || Boolean(state.upload);
  element("complete-fastq-collection").textContent = uiMessage(state.session?.language, completing ? "attachment.completingLibrary" : "attachment.completeFastqLibrary");
}

function stepLabel(step, language) {
  if (step.presentation_turn_id) return uiMessage(language, "progress.figuresDelivered");
  if (step.function_name) return step.function_name;
  return step.tool_name === "extract_cell_embeddings" ? uiMessage(language, "progress.embeddingInference") : toolTitle(step.tool_name, language);
}

function formatExecutionDuration(seconds) {
  const elapsed = Math.max(0, Math.floor(seconds));
  const days = Math.floor(elapsed / 86400);
  const hours = Math.floor(elapsed / 3600) % 24;
  const minutes = Math.floor(elapsed / 60) % 60;
  const remainder = elapsed % 60;
  const pad = (value) => String(value).padStart(2, "0");
  if (days) return `${days}d ${pad(hours)}h ${pad(minutes)}m`;
  if (hours) return `${hours}h ${pad(minutes)}m ${pad(remainder)}s`;
  if (minutes) return `${minutes}m ${pad(remainder)}s`;
  return `${remainder}s`;
}

function updateProgressText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

function measuredProgress(completed, total, language) {
  if (!Number.isSafeInteger(total) || total <= 0 ||
      !Number.isSafeInteger(completed) || completed < 0 || completed > total) return null;
  const fraction = completed / total;
  const tenths = completed === total ? 1000 : Math.min(999, Math.round(fraction * 1000));
  const percent = new Intl.NumberFormat(displayLocale(language), {
    style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1
  }).format(tenths / 1000);
  return {fraction, quantity: `${completed}/${total}`, percent};
}

function executionProgressPanel() {
  const panel = document.createElement("div"); panel.className = "execution-progress";
  const row = document.createElement("div"); row.className = "execution-progress-row";
  const label = document.createElement("span"); label.className = "execution-operation";
  const quantity = document.createElement("span"); quantity.className = "progress-quantity";
  const duration = document.createElement("span"); duration.className = "execution-duration";
  duration.setAttribute("aria-live", "off");
  row.append(label, quantity, duration);
  const measure = document.createElement("div"); measure.className = "execution-progress-row";
  const bar = document.createElement("div"); bar.className = "execution-progress-track";
  bar.setAttribute("role", "progressbar");
  bar.setAttribute("aria-valuemin", "0");
  bar.setAttribute("aria-valuemax", "100");
  const fill = document.createElement("span");
  bar.append(fill);
  const percentage = document.createElement("span"); percentage.className = "execution-percentage";
  percentage.setAttribute("aria-hidden", "true");
  measure.append(bar, percentage);
  measure.hidden = true;
  panel.append(row, measure);

  let anchor = null, timer = null, shown = null;
  function showElapsed(now) {
    const elapsed = (now - anchor.startedAt) / 1000;
    const seconds = Math.max(anchor.displayed, Math.floor(elapsed));
    anchor.displayed = seconds;
    updateProgressText(duration, formatExecutionDuration(seconds));
    duration.title = uiMessage(anchor.language, "progress.elapsed", {elapsed_seconds: seconds});
  }
  function scheduleElapsed(now) {
    const elapsed = now - anchor.startedAt;
    timer = setTimeout(() => {
      timer = null;
      if (!anchor || !panel.isConnected) return;
      const current = performance.now();
      showElapsed(current);
      scheduleElapsed(current);
    }, Math.ceil(1000 - elapsed % 1000));
  }
  panel.updateProgress = (detail, language) => {
    if (detail && Number.isSafeInteger(detail.elapsed) && detail.elapsed >= 0) {
      const now = performance.now();
      if (anchor?.key !== detail.key) {
        clearTimeout(timer);
        timer = null;
        anchor = {key: detail.key, startedAt: now - detail.elapsed * 1000, displayed: detail.elapsed};
      } else {
        // Poll readings are whole seconds, and can be one second out of phase
        // at receipt. Correct real drift by whole seconds without moving the tick.
        const drift = detail.elapsed - Math.floor((now - anchor.startedAt) / 1000);
        if (Math.abs(drift) > 1) anchor.startedAt -= drift * 1000;
      }
      anchor.language = language;
      showElapsed(now);
      if (timer === null) scheduleElapsed(now);
    } else {
      anchor = null;
      clearTimeout(timer);
      timer = null;
      duration.title = "";
      updateProgressText(duration, "");
    }
    if (!detail) return;
    updateProgressText(label, detail.name);
    const measured = measuredProgress(detail.completed, detail.total, language);
    measure.hidden = quantity.hidden = !measured;
    if (!measured) {
      shown = null;
      return;
    }
    const {fraction, percent} = measured;
    updateProgressText(quantity, measured.quantity);
    updateProgressText(percentage, percent);
    if (bar.getAttribute("aria-label") !== detail.name) bar.setAttribute("aria-label", detail.name);
    bar.setAttribute("aria-valuenow", String(fraction * 100));
    bar.setAttribute("aria-valuetext", `${measured.quantity} · ${percent}`);
    if (shown?.key !== detail.key || shown.fraction !== fraction) {
      fill.style.setProperty("--completed-fraction", fraction);
      shown = {key: detail.key, fraction};
    }
  };
  return panel;
}

function scientificProgress(progress, language, operation, key) {
  const phases = {
    preparing_data: "progress.preparingData", loading_model: "progress.loadingModel",
    iterations_complete: "progress.trainingFinalizing",
    preparing_ot: "progress.preparingOptimalTransport", training: "progress.training",
    saving_checkpoint: "progress.savingCheckpoint", evaluating_reference: "progress.evaluatingReference",
    verifying_publication: "progress.verifyingPublication", inference: "progress.embeddingInference",
    saving_result: "progress.savingResult"
  };
  const inference = progress.phase === "inference";
  const working = inference || progress.phase === "training";
  return {
    name: working && operation ? operation : uiMessage(language, phases[progress.phase] || "progress.running"),
    elapsed: inference ? progress.inference_elapsed_seconds ?? progress.elapsed_seconds : progress.elapsed_seconds,
    key: JSON.stringify([key, progress.phase]),
    completed: working ? progress.completed : null,
    total: working ? progress.total : null
  };
}

function annotationProgressText(progress, status, language) {
  const wording = (id) => uiMessage(language, id);
  const parts = [];
  if (progress.level != null) parts.push(uiMessage(language, "progress.level", {level: progress.level}));
  parts.push(uiMessage(language, "progress.childSteps", {completed_children: progress.completed_children}));
  if (status !== "succeeded" && progress.pending_branches != null) {
    parts.push(uiMessage(language, "progress.pendingBranches", {pending_branches: progress.pending_branches}));
  }
  if (status === "running") {
    const current = progress.running.find((child) => child.function_name)?.function_name;
    const latest = progress.function_name || (progress.children || []).findLast(
      (child) => child.function_name && child.status === "SUCCEEDED")?.function_name;
    if (current) parts.push(wording("progress.nativeOperationRunning") + current);
    else if (latest) parts.push(wording("progress.mostRecentNativeOperation") + latest);
  }
  return parts.join(" · ");
}

function stepProgress(steps, status, expanded, language) {
  const section = document.createElement("div"); section.className = "execution-steps";
  const panel = executionProgressPanel();
  const notes = document.createElement("div");
  const details = document.createElement("details"); details.open = expanded;
  details.dataset.detailKey = "execution-steps";
  const title = document.createElement("summary"); title.dataset.actionKey = "execution-steps";
  const list = document.createElement("ol"); list.className = "step-detail-list";
  details.append(title, list);
  section.append(notes, details);
  let displayedNames = "", displayedNotes = "";

  section.updateSteps = (steps, status, language) => {
    const wording = (id) => uiMessage(language, id);
    const names = steps.map(step => stepLabel(step, language));
    const operation = status === "running"
      ? steps.findLast(step => step.executing ?? step.status === "RUNNING") : null;
    const observation = operation?.inference_progress || operation?.training_progress;
    const key = operation && JSON.stringify([operation.step_id, operation.attempts]);
    const progress = observation ? scientificProgress(observation, language, stepLabel(operation, language), key)
      : operation ? {
        name: stepLabel(operation, language), elapsed: operation.elapsed_seconds, key,
        completed: steps.length > 1 ? steps.filter(step => step.status === "SUCCEEDED").length : null,
        total: steps.length
      } : null;
    panel.updateProgress(progress, language);
    if (progress && panel.parentElement !== section) section.prepend(panel);
    if (!progress) panel.remove();
    updateProgressText(title, wording("progress.stepDetails"));
    const namesKey = JSON.stringify(names);
    if (namesKey !== displayedNames) {
      displayedNames = namesKey;
      list.replaceChildren(...names.map(name => {
        const item = document.createElement("li"); item.textContent = name; return item;
      }));
    }
    const alerts = [];
    for (const [index, step] of steps.entries()) {
      if (!step.annotation_progress || status !== "running") continue;
      const annotation = step.annotation_progress;
      const prefix = steps.length > 1 ? names[index] + " · " : "";
      alerts.push(["step-progress-summary", prefix + annotationProgressText(annotation, step.status.toLowerCase(), language)]);
      const branch = annotation.branch_id ? wording("progress.branch") + annotation.branch_id : null;
      const operation = annotation.operation_id ? wording("progress.operationId") + annotation.operation_id : null;
      const outcome = annotation.outcome ? wording("progress.recordedOutcome") + annotation.outcome : null;
      const note = [branch, operation, outcome].filter(Boolean).join(" · ");
      if (note) alerts.push(["step-progress-summary", note]);
    }
    const notesKey = JSON.stringify(alerts);
    if (notesKey !== displayedNotes) {
      displayedNotes = notesKey;
      notes.replaceChildren(...alerts.map(([css, text]) => {
        const note = document.createElement("p"); note.className = css; note.textContent = text; return note;
      }));
    }
  };
  section.updateSteps(steps, status, language);
  return section;
}

function placeActivity() {
  const history = element("conversation-history");
  const live = state.activeTurn && !terminal(state.activeTurn);
  const latest = history.lastElementChild;
  const turn = live && (latest?.dataset.turnId === state.activeTurn.turn_id ? latest
    : Array.from(history.children).find(node => node.dataset.turnId === state.activeTurn.turn_id));
  const target = turn || (live || state.posting ? history : element("conversation-panel").querySelector(".conversation"));
  inlineActivity.hidden = !live && !state.posting;
  if (inlineActivity.parentElement !== target || turn && target.lastElementChild !== inlineActivity) target.append(inlineActivity);
}
function renderExecution() {
  const language = state.session?.language;
  placeActivity();
  const status = element("turn-status"), turn = state.activeTurn;
  updateProgressText(status, state.posting || turn?.status === "submitting" ? uiMessage(language, "progress.submittingRequest") : turn
    ? statusLabel(id => uiMessage(language, id), turn.status, turn.response?.kind, turn.revision_id, turn.run_id, turn.steps)
    : uiMessage(language, "progress.ready"));
  updateProgressText(element("cancel-turn"), uiMessage(turn?.language || language, "workspace.cancelTurn"));
  status.classList.toggle("operation-running", Boolean(turn && !terminal(turn)));
  updateControls();
}

function sameRunningPresentation(previous, turn) {
  if (previous?.status !== turn.status || terminal(turn)) return false;
  const {steps: previousSteps, state_revision: previousRevision, ...before} = previous;
  const {steps, state_revision, ...after} = turn;
  return JSON.stringify(before) === JSON.stringify(after);
}

function mergeTurn(turn) {
  if (!state.session || turn.session_id !== state.session.session_id) return;
  // A queue receipt can advance the activity status. The captured turn owns the saved message.
  if (turn.submitted_attachment_ids === undefined && !state.durableTurnIds.has(turn.turn_id)) return;
  const firstCapture = !state.durableTurnIds.has(turn.turn_id);
  state.durableTurnIds.add(turn.turn_id);
  const turns = [...state.session.turns];
  const index = turns.findIndex((item) => item.turn_id === turn.turn_id);
  const previous = turns[index];
  if (index === -1) turns.push(turn); else turns[index] = turn;
  const latest = turns.at(-1)?.turn_id === turn.turn_id;
  const language = latest && turn.language_source ? turn.language : state.session.language;
  const languageChanged = resolveLocale(language) !== resolveLocale(state.session.language);
  state.session = { ...state.session, turns, language };
  if (firstCapture && state.submission?.body.turn_id === turn.turn_id) {
    closeParameters();
  }
  if (languageChanged) refreshSessionChrome(language);
  const progress = inlineActivity.querySelector(".execution-steps");
  const progressOnly = !firstCapture && !languageChanged && sameRunningPresentation(previous, turn)
      && (!turn.steps?.length || progress?.isConnected
        && progress.dataset.interaction === JSON.stringify([turn.session_id, turn.turn_id]));
  if (progressOnly) {
    if (turn.steps?.length) {
      const history = element("conversation-history");
      const followLatest = followingConversation(history);
      progress.updateSteps(turn.steps, turn.status, turn.language || language);
      if (followLatest && history.scrollHeight - history.scrollTop - history.clientHeight > 1) {
        history.scrollTop = history.scrollHeight;
      }
    }
  } else {
    renderHistory();
  }
  if (element("turn-history-dialog").open) renderTurnRecords();
  return progressOnly;
}

function stopPolling() {
  clearTimeout(state.timer);
  state.timer = null;
  state.pollEpoch += 1;
}

// Display choice only: revisions and their active identity always come from Agent.
function revisionIsPresentable(view, revision) {
  const turn = view.turns?.find(turn => turn.turn_id === revision.turn_id);
  return !turn || terminal(turn);
}

function presentedActiveRevision(view) {
  let id = view?.active_revision_id;
  while (id) {
    const revision = view.revisions?.find(revision => revision.revision_id === id);
    if (!revision || revisionIsPresentable(view, revision)) return id;
    id = revision.parent_revision_id;
  }
  return null;
}

function revisionToDisplay(previous, view, viewedRevisionId) {
  const offered = (id) => view.revisions.some(revision => revision.revision_id === id && revisionIsPresentable(view, revision));
  const sameSession = previous && previous.session_id === view.session_id;
  const historicalPreview = sameSession && viewedRevisionId
    && viewedRevisionId !== presentedActiveRevision(previous) && offered(viewedRevisionId);
  if (historicalPreview) return viewedRevisionId;
  const current = presentedActiveRevision(view);
  if (current && offered(current)) return current;
  // No active revision is not permission to select an arbitrary historical output.
  return sameSession && offered(viewedRevisionId) ? viewedRevisionId : null;
}

function displaySession(view, preferredRevisionId = null, addRecent = false, refreshOptions = true, revisionRead = null) {
  const previous = state.session;
  if (previous?.session_id === view.session_id && view.history_truncated && view.turns.length) {
    const first = previous.turns.findIndex(turn => turn.turn_id === view.turns[0].turn_id);
    if (first >= 0) view = {...view, turns: [...previous.turns.slice(0, first), ...view.turns],
      history_truncated: previous.history_truncated};
  }
  const nextRevisionId = preferredRevisionId && view.revisions.some(revision =>
    revision.revision_id === preferredRevisionId && revisionIsPresentable(view, revision))
    ? preferredRevisionId : revisionToDisplay(previous, view, state.viewedRevisionId);
  if (previous?.session_id !== view.session_id || previous?.generation !== view.generation) {
    state.selectedResults = [];
    state.continuationRevision = null;
  }
  state.session = view;
  const context = element("session-context");
  context.title = view.conversation_title || "";
  element("context-full").textContent = context.title;
  element("context-short").textContent = context.title.split(" · ").at(-1);
  localizeChrome(view.language);
  if (refreshOptions) refreshRequestOptions(view.session_id);
  rememberSession(view, addRecent);
  if (state.attachmentSession !== view.session_id) restoreAttachments(view.session_id);
  state.durableTurnIds = new Set(view.turns.map((turn) => turn.turn_id));
  element("session-input").value = view.session_id;
  element("history-notice").hidden = !view.history_truncated;
  renderHistory();
  if (element("turn-history-dialog").open) renderTurnRecords();
  renderRevisionHistory();
  if (nextRevisionId) {
    if (state.revision?.revision_id !== nextRevisionId) {
      loadRevision(nextRevisionId, revisionRead?.id === nextRevisionId ? revisionRead : null);
    }
    else {
      // Immutable result content stays in place while only Session context changes.
      state.revision = { ...state.revision, is_active: nextRevisionId === view.active_revision_id,
        session_generation: view.generation };
      renderRevisionContext(state.revision);
    }
  } else {
    clearRevisionView();
    if (!view.revisions.length && previous?.session_id !== view.session_id) showWorkspacePanel("conversation");
  }
  renderResultNavigation();
  updateControls();
}

async function refreshCurrentSession(sessionId, epoch, addRecent = false, pollEpoch = null, completedTurn = null) {
  const current = () => epoch === state.epoch && (pollEpoch === null || pollEpoch === state.pollEpoch)
    && sessionId === state.session?.session_id;
  const view = await api(sessionPath(sessionId));
  if (!current()) return;
  const id = revisionToDisplay(state.session, view, state.viewedRevisionId);
  let read = null;
  if (id && id === completedTurn?.revision_id && state.revision?.revision_id !== id) {
    // Fetch the final projection before replacing either pane.
    const [result, inventory] = await Promise.allSettled([
      api(revisionPath(sessionId, id)), readRequestedArtifacts(sessionId, completedTurn),
    ]);
    if (!current()) return;
    read = result.status === "fulfilled" ? {id, revision: result.value} : {id, error: result.reason};
    if (inventory.value) state.scientificFiles.set(requestedArtifactKey(sessionId, completedTurn), inventory.value);
  }
  if (!current()) return;
  if (completedTurn) state.activeTurn = null;
  displaySession(view, null, addRecent, true, read);
}

function rejectSubmission() {
  const {body, draftInputs} = state.submission;
  const composer = element("utterance");
  if (state.submission.draftEdited || composer.value && composer.value !== body.utterance) {
    // Keep the rejected request with its inputs in the transcript.
    state.submission = Object.freeze({...state.submission, rejected: true});
  } else {
    if (body.utterance && !composer.value) setComposerDraft(body.utterance);
    if (draftInputs?.correction) composer.correctionQuestion = draftInputs.correction;
    if (draftInputs?.attachments.length) {
      state.attachments.push(...draftInputs.attachments.filter(file =>
        !state.attachments.some(a => a.resource?.resource_id === file.resource.resource_id)));
      saveAttachments();
      renderAttachments(false);
    }
    if (body.selected_results?.length) state.selectedResults = [...body.selected_results];
    if (draftInputs?.continuation) state.continuationRevision = draftInputs.continuation;
    if (draftInputs?.resources) {
      const {selected, current} = draftInputs.resources;
      state.selectedResourceIds = selected.filter(id => state.resources.some(resource => resource.resource_id === id));
      renderResources(current, true);
    }
    if (body.input_set_id) element("input-choice").value = body.input_set_id;
    inputContext();
    state.submission = null;
  }
  renderHistory();
}

function watchTurn(sessionId, turnId) {
  stopPolling();
  const pollEpoch = state.pollEpoch;
  const epoch = state.epoch;
  let answerReconciled = false;
  const tick = async () => {
    if (epoch !== state.epoch || pollEpoch !== state.pollEpoch) return;
    try {
      const turn = await api(`${turnPath(sessionId, turnId)}/status`);
      if (epoch !== state.epoch || pollEpoch !== state.pollEpoch) return;
      const completed = terminal(turn);
      const durable = state.durableTurnIds.has(turnId) || turn.submitted_attachment_ids !== undefined;
      if (completed) {
        const submittedHere = state.submission?.body.turn_id === turnId;
        if (submittedHere && durable) state.submission = null;
        element("retry-turn").hidden = true;
        showError(durable ? null : turn.error);
        try {
          await refreshCurrentSession(sessionId, epoch, submittedHere, pollEpoch, turn);
        } catch (error) {
          if (epoch !== state.epoch || pollEpoch !== state.pollEpoch) return;
          state.activeTurn = null;
          mergeTurn(turn);
          showError(error);
        }
        if (epoch !== state.epoch || pollEpoch !== state.pollEpoch) return;
        if (submittedHere && !durable) rejectSubmission();
        stopPolling();
        renderExecution();
        saveConveniences();
        return;
      }
      state.activeTurn = turn;
      if (!mergeTurn(turn)) renderExecution();
      saveConveniences();
      if (durable && !element("retry-turn").hidden) element("retry-turn").hidden = true;
      showError(null);
      const addRecent = durable && !state.session?.conversation_title;
      const answered = !answerReconciled && (turn.preparation_answers?.length || turn.preparation_action
        || state.submission?.body.clarification_choice && turn.run_id);
      if (answered || addRecent) {
        // Reconcile question eligibility and the conversation title while work continues.
        try {
          await refreshCurrentSession(sessionId, epoch, addRecent, pollEpoch);
          answerReconciled ||= Boolean(answered);
        } catch (error) {
          if (epoch === state.epoch && pollEpoch === state.pollEpoch) showError(error);
        }
        if (epoch !== state.epoch || pollEpoch !== state.pollEpoch) return;
      }
    } catch (error) {
      if (epoch !== state.epoch || pollEpoch !== state.pollEpoch) return;
      showError(error);
      if (state.submission) element("retry-turn").hidden = false;
      if (error.status && error.status !== 503) {
        stopPolling();
        if (!state.durableTurnIds.has(turnId)) {
          state.activeTurn = null;
          renderHistory();
          element("turn-status").textContent = uiMessage(state.session?.language, state.submission
            ? "attachment.unknownSubmission"
            : "attachment.missingSubmission");
          updateControls();
          saveConveniences();
        }
        return;
      }
    }
    state.timer = setTimeout(tick, state.durableTurnIds.has(turnId) ? POLL_INTERVAL_MS : 150);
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
    if (state.session?.session_id !== sessionId) {
      setComposerDraft("");
      restoreModelConfiguration(view, readConveniences());
    }
    state.attachmentSession = null;
    state.revision = null;
    state.scientificFiles.clear();
    const saved = state.submission?.sessionId === sessionId ? state.submission : readConveniences().submission;
    state.submission = saved?.sessionId === sessionId && typeof saved.body?.turn_id === "string"
      && typeof saved.body.utterance === "string" && Array.isArray(saved.files)
      && !view.turns.some(turn => turn.turn_id === saved.body.turn_id)
      ? Object.freeze({...saved, body: Object.freeze(saved.body)}) : null;
    element("retry-turn").hidden = true;
    state.activeTurn = view.turns.findLast(turn => !terminal(turn) &&
      (turn.profile_id || turn.utterance || turn.rerun_revision_id || turn.preparation_task_id)) || null;
    // A locally submitted receipt may still be waiting for durable capture.
    const pendingId = !state.submission?.rejected && (state.submission?.body.turn_id || resumeTurnId);
    if (!state.activeTurn && pendingId && !view.turns.some(turn => turn.turn_id === pendingId)) {
      state.activeTurn = { session_id: sessionId, turn_id: pendingId, status: "submitting", steps: [] };
    }
    displaySession(view, preferredRevisionId, addRecent);
    if (state.activeTurn) {
      renderExecution();
      watchTurn(sessionId, state.activeTurn.turn_id);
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
  if (!state.activeTurn) {
    state.activeTurn = { session_id: submission.sessionId, turn_id: submission.body.turn_id, status: "submitting", steps: [] };
    renderHistory();
  }
  element("retry-turn").hidden = true;
  showError(null);
  renderExecution();
  try {
    await api(`${sessionPath(submission.sessionId)}/turns`, "POST", submission.body);
    if (epoch !== state.epoch) return;
    watchTurn(submission.sessionId, submission.body.turn_id);
  } catch (error) {
    if (epoch !== state.epoch) return;
    showError(error);
    if (!error.status || error.status >= 500) {
      element("retry-turn").hidden = false;
      watchTurn(submission.sessionId, submission.body.turn_id);
    } else {
      state.activeTurn = null;
      try { await refreshCurrentSession(submission.sessionId, epoch); } catch (_) {}
      if (epoch === state.epoch) rejectSubmission();
    }
  } finally {
    if (epoch === state.epoch) {
      state.posting = false;
      renderExecution();
      saveConveniences();
    }
  }
}

function renderSelectedResults() {
  const selected = element("selected-result-inputs");
  selected.replaceChildren(...(state.selectedResults || []).map(identity => {
    const item = document.createElement("li"), remove = document.createElement("button");
    const name = resultLabel(identity.revision_id) + " · " + identity.output_name;
    remove.type = "button"; remove.className = "secondary";
    bindMessage(remove, "attachment.remove", state.session?.language);
    bindMessageLabel(remove, "attachment.removeSelected", state.session?.language, {name});
    remove.addEventListener("click", () => {
      state.selectedResults = state.selectedResults.filter(result => result !== identity);
      renderHistory(); inputContext(); element("utterance").focus();
    });
    item.append(document.createTextNode(name), remove); return item;
  }));
  selected.hidden = !selected.childElementCount;
}

function inputContext() {
  // Repeat the operator-admitted display label without deriving scientific context.
  const choice = element("input-choice").selectedOptions[0];
  const resources = [...selectedResourceIds().map((id) => state.resources.find((choice) => choice.resource_id === id)),
    ...state.attachments.filter((a) => a.resource && a.resource.input_type === "h5ad").map((a) => a.resource)];
  const multiple = resources.length > 1 || state.selectedResourceIds.length > 0;
  const context = [selectedResourceIds().length ? uiMessage(state.session?.language, "attachment.registeredInputs") : "",
    choice?.value ? choice.textContent : ""].filter(Boolean);
  renderSelectedResults();
  element("selected-input-context").textContent = context.join(" · ");
  element("selected-input-context").hidden = !context.length;
  const fragments = selectedResourceType() === "external_fragments";
  const bam = selectedResourceType() === "bam";
  const fastq = selectedResourceType() === "fastq";
  const configuredDefaults = state.inputSets.filter((item) => item.fragments_default === true);
  const bamDefaults = state.inputSets.filter((item) => item.bam_default === true);
  const fastqDefaults = state.inputSets.filter((item) => item.fastq_default === true);
  element("input-choice").options[0].textContent = fragments
    ? configuredDefaults.length === 1 ? chromeMessage("attachment.fragmentDefault") : chromeMessage("attachment.fragmentChoice")
    : bam ? bamDefaults.length === 1 ? chromeMessage("attachment.bamDefault") : chromeMessage("attachment.bamChoice")
      : fastq ? fastqDefaults.length === 1 ? chromeMessage("attachment.fastqDefault") : chromeMessage("attachment.fastqChoice")
        : chromeMessage("attachment.noStructuredInputs");
  element("input-choice-help").textContent = fragments
    ? chromeMessage("attachment.fragmentHelp")
    : bam ? chromeMessage("attachment.bamHelp")
      : fastq ? chromeMessage("attachment.fastqHelp")
        : multiple ? uiMessage(state.session?.language, "attachment.inputRoles")
          : chromeMessage("attachment.configuredHint");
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
    bindMessage(remove, "attachment.remove", state.session?.language);
    bindMessageLabel(remove, "attachment.removeSelected", state.session?.language, {name: resource.label});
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
  bindMessage(none, "attachment.noUploadedInputSelected", state.session?.language);
  element("resource-choice").replaceChildren(none, ...state.resources.map((choice) => {
    const option = document.createElement("option");
    option.value = choice.resource_id;
    const roleId = {external_fragments: choice.has_source_index === true ? "attachment.indexedFragments" : "attachment.fragments",
      fastq: "attachment.fastqLibrary", groups: "attachment.cellGroups"}[choice.input_type];
    bindLocaleText(option, state.session?.language, locale => uiMessage(locale, "attachment.fileRegistered",
      {name: choice.label, role: roleId ? uiMessage(locale, roleId) : choice.input_type === "bam" ? "BAM" : "H5AD"}));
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
    bindMessage(element("upload-limit"), !state.resourcesEnabled ? "attachment.serverUploadsDisabled"
      : state.uploadMaxBytes ? "attachment.fileLimits" : "attachment.fileCountLimit", state.session?.language,
      {size: formatBytes(state.uploadMaxBytes)});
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
    uploadStatus(uiMessage(state.session?.language, state.resourcesEnabled
      ? "attachment.help"
      : "attachment.unavailable"));
  } catch (error) {
    state.resourcesEnabled = false;
    state.resources = [];
    state.selectedResourceIds = [];
    state.fastqMembers = [];
    renderFastqMembers();
    renderResources();
    uploadStatus(`${error.code}: ${publicErrorMessage(error)}`, true);
  }
}

function clearPendingUpload(keepFile = false) {
  const upload = state.upload;
  state.upload = null;
  if (upload && upload.request) upload.request.abort();
  if (!keepFile) element("chat-files").value = "";
  element("upload-index").value = "";
  element("upload-progress").hidden = true;
  uploadStatus(chromeMessage("attachment.emptyQueue"));
  updateControls();
}

function renderUploadType() {
  element("reference-taxon-field").hidden = !state.referenceQuestion?.preparation_question.needs_taxonomy_id;
  const type = referenceUploadKind(state.referenceQuestion)?.[0] || element("upload-type").value;
  const fasta = type === "fasta", fragments = type === "external_fragments", fastq = type === "fastq";
  element("declared-transfer").hidden = !(state.referenceQuestion || fasta || state.upload || element("advanced-uploads").open);
  element("upload-index-fields").hidden = !(fragments || fasta);
  document.querySelector('label[for="upload-index"]').textContent = fasta ? chromeMessage("attachment.fastaIndex") : chromeMessage("attachment.pairedTbiIndexOptional");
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
    text.textContent = chromeMessage("attachment.memberIdentity", {name: member.label, library: facts.library_id, role: facts.role, lane: facts.lane || chromeMessage("attachment.unspecified"), chunk: facts.chunk});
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
  fastqCollectionStatus(chromeMessage("attachment.checking"));
  updateControls();
  try {
    const collection = await api("/uploads/fastq-collections", "POST", completion.body);
    if (state.fastqCompletion !== completion) return;
    state.resources = [...state.resources.filter((choice) => choice.resource_id !== collection.resource_id), collection];
    state.fastqCompletion = null;
    const selected = renderResources(collection.resource_id);
    fastqCollectionStatus(selected
      ? chromeMessage("attachment.libraryReady", {name: collection.label})
      : chromeMessage("attachment.libraryUnselected", {name: collection.label}));
    if (!selected) uploadStatus(chromeMessage("attachment.libraryUnselected", {name: collection.label}));
  } catch (error) {
    if (state.fastqCompletion !== completion) return;
    completion.pending = false;
    fastqCollectionStatus(`${error.code || "COLLECTION_FAILED"}: ${publicErrorMessage(error)}`, true);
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
      if (state.upload !== upload) return;
      const bar = element("upload-progress");
      const measured = event.lengthComputable && measuredProgress(event.loaded, event.total, displayLocale());
      if (!measured) {
        bar.removeAttribute("value");
        uploadStatus(chromeMessage("attachment.uploadStart", {file: upload.file.name}));
        return;
      }
      bar.max = event.total;
      bar.value = event.loaded;
      const status = measured.fraction === 1 ? chromeMessage("attachment.registering")
        : chromeMessage("attachment.uploadStart", {file: upload.file.name});
      uploadStatus(`${status} · ${measured.quantity} · ${measured.percent}`);
    });
    request.onload = () => {
      const data = request.response;
      if (request.status < 200 || request.status >= 300) {
        const error = data && data.error;
        reject(new ApiError(error && error.code || "UPLOAD_FAILED", error && error.message || chromeMessage("attachment.registrationFailed"), request.status));
      } else if (!data || typeof data.resource_id !== "string" || typeof data.label !== "string" || data.input_type !== upload.inputType || data.status !== "registered") {
        reject(new ApiError("RESPONSE_UNAVAILABLE", chromeMessage("attachment.unreadable")));
      } else {
        resolve(data);
      }
    };
    const interrupted = () => reject(new ApiError("UPLOAD_INTERRUPTED", chromeMessage("attachment.interrupted")));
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
  element("upload-progress").removeAttribute("value");
  uploadStatus(chromeMessage("attachment.uploadStart", {file: upload.file.name}));
  updateControls();
  try {
    const sessionId = state.session && state.session.session_id;
    let referencePending = null;
    if (upload.referenceQuestion) {
      const turn = upload.referenceQuestion;
      if (sessionId !== turn.session_id) throw new Error(chromeMessage("attachment.reopenReference"));
      referencePending = (await api(`${sessionPath(sessionId)}/reference-prerequisite`)).pending;
      if (!referencePending || referencePending.origin_turn_id !== turn.preparation_question.reference_upload
          || referencePending.expected_generation !== turn.base_generation) {
        throw new Error(chromeMessage("attachment.changedReference"));
      }
    }
    const resource = await transferUpload(upload);
    if (upload.referenceQuestion) {
      uploadStatus(chromeMessage("attachment.verifyReference"));
      const installed = await api(`${sessionPath(sessionId)}/reference-prerequisite`, "POST", {
        resource_id: resource.resource_id, expected_generation: referencePending.expected_generation,
        origin_turn_id: referencePending.origin_turn_id, ...(referencePending.needs_taxonomy_id && element("reference-taxon").value ? {taxonomy_id: Number(element("reference-taxon").value)} : {}) });
      if (state.upload !== upload) return;
      state.upload = null;
      element("chat-files").value = "";
      element("upload-index").value = "";
      element("upload-progress").hidden = true;
      closeConversationDialog(element("attachment-dialog"));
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
      uploadStatus(chromeMessage("attachment.memberReady", {name: resource.label}), false, true);
    } else {
      const selected = renderResources(resource.resource_id);
      uploadStatus(selected
        ? chromeMessage("attachment.registered", {name: resource.label})
        : chromeMessage("attachment.registeredUnselected", {name: resource.label}), false, true);
    }
  } catch (error) {
    if (state.upload !== upload) return;
    upload.status = "failed";
    element("upload-progress").hidden = true;
    uploadStatus(`${error.code || "UPLOAD_FAILED"}: ${publicErrorMessage(error)}`, true);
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
  uploadStatus(chromeMessage("attachment.fileSelected", {file: file.name + " · " + formatBytes(file.size)}));
  renderUploadType();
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
  uploadStatus(chromeMessage("attachment.sourceSelected", {files: [upload.file.name, index?.name].filter(Boolean).join(" + ")}));
  updateControls();
}
element("upload-index").addEventListener("change", () => changePairedIndex(element("upload-index").files[0] || null));
element("clear-upload-index").addEventListener("click", () => {
  element("upload-index").value = "";
  changePairedIndex(null);
});
element("upload-file-button").addEventListener("click", () => state.upload ? uploadSelectedFile() : uploadDraftFiles());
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

const appearanceButton = element("appearance");
appearanceButton.addEventListener("mousedown", event => {
  if (event.button === 0 && document.activeElement === element("utterance")) event.preventDefault();
});
let resumeColorFeedback;
appearanceButton.addEventListener("click", () => {
  const root = document.documentElement;
  const theme = root.dataset.theme === "light" ? "dark" : "light";
  cancelAnimationFrame(resumeColorFeedback);
  root.classList.add("switching-theme");
  root.dataset.theme = theme;
  try { localStorage.setItem(THEME_KEY, theme); } catch (_) {}
  labelAppearance(root.lang);
  // Let the new palette paint before restoring normal hover transitions.
  resumeColorFeedback = requestAnimationFrame(() => {
    resumeColorFeedback = requestAnimationFrame(() => root.classList.remove("switching-theme"));
  });
});

const languageToggle = element("language-toggle");
const languageMenu = element("language-menu");
const modelChoice = element("model-choice");
const modelMenu = element("model-menu");
const modelControl = modelChoice.closest(".toolbar-model");
const modelOptions = element("model-options");
const modelReasoning = element("model-reasoning");
const modelEfforts = element("model-efforts");
const modelProviderNames = {openai: "OpenAI", groq: "Groq", openrouter: "OpenRouter", alibaba: "Alibaba Cloud"};
const reasoningLabels = {
  none: "reasoning.none", low: "reasoning.low", medium: "reasoning.medium",
  high: "reasoning.high", xhigh: "reasoning.xhigh", max: "reasoning.max",
};

function selectedModelConfiguration() {
  const profile_id = modelChoice.value;
  const effort = state.reasoningEfforts.get(profile_id);
  return effort && !modelReasoning.hidden ? {profile_id, reasoning_effort: effort} : {profile_id};
}

function restoreModelConfiguration(view, conveniences) {
  const preferences = new Map(view.turns.filter(turn => turn.profile_id)
    .map(turn => [turn.profile_id, turn.reasoning_effort]));
  if (conveniences?.sessionId === view.session_id) {
    for (const [profile, effort] of Object.entries(conveniences.reasoningEfforts || {})) {
      preferences.set(profile, effort);
    }
  }
  state.reasoningEfforts.clear();
  for (const choice of state.models) {
    const effort = preferences.get(choice.profile_id);
    if (choice.reasoning_efforts?.includes(effort)) state.reasoningEfforts.set(choice.profile_id, effort);
  }
  const last = [...view.turns].reverse().find(turn => turn.profile_id);
  const profile = conveniences?.sessionId === view.session_id && conveniences.profileId || last?.profile_id;
  selectModel(state.models.find(choice => choice.profile_id === profile)
    || state.models.find(choice => choice.is_default) || state.models[0]);
}

function modelProviderName(id) {
  if (Object.hasOwn(modelProviderNames, id)) return modelProviderNames[id];
  return id.replace(/[-_]+/g, " ").replace(/\b[a-z]/g, letter => letter.toUpperCase()).trim();
}

function selectModel(choice) {
  modelChoice.value = choice?.profile_id || "";
  const label = element("model-value");
  if (choice) {
    delete label.dataset.presentationText;
    label.textContent = choice.display_label;
    modelChoice.title = `${choice.display_label} · ${modelProviderName(choice.provider_id)} · ${choice.model_id}`;
  } else {
    bindMessage(label, "error.modelUnavailable", state.session?.language);
    modelChoice.title = "";
  }
  for (const option of modelOptions.querySelectorAll("button")) {
    option.setAttribute("aria-checked", String(option.value === modelChoice.value));
  }
  const efforts = choice?.reasoning_efforts || [];
  modelReasoning.hidden = !efforts.length;
  modelEfforts.replaceChildren(...efforts.map(effort => {
    const option = document.createElement("button");
    option.type = "button";
    option.tabIndex = -1;
    option.setAttribute("role", "menuitemradio");
    option.value = effort;
    return bindMessage(option, reasoningLabels[effort], state.session?.language);
  }));
  updateModelEffort(state.reasoningEfforts.get(modelChoice.value) || choice?.default_reasoning_effort);
}

function updateModelEffort(effort) {
  const value = element("model-effort-value");
  value.hidden = modelReasoning.hidden;
  if (value.hidden) {
    delete value.dataset.presentationText;
    value.textContent = "";
  } else {
    bindMessage(value, reasoningLabels[effort], state.session?.language);
  }
  for (const option of modelEfforts.children) {
    option.setAttribute("aria-checked", String(option.value === effort));
  }
  positionModelMenu();
}

function renderModelChoices(savedProfileId) {
  const groups = new Map();
  for (const choice of state.models) {
    const id = choice.provider_id;
    let group = groups.get(id);
    if (!group) {
      group = document.createElement("div");
      group.setAttribute("role", "group");
      const heading = document.createElement("span");
      heading.id = `model-provider-${id}`;
      heading.className = "model-provider";
      heading.textContent = modelProviderName(id);
      group.setAttribute("aria-labelledby", heading.id);
      group.append(heading);
      groups.set(id, group);
    }
    const option = document.createElement("button");
    option.type = "button";
    option.value = choice.profile_id;
    option.tabIndex = -1;
    option.setAttribute("role", "menuitemradio");
    const label = document.createElement("span");
    label.textContent = choice.display_label;
    if (choice.is_default) {
      const indicator = document.createElement("span");
      indicator.className = "model-default";
      label.append(" — ", bindMessage(indicator, "native.default", state.session?.language));
    }
    option.append(label);
    group.append(option);
  }
  modelOptions.replaceChildren(...groups.values());
  modelChoice.disabled = !state.models.length;
  selectModel(state.models.find(choice => choice.profile_id === savedProfileId)
    || state.models.find(choice => choice.is_default) || state.models[0]);
}

function positionToolbarPopover(menu) {
  // Keep the menu aligned to the trigger unless its leading edge needs room.
  menu.style.insetInlineEnd = "";
  const {left, right} = menu.getBoundingClientRect();
  if (left < 12) menu.style.insetInlineEnd = `${left - 12}px`;
  else if (right > innerWidth - 12) menu.style.insetInlineEnd = `${right - innerWidth + 12}px`;
}

function positionModelMenu() {
  if (!modelMenu.hidden) positionToolbarPopover(modelMenu);
}

function closeModelMenu(restoreFocus) {
  if (modelMenu.hidden) return;
  modelChoice.setAttribute("aria-expanded", "false");
  if (restoreFocus) modelChoice.focus({preventScroll: true});
  modelMenu.hidden = true;
}

function openModelMenu(key) {
  dismissRecent(false);
  closeLanguageMenu(false);
  modelMenu.hidden = false;
  modelChoice.setAttribute("aria-expanded", "true");
  positionModelMenu();
  const options = modelOptions.querySelectorAll("button");
  const option = key === "ArrowDown" ? options[0] : key === "ArrowUp" ? options[options.length - 1]
    : modelOptions.querySelector('[aria-checked="true"]');
  option?.focus();
}

function navigateToolbarMenu(event, closeMenu, selector = '[role="menuitemradio"]') {
  const options = Array.from(event.currentTarget.querySelectorAll(selector)).filter(option => !option.disabled);
  if (event.key === "Escape") {
    closeMenu(true);
    event.preventDefault();
    return;
  }
  if (!options.length) return;
  const index = options.indexOf(document.activeElement);
  switch (event.key) {
    case "ArrowDown": options[(index + 1) % options.length].focus(); break;
    case "ArrowUp": options[(index + options.length - 1) % options.length].focus(); break;
    case "Home": options[0].focus(); break;
    case "End": options.at(-1).focus(); break;
    default: {
      if (event.key.length !== 1 || event.key === " " || event.ctrlKey || event.altKey || event.metaKey) return;
      const menu = event.currentTarget;
      const now = performance.now();
      menu.search = (now - menu.searchAt < 500 ? menu.search : "") + event.key.toLocaleLowerCase();
      menu.searchAt = now;
      const ordered = [...options.slice(index + 1), ...options.slice(0, index + 1)];
      ordered.find(option => option.textContent.trim().toLocaleLowerCase().startsWith(menu.search))?.focus();
    }
  }
  event.preventDefault();
}

function installSelectionMenus() {
  // The select still owns the values, validation and existing change handler.
  // Small screens and touch input keep the platform's picker.
  const wide = matchMedia("(min-width: 901px)");
  const touch = matchMedia("(pointer: coarse)");
  const menu = document.createElement("div");
  menu.id = "selection-menu";
  menu.hidden = true;
  menu.setAttribute("role", "menu");
  document.body.append(menu);
  let active = null;

  function close(returnFocus = false) {
    if (!active) return;
    const {trigger} = active;
    active = null;
    trigger.setAttribute("aria-expanded", "false");
    menu.hidden = true;
    if (returnFocus) trigger.focus({preventScroll: true});
  }

  function position() {
    if (!active) return;
    const anchor = active.trigger.getBoundingClientRect();
    const below = innerHeight - anchor.bottom - 18;
    const above = anchor.top - 18;
    const placeAbove = below < 180 && above > below;
    const minimum = active.select.dataset.selectionMenu === "navigation" ? anchor.width : Math.max(anchor.width, 160);
    menu.style.minWidth = `${Math.min(minimum, innerWidth - 24)}px`;
    menu.style.maxHeight = `${Math.max(72, placeAbove ? above : below)}px`;
    const width = menu.getBoundingClientRect().width;
    menu.style.left = `${Math.max(12, Math.min(anchor.left, innerWidth - width - 12))}px`;
    menu.style.top = `${placeAbove ? anchor.top - menu.offsetHeight - 6 : anchor.bottom + 6}px`;
  }

  const optionDisabled = option => option.disabled || (option.parentElement.tagName === "OPTGROUP" && option.parentElement.disabled);
  const menuKey = select => JSON.stringify([select.value, Array.from(select.options, option =>
    [option.value, option.label, option.lang, optionDisabled(option)])]);

  function renderOptionLabel(label, option, expanded = false) {
    const primary = document.createElement("span");
    primary.className = "selection-primary";
    primary.textContent = option?.dataset.selectionPrimary || option?.label || "";
    label.replaceChildren(primary);
    const detail = option?.dataset.selectionSecondary;
    if (detail) {
      const secondary = document.createElement("span");
      secondary.className = "selection-secondary";
      secondary.textContent = detail;
      label.append(secondary);
    }
    if (expanded && option?.dataset.selectionDescription) {
      const title = document.createElement("span");
      title.className = "selection-description";
      title.textContent = option.dataset.selectionDescription;
      label.append(title);
    }
    if (option?.hasAttribute("lang")) label.lang = option.lang;
    else label.removeAttribute("lang");
  }

  function open(control, key) {
    close();
    dismissRecent(false);
    closeLanguageMenu(false);
    closeModelMenu(false);
    const {select, trigger} = control;
    active = control;
    control.menuKey = menuKey(select);
    menu.search = "";
    menu.searchAt = 0;
    menu.setAttribute("aria-label", trigger.getAttribute("aria-label"));
    menu.replaceChildren(...Array.from(select.options, option => {
      const item = document.createElement("button");
      item.type = "button";
      item.tabIndex = -1;
      item.value = option.value;
      item.setAttribute("role", "menuitemradio");
      item.setAttribute("aria-checked", String(option.selected));
      const label = document.createElement("span");
      label.className = "selection-label";
      renderOptionLabel(label, option, true);
      item.append(label);
      item.setAttribute("aria-label", option.label);
      item.disabled = optionDisabled(option);
      return item;
    }));
    menu.hidden = false;
    trigger.setAttribute("aria-expanded", "true");
    position();
    const choices = Array.from(menu.children).filter(item => !item.disabled);
    const focus = key === "ArrowDown" ? choices[0] : key === "ArrowUp" ? choices.at(-1)
      : choices.find(item => item.getAttribute("aria-checked") === "true") || choices[0];
    focus?.focus({preventScroll: true});
    focus?.scrollIntoView({block: "nearest"});
  }

  const selects = document.querySelectorAll("select[data-selection-menu]");
  for (const select of selects) {
    const trigger = document.createElement("button");
    trigger.type = "button";
    trigger.className = `selection-trigger selection-${select.dataset.selectionMenu}`;
    trigger.setAttribute("aria-haspopup", "menu");
    trigger.setAttribute("aria-controls", menu.id);
    trigger.setAttribute("aria-expanded", "false");
    const text = document.createElement("span");
    text.className = "selection-label";
    trigger.append(text, element("selection-chevron").content.cloneNode(true));
    select.after(trigger);
    const control = {select, trigger};
    select.focusSelection = (options) => (select.hidden ? trigger : select).focus(options);
    select.refreshSelection = () => {
      const useMenu = wide.matches && !touch.matches;
      const previous = document.activeElement;
      const labels = Array.from(select.labels, label => label.textContent.trim());
      const value = select.selectedOptions[0];
      const caption = value?.dataset.selectionPrimary
        ? [value.dataset.selectionPrimary, value.dataset.selectionSecondary].filter(Boolean).join(" · ")
        : value?.label || "";
      renderOptionLabel(text, value);
      trigger.setAttribute("aria-label", [...labels, caption].filter(Boolean).join(" · "));
      trigger.title = caption;
      trigger.disabled = select.disabled || !select.options.length;
      select.hidden = useMenu;
      trigger.hidden = !useMenu;
      if (active === control && (!useMenu || trigger.disabled || control.menuKey !== menuKey(select))) close(useMenu);
      if ((previous === select && useMenu) || (previous === trigger && !useMenu)) {
        select.focusSelection({preventScroll:true});
      }
    };
    new MutationObserver(() => select.refreshSelection()).observe(select, {
      subtree:true, childList:true, characterData:true, attributes:true, attributeFilter:["disabled", "label", "lang", "selected", "value"],
    });
    select.addEventListener("change", select.refreshSelection);
    for (const label of select.labels) label.addEventListener("click", event => {
      if (!select.hidden) return;
      event.preventDefault();
      trigger.focus();
    });
    trigger.addEventListener("click", () => active === control ? close(true) : open(control));
    trigger.addEventListener("keydown", event => {
      if (!["ArrowDown", "ArrowUp"].includes(event.key)) return;
      event.preventDefault();
      open(control, event.key);
    });
  }
  function refresh() {
    for (const select of selects) select.refreshSelection();
  }
  wide.addEventListener("change", refresh);
  touch.addEventListener("change", refresh);
  menu.addEventListener("click", event => {
    const item = event.target.closest('[role="menuitemradio"]');
    if (!active || !item || item.disabled) return;
    const {select} = active;
    close(true);
    const matches = Array.from(select.options).filter(option => option.value === item.value);
    if (select.value === item.value || matches.length !== 1 || optionDisabled(matches[0])) return;
    select.value = item.value;
    select.dispatchEvent(new Event("change", {bubbles:true}));
  });
  menu.addEventListener("keydown", event => {
    if (event.key === "Tab") close(true);
    else navigateToolbarMenu(event, close);
  });
  document.addEventListener("pointerdown", event => {
    if (active && !menu.contains(event.target) && !active.trigger.contains(event.target)) close(false);
  });
  document.addEventListener("focusin", event => {
    if (active && !menu.contains(event.target) && event.target !== active.trigger) close(false);
  });
  window.addEventListener("resize", position);
  window.addEventListener("scroll", event => {
    if (!menu.contains(event.target)) close(false);
  }, true);
  refresh();
}

modelChoice.addEventListener("click", () => modelMenu.hidden ? openModelMenu() : closeModelMenu(true));
modelChoice.addEventListener("keydown", event => {
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    openModelMenu(event.key);
  }
});
modelMenu.addEventListener("click", event => {
  const option = event.target.closest('[role="menuitemradio"]');
  if (!option) return;
  if (modelEfforts.contains(option)) {
    state.reasoningEfforts.set(modelChoice.value, option.value);
    updateModelEffort(option.value);
  } else {
    selectModel(state.models.find(choice => choice.profile_id === option.value));
  }
  saveConveniences();
});
modelMenu.addEventListener("keydown", event => {
  if (event.key === "Tab") closeModelMenu(true);
  else if (modelEfforts.contains(event.target) && ["ArrowLeft", "ArrowRight"].includes(event.key)) {
    const options = Array.from(modelEfforts.children);
    const direction = event.key === "ArrowRight" ? 1 : -1;
    options[(options.indexOf(event.target) + direction + options.length) % options.length].focus();
    event.preventDefault();
  } else navigateToolbarMenu(event, closeModelMenu, "#model-options button, #model-reasoning:not([hidden]) button");
});
modelControl.addEventListener("focusout", event => {
  if (event.relatedTarget && !modelControl.contains(event.relatedTarget)) closeModelMenu(false);
});
document.addEventListener("click", event => {
  if (!modelMenu.hidden && !modelControl.contains(event.target)) {
    closeModelMenu(document.activeElement === document.body || modelMenu.contains(document.activeElement));
  }
});
window.addEventListener("resize", positionModelMenu);

function refreshSessionChrome(language) {
  localizeChrome(language, true);
  inputContext();
  renderRevisionHistory();
  element("result-method").textContent = uiMessage(language, "results.title");
  if (state.revision) renderRevisionContext(state.revision);
  else if (!state.viewedRevisionId) element("scientific-empty").textContent = uiMessage(language, "results.empty");
}
function refreshLocalePreference() {
  refreshSessionChrome(state.session?.language);
  renderHistory({presentationOnly: true});
  if (element("turn-history-dialog").open) renderTurnRecords();
  renderExecution();
  for (const option of languageMenu.children) {
    option.setAttribute("aria-checked", String(option.value === (manualLocale || "")));
  }
}
function closeLanguageMenu(restoreFocus) {
  languageMenu.hidden = true;
  languageToggle.setAttribute("aria-expanded", "false");
  if (restoreFocus) languageToggle.focus({preventScroll: true});
}
function openLanguageMenu() {
  dismissRecent(false);
  closeModelMenu(false);
  languageMenu.hidden = false;
  languageToggle.setAttribute("aria-expanded", "true");
  languageMenu.querySelector('[aria-checked="true"]').focus();
}
function installedMenuLocales() {
  const preferred = Object.keys(nativeNames);
  const rank = tag => preferred.includes(tag) ? preferred.indexOf(tag) : preferred.length;
  return Object.keys(UI_CATALOG).sort((a, b) => rank(a) - rank(b));
}
for (const tag of ["", ...installedMenuLocales()]) {
  const option = document.createElement("button");
  option.type = "button";
  option.value = tag;
  option.tabIndex = -1;
  option.setAttribute("role", "menuitemradio");
  option.setAttribute("aria-checked", String(tag === (manualLocale || "")));
  if (tag) {
    option.lang = tag;
    option.textContent = nativeLocaleName(tag);
  } else bindMessage(option, "toolbar.automatic", state.session?.language);
  languageMenu.append(option);
}
languageToggle.addEventListener("click", () => languageMenu.hidden ? openLanguageMenu() : closeLanguageMenu(true));
languageToggle.addEventListener("keydown", event => {
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    openLanguageMenu();
  }
});
languageMenu.addEventListener("click", event => {
  const option = event.target.closest('[role="menuitemradio"]');
  if (!option || !saveLocalePreference(option.value)) return;
  refreshLocalePreference();
  closeLanguageMenu(true);
});
languageMenu.addEventListener("keydown", event => navigateToolbarMenu(event, closeLanguageMenu));
languageToggle.parentElement.addEventListener("focusout", event => {
  if (event.relatedTarget && !languageToggle.parentElement.contains(event.relatedTarget)) closeLanguageMenu(false);
});
document.addEventListener("click", event => {
  if (!languageMenu.hidden && !languageToggle.parentElement.contains(event.target)) {
    closeLanguageMenu(document.activeElement === document.body || languageMenu.contains(document.activeElement));
  }
});

const recentMenu = element("recent-menu");
const recentContent = recentMenu.querySelector(".recent-content");
const recentToggle = element("recent-toggle");
const recentList = element("recent-sessions");
recentMenu.addEventListener("toggle", () => {
  recentContent.inert = !recentMenu.open;
  if (recentMenu.open) {
    closeModelMenu(false);
    closeLanguageMenu(false);
    positionToolbarPopover(recentContent);
  } else element("recent-by-id").open = false;
});
function dismissRecent(returnFocus) {
  if (!recentMenu.open) return;
  recentMenu.open = false;
  recentContent.inert = true;
  if (returnFocus) recentToggle.focus({ preventScroll: true });
}
recentToggle.addEventListener("keydown", event => {
  if (!["ArrowDown", "ArrowUp"].includes(event.key)) return;
  event.preventDefault();
  recentMenu.open = true;
  recentContent.inert = false;
  const rows = recentList.querySelectorAll("button:enabled");
  (event.key === "ArrowDown" ? rows[0] : rows[rows.length - 1])?.focus();
});
recentList.addEventListener("keydown", event => navigateToolbarMenu(event, dismissRecent));
recentList.addEventListener("focusin", event => {
  for (const button of recentList.children) button.tabIndex = button === event.target ? 0 : -1;
});
window.addEventListener("resize", () => {
  if (recentMenu.open) positionToolbarPopover(recentContent);
});
document.addEventListener("pointerdown", event => {
  if (!languageToggle.parentElement.contains(event.target) && !languageMenu.hidden) closeLanguageMenu(false);
  if (!recentMenu.contains(event.target)) dismissRecent(false);
});
recentMenu.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && recentMenu.open) {
    event.preventDefault();
    dismissRecent(true);
  }
});
document.addEventListener("click", (event) => {
  if (!recentMenu.contains(event.target)) dismissRecent(document.activeElement === document.body || recentMenu.contains(document.activeElement));
});
recentMenu.addEventListener("focusout", (event) => {
  if (event.relatedTarget && !recentMenu.contains(event.relatedTarget)) dismissRecent(false);
});

element("new-session").addEventListener("click", () => createSession());
recentList.addEventListener("click", event => {
  const option = event.target.closest('[role="menuitemradio"]');
  if (option && !option.disabled) {
    dismissRecent(true);
    if (option.value !== state.session?.session_id) openSession(option.value, "", null, true);
  }
});
element("clear-recent-sessions").addEventListener("click", () => {
  dismissRecent(true);
  writeRecentSessions([]);
  renderRecentSessions();
});
window.addEventListener("storage", (event) => {
  if (event.key === RECENT_SESSIONS_KEY || event.key === null) renderRecentSessions();
  if (event.key === UI_LOCALE_KEY || event.key === null) {
    const saved = readLocalePreference();
    if (saved !== manualLocale) {
      manualLocale = saved;
      refreshLocalePreference();
    }
  }
});
async function loadEarlierTurns() {
  if (!state.session || !state.session.turns.length) return;
  const button = element("history-notice"), sessionId = state.session.session_id, epoch = state.epoch;
  button.disabled = true;
  try {
    const first = state.session.turns[0].turn_id;
    const page = await api(`${sessionPath(sessionId)}?before_turn_id=${encodeURIComponent(first)}`);
    if (epoch !== state.epoch) return false;
    const existing = new Set(state.session.turns.map((turn) => turn.turn_id));
    state.session = {...state.session, turns: [...page.turns.filter((turn) => !existing.has(turn.turn_id)), ...state.session.turns],
      history_truncated: page.history_truncated};
    button.hidden = !page.history_truncated;
    const history = element("conversation-history");
    const anchor = Array.from(history.children).find(node => node.dataset.turnId &&
      node.getBoundingClientRect().bottom > history.getBoundingClientRect().top);
    const offset = anchor?.getBoundingClientRect().top;
    renderHistory();
    const restored = anchor && Array.from(history.children).find(node => node.dataset.turnId === anchor.dataset.turnId);
    if (restored) history.scrollTop += restored.getBoundingClientRect().top - offset;
    if (button.hidden && document.activeElement === document.body) history.focus({preventScroll: true});
    return state.session.turns[0]?.turn_id !== first;
  } catch (error) {
    if (epoch === state.epoch) {
      showError(error);
      if (element("turn-history-dialog").open) {
        const note = document.createElement("li"); note.className = "turn-error"; note.setAttribute("role", "alert");
        note.textContent = publicErrorMessage(error); element("turn-records").prepend(note);
      }
    }
    return false;
  } finally { button.disabled = false; }
}
element("history-notice").addEventListener("click", loadEarlierTurns);

function renderTurnRecords() {
  const list = element("turn-records");
  const focused = document.activeElement.closest("#turn-records details[data-turn-id]")?.dataset.turnId;
  const expanded = new Set(Array.from(list.querySelectorAll("details[open][data-turn-id]"), row => row.dataset.turnId));
  list.replaceChildren(...state.session.turns.map(turn => {
    const language = state.session.language, wording = id => uiMessage(language, id);
    const metadata = document.createElement("details");
    metadata.className = "turn-metadata";
    metadata.dataset.detailKey = "turn-details";
    const metadataLabel = document.createElement("summary");
    metadataLabel.dataset.actionKey = "turn-details";
    const answers = turn.preparation_answers?.map(answer => answer.text || [answer.label,
      typeof answer.value === "object" ? JSON.stringify(answer.value) : answer.value].join(" · ")).join(", ");
    const instruction = turn.utterance || answers || (turn.preparation_action ? wording(preparationActionMessage(turn.preparation_action)) : "") || turn.response?.text || turn.turn_id;
    metadataLabel.textContent = instruction.slice(0, 160);
    metadata.append(metadataLabel);
    const checkpoint = document.createElement("div");
    checkpoint.className = "turn-checkpoint";
    checkpoint.textContent = checkpointText(turn);
    if (turn.response?.kind) checkpoint.append(" · " + turn.response.kind);
    metadata.append(checkpoint);
    if (turn.run_id) {
      const run = document.createElement("div"); run.className = "turn-checkpoint";
      run.textContent = wording("native.runIdentity") + " · " + turn.run_id; metadata.append(run);
    }
    const stepDiagnostics = (turn.steps || []).map(step => step.error_message
      ? [step.error_code, step.error_message].filter(Boolean).join(": ") : "");
    const diagnostics = turnDiagnostics(turn).filter(error => !stepDiagnostics.includes(error));
    if (diagnostics.length) metadata.append(textList(diagnostics));
    if (turn.steps?.length) {
      metadata.append(textList(turn.steps.map((step, index) => [
        stepLabel(step, language), stepStatusText(step.status, wording), stepDiagnostics[index]
      ].filter(Boolean).join(" · "))));
    }
    if (turn.revision_id && terminal(turn)) {
      const result = document.createElement("button");
      result.type = "button"; result.className = "secondary";
      result.textContent = resultLabel(turn.revision_id) + " · " + turn.revision_id;
      result.addEventListener("click", () => { closeConversationDialog(element("turn-history-dialog")); showResult(turn.revision_id); });
      metadata.append(result);
    }
    if (Object.prototype.hasOwnProperty.call(turn, "base_revision_id")) {
      const captured = document.createElement("div");
      captured.className = "turn-checkpoint";
      captured.textContent = uiMessage(language, "conversation.checkpoint", {revision: turn.base_revision_id || wording("selection.none"), generation: turn.base_generation});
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
          `${wording("conversation.resultReference")}: ${wording("conversation.revision")} ${target.revision_id} · ${wording("conversation.output")} ${target.output_name} · ${wording("conversation.subject")} ${target.subject === null ? wording("conversation.noneSpecified") : target.subject}`)));
      } else {
        targets.textContent = wording("conversation.missingTargets");
      }
      metadata.append(targets);
      if (scientific.availability) {
        const explanation = document.createElement("p");
        explanation.textContent = `${wording("conversation.explanation")}: ${scientific.availability}. ${wording("conversation.modelProfile")}`;
        metadata.append(explanation);
      }
      if (scientific.citations?.length) {
        const references = document.createElement("details");
        const label = document.createElement("summary"); label.textContent = wording("conversation.exactCitations");
        references.append(label, evidenceValueNode(scientific.citations)); metadata.append(references);
      }
    }
    metadata.dataset.turnId = turn.turn_id;
    metadata.open = expanded.has(turn.turn_id);
    const item = document.createElement("li");
    item.append(metadata);
    const status = document.createElement("small");
    status.textContent = [statusLabel(wording, turn.status, turn.response?.kind,
      turn.revision_id, turn.run_id, turn.steps), turn.revision_id && terminal(turn) && resultLabel(turn.revision_id)].filter(Boolean).join(" · ");
    item.append(status);
    return item;
  }));
  if (focused) Array.from(list.querySelectorAll("details[data-turn-id]")).find(node => node.dataset.turnId === focused)?.querySelector("summary").focus({preventScroll: true});
  if (!list.children.length) bindMessage(list.appendChild(document.createElement("li")), "conversation.emptyHistory", state.session.language);
}
element("open-history").addEventListener("click", async event => {
  const dialog = element("turn-history-dialog"), session = state.session;
  if (!session) return;
  element("turn-records").replaceChildren();
  openConversationDialog(dialog, event.currentTarget);
  renderTurnRecords();
  while (dialog.open && state.session?.session_id === session.session_id && state.session.history_truncated) {
    if (!await loadEarlierTurns()) break;
    renderTurnRecords();
  }
});
document.querySelectorAll("[data-close-dialog]").forEach(button => button.addEventListener("click", () => closeConversationDialog(button.closest("dialog"))));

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
    setComposerDraft("");
    closeParameters();
    state.selectedResourceIds = [];
    element("resource-choice").value = "";
    element("input-choice").value = "";
    saveResourceSelection(); renderSelectedResources();
    state.reasoningEfforts.clear();
    selectModel(state.models.find(choice => choice.is_default) || state.models[0]);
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
  if (id) {
    dismissRecent(true);
    openSession(id, "", null, true);
  }
});


function selectOptions(select, rows) {
  select.replaceChildren(...rows.map(([value, label, language]) => {
    const option = document.createElement("option"); option.value = value; option.textContent = label;
    if (language !== undefined) option.lang = language;
    return option;
  }));
}

function closeParameters() {
  state.parameterEditor = null;
  state.parameterRequest = null;
  closeConversationDialog(element("parameter-dialog"), () => element("parameter-steps").replaceChildren());
}

function closeContinuation(turnId) {
  state.continuationRevision = null;
  renderHistory();
  const turn = Array.from(element("conversation-history").children).find(node => node.dataset.turnId === turnId);
  turn?.querySelector('[data-action-key="continue-result"]')?.focus({preventScroll: true});
}

async function continueFromResult(revisionId, preserveDraft = false) {
  if (!preserveDraft && state.continuationRevision === revisionId) {
    closeContinuation(document.activeElement.closest(".turn")?.dataset.turnId);
    return true;
  }
  const sessionId = state.session.session_id;
  const previousSelections = state.selectedResults || [];
  if (state.session.active_revision_id !== revisionId) {
    const view = await api(`${sessionPath(sessionId)}/activate`, "POST", {
      turn_id: newTurnId(), revision_id: revisionId, expected_generation: state.session.generation,
    });
    if (state.session?.session_id !== sessionId) return false;
    displaySession(view, revisionId, false, preserveDraft);
  } else {
    displaySession(state.session, revisionId, false, preserveDraft);
  }
  if (!preserveDraft) {
    const options = await refreshRequestOptions(sessionId);
    if (!options || state.session?.session_id !== sessionId || state.session.active_revision_id !== revisionId
        || options.generation !== state.session.generation) return false;
    state.selectedResults = previousSelections.filter(selected => options.results.some(({identity}) =>
      identity.revision_id === selected.revision_id && identity.output_name === selected.output_name
      && identity.accepted_step_sha256 === selected.accepted_step_sha256));
    state.continuationRevision = revisionId;
    renderHistory();
  }
  saveConveniences();
  inputContext();
  showWorkspacePanel("conversation");
  const target = !preserveDraft && element("conversation-history").querySelector(".continuation-outputs input, .continuation-close");
  (target || element("utterance")).focus();
  return true;
}

async function openResultParameters(revisionId, trigger = document.activeElement) {
  const sessionId = state.session.session_id;
  const generation = state.session.generation;
  const pending = state.parameterRequest;
  if (pending?.sessionId === sessionId && pending.revisionId === revisionId && pending.generation === generation) return;
  const request = {sessionId, revisionId, generation};
  state.parameterRequest = request;
  trigger?.setAttribute("aria-busy", "true");
  try {
    const view = await api(`${sessionPath(sessionId)}/revisions/${encodeURIComponent(revisionId)}/parameters`);
    if (state.parameterRequest !== request || state.session?.session_id !== sessionId ||
        state.session.generation !== generation || view.generation !== generation || document.body?.dataset.mode === "native") return;
    showParameters({sessionId, revisionId, generation, steps: view.steps, language: state.session.language}, trigger);
  } catch (error) {
    if (state.parameterRequest === request && state.session?.session_id === sessionId) throw error;
  } finally {
    trigger?.removeAttribute("aria-busy");
    if (state.parameterRequest === request) state.parameterRequest = null;
  }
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
  if (!specs.length) throw new Error(uiMessage(state.session?.language, "attachment.parameterScope"));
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
  const wording = chromeMessage;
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
    parameterDetails(wording("selection.citedObservations"), () => evidence.map((pair) => {
      const observations = [
        [wording("selection.centroidCosine"), pair.centroid_cosine?.toFixed(4) ?? "—"],
        [wording("selection.normalizedGraphWeight"), pair.normalized_graph_weight.toPrecision(3)],
        [wording("selection.umapCentroidDistance"), pair.umap_centroid_distance.toFixed(2)],
      ];
      return node("p", "cluster-observation", `${pair.id} (${pair.groups.join(", ")}) · ${observations.map((row) => row.join(" ")).join(" · ")}`);
    })),
  ];
  const preview = node("p", "cluster-refinement-preview");
  preview.setAttribute("aria-live", "polite");
  const validation = node("p", "cluster-refinement-validation", wording("selection.giveEachGroupADistinctNameAndAt"));
  validation.setAttribute("aria-live", "polite");
  const cards = node("div", "cluster-group-cards");
  const independent = node("div", "cluster-independent");
  const originalRationale = node("div", "cluster-original-rationale");
  form.append(preview, validation, cards, independent, originalRationale);
  const actions = node("div", "cluster-refinement-actions");
  const addGroup = button("selection.newGroup", () => {
    const names = new Set([...sources, ...draft.groups.map((group) => group.name)]);
    let ordinal = 1;
    while (names.has(`${wording("selection.group")} ${ordinal}`)) ordinal++;
    const group = {id: draft.nextId++, name: `${wording("selection.group")} ${ordinal}`, members: []};
    draft.groups.push(group);
    renderGroups(`cluster-name:${group.id}`);
  }, {actionKey: "cluster-create"});
  const restore = button("selection.restoreAgentProposal", () => {
    draft = state.clusterRefinementDraft = createDraft();
    renderGroups("cluster-restore");
  }, {actionKey: "cluster-restore"});
  restore.classList.add("cluster-refinement-restore");
  const accept = node("button", "cluster-refinement-accept");
  accept.type = "submit";
  const skip = button("selection.keepCurrentGrouping", () => submit("skip"), {actionKey: "cluster-skip"});
  skip.classList.add("cluster-refinement-skip");
  if (live) {
    actions.append(addGroup, restore, accept, skip);
    form.append(actions);
  }
  if (review.evidence) {
    const link = node("a", "cluster-evidence-link", wording("selection.downloadReviewedEvidence"));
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
    preview.textContent = `${wording("selection.groups")} ${sources.length} → ${valid ? names.size : "—"} · ${wording(modified ? "selection.researcherEdits" : "selection.agentProposal")} · ${review.grouping_field}`;
    accept.textContent = wording(modified ? "selection.confirmEditedGrouping" : "selection.acceptAgentProposal");
    validation.hidden = valid;
    accept.disabled = !live || !valid || state.posting;
    skip.disabled = !live || state.posting;
    restore.disabled = !live || (!modified && valid) || state.posting;
    addGroup.disabled = !live || draft.groups.some((group) => !group.members.length) || state.posting;
    for (const [group, {name, removeGroup, select, add}] of groupSelects) {
      const label = group.name.trim() || wording("selection.newGroup");
      name.setAttribute("aria-label", `${wording("selection.finalGroupName")} · ${label}`);
      removeGroup.setAttribute("aria-label", `${wording("selection.removeGroup")} · ${label}`);
      select.setAttribute("aria-label", `${wording("selection.chooseAClusterToAddOrMove")} · ${label}`);
      const selected = select.value;
      selectOptions(select, [["", wording("selection.chooseACluster")], ...sources
        .filter((source) => assigned.get(source) !== group)
        .map((source) => {
          const other = assigned.get(source);
          return [source, other ? `${source} · ${other.name.trim() || wording("selection.newGroup")}` : source];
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
        const removeGroup = button("selection.removeGroup", () => {
          draft.groups = draft.groups.filter((other) => other !== group);
          renderGroups("cluster-create");
        });
        header.append(name, removeGroup);
        const select = node("select", "cluster-member-select");
        select.dataset.actionKey = `cluster-select:${group.id}`;
        const add = button("selection.addOrMove", () => {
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
          const remove = button("selection.removeCluster", () => {
            group.members = group.members.filter((member) => member !== source);
            if (!group.members.length) draft.groups = draft.groups.filter((other) => other !== group);
            renderGroups(group.members.length ? `cluster-select:${group.id}` : "cluster-create");
          }, {clusterRemove: source});
          remove.textContent = "×";
          remove.setAttribute("aria-label", `${wording("selection.removeCluster")} ${source}`);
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
        details.append(node("strong", null, wording("selection.agentRationale")), ...rationale(matching));
        card.append(details);
      } else if (group.members.length) {
        card.append(node("p", "cluster-rationale", wording("selection.researcherEditedMembership")));
      }
      cards.append(card);
    }
    const unassigned = sources.filter((source) => !assignments().has(source));
    const chips = node("div", "cluster-chip-list");
    chips.append(...unassigned.map(chip));
    independent.replaceChildren(node("strong", null, wording("selection.independentClusters")),
      unassigned.length ? chips : node("p", "cluster-rationale", wording("selection.none")));
    originalRationale.replaceChildren();
    const archived = review.reasons.filter((reason) => !attached.has(reason));
    if (archived.length) {
      originalRationale.append(parameterDetails(wording("selection.originalAgentRationale"), () => archived.map((reason) => {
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
      ...selectedModelConfiguration(),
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
    caption.lang = "";
    caption.textContent = option.label;
    return caption;
  }
  const name = document.createElement("strong");
  name.lang = "";
  name.textContent = option.name;
  caption.append(name);
  if (option.detail) {
    const detail = document.createElement("span");
    detail.className = "muted small";
    detail.lang = "";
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

function pendingSelection(form, language, submit) {
  const list = document.createElement("ul"), finish = document.createElement("button");
  const selected = new Map();
  finish.type = "submit";
  bindMessage(finish, "selection.finish", language);
  function update() {
    list.replaceChildren();
    for (const [key, item] of selected) {
      const row = document.createElement("li"), remove = document.createElement("button");
      remove.type = "button"; remove.className = "secondary";
      bindMessage(remove, "attachment.remove", language);
      remove.addEventListener("click", () => { selected.delete(key); update(); });
      const caption = typeof item.label === "function"
        ? bindLocaleText(document.createElement("span"), language, item.label) : item.label;
      row.append(caption, " ", remove);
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

function buildSelection(form, spec, wording, submit, tool, language) {
  const pending = pendingSelection(form, language, submit);
  const gwas = tool === "analyze_gwas_enrichment";
  const fields = {cluster: "editor.cluster", category: "selection.category", species: "selection.species"};
  const categories = {shared: "preparation.shared", species_specific: "preparation.speciesSpecific"};
  const controls = spec.fields.map(field => {
    const label = document.createElement("label"), input = document.createElement("select");
    label.append(gwas && Object.hasOwn(fields, field.key) ? bindMessage(document.createElement("span"), fields[field.key], language) : field.label, input);
    form.append(label);
    return {label, input, field};
  });
  const add = document.createElement("button");
  add.type = "button"; add.className = "secondary"; bindMessage(add, "selection.add", language);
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
      selectOptions(input, [["", wording("selection.chooseValue")], ...values.map(value => [value,
        gwas && field.key === "category" && Object.hasOwn(categories, value) ? wording(categories[value]) : field.labels?.[value] || value])]);
      bindMessage(input.options[0], "selection.chooseValue", language);
      if (gwas && field.key === "category") {
        for (const option of input.options) {
          if (Object.hasOwn(categories, option.value)) bindMessage(option, categories[option.value], language);
        }
      }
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

function indexedSelection(form, spec, wording, submit, endpoint, language = document.documentElement.lang) {
  const pending = pendingSelection(form, language, submit);
  const input = document.createElement("input"), search = document.createElement("button");
  const more = document.createElement("button"), results = document.createElement("div");
  results.className = "indexed-results";
  const note = document.createElement("p");
  note.textContent = spec.label;
  input.type = "search"; bindPlaceholder(input, "selection.searchTraits", language); input.maxLength = 200;
  bindMessageLabel(input, "selection.searchTraits", language); input.value = spec.initial_query;
  search.type = more.type = "button";
  search.className = more.className = "secondary";
  bindMessage(search, "selection.search", language); bindMessage(more, "selection.loadMore", language);
  more.hidden = true;
  let generation = 0, next = null, currentQuery = "";
  const scopeName = value => wording(value === "exact" ? "selection.exact" : "selection.includeDescendants");
  const countText = item => [
    [wording("selection.mappedLoci"), item.locus_count],
    [wording("selection.associations"), item.association_count],
    [wording("selection.studies"), item.study_count],
  ].map(([label, count]) => `${label} (${count.toLocaleString(displayLocale(language))})`).join(" · ");
  const fetchCounts = (id, scope) => api(`${endpoint}&identity=${encodeURIComponent(id)}&scope=${scope}`);
  (spec.selected || []).forEach(async item => {
    const key = `${item.id}/${item.scope}`, label = () => `${item.id} · ${scopeName(item.scope)}`;
    pending.add(key, item, label);
    try {
      const measured = await fetchCounts(item.id, item.scope);
      pending.relabel(key, () => `${label()} · ${countText(measured)}`);
    }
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
      if (reset && !data.items.length) results.replaceChildren(bindMessage(document.createElement("span"), "selection.noMatchingTraits", language));
      for (const item of data.items) {
        const row = document.createElement("div"), scope = document.createElement("select");
        const add = document.createElement("button"), caption = document.createElement("span");
        const label = `${item.label} [${item.id}]`;
        selectOptions(scope, [["exact", scopeName("exact")], ["descendants", scopeName("descendants")]]);
        bindMessage(scope.options[0], "selection.exact", language);
        bindMessage(scope.options[1], "selection.includeDescendants", language);
        scope.setAttribute("aria-label", label); scope.value = spec.default_scope;
        add.type = "button"; add.className = "secondary"; bindMessage(add, "selection.add", language);
        let revision = 0, counts;
        async function refreshCounts() {
          const requested = ++revision, selectedScope = scope.value;
          caption.textContent = "";
          add.disabled = true;
          try {
            const measured = selectedScope === "exact" && spec.association_p_max == null
              ? item : await fetchCounts(item.id, selectedScope);
            if (requested !== revision) return;
            counts = measured;
            caption.replaceChildren(bindLocaleText(document.createElement("span"), language, () => countText(measured)), " ");
            add.disabled = false;
          } catch (error) {
            if (requested === revision) caption.textContent = String(publicErrorMessage(error) || error);
          }
        }
        scope.addEventListener("change", refreshCounts);
        add.addEventListener("click", () => {
          const selectedScope = scope.value, measured = counts;
          pending.add(`${item.id}/${selectedScope}`, {id: item.id, scope: selectedScope},
            () => `${label} · ${scopeName(selectedScope)} · ${countText(measured)}`);
        });
        const title = document.createElement("strong");
        title.textContent = label;
        row.append(title, caption, scope, add);
        results.append(row);
        refreshCounts();
      }
    } catch (error) {
      if (sequence === generation) results.textContent = String(publicErrorMessage(error) || error);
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

function requestedParameterControl(option, questionTurnId, caption, language, captionMessage) {
  const wording = (id) => uiMessage(language, id);
  const form = document.createElement("form");
  form.className = "requested-parameter";
  const sessionId = state.session.session_id, generation = state.session.generation;
  const question = {question_turn_id: questionTurnId, handle: option.handle};
  const name = caption || option.member || option.argument;
  const submit = value => {
    if (state.posting || state.session?.session_id !== sessionId || state.session.generation !== generation) return;
    startSubmission({turn_id: newTurnId(), expected_generation: generation, utterance: "",
      ...selectedModelConfiguration(), clarification_choice: question,
      parameter_overrides: [{tool: option.tool, step_id: option.step_id, argument: option.argument, value}]});
  };
  if (option.selection_builder) {
    buildSelection(form, option.selection_builder, wording, submit, option.tool, language);
    return form;
  }
  if (option.indexed_selection) {
    indexedSelection(form, option.indexed_selection, wording, value => submit(option.member ? {[option.member]: value} : value),
      `/sessions/${encodeURIComponent(sessionId)}/turns/${encodeURIComponent(questionTurnId)}/indexed-options?handle=${encodeURIComponent(option.handle)}`, language);
    return form;
  }
  if (option.selection_mapping) {
    form.classList.add("selection-mapping");
    const inputs = option.selection_mapping.map(row => {
      const label = document.createElement("label");
      const input = document.createElement("select");
      label.className = "selection-mapping-row";
      input.required = true;
      selectOptions(input, [["", wording("selection.chooseValue")], ...row.choices.map(choice => [choice.value,
        choice.display_label ?? choice.label, choice.display_label ? resolveLocale(language) : ""])]);
      bindMessage(input.options[0], "selection.chooseValue", language);
      input.value = row.value || "";
      label.append(selectionCaption(row), input); form.append(label);
      return [row.key, input];
    });
    const apply = document.createElement("button");
    apply.type = "submit"; bindMessage(apply, "editor.applyAndContinue", language);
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
      label.append(all, bindMessage(document.createElement("span"), "editor.selectAll", language)); form.append(label);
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
    apply.type = "submit"; bindMessage(apply, "editor.applyAndContinue", language);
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
    apply.dataset.actionKey = `clarification-choice:${option.handle}`;
    if (!type || step.parameters.length !== 1 || step.functions?.length && !step.native_function) {
      apply.className = "secondary";
      apply.type = "button"; bindMessage(apply, "editor.set", language, {name});
      apply.addEventListener("click", () => showParameters({sessionId, generation, question, language, steps: [step]}));
      form.append(apply);
      updateControls();
      return;
    }
    apply.type = "submit"; bindMessage(apply, "editor.applyAndContinue", language);
    const label = document.createElement("label");
    if (captionMessage) label.append(bindMessage(document.createElement("span"), captionMessage, language));
    else label.textContent = readableLabel(name);
    const input = document.createElement(type === "choice" || type === "boolean" ? "select" : "input");
    input.required = true;
    if (type === "choice") selectOptions(input, [["", wording("selection.chooseValue")], ...spec.choices.map((v, i) => [String(i), String(v)])]);
    else if (type === "boolean") selectOptions(input, [["", wording("selection.chooseValue")], ["true", wording("conversation.yes")], ["false", wording("conversation.no")]]);
    else {
      input.type = type === "string" ? "text" : "number";
      input.step = type === "integer" ? "1" : "any";
      if (spec.minimum !== undefined) input.min = spec.minimum;
      if (spec.previous_value !== undefined && spec.previous_value !== null &&
          (spec.minimum === undefined || Number.isFinite(spec.previous_value) && spec.previous_value >= spec.minimum)) {
        input.value = spec.previous_value;
      }
    }
    if (input.tagName === "SELECT") {
      bindMessage(input.options[0], "selection.chooseValue", language);
      if (type === "boolean") {
        bindMessage(input.options[1], "conversation.yes", language);
        bindMessage(input.options[2], "conversation.no", language);
      }
    }
    const error = document.createElement("p");
    error.className = "field-error"; error.id = `answer-error-${questionTurnId}-${option.handle}`;
    error.hidden = true;
    const validation = describeParameterError(input, error);
    label.append(input);
    form.append(label, apply, error);
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      if (element("submit-turn").disabled || state.session?.session_id !== sessionId || state.session.generation !== generation) return;
      try {
        const value = parameterValue({input, typeInput: {value: type}, spec}, language);
        const override = {tool: step.tool, argument: option.argument, value: spec.kwarg ? {[spec.argument]: value} : value};
        if (step.step_id) override.step_id = step.step_id;
        if (step.native_function) override.native_function = step.native_function;
        if (step.port) { override.port = step.port; override.source = step.source; }
        startSubmission({turn_id: newTurnId(), expected_generation: generation, utterance: "",
          ...selectedModelConfiguration(), clarification_choice: question, parameter_overrides: [override]},
          clarificationAnswerText([{value}], wording));
      } catch (failure) {
        validation.show(failure.message);
      }
    });
    updateControls();
  }).catch(() => {
    bindMessage(form, "editor.youCanSupplyThisValueInYourReply", language);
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

function describeParameterError(input, error, helpId = "") {
  const clear = () => {
    input.removeAttribute("aria-invalid");
    if (helpId) input.setAttribute("aria-describedby", helpId);
    else input.removeAttribute("aria-describedby");
    error.textContent = "";
    error.hidden = true;
  };
  const show = (message) => {
    error.textContent = message;
    error.hidden = false;
    input.setAttribute("aria-invalid", "true");
    input.setAttribute("aria-describedby", [helpId, error.id].filter(Boolean).join(" "));
    for (let group = input.closest("details"); group; group = group.parentElement.closest("details")) group.open = true;
    input.focus();
  };
  input.addEventListener("input", clear);
  input.addEventListener("change", clear);
  input.addEventListener("invalid", event => { event.preventDefault(); show(input.validationMessage); });
  return {clear, show};
}

function closeConversationDialog(dialog, clear = () => {}) {
  if (!dialog.open) return;
  dialog.close();
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { clear(); return; }
  // Focus has returned. Keep only the inert surface painted for its exit.
  dialog.inert = true;
  const fade = dialog.animate([{opacity: 1}, {opacity: 0}], {id: "form-exit", duration: 145, easing: "ease-in"});
  fade.finished.then(() => {
    if (!dialog.open) { dialog.inert = false; clear(); }
  }, () => {});
}

function openConversationDialog(dialog, trigger = document.activeElement) {
  state.parameterRequest = null;
  if (dialog.inert) {
    dialog.getAnimations().find(animation => animation.id === "form-exit")?.cancel();
    dialog.inert = false;
  }
  // Native focus return covers stable controls. A transcript refresh can replace its invoking button.
  const turnId = trigger?.closest(".turn")?.dataset.turnId;
  const key = trigger?.dataset.actionKey;
  if (turnId && key) {
    const sessionId = state.session.session_id;
    dialog.addEventListener("close", () => {
      if (!trigger.isConnected && state.session?.session_id === sessionId &&
          (document.activeElement === document.body || dialog.contains(document.activeElement))) {
        const turn = Array.from(element("conversation-history").children).find(node => node.dataset.turnId === turnId);
        const target = turn && Array.from(turn.querySelectorAll("[data-action-key]")).find(node => node.dataset.actionKey === key);
        if (target) target.focus({preventScroll: true});
        else element("utterance").focus({preventScroll: true});
      }
    }, {once: true});
  }
  if (trigger?.isConnected && document.activeElement !== trigger) trigger.focus({preventScroll: true});
  dialog.showModal();
}

const targetEditorLabels = {
  target_cluster_count: "clustering.targetCount", target_count_source: "clustering.countSource",
  target_reference_field: "clustering.referenceField", target_resolution_min: "clustering.lowerResolution",
  target_resolution_max: "clustering.upperResolution", target_max_trials: "clustering.maxTrials",
  target_candidate_trial: "clustering.candidate"
};

function clusteringStrategyLabel(value, parameter, wording) {
  const labels = {target_count: "clustering.targetStrategy", asw: "clustering.aswStrategy",
    native_defaults: "clustering.nativeDefaults", fixed: parameter === "resolution" ? "clustering.fixedResolution" : "clustering.fixedCount"};
  return labels[value] ? wording(labels[value]) : String(value);
}

function editorValueTypes(spec) {
  if (spec.choices?.length) return ["choice"];
  const types = new Set(spec.types || []);
  const modes = [];
  if (types.has("int") || types.has("float")) modes.push(types.has("float") ? "number" : "integer");
  if (types.has("str")) modes.push("string");
  if (types.has("bool")) modes.push("boolean");
  if (types.has("dict") || types.has("Mapping")) modes.push("object");
  if (types.has("list") || types.has("tuple")) modes.push("array");
  if (!modes.length) {
    const inferred = Array.isArray(spec.value) ? "array" : spec.value && typeof spec.value === "object" ? "object" :
      ({number: "number", string: "string", boolean: "boolean"})[typeof spec.value] || "auto";
    modes.push(inferred);
  }
  return modes;
}

const targetSearchAdvanced = new Set(["target_resolution_min", "target_resolution_max", "target_max_trials"]);

const parameterHelp = {
  n_neighbors: "neighbors", n_pcs: "components", use_rep: "representation", knn: "hardNeighborCutoff",
  random_state: "randomSeed", metric: "distanceMetric", metric_kwds: "metricOptions",
  key_added: "resultKey", copy: "returnCopy", resolution: "resolution", num_clusters: "clusterCount",
  restrict_to: "restrictGroups", directed: "directedGraph", use_weights: "edgeWeights",
  n_iterations: "iterations", neighbors_key: "neighborsKey", obsp: "pairwiseKey", counting_strategy: "countingStrategy",
};

function parameterDescription(spec, step, language) {
  const key = spec.argument === "method" && step.native_function === "pp.neighbors" ? "neighborsMethod" :
    Object.hasOwn(parameterHelp, spec.argument) ? parameterHelp[spec.argument] : null;
  return key ? uiMessage(language, `parameterHelp.${key}`, {slot: "obsp"}) : "";
}

function parameterChoiceLabel(spec, value, strategy, language) {
  const wording = (id, slots) => uiMessage(language, id, slots);
  const trial = spec.target_trials?.find(candidate => candidate.trial === value);
  if (trial) return wording("clustering.candidateLabel", {count: trial.n_labels, resolution: trial.value});
  if (spec.argument === "target_count_source") return wording(value === "reference" ? "clustering.referenceCount" : "clustering.explicitCount");
  if (spec.argument === "parameter_selection") return clusteringStrategyLabel(value, strategy?.native_parameter, wording);
  if (spec.argument === "counting_strategy") {
    const labels = {fragment: "preparation.fragmentCounts", insertion: "preparation.insertionCounts",
      "paired-insertion": "preparation.pairedInsertionCounts"};
    if (Object.hasOwn(labels, value)) return wording(labels[value]);
  }
  if (typeof value === "boolean") return wording(value ? "conversation.yes" : "conversation.no");
  return String(value);
}

function showParameters(editor, trigger) {
  editor.rows = [];
  state.parameterEditor = editor;
  const wording = (id, slots) => uiMessage(editor.language, id, slots);
  bindMessage(element("parameter-heading"), editor.revisionId ? "editor.title" : "editor.supplyRequestedParameter", editor.language);
  const selected = editor.revisionId?.slice(0, 12);
  bindMessage(element("parameter-context"), editor.revisionId ? "editor.selectedAnalysis" : "editor.pendingValue",
    editor.language, {selected});
  bindMessage(element("cancel-parameters"), "action.cancel", editor.language);
  bindMessage(element("run-parameters"), editor.revisionId ? "editor.run" : "editor.applyAndContinue", editor.language);
  element("parameter-error").textContent = "";
  const renderStep = (step, heading = null) => {
    const section = document.createElement("section");
    if (heading) {
      const title = document.createElement("h3"); title.textContent = heading; section.append(title);
    }
    let functionControl;
    if (!editor.revisionId && step.functions?.length && !step.native_function) {
      const label = document.createElement("label");
      label.append(bindMessage(document.createElement("span"), "editor.functionRequested", editor.language));
      const select = document.createElement("select");
      selectOptions(select, [["", wording("editor.chooseFunction")], ...step.functions.map((name) => [name,name])]);
      bindMessage(select.options[0], "editor.chooseFunction", editor.language);
      select.addEventListener("change", () => {
        editor.rows.filter((row) => row.tool === step.tool).forEach((row) => { row.nativeFunction = select.value; });
      });
      label.append(select);
      const error = document.createElement("p");
      error.className = "field-error"; error.hidden = true; error.id = "function-error-" + editor.steps.indexOf(step);
      functionControl = describeParameterError(select, error);
      section.append(label, error);
    }
    if (!step.parameters.length) {
      const note = document.createElement("p"); note.className = "muted small";
      bindMessage(note, "editor.noParams", editor.language); section.append(note);
    }
    const presented = step.parameters.filter(spec => !spec.presentation_alias);
    const candidate = presented.find(spec => spec.argument === "target_candidate_trial");
    const parameters = candidate ? [candidate, ...presented.filter(spec => spec !== candidate)] : presented;
    const stepRows = [];
    const strategy = step.clustering;
    const advanced = strategy ? document.createElement("details") : null;
    if (advanced) {
      advanced.className = "advanced-parameters";
      const label = document.createElement("summary");
      bindMessage(label, "editor.advancedParameters", editor.language);
      advanced.append(label);
    }
    for (const original of parameters) {
      const strategyField = strategy && original.argument === "parameter_selection";
      let spec = strategyField ? {...original, choices: [...original.choices, "fixed"],
        recorded: true, value: strategy.strategy, required: true} : original;
      if (spec.editable === false) {
        const note = document.createElement("p"); bindLocaleText(note, editor.language, locale => spec.argument + " · " + uiMessage(locale, "editor.readOnly"));
        section.append(note, evidenceValueNode(spec.value)); continue;
      }
      const value = spec.value;
      const nullable = spec.nullable || spec.types?.includes("NoneType") || spec.choices?.includes(null) ||
        spec.kwarg && spec.recorded && value === null;
      const modes = editorValueTypes(spec);
      const choices = spec.choices || (modes.length === 1 && modes[0] === "boolean" ? [true, false] : null);
      if (choices) spec = {...spec, choices: nullable && !choices.includes(null) ? [...choices, null] : choices};
      const inferred = Array.isArray(value) ? "array" : value && typeof value === "object" ? "object" :
        ({string: "string", boolean: "boolean"})[typeof value];
      const valueType = spec.choices ? "choice" : modes.includes(inferred) ? inferred : modes[0];
      const omittedNull = spec.choices && nullable && value === null && !spec.supplied;
      const raw = !spec.recorded || omittedNull ? "" : spec.choices ? String(spec.choices.indexOf(value)) :
        value === null ? "" : valueType === "object" || valueType === "array" ? JSON.stringify(value) : String(value);
      const row = {tool: step.tool, port: step.port, source: step.source, needsFunction: Boolean(step.functions?.length),
        nativeFunction: step.native_function, stepId: step.step_id, spec, valueType, functionControl};
      editor.rows.push(row);
      stepRows.push(row);
      const field = document.createElement("div"); field.className = "parameter-row";
      const label = document.createElement("label");
      const caption = document.createElement("span");
      if (step.tool === "annotate_scATAC_cell_types" && spec.argument === "maximum_levels") {
        bindLocaleText(caption, editor.language, locale =>
          uiMessage(locale, "editor.maximumAnnotationDepth") + " · " + spec.argument);
      } else if (strategyField || targetEditorLabels[spec.argument]) {
        bindMessage(caption, strategyField ? "clustering.strategy" : targetEditorLabels[spec.argument], editor.language);
      } else caption.textContent = spec.argument;
      label.append(caption);
      const input = document.createElement(spec.choices ? "select" : "input");
      input.setAttribute("aria-label", `${step.step_id || step.tool} ${spec.argument}`);
      if (spec.choices) {
        const captions = spec.choices.map((choice, index) => [String(index), parameterChoiceLabel(spec, choice, strategy, editor.language)]);
        const placeholder = !captions.some(([id]) => id === raw);
        const prompt = spec.required || editor.question || spec.argument === "target_candidate_trial" ? "selection.chooseValue" : "native.omitted";
        selectOptions(input, placeholder ? [["", wording(prompt)], ...captions] : captions);
        if (placeholder) {
          input.options[0].disabled = true;
          bindMessage(input.options[0], prompt, editor.language);
        }
        spec.choices.forEach((choice, index) => bindLocaleText(input.options[index + Number(placeholder)], editor.language,
          language => parameterChoiceLabel(spec, choice, strategy, language)));
        input.addEventListener("input", () => { row.edited = true; });
      }
      input.value = raw === "-1" && spec.choices ? "" : raw;
      row.raw = input.value;
      row.input = input;
      row.field = field;
      row.nullValue = nullable && !spec.choices && spec.recorded && value === null;
      const typeInput = modes.length > 1 ? document.createElement("select") : {value: valueType};
      row.typeInput = typeInput;
      if (modes.length > 1) {
        bindMessageLabel(typeInput, "editor.valueType", editor.language, {step: step.step_id || step.tool, argument: spec.argument});
        const captions = {auto: "editor.numberOrText", string: "editor.text", number: "editor.number",
          integer: "editor.number", boolean: "editor.boolean", array: "editor.jsonArray", object: "editor.jsonObject"};
        selectOptions(typeInput, modes.map(mode => [mode, wording(captions[mode])]));
        modes.forEach((mode, index) => bindMessage(typeInput.options[index], captions[mode], editor.language));
        typeInput.value = valueType;
      } else {
        field.className += " single-type";
      }
      const setInputType = () => {
        if (input.tagName !== "INPUT") return;
        const mode = typeInput.value;
        input.type = mode === "number" || mode === "integer" ? "number" : "text";
        input.step = mode === "integer" ? "1" : "any";
      };
      setInputType();
      label.append(input);
      let valueControl = label;
      if (nullable && !spec.choices) {
        valueControl = document.createElement("div");
        valueControl.className = "nullable-parameter";
        const setNull = document.createElement("button");
        setNull.type = "button";
        setNull.className = "secondary set-parameter-null";
        setNull.textContent = "×";
        bindMessageLabel(setNull, "editor.setNull", editor.language, {name: spec.argument});
        setNull.title = wording("editor.setNull", {name: spec.argument});
        const placeholder = () => {
          delete input.dataset.presentationPlaceholder;
          if (row.nullValue || !spec.recorded && !row.edited) input.placeholder = "null";
          else if (typeInput.value === "string" && !input.value) bindPlaceholder(input, "native.emptyString", editor.language);
          else input.placeholder = "";
        };
        const setNullValue = () => {
          row.nullValue = true;
          row.edited = true;
          input.value = "";
          placeholder();
          row.validation.clear();
        };
        setNull.addEventListener("click", setNullValue);
        input.addEventListener("input", () => {
          row.edited = true;
          row.nullValue = !input.value && !input.validity?.badInput && typeInput.value !== "string";
          placeholder();
        });
        placeholder();
        valueControl.append(label, setNull);
      }
      const help = document.createElement("p"); help.className = "muted small";
      const targetField = Object.hasOwn(targetEditorLabels, spec.argument) ||
        spec.argument === "parameter_selection" && spec.choices?.includes("target_count");
      bindLocaleText(help, editor.language, language => {
        const messages = targetField ? [] : [parameterDescription(spec, step, language)];
        if (!targetField && !spec.recorded) {
          if (Object.hasOwn(spec, "default_when_omitted")) messages.push(uiMessage(language, "editor.recordedDefault", {value: JSON.stringify(spec.default_when_omitted)}));
          else if (editor.question) messages.push(uiMessage(language, "editor.resolveQuestion"));
          else if (!spec.required) messages.push(uiMessage(language, "editor.preserveOmission"));
        }
        if (Object.hasOwn(spec, "previous_value")) messages.push(uiMessage(language, "editor.previousValue", {value: JSON.stringify(spec.previous_value)}));
        return messages.filter(Boolean).join(" ").replace(/^\s*·\s*/, "");
      });
      help.id = "parameter-help-" + editor.rows.length;
      help.hidden = !help.textContent;
      const error = document.createElement("p"); error.className = "field-error";
      error.id = "parameter-error-" + editor.rows.length; error.hidden = true;
      input.setAttribute("aria-describedby", help.id);
      row.validation = describeParameterError(input, error, help.id);
      typeInput.addEventListener?.("change", () => {
        setInputType();
        row.validation.clear();
      });
      field.append(valueControl);
      if (modes.length > 1) field.append(typeInput);
      field.append(help, error);
      if (strategy && targetSearchAdvanced.has(spec.argument)) advanced.append(field);
      else section.append(field);
    }
    if (strategy) {
      const find = (argument, kwarg = false) => stepRows.find(row => row.spec.argument === argument && Boolean(row.spec.kwarg) === kwarg);
      const policy = find("parameter_selection");
      const source = find("target_count_source");
      if (source && !source.input.value && source.spec.choices.includes("explicit")) {
        source.input.value = String(source.spec.choices.indexOf("explicit"));
        source.raw = source.input.value;
        if (source.input.options[0]?.value === "") source.input.options[0].remove();
      }
      const explicit = find("target_cluster_count");
      const reference = find("target_reference_field");
      const fixed = find(strategy.native_parameter, true);
      const retained = find("target_candidate_trial");
      const advancedRows = stepRows.filter(row => targetSearchAdvanced.has(row.spec.argument));
      const recorded = document.createElement("p");
      recorded.className = "muted small";
      if (strategy.selected_value != null) {
        const caption = wording(strategy.native_parameter === "resolution" ? "clustering.selectedResolution" : "clustering.actualCount");
        recorded.textContent = caption + " · " + wording("clustering.recordedValue", {value: strategy.selected_value});
        policy.field.after(recorded);
      }
      const observed = document.createElement("p");
      observed.className = "muted small";
      reference?.field.append(observed);
      const choice = row => row?.input.value ? row.spec.choices[Number(row.input.value)] : null;
      const visible = (row, value) => {
        if (!row) return;
        row.active = value;
        row.field.hidden = !value;
        if (!value) row.validation.clear();
      };
      const reflect = () => {
        const mode = choice(policy), target = mode === "target_count";
        const byReference = choice(source) === "reference";
        const selectingExisting = target && choice(retained) != null;
        const matchingField = strategy.reference?.field === reference?.input.value;
        const useSearch = target && !selectingExisting;
        visible(source, useSearch);
        visible(explicit, useSearch && !byReference);
        visible(reference, useSearch && byReference);
        visible(retained, target);
        visible(fixed, mode === "fixed");
        advancedRows.forEach(row => visible(row, useSearch));
        advanced.hidden = !useSearch || advancedRows.length === 0;
        recorded.hidden = mode === "fixed" || strategy.selected_value == null;
        observed.hidden = !matchingField;
        observed.textContent = matchingField && strategy.reference ? wording("clustering.observedCategories", {
          count: strategy.reference.observed_categories
        }) : "";
        if (fixed) fixed.force = mode === "fixed" && strategy.strategy !== "fixed";
        if (explicit) explicit.force = useSearch && !byReference && !explicit.input.value;
        if (reference) reference.force = useSearch && byReference && !reference.input.value;
        // Fixed is presented as a strategy and binds only the native operand.
        policy.active = mode !== "fixed";
      };
      section.append(advanced);
      policy.input.addEventListener("change", reflect);
      source?.input.addEventListener("change", reflect);
      reference?.input.addEventListener("input", reflect);
      explicit?.input.addEventListener("input", reflect);
      retained?.input.addEventListener("change", reflect);
      reflect();
    }
    if (step.context && Object.keys(step.context).length) {
      const names = {method: "editor.annotationMethod", marker_reference: "editor.markerReference", tissue_context: "editor.tissueContext",
        levels_reached: "results.levelsReached", activity_function: "editor.geneActivityFunction", activity_use_x: "editor.geneActivityUseX"};
      const caption = document.createElement("p"); caption.className = "muted small";
      caption.textContent = wording("editor.recordedSettings") + " · " + wording("editor.readOnly");
      const recorded = document.createElement("dl"); recorded.className = "step-parameters";
      recorded.setAttribute("aria-label", caption.textContent);
      for (const [key, value] of Object.entries(step.context)) {
        const term = document.createElement("dt"); term.textContent = names[key] ? wording(names[key]) : readableLabel(key);
        const detail = document.createElement("dd"); detail.textContent = String(value);
        recorded.append(term, detail);
      }
      section.append(caption, recorded);
    }
    if (step.recorded || step.step_id && editor.revisionId) {
      section.append(parameterDetails(wording("editor.recordedExecutionDetails"), () => {
        const identity = Object.fromEntries(["step_id", "parent_step_id", "branch_id", "operation_id", "run_id"]
          .filter((key) => step[key] != null).map((key) => [key, step[key]]));
        return [evidenceValueNode({...identity, parameters: step.recorded || {}})];
      }));
    }
    return section;
  };
  const operationName = (step) => step.native_function || readableLabel(step.tool);
  const operations = (steps) => steps.map((step) => {
    const name = operationName(step);
    const repeated = steps.some((other) => other !== step && operationName(other) === name);
    const label = repeated ? name + " · " + shortIdentity(step.step_id) : name;
    return parameterDetails(label, () => [renderStep(step)]);
  });
  if (editor.revisionId) {
    const global = editor.steps.filter((step) => !step.parent_step_id);
    const groups = global.length ? [parameterDetails(wording("results.operations"), () => operations(global))] : [];
    if (groups.length) groups[0].open = true;
    for (const parent of editor.steps.filter((step) => step.tool === "annotate_scATAC_cell_types" && !step.parent_step_id)) {
      const children = editor.steps.filter((step) => step.parent_step_id === parent.step_id);
      if (!children.length) continue;
      const advanced = parameterDetails(wording("editor.advancedParameters"), () => {
        const branches = new Map();
        for (const step of children) {
          if (!branches.has(step.branch_id)) branches.set(step.branch_id, []);
          branches.get(step.branch_id).push(step);
        }
        const names = new Map([...branches].map(([branch, steps]) => {
          if (branch === "initial") return [branch, wording("editor.sharedPreparation")];
          const population = steps[0].population;
          const title = [population?.level != null ? annotationLevelLabel(population.level, editor.language) : null,
            population?.label || (population?.cluster != null ? wording("editor.cluster") + " " + population.cluster : wording("editor.population"))]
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
  openConversationDialog(element("parameter-dialog"), trigger);
}

function parameterValue(row, language) {
  const raw = row.input.value, type = row.typeInput.value;
  if (row.nullValue) return null;
  if (type === "string" && (!row.force || raw.trim())) return raw;
  if (!raw.trim()) throw new Error(uiMessage(language, "editor.keepRecorded", {name: row.spec.argument}));
  if (type === "choice") return row.spec.choices[Number(raw)];
  if (type === "array" || type === "object") {
    const message = type === "array" ? "editor.enterAJsonArray" : "editor.enterAJsonObject";
    let value;
    try {
      value = JSON.parse(raw, (_, item) => {
        if (typeof item === "number" && !Number.isFinite(item)) throw new Error();
        return item;
      });
    }
    catch (_) { throw new Error(uiMessage(language, message)); }
    if (type === "array" ? !Array.isArray(value) : !value || typeof value !== "object" || Array.isArray(value)) {
      throw new Error(uiMessage(language, message));
    }
    return value;
  }
  if (type === "boolean") {
    if (!["true", "false"].includes(raw)) throw new Error(uiMessage(language, "editor.chooseTrueOrFalse"));
    return raw === "true";
  }
  if (type === "auto") {
    if (["true", "false"].includes(raw)) return raw === "true";
    return Number.isFinite(Number(raw)) ? Number(raw) : raw;
  }
  const value = Number(raw);
  if (!Number.isFinite(value) || type === "integer" && !Number.isInteger(value)) throw new Error(uiMessage(language, type === "integer" ? "editor.parameterNameRequiresAWholeNumber" : "editor.parameterNameRequiresANumber", {name: row.spec.argument}));
  if (row.spec.minimum !== undefined && value < row.spec.minimum) throw new Error(uiMessage(language, "editor.enterAValueOfAtLeastMinimum", {minimum: row.spec.minimum}));
  return value;
}

function collectedParameters() {
  const rows = new Map();
  for (const row of state.parameterEditor.rows) {
    if (row.active === false || (!row.force && !row.edited && row.input.value === row.raw &&
        row.typeInput.value === row.valueType && !row.input.validity?.badInput)) continue;
    if (row.needsFunction && !row.nativeFunction) {
      const error = new Error(uiMessage(state.parameterEditor.language, "editor.functionRequired"));
      row.functionControl?.show(error.message);
      throw error;
    }
    let value;
    try {
      value = parameterValue(row, state.parameterEditor.language);
    } catch (error) {
      row.validation.show(error.message);
      throw error;
    }
    if (!row.force && row.spec.recorded && (row.spec.supplied || !row.edited) &&
        JSON.stringify(value) === JSON.stringify(row.spec.value)) continue;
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
  if (state.requestOptionsKey === key) return state.requestOptions;
  const epoch = ++state.optionsEpoch;
  try {
    const view = await api(`${sessionPath(sessionId)}/interaction-options?${query}`);
    if (epoch !== state.optionsEpoch || state.session?.session_id !== sessionId) return;
    const selector = element("input-choice");
    const previousModel = selector.value;
    for (const option of selector.querySelectorAll("option[data-trained-model]")) option.remove();
    state.inputSets = state.inputSets.filter(choice => !choice.input_set_id.startsWith("session-model-"));
    for (const model of view.trained_models || []) {
      state.inputSets.push(model);
      const option = nativeOption(model.input_set_id, model.display_label);
      option.dataset.trainedModel = "true";
      selector.append(option);
    }
    selector.value = previousModel;
    selector.disabled = selector.options.length <= 1;
    if (state.selectedResults?.length) {
      state.selectedResults = state.selectedResults.filter(selected => view.results.some(({identity}) =>
        identity.revision_id === selected.revision_id && identity.output_name === selected.output_name
        && identity.accepted_step_sha256 === selected.accepted_step_sha256));
    }
    state.requestOptions = view;
    state.requestOptionsKey = key;
    inputContext();
    return view;
  } catch (error) { showError(error); }
}

for (const dialog of document.querySelectorAll("dialog.form-dialog")) {
  dialog.addEventListener("keydown", event => {
    if (event.key !== "Tab") return;
    const controls = Array.from(dialog.querySelectorAll("button:enabled, input:enabled, select:enabled, summary, a[href]"))
      .filter(control => control.getClientRects().length);
    const first = controls[0], last = controls.at(-1);
    if (event.shiftKey ? document.activeElement === first : document.activeElement === last) {
      event.preventDefault();
      (event.shiftKey ? last : first)?.focus();
    }
  });
}

element("cancel-parameters").addEventListener("click", closeParameters);
element("parameter-dialog").addEventListener("cancel", event => { event.preventDefault(); closeParameters(); });
element("attachment-dialog").addEventListener("cancel", event => {
  event.preventDefault();
  closeConversationDialog(event.currentTarget);
});
element("parameter-form").addEventListener("input", () => { element("parameter-error").textContent = ""; });
element("parameter-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (element("run-parameters").disabled) return;
  const editor = state.parameterEditor;
  try {
    if (!editor || editor.sessionId !== state.session?.session_id || editor.generation !== state.session.generation)
      throw new Error(chromeMessage("editor.staleDialog"));
    const overrides = collectedParameters();
    if (!overrides.length) throw new Error(chromeMessage("editor.noChanges"));
    element("run-parameters").disabled = true;
    if (editor.revisionId && !await continueFromResult(editor.revisionId, true)) return;
    if (state.parameterEditor !== editor) return;
    const body = {turn_id: newTurnId(), expected_generation: state.session.generation, utterance: "",
      ...selectedModelConfiguration(), parameter_overrides: overrides};
    if (editor.revisionId) body.rerun_revision_id = editor.revisionId;
    if (editor.question) body.clarification_choice = editor.question;
    closeParameters();
    startSubmission(body);
  } catch (error) {
    element("parameter-error").textContent = element("parameter-steps").querySelector('[aria-invalid="true"]') ? "" : error.message;
    element("run-parameters").disabled = false;
  }
});

function startSubmission(body, answer = "") {
  if (element("submit-turn").disabled) return;
  const composer = element("utterance");
  const consumesText = body.utterance && composer.value === body.utterance;
  const attached = state.attachments.filter(a => body.attachment_ids?.includes(a.resource?.resource_id));
  const registered = selectedResourceIds().filter(id => id === body.resource_id || body.resource_ids?.includes(id));
  const draftInputs = {
    attachments: attached.map(({resource, label, size, status, selectedAfter}) =>
      ({resource, label, size, status, selectedAfter})),
    resources: registered.length ? {selected: [...state.selectedResourceIds], current: element("resource-choice").value} : null,
    continuation: body.selected_results?.length ? state.continuationRevision : null,
    correction: consumesText && body.clarification_choice ? composer.correctionQuestion : null,
  };
  const files = [
    ...attached.map(a => ({resource_id: a.resource.resource_id, label: a.label})),
    ...registered.map(id => ({resource_id: id, label: state.resources.find(resource => resource.resource_id === id).label})),
    ...(body.selected_results || []).map(identity => ({
      revision_id: identity.revision_id, output_name: identity.output_name, label: identity.output_name,
      revision_number: state.session.revisions.find(revision => revision.revision_id === identity.revision_id)?.number,
    })),
  ];
  state.submission = Object.freeze({ sessionId: state.session.session_id, body: Object.freeze(body),
    answer, files, draftInputs });
  state.activeTurn = { session_id: state.session.session_id, turn_id: body.turn_id, status: "submitting", steps: [] };
  appendLocalSubmission(state.submission);
  if (body.clarification_choice) delete element("utterance").correctionQuestion;
  if (consumesText) setComposerDraft("");
  if (attached.length) {
    state.attachments = state.attachments.filter(a => !attached.includes(a));
    saveAttachments();
    renderAttachments(false);
  }
  if (body.selected_results?.length) {
    state.selectedResults = [];
    state.continuationRevision = null;
  }
  if (body.input_set_id) element("input-choice").value = "";
  if (registered.length) {
    state.selectedResourceIds = [];
    renderResources();
  } else if (files.length || body.input_set_id) inputContext();
  if (draftInputs.continuation) renderHistory();
  saveConveniences();
  postSubmission(state.submission);
  const history = element("conversation-history");
  history.scrollTop = history.scrollHeight;
}

function submitRequest(utterance, predecessorTurnId = null, clarificationChoice = null, candidateSelection = null, answer = "") {
  if (element("submit-turn").disabled || !state.session) return;
  if (!utterance.trim() && !clarificationChoice) return;
  const body = {
    turn_id: newTurnId(), expected_generation: state.session.generation,
    utterance, ...selectedModelConfiguration(),
  };
  if (candidateSelection !== null) body.candidate_selection = Object.freeze(candidateSelection);
  if (clarificationChoice !== null) body.clarification_choice = Object.freeze(clarificationChoice);
  if (clarificationChoice?.handle.endsWith(".correct")) {
    startSubmission(body);
    return;
  }
  if (state.selectedResults?.length) body.selected_results = [...state.selectedResults];
  if (predecessorTurnId !== null) body.predecessor_turn_id = predecessorTurnId;
  const selectedIds = selectedResourceIds();
  const h5ads = state.attachments.filter((a) => a.resource.input_type === "h5ad").map((a) => a.resource.resource_id);
  if (state.attachments.length) body.attachment_ids = Object.freeze(state.attachments.map((a) => a.resource.resource_id));
  if (h5ads.length && selectedIds.length) {
    showError(new Error(chromeMessage("attachment.mixedInputs"))); return;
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
  if (document.activeElement === element("submit-turn")) element("utterance").focus({preventScroll: true});
  startSubmission(body, answer);
}

element("turn-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (composing) return;
  const composer = element("utterance");
  const correction = composer.correctionQuestion;
  if (correction?.sessionId === state.session?.session_id && composer.value.trim()) {
    const {question_turn_id, handle} = correction;
    submitRequest(composer.value, null, {question_turn_id, handle});
  } else submitRequest(composer.value);
});

element("retry-turn").addEventListener("click", () => {
  if (localSubmission() && !state.submission.rejected && !state.posting) postSubmission(state.submission);
});

element("cancel-turn").addEventListener("click", async () => {
  if (!state.activeTurn || element("cancel-turn").disabled) return;
  const turn = state.activeTurn;
  const epoch = state.epoch;
  element("cancel-turn").disabled = true;
  try {
    const view = await api(`${turnPath(turn.session_id, turn.turn_id)}/cancel`, "POST", {});
    if (epoch !== state.epoch) return;
    if (!terminal(view)) {
      state.activeTurn = view;
      mergeTurn(view);
      renderExecution();
    }
    // Cooperative cancellation is a request; poll the persisted terminal state.
    watchTurn(turn.session_id, turn.turn_id);
  } catch (error) {
    if (epoch === state.epoch) { showError(error); updateControls(); }
  }
});

element("evidence-download").prepend(element("download-mark").content.cloneNode(true));
guardDownload(element("evidence-download"));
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
// Keep keyboard focus in the workspace when the responsive layout hides its owner.
window.addEventListener("resize", () => {
  const focused = document.activeElement;
  const panel = element("research-layout").dataset.panel;
  if (focused?.closest(".workspace-switch") && !focused.getClientRects().length) {
    focusWorkspacePanel(panel);
  } else if (focused?.closest("#research-layout") && getComputedStyle(focused).visibility === "hidden") {
    element(`show-${panel}`).focus({ preventScroll: true });
  }
});
element("show-conversation").addEventListener("click", () => showWorkspacePanel("conversation", true));
element("show-results").addEventListener("click", () => showWorkspacePanel("results", true));


function dismissArtifact() {
  const viewer = element("artifact-viewer"), epoch = state.artifactEpoch;
  if (!viewer.open || viewer.getAnimations().some(animation => animation.id === "viewer-close")) return;
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const exit = viewer.animate([{opacity: 1}, {opacity: 0, transform: "translateY(3px)"}],
      {id: "viewer-close", duration: 145, easing: "ease-in"});
    exit.finished.then(() => {
      if (viewer.open && state.artifactEpoch === epoch) finishArtifactDismissal();
    }, () => {});
    return;
  }
  finishArtifactDismissal();
}

function finishArtifactDismissal() {
  const refresh = state.pendingArtifactRefresh;
  clearArtifactView(); // Native dialog dismissal restores the invoking control.
  if (refresh) {
    const button = document.activeElement;
    const owner = button.closest("#artifact-inventory, #result-figures");
    renderResultArtifacts(state.session?.language, true);
    if (owner && button.dataset.artifactHandle) {
      owner.querySelector(`[data-artifact-handle="${CSS.escape(button.dataset.artifactHandle)}"]`)?.focus();
    }
  }
}

element("close-artifact").addEventListener("click", dismissArtifact);
element("artifact-viewer").addEventListener("keydown", event => {
  if (event.key !== "Tab") return;
  const controls = Array.from(event.currentTarget.querySelectorAll("button, a[href], [tabindex='0']"))
    .filter(control => control.getClientRects().length);
  const first = controls[0], last = controls.at(-1);
  if (event.shiftKey ? document.activeElement === first : document.activeElement === last) {
    event.preventDefault();
    (event.shiftKey ? last : first).focus();
  }
});
element("artifact-viewer").addEventListener("cancel", event => {
  event.preventDefault();
  dismissArtifact();
});
element("result-choice").addEventListener("change", () => {
  if (element("result-choice").value) loadRevision(element("result-choice").value);
});
let composing = false;
element("utterance").addEventListener("compositionstart", () => { composing = true; });
element("utterance").addEventListener("compositionend", () => { composing = false; });
element("utterance").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !composing && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!event.repeat && !element("submit-turn").disabled) element("turn-form").requestSubmit();
  }
});
element("utterance").addEventListener("input", () => {
  const submission = localSubmission();
  if (submission && !submission.rejected && !submission.draftEdited) {
    state.submission = Object.freeze({...submission, draftEdited: true});
  }
  resizeComposer();
  saveConveniences();
});

async function initialize() {
  const conveniences = readConveniences();
  let resources;
  if (typeof conveniences.draft === "string") setComposerDraft(conveniences.draft.slice(0, 4096));
  try {
    const [, models, inputs] = await Promise.all([api("/health"), api("/models"), api("/input-sets")]);
    state.models = models.choices;
    state.inputSets = inputs.choices;
    renderModelChoices(conveniences.profileId);
    const none = document.createElement("option");
    none.value = "";
    none.textContent = chromeMessage("attachment.noStructuredInputs");
    element("input-choice").replaceChildren(none, ...inputs.choices.map((choice) => {
      const option = document.createElement("option");
      option.value = choice.input_set_id;
      bindLocaleText(option, state.session?.language, locale => choice.display_label + (choice.fragments_default === true
        ? uiMessage(locale, "workspace.fragmentDefaultSuffix") : choice.bam_default === true ? uiMessage(locale, "workspace.bamDefaultSuffix") : ""));
      return option;
    }));
    element("input-choice").disabled = !inputs.choices.length;
    if (state.inputSets.some((choice) => choice.input_set_id === conveniences.inputSetId)) {
      element("input-choice").value = conveniences.inputSetId;
    }
    resources = loadResources();
    inputContext();
    if (typeof conveniences.sessionId === "string" && conveniences.sessionId) {
      await openSession(conveniences.sessionId, typeof conveniences.polledTurnId === "string" ? conveniences.polledTurnId : "",
        typeof conveniences.viewedRevisionId === "string" ? conveniences.viewedRevisionId : null);
      if (typeof conveniences.draft === "string") setComposerDraft(conveniences.draft.slice(0, 4096));
      if (state.session?.session_id === conveniences.sessionId && conveniences.workspacePanel === "results") {
        showWorkspacePanel("results");
      }
    } else {
      await createSession();
      if (typeof conveniences.draft === "string") setComposerDraft(conveniences.draft.slice(0, 4096));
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
installSelectionMenus();
setupWorkspaceSplit();
setupComposerResize();
document.addEventListener("pointerdown", () => { document.documentElement.dataset.focusModality = "pointer"; }, true);
document.addEventListener("keydown", event => {
  if (!event.altKey && !event.ctrlKey && !event.metaKey) document.documentElement.dataset.focusModality = "keyboard";
}, true);


// Native interaction holds display conveniences only. Scientific state lives in
// the same server Session/Revision and RunStore owners as AI Research.
const nativeView = {
  session: null, fields: [], resources: [], metadataEpoch: 0, timer: null, active: null,
  opening: null, ready: false, submitting: false, creating: false, recovering: null, selectedCall: null,
};
const nativeOption = (value, label) => { const e = document.createElement('option'); e.value = value; e.textContent = label; return e; };
function nativeMessageOption(value, id) {
  return bindMessage(nativeOption(value, ''), id, nativeLanguage());
}
function nativeMessage(tag, id, css = '') {
  return bindMessage(nativeText(tag, '', css), id, nativeLanguage());
}
function nativeText(tag, text, css = '') {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = css;
  if (['code', 'pre', 'td'].includes(tag)) node.lang = '';
  return node;
}
const nativeLanguage = () => state.session?.language;
const nativeLabel = id => uiMessage(nativeLanguage(), id);
function nativeError(error) {
  bindLocaleText(element('native-error'), nativeLanguage(), locale => error ? publicErrorMessage(error, locale) || String(error) : '');
}
function fadeIn(node, duration) {
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
    node.animate([{opacity: .72}, {opacity: 1}], {duration, easing: 'cubic-bezier(.2,.75,.2,1)'});
  }
}
function nativePane(pane) {
  const workspace = element('native-workspace');
  if (workspace.dataset.pane === pane) return;
  workspace.dataset.pane = pane;
  for (const name of ['config', 'outputs']) element('native-show-' + name).setAttribute('aria-pressed', String(name === pane));
  if (matchMedia('(max-width: 900px)').matches) fadeIn(element(pane === 'config' ? 'native-form' : 'native-outputs'), 175);
}
for (const pane of ['config', 'outputs']) element('native-show-' + pane).addEventListener('click', () => nativePane(pane));
matchMedia('(max-width: 900px)').addEventListener('change', event => {
  if (document.body.dataset.mode !== 'native') return;
  const focus = document.activeElement;
  if (event.matches && focus.closest('#native-form, #native-outputs')) nativePane(focus.closest('#native-form') ? 'config' : 'outputs');
  if (!event.matches && focus.closest('.native-navigation')) {
    if (element('native-workspace').dataset.pane === 'config') element('native-package').focusSelection({preventScroll: true});
    else element('native-outputs').focus({preventScroll: true});
  }
});
function nativeAvailability() {
  const busy = Boolean(nativeView.active || nativeView.submitting || nativeView.creating);
  const uploading = nativeView.fields.some(row => row.upload.disabled);
  element('native-run').disabled = busy || uploading || !nativeView.ready;
  element('native-new').disabled = busy || Boolean(nativeView.opening);
}
async function nativeOpen() {
  if (!nativeView.session) {
    let saved;
    try { saved = sessionStorage.getItem('agent.native.session'); } catch (_) {}
    const session = saved ? await api(`/native/sessions/${encodeURIComponent(saved)}`) : await api('/native/sessions', 'POST', {});
    try { sessionStorage.setItem('agent.native.session', session.session_id); } catch (_) {}
    const attachments = await api(`${sessionPath(session.session_id)}/attachments`);
    nativeView.session = session;
    if (document.body.dataset.mode === 'native') localizeChrome(nativeLanguage());
    nativeView.resources = attachments.choices;
    try {
      const inspected = JSON.parse(sessionStorage.getItem('agent.native.inspected'));
      if (inspected?.session === session.session_id) nativeView.selectedCall = inspected.call;
    } catch (_) {}
    nativeRenderResults();
    const running = session.calls.find(c => ['submitted','planning','validated','running','finalizing'].includes(c.status));
    if (running) { nativeView.active = running.call_id; nativePoll(); }
  }
  nativeAvailability();
  if (element('native-package').disabled) {
    element('native-description').replaceChildren(nativeMessage('span', 'native.readingInstalledPackages'));
    const catalog = await api('/native/packages');
    nativeView.models = catalog.models || [];
    nativeView.goReferences = catalog.go_references || [];
    nativeView.genomes = catalog.genomes || [];
    for (const p of catalog.packages) { const option = nativeOption(p.name, p.name); option.dataset.language = p.language; element('native-package').append(option); }
    element('native-package').disabled = !catalog.packages.length;
    element('native-description').replaceChildren(...(catalog.packages.length ? [] : [nativeMessage('span', 'native.noInstalledPackagesAvailable')]));
  }
}
async function selectAgentMode(mode) {
  const previous = document.body.dataset.mode;
  if (previous === mode && (mode === 'research' || nativeView.opening || !element('native-package').disabled)) return;
  if (mode === 'native') state.parameterRequest = null;
  document.body.dataset.mode = mode;
  element('mode-research').setAttribute('aria-pressed', String(mode === 'research'));
  element('mode-native').setAttribute('aria-pressed', String(mode === 'native'));
  dismissRecent(false);
  closeModelMenu(false);
  localizeChrome(state.session?.language);
  element('native-workspace').hidden = mode !== 'native';
  if (previous && previous !== mode) fadeIn(element(mode === 'native' ? 'native-workspace' : 'research-layout'), 175);
  try { sessionStorage.setItem('agent.mode', mode); } catch (_) {}
  if (mode !== 'native') return;
  if (nativeView.opening) return;
  try {
    nativeError(null);
    nativeView.opening = nativeOpen(); nativeAvailability();
    await nativeView.opening;
  } catch (error) {
    nativeError(error); element('native-description').textContent = '';
    if (!nativeView.session) {
      element('native-call-results').replaceChildren(bindLocaleText(nativeText('span', ''), nativeLanguage(), locale => publicErrorMessage(error, locale)));
      element('native-call-results').setAttribute('aria-busy', 'false');
    }
  } finally { nativeView.opening = null; nativeAvailability(); }
}
element('mode-native').addEventListener('click', () => selectAgentMode('native'));
element('mode-research').addEventListener('click', () => selectAgentMode('research'));
element('native-new').addEventListener('click', async () => {
  if (element('native-new').disabled) return;
  nativeView.creating = true; nativeAvailability();
  try {
    nativeView.session = await api('/native/sessions', 'POST', {});
    nativeView.resources = []; nativeView.selectedCall = null;
    try { sessionStorage.setItem('agent.native.session', nativeView.session.session_id); } catch (_) {}
    nativeRenderResults(); nativeRefreshSources(); nativePane('config');
    if (element('native-package').disabled) await nativeOpen();
    nativeError(null); element('native-status').replaceChildren();
    element('native-package').focusSelection();
  } catch (error) { nativeError(error); }
  finally { nativeView.creating = false; nativeAvailability(); }
});
function nativeResetFields() {
  nativeView.fields = []; nativeView.ready = false;
  nativeError(null); nativeAvailability();
  element('native-inputs').replaceChildren(); element('native-fields').replaceChildren();
  element('native-parameters').hidden = element('native-input-heading').hidden = true;
  element('native-description').textContent = '';
  return ++nativeView.metadataEpoch;
}
element('native-package').addEventListener('change', async () => {
  const epoch = nativeResetFields();
  const functions = element('native-function');
  functions.disabled = true;
  functions.replaceChildren(nativeMessageOption('', 'native.chooseAFunction'));
  try {
    const packageName = element('native-package').value;
    if (!packageName) return;
    element('native-description').replaceChildren(nativeMessage('span', 'native.readingInstalledFunctions'));
    const data = await api(`/native/functions?package=${encodeURIComponent(packageName)}`);
    if (epoch !== nativeView.metadataEpoch) return;
    functions.append(...data.functions.map(f => nativeOption(f.name, f.name)));
    functions.disabled = !data.functions.length;
    element('native-description').replaceChildren(data.functions.length ? [packageName, data.version].filter(Boolean).join(' ') : nativeMessage('span', 'native.noFunctionsAvailable'));
  } catch (error) {
    if (epoch === nativeView.metadataEpoch) { nativeError(error); element('native-description').textContent = ''; }
  }
});
element('native-function').addEventListener('change', async () => {
  const epoch = nativeResetFields();
  try {
    const fn = element('native-function').value;
    if (!fn) return;
    element('native-description').replaceChildren(nativeMessage('span', 'native.readingFunctionMetadata'));
    const data = await api(`/native/functions?package=${encodeURIComponent(element('native-package').value)}&function=${encodeURIComponent(fn)}`);
    if (epoch !== nativeView.metadataEpoch) return;
    const metadata = data.functions.find(item => item.name === fn);
    if (!metadata) throw new Error(nativeLabel('native.noFunctionMetadataAvailable'));
    if (metadata.description) {
      const docs = document.createElement('details');
      docs.append(nativeMessage('summary', 'native.documentation'), nativeText('p', metadata.description));
      element('native-description').replaceChildren(docs);
    } else element('native-description').replaceChildren();
    if (metadata.limitation) {
      nativeError(metadata.limitation === 'Installed callable has no inspectable signature.'
        ? nativeLabel('native.noSignature') : metadata.limitation);
      return;
    }
    for (const spec of metadata.parameters) {
      if (['VAR_KEYWORD', 'VAR_POSITIONAL'].includes(spec.parameter_kind)) continue;
      nativeView.fields.push(nativeField(spec));
    }
    element('native-parameters').hidden = !element('native-fields').childElementCount;
    element('native-input-heading').hidden = !element('native-inputs').childElementCount;
    nativeRefreshSources(); nativeView.ready = true; nativeAvailability();
    fadeIn(element('native-inputs'), 140);
  } catch (error) {
    if (epoch === nativeView.metadataEpoch) { nativeError(error); element('native-description').textContent = ''; }
  }
});
function nativeArgumentLabel(control, id, name) {
  bindMessageLabel(control, id, nativeLanguage(), {name});
}
function nativeField(spec) {
  const row = nativeText('div', '', 'native-argument');
  const enabled = document.createElement('input'); enabled.type = 'checkbox'; enabled.checked = spec.required;
  const identity = nativeText('div', '');
  const label = nativeText('label', ''); label.append(enabled, nativeText('code', spec.name)); identity.append(label);
  const meta = nativeText('p', '', 'native-argument-meta');
  const defaultLabel = nativeText('span', '');
  bindLocaleText(defaultLabel, nativeLanguage(), locale => spec.required ? uiMessage(locale, 'native.required')
    : uiMessage(locale, 'native.default') + ' · ' + (spec.default_known ? JSON.stringify(spec.default) : uiMessage(locale, 'native.nativeDefault')));
  meta.append(defaultLabel);
  meta.append(nativeText('small', spec.annotation || spec.kind));
  if (spec.description) {
    const description = nativeText('span', spec.description); description.lang = '';
    meta.append(description);
  }
  identity.append(meta);
  const controls = document.createElement('fieldset'); controls.className = 'native-controls';
  controls.setAttribute('aria-label', spec.name);
  const supply = nativeText('p', '', 'native-argument-state');
  const error = nativeText('p', '', 'native-field-error'); error.hidden = true; error.setAttribute('role', 'alert');
  error.id = 'native-field-error-' + spec.name;
  const editorGroup = nativeText('div', ''); editorGroup.append(controls, supply, error);
  row.append(identity, editorGroup);
  const mode = document.createElement('select'); nativeArgumentLabel(mode, "native.argumentInputType", spec.name);
  for (const [value, name] of [['value', 'native.parameterValue'], ['null', 'native.nullOption'], ['anndata', 'native.h5adAnndata'], ['r_matrix', 'native.h5adRMatrix'], ['dataframe', 'native.csvTsvDataframe'], ['column', 'native.csvTsvColumnList'], ['matrix', 'native.csvTsvMatrix'], ['array', 'native.numericArray'], ['sparse', 'native.sparseMatrix'], ['numpy', 'native.numpyArrayFile'], ['file', 'native.nativeFileInput'], ...(element('native-package').value === 'epizoo' && spec.name === 'state_dict' ? [['state_dict','native.uploadedCheckpointStateDictionary'], ['library_state_dict','native.libraryCheckpointStateDictionary']] : []), ['accepted', 'native.acceptedResult'], ['output', 'native.managedOutputFilename']]) mode.append(nativeMessageOption(value, name));
  const modelPackage = ['epiagent','epizoo'].includes(element('native-package').value);
  const construction = {model:'native.modelFromLibrary',seam_model:'native.seamCheckpointFromLibrary',dataloader:'native.nativeDataloader',train_dataloader:'native.nativeDataloader',self:'native.epizooTrainer'};
  const modelInput = ['model', 'seam_model'].includes(spec.name);
  const goStudy = spec.input_kind === 'goea_study';
  const genomeInput = spec.input_kind === 'genome_reference';
  if (genomeInput) mode.replaceChildren(nativeMessageOption('library_genome', 'native.indexedReferenceGenome'));
  const sequenceTokenizer = spec.input_kind === 'seam_tokenizer';
  if (sequenceTokenizer) mode.replaceChildren(nativeMessageOption('seam_tokenizer', 'native.pinnedDnabert2Tokenizer'));
  const sequenceConfig = ['seam_config', 'epizoo_seq_config'].includes(spec.input_kind);
  if (sequenceConfig) {
    mode.append(nativeMessageOption('construction', 'native.pinnedSeamConfiguration'));
    mode.value = 'construction';
  }
  if (goStudy) {
    mode.replaceChildren(nativeMessageOption('goea_study', 'native.libraryGoStudy'));
    mode.value = 'goea_study';
  }
  if (modelPackage && construction[spec.name]) mode.append(nativeMessageOption('construction', construction[spec.name]));
  if (['epizoo_seq_model', 'seam_model'].includes(spec.input_kind)) mode.value = 'construction';
  const objectInput = spec.required && (/AnnData/.test(spec.annotation) || ['adata', 'data'].includes(spec.name));
  if (objectInput) mode.value = 'anndata';
  if (spec.input_kind === 'file') mode.value = 'file';
  if (!spec.required && spec.default_known && spec.default === null) mode.value = 'null';
  const value = document.createElement(spec.kind === 'list' || spec.kind === 'value' ? 'textarea' : 'input');
  nativeArgumentLabel(value, "native.argumentValue", spec.name);
  if (value.tagName === 'INPUT') value.type = spec.kind === 'integer' || spec.kind === 'number' ? 'number' : 'text';
  if (spec.kind === 'number') value.step = 'any';
  value.value = spec.default_known ? (spec.kind === 'string' ? spec.default : JSON.stringify(spec.default)) : '';
  if (spec.kind === 'value' || spec.kind === 'list') bindPlaceholder(value, 'native.jsonValueListOrObject', nativeLanguage());
  else value.placeholder = spec.kind;
  const boolean = document.createElement('select'); nativeArgumentLabel(boolean, "native.argumentBoolean", spec.name);
  boolean.append(nativeOption('true', 'True'), nativeOption('false', 'False')); boolean.value = String(spec.default ?? true);
  const choice = document.createElement('select'); nativeArgumentLabel(choice, "native.argumentChoice", spec.name);
  for (const item of spec.choices || []) choice.append(nativeOption(JSON.stringify(item), String(item)));
  if (spec.default_known) choice.value = JSON.stringify(spec.default);
  const source = document.createElement('select'); nativeArgumentLabel(source, "native.argumentSource", spec.name);
  const upload = document.createElement('input'); upload.type = 'file'; nativeArgumentLabel(upload, "native.argumentUpload", spec.name);
  const separator = document.createElement('select'); nativeArgumentLabel(separator, "native.argumentTableFormat", spec.name);
  separator.append(nativeMessageOption(',', 'native.csvCommaSeparated'), nativeMessageOption('\t', 'native.tsvTabSeparated'));
  const column = document.createElement('input');
  bindPlaceholder(column, 'native.exactColumnName', nativeLanguage());
  nativeArgumentLabel(column, "native.argumentColumn", spec.name);
  const sparseFormat = document.createElement('select'); nativeArgumentLabel(sparseFormat, "native.argumentSparseFormat", spec.name);
  sparseFormat.append(nativeOption('mtx', 'Matrix Market'), nativeOption('npz', 'SciPy NPZ'));
  const orientation = document.createElement('select'); nativeArgumentLabel(orientation, "native.argumentMatrixOrientation", spec.name);
  orientation.append(nativeMessageOption('unchanged', 'native.cellsFeatures'), nativeMessageOption('transpose', 'native.featuresCellsTranspose'));
  const accepted = document.createElement('select'); nativeArgumentLabel(accepted, "native.argumentAcceptedResult", spec.name);
  const modelChoice = document.createElement('select');
  bindMessageLabel(modelChoice, 'native.model', nativeLanguage());
  for (const model of (nativeView.models || []).filter(m => m.package === element('native-package').value
    && (spec.input_kind !== 'epizoo_seq_model' || m.kind === 'sequence_predictor')
    && (spec.input_kind !== 'seam_model' || m.kind === 'seam')))
    modelChoice.append(nativeOption(model.id, model.label));
  const genomeChoice = document.createElement('select');
  genomeChoice.hidden = !genomeInput;
  if (genomeInput) {
    bindMessageLabel(genomeChoice, 'native.reference', nativeLanguage());
    genomeChoice.append(nativeMessageOption('', 'native.selectReferenceGenome'),
      ...(nativeView.genomes || []).map(genome => nativeOption(genome.id, genome.label + ' · ' + genome.assembly)));
  }
  const goOntology = document.createElement('select');
  const goAnnotation = document.createElement('select');
  for (const [field, kind, label] of [[goOntology, 'go_ontology', 'native.goOntology'], [goAnnotation, 'go_annotation', 'native.goAnnotation']]) {
    bindMessageLabel(field, label, nativeLanguage());
    field.append(nativeMessageOption('', kind === 'go_ontology' ? 'native.selectGoOntology' : 'native.selectGoAnnotation'));
    for (const ref of (nativeView.goReferences || []).filter(r => r.kind === kind))
      field.append(nativeOption(ref.id, ref.label + ' · ' + ref.version));
    field.hidden = !goStudy;
  }
  if (goStudy) {
    bindPlaceholder(value, 'native.populationGeneIdsAsAJsonList', nativeLanguage());
    bindMessageLabel(value, 'native.populationIds', nativeLanguage());
  }
  const goOptions = document.createElement('textarea');
  bindMessageLabel(goOptions, 'native.constructor', nativeLanguage());
  bindPlaceholder(goOptions, 'native.constructorHint', nativeLanguage());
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
      value.title = nativeLabel("native.modelOptions");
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
        value.dataset.presentationTitle = "native.datasetDimensions";
        value.presentationTitleSlots = {human: defaults.human_num_ccres, mouse: defaults.mouse_num_ccres};
        value.title = uiMessage(nativeLanguage(), value.dataset.presentationTitle, value.presentationTitleSlots);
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
    updateSupply();
  };
  function updateSupply() {
    controls.disabled = !enabled.checked;
    row.dataset.supply = !enabled.checked ? 'omitted' : mode.value === 'null' ? 'null' : 'supplied';
    let label = 'native.supplied';
    if (!enabled.checked) label = 'native.omitted';
    else if (upload.disabled) label = 'native.uploading';
    else if (mode.value === 'null') label = 'native.explicitNull';
    else if (mode.value === 'value' && spec.kind === 'string' && !spec.choices?.length && !value.value) label = 'native.emptyString';
    bindMessage(supply, label, nativeLanguage());
  }
  function selectLoaderFile() {
    if (mode.value !== 'construction' || modelInput || !source.value) return;
    try {
      const recipe = JSON.parse(value.value);
      const loader = spec.name === 'self' ? recipe.loader : recipe;
      delete loader.source;
      loader.resource_id = source.value;
      value.value = JSON.stringify(recipe, null, 2);
    } catch (error) { showError(value, publicErrorMessage(error, nativeLanguage())); }
  }
  const showError = (editor, message) => {
    error.hidden = false; error.textContent = spec.name + ' · ' + message;
    editor.setAttribute('aria-invalid', 'true'); editor.setAttribute('aria-describedby', error.id);
  };
  enabled.addEventListener('change', updateSupply);
  const clearError = event => {
    if (error.hidden) return;
    const invalid = controls.querySelector('[aria-invalid]');
    if (event.target !== invalid && event.target !== mode && event.target !== enabled) return;
    invalid?.removeAttribute('aria-invalid'); invalid?.removeAttribute('aria-describedby');
    error.hidden = true; error.textContent = '';
  };
  row.addEventListener('input', clearError, true);
  row.addEventListener('change', clearError, true);
  source.addEventListener('change', selectLoaderFile);
  mode.addEventListener('change', update);
  value.addEventListener('input', updateSupply);
  upload.addEventListener('change', async () => {
    const file = upload.files[0]; if (!file) return;
    const sessionId = nativeView.session.session_id;
    upload.disabled = true; nativeAvailability(); nativeError(null);
    updateSupply();
    try {
      const path = `${sessionPath(nativeView.session.session_id)}/uploads/${crypto.randomUUID()}?input_type=attachment&filename=${encodeURIComponent(file.name)}`;
      const response = await fetch('/api/v1' + path, {method:'PUT', headers:{'Content-Type':'application/octet-stream'}, body:file});
      const data = await response.json(); if (!response.ok) throw new Error(data.error?.message || nativeLabel("attachment.uploadFailed"));
      if (sessionId !== nativeView.session.session_id) return;
      nativeView.resources.push(data); nativeRefreshSources(); source.value = data.resource_id; selectLoaderFile();
    } catch (error) { if (row.isConnected && sessionId === nativeView.session.session_id) showError(upload, publicErrorMessage(error, nativeLanguage())); }
    finally { upload.disabled = false; updateSupply(); nativeAvailability(); }
  });
  for (const control of [source, upload, modelChoice, genomeChoice, accepted, goOntology, goAnnotation, goOptions]) control.classList.add('native-wide');
  controls.append(goOntology, goAnnotation, goOptions, genomeChoice, mode, value, boolean, choice, source, upload, separator, column, sparseFormat, orientation, accepted, modelChoice);
  (spec.required ? element('native-inputs') : element('native-fields')).append(row); update();
  return {spec, enabled, mode, value, upload, showError, genomeChoice, goOntology, goAnnotation, goOptions, boolean, choice, source, separator, column, sparseFormat, orientation, accepted, modelChoice};
}
function nativeRefreshSources() {
  for (const row of nativeView.fields) {
    const previous = row.source.value;
    row.source.replaceChildren(nativeMessageOption('', 'native.chooseAnUploadedFile'), ...nativeView.resources.map(r => nativeOption(r.resource_id, r.label)));
    row.source.value = previous;
    const selected = row.accepted.value;
    const language = element('native-package').selectedOptions[0]?.dataset.language;
    const choices = (nativeView.session?.calls || []).flatMap((call, i) => (call.outputs || [])
      .filter(output => output.encoding !== 'r' || language === 'R').map(output => {
        const option = nativeOption(JSON.stringify({revision_id:call.revision_id, output:output.key}), '');
        return bindLocaleText(option, nativeLanguage(), locale => {
          const key = output.key.startsWith('modified:') ? uiMessage(locale, "native.modifiedArgument", {name: output.key.slice(9)})
            : output.key === 'return' ? uiMessage(locale, "native.returnValue") : output.key;
          return `${i+1}. ${call.function} · ${key} · ${output.type.split('.').pop()}${output.shape ? ' ' + output.shape.join(' × ') : ''}`;
        });
      }));
    row.accepted.replaceChildren(nativeMessageOption('', 'native.chooseAnAcceptedOutput'), ...choices); row.accepted.value = selected;
  }
}
function nativeValue(row) {
  if (row.spec.choices?.length) return JSON.parse(row.choice.value);
  if (row.spec.kind === 'boolean') return row.boolean.value === 'true';
  if (row.spec.kind === 'string') return row.value.value;
  const value = JSON.parse(row.value.value);
  if (row.spec.kind === 'integer' && !Number.isSafeInteger(value)) throw new Error(uiMessage(nativeLanguage(), "native.integerRange", {name: row.spec.name}));
  if (row.spec.kind === 'number' && !Number.isFinite(value)) throw new Error(nativeLabel('native.number'));
  return value;
}
element('native-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (element('native-run').disabled) return;
  nativeError(null);
  let field, editor;
  const body = {call_id:crypto.randomUUID(), expected_generation:nativeView.session.generation, package:element('native-package').value, function:element('native-function').value, inputs:{}, parameters:{}, outputs:{}};
  try {
    for (const row of nativeView.fields) {
      if (!row.enabled.checked) continue;
      field = row;
      const key = row.spec.name, mode = row.mode.value;
      editor = row.value;
      if (mode === 'value') editor = row.spec.choices?.length ? row.choice : row.spec.kind === 'boolean' ? row.boolean : row.value;
      if (mode === 'accepted') editor = row.accepted;
      if (mode === 'library_genome') editor = row.genomeChoice;
      if (!editor.hidden && !editor.validity.valid) throw new Error(editor.validationMessage);
      if (mode === 'null') body.parameters[key] = null;
      else if (mode === 'value') body.parameters[key] = nativeValue(row);
      else if (mode === 'output') body.outputs[key] = row.value.value;
      else if (mode === 'array') body.inputs[key] = {adapter:mode, value:JSON.parse(row.value.value)};
      else if (mode === 'seam_tokenizer') body.inputs[key] = {adapter:mode};
      else if (mode === 'library_genome') {
        if (!row.genomeChoice.value) throw new Error(nativeLabel("native.selectGenome"));
        body.inputs[key] = {adapter:mode, resource_id:row.genomeChoice.value};
      }
      else if (mode === 'library_state_dict') body.inputs[key] = {adapter:mode, model_resource_id:row.modelChoice.value};
      else if (mode === 'goea_study') {
        const population = JSON.parse(row.value.value);
        editor = row.goOptions;
        body.inputs[key] = {adapter:mode, ontology_resource:row.goOntology.value, annotation_resource:row.goAnnotation.value,
          population, options:JSON.parse(row.goOptions.value || '{}')};
      }
      else if (mode === 'construction') body.inputs[key] = ['model', 'seam_model'].includes(key)
        ? {...JSON.parse(row.value.value || '{}'),adapter:'model',model_resource_id:row.modelChoice.value} : JSON.parse(row.value.value);
      else if (mode === 'accepted') body.inputs[key] = {adapter:mode, ...JSON.parse(row.accepted.value)};
      else {
        editor = row.source;
        if (!row.source.value) throw new Error(uiMessage(nativeLanguage(), "native.chooseFile", {name: key}));
        body.inputs[key] = {adapter:mode, resource_id:row.source.value};
        if (['dataframe','matrix','column'].includes(mode)) body.inputs[key].separator = row.separator.value;
        if (mode === 'column') body.inputs[key].column = row.column.value;
        if (mode === 'sparse') body.inputs[key].format = row.sparseFormat.value;
        if (mode === 'r_matrix') { body.inputs[key].format = 'h5ad'; body.inputs[key].orientation = row.orientation.value; }
      }
    }
    field = null;
    nativeView.submitting = true; nativeAvailability();
    element('native-status').replaceChildren(nativeMessage('span', 'native.submittingFunction'));
    await api(`/native/sessions/${nativeView.session.session_id}/calls`, 'POST', body);
    nativeView.active = body.call_id; nativeRememberCall(body.call_id);
    element('native-cancel').hidden = false;
    element('native-status').replaceChildren(nativeMessage('span', 'native.submitted'));
    nativePoll();
  } catch (error) {
    if (field) {
      nativePane('config');
      const group = editor.closest('details');
      if (group) group.open = true;
      field.showError(editor, error.message);
      editor.focus();
    } else { nativeError(error); element('native-status').textContent = ''; }
  } finally { nativeView.submitting = false; nativeAvailability(); }
});
async function nativePoll() {
  const sessionId = nativeView.session.session_id, callId = nativeView.active;
  try {
    const session = await api(`/native/sessions/${sessionId}`);
    if (sessionId !== nativeView.session.session_id || callId !== nativeView.active) return;
    nativeView.session = session; nativeRenderResults();
    const call = session.calls.find(r => r.call_id === callId);
    const status = element('native-status');
    if (status.dataset.call !== callId || !status.firstElementChild) {
      status.dataset.call = callId;
      status.replaceChildren(nativeText('span', ''));
    }
    bindLocaleText(status.firstElementChild, nativeLanguage(), locale => nativeCallStatus(call?.status || 'submitted', locale));
    const panel = status.querySelector('.execution-progress');
    if (call?.training_progress) {
      const view = panel || status.appendChild(executionProgressPanel());
      view.updateProgress(scientificProgress(call.training_progress, nativeLanguage(), call.function, callId), nativeLanguage());
    } else {
      panel?.remove();
    }
    if (call && ['succeeded','failed','cancelled','interrupted','awaiting_acceptance'].includes(call.status)) {
      nativeView.active = null; element('native-cancel').hidden = true; nativeAvailability(); nativeRefreshSources(); return;
    }
    nativeView.timer = setTimeout(nativePoll, POLL_INTERVAL_MS);
  } catch (error) { nativeError(error); }
}
element('native-cancel').addEventListener('click', async () => {
  const button = element('native-cancel');
  if (button.disabled || !nativeView.active) return;
  button.disabled = true;
  try { await api(`/native/sessions/${nativeView.session.session_id}/calls/${nativeView.active}/cancel`, 'POST', {}); }
  catch (error) { nativeError(error); }
  finally { button.disabled = false; }
});
function nativeCallStatus(status, language = nativeLanguage()) {
  const labels = {succeeded:'native.completed', failed:'progress.failed', interrupted:'status.interrupted', cancelled:'status.cancelled',
    submitted:'native.submitted', running:'progress.running', finalizing:'native.finalizing', planning:'status.planning', validated:'native.validated',
    awaiting_acceptance:'native.awaitingAcceptance'};
  return Object.hasOwn(labels, status) ? uiMessage(language, labels[status]) : status;
}
function nativeRememberCall(call) {
  nativeView.selectedCall = call;
  try { sessionStorage.setItem('agent.native.inspected', JSON.stringify({session: nativeView.session.session_id, call})); } catch (_) {}
}
element('native-history').addEventListener('change', event => {
  if (event.target.value === nativeView.selectedCall) return;
  nativeRememberCall(event.target.value);
  nativeRenderResults();
  fadeIn(element('native-call-results'), 140);
});
function nativeRenderResults() {
  const container = element('native-call-results');
  const {session_id, calls} = nativeView.session;
  bindLocaleText(element('native-session-id'), nativeLanguage(), locale => uiMessage(locale, 'native.session') + ' · ' + session_id);
  container.setAttribute('aria-busy', 'false');
  const history = element('native-history');
  element('native-history-controls').hidden = !calls.length;
  if (!calls.length) {
    const empty = nativeText('div', '', 'native-empty');
    empty.append(nativeMessage('h3', 'native.empty'), nativeMessage('p', 'native.emptyHelp', 'muted small'));
    history.replaceChildren(); container.replaceChildren(empty); return;
  }
  const call = calls.find(item => item.call_id === nativeView.selectedCall) || calls.at(-1);
  nativeView.selectedCall = call.call_id;
  const options = [...calls].reverse().map((item, i) => bindLocaleText(nativeOption(item.call_id, ''), nativeLanguage(),
    locale => [i === 0 ? uiMessage(locale, 'native.latest') : '', item.function, item.call_id, nativeCallStatus(item.status, locale)].filter(Boolean).join(' · ')));
  history.replaceChildren(...options); history.value = call.call_id;
  const previous = container.firstElementChild;
  // Accepted Revisions are immutable. A poll for another call must leave this reader mounted.
  if (call.revision_id && previous?.dataset.revision === call.revision_id && previous.dataset.call === call.call_id) return;
  const section = nativeText('article', '', 'native-result');
  section.dataset.call = call.call_id;
  if (call.revision_id) section.dataset.revision = call.revision_id;
  const status = call.preview?.native_status;
  section.append(bindLocaleText(nativeText('p', '', call.status === 'failed' ? 'turn-error' : 'muted small'),
    nativeLanguage(), locale => nativeCallStatus(call.status, locale)),
    call.function ? nativeText('h3', call.function) : nativeMessage('h3', 'native.functionCall'));
  if (status?.status === 'partial') section.append(nativeMessage('p', 'native.partialScientificResult'));
  if (status?.component_failures?.length) {
    section.append(nativeText('p', nativeLabel('native.incompleteNativeComponents') + ' · ' + status.component_failures.join(', '), 'turn-error'));
  }
  if (status?.diagnostics?.length) section.append(nativeText('p', status.diagnostics.join(' '), 'turn-error'));
  if (status?.disabled?.length) section.append(nativeText('p', nativeLabel('native.disabledByNativeOptions') + ' · ' + status.disabled.join(', ')));
  if (call.status === 'awaiting_acceptance') {
    const recovering = nativeView.recovering === call.call_id;
    const recover = nativeMessage('button', recovering ? 'native.recovering' : 'native.finishSavedResult');
    recover.type = 'button'; recover.disabled = recovering;
    recover.addEventListener('click', async () => {
      if (recover.disabled || nativeView.recovering) return;
      nativeView.recovering = call.call_id;
      recover.disabled = true; bindMessage(recover, 'native.recovering', nativeLanguage());
      try {
        const session = await api(`/native/sessions/${session_id}/calls/${call.call_id}/recover`, 'POST', {});
        if (session_id === nativeView.session.session_id && session.generation >= nativeView.session.generation) {
          nativeView.session = session; nativeRenderResults(); nativeRefreshSources();
          const recovered = session.calls.find(item => item.call_id === call.call_id);
          if (!nativeView.active && recovered && element('native-status').dataset.call === call.call_id)
            element('native-status').replaceChildren(bindLocaleText(nativeText('span', ''), nativeLanguage(), locale => nativeCallStatus(recovered.status, locale)));
        }
      } catch (error) { if (recover.isConnected) recover.after(nativeText('p', publicErrorMessage(error, nativeLanguage()), 'turn-error')); }
      finally {
        nativeView.recovering = null;
        recover.disabled = false; bindMessage(recover, 'native.finishSavedResult', nativeLanguage());
        if (!recover.isConnected && nativeView.selectedCall === call.call_id && nativeView.session.session_id === session_id) nativeRenderResults();
      }
    });
    section.append(recover);
  }
  if (call.native_error) section.append(nativeText('p', uiMessage(nativeLanguage(), "native.executionDiagnostic", {execution: call.native_error.native_execution, diagnostic: call.native_error.message}), 'turn-error'));
  if (call.error) section.append(nativeText('p', publicErrorMessage(call.error, nativeLanguage()), 'turn-error'));
  if (!call.native_error) for (const message of new Set((call.errors || []).map(e => publicErrorMessage(e, nativeLanguage()))))
    section.append(nativeText('p', message, call.status === 'cancelled' ? 'muted small' : 'turn-error'));
  const downloads = new Map((call.downloads || []).map(d => [d.filename, d]));
  const shownImages = new Set(), shownFiles = new Set();
  const image = (container, file) => {
    if (shownImages.has(file) || !/\.(png|jpg|jpeg|webp)$/i.test(file)) return;
    shownImages.add(file);
    if (!downloads.has(file)) { container.append(nativeMessage('p', 'native.previewUnavailable', 'muted small')); return; }
    const download = downloads.get(file), url = nativeDownloadUrl(call, download);
    const figure = document.createElement('figure');
    const img = document.createElement('img'); img.className = 'analysis-figure'; img.alt = call.function + ' · ' + file; img.loading = 'lazy';
    const caption = nativeText('figcaption', ''); caption.append(nativeText('code', file));
    if (/\.png$/i.test(file)) {
      caption.append(inspectFigureButton(img.alt, nativeLanguage(), () => nativeInspectFigure(url, img.alt)));
    } else {
      // Other image formats use the browser's fullscreen reader on the already decoded source.
      const inspect = nativeMessage('button', 'figure.inspectAction', 'secondary inspect-figure'); inspect.type = 'button';
      inspect.setAttribute('aria-label', nativeLabel('figure.inspectAction') + ' · ' + img.alt);
      inspect.addEventListener('click', async () => {
        try { await img.requestFullscreen(); } catch { caption.append(nativeMessage('span', 'results.previewUnavailable', 'turn-error')); }
      });
      caption.append(inspect);
    }
    img.addEventListener('error', () => { img.hidden = true; caption.prepend(nativeMessage('span', 'native.previewUnavailable')); });
    img.src = url; figure.append(img, caption); container.append(figure);
  };
  if (call.preview) {
    const values = [[null, call.preview.return_value], ...Object.entries(call.preview.modified_inputs || {})];
    for (const [name, value] of values) {
      const heading = name === null ? nativeMessage('h4', 'native.returnValue')
        : bindLocaleText(nativeText('h4', ''), nativeLanguage(),
          locale => uiMessage(locale, 'native.modifiedInput') + ' · ' + name);
      section.append(heading);
      if (value) {
        try { nativeRenderValue(section, value, image); }
        catch { section.append(nativeMessage('p', 'native.previewUnavailable', 'turn-error')); }
      } else section.append(nativeMessage('p', 'native.previewUnavailable', 'muted small'));
    }
    if (call.preview.produced_files?.length) {
      section.append(nativeMessage('h4', 'native.producedFiles'));
      for (const file of call.preview.produced_files) {
        const download = downloads.get(file.file);
        if (download && !shownFiles.has(file.file)) nativeRenderDownload(section, call, download, file.name);
        if (!download) section.append(nativeText('p', file.file + ' · ' + nativeLabel('native.downloadUnavailable')));
        shownFiles.add(file.file); image(section, file.file);
      }
    }
    if (call.status === 'succeeded' && status?.status !== 'partial' && call.preview.return_value?.encoding === 'json' && call.preview.return_value.value === null && !Object.keys(call.preview.modified_inputs || {}).length && !call.preview.produced_files?.length) section.append(nativeMessage('p', 'native.completedWithoutADataResult'));
  }
  if (!call.preview && call.status === 'succeeded') section.append(nativeMessage('p', 'native.previewUnavailable', 'muted small'));
  const remaining = (call.downloads || []).filter(d => !shownFiles.has(d.filename));
  if (remaining.length) {
    const files = nativeText('details', ''); files.open = true;
    files.append(nativeMessage('summary', 'native.downloads'));
    for (const download of remaining) nativeRenderDownload(files, call, download, download.label);
    section.append(files);
  }
  nativeProvenance(section, call, session_id);
  container.replaceChildren(section);
}
const compactPanes = matchMedia("(max-width: 900px)");
placePaneControls(compactPanes.matches);
compactPanes.addEventListener("change", event => placePaneControls(event.matches));

let initialMode;
try { initialMode = sessionStorage.getItem('agent.mode'); } catch (_) {}
selectAgentMode(initialMode === 'native' ? 'native' : 'research');

function nativeDownloadUrl(call, download) {
  return `/api/v1/sessions/${nativeView.session.session_id}/revisions/${call.revision_id}/scientific-artifacts/${download.handle}`;
}
function nativeInspectFigure(url, title) {
  // The shared viewer normally lives inside the hidden research pane.
  const viewer = element('artifact-viewer');
  if (viewer.open) return;
  element('native-workspace').append(viewer);
  openFigureViewer(url, title, true, nativeLanguage());
}
element('artifact-viewer').addEventListener('close', event => {
  const viewer = event.currentTarget;
  if (!viewer.open && viewer.parentNode === element('native-workspace')) element('artifact-panel').before(viewer);
});
function nativeRenderDownload(container, call, download, label) {
  const line = nativeText('div', '', 'native-download');
  const detail = nativeText('div', ''); detail.append(nativeText('code', download.filename));
  if (download.size_bytes != null) detail.append(nativeText('div', formatBytes(download.size_bytes), 'muted small'));
  const link = nativeMessage('a', 'results.download');
  link.href = nativeDownloadUrl(call, download); link.download = download.filename;
  link.title = label || download.filename;
  link.setAttribute('aria-label', nativeLabel('results.download') + ' · ' + download.filename);
  guardDownload(link, nativeLanguage());
  line.append(detail, link); container.append(line);
}
function nativeFacts(container, entries) {
  const list = nativeText('dl', '', 'session-summary');
  for (const [label, value] of entries) {
    if (value == null || value === '') continue;
    list.append(nativeMessage('dt', label), nativeText('dd', value));
  }
  if (list.childElementCount) container.append(list);
}
function nativeProvenance(section, call, sessionId) {
  const details = nativeText('details', '');
  details.append(nativeMessage('summary', 'native.callDetails'));
  nativeFacts(details, [['native.callId', call.call_id], ['conversation.revision', call.revision_id]]);
  section.append(details);
  if (!call.revision_id) return;
  const content = nativeText('div', ''); details.append(content);
  details.addEventListener('toggle', async () => {
    if (!details.open || content.childNodes.length) return;
    content.textContent = nativeLabel('native.loading');
    try {
      const revision = await api(sessionPath(sessionId) + '/revisions/' + encodeURIComponent(call.revision_id));
      if (!section.isConnected || nativeView.session.session_id !== sessionId || nativeView.selectedCall !== call.call_id) return;
      if (revision.revision_id !== call.revision_id || revision.turn_id !== call.call_id) throw new Error(nativeLabel('native.callDetailsUnavailable'));
      content.replaceChildren();
      nativeFacts(content, [['native.runIdentity', revision.run_id]]);
      for (const method of revision.methods || []) {
        const args = method.provenance?.arguments;
        if (args) {
          content.append(nativeMessage('h5', 'native.recordedArguments'), nativeText('pre', JSON.stringify(args, null, 2)));
        }
      }
      for (const artifact of revision.scientific_artifacts || []) {
        if (artifact.revision_id !== call.revision_id || artifact.turn_id !== call.call_id) continue;
        content.append(nativeText('h5', artifact.filename));
        nativeFacts(content, [['native.handle', artifact.handle], ['native.sourceSha256', artifact.sha256],
          ['native.sourceBytes', artifact.size_bytes], ['native.sourceMime', artifact.source_step?.content_type]]);
      }
    } catch (error) {
      content.replaceChildren(nativeText('p', publicErrorMessage(error, nativeLanguage()), 'turn-error'));
      const retry = nativeMessage('button', 'attachment.retry', 'secondary'); retry.type = 'button';
      retry.addEventListener('click', () => { content.replaceChildren(); details.dispatchEvent(new Event('toggle')); });
      content.append(retry);
    }
  });
}
function nativeRenderValue(container, value, image) {
  const identity = [value.type, value.shape?.join(' × '), value.dtype, value.file].filter(Boolean).join(' · ');
  container.append(nativeText('code', identity));
  if (value.encoding === 'matplotlib') {
    image(container, value.file);
    if (value.limitation) container.append(nativeMessage('p', 'native.figurePreviewOnly', 'muted small'));
  }
  if (value.encoding === 'r') {
    nativeFacts(container, [['native.rType', value.r_type], ['native.classes', value.classes?.join(', ')],
      ['native.slots', value.slots?.join(', ')], ['native.names', value.names?.join(', ')]]);
    if (value.restoration) container.append(nativeMessage('p', 'native.rdsRestoration', 'muted small'));
  }
  if (['dataframe','series','polars'].includes(value.encoding) && value.preview) {
    const polars = value.encoding === 'polars';
    const data = polars ? null : JSON.parse(value.preview);
    const columns = polars ? Object.keys(value.preview[0] || {}) : data.columns || [data.name ?? nativeLabel('native.value')];
    const rows = polars ? value.preview.map(row => columns.map(name => row[name])) : data.data;
    const table = document.createElement('table');
    const region = nativeText('div', '', 'native-table');
    region.tabIndex = 0; region.setAttribute('role', 'region'); region.setAttribute('aria-label', identity);
    const caption = table.createCaption();
    bindLocaleText(caption, nativeLanguage(),
      locale => (value.file || value.type) + ' · ' + uiMessage(locale, 'native.previewRows') + ' '
        + new Intl.NumberFormat(displayLocale(locale)).format(rows.length));
    const header = table.createTHead().insertRow();
    const numeric = columns.map((_, i) => rows.some(row => typeof (Array.isArray(row) ? row[i] : row) === 'number') &&
      rows.every(row => { const item = Array.isArray(row) ? row[i] : row; return item == null || typeof item === 'number'; }));
    if (data?.index) {
      const th = nativeText('th', data.index_name ?? nativeLabel('native.index')); th.scope = 'col'; header.append(th);
    }
    for (const [i, label] of columns.entries()) {
      const th = nativeText('th', String(label), numeric[i] ? 'numeric' : ''); th.scope = 'col'; header.append(th);
    }
    const body = table.createTBody();
    rows.forEach((values, i) => {
      const row = body.insertRow();
      if (data?.index) { const index = nativeText('th', String(data.index[i])); index.scope = 'row'; row.append(index); }
      (Array.isArray(values) ? values : [values]).forEach((item, j) => {
        row.append(nativeText('td', typeof item === 'string' ? item : JSON.stringify(item), numeric[j] ? 'numeric' : ''));
      });
    });
    region.append(table); container.append(region);
  } else if (value.preview !== undefined) container.append(nativeText('pre', typeof value.preview === 'string' ? value.preview : JSON.stringify(value.preview, null, 2)));
  if (value.items) {
    for (const [i, item] of value.items.entries()) {
      container.append(nativeText('h5', value.encoding === 'dict' ? JSON.stringify('value' in item.key ? item.key.value : item.key) : nativeLabel('native.member') + ' ' + i));
      nativeRenderValue(container, value.encoding === 'dict' ? item.value : item, image);
    }
    if (!value.items.length) container.append(nativeMessage('p', 'native.emptyCollection', 'muted small'));
  }
  if (value.encoding === 'json') container.append(nativeText('pre', JSON.stringify(value.value, null, 2)));
  if (!value.shape && !value.file && !value.items && value.preview === undefined && value.encoding !== 'json') {
    container.append(nativeMessage('p', 'native.previewUnavailable', 'muted small'));
  }
  if (value.length !== undefined) nativeFacts(container, [['native.length', value.length]]);
}
