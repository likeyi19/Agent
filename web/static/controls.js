"use strict";

const THEME_KEY = "agent.web.theme.v1";
function restoreTheme() {
  try {
    return localStorage.getItem(THEME_KEY) === "dark" ? "dark" : "light";
  } catch (_) { return "light"; }
}
document.documentElement.dataset.theme = restoreTheme();
const element = (id) => document.getElementById(id);
const inlineActivity = element("inline-activity");

const state = {language: navigator.language, models: [], reasoningEfforts: new Map()};
const RECENT_SESSIONS_KEY = "agent.web.recent-conversations";
const nativeLanguage = () => state.language;
function refreshLocalePreference() {
  localizeChrome(state.language, true);
  for (const option of languageMenu.children) {
    option.setAttribute('aria-checked', String(option.value === (manualLocale || '')));
  }
}
function recentSessions() {
  try {
    const rows = JSON.parse(localStorage.getItem(RECENT_SESSIONS_KEY) || "[]");
    return Array.isArray(rows) ? rows.filter((r) => r && typeof r.id === "string"
      && r.id.length > 0 && typeof r.label === "string") : [];
  } catch (_) { return []; }
}

function writeRecentSessions(rows) {
  try { localStorage.setItem(RECENT_SESSIONS_KEY, JSON.stringify(rows)); } catch (_) {}
}

function rememberSession(view, add) {
  const rows = recentSessions();
  const previous = rows.find((r) => r.id === view.id);
  if (!view.title && previous) {
    writeRecentSessions(rows.filter((r) => r.id !== view.id));
  } else if (view.title && (previous || add)) {
    const row = {id: view.id, label: view.title};
    if (add) writeRecentSessions([row, ...rows.filter((r) => r.id !== row.id)]);
    else if (previous.label !== row.label) writeRecentSessions(rows.map((r) => r === previous ? row : r));
  }
  renderRecentSessions();
}

function renderRecentSessions() {
  const rows = recentSessions();
  const list = element("recent-sessions");
  const current = state.chat?.id;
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
      button.disabled = false;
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
  const lines = text.split(/\r?\n/);
  const cells = line => {
    const text = line.trim();
    const pipes = [...text.matchAll(/\\[\\|]|\|/g)].filter(match => match[0] === "|");
    if (!pipes.length) return null;
    const values = [];
    let start = 0;
    for (const {index} of pipes) {
      if (index !== 0) values.push(text.slice(start, index).trim().replace(/\\\|/g, "|"));
      start = index + 1;
    }
    if (start < text.length) values.push(text.slice(start).trim().replace(/\\\|/g, "|"));
    return values;
  };
  let block = null, fence = null;
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (!line.trim()) { block = null; continue; }
    const delimiter = /^ {0,3}(`{3,}|~{3,})(.*)$/.exec(line);
    if (delimiter) {
      if (!fence) fence = delimiter[1];
      else if (delimiter[1].startsWith(fence) && !delimiter[2].trim()) fence = null;
    }
    const atx = !fence && /^ {0,3}(#{1,6})(?=[ \t]|$)(.*)$/.exec(line);
    if (atx) {
      const heading = document.createElement("h" + atx[1].length);
      inline(heading, atx[2].replace(/[ \t]+#+[ \t]*$/, "").trim());
      body.append(heading);
      block = null;
      continue;
    }
    const following = lines[i + 1]?.trim() || "";
    const divider = /^:?-+:?$/.test(following) ? [following]
      : /^[| :\-]+$/.test(following) ? cells(following) : null;
    const header = divider?.length ? cells(line) : null;
    if (header?.length === divider?.length && header?.length &&
        divider.every(value => /^:?-+:?$/.test(value))) {
      const wrapper = document.createElement("div"); wrapper.className = "scientific-table";
      wrapper.tabIndex = 0;
      const table = document.createElement("table");
      bindMessageLabel(table, "conversation.responseTable", language);
      const alignments = divider.map(value => value.endsWith(":") ? (value.startsWith(":") ? "center" : "right") : "left");
      const row = (section, values, tag) => {
        const tr = section.insertRow();
        values.forEach((value, index) => {
          const cell = document.createElement(tag);
          if (tag === "th") cell.scope = "col";
          cell.dataset.align = alignments[index];
          inline(cell, value); tr.append(cell);
        });
      };
      row(table.createTHead(), header, "th");
      const rows = table.createTBody();
      i += 1;
      while (i + 1 < lines.length) {
        const values = cells(lines[i + 1]);
        if (!values?.length || values.length > header.length) break;
        row(rows, header.map((_, index) => values[index] ?? ""), "td"); i += 1;
      }
      wrapper.append(table); body.append(wrapper);
      block = null;
      continue;
    }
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
  else { title.textContent = ""; title.append(bindMessage(document.createElement("span"), "conversation.researcher", state.language)); }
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
function scientificTable(label, header, rows) {
  const wrapper = document.createElement("div"); wrapper.className = "scientific-table";
  wrapper.tabIndex = 0;
  const table = document.createElement("table"); table.setAttribute("aria-label", label);
  const head = table.createTHead().insertRow();
  for (const value of header) {
    const cell = document.createElement("th"); cell.scope = "col"; cell.textContent = value; head.append(cell);
  }
  const body = table.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) {
      const cell = row.insertCell();
      cell.textContent = value;
      if (/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(value.trim())) cell.className = "numeric";
    }
  }
  wrapper.append(table);
  return wrapper;
}

const UI_ALIASES = {"zh-CN": "zh(?:-Hans(?:-[a-z]{2}|-[0-9]{3})?|-CN|-SG)?", "zh-TW": "zh(?:-Hant(?:-[a-z]{2}|-[0-9]{3})?|-TW|-HK|-MO)"};
const UI_LOCALE_TAG = new RegExp("^([a-z]{2,8}(?:-[a-z]{4})?(?:-[a-z]{2}|-[0-9]{3})?)((?:-(?:[a-z0-9]{5,8}|[0-9][a-z0-9]{3}))*)((?:-[0-9a-wy-z](?:-[a-z0-9]{2,8})+)*)(?:-x(?:-[a-z0-9]{1,8})+)?$", "i");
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
  const text = UI_CATALOG[displayLocale(language)]?.[id] ?? UI_CATALOG.en[id] ?? id;
  return text.replace(/\{(\w+)\}/g, (match, key) => slots[key] ?? match);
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

function bindMessageLabel(node, id, language, slots, suffix = /** @type {string|Function} */ ("")) {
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

function trainingNumber(value, precision = 5) {
  if (!Number.isFinite(value)) return "—";
  return value && (Math.abs(value) < .001 || Math.abs(value) >= 1e5)
    ? value.toExponential(precision - 2) : String(Number(value.toPrecision(precision)));
}

function trainingReading(row, language, latest) {
  const step = uiMessage(language, "progress.step", row);
  const loss = row.split === "val" ? uiMessage(language, "progress.validation")
    : row.aggregation === "epoch_to_date" ? uiMessage(language, "progress.epoch", row)
    : row.window_steps > 1 ? uiMessage(language, "progress.mean", {count: row.window_steps})
    : uiMessage(language, "progress.total");
  const rate = uiMessage(language, row.lr_timing === "iteration" ? "progress.iterationRate" : "progress.scheduled");
  const timing = latest && latest.step !== row.step && uiMessage(language, "progress.step", latest);
  return [row.phase, step, loss, !latest && trainingNumber(row.loss), timing,
    rate, !latest && trainingNumber(row.learning_rate)].filter(Boolean).join(" · ");
}

function trainingPlot() {
  const plot = document.createElement("div");
  plot.className = "training-plot";
  plot.tabIndex = 0;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 100 100");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  const line = document.createElementNS(svg.namespaceURI, "polyline");
  line.setAttribute("vector-effect", "non-scaling-stroke");
  svg.append(line);
  const marker = document.createElement("span");
  marker.className = "training-marker";
  const tip = document.createElement("output");
  const ticks = document.createElement("div");
  ticks.setAttribute("aria-hidden", "true");
  plot.append(ticks, svg, marker, tip);
  let points = [], index, field, language;
  function inspect(i) {
    index = i;
    const {x, y, row} = points[i ?? points.length - 1];
    marker.style.left = x + "%";
    marker.style.top = y + "%";
    tip.hidden = i == null;
    if (!tip.hidden) {
      tip.style.left = x > 50 ? "0" : "auto";
      tip.style.right = x > 50 ? "auto" : "0";
      tip.textContent = [row.phase, uiMessage(language, "progress.step", row),
        uiMessage(language, "progress.epochNumber", row)].filter(Boolean).join(" · ") + "\n" + row[field];
    }
  }
  plot.addEventListener("pointermove", event => {
    const box = plot.getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width * 100;
    inspect(points.reduce((best, point, i) =>
      Math.abs(point.x - x) < Math.abs(points[best].x - x) ? i : best, 0));
  });
  plot.addEventListener("pointerleave", () => inspect(null));
  plot.addEventListener("blur", () => inspect(null));
  plot.addEventListener("keydown", event => {
    if (event.key === "Escape") return inspect(null);
    if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    const next = (index ?? points.length - 1) + (event.key === "ArrowLeft" ? -1 : 1);
    inspect(Math.max(0, Math.min(next, points.length - 1)));
  });
  plot.draw = (history, selection, label, locale) => {
    const [split, key] = selection.split(".");
    const rows = history.filter(row => row.split === split && Number.isFinite(row[key]));
    const values = rows.map(row => row[key]);
    const position = row => row.chart_step ?? row.step;
    const first = position(rows[0]), last = position(rows.at(-1));
    let min = Infinity, max = -Infinity;
    for (const n of values) { min = Math.min(min, n); max = Math.max(max, n); }
    const pad = (max - min || Math.abs(max) || 1) * .08;
    const low = min >= 0 ? Math.max(0, min - pad) : min - pad, high = max + pad;
    const hovered = points[index] && position(points[index].row);
    field = key;
    language = locale;
    plot.setAttribute("aria-label", label + " · " + uiMessage(language, "progress.step", rows.at(-1)) + " · " + values.at(-1));
    points = rows.map(row => ({row, x: first === last ? 50 : 100 * (position(row) - first) / (last - first),
      y: 100 * (high - row[key]) / (high - low)}));
    line.setAttribute("points", points.map(p => p.x + "," + p.y).join(" "));
    ticks.replaceChildren();
    const scale = Math.max(Math.abs(high), Math.abs(low));
    const decimals = Math.max(0, 1 - Math.floor(Math.log10(high - low)));
    const precision = Math.max(1, Math.min(5, Math.ceil(Math.log10(scale / (high - low))) + 2));
    const divisions = min === max ? 4 : 3;
    for (let i = 0; i <= divisions; ++i) {
      const tick = document.createElement("span");
      tick.className = "training-y";
      tick.style.top = (100 * i / divisions) + "%";
      const value = high - (high - low) * i / divisions;
      tick.textContent = scale < .001 || scale >= 1e5 || decimals > 6
        ? trainingNumber(value, precision + 1) : Number(value.toFixed(decimals)).toString();
      ticks.append(tick);
    }
    const intervals = Math.min(points.length - 1, 3);
    let previous = -Infinity;
    for (let i = 0; i <= intervals; ++i) {
      const {x, row} = points[intervals ? Math.round(i * (points.length - 1) / intervals) : 0];
      if (i && i < intervals && (x - previous < 20 || x > 80)) continue;
      previous = x;
      const step = position(row);
      const tick = document.createElement("span");
      tick.className = "training-x";
      tick.style.left = x + "%";
      tick.textContent = i === 0 ? uiMessage(language, "progress.step", {step}) : step;
      ticks.append(tick);
    }
    const next = points.findIndex(p => position(p.row) === hovered);
    inspect(next < 0 ? null : next);
  };
  return plot;
}

function trainingCurve() {
  const area = document.createElement("div");
  area.className = "training-view";
  const readings = document.createElement("dl");
  readings.className = "training-readings";
  readings.tabIndex = 0;
  const note = document.createElement("span");
  note.className = "training-note";
  const loss = document.createElement("dd"), rate = document.createElement("dd");
  const lossLabel = document.createElement("dt"), rateLabel = document.createElement("dt");
  readings.append(lossLabel, loss, rateLabel, rate);
  const details = document.createElement("details");
  details.className = "training-curve";
  const title = document.createElement("summary");
  const metric = document.createElement("select");
  metric.dataset.selectionMenu = "navigation";
  const plot = trainingPlot();
  details.append(title, metric, plot);
  area.append(readings, note, details);
  let history, language, version, attempt;
  function draw() {
    if (details.open && metric.value) plot.draw(history, metric.value, metric.selectedOptions[0].label, language);
  }
  details.addEventListener("toggle", draw);
  metric.addEventListener("change", draw);
  area.update = (detail, locale) => {
    const latest = detail.history.at(-1);
    const next = [detail.attempt, displayLocale(locale), latest.phase, latest.step, latest.split].join("/");
    if (version === next) return;
    if (attempt !== detail.attempt) {
      details.open = false;
      metric.replaceChildren();
    }
    version = next;
    attempt = detail.attempt;
    language = locale;
    history = detail.history;
    const train = history.findLast(row => row.split === "train") || latest;
    lossLabel.textContent = uiMessage(language, train.split === "val" ? "progress.validationLoss" : "progress.total");
    rateLabel.textContent = uiMessage(language, "progress.rate");
    loss.textContent = trainingNumber(train.loss);
    rate.textContent = trainingNumber(latest.learning_rate);
    note.textContent = trainingReading(train, language, latest)
      + (detail.sampled ? " · " + uiMessage(language, "progress.sampled") : "");
    readings.setAttribute("aria-label", note.textContent);
    title.textContent = uiMessage(language, "progress.curve");
    metric.setAttribute("aria-label", uiMessage(language, "progress.metric"));
    const labels = {loss: "progress.total", sr_loss: "progress.signal", cca_loss: "progress.alignment",
      classification_loss: "progress.classification", learning_rate: "progress.rate",
      classifier_learning_rate: "progress.classifierRate", backbone_learning_rate: "progress.backboneRate",
      acc: "summary.field.accuracy", kappa: "summary.field.cohenKappa", macro_f1: "summary.field.macroF1",
      best_val_loss: "progress.bestValidation"};
    const options = new Map();
    for (const row of history) {
      for (const [field, value] of Object.entries(row)) {
        if (["step", "epoch", "window_steps", "chart_step"].includes(field) || !Number.isFinite(value)) continue;
        if (row.split === "val" && field === "learning_rate" && train.split === "train") continue;
        if (field === "best_val_loss" && row.split === "train") continue;
        const key = row.split + "." + field;
        if (options.has(key)) continue;
        const label = labels[field] ? uiMessage(language, labels[field]) : field.replaceAll("_", " ").toUpperCase();
        options.set(key, row.split === "train" || field === "best_val_loss" ? label : field === "loss" ? uiMessage(language, "progress.validationLoss")
          : uiMessage(language, "progress.validation") + " · " + label);
      }
    }
    const selection = metric.value && metric.dataset.hasTrain === "true" ? metric.value : "train.loss";
    metric.dataset.hasTrain = String(options.has("train.loss"));
    const choices = Array.from(options, ([key, label]) => new Option(label, key));
    if (choices.some((option, i) => option.label !== metric.options[i]?.label || option.value !== metric.options[i]?.value)
        || choices.length !== metric.options.length) {
      metric.replaceChildren(...choices);
      if (options.has(selection)) metric.value = selection;
    }
    plot.hidden = !choices.length;
    draw();
  };
  return area;
}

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
    bindMessage(label, "error.modelUnavailable", state.language);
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
    return bindMessage(option, reasoningLabels[effort], state.language);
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
    bindMessage(value, reasoningLabels[effort], state.language);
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
      label.append(" — ", bindMessage(indicator, "native.default", state.language));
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

function focusControl(control, options) {
  if (control?.focusSelection) control.focusSelection(options);
  else control?.focus(options);
}

function installSelectionMenus() {
  // The select still owns the values, validation and existing change handler.
  const selector = "select:not([multiple]):not([size])";
  const menu = document.createElement("div");
  menu.id = "selection-menu";
  menu.popover = "manual";
  menu.setAttribute("role", "menu");
  document.body.append(menu);
  let active = null;

  function close(returnFocus = false) {
    if (!active) return;
    const {trigger} = active;
    active = null;
    trigger.setAttribute("aria-expanded", "false");
    menu.hidePopover();
    if (returnFocus) trigger.focus({preventScroll: true});
  }

  function position() {
    if (!active) return;
    const anchor = active.trigger.getBoundingClientRect();
    active.anchor = anchor;
    const below = innerHeight - anchor.bottom - 18;
    const above = anchor.top - 18;
    const minimum = active.select.dataset.selectionMenu === "navigation" ? anchor.width : Math.max(anchor.width, 160);
    menu.style.minWidth = `${Math.min(minimum, innerWidth - 24)}px`;
    menu.style.removeProperty("--available");
    const placeAbove = above > below && below < menu.offsetHeight;
    menu.style.setProperty("--available", `${placeAbove ? above : below}px`);
    const width = menu.getBoundingClientRect().width;
    menu.style.left = `${Math.max(12, Math.min(anchor.left, innerWidth - width - 12))}px`;
    menu.style.top = `${placeAbove ? anchor.top - menu.offsetHeight - 6 : anchor.bottom + 6}px`;
  }

  const optionDisabled = option => option.disabled || (option.parentElement.tagName === "OPTGROUP" && option.parentElement.disabled);
  function optionLabel(option) {
    const group = option?.parentElement;
    return group?.tagName === "OPTGROUP" && group.label
      ? option.label + " · " + group.label : option?.label || "";
  }
  const menuKey = select => JSON.stringify([select.selectedIndex, Array.from(select.options, option =>
    [option.value, optionLabel(option), option.lang, option.hidden, optionDisabled(option)])]);

  function renderOptionLabel(label, option, expanded = false) {
    const primary = document.createElement("span");
    primary.className = "selection-primary";
    primary.textContent = option?.dataset.selectionPrimary || optionLabel(option);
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
    (select.closest("dialog") || document.body).append(menu);
    menu.replaceChildren(...Array.from(select.options).filter(option => !option.hidden).map(option => {
      const item = document.createElement("button");
      item.type = "button";
      item.tabIndex = -1;
      item.value = option.value;
      item.optionIndex = option.index;
      item.setAttribute("role", "menuitemradio");
      item.setAttribute("aria-checked", String(option.selected));
      const label = document.createElement("span");
      label.className = "selection-label";
      renderOptionLabel(label, option, true);
      item.append(label);
      item.setAttribute("aria-label", optionLabel(option));
      item.disabled = optionDisabled(option);
      return item;
    }));
    const searchable = select.closest(".native-signature") && select.options.length > 8;
    const search = searchable && document.createElement("input");
    if (search) {
      const options = document.createElement("div");
      options.append(...menu.children);
      search.type = "search";
      bindPlaceholder(search, "selection.search", nativeLanguage());
      bindMessageLabel(search, "selection.search", nativeLanguage());
      search.addEventListener("input", () => {
        const query = search.value.trim().toLowerCase();
        for (const item of options.children) item.hidden = !item.textContent.toLowerCase().includes(query);
        options.scrollTop = 0;
      });
      menu.append(search, options);
    }
    menu.showPopover();
    trigger.setAttribute("aria-expanded", "true");
    position();
    if (search && !key) { search.focus({preventScroll:true}); return; }
    const choices = Array.from(menu.querySelectorAll("button")).filter(item => !item.disabled);
    const focus = key === "ArrowDown" ? choices[0] : key === "ArrowUp" ? choices.at(-1)
      : choices.find(item => item.getAttribute("aria-checked") === "true") || choices[0];
    focus?.focus({preventScroll: true});
    focus?.scrollIntoView({block: "nearest"});
  }

  function install(select) {
    if (select.refreshSelection) return;
    const trigger = document.createElement("button");
    trigger.type = "button";
    trigger.className = `selection-trigger selection-${select.dataset.selectionMenu || "field"}`;
    trigger.setAttribute("aria-haspopup", "menu");
    trigger.setAttribute("aria-controls", menu.id);
    trigger.setAttribute("aria-expanded", "false");
    const text = document.createElement("span");
    text.className = "selection-label";
    trigger.append(text, element("selection-chevron").content.cloneNode(true));
    const control = {select, trigger};
    select.focusSelection = options => trigger.focus(options);
    select.refreshSelection = () => {
      const value = select.selectedOptions[0];
      const caption = value?.dataset.selectionPrimary
        ? [value.dataset.selectionPrimary, value.dataset.selectionSecondary].filter(Boolean).join(" · ")
        : optionLabel(value);
      const name = select.getAttribute("aria-label") || Array.from(select.labels, label =>
        Array.from(label.childNodes).filter(node => node !== select && node !== trigger)
          .map(node => node.textContent).join("").trim()).join(" ");
      renderOptionLabel(text, value);
      trigger.setAttribute("aria-label", [name, caption].filter(Boolean).join(" · "));
      trigger.title = caption;
      for (const attr of ["aria-invalid", "aria-describedby", "data-action-key"]) {
        if (select.hasAttribute(attr)) trigger.setAttribute(attr, select.getAttribute(attr));
        else trigger.removeAttribute(attr);
      }
      trigger.disabled = select.disabled || !Array.from(select.options).some(option => !option.hidden && !optionDisabled(option));
      trigger.hidden = select.hidden;
      if (active === control && (trigger.disabled || trigger.hidden || control.menuKey !== menuKey(select))) close(true);
    };
    const focused = select === document.activeElement;
    select.after(trigger);
    select.refreshSelection();
    if (focused) trigger.focus({preventScroll: true});
    new MutationObserver(select.refreshSelection).observe(select, {
      subtree:true, childList:true, characterData:true, attributes:true,
      attributeFilter:["disabled", "hidden", "label", "lang", "selected", "value", "aria-label", "aria-invalid", "aria-describedby"],
    });
    select.addEventListener("change", select.refreshSelection);
    select.addEventListener("invalid", event => {
      if (event.defaultPrevented) return;
      event.preventDefault();
      trigger.setAttribute("aria-invalid", "true");
      trigger.title = select.validationMessage;
      if (select === select.form?.querySelector(":invalid:not(fieldset)")) trigger.focus();
    });
    for (const label of select.labels) label.addEventListener("click", event => {
      if (event.target.closest("button, input, a")) return;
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
  document.querySelectorAll(selector).forEach(install);
  // Forms, results and clarifications mount their controls after startup.
  new MutationObserver(records => {
    for (const record of records) for (const node of record.addedNodes) {
      if (!(node instanceof Element)) continue;
      if (node.matches(selector)) install(node);
      else if (node.childElementCount) node.querySelectorAll(selector).forEach(install);
    }
    if (active && (!active.trigger.getClientRects().length || active.trigger.matches(":disabled"))) close();
  }).observe(document.body, {childList:true, subtree:true, attributes:true, attributeFilter:["hidden", "disabled", "open"]});
  menu.addEventListener("click", event => {
    const item = event.target.closest('[role="menuitemradio"]');
    if (!active || !item || item.disabled) return;
    const {select} = active;
    close(true);
    const option = select.options[item.optionIndex];
    if (!option || option.selected || option.hidden || optionDisabled(option) || option.value !== item.value) return;
    select.selectedIndex = option.index;
    select.dispatchEvent(new Event("input", {bubbles:true}));
    select.dispatchEvent(new Event("change", {bubbles:true}));
  });
  menu.addEventListener("keydown", event => {
    if (event.key === "Tab") close(true);
    else if (event.target.type === "search" && !event.isComposing) {
      if (event.key === "Enter") {
        const matches = Array.from(menu.querySelectorAll("button:not([hidden]):not(:disabled)"));
        const exact = matches.find(item => item.value.toLowerCase() === event.target.value.trim().toLowerCase());
        (exact || matches[0])?.click();
      }
      else if (["Escape", "ArrowDown", "ArrowUp"].includes(event.key)) navigateToolbarMenu(event, close, "button:not([hidden])");
    } else if (event.target.type !== "search") navigateToolbarMenu(event, close, '[role="menuitemradio"]:not([hidden])');
  });
  document.addEventListener("pointerdown", event => {
    if (active && !menu.contains(event.target) && !active.trigger.contains(event.target)) close(false);
  });
  document.addEventListener("focusin", event => {
    if (active && !menu.contains(event.target) && event.target !== active.trigger) close(false);
  });
  window.addEventListener("resize", position);
  window.addEventListener("scroll", event => {
    if (!active || menu.contains(event.target)) return;
    // A focus scroll queued before opening may arrive after the click.
    const anchor = active.trigger.getBoundingClientRect();
    if (anchor.top !== active.anchor.top || anchor.left !== active.anchor.left) close();
  }, true);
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
  } else bindMessage(option, "toolbar.automatic", state.language);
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
    if (option.value !== state.chat?.id) openSession(option.value);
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

  if (dialog.inert) {
    dialog.getAnimations().find(animation => animation.id === "form-exit")?.cancel();
    dialog.inert = false;
  }
  // Native focus return covers stable controls. A transcript refresh can replace its invoking button.
  const turnId = trigger?.closest(".turn")?.dataset.turnId;
  const key = trigger?.dataset.actionKey;
  if (turnId && key) {
    const sessionId = state.chat.id;
    dialog.addEventListener("close", () => {
      if (!trigger.isConnected && state.chat?.id === sessionId &&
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


let composing = false;
element("utterance").addEventListener("compositionstart", () => { composing = true; });
element("utterance").addEventListener("compositionend", () => { composing = false; });
element("utterance").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !composing && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!event.repeat && !element("submit-turn").disabled) element("turn-form").requestSubmit();
  }
});
installSelectionMenus();
setupWorkspaceSplit();
setupComposerResize();
document.addEventListener("pointerdown", () => { document.documentElement.dataset.focusModality = "pointer"; }, true);
document.addEventListener("keydown", event => {
  if (!event.altKey && !event.ctrlKey && !event.metaKey) document.documentElement.dataset.focusModality = "keyboard";
}, true);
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
function formatBytes(bytes, language) {
  if (!Number.isSafeInteger(bytes) || bytes < 0) return "";
  const units = ["B", "KiB", "MiB", "GiB"];
  const index = bytes ? Math.min(3, Math.floor(Math.log(bytes) / Math.log(1024))) : 0;
  const number = bytes / 1024 ** index;
  const formatted = language ? new Intl.NumberFormat(displayLocale(language), {maximumFractionDigits: 1}).format(number)
    : Number(number.toFixed(1));
  return `${formatted} ${units[index]}`;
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

function resultFileNode(artifact, purpose, language, url = null, filename = () => artifact.filename) {
  const row = document.createElement("div");
  row.className = "scientific-file";
  const title = document.createElement("span");
  const name = document.createElement(artifact.filename ? "code" : "strong");
  name.lang = "";
  if (artifact.filename) {
    bindLocaleText(name, language, filename);
    name.title = artifact.filename;
  }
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
  bindMessageLabel(download, "results.download", language, {}, locale => " · " + filename());
  guardDownload(download, language);
  // The browser streams an attachment directly; scientific bytes stay out of JS.
  row.append(download);
  return row;
}

