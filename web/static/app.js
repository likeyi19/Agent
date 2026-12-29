"use strict";

function stored(key, fallback) {
  try {return JSON.parse(sessionStorage.getItem("agent.web."+state.user.id+"."+key)) ?? fallback;}
  catch {return fallback;}
}
function keep(key,value) {
  try {sessionStorage.setItem("agent.web."+state.user.id+"."+key,JSON.stringify(value));} catch {}
}
function saveConveniences() {
  if (!state.chat || state.opening) return;
  keep("model",modelChoice.value);
  keep("efforts",Object.fromEntries(state.reasoningEfforts));
  keep(state.chat.id, {text:element("utterance").value, result:state.result,
    panel:element("research-layout").dataset.panel,
    drafts:state.attachments.filter(o=>o.draft).map(o=>o.id),
    selected:state.attachments.map(o=>o.id)});
}

function controls() {
  const busy = state.opening || state.posting || state.chat?.running || state.removing;
  element("chat-attachments").inert = !!(busy || state.uploading);
  element("recent-toggle").disabled = !!(state.opening || state.posting || state.nativePosting || state.uploading || state.removing);
  element("local-files").disabled = document.body.dataset.mode==="native"
    ? !state.native || state.native.running || state.nativePosting : !state.chat || busy || state.uploading;
  element("utterance").disabled = !state.chat || state.opening;
  element("new-session").disabled = state.opening || state.posting || state.uploading || state.removing;
  element("attach-chat-files").disabled = !state.chat || busy;
  element("choose-uploads").disabled = !state.chat || busy || state.uploading;
  element("submit-turn").disabled = !state.chat || busy || state.uploading ||
      !(element("utterance").value.trim() || state.attachments.length);
  element("native-run").disabled = !state.native || state.native.running || !nativeRead || state.nativePosting || !!document.querySelector("#native-form input[type=file][disabled]");
  element("native-new").disabled = state.nativePosting || state.native?.running;
  for (const block of document.querySelectorAll(".turn .result-buttons,.turn .clarification-choices")) block.inert = !!busy;
}

function askAboutResult(task) {
  return sendMessage({task_id:task.id},word("conversation.regenerateExplanation")+" · "+task.summary);
}

function renderHistory() {
  const chat = state.chat;
  const history = element("conversation-history");
  history.replaceChildren();
  const tasks = new Map();
  for (const t of chat.tasks) for (const mid of t.messages) tasks.set(mid,t);
  const files = new Map(chat.objects.map(o=>[o.id,o]));
  let article;
  for (const message of chat.messages) {
    const user = message.role === "user";
    if (user || !article) {
      article = node("article","turn"); article.dataset.turnId = message.id;
      history.append(article);
    }
    const task = tasks.get(message.id);
    const item = messageNode(user ? word("conversation.researcher") : "Agent",message.content,
                             user?"user":"assistant",task?.reply_language||"");
    if (user) {
      const attachments = node("ul","message-attachments");
      for (const id of message.attachments) {
        const o = files.get(id);
        if (o) attachments.append(local(node("li"),locale=>fileName(chat,o,locale)));
      }
      if (attachments.children.length) item.append(attachments);
    }
    article.append(item);
    if (!task) continue;
    const last = message.id === task.messages.at(-1);
    const outputs = chat.objects.filter(o=>o.task_id===task.id);
    const actions = node("div","result-buttons");
    if (last && task.steps.length && !chat.running) article.append(stepsView(task.steps));
    if (outputs.length && (!user && message.attachments.length || last)) {
      const view = action("conversation.viewResultDetails",()=>showResult(task.id,true));
      local(view,lang=>uiMessage(lang,"results.item")+" "+resultNumber(chat,task.id));
      actions.append(view, action("conversation.continueFromThisResult",()=>pickFiles(chat,outputs,attach)));
      if (task.steps.length) actions.append(action("editor.title",()=>editParameters(task)));
      actions.append(action("conversation.regenerateExplanation",()=>askAboutResult(task)));
    }
    if (last && task.recoverable) actions.append(recoverTask(chat,task));
    if (last && !chat.running) {
      if (chat.prompts[task.id]) article.append(questions(task,chat.prompts[task.id],files));
      if (task.status === "pending") {
        actions.append(action("web.withdraw",async () => {
          await api(pathFor(chat)+"/withdraw",{task_id:task.id});
          await openSession(chat.id);
        }));
      }
      if (["failed","canceled"].includes(task.status)) {
        actions.append(action("web.rerun",()=>sendMessage({}, word("web.rerun")+" · "+task.id)));
      }
    }
    if (actions.children.length) article.append(actions);
  }
  if (!history.children.length && !chat.running) {
    const empty = node("div","empty-history");
    empty.append(label(node("strong"),"conversation.startWithYourDataOrAQuestion"),label(node("p"),"conversation.welcomeHelp"));
    history.append(empty);
  }
  element("open-history").disabled = !chat.messages.length;
  history.scrollTop = history.scrollHeight;
}

element("open-history").onclick = () => {
  const chat = state.chat;
  element("turn-records").replaceChildren(...chat.messages.map(m=>{
    const li = node("li");
    const task = chat.tasks.findLast(t=>t.messages.includes(m.id));
    li.append(node("time","muted small",new Date(m.timestamp).toLocaleString()+" · "+m.role),
              node("p","message-text",m.content));
    if (task) li.append(node("code","turn-checkpoint",task.id),stepsView(task.steps));
    return li;
  }));
  openConversationDialog(element("turn-history-dialog"));
};

function refreshNativeSources() {
  for (const field of nativeView.fields) field.files.forEach(nativeRefreshSource);
  for (const select of document.querySelectorAll("#native-form select[data-objects]")) select.refresh();
}

async function openSession(id,native=false,finished=false) {
  if (!native) {
    if (state.opening || state.posting || (!finished && state.uploading)) return;
    saveConveniences();
    state.opening = true;
    controls();
  }
  try {
    const chat = await api("/api/chats/"+encodeURIComponent(id));
    chat.results = chat.tasks.filter(t=>chat.objects.some(o=>o.task_id===t.id));
    keep(native?"native":"conversation",chat.id);
    if (native) {
      if (state.native?.id === chat.id) Object.assign(state.native,chat);
      else state.native = chat;
      state.call = finished ? null : stored("call."+chat.id,null);
      renderNativeResults();
      report(chat.error,"native-error");
      activity(state.native,true);
      refreshNativeSources();
    } else {
      state.chat = chat;
      element("retry-turn").hidden = true;
      queue = [];
      const prefs = stored(chat.id,{});
      const recent = chat.tasks.findLast(t=>t.messages.includes(chat.messages.at(-1)?.id));
      state.language = recent?.reply_language || chat.tasks.findLast(t=>t.reply_language)?.reply_language || navigator.language;
      state.attachments = (prefs.selected||[]).map(key => chat.objects.find(o=>o.id===key) ||
        state.resources.filter(r=>r.id===key).map(r=>({id:r.id,name:r.summary,resource:true}))[0]).filter(Boolean);
      state.attachments = state.attachments.map(o=>o.uploaded && prefs.drafts?.includes(o.id) ? {...o,draft:true} : o);
      setComposerDraft(prefs.text || "");
      showWorkspacePanel(prefs.panel || "conversation");
      element("context-full").textContent = chat.title || "";
      element("context-short").textContent = chat.id.slice(0,8);
      element("session-context").title = chat.id;
      renderAttachments();
      renderHistory();
      const previous = chat.results.find(t=>t.id===prefs.result);
      showResult(finished && chat.results.includes(recent) ? recent.id : previous?.id);
      refreshLocalePreference();
      report(chat.error);
      const last = chat.messages.at(-1);
      const target = chat.retry_task_id && chat.tasks.find(t=>t.id===chat.retry_task_id);
      if (chat.error && (chat.retry_task_id ? target : last?.role === "user" && !recent)) {
        const retry = element("retry-turn");
        retry.hidden = false;
        label(retry,"conversation.retryProvider");
        retry.onclick = () => {
          if (target) return askAboutResult(target);
          setComposerDraft(last.content);
          state.attachments = last.attachments.map(id=>chat.objects.find(o=>o.id===id)).filter(Boolean);
          renderAttachments();
          retry.hidden = true;
          element("utterance").focus();
        };
      }
      activity(chat,false);
      element("conversation-history").scrollTop = element("conversation-history").scrollHeight;
    }
  } finally {
    if (!native) {state.opening=false; saveConveniences();}
    controls();
  }
}

async function createSession(native=false) {
  const chat = await api("/api/chats",{workspace:native?"native":"research",title:native?"Native Functions":""});
  state.history.unshift(chat);
  if (native) {
    packageMenu.value = ""; packageMenu.dispatchEvent(new Event("change")); nativePane("config");
  }
  await openSession(chat.id,native);
}
element("native-new").onclick = () => createSession(true);
async function submitJob(chat,body,native) {
  const flag = native?"nativePosting":"posting";
  if (state[flag] || chat.running) return;
  state[flag]=true;
  controls();
  report(null,native?"native-error":"client-error");
  body.request_id ??= crypto.randomUUID();
  try {
    await api(pathFor(chat)+"/run",body);
    chat.running=true;
    if (native) {
      element("native-empty").hidden = true;
      element("native-call-results").replaceChildren();
    }
    activity(chat,native);
  } finally {state[flag]=false; controls();}
}

async function sendMessage(extra={}, fixed) {
  const chat = state.chat;
  if (chat.running || state.posting || state.uploading || state.removing) return;
  const attachments = fixed ? [] : state.attachments;
  const text = fixed ?? element("utterance").value;
  const resources = attachments.filter(o=>o.resource).map(r=>r.name+" · "+r.id);
  const body = {...selectedModelConfiguration(), ...extra,
    content:[text,...resources].filter(Boolean).join("\n"),
    attachments:attachments.filter(o=>!o.resource).map(o=>o.id)};
  if (!fixed) {
    state.attachments = [];
    setComposerDraft("");
    renderAttachments();
  }
  const history = element("conversation-history");
  history.querySelector(".empty-history")?.remove();
  const article = node("article","turn turn-arrived");
  article.append(messageNode(word("conversation.researcher"),body.content || (extra.answers ? JSON.stringify(extra.answers):""),"user"));
  const list = node("ul","message-attachments");
  for (const file of attachments.filter(o=>!o.resource)) list.append(node("li","",fileName(chat,file,state.language)));
  article.append(list); history.append(article);
  const retry = element("retry-turn");
  retry.hidden = true;
  async function post() {
    retry.hidden=true;
    try {
      await submitJob(chat,body,false);
      history.scrollTop = history.scrollHeight;
    } catch (error) {
      report(error); retry.hidden=false; retry.onclick=post;
    }
  }
  await post();
}
element("utterance").oninput = () => {resizeComposer();saveConveniences();controls();};
element("turn-form").onsubmit = e => {e.preventDefault();sendMessage();};

async function mode(name) {
  const native = name === "native";
  closeModelMenu(false);
  document.body.dataset.mode = name;
  element("mode-native").setAttribute("aria-pressed",String(native));
  element("mode-research").setAttribute("aria-pressed",String(!native));
  element("native-workspace").hidden=!native;
  keep("mode",name);
  fadeIn(element(native?"native-workspace":"research-layout"),175);
  if (native && !state.native) {await restore(true); populateNative();}
  controls();
}
element("mode-research").onclick = () => mode("research");
element("mode-native").onclick = () => mode("native");

async function restore(native) {
  const key = native?"native":"research";
  const rows = state.history.filter(c=>c.workspace === key);
  const previous = stored(native?"native":"conversation","");
  const current = rows.find(c=>c.id === previous) || rows[0];
  return current ? openSession(current.id,native) : createSession(native);
}
async function initialize() {
  const compact = matchMedia("(max-width: 900px)");
  placePaneControls(compact.matches);
  compact.addEventListener("change",event=>placePaneControls(event.matches));
  refreshLocalePreference();
  const {mode: deployment, user} = await api("/api/session");
  state.deployment = deployment;
  state.user = user;
  if (!user) return accountDialog("login");
  element("account").hidden = deployment !== "online";
  if (deployment==="online") {
    element("account-name").textContent = user.username;
    element("account-name").title = user.username;
  }
  element("local-files").hidden = deployment !== "local";
  element("recent-toggle").hidden = false;
  Object.assign(state,await api("/api/config"));
  state.history = await api("/api/chats");
  state.reasoningEfforts = new Map(Object.entries(stored("efforts",{})));
  renderModelChoices(stored("model",null));
  await restore(false);
  await mode(stored("mode","research"));
  document.body.classList.remove("starting");
}
initialize().catch(error=>{
  document.body.classList.remove("starting");
  report(error);
});
