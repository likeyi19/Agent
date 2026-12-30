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

function failureDetails(req) {
  const details=fold("conversation.diagnostics");
  for (const event of req.failures || []) {
    const line=node("p","small");
    const facts=[new Date(event.time).toLocaleString(),event.type,event.cause,
                 event.http && "HTTP "+event.http, event.errno && "errno "+event.errno,
                 event.errno && event.reason, event.object_id, event.detail].filter(Boolean);
    line.append(label(node("span"),"conversation."+event.stage),"  "+facts.join("  "));
    details.append(line);
  }
  if (!req.failures?.length) details.append(node("code","",req.error));
  return details;
}

function failureView(article, message, retry, req={}) {
  const code=req.error;
  const view = node("div","request-failure");
  if (!article.querySelector(".assistant:not([hidden])")) view.append(messageLabel("Agent","assistant"));
  const row = node("div","turn-error-row");
  const error = node("span","turn-error",message);
  error.setAttribute("role","alert");
  if (code) {
    error.title = code;
    error.setAttribute("aria-description",code);
  }
  row.append(error);
  if (retry) row.append(action(req.query==="summary" ? "conversation.retrySummary":"conversation.retryProvider",retry));
  view.append(row);
  if (code) view.append(failureDetails(req));
  return view;
}

function requestFailure(req) {
  if (req.state==="canceled") return word("web.canceled");
  if (req.state==="interrupted") return word("conversation.interrupted");
  const last=req.failures?.at(-1);
  if (last?.stage==="worker") return word("conversation.workerFailed");
  if (last?.reason==="decision") return word("conversation.decision");
  if (last?.reason==="parse") return word("conversation.parse");
  if (last?.reason==="incomplete") return word("conversation.incomplete");
  return word(/Timeout|Connection/.test(req.error) ? "conversation.connection":"conversation.replyFailed");
}

function partialProgress(task, count, req) {
  const waiting=Array.isArray(req?.clarification) || !!state.chat?.prompts?.[task.id];
  return label(node("p","message-text"),waiting ? "results.waiting":"results.progress",{
    steps:task.steps.filter(s=>s.status==="completed").length, files:count
  });
}

async function postTurn(chat,body,article) {
  if (chat!==state.chat || state.posting || chat.running || state.opening) return;
  article.querySelector(".request-failure")?.remove();
  const previous=article.querySelector(".turn-body");
  if (previous) previous.remove();
  article.append(inlineActivity);
  inlineActivity.firstElementChild.hidden = !!article.querySelector(".assistant:not(#inline-activity)");
  inlineActivity.hidden = false;
  inlineActivity.querySelector(".activity-stages").replaceChildren();
  label(element("turn-status"),"progress.submittingRequest");
  element("cancel-turn").hidden = element("finish-training").hidden = true;
  const history = element("conversation-history");
  history.scrollTop = history.scrollHeight;
  try {
    await submitJob(chat,body,false);
  } catch (error) {
    inlineActivity.hidden=true;
    if (previous) article.append(previous);
    const message = error.message==="busy" ? word("access.error.busy") : error.message;
    article.append(failureView(article,message,()=>postTurn(chat,body,article)));
  }
  history.scrollTop = history.scrollHeight;
}

// 用请求关联组织对话。原消息和失败记录仍可在回合历史中查阅。
function conversationTurns(chat) {
  const owners=new Map(), byMessage=new Map(), turns=[], byTask=new Map();
  for (const t of chat.tasks) {
    for (const id of t.stage_ids || [t.id]) owners.set(id,t);
    for (const id of t.messages) byMessage.set(id,t);
  }
  let turn;
  for (const m of chat.messages) {
    if (m.role==="user") {
      const req=m.request || {};
      const task=owners.get(req.target) || byMessage.get(m.id);
      const prior=task && byTask.get(task);
      if (prior && !req.followup && (req.resume_from || req.submission || req.parameters)) {
        turn=prior;
        turn.request=m;
        turn.replies=[];
      } else {
        if (prior && req.followup) prior.task=null;
        const question=req.query && req.query!=="summary";
        turn={user:m,request:m,task:question ? null : task,replies:[]};
        turns.push(turn);
        if (turn.task) byTask.set(task,turn);
      }
    } else {
      if (!turn) {turn={replies:[]}; turns.push(turn);}
      if (m.id!==turn.request?.request?.progress_reply) turn.replies.push(m);
    }
  }
  return turns;
}

function renderHistory() {
  const chat = state.chat;
  const history = element("conversation-history");
  history.replaceChildren();
  const files = new Map(chat.objects.map(o=>[o.id,o]));
  const latest = chat.messages.findLast(m=>m.role==="user");
  for (const {user,request,task,replies} of conversationTurns(chat)) {
    const article = node("article","turn");
    article.dataset.turnId = request?.id || "";
    history.append(article);
    const req = request?.request;
    if (user) {
      const text=user.request?.resume_from && !user.request.followup ? word("conversation.continueTask") : user.content;
      const item=messageNode(word("conversation.researcher"),text,"user");
      const attachments=node("ul","message-attachments");
      for (const id of user.attachments) {
        const o=files.get(id);
        if (o) attachments.append(local(node("li"),locale=>fileName(chat,o,locale)));
      }
      if (attachments.children.length) item.append(attachments);
      article.append(item);
    }
    if (request===latest && chat.running) continue;
    const body=node("div","turn-body");
    article.append(body);
    const reply=replies.findLast(m=>m.id===req?.reply) || replies.at(-1);
    if (reply) body.append(messageNode("Agent",reply.content,"assistant",task?.reply_language||""));
    const failed = req && !["completed","running","canceled"].includes(req.state);
    const retry = failed && request===latest && !chat.running && (!task || req.query || task.status==="pending");
    if (task) {
      const partial=task.status==="pending" && !reply && task.steps.some(s=>s.status==="completed");
      if (partial) {
        const summary=node("div","message assistant partial-reply");
        summary.append(messageLabel("Agent","assistant"),partialProgress(task,resultFiles(chat,task).length,req));
        body.append(summary);
      }
      const controls=node("div","step-controls");
      if (task.steps.length) controls.append(stepsView(task,partial));
      const actions=node("div","result-buttons");
      if (task.recoverable) actions.append(recoverTask(chat,task));
      const prompt=chat.prompts[task.id];
      if (prompt) {
        body.append(questions(task,prompt,files));
        actions.append(action("web.withdraw", async ()=>{
          await api(pathFor(chat)+"/withdraw",{task_id:task.id});
          await openSession(chat.id);
        }));
      } else if (task.status==="pending" && Array.isArray(req?.clarification) && !failed) {
        if (req.clarification.length)
          body.append(choiceButtons(req.clarification, text=>sendMessage({clarification_id:request.id},text)));
      } else if (!retry || task.status==="failed") {
        if (["failed","canceled","pending"].includes(task.status) && !task.recoverable) {
          const replan = task.status==="failed";
          const resume = action(replan ? "conversation.replan" : "conversation.continueTask",
            ()=>postTurn(chat,{...selectedModelConfiguration(),resume_from:task.id},article));
          if (replan) {
            resume.dataset.presentationTitle = "conversation.replanHint";
            resume.title = word("conversation.replanHint");
          }
          actions.append(resume);
        }
        if (task.steps.length) actions.append(action("editor.title",()=>editParameters(task)));
      }
      if (actions.children.length) controls.append(actions);
      if (controls.children.length) body.append(controls);
    }
    if (!task && request===latest && req?.clarification?.length && !failed)
      body.append(choiceButtons(req.clarification, text=>sendMessage({},text)));
    if (failed || (req?.state==="canceled" && !task)) {
      const model=req.profile ? {profile_id:req.profile,reasoning_effort:req.effort} : selectedModelConfiguration();
      body.append(failureView(body,requestFailure(req),
        retry ? ()=>postTurn(chat,{...model,retry_message_id:request.id},article) : null,req));
    }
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
    li.append(node("time","muted small",new Date(m.timestamp).toLocaleString()+"  "+m.role),
              node("p","message-text",m.request?.resume_from && !m.request.followup ? word("conversation.continueTask") : m.content));
    if (m.request?.failures?.length) li.append(failureDetails(m.request));
    if (task) li.append(node("code","turn-checkpoint",task.id),stepsView(task));
    return li;
  }));
  openConversationDialog(element("turn-history-dialog"));
};

function refreshNativeSources() {
  for (const field of nativeView.fields) field.files.forEach(nativeRefreshSource);
  for (const select of document.querySelectorAll("#native-form select[data-objects]")) select.refresh();
}

function conversationTitle(chat, language) {
  return chat.title || uiMessage(language,"toolbar.new");
}

function showConversationTitle(chat) {
  const entry = state.history.find(item=>item.id===chat.id);
  if (entry) entry.title = chat.title;
  local(element("session-context"),lang=>conversationTitle(chat,lang)).title = chat.id;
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
    chat.results = chat.tasks.filter(t=>resultFiles(chat,t).length);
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
      queue = [];
      const prefs = stored(chat.id,{});
      const recent = chat.tasks.findLast(t=>t.messages.includes(chat.messages.at(-1)?.id));
      state.language = recent?.reply_language || chat.tasks.findLast(t=>t.reply_language)?.reply_language || navigator.language;
      state.attachments = (prefs.selected||[]).map(key => chat.objects.find(o=>o.id===key) ||
        state.resources.filter(r=>r.id===key).map(r=>({id:r.id,name:r.summary,resource:true}))[0]).filter(Boolean);
      state.attachments = state.attachments.map(o=>o.uploaded && prefs.drafts?.includes(o.id) ? {...o,draft:true} : o);
      setComposerDraft(prefs.text || "");
      showWorkspacePanel(prefs.panel || "conversation");
      showConversationTitle(chat);
      renderAttachments();
      renderHistory();
      const previous = chat.results.find(t=>ownsStage(t,prefs.result));
      showResult(finished && chat.results.includes(recent) ? recent.id : previous?.id);
      refreshLocalePreference();
      report(null);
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
    activity(chat,native,Boolean(body.variant_of));
  } finally {state[flag]=false; controls();}
}

async function sendMessage(extra={}, fixed) {
  const chat = state.chat;
  if (chat.running || state.posting || state.uploading || state.removing) return;
  if (extra.answers) {
    const turn = conversationTurns(chat).find(t=>t.task?.id===extra.task_id);
    const article = turn && [...element("conversation-history").children].find(a=>a.dataset.turnId===turn.request.id);
    if (article) return postTurn(chat,{...selectedModelConfiguration(),...extra},article);
  }
  const attachments = fixed ? [] : state.attachments;
  const text = fixed ?? element("utterance").value;
  const resources = attachments.filter(o=>o.resource).map(r=>r.name+"  "+r.id);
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
  await postTurn(chat,body,article);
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
  placeHistoryControl(compact.matches);
  compact.addEventListener("change",event=>placeHistoryControl(event.matches));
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
