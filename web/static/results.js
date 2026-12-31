"use strict";

function fold(key, open=false) {
  const d = node("details");
  d.open = open;
  d.append(label(node("summary"), key));
  return d;
}
function stopped(status) {
  return status==="failed" || status==="canceled";
}
function stepStatus(status, ended) {
  return ended && status==="pending" ? "notRun" : status;
}
function statusKey(status) {
  return {completed:"progress.succeeded", pending:"progress.pending", running:"progress.running",
          failed:"progress.failed", canceled:"web.canceled", notRun:"progress.notRun"}[status] || "progress.ready";
}
function annotationProgress(lang, a) {
  const key = "annotation."+a.phase;
  if (!Object.hasOwn(UI_CATALOG.en,key)) return "";
  const phase = uiMessage(lang,key,a);
  return a.branch_id && a.processed ? uiMessage(lang,"annotation.processed",{phase,processed:a.processed}) : phase;
}

function stepsView(task, expanded=false) {
  const section = node("details");
  section.open = expanded;
  section.append(node("summary"));
  section.className = "execution-steps";
  const list = node("ol","compact-list");
  list.tabIndex = 0;
  section.append(list);
  let tick;
  // 仅让列表内的当前步骤跟随进度，回看较早步骤时不抢滚动位置。
  function revealProgress() {
    const current = list.querySelector('[data-status="running"],[data-status="failed"],[data-status="canceled"]');
    if (!current || !section.open) return;
    const delta = current.getBoundingClientRect().bottom - list.getBoundingClientRect().bottom;
    if (delta > 0) list.scrollTop += delta;
  }
  section.addEventListener("toggle", revealProgress);
  section.update = (items, annotation) => {
    clearTimeout(tick);
    const active = list.querySelector('[data-status="running"]');
    const follow = active ? active.getBoundingClientRect().bottom <= list.getBoundingClientRect().bottom + 1
                          : list.scrollTop + list.clientHeight >= list.scrollHeight - 1;
    const ended = stopped(task.status) || items.some(s=>stopped(s.status));
    const done = items.filter(s=>s.status==="completed").length;
    const count = done+" / "+items.length;
    if (section.dataset.count!==count) {
      section.dataset.count = count;
      local(section.firstChild,lang=>uiMessage(lang,"progress.stepProgress")+" "+count);
    }
    while (list.children.length>items.length) list.lastChild.remove();
    items.forEach((step,i)=>{
      let row = list.children[i];
      if (!row) {
        row = node("li");
        list.append(row);
      }
      const status = stepStatus(step.status,ended);
      if (row.stepId!==step.id || row.status!==status || row.tool!==step.name || row.purpose!==step.purpose) {
        row.stepId=step.id; row.status=status; row.tool=step.name; row.purpose=step.purpose;
        row.dataset.status=status;
        const icon = node("span","step-icon",({completed:"✓",running:"●",pending:"○",failed:"!",canceled:"–",notRun:"–"})[status]);
        icon.setAttribute("aria-hidden","true");
        const name = node("code","",step.name);
        if (step.purpose) name.prepend(node("span","step-purpose",step.purpose));
        row.replaceChildren(icon,name,label(node("span"),statusKey(status)),node("span","step-time"));
        if (step.error) row.append(node("div","turn-error",step.error));
      }
      if (status==="running") {
        let meter = row.querySelector(".step-progress");
        if (Number.isFinite(step.progress)) {
          if (!meter) {
            meter=node("div","step-progress");
            meter.append(node("progress"),node("span"));
            row.append(meter);
          }
          const fraction=Math.max(0,Math.min(1,step.progress));
          meter.firstChild.value=fraction;
          meter.firstChild.setAttribute("aria-label",step.purpose || step.name);
          meter.lastChild.textContent=Math.floor(fraction*100)+"%";
        } else meter?.remove();
        const note = row.querySelector(".step-note");
        if (annotation?.phase) {
          const line = note || node("span","step-note muted");
          local(line,lang=>annotationProgress(lang,annotation));
          if (!note) row.append(line);
        } else note?.remove();
      }
      const time=row.children[3];
      if (step.started_at && step.completed_at) {
        const seconds=Math.max(0,Date.parse(step.completed_at)-Date.parse(step.started_at))/1000;
        const text=seconds<0.1 ? "<0.1 s" : seconds.toFixed(1)+" s";
        if (time.textContent!==text) time.textContent=text;
      } else if (step.started_at && status==="running") {
        const start=Date.parse(step.started_at);
        function refresh() {
          const ms=Math.max(0,Date.now()-start);
          const text=Math.floor(ms/1000)+" s";
          if (time.textContent!==text) time.textContent=text;
          tick=setTimeout(()=>{if (time.isConnected) refresh();},1000-ms%1000);
        }
        refresh();
      } else time.textContent="";
    });
    if (follow) revealProgress();
  };
  section.update(task.steps,task.annotation);
  return section;
}

function download(chat,o) {
  const name = previewName(o);
  return resultFileNode({filename:o.name,handle:o.id,size_bytes:o.size_bytes},
    () => name===o.name ? (o.format || o.type).toUpperCase() : o.name,
    state.language, fileUrl(chat,o), () => name);
}

function inspectFigure(media, title, url) {
  return action("web.inspect", () => {
    const dialog = element("artifact-viewer");
    const large = media.cloneNode();
    large.id = "figure-content";
    large.loading = "eager";
    if (media.tagName === "IFRAME") large.src = url;
    element("artifact-title").textContent = title;
    dialog.querySelector(".figure-scroll").replaceChildren(large);
    const link = element("figure-full-size");
    link.hidden = false;
    link.href = url;
    label(link, "web.open");
    dialog.showModal();
    dialog.onclose = () => large.remove();
  });
}

function previewName(o) {
  return o.label || o.title || o.preview_name || o.name;
}

function preview(chat,o,showName=true) {
  const title = previewName(o);
  const block = node("figure");
  block.dataset.object=o.id;
  const header = node("div","figure-tools");
  const caption=node("h4",!showName ? "visually-hidden" : "",title);
  header.append(caption);
  block.append(header);
  const url = fileUrl(chat,o)+"?preview=true";
  const problem = error => block.append(node("p","turn-error",error.message || word("web.unavailable")));
  if (o.type === "figure" && ["png","jpeg","jpg","svg","webp","html","pdf"].includes(o.format)) {
    const frame = ["html","pdf"].includes(o.format);
    const media = node(frame ? "iframe" : "img","analysis-figure");
    if (o.format === "html") media.setAttribute("sandbox","allow-scripts");
    media.loading = "lazy";
    media.title = media.alt = title;
    media.onerror = problem;
    // 原件继续用于查看和下载，嵌入时只显示图页。
    media.src = o.format === "pdf" ? url+"#toolbar=0&navpanes=0&view=Fit" : url;
    const zoom = inspectFigure(media,title,url);
    header.append(zoom);
    if (!frame) media.onclick = () => zoom.click();
    block.append(media);
  } else if (["csv","tsv","parquet"].includes(o.format)) {
    const body = node("div");
    const page = async offset => {
      const data = await api(url+"&offset="+offset);
      const previous = action("web.previous", () => page(offset-100).catch(problem));
      const next = action("web.next", () => page(offset+100).catch(problem));
      previous.disabled = !offset;
      next.disabled = !data.more;
      body.replaceChildren(scientificTable(title,data.header,data.rows));
      if (offset || data.more) body.append(previous, " "+(offset+1)+"–"+(offset+data.rows.length)+" ",next);
    };
    block.append(body);
    page(0).catch(problem);
  } else if (!o.file || o.format==="json") {
    api(url).then(data => block.append(node("pre","",JSON.stringify(data,null,2)))).catch(problem);
  } else block.append(download(chat,o));
  return block;
}
element("close-artifact").onclick = () => element("artifact-viewer").close();

// Display task references without changing stored parameters or submitted edits.
function parameterSources(chat, record) {
  const names = new Map();
  for (const obj of chat.objects) names.set(obj.id, lang => fileName(chat,obj,lang));
  for (const r of record.resources) names.set(r.id, () => r.summary);
  record.operations.forEach((op,i) => names.set(op.id, lang =>
    uiMessage(lang,"editor.stepResult",{step:i+1}) + "  " + op.name));

  return (value,lang) => {
    if (!value || typeof value !== "object") return null;
    let linked = false;
    function describe(item) {
      if (typeof item === "string" && names.has(item)) {
        linked = true;
        return names.get(item)(lang);
      }
      const name = names.get(item?.ref);
      if (!name) return item;
      linked = true;
      const {ref, ...parts} = item;
      const suffix = Object.entries(parts).filter(([,v]) => v != null)
        .map(([k,v]) => k+"="+JSON.stringify(v));
      return [name(lang), ...suffix].join("  ");
    }
    if (names.has(value.ref)) return describe(value);
    const text = JSON.stringify(value, (_,item) => describe(item));
    return linked ? text : null;
  };
}

function resultReplies(chat,task) {
  const ids=new Set(task.messages);
  const skip=new Set();
  for (const m of chat.messages) {
    if (m.request?.query && m.request.query!=="summary") skip.add(m.request.reply);
    if (m.request?.progress_reply) skip.add(m.request.progress_reply);
  }
  return chat.messages.filter(m=>m.role==="assistant" && ids.has(m.id) && !skip.has(m.id) && m.attachments.length);
}

function resultContent(chat,task,figures,inventory,methods) {
  const files = resultFiles(chat,task);
  const catalog = new Map(files.map(o=>[o.id,o]));
  const replies = resultReplies(chat,task);
  const latest = replies.at(-1);
  const get = ids => [...new Set(ids)].map(id=>catalog.get(id)).filter(Boolean);
  const sequences=files.filter(o=>o.sequence);
  const related=new Set(sequences.flatMap(o=>o.related||[]));
  const canPreview=o=>o.type==="figure" || !o.file || ["csv","tsv","parquet","json"].includes(o.format);
  const selected=get([...replies].reverse().flatMap(m=>m.display || [])).filter(canPreview);
  const display=selected.length ? selected : files.filter(o=>o.type==="figure" && !related.has(o.id));
  const more=files.filter(o=>canPreview(o) && !display.includes(o) && !related.has(o.id) && !o.sequence);
  const chosen=get(latest?.downloads || []);
  const main=chosen.length ? chosen : files;
  const other=files.filter(o=>!main.includes(o));
  figures.classList.add("result-figures");
  figures.replaceChildren(...display.map(o => preview(chat,o)));
  if (sequences.length) figures.prepend(sequenceGallery(chat,sequences));
  for (const file of files.filter(o=>o.training)) {
    const show = action("progress.curve", async () => {
      show.disabled = true;
      try {
        const data = await api(pathFor(chat)+"/training/"+file.training);
        if (!data.points.length) throw new Error(word("web.unavailable"));
        const curve = trainingCurve();
        show.replaceWith(curve);
        curve.update({attempt:file.training, history:data.points},state.language);
        curve.querySelector("details").open = true;
      } finally {show.disabled = false;}
    });
    figures.append(show);
  }
  if (figures.childElementCount) figures.prepend(label(node("h3"),"results.preview"));
  inventory.replaceChildren();
  const zip=inventory.id==="artifact-inventory" ? element("result-zip") : node("a","download-action");
  zip.hidden=files.length<2;
  if (!zip.hidden) {
    label(zip,"results.zip",{count:files.length});
    zip.href=pathFor(chat)+"/tasks/"+task.id+"/archive";
    zip.download="Agent-"+task.id+".zip";
    if (!zip.id) { const li=node("li"); li.append(zip); inventory.append(li); }
  }
  if (other.length && main.length>1) {
    const link=label(node("a","download-action"),"results.primaryZip",{count:main.length});
    link.href=zip.href+"?primary="+encodeURIComponent(latest.id);
    link.download="Agent-"+task.id+"-main.zip";
    const li=node("li"); li.append(link); inventory.append(li);
  }
  function add(parent, obj) {
    const li = node("li");
    const row = download(chat,obj);
    li.append(row);
    if (more.includes(obj)) {
      const panel = node("div","data-preview result-figures");
      panel.hidden = true;
      const toggle = action("web.inspect",()=>{
        panel.hidden = !panel.hidden;
        if (!panel.childElementCount) panel.append(preview(chat,obj,false));
        toggle.setAttribute("aria-expanded",String(!panel.hidden));
        label(toggle,panel.hidden ? "web.inspect" : "workspace.close");
      },"ghost small");
      toggle.setAttribute("aria-expanded","false");
      row.classList.add("with-preview");
      row.insertBefore(toggle,row.lastElementChild);
      li.append(panel);
    }
    if (state.deployment==="local" && obj.format!=="directory")
      li.append(action("access.saveAs",()=>localDialog(chat,obj),"ghost small"));
    parent.append(li);
  }
  main.forEach(o => add(inventory,o));
  if (other.length) {
    const li = node("li"), extra = fold("web.more"), list = node("ul","compact-list");
    other.forEach(o => add(list,o));
    extra.append(list); li.append(extra); inventory.append(li);
  }
  const details = methods.closest("details");
  methods.replaceChildren();
  async function load() {
    if (!details.open || methods.childElementCount) return;
    const data = await api(pathFor(chat)+"/tasks/"+task.id);
    if (details.ontoggle !== load || methods.childElementCount) return;
    const source = parameterSources(chat,data);
    const active = new Set(task.steps.map(s=>s.id));
    const older=fold("results.priorSteps");
    const previous=node("ol","compact-list");
    for (const op of data.operations) {
      const item = node("li");
      item.append(node("code","",op.name),"  ",label(node("span"),statusKey(stepStatus(op.status,stopped(task.status)))));
      const params = node("dl","step-parameters");
      for (const [key,value] of Object.entries(op.parameters)) {
        params.append(node("dt","",key),local(node("dd"),lang =>
          source(value,lang) ?? JSON.stringify(value)));
      }
      if (params.childElementCount) item.append(params);
      if (op.execution && Object.hasOwn(op.execution,"result"))
        item.append(node("code","step-value"," = "+JSON.stringify(op.execution.result)));
      const software=op.execution?.software;
      if (software) item.append(node("div","muted small",software.name+" "+software.version));
      const defaults=op.execution?.defaults;
      if (defaults) {
        const extra=fold("native.default"), list=node("dl","step-parameters");
        for (const [name,value] of Object.entries(defaults))
          list.append(node("dt","",name),node("dd","",JSON.stringify(value)));
        extra.append(list);
        item.append(extra);
      }
      if (op.error) item.append(node("p","turn-error",op.error));
      (active.has(op.id) ? methods : previous).append(item);
    }
    if (previous.children.length) {
      const li=node("li","archived-steps");
      older.append(previous); li.append(older); methods.append(li);
    }
  }
  details.ontoggle = load;
  load().catch(reportError => report(reportError));
}
function resultOption(chat, task, option = new Option("",task.id)) {
  option.dataset.selectionDescription = task.result_title || task.summary || "";
  return local(option, lang => {
    option.dataset.selectionPrimary = uiMessage(lang,"results.item")+" "+resultNumber(chat,task.id);
    return resultCaption(chat,task,lang);
  });
}

function showResult(tid) {
  const chat = state.chat;
  const task = chat.results.find(t => t.id === tid) || chat.results.at(-1);
  state.result = task?.id;
  element("research-layout").classList.toggle("has-results", !!task);
  element("result-navigation").hidden = !task;
  element("revision-view").hidden = !task;
  element("result-name-form").hidden=true;
  element("result-title").parentElement.hidden=false;
  element("scientific-empty").hidden = !!task;
  const select = element("result-choice");
  select.disabled = chat.results.length < 2;
  select.replaceChildren(...chat.results.map(t => resultOption(chat,t)));
  label(element("result-method"),"results.title");
  if (!task) return;
  select.value = task.id;
  select.refreshSelection?.();
  const partial = task.status==="pending" && task.steps.some(s=>s.status==="completed");
  const lastRequest=chat.messages.findLast(m=>m.request && ownsStage(task,m.request.target) && !m.request.query)?.request;
  const goal = element("result-goal");
  goal.hidden = !partial;
  label(element("result-panel-heading"),partial?"results.current":"results.summary");
  const title = element("result-title");
  title.textContent = task.result_title || task.summary || word("results.item");
  element("goal-text").textContent = partial && task.result_title ? task.summary : "";
  goal.hidden = !partial || !task.result_title;
  const explanation=resultReplies(chat,task).at(-1);
  const facts = element("result-facts");
  facts.replaceChildren();
  const text=task.result_summary || (!partial && explanation?.content);
  if (partial) facts.append(partialProgress(task,resultFiles(chat,task).length,lastRequest));
  if (text) facts.append(assistantText(text,task.reply_language||""));
  element("result-panel").hidden = facts.hidden = !facts.childElementCount;
  element("evidence-download").href = pathFor(chat)+"/tasks/"+task.id+"?download=true";
  resultContent(chat, task, element("result-figures"),element("artifact-inventory"),element("result-operations"));
  element("scientific-details").scrollTop = 0;
  saveConveniences();
}
element("result-choice").onchange = e => showResult(e.target.value);
function editResultName(open) {
  const title=element("result-title"), input=element("result-name");
  title.parentElement.hidden=open;
  element("result-name-form").hidden=!open;
  if (open) {
    input.value=title.textContent;
    input.focus(); input.select();
  }
}
element("rename-result").onclick=()=>editResultName(true);
element("cancel-rename").onclick=()=>editResultName(false);
element("result-name").onkeydown=e=>{if(e.key==="Escape") editResultName(false);};
element("result-name-form").onsubmit=async e=>{
  e.preventDefault();
  const chat=state.chat, task=chat.results.find(t=>t.id===state.result);
  const title=element("result-name").value.trim();
  if (!title || !task) return;
  const saved=await api(pathFor(chat)+"/tasks/"+task.id+"/rename",{title});
  task.result_title=saved.title;
  if (saved.named_conversation && state.chat===chat) {
    chat.title=saved.title;
    showConversationTitle(chat);
  }
  if (state.chat!==chat || state.result!==task.id) return;
  element("result-title").textContent=saved.title;
  const select=element("result-choice");
  resultOption(chat,task,select.selectedOptions[0]);
  select.refreshSelection?.();
  editResultName(false);
};

function recoverTask(chat,task,native=false) {
  return action("conversation.recoverSavedProgress",async()=>{
    try {
      await api(pathFor(chat)+"/recover",{task_id:task.id});
      await openSession(chat.id,native);
    } catch (error) {report(error);}
  });
}

function renderNativeResults() {
  const chat = state.native;
  const tasks = chat.tasks;
  const history = element("native-history");
  history.replaceChildren(...tasks.map((t,i) => local(new Option("",t.id),lang=>
    (i+1)+". "+t.summary+(t.status==="completed"?"":"  "+uiMessage(lang,statusKey(t.status))))).reverse());
  element("native-history-controls").hidden = !tasks.length;
  const task = tasks.find(t => t.id === state.call) || tasks.at(-1);
  element("native-empty").hidden = !!task || chat.running || !!chat.error;
  const target = element("native-call-results");
  target.setAttribute("aria-busy",String(chat.running));
  target.replaceChildren();
  if (!task) return;
  history.value = task.id;
  state.call = task.id;
  keep("call."+state.native.id,task.id);
  const figures = node("div"), files = node("ul","compact-list"), methods = node("ol","compact-list");
  const details = fold("native.callDetails");
  details.append(methods);
  target.append(stepsView(task),figures,files,details);
  if (task.recoverable) target.prepend(recoverTask(chat,task,true));
  resultContent(chat,task,figures,files,methods);
  const record=chat.objects.find(o=>o.task_id===task.id && o.name==="result.json");
  if (record && Object.keys(state.packages).includes(task.summary.split(".")[0])) {
    const section=node("article","native-result");
    if (tasks.length===1) section.append(node("h3","",task.summary));
    figures.prepend(section);
    renderNativeValue(chat,record,section);
  }
}
element("native-history").onchange = e => {state.call = e.target.value; renderNativeResults();};

function activity(chat,native,replay=false) {
  if (!native) {
    // History rendering detaches the activity controls. Reattach before looking them up.
    inlineActivity.hidden = !chat.running;
    const history = element("conversation-history");
    const latest=chat.messages.findLast(m=>m.role==="user");
    const turn=(history.contains(inlineActivity) && inlineActivity.closest(".turn")) || [...history.children].find(a=>a.dataset.turnId===latest?.id)
                || history.querySelector(".turn:last-child") || history;
    turn.append(inlineActivity);
    inlineActivity.firstElementChild.hidden = !!turn.querySelector(".assistant:not(#inline-activity)");
  }
  const target = native ? element("native-status") : inlineActivity.querySelector(".activity-stages");
  target.replaceChildren();
  const cancel = element(native ? "native-cancel":"cancel-turn");
  const finish = element(native ? "native-finish-training":"finish-training");
  cancel.hidden = !chat.running;
  finish.hidden = true;
  if (!chat.running) return;
  const route = pathFor(chat);
  const box = node("div"), detail = node("p","muted small");
  const curve = trainingCurve();
  const checkpoints=fold("preparation.checkpoint");
  checkpoints.hidden=true;
  target.append(box, detail, checkpoints);
  let operation = "", cursor = 0, points = [];
  cancel.disabled = true;
  if (!native) label(element("turn-status"),"progress.submittingRequest");
  async function poll() {
    if (chat !== (native ? state.native : state.chat)) return;
    try {
      const data = await api(route+"/status?cursor="+cursor+"&operation="+operation);
      if (chat !== (native ? state.native : state.chat)) return;
      if (!data.running) {
        if (state.posting || state.nativePosting || state.opening) {setTimeout(poll,200); return;}
        await openSession(chat.id, native, true);
        return;
      }
      detail.textContent = "";
      cancel.disabled = data.canceling;
      cancel.onclick = async () => { cancel.disabled = true; await api(route+"/cancel",{id:data.id}); };
      const id = data.steps.find(s => s.status==="running")?.id;
      if (!native) {
        const stage = data.canceling ? "progress.canceling" : id ? "progress.running" :
          !data.steps.some(s=>stopped(s.status)) && data.steps.some(s=>s.status==="pending") ? "progress.pending" :
          data.steps.length ? "progress.reviewing" : replay ? "progress.pending" : "web.thinking";
        const status = element("turn-status");
        if (status.dataset.presentationText!==stage) label(status,stage);
      }
      if (box.firstChild) box.firstChild.update(data.steps,data.annotation);
      else if (data.steps.length) box.append(stepsView(data,true));
      if (operation !== (id || "")) {
        operation = id || "";
        points = []; cursor = 0; detail.textContent = ""; curve.remove();
        checkpoints.hidden=true; checkpoints.dataset.latest="";
      }
      finish.hidden = !data.training;
      if (data.training) {
        const latest=data.checkpoints[0]?.step;
        if (latest!=null && checkpoints.dataset.latest!==String(latest)) {
          checkpoints.hidden=false;
          checkpoints.dataset.latest=String(latest);
          const list=node("ul","compact-list");
          for (const row of data.checkpoints) {
            const li=node("li","",row.step+". ");
            for (const name of row.files) {
              const link=node("a","download-action",name);
              link.href=route+"/training/"+id+"/"+name;
              link.download=name;
              li.append(link," ");
            }
            list.append(li);
          }
          checkpoints.replaceChildren(checkpoints.firstElementChild,list);
        }
        finish.disabled = data.finishing;
        finish.onclick = async () => {finish.disabled=true; await api(route+"/finish",{operation:id});};
        const {points:fresh,cursor:next} = data.training;
        cursor = next;
        for (const row of fresh) points.push(row);
        if (points.length) {
          if (!curve.isConnected) target.append(curve);
          curve.update({attempt:id,history:points},state.language);
        }
      }
    } catch (error) {
      if (chat !== (native ? state.native : state.chat)) return;
      if (native) detail.textContent = error.message;
      else {
        // The job may still be running. Only repeat the status request.
        const retry = action("conversation.retryProvider",()=>{
          clearTimeout(timer);
          retry.disabled = true;
          poll();
        });
        detail.replaceChildren(word("conversation.reconnecting")+" ", retry);
        const timer = setTimeout(()=>{ retry.disabled=true; poll(); }, 1500);
        return;
      }
    }
    setTimeout(poll, 1500);
  }
  poll();
}
