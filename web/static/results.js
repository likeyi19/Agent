"use strict";

function fold(key, open=false) {
  const d = node("details");
  d.open = open;
  d.append(label(node("summary"), key));
  return d;
}
function statusKey(status) {
  return {completed:"progress.succeeded", pending:"progress.pending", running:"progress.running",
          failed:"progress.failed", canceled:"web.canceled"}[status] || "progress.ready";
}
function stepsView(steps, expanded=false) {
  const section = fold("progress.stepProgress", expanded);
  section.className = "execution-steps";
  const list = node("ol","compact-list");
  section.append(list);
  for (const step of steps) {
    const row = node("li");
    row.append(node("code","",step.name), " · ", label(node("span"),statusKey(step.status)));
    if (step.started_at) {
      const duration = (Date.parse(step.completed_at || new Date().toISOString()) - Date.parse(step.started_at))/1000;
      row.append(" · " + Math.max(0,duration).toFixed(1) + " s");
    }
    if (step.error) row.append(node("div","turn-error",step.error));
    list.append(row);
  }
  return section;
}

function download(chat,o) {
  return resultFileNode({filename:o.name,handle:o.id}, () => o.type || o.format, state.language, fileUrl(chat,o), () => o.label || o.name);
}

function inspectFigure(media, title, url) {
  return action("web.inspect", () => {
    const dialog = element("artifact-viewer");
    const large = media.cloneNode();
    large.id = "figure-content";
    large.loading = "eager";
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

function preview(chat,o) {
  const title = o.label || o.name;
  const block = node("figure");
  block.dataset.object=o.id;
  const header = node("div","figure-tools");
  header.append(node("h4","", title));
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
    media.src = url;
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
    uiMessage(lang,"editor.stepResult",{step:i+1}) + " · " + op.name));

  return (value,lang) => {
    if (!value || typeof value !== "object") return null;
    let linked = false;
    function describe(item) {
      const name = names.get(item?.ref);
      if (!name) return item;
      linked = true;
      const {ref, ...parts} = item;
      const suffix = Object.entries(parts).filter(([,v]) => v != null)
        .map(([k,v]) => k+"="+JSON.stringify(v));
      return [name(lang), ...suffix].join(" · ");
    }
    if (names.has(value.ref)) return describe(value);
    const text = JSON.stringify(value, (_,item) => describe(item));
    return linked ? text : null;
  };
}

function resultContent(chat,task,figures,inventory,methods) {
  const files = chat.objects.filter(o => o.task_id === task.id);
  const latest = chat.messages.findLast(m => m.role === "assistant" && task.messages.includes(m.id) && m.attachments.length);
  const get = ids => ids.map(id => files.find(o => o.id === id)).filter(Boolean);
  const sequences=files.filter(o=>o.sequence);
  const related=new Set(sequences.flatMap(o=>o.related||[]));
  const display = latest ? get(latest.display || []) : files.filter(o =>
    !(related.has(o.id) && o.format==="png") &&
    ["figure","table","vector","boolean","integer","number","str","dict"].includes(o.type));
  const main = latest ? get(latest.downloads || []) : files;
  const other = files.filter(o => !main.includes(o));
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
  inventory.replaceChildren();
  if (files.length>1) {
    const link = node("a","download-action","ZIP · "+files.length);
    link.href = pathFor(chat)+"/tasks/"+task.id+"/archive";
    link.download = "Agent-"+task.id+".zip";
    const li=node("li");
    li.append(link); inventory.append(li);
  }
  function add(parent, obj) {
    const li = node("li");
    li.append(download(chat,obj));
    if (state.deployment==="local" && obj.format!=="directory")
      li.append(action("access.saveAs",()=>localDialog(chat,obj),"ghost small"));
    if (!display.includes(obj) && (!obj.file || obj.type==="figure" || ["csv","tsv","parquet","json"].includes(obj.format))) {
      const detail = fold("web.inspect");
      detail.ontoggle = () => {
        if (detail.open && detail.childElementCount === 1) detail.append(preview(chat,obj));
      };
      li.append(detail);
    }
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
    for (const op of data.operations) {
      const item = node("li");
      item.append(node("code","",op.name)," · ",label(node("span"),statusKey(op.status)));
      const params = node("dl","step-parameters");
      for (const [key,value] of Object.entries(op.parameters)) {
        params.append(node("dt","",key),local(node("dd"),lang =>
          source(value,lang) ?? JSON.stringify(value)));
      }
      if (params.childElementCount) item.append(params);
      if (op.error) item.append(node("p","turn-error",op.error));
      methods.append(item);
    }
  }
  details.ontoggle = load;
  load().catch(reportError => report(reportError));
}
function showResult(tid, focus=false) {
  const chat = state.chat;
  const task = chat.results.find(t => t.id === tid) || chat.results.at(-1);
  state.result = task?.id;
  element("research-layout").classList.toggle("has-results", !!task);
  element("result-navigation").hidden = element("revision-view").hidden = !task;
  element("scientific-empty").hidden = !!task;
  const select = element("result-choice");
  select.disabled = !task;
  select.replaceChildren(...chat.results.map((t,i) => {
    const option = local(new Option("",t.id), language => uiMessage(language,"results.item")+" "+(i+1)+" · "+(t.summary || t.id));

    return option;
  }));
  if (!task) return;
  select.value = task.id;
  element("result-title").textContent = task.summary || word("results.item");
  const explanation = chat.messages.findLast(m=>m.role==="assistant" && task.messages.includes(m.id) && !chat.prompts[task.id]);
  element("result-facts").replaceChildren(explanation ? assistantText(explanation.content,task.reply_language||"") : stepsView(task.steps));
  element("evidence-download").href = pathFor(chat)+"/tasks/"+task.id+"?download=true";
  resultContent(chat, task, element("result-figures"),element("artifact-inventory"),element("result-operations"));
  element("scientific-details").scrollTop = 0;
  if (focus) showWorkspacePanel("results",true);
  saveConveniences();
}
element("result-choice").onchange = e => showResult(e.target.value);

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
    (i+1)+" · "+t.summary+(t.status==="completed"?"":" · "+uiMessage(lang,statusKey(t.status))))).reverse());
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
  target.append(stepsView(task.steps),figures,files,details);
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

function activity(chat,native) {
  if (!native) {
    // History rendering detaches the activity controls. Reattach before looking them up.
    inlineActivity.hidden = !chat.running;
    element("conversation-history").append(inlineActivity);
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
      cancel.disabled = data.canceling;
      cancel.onclick = async () => { cancel.disabled = true; await api(route+"/cancel",{id:data.id}); };
      if (!native) label(element("turn-status"),data.steps.length ? "progress.running":"web.thinking");
      if (data.steps.length) box.replaceChildren(stepsView(data.steps,box.firstChild?.open ?? true));
      const id = data.steps.find(s => s.status==="running")?.id;
      if (operation !== id) {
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
            const li=node("li","",row.step+" · ");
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
        const {summary,points:fresh,cursor:next} = data.training;
        cursor = next;
        for (const row of fresh) points.push(row);
        detail.textContent = summary.phase+" · "+summary.executed_iterations+" / "+summary.requested_iterations;
        if (points.length) {
          if (!curve.isConnected) target.append(curve);
          curve.update({attempt:id,history:points},state.language);
        }
      } else if (data.annotation) {
        const a = data.annotation;
        detail.textContent = [a.phase,a.cluster,a.processed+" / "+a.discovered].filter(Boolean).join(" · ");
      }
    } catch (error) {detail.textContent = error.message;}
    setTimeout(poll, 1500);
  }
  poll();
}
