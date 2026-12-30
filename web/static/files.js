"use strict";

const pathFor = chat => "/api/chats/" + encodeURIComponent(chat.id);
const fileUrl = (chat, obj) => pathFor(chat) + "/objects/" + obj.id;
const word = (key, slots) => uiMessage(state.language, key, slots);
const label = (node, key, slots) => bindMessage(node, key, state.language, slots);
const local = (node, format) => bindLocaleText(node, state.language, format);

function node(tag, css="", text="") {
  const el = document.createElement(tag);
  el.className = css;
  el.textContent = text;
  return el;
}

function action(key, fn, css="secondary small") {
  const b = label(node("button", css), key);
  b.type = "button";
  b.onclick = fn;
  return b;
}

function report(error, target = document.body.dataset.mode === "native" ? "native-error" : "client-error") {
  element(target).textContent = error?.message || error || "";
  element(target).hidden = !error;
}

window.addEventListener("unhandledrejection", event => report(event.reason));
async function api(path, body) {
  const headers = state.user ? {"X-Agent-User":state.user.id} : {};
  const response = await fetch(path, body === undefined ? {headers} : {
    method: "POST", headers: {...headers,"Content-Type": "application/json"}, body: JSON.stringify(body)
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    if (response.status===401 && state.user && error.detail!=="credentials") location.reload();
    throw new Error(error.detail || response.statusText);
  }
  return response.json();
}

function upload(chat, file, metadata = {}, progress) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    const query = new URLSearchParams({name:file.name, metadata:JSON.stringify(metadata)});
    request.open("POST", pathFor(chat) + "/upload?" + query);
    request.setRequestHeader("X-Agent-User",state.user.id);
    request.responseType = "json";
    if (progress) {
      const {bar,status} = progress;
      const waiting = () => {
        bar.removeAttribute("value");
        label(status,"attachment.waiting");
      };
      request.upload.onprogress = e => {
        if (!e.lengthComputable) return;
        if (e.loaded >= e.total) waiting();
        else bar.value = e.loaded / e.total;
      };
      request.upload.onload = waiting;
    }
    request.onerror = request.onabort = () => reject(new Error(word("attachment.uploadFailed")));
    request.onload = () => {
      if (request.status !== 200) return reject(new Error(request.response?.detail || request.statusText));
      chat.objects.push(request.response);
      resolve(request.response);
    };
    request.send(file);
  });
}

function ownsStage(task,id) {
  return task.id===id || !!task.stage_ids?.includes(id);
}
function resultFiles(chat,task) {
  return chat.objects.filter(o=>ownsStage(task,o.task_id));
}
function resultCaption(chat,task,locale) {
  const title=task.result_title || task.summary;
  return uiMessage(locale,"results.item")+" "+resultNumber(chat,task.id)+(title ? "  "+title : "");
}
function resultNumber(chat, taskId) {
  return chat.results.findIndex(t => ownsStage(t,taskId)) + 1;
}
function fileName(chat, obj, locale) {
  return (obj.label || obj.title || obj.name) + (obj.task_id ? " (" + uiMessage(locale, "results.item") + " " + resultNumber(chat, obj.task_id) + ")" : "");
}
async function deleteUpload(chat, obj) {
  await api(fileUrl(chat,obj)+"/delete",{});
  chat.objects = chat.objects.filter(o=>o.id!==obj.id);
}

async function removeAttachment(index) {
  const obj = state.attachments[index];
  if (obj.draft && !state.attachments.some((o,i)=>i!==index && o.id===obj.id)) {
    state.removing = true;
    controls();
    try {
      await deleteUpload(state.chat,obj);
    } catch (error) {
      // Another tab may already have used this upload.
      if (error.message!=="inUse") {
        report(error.message==="busy" ? word("access.error.busy") : error);
        return;
      }
    } finally {
      state.removing = false;
      controls();
    }
  }
  state.attachments.splice(index,1);
  renderAttachments();
}

function renderAttachments() {
  element("chat-attachments").replaceChildren(...state.attachments.map((obj, index) => {
    const row = node("li", "attachment");
    const title = local(node("strong"), locale => fileName(state.chat, obj, locale));
    const wrap = node("span");
    wrap.append(title);
    row.append(wrap, action(obj.draft ? "attachment.discard" : "attachment.remove",()=>removeAttachment(index),"ghost"));
    return row;
  }));
  saveConveniences();
  controls();
}

let queue = [];
function selectedFiles() {
  element("upload-selection").replaceChildren(...queue.map((item, i) => {
    const row = node("li", "file-actions");
    row.append(node("span", "", [item.file.name,formatBytes(item.file.size),item.metadata.library,item.metadata.role,item.metadata.lane,item.metadata.chunk].filter(Boolean).join("  ")));
    if (item.error) row.append(node("span", "turn-error", item.error));
    row.append(action("attachment.remove", () => {queue.splice(i,1); selectedFiles();}));
    return row;
  }));
  element("upload-file-button").disabled = !queue.length;
}
function addFiles(files, metadata = {}) {
  let order=0;
  if (metadata.kind==="fastq") {
    for (const o of state.chat?.objects||[]) order=Math.max(order,o.registration?.upload_order||0);
    for (const q of queue) order=Math.max(order,q.metadata.upload_order||0);
  }
  for (const file of files) queue.push({file, metadata:metadata.kind==="fastq" ?
    {...metadata,upload_order:++order} : metadata});
  selectedFiles();
}
function attachCollection(items) {
  const ids=new Set(items.map(o=>o.id));
  const first=state.attachments.findIndex(o=>ids.has(o.id));
  if (first===-1) state.attachments.push(...items);
  else {
    state.attachments=state.attachments.filter(o=>!ids.has(o.id));
    state.attachments.splice(first,0,...items);
  }
  renderAttachments();
}
function openUploads() {
  if (!state.uploading) {
    fastqMembers();
    selectedFiles();
  }
  openConversationDialog(element("attachment-dialog"));
}
element("attach-chat-files").onclick = openUploads;
element("close-attachments").onclick = () => closeConversationDialog(element("attachment-dialog"));
element("browse-chat-files").onclick = () => element("chat-files").click();
element("chat-files").onchange = e => {addFiles(e.target.files); e.target.value = "";};
const declared = node("input");
declared.type = "file";
element("browse-declared-file").onclick = () => declared.click();
const fileType = element("upload-type");
for (const [value,key] of [
  ["fasta", "attachment.addAReferenceGenome"],
  ["chain", "attachment.addAReusableLiftoverChain"],
  ["gene_annotation", "attachment.addReusableGeneAnnotation"],
  ["go_ontology", "attachment.addGoOntology"],
  ["go_annotation", "attachment.addGoAnnotations"],
  ["go_gene_mapping", "attachment.addGeneIdentifierMapping"],
  ["gene_relationship", "attachment.addReusableGeneRelationships"],
]) fileType.append(label(new Option("",value),key));
const fastqSubmit = element("complete-fastq-collection");
const memberLabel = element("fastq-collection-label");
function fastqMembers() {
  const list = element("fastq-members");
  const files = (state.chat?.objects||[]).filter(o=>o.registration?.kind==="fastq")
    .sort((a,b)=>(a.registration.upload_order||0)-(b.registration.upload_order||0));
  const memberships=new Map();
  for (const group of state.chat?.collections||[]) {
    const label=[group.name,group.id?.slice(0,8)].filter(Boolean).join("  ");
    for (const id of group.members) {
      if (!memberships.has(id)) memberships.set(id,[]);
      memberships.get(id).push(label);
    }
  }
  list.replaceChildren(...files.map(o=>{
    const m=o.registration, row=node("label","fastq-member"), box=node("input");
    box.type="checkbox";
    box.value=o.id;
    box.checked=!memberships.has(o.id) && (!element("fastq-library").value || m.library===element("fastq-library").value);
    row.append(box,local(node("span"),lang=>uiMessage(lang,"attachment.memberIdentity",{
      name:o.name,library:m.library,role:m.role,lane:m.lane||"—",chunk:m.chunk||"—"
    })+(memberships.has(o.id)?"  "+memberships.get(o.id).join(" / "):"")));
    return row;
  }));
  list.onchange=()=>{fastqSubmit.disabled=!list.querySelector("input:checked");};
  list.dispatchEvent(new Event("change"));
}
fastqSubmit.onclick=async()=>{
  const chat=state.chat;
  const ids=Array.from(element("fastq-members").querySelectorAll("input:checked"),box=>box.value);
  const status=element("fastq-collection-status");
  fastqSubmit.disabled=true;
  try {
    const group=await api(pathFor(chat)+"/fastq",{ids,label:memberLabel.value.trim()});
    if (chat!==state.chat) return;
    chat.collections.push(group);
    const objects=new Map(chat.objects.map(o=>[o.id,o]));
    status.textContent=group.name+"  "+group.members.length;
    attachCollection(group.members.map(id=>objects.get(id)));
    fastqMembers();
    closeConversationDialog(element("attachment-dialog"));
  } catch(error) {status.textContent=error.message;fastqSubmit.disabled=false;}
};
fileType.onchange = () => {
  element("browse-declared-file").disabled = !fileType.value;
  const fastq = fileType.value === "fastq";
  const taxon = ["fasta","gene_annotation","go_annotation","go_gene_mapping","gene_relationship"].includes(fileType.value);
  element("fastq-fields").hidden = element("fastq-collection-fields").hidden = !fastq;
  memberLabel.disabled=!fastq;
  element("reference-taxon-field").hidden=element("reference-taxon").disabled=!taxon;
  for (const el of element("fastq-fields").querySelectorAll("input,select")) el.disabled = !fastq;
  if (fastq) fastqMembers();
};
fileType.dispatchEvent(new Event("change"));
declared.onchange = () => {
  const meta = {kind:fileType.value};
  const taxon=element("reference-taxon");
  if (!taxon.disabled && taxon.value) meta.taxon_id=Number(taxon.value);
  if (meta.kind === "fastq") {
    for (const k of ["library","layout","lane","chunk","role","compression"]) {
      const value = element("fastq-"+k).value.trim();
      if (value) meta[k] = value;
    }
    for (const k of ["library","layout","role","compression"]) {
      if (!meta[k]) {declared.value="";element("fastq-"+k).focus();return;}
    }
  }
  addFiles(declared.files, meta);
  declared.value = "";
};

element("upload-file-button").onclick = async () => {
  const chat = state.chat;
  if (state.uploading) return;
  const batch = queue;
  queue = [];
  const list = element("upload-selection");
  list.replaceChildren();
  element("upload-file-button").disabled = true;
  const browse = element("browse-chat-files");
  const advanced = element("advanced-uploads");
  state.uploading = browse.disabled = advanced.inert = true;
  controls();
  const results = await Promise.all(batch.map(async item => {
    const row = node("li", "", item.file.name);
    const bar = node("progress");
    const status = node("span","small muted");
    status.setAttribute("role","status");
    bar.setAttribute("aria-label",item.file.name);
    bar.value = 0;
    row.append(bar,status);
    list.append(row);
    try {
      const obj = await upload(chat,item.file,item.metadata,{bar,status});
      bar.value = 1;
      label(status,"attachment.received");
      return obj;
    } catch (error) {
      item.error = error.message==="busy" ? word("access.error.busy") : error.message;
      bar.remove();
      label(status,"attachment.uploadFailed");
      return null;
    }
  }));
  browse.disabled = advanced.inert = false;
  queue.unshift(...batch.filter((item,i) => !results[i]));
  state.uploading = false;
  if (state.chat.id === chat.id) {
    state.attachments.push(...results.filter(o=>o && o.registration?.kind!=="fastq").map(o=>({...o,draft:true})));
    renderAttachments();
  }
  selectedFiles();
  if (batch.some(item=>item.metadata.kind==="fastq")) fastqMembers();
  else if (!queue.length) closeConversationDialog(element("attachment-dialog"));
};

function pickFiles(chat, files, onPick) {
  const chosen = [];
  const confirm = element("add-uploaded");
  confirm.disabled = true;
  const list = element("uploaded-choices");
  function choice(obj) {
    const row = node("label","selection-row");
    const box = node("input");
    box.type = "checkbox";
    box.onchange = () => {
      if (box.checked) chosen.push(obj);
      else chosen.splice(chosen.indexOf(obj),1);
      confirm.disabled = !chosen.length;
    };
    row.append(box, local(node("span"), locale => obj.label || obj.name));
    return row;
  }
  function fileRow(obj) {
    const row = choice(obj);
    const outer = node("div","web-file-row");
    const line = node("div","file-actions");
    line.append(row);
    outer.append(line);
    if (obj.uploaded && chat===state.chat && !obj.shared) {
      const remove = action("access.delete",()=>confirmDeletion(remove,"deleteFile",
          word("attachment.deleteFile",{name:obj.name}),async ()=>{
        await deleteUpload(chat,obj);
        const index = chosen.indexOf(obj);
        if (index!==-1) chosen.splice(index,1);
        confirm.disabled = !chosen.length;
        state.attachments = state.attachments.filter(o=>o.id!==obj.id);
        renderAttachments();
        outer.remove();
      }),"ghost small destructive");
      line.append(remove);
    }
    if (!obj.file || state.deployment==="online") return outer;
    const share = node("details");
    const heading = label(node("summary"),obj.shared ? "resource.registered" : obj.shared===false ? "resource.reconsider":"resource.share");
    share.append(heading);
    if (!obj.shared) {
      const summary = node("input"), type = node("select");
      summary.value = obj.label || obj.name;
      for (const kind of ["references","models","databases","indexes"]) type.add(new Option(kind,kind));
      const decide = async yes => {
        const saved = await api(fileUrl(chat,obj)+"/share",{share:yes,type:type.value,summary:summary.value});
        obj.shared = yes;
        if (yes && !state.resources.some(r=>r.id===saved.id)) state.resources.push({
          id:saved.id,type:saved.type,format:saved.format,summary:saved.summary,role:saved.properties.role,
          model:saved.properties.model,version:saved.properties.version,assembly:saved.properties.organisms?.[0]?.assembly
        });
        label(heading,yes?"resource.registered":"resource.reconsider");
        share.open = false;
        if (yes) {
          share.replaceChildren(heading);
          line.querySelector(".destructive")?.remove();
          showResources();
          search.oninput();
        }
      };
      share.append(label(node("p","muted small"),"web.shareHelp"),type,summary,
        action("resource.share",()=>decide(true)),action("resource.decline",()=>decide(false)));
    }
    outer.append(share);
    return outer;
  }
  list.replaceChildren();
  function group(rows, caption, open=false) {
    const block=node("details","file-group");
    block.open=open;
    block.append(local(node("summary"),lang=>caption(lang)+" ("+rows.length+")"));
    const fill=()=>{if(block.open && block.childElementCount===1) block.append(...rows.map(fileRow));};
    block.ontoggle=fill;
    list.append(block);
    fill();
    return block;
  }
  const uploads=files.filter(o=>!o.task_id);
  const top=uploads.length ? group(uploads,lang=>uiMessage(lang,"results.uploads"),true) : list;
  for (const task of [...chat.results].reverse()) {
    const rows=files.filter(o=>ownsStage(task,o.task_id));
    if (rows.length) group(rows,lang=>resultCaption(chat,task,lang));
  }
  if (chat===state.chat) {
    const byId = new Map(files.map(o=>[o.id,o]));
    for (const group of chat.collections) {
      const items = group.members.map(id=>byId.get(id));
      if (!items.every(Boolean)) continue;
      const title = ["FASTQ",group.name,items.length,group.id?.slice(0,8)].filter(Boolean).join("  ");
      const button = node("button","secondary small",title);
      button.type = "button";
      button.onclick = ()=>{
        const ids = new Set(items.map(o=>o.id));
        onPick([...chosen.filter(o=>!ids.has(o.id)),...items]);
        closeConversationDialog(element("uploaded-dialog"));
      };
      top.append(button);
    }
  }
  const resources = element("public-resources");
  const search = element("resource-search");
  const options = element("resource-options");
  const available = new Set();
  function showResources() {
    resources.hidden = !state.resources.length;
    for (const r of state.resources) {
      if (available.has(r.id)) continue;
      available.add(r.id);
      options.append(choice({id:r.id,name:r.summary,resource:true}));
    }
  }
  search.value = "";
  search.oninput = ()=>{
    const query = search.value.trim().toLowerCase();
    for (const row of options.children) row.hidden = !row.textContent.toLowerCase().includes(query);
  };
  resources.open = false;
  options.replaceChildren();
  showResources();
  confirm.onclick = () => {
    onPick(chosen);
    closeConversationDialog(element("uploaded-dialog"));
  };
  openConversationDialog(element("uploaded-dialog"));
}
function attach(files) {
  attachCollection(files);
  showWorkspacePanel("conversation");
  element("utterance").focus();
}
element("choose-uploads").onclick = () => pickFiles(state.chat, state.chat.objects, attach);
for (const b of document.querySelectorAll("[data-close-dialog]")) b.onclick = () => closeConversationDialog(b.closest("dialog"));
for (const d of document.querySelectorAll("dialog.form-dialog")) d.oncancel = event => {
  event.preventDefault();
  closeConversationDialog(d);
};
