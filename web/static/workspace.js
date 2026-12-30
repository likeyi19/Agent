"use strict";

// Account, history and path selection share the existing toolbar, dialogs and API.
function workspaceDialog(title, locked=false) {
  const dialog = node("dialog","form-dialog workspace-dialog");
  dialog.setAttribute("aria-labelledby","workspace-heading-"+title);
  document.body.append(dialog);
  dialog.onclose = ()=>dialog.remove();
  if (locked) dialog.oncancel = e=>e.preventDefault();
  return workspaceView(dialog,title,locked ? null : ()=>dialog.close());
}

function workspaceView(dialog,title,cancel) {
  const header = node("header","section-heading");
  const heading = label(node("h2"),title.includes(".") ? title : "access."+title);
  heading.id = dialog.getAttribute("aria-labelledby");
  header.append(heading);
  if (cancel) header.append(action("action.cancel",cancel,"ghost small"));
  const form = node("form","dialog-body");
  const error = node("div","workspace-error small");
  error.setAttribute("role","alert");
  const actions = node("footer","dialog-actions");
  dialog.replaceChildren(header,form,error,actions);
  function field(key,type="text",auto="off") {
    const wrap = node("label");
    const input = node("input");
    input.type = type;
    input.name = key;
    input.autocomplete = auto;
    wrap.append(label(node("span","small muted"),"access."+key),input);
    form.append(wrap);
    return input;
  }
  function run(fn) {
    return async event=>{
      event?.preventDefault();
      if (dialog.inert) return;
      dialog.inert = true;
      error.textContent = "";
      try {await fn();}
      catch(e) {
        const key = "access.error."+e.message;
        error.textContent = UI_CATALOG.en[key] ? word(key) : e.message;
      } finally {dialog.inert = false;}
    };
  }
  function submit(key,fn) {
    form.onsubmit = run(fn);
    const button = action("access."+key,()=>form.requestSubmit(),"primary");
    actions.append(button);
    const implicit = node("button");
    implicit.type="submit";
    implicit.hidden=true;
    form.append(implicit);
    return button;
  }
  return {dialog,form,actions,field,run,submit};
}

const accountChanges = typeof BroadcastChannel === "function" ? new BroadcastChannel("agent.account") : null;
function clearSession(uid) {
  for (const k of Object.keys(sessionStorage))
    if (k.startsWith("agent.web."+uid+".")) sessionStorage.removeItem(k);
}
function leaveAccount() {
  clearSession(state.user.id);
  accountChanges?.postMessage({leave:state.user.id});
  location.reload();
}
if (accountChanges) accountChanges.onmessage = ({data})=>{
  if (data?.leave) clearSession(data.leave);
  if (state.deployment==="online") location.reload();
};

function passwordFields(field, page) {
  const login = page==="login";
  const password = field(page==="change"?"new":"password","password",login?"current-password":"new-password");
  password.required = true;
  const confirm = login ? null : field("confirm","password","new-password");
  if (confirm) confirm.required = true;
  return ()=>{
    if (confirm && confirm.value!==password.value) throw new Error("match");
    return password.value;
  };
}

function accountDialog(page) {
  const editing = page==="account", login = page==="login";
  const {dialog,form,field,actions,submit,run} = workspaceDialog(page,!editing);
  if (!editing) {
    dialog.classList.add("auth-page");
    dialog.querySelector("header").prepend(document.querySelector("#global-toolbar .brand").cloneNode(true));
  }
  const username = field("username","text","username");
  username.required = true;
  username.value = state.user?.username || "";
  const email = login ? null : field("email","email","email");
  if (email) email.value = state.user?.email || "";
  const password = editing ? null : passwordFields(field,page);
  const save = submit(editing?"save":page,async ()=>{
    await api("/api/"+page,{username:username.value,email:email?.value,password:password?.()});
    accountChanges?.postMessage(page);
    location.reload();
  });
  if (editing) {
    dialog.classList.add("account-dialog");
    const notice = node("span","muted small");
    notice.setAttribute("role","status");
    const change = action("access.change",()=>passwordView(dialog,notice),"secondary small change-password");
    const row = node("div","password-actions");
    const remove = action("access.erase",()=>deleteAccountView(dialog),"ghost small destructive delete-account");
    row.append(change,notice,remove);
    form.append(row);
    save.disabled = true;
    form.oninput = ()=>{
      save.disabled = username.value.trim()===state.user.username && email.value.trim()===(state.user.email || "");
    };
    actions.prepend(action("access.logout",run(async ()=>{
      await api("/api/logout",{});
      leaveAccount();
    }),"ghost"));
  } else {
    const other = login ? "register" : "login";
    actions.prepend(action("access."+other,()=>{
      dialog.remove();
      accountDialog(other);
    },"ghost"));
  }
  dialog.showModal();
}

function workspaceSubview(dialog,title,trigger) {
  // Keep the same modal and backdrop, including unsaved fields and file selections.
  const previous = Array.from(dialog.children);
  const cancel = dialog.oncancel;
  const body = dialog.querySelector(".dialog-body");
  const scroll = body.scrollTop;
  function back() {
    dialog.oncancel = cancel;
    dialog.replaceChildren(...previous);
    body.scrollTop = scroll;
    requestAnimationFrame(()=>{
      const focus = trigger.isConnected ? trigger : dialog.querySelector("header button,.section-heading button");
      focus?.focus({preventScroll:true});
    });
  }
  const view = workspaceView(dialog,title,back);
  dialog.oncancel = event=>{
    event.preventDefault();
    if (!dialog.inert) back();
  };
  return {...view,back};
}

function confirmDeletion(trigger,title,message,remove) {
  const dialog = trigger.closest("dialog");
  const {form,submit,back} = workspaceSubview(dialog,title,trigger);
  form.append(node("p","deletion-warning",message));
  const button = submit("delete",async ()=>{
    await remove();
    back();
  });
  button.classList.add("erase-confirm");
  dialog.querySelector("header button").focus();
}

function deleteAccountView(dialog) {
  const {form,field,submit} = workspaceSubview(dialog,"erase",dialog.querySelector(".delete-account"));
  form.append(label(node("p","deletion-warning"),"access.permanent",{name:state.user.username}));
  const password = field("current","password","current-password");
  password.required = true;
  const button = submit("erase",async ()=>{
    try {
      await api("/api/account/delete",{password:password.value});
    } catch (error) {
      if (error.message==="credentials") throw new Error("incorrectPassword");
      throw error;
    } finally {
      password.value = "";
      button.disabled = true;
    }
    leaveAccount();
  });
  button.classList.add("erase-confirm");
  button.disabled = true;
  password.oninput = ()=>{button.disabled = !password.value;};
  password.focus();
}

function passwordView(dialog,notice) {
  const {form,field,submit,back} = workspaceSubview(dialog,"change",dialog.querySelector(".change-password"));
  const password = passwordFields(field,"change");
  submit("save",async ()=>{
    await api("/api/account/password",{password:password()});
    label(notice,"access.changed");
    back();
  });
  form.querySelector("input").focus();
}
element("account").onclick = ()=>accountDialog("account");

function historyCreatedAt(timestamp) {
  const d = new Date(timestamp);
  const pad = n=>String(n).padStart(2,"0");
  return `${d.getFullYear()}-${pad(d.getMonth()+1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

element("recent-toggle").onclick = async ()=>{
  state.history = await api("/api/chats");
  const {dialog,form,field,run} = workspaceDialog("history");
  const input = field("search","search");
  const list = node("div","workspace-list");
  const chosen = new Set();
  let selecting = false, visible = [];
  const toolbar = node("div","history-tools");
  const select = action("access.select",()=>{
    selecting = !selecting;
    chosen.clear();
    refresh();
  });
  const all = action("access.selectAll",()=>{
    if (chosen.size===visible.length) chosen.clear();
    else for (const id of visible) chosen.add(id);
    refresh();
  });
  const erase = action("access.delete",()=>confirmDeletion(erase,"delete",
      word("access.deleteMany",{count:chosen.size}),()=>removeChats([...chosen])),"ghost small destructive");
  toolbar.append(select,all,erase);
  form.append(toolbar,list);
  form.onsubmit = e=>e.preventDefault();
  function updateSelection() {
    label(select,selecting?"access.exitSelect":"access.select");
    all.hidden = erase.hidden = !selecting;
    all.disabled = !visible.length;
    label(all,chosen.size && chosen.size===visible.length?"access.clearAll":"access.selectAll");
    erase.disabled = !chosen.size;
    label(erase,"access.deleteCount",{count:chosen.size});
  }
  async function removeChats(ids) {
    await api("/api/chats/delete",{ids});
    const removed = new Set(ids);
    state.history = state.history.filter(c=>!removed.has(c.id));
    for (const id of removed) {
      for (const key of [id,"call."+id]) sessionStorage.removeItem("agent.web."+state.user.id+"."+key);
    }
    if (removed.has(state.chat?.id)) {
      state.chat=null;
      await restore(false);
    }
    if (removed.has(state.native?.id)) {
      state.native=null;
      if (document.body.dataset.mode==="native") await restore(true);
      packageMenu.value="";
      packageMenu.dispatchEvent(new Event("change"));
    }
    chosen.clear();
    selecting=false;
    refresh();
  }
  function refresh() {
    list.replaceChildren();
    visible=[];
    const q = input.value.trim().toLowerCase();
    for (const chat of state.history) {
      const native = chat.workspace==="native";
      const title = conversationTitle(chat,state.language);
      const detail = (native?"Native Functions":"AI Research")+"  "+historyCreatedAt(chat.created_at);
      if (![title,detail,chat.id].join(" ").toLowerCase().includes(q)) continue;
      visible.push(chat.id);
      const heading = local(node("strong"),lang=>conversationTitle(chat,lang));
      if (selecting) {
        const row = node("label","selection-row");
        const box = node("input");
        box.type="checkbox";
        box.checked=chosen.has(chat.id);
        box.onchange=()=>{
          if (box.checked) chosen.add(chat.id);
          else chosen.delete(chat.id);
          updateSelection();
        };
        const info=node("span","history-choice");
        info.append(heading,node("span","small muted",detail));
        row.append(box,info);
        list.append(row);
        continue;
      }
      const row = node("div","workspace-row");
      const open = node("button","ghost");
      open.type = "button";
      open.append(heading,node("span","small muted",detail));
      open.title = title;
      open.onclick = run(async ()=>{
        const reset = native && state.native?.id!==chat.id;
        await openSession(chat.id,native);
        if (reset) {
          populateNative();
          packageMenu.dispatchEvent(new Event("change"));
          nativePane("config");
        }
        await mode(chat.workspace);
        dialog.close();
      });
      const rename = action("access.rename",()=>{
        const view = workspaceSubview(dialog,"rename",rename);
        const name = view.field("title");
        name.value = chat.title;
        name.required = true;
        const save = view.submit("save",async ()=>{
          const title = name.value.trim();
          if (!title) return;
          await api(pathFor(chat)+"/rename",{title});
          chat.title = title;
          if (state.chat.id===chat.id) {
            state.chat.title=title;
            showConversationTitle(state.chat);
          }
          refresh();
          view.back();
        });
        name.oninput = ()=>{save.disabled = !name.value.trim();};
        name.oninput();
        name.select();
      },"ghost small");
      const remove = action("access.delete",()=>confirmDeletion(remove,"delete",
          title+"\n"+word("access.warning"),()=>removeChats([chat.id])),"ghost small");
      row.append(open,rename,remove);
      list.append(row);
    }
    updateSelection();
    if (!list.children.length) list.append(label(node("p","muted"),"recent.noRecentConversations"));
  }
  input.oninput=()=>{chosen.clear(); refresh();};
  refresh();
  dialog.showModal();
};

element("local-files").onclick = ()=>localDialog(document.body.dataset.mode==="native"?state.native:state.chat);
function localDialog(chat,obj) {
  const {dialog,form,field,actions,run,submit} = workspaceDialog(obj?"saveAs":"local");
  const path = field("path");
  path.value = stored("folder","~");
  path.required = true;
  const list = node("div","workspace-list");
  form.append(label(node("p","small muted"),obj?"access.destination":"access.source"),list);
  async function browse(value) {
    const folder = await api("/api/local/browse",{path:value});
    path.value = folder.path;
    if (folder.file) return;
    keep("folder",folder.path);
    list.replaceChildren(action("access.parent",run(()=>browse(folder.parent)),"ghost"));
    for (const entry of folder.entries) {
      const name = folder.path.replace(/\/$/,"")+"/"+entry.name;
      const button = node("button","ghost",entry.name+(entry.directory?"/":""));
      button.type = "button";
      button.onclick = run(()=>{
        if (entry.directory) return browse(name);
        path.value=name;
      });
      list.append(button);
    }
  }
  actions.append(action("access.browse",run(()=>browse(path.value))));
  submit(obj?"save":"add",async ()=>{
    if (obj) {
      const saved = await api(fileUrl(chat,obj)+"/save",{path:path.value});
      const view = workspaceView(dialog,"saved",null);
      view.form.append(node("p","saved-path",saved.path));
      view.actions.append(action("action.done",()=>dialog.close(),"primary"));
      return;
    } else {
      const file = await api(pathFor(chat)+"/local",{path:path.value});
      chat.objects.push(file);
      if (chat===state.native) {
        refreshNativeSources();
      } else {
        attach([file]);
        saveConveniences();
      }
    }
    dialog.close();
  });
  dialog.showModal();
  run(()=>browse(path.value))();
}
