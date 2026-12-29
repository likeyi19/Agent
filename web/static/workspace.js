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
  const heading = label(node("h2"),"access."+title);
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
if (accountChanges) accountChanges.onmessage = ()=>{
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
    row.append(change,notice);
    form.append(row);
    save.disabled = true;
    form.oninput = ()=>{
      save.disabled = username.value.trim()===state.user.username && email.value.trim()===(state.user.email || "");
    };
    actions.prepend(action("access.logout",run(async ()=>{
      await api("/api/logout",{});
      accountChanges?.postMessage("logout");
      for (const k of Object.keys(sessionStorage))
        if (k.startsWith("agent.web."+state.user.id+".")) sessionStorage.removeItem(k);
      location.reload();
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

function passwordView(dialog,notice) {
  // Swap only the contents. The modal, backdrop and unsubmitted profile stay intact.
  const profile = Array.from(dialog.children);
  function back() {
    dialog.oncancel = null;
    dialog.replaceChildren(...profile);
    requestAnimationFrame(()=>dialog.querySelector(".change-password")?.focus());
  }
  const {form,field,submit} = workspaceView(dialog,"change",back);
  const password = passwordFields(field,"change");
  dialog.oncancel = event=>{
    event.preventDefault();
    if (!dialog.inert) back();
  };
  submit("save",async ()=>{
    await api("/api/account/password",{password:password()});
    label(notice,"access.changed");
    back();
  });
  form.querySelector("input").focus();
}
element("account").onclick = ()=>accountDialog("account");

element("recent-toggle").onclick = async ()=>{
  state.history = await api("/api/chats");
  const {dialog,form,field,run} = workspaceDialog("history");
  const input = field("search","search");
  const list = node("div","workspace-list");
  form.append(list);
  form.onsubmit = e=>e.preventDefault();
  function refresh() {
    list.replaceChildren();
    const q = input.value.trim().toLowerCase();
    for (const chat of state.history) {
      const native = chat.workspace==="native";
      const title = chat.title || word("toolbar.new");
      const detail = (native?"Native Functions":"AI Research")+" · "+chat.id.slice(0,8);
      if (![title,detail,chat.id].join(" ").toLowerCase().includes(q)) continue;
      const row = node("div","workspace-row");
      const open = node("button","ghost");
      open.type = "button";
      open.append(node("strong","",title),node("span","small muted",detail));
      open.title = chat.id;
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
      const rename = action("access.rename",run(async ()=>{
        const title = prompt(word("access.rename"),chat.title)?.trim();
        if (!title) return;
        await api(pathFor(chat)+"/rename",{title});
        chat.title = title;
        if (state.chat.id===chat.id) {
          state.chat.title=title;
          element("context-full").textContent=title;
        }
        refresh();
      }),"ghost small");
      const remove = action("access.delete",run(async ()=>{
        if (!confirm(title+"\n"+word("access.warning"))) return;
        await api(pathFor(chat)+"/delete",{});
        state.history = state.history.filter(c=>c.id!==chat.id);
        if (chat.id === (native ? state.native : state.chat)?.id) {
          if (native) state.native=null;
          else state.chat=null;
          if (!native || document.body.dataset.mode==="native") await restore(native);
          if (native) {
            packageMenu.value="";
            packageMenu.dispatchEvent(new Event("change"));
          }
        }
        for (const key of [chat.id,"call."+chat.id]) sessionStorage.removeItem("agent.web."+state.user.id+"."+key);
        refresh();
      }),"ghost small");
      row.append(open,rename,remove);
      list.append(row);
    }
    if (!list.children.length) list.append(label(node("p","muted"),"recent.noRecentConversations"));
  }
  input.oninput=refresh;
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
      alert(word("access.saved")+"\n"+saved.path);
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
