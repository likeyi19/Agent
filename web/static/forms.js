"use strict";

// Native, clarification and rerun share omission, defaults and scalar values.
// File mounts and model construction stay in the Native adapter.
function parameterEditor(name, spec, initial, prompt) {
  const row = node("div","native-argument"), identity = node("div"), title = node("label");
  const enabled = node("input"), code = node("code");
  enabled.type = "checkbox";
  enabled.checked = initial !== undefined || Boolean((spec.required && !prompt) || prompt?.single);
  for (const part of name.split("_")) {
    if (code.hasChildNodes()) code.append("_", node("wbr"));
    code.append(part);
  }
  title.append(enabled, code);
  const help = node("details","native-help"), summary = node("summary","","?");
  nativeArgumentLabel(summary, "native.argumentInputType", name);
  help.append(summary, node("code","",spec.annotation || [spec.type ?? spec.kind].flat().join(" | ")));
  if (spec.help || spec.description) help.append(node("p","",spec.help || spec.description));
  identity.append(title,help);
  if (prompt?.question) identity.append(node("p","small",prompt.question));
  const controls = node("fieldset","native-controls"), editor = node("div"), mode = node("select","native-mode");
  controls.setAttribute("aria-label",name);
  nativeArgumentLabel(mode,"native.argumentInputType",name);
  const fallback = node("div","native-default");
  const known = spec.default_known ?? Object.hasOwn(spec,"default");
  if (!spec.required && (known || spec.native_default || spec.default_known === false)) {
    local(fallback, locale => known ? uiMessage(locale,"native.default")+"  "+JSON.stringify(spec.default)
      : [uiMessage(locale,"native.nativeDefault"),spec.native_default].filter(Boolean).join("  "));
    editor.append(fallback);
  }
  editor.append(controls);
  row.append(identity,editor);
  const choice = node("select");
  nativeArgumentLabel(choice,"native.argumentChoice",name);
  const options = prompt?.choices || spec.choices;
  const choices = options?.length ? options : [spec.kind ?? spec.type].flat().includes("boolean") ? [true,false] : [];
  for (const item of choices) choice.add(new Option(String(item),JSON.stringify(item)));
  const value = initial !== undefined ? initial : spec.default;
  const prior = choices.includes(value) ? JSON.stringify(value) : choice.options[0]?.value || "";
  choice.value = prior;
  function sync() {
    controls.disabled = controls.hidden = !enabled.checked;
    fallback.hidden = enabled.checked;
    row.dataset.supply = !enabled.checked ? "omitted" : mode.value === "null" ? "null" : "supplied";
  }
  return {row,enabled,controls,editor,mode,choice,choices,prior,sync};
}

function inputText(kind, value) {
  if (value == null) return "";
  return kind === "text" || kind === "string" ? String(value) : JSON.stringify(value);
}

function readValue(kind, input) {
  if (kind === "null") return null;
  return kind === "text" || kind === "string" ? input.value : JSON.parse(input.value);
}

function argument(chat, name, spec, initial, prompt, source) {
  const {row,enabled,controls,mode,choice,choices,sync} = parameterEditor(name,spec,initial,prompt);
  const slot = node("div");
  controls.append(mode,slot);
  const types = [spec.type].flat();
  const prior = initial !== undefined ? initial : spec.default;
  const possible = [...(choices.length ? ["choice"] : []), "object","files","directory","text","json","null"];
  const names = {choice:"editor.choice",object:"native.savedInput",files:"native.files",directory:"native.directory",text:"native.text",
                 json:"web.json", null:"native.nullOption"};
  for (const value of possible) mode.add(label(new Option("",value),names[value]));
  const saved = initial?.ref && Object.keys(initial).length === 1 &&
    (chat.objects.some(x=>x.id===initial.ref) || state.resources.some(x=>x.id===initial.ref));
  const linked = !saved && source?.(initial,state.language);
  if (linked) mode.prepend(label(new Option("","linked"),"editor.linkedInput"));
  mode.value = initial === null ? "null" : saved ? "object" : linked ? "linked" :
    choices.length && (initial === undefined || choices.includes(initial)) ? "choice" :
    initial !== undefined ? typeof initial === "string" ? "text" : "json" :
    types.some(t => ["path","AnnData","table","vector","matrix","Index"].includes(t)) ? "object" :
    types.includes("string") || (prompt?.fields?.length && !types.includes("number") && !types.includes("integer")) ? "text" : "json";
  let value;
  function render() {
    slot.replaceChildren();
    let input;
    switch (mode.value) {
      case "linked":
        slot.append(local(node("div","parameter-source"), lang => source(initial,lang)));
        value = () => initial;
        return;
      case "null": value = () => readValue("null"); return;
      case "choice":
        input = choice;
        value = () => readValue("choice",input);
        break;
      case "object":
        input = node("select");
        input.dataset.objects = "";
        input.refresh = () => {
          const selected = input.value;
          input.replaceChildren(label(new Option("",""),"native.choose"));
          for (const obj of chat.objects) input.add(new Option(fileName(chat,obj,state.language),obj.id));
          for (const r of state.resources) input.add(new Option(r.summary,r.id));
          input.value = selected;
        };
        input.refresh();
        if (initial?.ref) input.value = initial.ref;
        value = () => {
          if (!input.value) throw new Error(name+"  "+word("native.choose"));
          return {ref:input.value};
        };
        break;
      case "directory": {
        input = node("input");
        input.type = "file";
        input.webkitdirectory = true;
        const status = node("span","small");
        let folder;
        input.onchange = async () => {
          folder = null;
          const files = [...input.files];
          if (!files.length) return;
          input.disabled = true;
          try {
            const group = crypto.randomUUID();
            let done = 0;
            const uploaded = await Promise.all(files.map(async file => {
              const result = await upload(chat,file,{group,relative:file.webkitRelativePath});
              status.textContent = (++done)+" / "+files.length;
              return result;
            }));
            folder = await api(pathFor(chat)+"/folder",{member:uploaded[0].id});
            chat.objects.push(folder);
          } finally {input.disabled = false;}
        };
        value = () => {
          if (!folder) throw new Error(name+"  "+word("native.choose"));
          return {ref:folder.id};
        };
        slot.append(status);
        break;
      }
      case "files": {
        const selected = [];
        const list = node("ol","compact-list");
        const add = files => {
          selected.push(...files);
          list.replaceChildren(...selected.map((obj,i) => {
            const li = node("li","",obj.name+" ");
            const up = node("button","ghost small","↑");
            up.type = "button"; up.disabled = i === 0;
            up.onclick = () => {selected.splice(i-1,0,...selected.splice(i,1)); add([]);};
            li.append(up,action("attachment.remove",()=>{selected.splice(i,1);add([]);},"ghost small"));
            return li;
          }));
        };
        input = node("input"); input.type = "file"; input.multiple = true;
        let pending;
        input.onchange = async () => {
          input.disabled = true;
          try {
            pending = Promise.all([...input.files].map(file => upload(chat,file)));
            add(await pending);
          } finally {input.disabled=false;input.value="";pending=null;}
        };
        slot.append(list,action("attachment.chooseUploaded", () => pickFiles(chat,chat.objects,add)));
        value = () => {
          if (pending || !selected.length) throw new Error(name+"  "+word("attachment.choose"));
          const refs = selected.map(obj => ({ref:obj.id}));
          return refs.length === 1 && !types.includes("array") ? refs[0] : refs;
        };
        break;
      }
      default: {
        const json = mode.value === "json";
        input = node(json ? "textarea" : "input");
        input.value = inputText(mode.value,prior);
        if (prompt?.fields?.length) {
          const fields = node("select");
          fields.add(label(new Option("",""),"native.choose"));
          for (const [source, group, options] of prompt.fields) {
            const g = node("optgroup"); g.label = source+"  "+group;
            for (const key of options) g.append(new Option(String(key),String(key)));
            fields.append(g);
          }
          fields.onchange = () => {input.value = json ? JSON.stringify(fields.value) : fields.value;};
          slot.append(fields);
        }
        value = () => readValue(mode.value,input);
      }
    }
    input.setAttribute("aria-label",name);
    slot.append(input);
  }
  mode.onchange = () => { render(); sync(); };
  enabled.onchange = () => {
    sync();
    if (enabled.checked && !value) render();
  };
  enabled.onchange();
  let changed = false;
  row.addEventListener("input", () => {changed=true;});
  row.addEventListener("change", () => {changed=true;});
  return {row, read: () => initial !== undefined && !changed ? initial : enabled.checked ? value() : undefined};
}

function fieldsFor(chat, tool, params = {}, required, optional, source) {
  const inputs = [];
  for (const [name,spec] of Object.entries(tool.parameters)) {
    if (name === "out_dir") continue;
    const field = argument(chat,name,spec,params[name],undefined,source);
    (spec.required || name in params ? required : optional).append(field.row);
    inputs.push([name,field.read]);
  }
  return () => Object.fromEntries(inputs.map(([k,get])=>[k,get()]).filter(([,v])=>v!==undefined));
}

function choiceButtons(choices,choose) {
  const row=node("div","clarification-choices quick-choices");
  for (const value of choices) {
    const button=node("button","secondary small",String(value));
    button.type="button";
    button.onclick=()=>choose(value);
    row.append(button);
  }
  return row;
}

function questions(task, {missing,inputs,review=[]}, files) {
  const block = node("div","clarification-choices");
  const send = answers => sendMessage({task_id:task.id,answers});
  if (!review.length && missing.length===1 && missing[0].choices?.length) {
    const item=missing[0];
    return choiceButtons(item.choices,value=>send({[item.operation_id]:{[item.name]:value}}));
  }
  const fields = missing.map(item => {
    if (item.choices?.length) {
      const row=node("label","parameter-choice"), select=node("select");
      row.append(node("span","",item.question || item.name),select);
      select.add(label(new Option("",""),"native.choose"));
      for (const value of item.choices) select.add(new Option(String(value),JSON.stringify(value)));
      block.append(row);
      return [item, {read:()=>select.value ? JSON.parse(select.value) : undefined}];
    }
    const options = (item.inputs || []).flatMap(id => {
      const source = inputs[id];
      const title = files.get(id)?.label || source.name;
      return Object.entries(source.fields).map(([group,values])=>[title,group,values]);
    });
    const input = argument(state.chat,item.name,item.definition,undefined,
                           {...item,fields:options,single:missing.length===1,question:missing.length===1 ? null : item.question});
    block.append(input.row);
    return [item,input];
  });
  for (const [index, group] of review.entries()) {
    const box=node("fieldset","model-review");
    if (review.length > 1) box.append(node("legend","",`${index+1}. ${group.fields[0].tool}`));
    for (const item of group.fields) {
      const {name,definition,initial}=item;
      const row=node("label"), input=node("input");
      const numeric=[definition.type].flat().some(t=>t==="integer" || t==="number");
      if (numeric) {
        input.type="number";
        input.step=[definition.type].flat().includes("integer") ? "1" : "any";
      }
      input.value=initial ?? "";
      input.required=initial!=null;
      if (initial==null) input.placeholder=word("native.nativeDefault");
      row.title=definition.description || "";
      row.append(node("code","",name),input);
      box.append(row);
      fields.push([item,{read:()=>{
        if (!input.reportValidity()) return undefined;
        return input.value==="" ? null : numeric ? input.valueAsNumber : input.value;
      }}]);
    }
    block.append(box);
  }
  const submit = action(review.length ? "editor.confirmRun" : "editor.applyAndContinue", async () => {
    const answers = {};
    for (const [item,field] of fields) {
      const value = field.read();
      if (value === undefined && review.length) return report(word("editor.supplyRequestedParameter"));
      if (value !== undefined) (answers[item.operation_id] ??= {})[item.name] = value;
    }
    if (Object.keys(answers).length) await send(answers);
    else report(word("editor.supplyRequestedParameter"));
  },"");
  block.append(submit);
  return block;
}

async function editParameters(task) {
  const chat = state.chat;
  const record = await api(pathFor(chat)+"/tasks/"+task.id);
  const active = new Set(task.steps.map(s=>s.id));
  record.operations = record.operations.filter(op=>active.has(op.id));
  const tools = new Map();
  for (const {tool_id} of record.operations) {
    if (!tools.has(tool_id)) tools.set(tool_id, api("/api/tools/"+tool_id));
  }
  const definitions = await Promise.all(record.operations.map(op=>tools.get(op.tool_id)));
  if (chat !== state.chat) return;
  const steps = element("parameter-steps");
  steps.replaceChildren();
  report(null,"parameter-error");
  element("parameter-context").textContent = task.result_title || task.summary;
  const original = element("run-original");
  original.onclick = ()=>{
    const dialog = element("parameter-dialog");
    const {form,actions,back} = workspaceSubview(dialog,"web.rerun",original);
    form.append(label(node("p","message-text"),"editor.confirmRerun"));
    actions.append(action("editor.rerun",()=>{
      back();
      closeConversationDialog(dialog);
      return sendMessage({variant_of:task.id},word("editor.repeatResult",{number:resultNumber(chat,task.id)}));
    },"primary"));
    dialog.querySelector("header button").focus();
  };
  const source = parameterSources(chat,record);
  const readers = record.operations.map((op,i) => {
    const group = node("details");
    group.open = i===0;
    group.append(node("summary","",op.name));
    const required = node("div"), optional = fold("editor.advancedParameters");
    group.append(required,optional);
    steps.append(group);
    const initial = {...op.parameters};
    delete initial.out_dir;
    const read = fieldsFor(chat,definitions[i],initial,required,optional,source);
    const before = initial;
    return () => {
      const current = read();
      const set = Object.fromEntries(Object.entries(current).filter(([k,v])=>JSON.stringify(before[k])!==JSON.stringify(v)));
      // 只移除用户可以实际取消的字段。原生 **kwargs 和历史参数原样保留。
      const omit = Object.keys(before).filter(k=>Object.hasOwn(definitions[i].parameters,k) && !(k in current));
      return Object.keys(set).length || omit.length ? [op.id,{set,omit}] : null;
    };
  });
  element("parameter-form").onsubmit = async event => {
    event.preventDefault();
    try {
      const edits = Object.fromEntries(readers.map(fn => fn()).filter(Boolean));
      if (!Object.keys(edits).length) throw new Error(word("editor.noChanges"));
      await sendMessage({variant_of:task.id,edits},word("editor.changeResult",{number:resultNumber(chat,task.id)}));
      closeConversationDialog(element("parameter-dialog"));
    } catch (error) {report(error,"parameter-error");}
  };
  openConversationDialog(element("parameter-dialog"));
}
element("cancel-parameters").onclick = () => closeConversationDialog(element("parameter-dialog"));

const packageMenu = element("native-package"), functionMenu = element("native-function");
const catalogGroups = new Map(), installedFunctions = new Map();
let nativeRead, packageEpoch=0;

function populateNative() {
  catalogGroups.clear();
  for (const tool of state.tools) {
    const pkg = tool.group || tool.name.split(".")[0];
    const member = tool.group ? tool.name.split(".").at(-1) : tool.name.slice(pkg.length+1);
    if (!catalogGroups.has(pkg)) catalogGroups.set(pkg,new Map());
    catalogGroups.get(pkg).set(member,tool.id);
  }
  const packages = new Set([...Object.keys(state.packages),...catalogGroups.keys()]);
  const options = [...packages].map(pkg=>{
    const option = new Option(pkg,pkg);
    if (state.packages[pkg]) option.dataset.language = state.packages[pkg];
    return option;
  });
  packageMenu.replaceChildren(label(new Option("",""),"native.choose"), ...options);
  packageMenu.disabled = false;
}

// A name appears once. Keep the isolated adapter where the package exposes it.
function functionOptions(pkg, installed) {
  const catalog = catalogGroups.get(pkg);
  const names = new Set([...installed.keys(), ...(catalog?.keys() || [])]);
  return [...names].sort((a,b)=>a.localeCompare(b)).map(name=>{
    const tool = catalog?.get(name);
    const direct = tool && (!installed.has(name) || installed.get(name).limitation);
    const option = new Option(direct && state.packages[pkg] ? "Agent  "+name : name,name);
    if (direct) option.dataset.toolId = tool;
    return option;
  });
}

packageMenu.onchange = async () => {
  const pkg = packageMenu.value, epoch=++packageEpoch;
  functionMenu.replaceChildren(label(new Option("",""),"native.choose"));
  functionMenu.disabled = true;
  functionMenu.dispatchEvent(new Event("change"));
  if (!pkg) return;
  const desc = element("native-description");
  let installed = installedFunctions.get(pkg);
  if (state.packages[pkg] && !installed) {
    desc.replaceChildren(nativeMessage("span","native.readingInstalledFunctions"));
    try {
      const data = await api("/api/native/"+encodeURIComponent(pkg));
      installed = new Map(data.functions.map(f=>[f.name,f]));
      installedFunctions.set(pkg,installed);
    } catch(error) {
      if (epoch===packageEpoch) nativeError(error);
    }
    if (epoch!==packageEpoch) return;
    desc.replaceChildren();
  }
  const options = functionOptions(pkg,installed || new Map());
  functionMenu.append(...options);
  functionMenu.disabled = !options.length;
  if (!options.length) desc.append(nativeMessage("span","native.noFunctionsAvailable"));
};
functionMenu.onchange = async () => {
  const key = functionMenu.value, pkg = packageMenu.value;
  nativeRead = null;
  nativeView.fields = [];
  nativeError(null);
  const desc = element("native-description");
  const required = element("native-inputs"), optional = element("native-fields");
  for (const item of [desc,required,optional]) item.replaceChildren();
  element("native-parameters").hidden = element("native-input-heading").hidden = true;
  controls();
  if (!key) return;
  try {
    const toolId = functionMenu.selectedOptions[0].dataset.toolId;
    if (toolId) {
      const tool = await api("/api/tools/"+toolId);
      if (functionMenu.value !== key || packageMenu.value !== pkg) return;
      desc.textContent = tool.summary;
      const read = fieldsFor(state.native,tool,{},required,optional);
      nativeRead = () => ({tool_id:toolId, parameters:read()});
    } else {
      const metadata = installedFunctions.get(pkg).get(key);
      const docs = fold("native.documentation");
      docs.append(node("code","",metadata.signature||""),node("p","",metadata.description||""));
      if (metadata.summary && metadata.summary !== metadata.description) desc.append(node("p","",metadata.summary));
      desc.append(docs);
      if (metadata.limitation) {nativeError(metadata.limitation);return;}
      const refs = state.resources;
      nativeView.models = refs.filter(r=>r.role==="model" || r.type==="models" && ["pth","pt","zip"].includes(r.format))
        .map(r=>({...r,label:r.summary,package:r.model ? (r.model.startsWith("EpiAgent")?"epiagent":"epizoo"):pkg,
          kind:r.model==="SEAM"?"seam":r.format==="zip"?"sequence_predictor":"model"}));
      nativeView.genomes = refs.filter(r=>r.role==="genome").map(r=>({...r,label:r.summary,assembly:r.assembly||r.format}));
      nativeView.goReferences = refs.filter(r=>["ontology","go_annotations"].includes(r.role))
        .map(r=>({...r,label:r.summary,version:r.version||r.format,kind:r.role==="ontology"?"go_ontology":"go_annotation"}));
      for (const spec of metadata.parameters) nativeView.fields.push(nativeField(spec));
      bindSaveInputs(nativeView.fields);
      if (pkg==="epiagent" && key.startsWith("train.")) bindCheckpoint(key);
      nativeRead = () => ({native:installedCall()});
    }
    element("native-parameters").hidden = !optional.children.length;
    element("native-input-heading").hidden = !required.children.length;
    fadeIn(required,140);
    controls();
  } catch(error) {
    if (functionMenu.value === key && packageMenu.value === pkg) nativeError(error);
  }
};
element("native-form").onsubmit = async event => {
  event.preventDefault();
  if (element("native-run").disabled) return;
  try {
    await submitJob(state.native,nativeRead(),true);
    nativePane("outputs");
    element("native-outputs").scrollTop=0;
  } catch (error) {nativeError(error);}
};
