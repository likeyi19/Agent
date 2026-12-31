"""Read-only projections over existing conversations, tasks and objects."""
from collections import Counter
import csv
import json
from itertools import islice
from pathlib import Path

from storage import catalog, conversations, objects, operations, tasks
from .jobs import current_task, detached_worker, restore_progress


def is_upload(obj):
    """Only standalone files managed by this conversation can be discarded."""
    parts = Path(obj["path"]).parts if obj["path"] else ()
    return (not obj["task_id"] and obj["format"] != "directory" and
            len(parts) == 3 and parts[0] == "uploads" and ".." not in parts)


def filename(obj):
    return obj["name"] + ("." + obj["format"] if obj["format"] and obj["format"] != "directory" else "")


def missing_files(folder, task, registered):
    """只返回当前操作 completed 内尚未登记的文件。"""
    for step in task["steps"]:
        name = step["directory"]
        if step["status"] == "pending" or not name:
            continue
        path = (folder / name).resolve()
        if path.name != step["id"] or not path.is_relative_to(folder / "outputs" / task["id"]):
            continue
        completed = path / "completed"
        if completed.is_symlink():
            continue
        for item in completed.rglob("*"):
            if (item.relative_to(folder).as_posix() not in registered and item.suffix != ".part"
                    and not item.is_symlink() and item.is_file()):
                yield path.parent, item


def label_duplicates(db, files):
    """仅对同名文件补充来源。标签只用于显示，不改变文件名和引用。"""
    counts = Counter((f.get("task_id"), f["name"]) for f in files)
    duplicates = [f for f in files if counts[f.get("task_id"), f["name"]] > 1 and not (f.get("label") or f.get("title"))]
    if not duplicates:
        return
    names = {f["id"]: f["name"] for f in files}
    producers = list({f["producer"] for f in duplicates if f["producer"]})
    origins = dict(db.execute("""
        SELECT o.id, ref.value FROM operations o, json_tree(o.parameters) ref
        WHERE o.id IN (SELECT value FROM json_each(?)) AND ref.key='ref'
        GROUP BY o.id HAVING count(DISTINCT ref.value)=1
    """, (json.dumps(producers),)))
    for f in duplicates:
        source = names.get(origins.get(f["producer"]))
        if source:
            f["label"] = f"{f['name']} ({source})"


def sequence_links(db, cid, files):
    """只连接实际引用的归因表和 Tomtom 结果，跨任务沿用已有 UUID。"""
    tables = [f for f in files if f["sequence"]]
    if not tables or (len(tables) == 1 and tables[0]["sequence"] == "attribution"):
        return
    params = {r[0]: json.loads(r[1]) for r in db.execute("""
        SELECT o.id,o.parameters FROM operations o JOIN tasks t ON o.task_id=t.id
        WHERE t.conversation_id=?""", (cid,))}
    by_id = {f["id"]: f["producer"] for f in files}
    profiles = {}
    for f in tables:
        if f["sequence"] == "attribution" and f["producer"] in params:
            # interpret_regulatory_sequences 每次计算一个 target。
            p = params[f["producer"]]
            if "target" in p and "sequences" in p:
                key = (f["task_id"], json.dumps({k:v for k,v in p.items() if k!="target"}, sort_keys=True))
                f["series"] = profiles.setdefault(key, f["id"])
    if not any(f["sequence"] != "attribution" for f in tables):
        return

    from runtime.inputs import input_ids
    for table in tables:
        if table["sequence"] == "attribution":
            continue
        pending = [table["producer"]]
        seen = set()
        while pending:
            key = pending.pop()
            if key in seen or not key:
                continue
            seen.add(key)
            if key in by_id:
                pending.append(by_id[key])
            elif key in params:
                pending.extend(input_ids(params[key]))
        table["related"] = [f["id"] for f in files if (f["id"] in seen or f["producer"] in seen)
                            and (f["sequence"] == "attribution" or
                                 (f["format"] == "png" and f["name"].startswith("align_")))]


def result_tasks(entries, parents):
    """续接沿用原结果的位置和标题。只有已完成的旧步骤计入进度。"""
    by_id = {t["id"]: t for t in entries}
    results = {key: [] for key in by_id if key not in parents}
    continued = set(parents.values())
    for task in entries:
        if task["id"] in continued:
            continue
        ids = tasks.task_chain(parents, task["id"])
        stages = [by_id[key] for key in ids]
        results[ids[0]].append(dict(task, stage_ids=ids,
            result_title=next((s["result_title"] for s in stages if s.get("result_title")), None),
            messages=list(dict.fromkeys(mid for s in stages for mid in s["messages"])),
            steps=[op for s in stages for op in s["steps"]
                   if s is task or op["status"] == "completed"]))
    return [task for group in results.values() for task in group]


def view(db, chat, job, root):
    cid = chat["id"]
    entries = tasks.list_tasks(db, cid)
    by_id = {t["id"]: t for t in entries}
    for t in entries:
        t.update(steps=[], messages=[])
    for row in db.execute("""SELECT tm.* FROM task_messages tm JOIN tasks t ON t.id=tm.task_id
                             WHERE t.conversation_id=? ORDER BY tm.rowid""", (cid,)):
        by_id[row["task_id"]]["messages"].append(row["message_id"])
    titles, members, columns = {}, {}, {}
    for row in db.execute("""SELECT o.id,o.task_id,o.status,o.purpose,o.started_at,o.completed_at,o.error,
                             CASE WHEN json_type(o.parameters,'$.title')='text'
                                  THEN json_extract(o.parameters,'$.title') END figure_title,
                             json_extract(o.parameters,'$.self.key') column_name,
                             json_extract(tools.outputs,'$.return.members') members,
                             json_extract(o.parameters,'$.out_dir') directory,
                             o.tool_id,CASE WHEN tools.name='web.native.call' THEN t.summary ELSE tools.name END name FROM operations o JOIN tasks t ON t.id=o.task_id
                             JOIN tools ON tools.id=o.tool_id WHERE t.conversation_id=?
                             ORDER BY o.position,o.rowid""", (cid,)):
        step = dict(row)
        labels = step.pop("members")
        if labels:
            members[step["id"]] = json.loads(labels)
        column = step.pop("column_name")
        purpose = (step["purpose"] or "").strip()
        if purpose or isinstance(column, str):
            columns[step["id"]] = purpose or column
        title = step.pop("figure_title")
        if purpose or title:
            titles[step["id"]] = (title or "").strip() or purpose
        by_id[row["task_id"]]["steps"].append(step)
    folder = conversations.conversation_dir(root, chat).resolve()
    registered = set()
    files, collections = [], []
    legacy = {}
    for r in db.execute("""SELECT id,task_id,name,type,format,shared,path,
                                  json_extract(properties,'$.source[0]') producer,
                                  json_extract(properties,'$.display_name') caption,
                                  json_extract(properties,'$.source[1]') member,
                                  CASE WHEN format IN ('csv','tsv','parquet') AND type='table'
                                  AND EXISTS (SELECT 1 FROM json_each(properties,'$.columns') WHERE value='sequence_id')
                                  AND EXISTS (SELECT 1 FROM json_each(properties,'$.columns') WHERE value='target')
                                  THEN CASE WHEN EXISTS (SELECT 1 FROM json_each(properties,'$.columns') WHERE value='base')
                                  THEN 'attribution' WHEN EXISTS (SELECT 1 FROM json_each(properties,'$.columns') WHERE value='Target_ID')
                                  THEN 'matches' WHEN EXISTS (SELECT 1 FROM json_each(properties,'$.columns') WHERE value='query')
                                  THEN 'motif' END END sequence,
                                  CASE WHEN task_id IS NULL AND json_extract(properties,'$.kind') IS NOT NULL
                                  THEN properties END registration,
                                  CASE WHEN name='training_summary' AND format='json'
                                  THEN json_extract(properties,'$.source[0]') END training FROM objects
                                  WHERE conversation_id=? ORDER BY created_at,rowid""", (cid,)):
        registration = json.loads(r["registration"]) if r["registration"] else None
        if r["type"] == "collection":
            collections.append(dict(id=r["id"], name=r["name"], members=registration["members"]))
            continue
        if registration and registration.get("collection"):
            # 旧版成员上的登记只读投影，不迁移或覆盖历史数据。
            key = registration.get("collection_id") or (registration["library"], registration["collection"])
            legacy.setdefault(key, []).append((registration, r["id"]))
        if r["task_id"] and r["path"]:
            registered.add(r["path"])
        files.append(dict(id=r["id"], task_id=r["task_id"], name=filename(r), type=r["type"],
                  uploaded=is_upload(r), producer=r["producer"], format=r["format"], sequence=r["sequence"], registration=registration, shared=r["shared"], training=r["training"], file=r["path"] is not None and r["format"] != "directory"))

        if r["task_id"] and files[-1]["file"]:
            try:
                files[-1]["size_bytes"] = (folder / r["path"]).stat().st_size
            except OSError:
                pass
        if r["caption"]:
            files[-1]["label"] = r["caption"]
        elif r["producer"] in columns and r["format"] in ("csv", "tsv", "parquet"):
            files[-1]["label"] = columns[r["producer"]]
        if r["producer"] in members and r["member"] in members[r["producer"]]:
            files[-1]["preview_name"] = members[r["producer"]][r["member"]]
        if r["type"] == "figure" and r["producer"] in titles:
            files[-1]["title"] = titles[r["producer"]]
    for group in legacy.values():
        group.sort(key=lambda item: item[0].get("position", 0))
        first = group[0][0]
        collections.append(dict(id=first.get("collection_id"), name=first["collection"],
                                members=[key for _, key in group]))
    label_duplicates(db, files)
    sequence_links(db, cid, files)
    prompts = {}
    if not (job and job.running):
        for task in entries:
            if task["status"] in ("failed", "canceled", "running"):
                task["recoverable"] = task["status"] == "running" or any(missing_files(folder, task, registered))
            if task["status"] == "pending" and any(s["status"] == "pending" for s in task["steps"]):
                from agent.interaction import missing_parameters, parameter_form
                plan = operations.list_operations(db, task["id"], status="pending")
                definitions = catalog.load_tools(db, [op["tool_id"] for op in plan])
                missing = missing_parameters(plan, definitions, review=True)
                if missing:
                    prompts[task["id"]] = parameter_form(
                        plan, missing, lambda ids: objects.load_objects(db, cid, ids),
                    )
    messages = conversations.read_messages(db, cid)
    live = bool(job and job.running)
    last = next((m for m in reversed(messages) if m["role"]=="user"),None)
    if last and last.get("request"):
        restore_progress(db, cid, last["request"])
    for m in messages:
        req = m.get("request")
        if not req or req["state"] != "running":
            continue
        if m is last and (live or detached_worker(root,chat)):
            live = True
        else:
            req["state"] = "interrupted"
    if last and last is messages[-1] and not last.get("request") and not live and not any(
            last["id"] in t["messages"] for t in entries):
        last["request"] = {"state":"interrupted"}
    if chat.get("workspace") != "native":
        entries = result_tasks(entries, tasks.continuations(db, cid))
    return dict(**chat, tasks=entries, messages=messages,
                objects=files, collections=collections, prompts=prompts, running=live,
                error=job.error if job and not job.message_id else None)


def running(db, chat, job, root, cursor=0, operation=None):
    if not job or not job.running:
        if not job and detached_worker(root,chat):
            return {"running":True,"steps":[],"canceling":True}
        return {"running": False}
    tid = current_task(db, chat["id"], job.after)
    steps = [dict(s) for s in db.execute("""SELECT o.id,o.status,o.purpose,o.started_at,o.completed_at,
        CASE WHEN t.name='web.native.call' THEN json_extract(o.parameters,'$.request.package')||'.'||json_extract(o.parameters,'$.request.function') ELSE t.name END name,json_extract(o.parameters,'$.out_dir') AS directory FROM operations o
        JOIN tools t ON t.id=o.tool_id WHERE o.task_id=? ORDER BY o.position,o.rowid""", (tid,))]
    if tid and getattr(job, "progress_task", None) != tid:
        ids = tasks.task_chain(tasks.continuations(db, chat["id"]), tid)
        job.previous_steps = [dict(s) for key in ids[:-1] for s in db.execute("""
            SELECT o.id,o.status,o.purpose,o.started_at,o.completed_at,t.name FROM operations o
            JOIN tools t ON t.id=o.tool_id WHERE o.task_id=? AND o.status='completed'
            ORDER BY o.position,o.rowid""", (key,))]
        job.progress_task = tid
    data = dict(running=True, id=job.id, task_id=tid, steps=getattr(job,"previous_steps",[]) + steps,
                canceling=job.cancelled)
    active = next((s for s in steps if s["status"] == "running"), None)
    op_id, fraction = getattr(job, "progress", (None, None))
    if active and op_id == active["id"]:
        active["progress"] = fraction
    if active and active["directory"]:
        path = conversations.conversation_dir(root, chat) / active["directory"]
        if (path / "completed/training_summary.json").is_file():
            from science.models.history import read_training, training_finished
            data["training"] = read_training(path, cursor if operation == active["id"] else 0)
            summary = data["training"]["summary"]
            if summary.get("requested_iterations"):
                active["progress"] = summary["executed_iterations"] / summary["requested_iterations"]
            from .downloads import checkpoints
            data["checkpoints"] = checkpoints(path)
            data["finishing"] = (
                training_finished(data["training"]["summary"]) or (path / "finish.request").exists()
            )
        if (path / "annotation_progress.json").is_file():
            from science.annotation import read_annotation_progress
            data["annotation"] = read_annotation_progress(path)
    return data


def table_page(path, offset, size=100):
    if path.suffix.lower() == ".parquet":
        import polars as pl
        page = pl.scan_parquet(path).slice(offset, size+1).collect()
        return dict(header=page.columns, rows=[[str(x) for x in row] for row in page.head(size).rows()],
                    more=page.height>size)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t" if path.suffix.lower()==".tsv" else ",")
        header = next(rows, [])
        page = list(islice(rows, offset, offset + size + 1))
        return dict(header=header, rows=page[:size], more=len(page)>size)


def record(db, cid, tid):
    task = tasks.get_task(db, cid, tid)
    if task is None:
        raise LookupError(tid)
    ids = tasks.task_chain(tasks.continuations(db, cid), tid)
    plan = [op for key in ids for op in operations.list_operations(db, key)]
    tools = catalog.load_tools(db, [s["tool_id"] for s in plan], expand=False)
    for op in plan:
        op["name"] = tools[op["tool_id"]]["name"]
        if op["name"] == "web.native.call":
            op["name"] = task["summary"]
    from runtime.inputs import input_ids
    files = objects.list_objects(db, cid)
    outputs = [o for o in files if o["task_id"] in ids]
    refs = {i for op in plan for i in input_ids(op["parameters"])}
    inputs = [o for o in files if o["id"] in refs]
    resources = list(catalog.load_resources(db, refs).values())
    if len(ids)>1:
        stages = {t["id"]:t for t in tasks.list_tasks(db, cid) if t["id"] in ids}
        task["stage_ids"] = ids
        task["result_title"] = next((stages[k]["result_title"] for k in ids if stages[k]["result_title"]),None)
    result = dict(task=task, operations=plan, inputs=inputs, resources=resources, outputs=outputs)
    attempts = [dict(row) for row in db.execute("""
        SELECT id AS message_id, json_extract(request,'$.state') AS state,
               json_array_length(request,'$.ids') - 1 AS retries,
               json_extract(request,'$.failures') AS failures
        FROM messages WHERE conversation_id=? AND request IS NOT NULL
        AND json_extract(request,'$.target') IN (SELECT value FROM json_each(?))
        AND (json_array_length(request,'$.ids') > 1 OR json_extract(request,'$.failures') IS NOT NULL)
        ORDER BY rowid""", (cid, json.dumps(ids)))]
    for item in attempts:
        item["failures"] = json.loads(item["failures"] or "[]")
    if attempts:
        result["requests"] = attempts
    return result


def register_input(db, cid, path, stored_path, meta):
    """Uploads and local references use identical format and registration metadata."""
    from science.formats import file_info
    props = {k: v for k, v in meta.items()
             if k in ("kind","library","layout","lane","chunk","role","compression","taxon_id","upload_order")}
    roles = {"fasta":"genome", "go_ontology":"ontology", "go_annotation":"go_annotations",
             "gene_annotation":"gene_annotation", "go_gene_mapping":"gene_info", "chain":"liftover_chain"}
    if meta.get("kind") in roles:
        props["role"] = roles[meta["kind"]]
    if path.is_dir():
        kind, fmt = "path", "directory"
    else:
        _, kind, fmt = file_info(path)
    name = path.name[:-len(fmt)-1] if fmt and fmt != "directory" else path.name
    obj = objects.create_object(db, cid, name, type=kind, format=fmt, path=stored_path, properties=props)
    return dict(id=obj["id"], task_id=None, name=path.name, type=kind, format=fmt,
                registration=props, uploaded=is_upload(obj), file=fmt != "directory")
