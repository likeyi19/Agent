"""Shared Web transport. No second store of scientific state."""
import json
import os
import shutil
from typing import Annotated
from contextlib import ExitStack, asynccontextmanager, contextmanager
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from catalog import tools as tool_index
from runtime.functions import standalone
from storage import catalog, conversations, objects, tasks
from storage.config import DEFAULT_MODEL, OPENAI_MODELS, model_options
from storage.database import connect, initialize, new_id
from . import access, native, views
from .jobs import Job, reserve, detached_worker

STATIC = Path(__file__).with_name("static")


def profiles(config):
    """Only public choices go to the browser. Configured lists may limit the menu."""
    default = config.get("model") or DEFAULT_MODEL
    choices = config.get("web_models")
    if choices is None:
        choices = [{"model": name} for name in OPENAI_MODELS]
        if default not in OPENAI_MODELS:
            choices.insert(0, {"model": default})
    result = []
    for item in choices:
        provider, model = item.get("provider", "openai"), item["model"]
        primary = provider == "openai" and model == default
        builtin = OPENAI_MODELS.get(model) if provider == "openai" else None
        label, effort, levels = builtin or (model, None, ())
        if primary:
            effort = config.get("reasoning_effort") or effort
        effort = item.get("effort", effort)
        efforts = list(item.get("efforts", levels or ([effort] if effort else [])))
        if builtin and any(value not in levels for value in efforts):
            raise ValueError(f"Unsupported reasoning effort for {model}")
        result.append(dict(profile_id=model if provider=="openai" else provider+"/"+model,
                           provider_id=provider, model_id=model, display_label=item.get("label", label),
                           is_default=primary, reasoning_efforts=efforts,
                           default_reasoning_effort=effort if effort in efforts else next(iter(efforts),None)))
    if result and not any(row["is_default"] for row in result):
        result[0]["is_default"] = True
    return result


def create_app(config):
    root = Path(config["data_root"]).resolve()
    initialize(root)
    os.environ.setdefault("AGENT_RUNTIME_DIR", str(root / "runtimes"))
    models = profiles(config)
    jobs = {}

    @asynccontextmanager
    async def lifespan(app):
        yield
        for job in jobs.values():
            if job.running:
                job.cancel()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
    hosts = config.get("allowed_hosts", [])
    if not isinstance(hosts, list) or any(
        not isinstance(h, str) or not h or any(c in h for c in "*/: ") for h in hosts
    ):
        raise ValueError("allowed_hosts must be a list of hostnames without schemes, ports or wildcards")
    app.add_middleware(TrustedHostMiddleware, www_redirect=False,
                       allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver", *hosts])
    app.mount("/static", StaticFiles(directory=STATIC))

    @app.middleware("http")
    async def origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method != "GET" and origin and urlsplit(origin).netloc != request.headers["host"]:
            return JSONResponse({"detail": "Origin mismatch"}, 403)
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "private, no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        return response

    current, confirmed_account = access.configure(app, root, config)
    User = Annotated[dict, Depends(current)]
    api = APIRouter(dependencies=[Depends(current)])
    local = config.get("mode", "local") == "local"

    def conversation(cid: str, user: User):
        with connect(root) as db:
            chat = conversations.get_conversation(db, user["id"], cid)
        if chat is None:
            raise HTTPException(404, "Conversation not found")
        return chat

    Chat = Annotated[dict, Depends(conversation)]

    def get_file(chat, oid):
        cid = chat["id"]
        with connect(root) as db:
            obj = objects.load_objects(db, cid, oid).get(oid)
        if not obj:
            raise HTTPException(404, "Object not found")
        if not obj["path"]:
            return obj, None
        folder = conversations.conversation_dir(root, chat)
        path = (folder / obj["path"]).resolve()
        external = local and obj["task_id"] is None and Path(obj["path"]).is_absolute()
        if not (external or path.is_relative_to(folder)) or not path.is_file():
            raise HTTPException(404, "File not found")
        return obj, path

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    @api.get("/api/config")
    def settings():
        with connect(root) as db:
            resources = [dict(row) for row in db.execute("""
                SELECT id,type,format,summary,json_extract(properties,'$.role') AS role,
                       json_extract(properties,'$.model') AS model,
                       json_extract(properties,'$.organisms[0].assembly') AS assembly,
                       json_extract(properties,'$.version') AS version FROM resources""")]
            tools = []
            for tool in catalog.list_tools(db):
                name = tool["name"]
                entry = tool_index().get(name, {})
                if standalone(name) and (tool["summary"] or "id" in entry):
                    tools.append(tool | {"group": entry.get("group")})
            return dict(models=models, resources=resources, tools=tools, packages=native.PACKAGES)

    @api.get("/api/native/{package}")
    def installed(package: str):
        if package not in native.PACKAGES:
            raise HTTPException(404)
        try:
            return native.discover(package)
        except (RuntimeError, OSError) as error:
            raise HTTPException(503, str(error)) from error

    @api.get("/api/tools/{key}")
    def tool(key: str):
        with connect(root) as db:
            try:
                item = catalog.load_tools(db, key).get(key)
            except (ImportError, AttributeError, ValueError, TypeError, RuntimeError, OSError) as error:
                raise HTTPException(503, str(error)) from error
            if not item:
                raise HTTPException(404)
            return item

    @api.post("/api/chats")
    def create(body: dict, user: User):
        workspace = body.get("workspace", "research")
        if workspace not in ("native", "research"):
            raise HTTPException(400)
        with connect(root) as db:
            return conversations.create_conversation(db, root, user["id"], body.get("title", ""), workspace)

    @api.get("/api/chats")
    def history(user: User):
        with connect(root) as db:
            return conversations.list_conversations(db, user["id"])

    @api.post("/api/chats/{cid}/rename")
    def rename(chat: Chat, body: dict):
        title = str(body.get("title") or "").strip()
        if not title:
            raise HTTPException(400)
        with connect(root) as db:
            return conversations.rename_conversation(db, chat["user_id"], chat["id"], title)

    @contextmanager
    def idle_chat(chat, *, missing_ok=False):
        from .worker import exclusive
        cid = chat["id"]
        folder = conversations.conversation_dir(root, chat)
        if cid in jobs and jobs[cid].running:
            raise HTTPException(409, "busy")
        try:
            if missing_ok and not folder.exists():
                yield folder
            else:
                with exclusive(folder):
                    yield folder
        except BlockingIOError as error:
            raise HTTPException(409, "busy") from error

    def delete_chats(user_id, ids):
        # Resolve ownership and acquire every lock before removing the first conversation.
        with ExitStack() as locks, connect(root) as db:
            db.execute("BEGIN IMMEDIATE")
            folders = {}
            for cid in sorted(set(ids)):
                chat = conversations.get_conversation(db,user_id,cid)
                if not chat:
                    raise HTTPException(404,"Conversation not found")
                folder = locks.enter_context(idle_chat(chat,missing_ok=True))
                if folder.is_symlink():
                    raise HTTPException(409,"cleanup")
                folders[cid] = folder
            for cid in folders:
                conversations.delete_conversation(db,user_id,cid)
            for folder in folders.values():
                if folder.exists():
                    shutil.rmtree(folder)
        for cid in folders:
            jobs.pop(cid,None)
        return {}

    @api.post("/api/chats/delete")
    async def delete_selected(user: User, body: dict):
        ids = body.get("ids")
        if not isinstance(ids,list) or not ids or not all(isinstance(k,str) for k in ids):
            raise HTTPException(400)
        return delete_chats(user["id"],ids)

    @api.post("/api/chats/{cid}/delete")
    async def delete(chat: Chat):
        return delete_chats(chat["user_id"],[chat["id"]])

    if not local:
        @api.post("/api/account/delete")
        async def delete_account(request: Request, response: Response, user=Depends(confirmed_account)):
            uid = user["id"]
            folder = root / "workspaces" / uid
            if not uid or Path(uid).name != uid or uid == ".." or folder.is_symlink():
                raise HTTPException(409, "cleanup")
            try:
                with ExitStack() as locks, connect(root) as db:
                    access.consume_session(db, request, uid)
                    chats = conversations.list_conversations(db, uid)
                    for chat in chats:
                        locks.enter_context(idle_chat(chat, missing_ok=True))
                    for chat in chats:
                        conversations.delete_conversation(db, uid, chat["id"])
                    db.execute("DELETE FROM users WHERE id=?", (uid,))
                    if folder.exists():
                        shutil.rmtree(folder)
            except OSError as error:
                raise HTTPException(500, "cleanup") from error
            for chat in chats:
                jobs.pop(chat["id"], None)
            response.delete_cookie(access.COOKIE)
            return {}

    @api.get("/api/chats/{cid}")
    def read(chat: Chat):
        cid = chat["id"]
        with connect(root) as db:
            return views.view(db, chat, jobs.get(cid), root)

    @api.get("/api/chats/{cid}/tasks/{tid}")
    def details(chat: Chat, tid: str, download: bool = False):
        cid = chat["id"]
        with connect(root) as db:
            if not tasks.get_task(db, cid, tid):
                raise HTTPException(404)
            data = views.record(db, cid, tid)
            if download:
                return JSONResponse(data, headers={"Content-Disposition": 'attachment; filename="evidence-report.json"'})
            return data

    @api.post("/api/chats/{cid}/tasks/{tid}/rename")
    def rename_result(chat: Chat, tid: str, body: dict):
        title = str(body.get("title") or "").strip()
        if not title:
            raise HTTPException(400)
        cid = chat["id"]
        with connect(root) as db:
            first = tasks.task_chain(tasks.continuations(db, cid), tid)[0]
            if not db.execute("UPDATE tasks SET result_title=? WHERE id=? AND conversation_id=?",
                              (title, first, cid)).rowcount:
                raise HTTPException(404)
            named = conversations.name_from_result(db, cid, title)
        return {"title": title, "named_conversation": named}

    @api.get("/api/chats/{cid}/tasks/{tid}/archive")
    def archive(chat: Chat, tid: str, primary: str | None = None):
        cid = chat["id"]
        from .downloads import archive
        with connect(root) as db:
            ids = tasks.task_chain(tasks.continuations(db, cid), tid)
            rows = [obj for key in ids for obj in objects.list_objects(db, cid, task_id=key)]
            if primary is not None:
                selected = {row[0] for row in db.execute("""
                    SELECT a.object_id FROM message_presentation p
                    JOIN message_attachments a USING (message_id, position)
                    JOIN task_messages tm USING (message_id)
                    WHERE p.kind='downloads' AND p.message_id=?
                      AND tm.task_id IN (SELECT value FROM json_each(?))
                """, (primary, json.dumps(ids)))}
                rows = [obj for obj in rows if obj["id"] in selected]
            if not rows:
                raise HTTPException(404)
            values = objects.load_objects(db, cid, [o["id"] for o in rows if not o["path"]])
        suffix = "-main" if primary is not None else ""
        return StreamingResponse(archive(conversations.conversation_dir(root, chat),
                                         [values.get(o["id"], o) for o in rows]),
                                 media_type="application/zip",
                                 headers={"Content-Disposition": f'attachment; filename="Agent-{tid}{suffix}.zip"'})

    @api.post("/api/chats/{cid}/recover")
    def recover(chat: Chat, body: dict):
        cid = chat["id"]
        from runtime.output import save_outputs
        from storage.database import now
        from storage.operations import list_operations, update_operation
        tid = body["task_id"]
        with connect(root) as db:
            folder = conversations.conversation_dir(root, chat).resolve()
            task = tasks.get_task(db, cid, tid)
            if not task or task["status"] not in ("running", "failed", "canceled") or (cid in jobs and jobs[cid].running):
                raise HTTPException(409)
            from .worker import exclusive
            try:
                with exclusive(folder):
                    task["steps"] = list_operations(db, tid)
                    for op in task["steps"]:
                        op["directory"] = op["parameters"].get("out_dir")
                        if op["status"] == "running":
                            update_operation(db, tid, op["id"], status="failed", completed_at=now(), error="Interrupted")
                    registered = {row[0] for row in db.execute("SELECT path FROM objects WHERE task_id=?", (tid,))}
                    batches = {}
                    for directory, path in views.missing_files(folder, task, registered):
                        batches.setdefault(directory, []).append(path)
                    for directory, paths in batches.items():
                        save_outputs(db, folder, directory, cid, tid, [], {}, {}, {}, {}, output_files=paths)
                    if task["status"] == "running":
                        tasks.update_task(db, cid, tid, "failed")
                    db.commit()
            except BlockingIOError as exc:
                raise HTTPException(409, "Conversation busy") from exc
        return {}

    @api.post("/api/chats/{cid}/upload")
    async def upload(chat: Chat, request: Request, name: str, metadata: str = "{}"):
        cid = chat["id"]
        folder = conversations.conversation_dir(root, chat)
        meta = json.loads(metadata)
        filename = Path(name).name
        if not filename or filename == "..":
            raise HTTPException(400)
        if "group" in meta:
            relative = Path(meta["relative"])
            group = str(UUID(meta["group"]))
            if (relative.is_absolute() or ".." in relative.parts or len(relative.parts) < 2
                    or relative.name != filename):
                raise HTTPException(400)
            path = folder / "uploads" / group / relative
        else:
            path = folder / "uploads" / new_id() / filename
        # Concurrent transfers share a lock. Deletion and workers require exclusive access.
        from .worker import conversation_lock
        try:
            with conversation_lock(folder, shared=True):
                path.parent.mkdir(parents=True, exist_ok=True)
                stream = path.open("xb")
                try:
                    with stream:
                        async for chunk in request.stream():
                            stream.write(chunk)
                    with connect(root) as db:
                        return views.register_input(db, cid, path, path.relative_to(folder), meta)
                except BaseException:
                    path.unlink(missing_ok=True)
                    if "group" not in meta:
                        path.parent.rmdir()
                    raise
        except BlockingIOError as error:
            raise HTTPException(409, "busy") from error
        except FileNotFoundError as error:
            raise HTTPException(404, "Conversation not found") from error

    @api.post("/api/chats/{cid}/objects/{oid}/delete")
    async def discard_upload(chat: Chat, oid: str):
        cid = chat["id"]
        with idle_chat(chat) as folder, connect(root) as db:
            db.execute("BEGIN IMMEDIATE")
            obj = db.execute("SELECT task_id,format,path,shared,properties FROM objects "
                             "WHERE conversation_id=? AND id=?", (cid, oid)).fetchone()
            if not obj:
                raise HTTPException(404, "Object not found")
            if not views.is_upload(obj):
                raise HTTPException(409, "inUse")
            path = folder / obj["path"]
            if path.resolve() != path:
                raise HTTPException(409, "inUse")
            used = db.execute("""
                SELECT EXISTS(SELECT 1 FROM message_attachments WHERE object_id=:id)
                    OR EXISTS(SELECT 1 FROM resources WHERE object_id=:id)
                    OR EXISTS(SELECT 1 FROM operations o JOIN tasks t ON o.task_id=t.id
                              WHERE t.conversation_id=:cid AND instr(o.parameters,:id))
                    OR EXISTS(SELECT 1 FROM objects WHERE conversation_id=:cid AND id!=:id
                              AND (path=:path OR (type='collection' AND instr(properties,:id))))
                """, dict(id=oid, cid=cid, path=obj["path"])).fetchone()[0]
            if used or obj["shared"] or json.loads(obj["properties"]).get("collection"):
                raise HTTPException(409, "inUse")
            objects.remove_object(db, cid, oid)
            path.unlink(missing_ok=True)
            if path.parent.is_dir() and not any(path.parent.iterdir()):
                path.parent.rmdir()
        return {}

    @api.post("/api/chats/{cid}/fastq")
    def fastq(chat: Chat, body: dict):
        cid = chat["id"]
        with connect(root) as db:
            db.execute("BEGIN IMMEDIATE")
            files = objects.load_objects(db, cid, body["ids"])
            groups = {}
            library = layout = None
            for key in body["ids"]:
                props = files.get(key, {}).get("properties", {})
                if props.get("kind") != "fastq" or not props.get("library"):
                    raise HTTPException(400, "FASTQ library")
                if library and (library, layout) != (props["library"], props["layout"]):
                    raise HTTPException(400, "Select one library and read layout")
                library, layout = props["library"], props["layout"]
                roles = groups.setdefault((props.get("lane"), props.get("chunk")), set())
                if props["role"] in roles:
                    raise HTTPException(400, "Duplicate read role: " + props["role"])
                roles.add(props["role"])
            required = {"R1","R2","R3" if layout == "tenx-atac-r1-r2-r3.v1" else "I2"}
            if not groups or any(roles - {"I1"} != required for roles in groups.values()):
                raise HTTPException(400, "Each lane/chunk: " + " + ".join(sorted(required)))
            # 每个文库只保存有序成员引用，文件可参加多个文库。
            group = objects.create_object(
                db, cid, body["label"] or library, type="collection", format="fastq",
                properties=dict(kind="fastq_collection", library=library, layout=layout, members=body["ids"]),
            )
            return dict(id=group["id"], name=group["name"], members=body["ids"])

    @api.post("/api/chats/{cid}/folder")
    def folder_input(chat: Chat, body: dict):
        cid = chat["id"]
        with connect(root) as db:
            member = objects.load_objects(db, cid, body["member"]).get(body["member"])
            parts = Path(member["path"]).parts if member and member["path"] else ()
            if len(parts) < 4 or parts[0] != "uploads":
                raise HTTPException(400)
            record = objects.create_object(db, cid, parts[2], type="path", format="directory",
                                           path=Path(*parts[:3]))
            return dict(id=record["id"],task_id=None,name=parts[2],format="directory",type="path",file=False)

    @api.get("/api/chats/{cid}/objects/{oid}")
    def file(chat: Chat, oid: str, preview: bool = False, offset: int = 0):
        obj, path = get_file(chat, oid)
        if path is None:
            return JSONResponse(obj["content"], headers={} if preview else {
                "Content-Disposition": 'attachment; filename="value.json"'})
        fmt = obj["format"]
        if preview and fmt == "json":
            return FileResponse(path, media_type="application/json")
        if preview and fmt in ("csv", "tsv", "parquet"):
            return views.table_page(path, max(0, offset))
        inline = preview and obj["type"] == "figure" and fmt in ("png", "jpeg", "jpg", "webp", "pdf", "svg", "html")
        headers = {}
        if inline and fmt in ("html", "svg"):
            headers["Content-Security-Policy"] = ("sandbox allow-scripts; default-src 'none'; "
                "script-src 'unsafe-inline' 'unsafe-eval' blob:; style-src 'unsafe-inline'; img-src data: blob:; worker-src blob:")
        return FileResponse(path, filename=views.filename(obj), headers=headers,
                            content_disposition_type="inline" if inline else "attachment")

    @api.get("/api/chats/{cid}/objects/{oid}/sequence")
    def sequence(chat: Chat, oid: str, dna: str | None = None, target: str | None = None):
        import polars as pl
        obj, path = get_file(chat, oid)
        if not path or not {"sequence_id","target"}.issubset(obj["properties"].get("columns", [])):
            raise HTTPException(404)
        table = (pl.scan_parquet(path) if obj["format"] == "parquet" else
                 pl.scan_csv(path, separator="\t" if obj["format"] == "tsv" else ",", infer_schema=False))
        table = table.with_columns(pl.col("sequence_id", "target").cast(pl.String))
        if dna is None:
            return table.select("sequence_id", "target").unique(maintain_order=True).collect().rows()
        table = table.filter(pl.col("sequence_id") == dna)
        if target is not None:
            table = table.filter(pl.col("target") == target)
        return table.collect().to_dicts()

    @api.post("/api/chats/{cid}/objects/{oid}/share")
    def share(chat: Chat, oid: str, body: dict):
        cid = chat["id"]
        if not local:
            raise HTTPException(403)
        obj, path = get_file(chat, oid)
        if not path:
            raise HTTPException(400)
        with connect(root) as db:
            existing = db.execute("SELECT id FROM resources WHERE object_id=?", (oid,)).fetchone()
            if existing:
                return catalog.load_resources(db, existing[0])[existing[0]]
            if body.get("share") is not True:
                objects.update_object(db, cid, oid, shared=False)
                return {}
            key = new_id()
            target = root / "resources" / "shared" / key / path.name
            target.parent.mkdir(parents=True)
            resource = dict(id=key, type=body["type"], format=obj["format"] or "file",
                            summary=body["summary"], properties=obj["properties"], source={},
                            object_id=oid, path=str(target.relative_to(root / "resources")))
            try:
                if Path(obj["path"]).is_absolute():
                    shutil.copyfile(path, target)
                else:
                    os.link(path, target)
                catalog.insert_resources(db, [resource])
                objects.update_object(db, cid, oid, shared=True)
                db.commit()
            except BaseException:
                target.unlink(missing_ok=True)
                target.parent.rmdir()
                raise
            return resource

    @api.post("/api/chats/{cid}/run", status_code=202)
    async def submit(chat: Chat, body: dict):
        cid = chat["id"]
        if not conversations.conversation_dir(root, chat).is_dir():
            raise HTTPException(404, "Conversation not found")
        previous = jobs.get(cid)
        if previous and previous.id == body["request_id"]:
            return {"id": previous.id}
        if previous and previous.running:
            raise HTTPException(409, "Conversation busy")
        model = {}
        api_key = None
        if "tool_id" not in body and "native" not in body:
            choice = next((m for m in models if m["profile_id"] == body.get("profile_id")), None)
            if not choice:
                raise HTTPException(400, "Model unavailable")
            effort = body.get("reasoning_effort", choice["default_reasoning_effort"])
            if effort is not None and effort not in choice["reasoning_efforts"]:
                raise HTTPException(400, "Reasoning effort unavailable")
            model = model_options(choice["model_id"], effort)
            provider = choice["provider_id"]
            if provider == "openai":
                api_key = config.get("openai_api_key") or None
            else:
                endpoint = config.get("web_providers", {}).get(provider)
                if not endpoint:
                    raise HTTPException(400, "Configure web_providers." + provider)
                api_key = endpoint.get("api_key") or os.environ.get(endpoint.get("key_env") or "")
                if not api_key:
                    raise HTTPException(400, "Missing API key for " + provider)
                model["_provider"] = endpoint["base_url"]
            if detached_worker(root,chat):
                raise HTTPException(409, "busy")
            with connect(root) as db:
                db.execute("BEGIN IMMEDIATE")
                submission = reserve(db,cid,body,effort)
                if submission is None:
                    return {"id": body["request_id"]}
            body = submission
        jobs[cid] = Job(root, chat, body, model, api_key=api_key)
        return {"id": body["request_id"]}

    @api.get("/api/chats/{cid}/status")
    def status(chat: Chat, operation: str = "", cursor: int = 0):
        cid = chat["id"]
        with connect(root) as db:
            return views.running(db, chat, jobs.get(cid), root, cursor, operation)

    @api.post("/api/chats/{cid}/cancel")
    def cancel(chat: Chat, body: dict):
        cid = chat["id"]
        job = jobs.get(cid)
        if job and job.id == body.get("id"):
            job.cancel()
        return {}

    def training_dir(chat, op_id):
        cid = chat["id"]
        with connect(root) as db:
            row = db.execute("""SELECT json_extract(o.parameters,'$.out_dir') FROM operations o
                              JOIN tasks t ON t.id=o.task_id WHERE o.id=? AND t.conversation_id=?""",
                             (op_id, cid)).fetchone()
        folder = conversations.conversation_dir(root, chat)
        if not row or not row[0] or not (folder / row[0]).resolve().is_relative_to(folder):
            raise HTTPException(404)
        return (folder / row[0]).resolve()

    @api.get("/api/chats/{cid}/training/{op_id}")
    def training(chat: Chat, op_id: str):
        from science.models.history import read_training
        return read_training(training_dir(chat, op_id))

    @api.get("/api/chats/{cid}/training/{op_id}/{name}")
    def checkpoint(chat: Chat, op_id: str, name: str):
        from .downloads import checkpoints
        directory = training_dir(chat, op_id)
        if not any(name in group["files"] for group in checkpoints(directory)):
            raise HTTPException(404)
        return FileResponse(directory / "completed" / name, filename=name)

    @api.post("/api/chats/{cid}/finish")
    def finish(chat: Chat, body: dict):
        cid = chat["id"]
        from science.models.history import request_finish
        with connect(root) as db:
            op = db.execute("""SELECT json_extract(o.parameters,'$.out_dir') FROM operations o
                              JOIN tasks t ON t.id=o.task_id WHERE o.id=? AND o.status='running'
                              AND t.conversation_id=?""", (body["operation"], cid)).fetchone()
            if not op or not op[0]:
                raise HTTPException(409)
            folder = conversations.conversation_dir(root, chat)
            path = (folder / op[0]).resolve()
            if not path.is_relative_to(folder) or not (path/"completed/training_summary.json").exists():
                raise HTTPException(409)
            request_finish(path)
        return {}

    @api.post("/api/chats/{cid}/withdraw")
    def withdraw(chat: Chat, body: dict):
        cid = chat["id"]
        with connect(root) as db:
            tid = body["task_id"]
            task = tasks.get_task(db, cid, tid)
            if not task or task["status"] != "pending" or (cid in jobs and jobs[cid].running):
                raise HTTPException(409)
            if not db.execute("DELETE FROM operations WHERE task_id=? AND status='pending'", (tid,)).rowcount:
                raise HTTPException(409, "No pending operations")
            if db.execute("SELECT 1 FROM operations WHERE task_id=?", (tid,)).fetchone():
                tasks.update_task(db, cid, tid, "canceled")
            elif not objects.list_objects(db, cid, task_id=tid):
                messages = [m["id"] for m in conversations.read_messages(db, cid, task_id=tid)]
                tasks.remove_task(db, cid, tid)
                db.executemany("""DELETE FROM messages WHERE id=? AND NOT EXISTS
                               (SELECT 1 FROM task_messages WHERE message_id=messages.id)""", [(m,) for m in messages])
        return {}

    if local:
        from .local_files import mount
        mount(api, root, Chat, get_file)
    app.include_router(api)
    return app
