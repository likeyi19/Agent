"""Local, single-user Web transport. No second store of scientific state."""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from catalog import tools as tool_index
from runtime.functions import standalone
from storage import catalog, conversations, objects, tasks, users
from storage.database import connect, initialize, new_id
from . import native, views
from .jobs import Job

STATIC = Path(__file__).with_name("static")


def profiles(config):
    default = config.get("model")
    choices = config.get("web_models")
    if choices is None:
        choices = [
            {"model": key, "label": label, "effort": effort, "efforts": ["low", "medium", "high"]}
            for key, label, effort in (
                ("gpt-6.2-sol", "GPT-6.2 Sol", "medium"),
                ("gpt-6.2-astra", "GPT-6.2 Astra", "high"),
                ("gpt-6.1-terra", "GPT-6.1 Terra", "medium"),
                ("gpt-6-luna", "GPT-6 Luna", "medium"),
                ("gpt-5.6-sol", "GPT-5.6 Sol", "medium"),
            )
        ] if default else []
    if default and not any(m["model"] == default for m in choices):
        choices = [{"model": default}, *choices]
    result = []
    for item in choices:
        provider, model = item.get("provider", "openai"), item["model"]
        primary = provider == "openai" and model == default
        effort = (config.get("reasoning_effort") if primary else None) or item.get("effort", "medium")
        efforts = item.get("efforts", [effort] if provider == "openai" else [])
        result.append(dict(profile_id=model if provider=="openai" else provider+"/"+model,
                           provider_id=provider, model_id=model, display_label=item.get("label", model),
                           is_default=primary, reasoning_efforts=efforts,
                           default_reasoning_effort=effort if effort in efforts else next(iter(efforts),None)))
    return result


def create_app(config):
    root = Path(config["data_root"]).resolve()
    initialize(root)
    os.environ.setdefault("AGENT_RUNTIME_DIR", str(root / "runtimes"))
    models = profiles(config)
    jobs = {}
    with connect(root) as db:
        name = config.get("web_user", "local")
        user = users.get_user_by_username(db, name) or users.create_user(db, name, "!")
        uid = user["id"]

    @asynccontextmanager
    async def lifespan(app):
        yield
        for job in jobs.values():
            if job.running:
                job.cancel()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])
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

    def conversation(db, cid):
        chat = conversations.get_conversation(db, uid, cid)
        if chat is None:
            raise HTTPException(404, "Conversation not found")
        return chat

    def get_file(cid, oid):
        with connect(root) as db:
            chat = conversation(db, cid)
            obj = objects.load_objects(db, cid, oid).get(oid)
        if not obj:
            raise HTTPException(404, "Object not found")
        if not obj["path"]:
            return obj, None
        folder = conversations.conversation_dir(root, chat)
        path = (folder / obj["path"]).resolve()
        if not path.is_relative_to(folder) or not path.is_file():
            raise HTTPException(404, "File not found")
        return obj, path

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/config")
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

    @app.get("/api/native/{package}")
    def installed(package: str):
        if package not in native.PACKAGES:
            raise HTTPException(404)
        try:
            return native.discover(package)
        except (RuntimeError, OSError) as error:
            raise HTTPException(503, str(error)) from error

    @app.get("/api/tools/{key}")
    def tool(key: str):
        with connect(root) as db:
            try:
                item = catalog.load_tools(db, key).get(key)
            except (ImportError, AttributeError, ValueError, TypeError, RuntimeError, OSError) as error:
                raise HTTPException(503, str(error)) from error
            if not item:
                raise HTTPException(404)
            return item

    @app.post("/api/chats")
    def create(body: dict):
        with connect(root) as db:
            return conversations.create_conversation(db, root, uid, body.get("title", ""))

    @app.get("/api/chats/{cid}")
    def read(cid: str):
        with connect(root) as db:
            return views.view(db, conversation(db, cid), jobs.get(cid), root)

    @app.get("/api/chats/{cid}/tasks/{tid}")
    def details(cid: str, tid: str, download: bool = False):
        with connect(root) as db:
            conversation(db, cid)
            if not tasks.get_task(db, cid, tid):
                raise HTTPException(404)
            data = views.record(db, cid, tid)
            if download:
                return JSONResponse(data, headers={"Content-Disposition": 'attachment; filename="evidence-report.json"'})
            return data

    @app.get("/api/chats/{cid}/tasks/{tid}/archive")
    def archive(cid: str, tid: str):
        from .downloads import archive
        with connect(root) as db:
            chat = conversation(db, cid)
            rows = objects.list_objects(db, cid, task_id=tid)
            if not rows:
                raise HTTPException(404)
            values = objects.load_objects(db, cid, [o["id"] for o in rows if not o["path"]])
        return StreamingResponse(archive(conversations.conversation_dir(root, chat),
                                         [values.get(o["id"], o) for o in rows]),
                                 media_type="application/zip",
                                 headers={"Content-Disposition": f'attachment; filename="Agent-{tid}.zip"'})

    @app.post("/api/chats/{cid}/recover")
    def recover(cid: str, body: dict):
        from runtime.output import save_outputs
        from storage.database import now
        from storage.operations import list_operations, update_operation
        tid = body["task_id"]
        with connect(root) as db:
            chat = conversation(db, cid)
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

    @app.post("/api/chats/{cid}/upload")
    async def upload(cid: str, request: Request, name: str, metadata: str = "{}"):
        from science.formats import file_info
        with connect(root) as db:
            chat = conversation(db, cid)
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
        props = {k: v for k, v in meta.items()
                 if k in ("kind","library","layout","lane","chunk","role","compression","taxon_id","upload_order")}
        roles = {"fasta":"genome", "go_ontology":"ontology", "go_annotation":"go_annotations",
                 "gene_annotation":"gene_annotation", "go_gene_mapping":"gene_info", "chain":"liftover_chain"}
        if meta.get("kind") in roles:
            props["role"] = roles[meta["kind"]]
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("xb")
        try:
            with stream:
                async for chunk in request.stream():
                    stream.write(chunk)
            _, kind, fmt = file_info(path)
            with connect(root) as db:
                obj = objects.create_object(db, cid, path.name[:-len(fmt)-1] if fmt else path.name,
                                            type=kind, format=fmt, path=path.relative_to(folder), properties=props)
        except BaseException:
            path.unlink(missing_ok=True)
            if "group" not in meta:
                path.parent.rmdir()
            raise
        return dict(id=obj["id"], task_id=None, name=path.name, type=kind, format=fmt, registration=props, file=True)

    @app.post("/api/chats/{cid}/fastq")
    def fastq(cid: str, body: dict):
        with connect(root) as db:
            conversation(db, cid)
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

    @app.post("/api/chats/{cid}/folder")
    def folder_input(cid: str, body: dict):
        with connect(root) as db:
            conversation(db, cid)
            member = objects.load_objects(db, cid, body["member"]).get(body["member"])
            parts = Path(member["path"]).parts if member and member["path"] else ()
            if len(parts) < 4 or parts[0] != "uploads":
                raise HTTPException(400)
            record = objects.create_object(db, cid, parts[2], type="path", format="directory",
                                           path=Path(*parts[:3]))
            return dict(id=record["id"],task_id=None,name=parts[2],format="directory",type="path",file=False)

    @app.get("/api/chats/{cid}/objects/{oid}")
    def file(cid: str, oid: str, preview: bool = False, offset: int = 0):
        obj, path = get_file(cid, oid)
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

    @app.get("/api/chats/{cid}/objects/{oid}/sequence")
    def sequence(cid: str, oid: str, dna: str | None = None, target: str | None = None):
        import polars as pl
        obj, path = get_file(cid, oid)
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

    @app.post("/api/chats/{cid}/objects/{oid}/share")
    def share(cid: str, oid: str, body: dict):
        obj, path = get_file(cid, oid)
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
                os.link(path, target)
                catalog.insert_resources(db, [resource])
                objects.update_object(db, cid, oid, shared=True)
                db.commit()
            except BaseException:
                target.unlink(missing_ok=True)
                target.parent.rmdir()
                raise
            return resource

    @app.post("/api/chats/{cid}/run", status_code=202)
    async def submit(cid: str, body: dict):
        previous = jobs.get(cid)
        if previous and previous.id == body["request_id"]:
            return {"id": previous.id}
        if previous and previous.running:
            raise HTTPException(409, "Conversation busy")
        model = {}
        if "tool_id" not in body and "native" not in body:
            choice = next((m for m in models if m["profile_id"] == body.get("profile_id")), None)
            if not choice:
                raise HTTPException(400, "Model unavailable")
            effort = body.get("reasoning_effort", choice["default_reasoning_effort"])
            if effort is not None and effort not in choice["reasoning_efforts"]:
                raise HTTPException(400, "Reasoning effort unavailable")
            model = dict(model=choice["model_id"])
            if effort:
                model["reasoning"] = dict(effort=effort)
            provider = choice["provider_id"]
            if provider != "openai":
                endpoint = config.get("web_providers", {}).get(provider)
                if not endpoint:
                    raise HTTPException(400, "Configure web_providers." + provider)
                model["_provider"] = dict(base_url=endpoint["base_url"], key_env=endpoint["key_env"])
        with connect(root) as db:
            chat = conversation(db, cid)
            if not chat["title"] and body.get("content"):
                conversations.rename_conversation(db, uid, cid, body["content"].splitlines()[0][:90])
        jobs[cid] = Job(root, chat, body, model)
        return {"id": body["request_id"]}

    @app.get("/api/chats/{cid}/status")
    def status(cid: str, operation: str = "", cursor: int = 0):
        with connect(root) as db:
            return views.running(db, conversation(db, cid), jobs.get(cid), root, cursor, operation)

    @app.post("/api/chats/{cid}/cancel")
    def cancel(cid: str, body: dict):
        job = jobs.get(cid)
        if job and job.id == body.get("id"):
            job.cancel()
        return {}

    def training_dir(cid, op_id):
        with connect(root) as db:
            chat = conversation(db, cid)
            row = db.execute("""SELECT json_extract(o.parameters,'$.out_dir') FROM operations o
                              JOIN tasks t ON t.id=o.task_id WHERE o.id=? AND t.conversation_id=?""",
                             (op_id, cid)).fetchone()
        folder = conversations.conversation_dir(root, chat)
        if not row or not row[0] or not (folder / row[0]).resolve().is_relative_to(folder):
            raise HTTPException(404)
        return (folder / row[0]).resolve()

    @app.get("/api/chats/{cid}/training/{op_id}")
    def training(cid: str, op_id: str):
        from science.models.history import read_training
        return read_training(training_dir(cid, op_id))

    @app.get("/api/chats/{cid}/training/{op_id}/{name}")
    def checkpoint(cid: str, op_id: str, name: str):
        from .downloads import checkpoints
        directory = training_dir(cid, op_id)
        if not any(name in group["files"] for group in checkpoints(directory)):
            raise HTTPException(404)
        return FileResponse(directory / "completed" / name, filename=name)

    @app.post("/api/chats/{cid}/finish")
    def finish(cid: str, body: dict):
        from science.models.history import request_finish
        with connect(root) as db:
            chat = conversation(db, cid)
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

    @app.post("/api/chats/{cid}/withdraw")
    def withdraw(cid: str, body: dict):
        with connect(root) as db:
            conversation(db, cid)
            tid = body["task_id"]
            task = tasks.get_task(db, cid, tid)
            if not task or task["status"] != "pending" or (cid in jobs and jobs[cid].running):
                raise HTTPException(409)
            db.execute("DELETE FROM operations WHERE task_id=? AND status='pending'", (tid,))
            if db.execute("SELECT 1 FROM operations WHERE task_id=?", (tid,)).fetchone():
                tasks.update_task(db, cid, tid, "canceled")
            elif not objects.list_objects(db, cid, task_id=tid):
                messages = [m["id"] for m in conversations.read_messages(db, cid, task_id=tid)]
                tasks.remove_task(db, cid, tid)
                db.executemany("""DELETE FROM messages WHERE id=? AND NOT EXISTS
                               (SELECT 1 FROM task_messages WHERE message_id=messages.id)""", [(m,) for m in messages])
        return {}

    return app
