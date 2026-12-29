"""Local-only browser for files on the machine running Agent."""
import json
from pathlib import Path
import shutil

from fastapi import HTTPException

from storage import objects
from storage.database import connect
from .views import filename, register_input


def location(value):
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(400, "Choose a path")
    p = Path(value).expanduser()
    if not p.is_absolute():
        raise HTTPException(400, "Use an absolute path or ~/")
    return p.resolve()


def mount(api, root, Chat, get_file):
    @api.post("/api/local/browse")
    def browse(body: dict):
        p = location(body.get("path", "~"))
        if p.is_file():
            return dict(path=str(p), file=True)
        try:
            entries = [dict(name=item.name, directory=item.is_dir()) for item in p.iterdir()
                       if not item.name.startswith(".") and (item.is_dir() or item.is_file())]
        except OSError as exc:
            raise HTTPException(400, str(exc)) from exc
        return dict(path=str(p), parent=str(p.parent),
                    entries=sorted(entries, key=lambda x: (not x["directory"], x["name"].casefold())))

    @api.post("/api/chats/{cid}/local")
    def reference(chat: Chat, body: dict):
        path = location(body.get("path"))
        if not (path.is_dir() or path.is_file()):
            raise HTTPException(404, "Path not found")
        with connect(root) as db:
            return register_input(db, chat["id"], path, path, body.get("metadata", {}))

    @api.post("/api/chats/{cid}/objects/{oid}/save")
    def save(chat: Chat, oid: str, body: dict):
        obj, src = get_file(chat, oid)
        dest = location(body.get("path"))
        if dest.is_dir():
            name = Path(filename(obj)).name
            dest /= name if src or name.endswith(".json") else name + ".json"
        if dest.is_relative_to(root / "workspaces"):
            raise HTTPException(400, "Choose a folder outside Agent workspaces")
        try:
            with dest.open("xb") as out:
                try:
                    if src:
                        with src.open("rb") as inp:
                            shutil.copyfileobj(inp, out, 1024 * 1024)
                    else:
                        out.write(json.dumps(obj["content"], ensure_ascii=False).encode())
                except BaseException:
                    dest.unlink(missing_ok=True)
                    raise
        except FileExistsError:
            raise HTTPException(409, "exists")
        except OSError as exc:
            raise HTTPException(400, str(exc)) from exc
        return dict(path=str(dest))
