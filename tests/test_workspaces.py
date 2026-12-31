"""Use temporary accounts and files. No provider requests or scientific resources."""
from importlib.util import find_spec
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from storage import conversations, objects, tasks
from storage.database import connect
from web.app import create_app
from web.worker import exclusive


class Workspaces(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.base / "data"

    def client(self, **settings):
        app = create_app(dict(data_root=self.root, **settings))
        return self.enterContext(TestClient(app))

    def test_proxy_hosts_and_origin(self):
        host = "agent.example.org"
        url = f"https://{host}:8443"
        self.assertEqual(self.client().get(url).status_code, 400)
        client = self.client(allowed_hosts=[host, "research.example.org"])
        for base in ("http://127.0.0.1:8000", "http://localhost", url, "https://research.example.org"):
            self.assertEqual(client.get(base + "/api/config").status_code, 200)
        self.assertEqual(client.get("https://other.example.org/").status_code, 400)
        route = url + "/api/chats"
        self.assertEqual(client.post(route, json={}, headers={"Origin": url}).status_code, 200)
        self.assertEqual(client.post(route, json={}, headers={"Origin": "https://research.example.org"}).status_code, 403)
        for invalid in (host, ["*"], [url]):
            with self.assertRaisesRegex(ValueError, "allowed_hosts"):
                self.client(allowed_hosts=invalid)

    def test_preview_names_use_declared_members_without_renaming_files(self):
        from storage.catalog import insert_tools
        from storage.operations import create_operation

        client = self.client()
        cid = client.post("/api/chats", json={}).json()["id"]
        with connect(self.root) as db:
            task = tasks.create_task(db, cid, status="completed")
            insert_tools(db, [dict(id="source", name="measure",
                                    outputs={"return": {"members": {"stats": "统计摘要"}}})])
            op = create_operation(db, task["id"], "source")
            for key in ("stats", "raw"):
                objects.create_object(db, cid, "measure." + key, task_id=task["id"],
                                      type="dict", format="json", content={"n": 2},
                                      properties={"source": [op["id"], key]})
        files = {o["name"]: o for o in client.get("/api/chats/" + cid).json()["objects"]}
        self.assertEqual(files["measure.stats.json"]["preview_name"], "统计摘要")
        self.assertNotIn("preview_name", files["measure.raw.json"])

    def test_discard_upload_and_protect_references(self):
        from storage.operations import create_operation
        client = self.client()
        self.assertEqual(client.post("/api/account/delete", json={"username":"local"}).status_code, 404)
        chat = client.post("/api/chats", json={}).json()
        cid = chat["id"]
        url = "/api/chats/" + cid
        folder = conversations.conversation_dir(self.root, chat)
        def upload():
            return client.post(url+"/upload?name=data.tsv.gz", content=b"test").json()
        def remove(obj):
            return client.post(url+"/objects/"+obj["id"]+"/delete", json={}).status_code

        draft, sent, planned = upload(), upload(), upload()
        self.assertTrue(draft["uploaded"])
        self.assertTrue(all(item["uploaded"] for item in client.get(url).json()["objects"]))
        with connect(self.root) as db:
            path = folder / objects.load_objects(db, cid, draft["id"])[draft["id"]]["path"]
            conversations.append_message(db, cid, "user", "use file", [sent["id"]])
            task = tasks.create_task(db, cid)
            db.execute("INSERT INTO tools(id,name,summary) VALUES('test','test','test')")
            create_operation(db, task["id"], "test", {"input":{"ref":planned["id"]}})
            result = objects.create_object(db, cid, "result", task_id=task["id"], path="outputs/result.tsv")
        source = self.base / "source.tsv"
        source.write_text("keep")
        external = client.post(url+"/local", json={"path":str(source)}).json()
        self.assertFalse(external["uploaded"])
        for item in (sent, planned, result, external):
            self.assertEqual(remove(item), 409)
        self.assertEqual(source.read_text(), "keep")
        with exclusive(folder):
            self.assertEqual(remove(draft), 409)
        self.assertTrue(path.exists())
        self.assertEqual(remove(draft), 200)
        self.assertFalse(path.parent.exists())
        self.assertEqual(remove(draft), 404)
        self.assertEqual(len(list((folder/"uploads").glob("*/data.tsv.gz"))), 2)

    def test_protect_library_members_and_shared_uploads(self):
        import json
        client = self.client()
        chat = client.post("/api/chats", json={}).json()
        url = "/api/chats/"+chat["id"]
        ids = []
        for role in ("R1","R2","R3"):
            meta = dict(kind="fastq",library="a",role=role,layout="tenx-atac-r1-r2-r3.v1")
            ids.append(client.post(url+"/upload",params=dict(name=role+".fastq",metadata=json.dumps(meta)),
                                   content=b"test").json()["id"])
        self.assertEqual(client.post(url+"/fastq",json=dict(ids=ids,label="a")).json()["members"],ids)
        shared = client.post(url+"/upload?name=reference.bed",content=b"a").json()
        link = url+"/objects/"+shared["id"]
        self.assertEqual(client.post(link+"/share",json=dict(share=True,type="references",summary="ref")).status_code,200)
        for key in [*ids,shared["id"]]:
            self.assertEqual(client.post(url+"/objects/"+key+"/delete",json={}).status_code,409)
        self.assertEqual(client.get(url).json()["collections"][0]["members"],ids)

    @unittest.skipUnless(find_spec("argon2"), "install the online extra")
    def test_delete_only_current_online_account(self):
        from web.worker import conversation_lock
        owner = self.client(mode="online")
        second = self.enterContext(TestClient(owner.app))
        other = self.enterContext(TestClient(owner.app))
        login = dict(username="owner",password="password")
        uid = owner.post("/api/register",json=login).json()["id"]
        second.post("/api/login",json=login)
        other.post("/api/register",json=dict(username="other",password="other password"))
        other_chat = other.post("/api/chats",json={}).json()
        other_dir = conversations.conversation_dir(self.root, other_chat)
        account = self.root/"workspaces"/uid
        shared = self.root/"resources"
        shared.mkdir(exist_ok=True)
        (shared/"keep.txt").write_text("keep")
        for workspace in ("research","native"):
            chat = owner.post("/api/chats",json=dict(workspace=workspace)).json()
            route = "/api/chats/"+chat["id"]
            obj = owner.post(route+"/upload?name=test.tsv",content=b"data").json()
            folder = conversations.conversation_dir(self.root,chat)
            (folder/"outputs"/"result").write_text("output")
            with connect(self.root) as db:
                message = conversations.append_message(db,chat["id"],"user","test",[obj["id"]])
                tasks.create_task(db,chat["id"],[message["id"]])
        (account/"orphan").mkdir()
        (account/"link").symlink_to(shared,target_is_directory=True)
        self.assertEqual(other.post(route+"/objects/"+obj["id"]+"/delete",json={}).status_code,404)
        url = "/api/account/delete"
        body = dict(password=login["password"])
        self.assertEqual(other.post(url,json=body).status_code,401)
        for invalid in ({}, {"username":"owner"}, {"password":""}, {"password":"other password"}):
            response = owner.post(url,json=invalid)
            self.assertEqual((response.status_code,response.json()["detail"]), (401,"credentials"))
        self.assertEqual(owner.get("/api/session").json()["user"]["id"],uid)
        self.assertEqual(owner.get(route+"/objects/"+obj["id"]).content,b"data")
        with conversation_lock(folder,shared=True), conversation_lock(folder,shared=True):
            self.assertEqual(owner.post(url,json=body).status_code,409)
        self.assertEqual(len(owner.get("/api/chats").json()),2)
        self.assertTrue((folder/"outputs"/"result").exists())
        self.assertEqual(owner.post(url,json=body).status_code,200)
        self.assertFalse(account.exists())
        self.assertTrue(other_dir.is_dir())
        self.assertEqual((shared/"keep.txt").read_text(),"keep")
        self.assertEqual(other.get("/api/chats").json()[0]["id"],other_chat["id"])
        for client in (owner,second):
            self.assertEqual(client.get("/api/chats").status_code,401)
        self.assertEqual(owner.post("/api/login",json=login).status_code,401)
        with connect(self.root) as db:
            self.assertIsNone(db.execute("SELECT 1 FROM users WHERE id=?",(uid,)).fetchone())
            for table in ("tasks","messages","objects","message_attachments","task_messages"):
                self.assertIsNone(db.execute("SELECT 1 FROM "+table).fetchone())
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())

    def test_model_choices_reach_job(self):
        client = self.client(openai_api_key="test-key")
        choices = client.get("/api/config").json()["models"]
        levels = ["low", "medium", "high", "xhigh", "max"]
        self.assertEqual([m["model_id"] for m in choices if m["is_default"]], ["gpt-6.2-sol"])
        chat = client.post("/api/chats",json={}).json()
        url = "/api/chats/" + chat["id"] + "/run"
        with patch("web.app.Job") as job:
            job.return_value.running = False
            for item in choices:
                name = item["model_id"]
                expected = levels if name.startswith("gpt-6.2-") else ["none", *levels]
                self.assertEqual(item["reasoning_efforts"], expected)
                for level in expected:
                    request = dict(profile_id=item["profile_id"], reasoning_effort=level,
                                   request_id=name+"-"+level, content="test")
                    self.assertEqual(client.post(url,json=request).status_code,202)
                    self.assertEqual(job.call_args.args[3], {"model":name,"reasoning":{"effort":level}})
            rejected = dict(profile_id="gpt-6.2-sol",reasoning_effort="none",request_id="invalid")
            self.assertEqual(client.post(url,json=rejected).status_code,400)

    def test_optional_defaults_and_provider_specific_choices(self):
        client = self.client(model="gpt-6.2-astra", reasoning_effort="medium",
            web_models=[{"model":"gpt-6.2-astra"},
                        {"model":"gpt-6.2-astra","provider":"other"},
                        {"model":"another","provider":"other","efforts":["fast","deep"]}],
            web_providers={"other":{"base_url":"https://example.invalid","api_key":"private-key"}})
        response = client.get("/api/config")
        self.assertNotIn("private-key",response.text)
        primary, other, custom = response.json()["models"]
        self.assertEqual(primary["default_reasoning_effort"],"medium")
        self.assertEqual(other["reasoning_efforts"],[])
        self.assertEqual(custom["reasoning_efforts"],["fast","deep"])
        chat = client.post("/api/chats",json={}).json()
        url = "/api/chats/" + chat["id"] + "/run"
        with patch("web.app.Job") as job:
            job.return_value.running = False
            for choice, effort in [(primary,"max"),(other,None),(custom,"deep")]:
                request = dict(profile_id=choice["profile_id"],request_id=choice["profile_id"])
                if effort:
                    request["reasoning_effort"] = effort
                self.assertEqual(client.post(url,json=request).status_code,202)
                options = job.call_args.args[3]
                self.assertEqual(options["model"],choice["model_id"])
                if effort:
                    self.assertEqual(options["reasoning"]["effort"],effort)
                else:
                    self.assertNotIn("reasoning",options)
                    self.assertEqual(options["_provider"],"https://example.invalid")

    def test_local_reference_and_export(self):
        client = self.client()
        self.assertEqual(client.get("/api/session").json()["mode"], "local")
        chat = client.post("/api/chats", json={}).json()
        route = "/api/chats/" + chat["id"]
        source = self.base / "输入.tsv"
        source.write_text("abc")
        folder = conversations.conversation_dir(self.root, chat)
        listing = client.post("/api/local/browse", json={"path": str(self.base)}).json()
        self.assertIn(dict(name=source.name, directory=False), listing["entries"])
        ref = client.post(route+"/local", json={"path": str(source)}).json()
        directory = client.post(route+"/local", json={"path": str(self.base)}).json()
        self.assertEqual(directory["format"], "directory")
        self.assertFalse(list((folder / "uploads").iterdir()))
        with connect(self.root) as db:
            stored = objects.load_objects(db, chat["id"], ref["id"])[ref["id"]]
            self.assertEqual(stored["path"], str(source))
            task = tasks.create_task(db, chat["id"])
            obj = objects.create_object(db, chat["id"], "value", task_id=task["id"], content=[1, 2])
        source.write_text("updated")
        file = route+"/objects/"+ref["id"]
        self.assertEqual(client.get(file).text, "updated")
        dest = self.base / "out.tsv"
        for code in (200, 409):
            self.assertEqual(client.post(file+"/save", json={"path":str(dest)}).status_code, code)
        self.assertEqual(client.post(file+"/save", json={"path": str(folder)}).status_code, 400)
        result = client.post(route+"/objects/"+obj["id"]+"/save", json={"path":str(self.base)})
        self.assertEqual(Path(result.json()["path"]).read_text(), "[1, 2]")
        with exclusive(folder):
            self.assertEqual(client.post(route+"/delete").status_code, 409)
        self.assertEqual(client.post(route+"/delete").status_code, 200)
        self.assertFalse(folder.exists())
        self.assertEqual(dest.read_text(), source.read_text())
        self.assertEqual(client.get("/api/chats").json(), [])

    @unittest.skipUnless(find_spec("pandas") and find_spec("plotly"), "requires scientific dependencies")
    def test_native_uses_the_same_path_parameter(self):
        from catalog import tools
        from storage import catalog
        from web.worker import native

        client = self.client()
        chat = client.post("/api/chats", json={"workspace":"native"}).json()
        route = "/api/chats/" + chat["id"]
        source = self.base / "sample.csv"
        source.write_text("sample,value\nA,17\nB,23\n")
        inputs = [client.post(route+"/local", json={"path":str(source)}).json(),
                  client.post(route+"/upload?name=sample.csv", content=source.read_bytes()).json()]
        tool = tools()["pandas.read_csv"]
        with connect(self.root) as db:
            catalog.insert_tools(db, [tool])
        for item in inputs:
            native(self.root, chat, {"tool_id":tool["id"],
                                     "parameters":{"filepath_or_buffer":{"ref":item["id"]}}})
        outputs = [o for o in client.get(route).json()["objects"] if o["task_id"]]
        self.assertEqual(len(outputs), 2)
        data = [client.get(route+"/objects/"+o["id"]).content for o in outputs]
        self.assertEqual(data[0], data[1])
        self.assertIn(b"B,23", data[0])
        self.assertEqual(client.post(route+"/delete").status_code, 200)
        self.assertTrue(source.exists())

    def test_existing_local_database(self):
        self.root.mkdir()
        with sqlite3.connect(self.root / "agent.sqlite") as db:
            db.executescript("""
                CREATE TABLE users(id TEXT PRIMARY KEY,username TEXT UNIQUE,password_hash TEXT,email TEXT,created_at TEXT);
                INSERT INTO users VALUES('u','local','!',NULL,'t');
                CREATE TABLE conversations(id TEXT PRIMARY KEY,user_id TEXT,title TEXT,created_at TEXT);
                INSERT INTO conversations VALUES('c','u','Native Functions','t');
                INSERT INTO conversations VALUES('a','u','analysis','t');
            """)
        for _ in range(2):
            client = self.client()
            rows = client.get("/api/chats").json()
            self.assertEqual({r["id"]:r["workspace"] for r in rows}, {"a":"research","c":"native"})
            self.assertEqual(client.post("/api/chats/c/rename",json={"title":"renamed"}).status_code,200)

    @unittest.skipUnless(find_spec("argon2"), "install the online extra")
    def test_accounts_and_credentials(self):
        client = self.client(mode="online")
        data = dict(username="alice",password="safepass1")
        self.assertEqual(client.get("/api/config").status_code,401)
        self.assertEqual(client.post("/api/register",json=data|dict(password="x")).status_code,400)
        profile = client.post("/api/register",json=data)
        self.assertIn("HttpOnly",profile.headers["set-cookie"])
        self.assertNotIn("password",profile.text)
        self.assertEqual(client.post("/api/register",json=data).status_code,409)
        other = self.client(mode="online")
        self.assertEqual(other.post("/api/login",json=data).status_code,200)
        new = dict(username="updated", password="newpass2",email="test@example.com")
        saved = client.post("/api/account",json=dict(username=new["username"],email=new["email"]))
        self.assertEqual(saved.json()["id"],profile.json()["id"])
        self.assertEqual(other.get("/api/chats").status_code,200)
        route = "/api/account/password"
        self.assertEqual(self.client(mode="online").post(route,json=new).status_code,401)
        self.assertEqual(client.post(route,json={"password":"short"}).status_code,400)
        self.assertEqual(client.post(route,json={"password":new["password"]}).status_code,200)
        self.assertEqual(client.get("/api/session").json()["user"],saved.json())
        self.assertEqual(other.get("/api/chats").status_code,401)
        self.assertEqual(client.post("/api/logout").status_code,200)
        self.assertEqual(client.get("/api/chats").status_code,401)
        self.assertEqual(client.post("/api/login",json=data|dict(username=new["username"])).status_code,401)
        self.assertEqual(client.post("/api/login",json=new).status_code,200)
        with connect(self.root) as db:
            self.assertTrue(db.execute("SELECT password_hash FROM users").fetchone()[0].startswith("$argon2"))
            db.execute("UPDATE sessions SET expires_at=0")
        self.assertEqual(client.get("/api/chats").status_code,401)

    @unittest.skipUnless(find_spec("argon2"), "install the online extra")
    def test_online_ownership_and_provider(self):
        owner = self.client(mode="online",openai_api_key="platform-secret",model="test")
        other = self.enterContext(TestClient(owner.app))
        for client,name in ((owner,"owner"),(other,"other")):
            self.assertEqual(client.post("/api/register", json=dict(username=name,password="password")).status_code,200)
            self.assertNotIn("platform-secret",client.get("/api/config").text)
            self.assertEqual(client.post("/api/local/browse",json={}).status_code,404)
        chat = owner.post("/api/chats", json={"workspace":"native"}).json()
        route = "/api/chats/"+chat["id"]
        self.assertEqual(owner.post(route+"/local",json={}).status_code,404)
        self.assertEqual(owner.get(route).json()["workspace"],"native")
        file = owner.post(route+"/upload?name=data.txt",content=b"example").json()
        link = route+"/objects/"+file["id"]
        self.assertEqual(owner.get(link).content,b"example")
        self.assertEqual(owner.post(link+"/save",json={}).status_code,404)
        self.assertEqual(owner.post(link+"/share",json={}).status_code,403)
        self.assertEqual(other.get("/api/chats").json(),[])
        self.assertEqual(other.get("/api/chats",headers={"X-Agent-User":chat["user_id"]}).status_code,401)
        for url in (route,link,route+"/status",route+"/tasks/t",route+"/tasks/t/archive"):
            self.assertEqual(other.get(url).status_code,404,url)
        for suffix in ("rename","delete","run","cancel","withdraw","finish","recover","upload?name=x"):
            self.assertEqual(other.post(route+"/"+suffix,json={}).status_code,404,suffix)
        with patch("web.app.Job") as job:
            job.return_value.running=True
            body = dict(profile_id="test",request_id="q",content="test",api_key="ignored")
            self.assertEqual(owner.post(route+"/run",json=body).status_code,202)
            self.assertEqual(job.call_args.kwargs["api_key"],"platform-secret")
            self.assertEqual(owner.post(route+"/delete").status_code,409)
            owner.post("/api/logout")
            job.return_value.cancel.assert_not_called()
            job.return_value.running=False

    def test_batch_delete_checks_every_owner_and_lock_first(self):
        client = self.client(mode="online")
        other = self.enterContext(TestClient(client.app))
        for name, browser in (("owner", client), ("other", other)):
            browser.post("/api/register", json=dict(username=name, password="password")).raise_for_status()
        chats = [browser.post("/api/chats", json={"workspace":mode}).json()
                 for browser, mode in [(client,"research"), (client,"native"), (other,"research")]]
        folders = [conversations.conversation_dir(self.root, chat) for chat in chats]
        ids = [chat["id"] for chat in chats]
        def remove(keys):
            return client.post("/api/chats/delete", json={"ids":keys}).status_code
        self.assertEqual(remove([]), 400)
        self.assertEqual(remove(ids), 404)
        with exclusive(folders[1]):
            self.assertEqual(remove(ids[:2]), 409)
        self.assertTrue(all(folder.exists() for folder in folders))
        self.assertEqual(len(client.get("/api/chats").json()), 2)
        self.assertEqual(remove(ids[:2]), 200)
        self.assertEqual([p.exists() for p in folders], [False,False,True])
        self.assertEqual(client.get("/api/chats").json(), [])
        self.assertEqual(len(other.get("/api/chats").json()), 1)

    def test_request_restart_retry_and_read_only_regeneration(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from agent import handle_message
        from web.jobs import Job
        client = self.client()
        chat = client.post("/api/chats", json={}).json()
        cid = chat["id"]
        route = "/api/chats/" + cid
        file = client.post(route+"/upload?name=data.txt", content=b"example").json()
        body = dict(request_id="one", profile_id="gpt-6.2-sol", reasoning_effort="high",
                    content="inspect", attachments=[file["id"]])
        def submit(**extra):
            with patch("web.app.Job") as start:
                start.return_value.running = False
                client.post(route+"/run",json={**body,**extra}).raise_for_status()
                return start.call_args.args[2] if start.called else None
        mid = submit()["message_id"]
        reader = MagicMock()
        reader.recv.side_effect = [("error","APITimeoutError: private details"), EOFError()]
        job = SimpleNamespace(root=self.root, cid=cid, message_id=mid, process=MagicMock(exitcode=0),
                              after=(0,0), error=None, cancelled=False, running=True)
        Job.wait(job, reader)
        client = self.client()
        response = client.get(route)
        self.assertNotIn("private details", response.text)
        req = response.json()["messages"][0]["request"]
        self.assertEqual((req["state"],req["error"],req["effort"]),("failed","APITimeoutError","high"))
        self.assertIsNone(submit())
        def run(request, **more):
            decision = dict(action="ask", task_id=None, reply_language="en", message="reply",
                            operations=[], more=None, task_complete=False, task_summary=None,
                            downloads=[], display=[])
            with patch("llm.session.Session.decide", return_value=SimpleNamespace(**(decision|more))):
                return handle_message(None, "offline", self.root, chat["user_id"], cid,
                                      message_id=request["message_id"], task_id=request["task_id"],
                                      query=request["query"])
        retried = submit(request_id="two", retry_message_id=mid, attachments=[], content="changed")
        self.assertEqual(retried["message_id"],mid)
        run(retried)
        client = self.client()
        messages = client.get(route).json()["messages"]
        self.assertEqual([m["role"] for m in messages], ["user","assistant"])
        self.assertEqual(messages[0]["content"],"inspect")
        self.assertEqual(messages[0]["attachments"],[file["id"]])
        self.assertEqual(messages[0]["request"]["reply"],messages[1]["id"])
        regenerate = submit(request_id="three", retry_message_id=mid, regenerate=True)
        self.assertEqual(regenerate["query"],"ask")
        with patch("agent.research.run_batch") as execute:
            with self.assertRaises(ValueError):
                run(regenerate, message=None, operations=[object()])
            run(regenerate)
            execute.assert_not_called()
        self.assertEqual(len(self.client().get(route).json()["messages"]),3)

    def test_interrupted_legacy_message_after_migration(self):
        client = self.client()
        chat = client.post("/api/chats",json={}).json()
        cid = chat["id"]
        route = "/api/chats/" + cid
        with connect(self.root) as db:
            m = conversations.append_message(db,cid,"user","previous")
            db.execute("ALTER TABLE messages DROP COLUMN request")
        client = self.client()
        messages = client.get(route).json()["messages"]
        self.assertEqual(messages[0]["request"]["state"], "interrupted")
        with patch("web.app.Job") as job:
            job.return_value.running = False
            body = dict(profile_id="gpt-6.2-sol",request_id="recover",retry_message_id=m["id"])
            client.post(route+"/run",json=body).raise_for_status()
            self.assertEqual(job.call_args.args[2]["message_id"],m["id"])
        self.assertEqual(len(self.client().get(route).json()["messages"]), 1)
