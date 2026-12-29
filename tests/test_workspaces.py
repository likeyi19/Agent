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
