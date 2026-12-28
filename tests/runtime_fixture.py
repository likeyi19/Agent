from pathlib import Path
from tempfile import TemporaryDirectory

from catalog_fixture import TOOLS
from runtime import execute
from storage import catalog, conversations, operations, tasks, users
from storage.database import connect, initialize, new_id


class RuntimeFixture:
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        initialize(self.root)
        self.db = self.enterContext(connect(self.root))
        user = users.create_user(self.db, "researcher", "test-hash")
        self.chat = conversations.create_conversation(self.db, self.root, user["id"], "test")
        self.cid = self.chat["id"]
        self.directory = conversations.conversation_dir(self.root, self.chat)
        self.task = tasks.create_task(self.db, self.cid)["id"]
        self.tools = {}
        self.records = {}
        self.resources = {}
        self.loaded = {}

    def register_tool(self, name, definition):
        tool = dict(id=new_id(), name=name, summary=name, **definition)
        catalog.insert_tools(self.db, [tool])
        self.tools[name] = tool

    def add(self, name, **parameters):
        if name not in self.tools:
            definition = TOOLS.get(name)
            if definition is None:
                definition = {"parameters": {key: {} for key in parameters}, "outputs": {}}
            self.register_tool(name, definition)
        return operations.create_operation(
            self.db, self.task, self.tools[name]["id"], parameters
        )["id"]

    def run_plan(self, plan, task=None, chat=None, previous=()):
        self.db.commit()
        return execute.execute_task(
            self.root, chat or self.chat, task or self.task, plan,
            self.tools, self.records, self.resources, self.loaded,
            previous_outputs=previous,
        )

