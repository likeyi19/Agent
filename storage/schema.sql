-- 用户

CREATE TABLE IF NOT EXISTS users (
    id              TEXT PRIMARY KEY NOT NULL,
    username        TEXT NOT NULL UNIQUE,
    password_hash   TEXT NOT NULL,
    email           TEXT,
    created_at      TEXT NOT NULL
);


-- 对话

CREATE TABLE IF NOT EXISTS conversations (
    id              TEXT PRIMARY KEY NOT NULL,
    user_id         TEXT NOT NULL REFERENCES users(id),
    title           TEXT NOT NULL,
    workspace       TEXT NOT NULL DEFAULT 'research',
    created_at      TEXT NOT NULL
);


-- 消息

CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY NOT NULL,
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    request         TEXT,
    timestamp       TEXT NOT NULL
);


-- 科研工具

CREATE TABLE IF NOT EXISTS tools (
    id              TEXT PRIMARY KEY NOT NULL,
    name            TEXT NOT NULL UNIQUE,
    summary         TEXT NOT NULL,
    parameters      TEXT NOT NULL DEFAULT '{}',
    outputs         TEXT NOT NULL DEFAULT '{}'
);


-- 科研任务

CREATE TABLE IF NOT EXISTS tasks (
    id              TEXT PRIMARY KEY NOT NULL,
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    status          TEXT NOT NULL DEFAULT 'pending',
    created_at      TEXT NOT NULL,
    summary         TEXT,
    result_title    TEXT,
    result_summary  TEXT,
    reply_language  TEXT
);


-- 科研操作

CREATE TABLE IF NOT EXISTS operations (
    id              TEXT PRIMARY KEY NOT NULL,
    task_id         TEXT NOT NULL REFERENCES tasks(id),
    tool_id         TEXT NOT NULL REFERENCES tools(id),
    purpose         TEXT,
    save_inputs     TEXT,
    outputs         TEXT,
    position        INTEGER NOT NULL,
    save            INTEGER NOT NULL DEFAULT 1,
    parameters      TEXT NOT NULL DEFAULT '{}',
    status          TEXT NOT NULL DEFAULT 'pending',
    execution       TEXT,
    started_at      TEXT,
    completed_at    TEXT,
    error           TEXT
);


-- 科研对象

CREATE TABLE IF NOT EXISTS objects (
    id              TEXT PRIMARY KEY NOT NULL,
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    task_id         TEXT REFERENCES tasks(id),
    name            TEXT NOT NULL,
    type            TEXT,
    format          TEXT,
    properties      TEXT NOT NULL DEFAULT '{}',
    path            TEXT,
    content         TEXT,
    created_at      TEXT NOT NULL,
    shared          INTEGER
);


-- 公共科研资源

CREATE TABLE IF NOT EXISTS resources (
    id              TEXT PRIMARY KEY NOT NULL,
    type            TEXT NOT NULL,
    format          TEXT NOT NULL,
    summary         TEXT NOT NULL,
    source          TEXT NOT NULL DEFAULT '{}',
    object_id       TEXT REFERENCES objects(id) ON DELETE SET NULL,
    properties      TEXT NOT NULL DEFAULT '{}',
    path            TEXT NOT NULL
);


-- 消息与附件的关联

CREATE TABLE IF NOT EXISTS message_attachments (
    message_id      TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    object_id       TEXT NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
    position        INTEGER NOT NULL,

    PRIMARY KEY (message_id, position)
);


-- 成果呈现顺序。只引用本条消息已有的附件，未选择的附件自动折叠。
CREATE TABLE IF NOT EXISTS message_presentation (
    message_id      TEXT NOT NULL,
    position        INTEGER NOT NULL,
    kind            TEXT NOT NULL,
    rank            INTEGER NOT NULL,
    PRIMARY KEY (message_id, kind, rank),
    FOREIGN KEY (message_id, position)
        REFERENCES message_attachments(message_id, position) ON DELETE CASCADE
);


-- 科研任务与任务相关消息的关联

CREATE TABLE IF NOT EXISTS task_messages (
    task_id         TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    message_id      TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,

    PRIMARY KEY (task_id, message_id)
);


-- 常用查询索引

CREATE INDEX IF NOT EXISTS idx_conversations_user
    ON conversations(user_id);

CREATE INDEX IF NOT EXISTS idx_messages_conversation
    ON messages(conversation_id, timestamp);

CREATE INDEX IF NOT EXISTS idx_tasks_conversation
    ON tasks(conversation_id, created_at);

CREATE INDEX IF NOT EXISTS idx_operations_task
    ON operations(task_id, position);

CREATE INDEX IF NOT EXISTS idx_objects_conversation_task
    ON objects(conversation_id, task_id);

CREATE INDEX IF NOT EXISTS idx_task_messages_message
    ON task_messages(message_id);

-- 登录会话与科研对话相互独立，服务端仅保留随机令牌的摘要。
CREATE TABLE IF NOT EXISTS sessions (
    token_hash BLOB PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
