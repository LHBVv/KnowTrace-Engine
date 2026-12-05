"""007: local conversations, generation guards and stable run references."""

STATEMENTS = (
    """CREATE TABLE conversations (
        conversation_id TEXT PRIMARY KEY,
        title TEXT NOT NULL, project_scope TEXT NOT NULL,
        topic TEXT NOT NULL, constraints_text TEXT NOT NULL,
        generation INTEGER NOT NULL DEFAULT 0 CHECK(generation>=0),
        revision INTEGER NOT NULL DEFAULT 0 CHECK(revision>=0),
        deleted INTEGER NOT NULL DEFAULT 0 CHECK(deleted IN (0,1)),
        created_at REAL NOT NULL, updated_at REAL NOT NULL
    )""",
    """CREATE TABLE conversation_turns (
        sequence INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id),
        generation INTEGER NOT NULL CHECK(generation>=0),
        run_id TEXT NOT NULL UNIQUE, created_at REAL NOT NULL
    )""",
    "CREATE INDEX conversation_turn_order ON conversation_turns(conversation_id, sequence)",
)
