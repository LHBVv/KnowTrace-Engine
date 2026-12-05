"""#95: the relation store, one SQLite file per library and corpus version.

Kept apart from the library's metadata database on purpose: no schema migration of the
library, and a store built for one corpus version refuses another (its relations cite
positions of that version). K8 moves it to PostgreSQL with the rest of the storage; there is
no graph database. Queries return each relation with its source (document, location, quote),
so a caller can show where every edge comes from.
"""

import hashlib
import re
import sqlite3
from pathlib import Path

from kb_agent.graph.extract import GENERIC, VERSION

HUB_COMPANIES = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS relations (
    relation_id TEXT PRIMARY KEY,
    subject_id TEXT NOT NULL REFERENCES entities(entity_id),
    predicate TEXT NOT NULL,
    object_id TEXT NOT NULL REFERENCES entities(entity_id),
    doc_id TEXT NOT NULL, position_id TEXT NOT NULL, location TEXT NOT NULL,
    company TEXT NOT NULL, quote TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS relations_subject ON relations(subject_id);
CREATE INDEX IF NOT EXISTS relations_object ON relations(object_id);
CREATE TABLE IF NOT EXISTS processed (position_id TEXT PRIMARY KEY);
"""


def folded(name):
    """A name without any whitespace (spaces, no-break and ideographic spaces, breaks)."""
    return re.sub(r"\s+", "", name)


def named(db, name):
    """Entities whose name contains ``name``, both compared whitespace-folded the same way
    (in Python, so a no-break space in a PDF name folds like an ordinary one)."""
    wanted = folded(name)
    if not wanted:
        return []
    return [
        entity_id
        for entity_id, stored in db.execute("SELECT entity_id, name FROM entities")
        if wanted in folded(stored)
    ]


class GraphError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _id(*parts):
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]


class GraphStore:
    def __init__(self, path: Path, corpus_id: str, *, read_only: bool = False):
        self.path = Path(path)
        if read_only:
            # The agent's lookups (#92): never create, migrate or stamp a store. A file that
            # is not a store of this corpus and extractor is GRAPH_UNAVAILABLE or a mismatch.
            try:
                self.db = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
                found = dict(self.db.execute("SELECT key, value FROM meta").fetchall())
            except (sqlite3.Error, OSError, ValueError):
                if getattr(self, "db", None) is not None:
                    self.db.close()
                raise GraphError("GRAPH_UNAVAILABLE") from None
            if found.get("corpus_id") != corpus_id or found.get("extractor") != VERSION:
                self.db.close()
                raise GraphError("GRAPH_CORPUS_MISMATCH")
            self.corpus_id = corpus_id
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path))
        self.db.executescript(SCHEMA)
        found = dict(self.db.execute("SELECT key, value FROM meta").fetchall())
        if found and (found.get("corpus_id") != corpus_id or found.get("extractor") != VERSION):
            self.db.close()
            raise GraphError("GRAPH_CORPUS_MISMATCH")
        if not found:
            with self.db:
                self.db.executemany(
                    "INSERT INTO meta VALUES (?, ?)",
                    [("corpus_id", corpus_id), ("extractor", VERSION)],
                )
        self.corpus_id = corpus_id

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def done(self):
        return {row[0] for row in self.db.execute("SELECT position_id FROM processed")}

    def add(self, relations, positions):
        """Store a batch's relations and mark its positions done, in one transaction."""
        with self.db:
            for r in relations:
                subject = _id(r["subject_type"], r["subject"])
                obj = _id(r["object_type"], r["object"])
                self.db.execute(
                    "INSERT OR IGNORE INTO entities VALUES (?, ?, ?)",
                    (subject, r["subject"], r["subject_type"]),
                )
                self.db.execute(
                    "INSERT OR IGNORE INTO entities VALUES (?, ?, ?)",
                    (obj, r["object"], r["object_type"]),
                )
                self.db.execute(
                    "INSERT OR IGNORE INTO relations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        _id(subject, r["predicate"], obj, r["position_id"]),
                        subject,
                        r["predicate"],
                        obj,
                        r["doc_id"],
                        r["position_id"],
                        r["location"],
                        r["company"],
                        r["quote"],
                    ),
                )
            self.db.executemany(
                "INSERT OR IGNORE INTO processed VALUES (?)", [(p,) for p in positions]
            )

    def counts(self):
        return dict(
            entities=self.db.execute("SELECT COUNT(*) FROM entities").fetchone()[0],
            relations=self.db.execute("SELECT COUNT(*) FROM relations").fetchone()[0],
            processed=self.db.execute("SELECT COUNT(*) FROM processed").fetchone()[0],
        )

    def relations_of(self, name, *, hops=1, limit=50):
        """Relations touching entities whose name contains ``name``, then their neighbours'
        (hops=2); each with both names, the predicate and its source. Names are compared
        without whitespace: filings space out two-character names ("王 莉"), so one person
        may be stored under both spellings, and either finds both."""
        if (
            type(name) is not str
            or not 1 <= len(name.strip()) <= 80
            or type(hops) is not int
            or hops not in (1, 2)
        ):
            raise GraphError("GRAPH_QUERY_INVALID")
        frontier = set(named(self.db, name))
        found, seen, visited = [], set(), set(frontier)
        for _ in range(hops):
            if not frontier:
                break
            marks = ",".join("?" * len(frontier))
            rows = self.db.execute(
                f"""SELECT r.relation_id, s.name, s.type, r.predicate, o.name, o.type,
                           r.doc_id, r.location, r.company, r.quote, r.subject_id, r.object_id
                    FROM relations r JOIN entities s ON s.entity_id = r.subject_id
                    JOIN entities o ON o.entity_id = r.object_id
                    WHERE r.subject_id IN ({marks}) OR r.object_id IN ({marks})
                    ORDER BY r.relation_id""",
                [*frontier, *frontier],
            ).fetchall()
            following = set()
            for row in rows:
                if row[0] in seen:
                    continue
                seen.add(row[0])
                found.append(
                    dict(
                        subject=row[1],
                        subject_type=row[2],
                        predicate=row[3],
                        object=row[4],
                        object_type=row[5],
                        source=dict(doc_id=row[6], location=row[7], company=row[8], quote=row[9]),
                    )
                )
                following |= {row[10], row[11]}
            frontier = following - visited
            visited |= frontier
            if len(found) >= limit:
                break
        return found[:limit]


PREDICATE_TITLES = dict(
    subsidiary_of="子公司",
    shareholder_of="股东",
    executive_of="董事、监事与高管",
    controls="控股股东与实际控制人",
    related_transaction="关联交易对象",
    acquired="收购与合并",
)


def _profile_rows(db, entity_ids):
    marks = ",".join("?" * len(entity_ids))
    return db.execute(
        f"""SELECT s.name, r.predicate, o.name, r.doc_id, r.location, r.company, r.quote,
                   r.subject_id, r.object_id
            FROM relations r JOIN entities s ON s.entity_id = r.subject_id
            JOIN entities o ON o.entity_id = r.object_id
            WHERE r.subject_id IN ({marks}) OR r.object_id IN ({marks})
            ORDER BY r.predicate, s.name, o.name, r.doc_id, r.location""",
        [*entity_ids, *entity_ids],
    ).fetchall()


def communities(store):
    """Connected groups of entities, largest first: the size and the best-connected names;
    hubs (entities in several companies' filings, and generic parties) do not join groups.

    The "community" of GraphRAG, made by the program (union-find over relations); no model
    writes a summary, so nothing in it lacks a source.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    degree, seen_in = {}, {}
    rows = store.db.execute("SELECT subject_id, object_id, company FROM relations").fetchall()
    for subject, obj, company in rows:
        for entity in (subject, obj):
            degree[entity] = degree.get(entity, 0) + 1
            seen_in.setdefault(entity, set()).add(company)
    # A hub stated in several companies' filings (a clearing house holding shares of every
    # listed company, a state investor) would join them all into one group: it keeps its
    # relations but does not join communities.
    hubs = {e for e, companies in seen_in.items() if len(companies) >= HUB_COMPANIES}
    names = dict(store.db.execute("SELECT entity_id, name FROM entities").fetchall())
    hubs |= {e for e, name in names.items() if name in GENERIC}
    for subject, obj, _ in rows:
        find(subject)
        find(obj)
        if subject not in hubs and obj not in hubs:
            parent[find(subject)] = find(obj)
    groups = {}
    for entity in parent:
        if entity not in hubs:
            groups.setdefault(find(entity), []).append(entity)
    result = []
    for members in groups.values():
        members.sort(key=lambda e: (-degree.get(e, 0), names[e]))
        result.append(
            dict(entities=len(members), central=[names[e] for e in members[:3]], ids=members)
        )
    result.sort(key=lambda g: (-g["entities"], g["central"]))
    return result


def profile(store, name, *, sources=3) -> dict:
    """A company's relations by kind, each kept once with up to ``sources`` places it is
    stated: the community summary of one entity, written by the program from the table."""
    if type(name) is not str or not 1 <= len(name.strip()) <= 80:
        raise GraphError("GRAPH_QUERY_INVALID")
    ids = named(store.db, name)
    if not ids:
        return dict(name=name.strip(), sections=[])
    merged = {}
    for subject, predicate, obj, doc_id, location, company, quote, _, _ in _profile_rows(
        store.db, ids
    ):
        if subject in GENERIC or obj in GENERIC:
            continue  # stores built before graph-extract kept generic parties
        key = (predicate, subject, obj)
        entry = merged.setdefault(
            key, dict(subject=subject, predicate=predicate, object=obj, sources=[])
        )
        if len(entry["sources"]) < sources:
            entry["sources"].append(
                dict(doc_id=doc_id, location=location, company=company, quote=quote)
            )
    sections = []
    for predicate, title in PREDICATE_TITLES.items():
        items = [e for (p, _, _), e in merged.items() if p == predicate]
        if items:
            sections.append(dict(predicate=predicate, title=title, relations=items))
    return dict(name=name.strip(), sections=sections)
