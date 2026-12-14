"""Versioned design storage and durable debugger snapshots."""

from __future__ import annotations

import json
import threading
from copy import deepcopy


SCHEMA = """
CREATE TABLE IF NOT EXISTS workflow_designs (
    design_id TEXT PRIMARY KEY,
    revision TEXT NOT NULL,
    definition JSONB NOT NULL,
    defaults JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS workflow_design_versions (
    design_id TEXT NOT NULL,
    revision TEXT NOT NULL,
    definition JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (design_id, revision)
);
CREATE TABLE IF NOT EXISTS workflow_design_runs (
    run_id TEXT PRIMARY KEY,
    snapshot JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


class DesignConflict(ValueError):
    pass


class DesignerRepository:
    def __init__(self, dsn: str | None = None) -> None:
        self.dsn = dsn
        self.lock = threading.RLock()
        self.designs: dict[str, dict] = {}
        self.runs: dict[str, dict] = {}
        self.schema_ready = False

    def connection(self):
        import psycopg

        connection = psycopg.connect(self.dsn, autocommit=True, connect_timeout=3)
        try:
            with self.lock:
                if not self.schema_ready:
                    with connection.transaction():
                        for statement in SCHEMA.split(";"):
                            if statement.strip():
                                connection.execute(statement)
                    self.schema_ready = True
        except BaseException:
            connection.close()
            raise
        return connection

    def list_designs(self) -> list[dict]:
        if self.dsn is None:
            with self.lock:
                return deepcopy(list(self.designs.values()))
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT design_id, revision, definition, defaults FROM workflow_designs ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(id=row[0], revision=row[1], definition=row[2], defaults=row[3]) for row in rows]

    def get_design(self, design_id: str) -> dict:
        if self.dsn is None:
            with self.lock:
                if design_id not in self.designs:
                    raise KeyError("Design not found.")
                return deepcopy(self.designs[design_id])
        with self.connection() as connection:
            row = connection.execute(
                "SELECT revision, definition, defaults FROM workflow_designs WHERE design_id = %s", (design_id,)
            ).fetchone()
        if row is None:
            raise KeyError("Design not found.")
        return dict(id=design_id, revision=row[0], definition=row[1], defaults=row[2])

    def save_design(self, record: dict, expected_revision: str | None) -> dict:
        def check(previous):
            actual = previous["revision"] if previous else None
            if actual != expected_revision:
                raise DesignConflict("This design changed. Reload it before saving.")

        if self.dsn is None:
            with self.lock:
                check(self.designs.get(record["id"]))
                self.designs[record["id"]] = deepcopy(record)
                return deepcopy(record)
        with self.connection() as connection, connection.transaction():
            connection.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (record["id"],))
            row = connection.execute(
                "SELECT revision FROM workflow_designs WHERE design_id = %s FOR UPDATE", (record["id"],)
            ).fetchone()
            check({"revision": row[0]} if row else None)
            connection.execute(
                "INSERT INTO workflow_design_versions (design_id, revision, definition) VALUES (%s, %s, %s::jsonb) "
                "ON CONFLICT (design_id, revision) DO NOTHING",
                (record["id"], record["revision"], json.dumps(record["definition"])),
            )
            connection.execute(
                "INSERT INTO workflow_designs (design_id, revision, definition, defaults) VALUES (%s, %s, %s::jsonb, %s::jsonb) "
                "ON CONFLICT (design_id) DO UPDATE SET revision=EXCLUDED.revision, definition=EXCLUDED.definition, "
                "defaults=EXCLUDED.defaults, updated_at=now()",
                (record["id"], record["revision"], json.dumps(record["definition"]), json.dumps(record["defaults"])),
            )
        return deepcopy(record)

    def create_run(self, snapshot: dict) -> bool:
        """Reserve a run ID before launching its worker."""
        if self.dsn is None:
            with self.lock:
                if snapshot["run_id"] in self.runs:
                    return False
                self.runs[snapshot["run_id"]] = deepcopy(snapshot)
                return True
        with self.connection() as connection:
            cursor = connection.execute(
                "INSERT INTO workflow_design_runs (run_id, snapshot) VALUES (%s, %s::jsonb) "
                "ON CONFLICT (run_id) DO NOTHING",
                (snapshot["run_id"], json.dumps(snapshot)),
            )
            return cursor.rowcount == 1

    def save_run(self, snapshot: dict) -> None:
        if self.dsn is None:
            with self.lock:
                self.runs[snapshot["run_id"]] = deepcopy(snapshot)
            return
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO workflow_design_runs (run_id, snapshot) VALUES (%s, %s::jsonb) "
                "ON CONFLICT (run_id) DO UPDATE SET snapshot=EXCLUDED.snapshot, updated_at=now()",
                (snapshot["run_id"], json.dumps(snapshot)),
            )

    def get_run(self, run_id: str) -> dict:
        if self.dsn is None:
            with self.lock:
                if run_id not in self.runs:
                    raise KeyError("Run not found.")
                return deepcopy(self.runs[run_id])
        with self.connection() as connection:
            row = connection.execute("SELECT snapshot FROM workflow_design_runs WHERE run_id=%s", (run_id,)).fetchone()
        if row is None:
            raise KeyError("Run not found.")
        return row[0]
