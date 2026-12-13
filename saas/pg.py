"""Per-app PostgreSQL databases on the worker's shared server.

Synchronous psycopg calls; the service runs them in a thread and never inside a
SQLite transaction. Apps only ever receive their own role's credentials."""
import secrets

import psycopg
from psycopg import sql


class Postgres:
    """Administrative connection settings. Never exposed to tenant containers."""

    def __init__(self, host: str, port: int, user: str, password: str, dbname: str = "postgres"):
        self.params = dict(host=host, port=port, user=user, password=password, dbname=dbname,
                           connect_timeout=5, autocommit=True)

    def _connect(self, dbname: str | None = None):
        params = dict(self.params)
        if dbname:
            params["dbname"] = dbname
        return psycopg.connect(**params)

    def provision(self, key: str) -> dict:
        """Create a login role and an owned database named after the app ID."""
        name = "pm_" + key
        password = secrets.token_urlsafe(24)
        with self._connect() as conn:
            exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (name,)).fetchone()
            if exists:
                conn.execute(sql.SQL("ALTER ROLE {} LOGIN PASSWORD {}").format(
                    sql.Identifier(name), sql.Literal(password)))
            else:
                conn.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                    sql.Identifier(name), sql.Literal(password)))
            if not conn.execute("SELECT 1 FROM pg_database WHERE datname=%s", (name,)).fetchone():
                conn.execute(sql.SQL("CREATE DATABASE {} OWNER {}").format(
                    sql.Identifier(name), sql.Identifier(name)))
            conn.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC").format(sql.Identifier(name)))
        with self._connect(name) as conn:
            conn.execute(sql.SQL("GRANT ALL ON SCHEMA public TO {}").format(sql.Identifier(name)))
            try:
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            except psycopg.Error:
                pass  # pgvector is optional
        return dict(db_name=name, username=name, password=password)

    def drop(self, db_name: str, username: str) -> None:
        """Remove a database created by provision(). Imported databases are never dropped."""
        with self._connect() as conn:
            conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(db_name)))
            conn.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(username)))
