"""Postgres access for the build pipeline -- the only module that knows how to reach the database.

Three things, each one idea:
  connect()          open a connection as pms_builder (writes) or pms_app (read-only), credentials
                     read from assistant/.env so no password ever appears in code.
  stage()            run one build stage as ONE transaction: it either completes or leaves the
                     tables exactly as they were. Never half-loaded.
  copy_dataframe()   bulk-load a DataFrame with Postgres COPY. One streamed command instead of one
                     INSERT per row -- hundreds of thousands of rows in seconds.

Self-test from the repo root (with the Docker stack running):
    $env:PYTHONPATH = "."
    python assistant/build/db.py
"""
import io
import time
from contextlib import contextmanager

import psycopg

from config import ENV_FILE

ROLES = {"builder": ("pms_builder", "PMS_BUILDER_PASSWORD"),
         "app": ("pms_app", "PMS_APP_PASSWORD")}


def read_env(path=ENV_FILE):
    """Parse KEY=VALUE lines; ignore blanks and # comments. No extra dependency needed."""
    env = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip()
    return env


def connect(role="builder"):
    """A new connection. Postgres is published on 127.0.0.1 only, so this works from this laptop only."""
    env = read_env()
    user, password_key = ROLES[role]
    return psycopg.connect(
        host="127.0.0.1",
        port=int(env.get("POSTGRES_PORT", 5433)),
        dbname=env["POSTGRES_DB"],
        user=user,
        password=env[password_key],
        application_name=f"pms-build:{role}",   # shows up in pg_stat_activity -- handy when debugging
    )


@contextmanager
def stage(conn, name):
    """Run a block as one transaction and time it.

    with stage(conn, "visits") as cur:
        cur.execute("TRUNCATE service_visits")
        copy_dataframe(cur, ...)
    -> COMMIT if the block finishes, ROLLBACK if anything inside raises (the error is re-raised).
    """
    started = time.perf_counter()
    print(f"[{name}] start")
    with conn.transaction():
        with conn.cursor() as cur:
            yield cur
    print(f"[{name}] committed in {time.perf_counter() - started:.1f}s")


def copy_dataframe(cur, table, df, columns=None):
    """Bulk-load df into table with COPY ... FROM STDIN (CSV).

    Values must already be clean: dates as ISO 'YYYY-MM-DD' strings or datetime.date, JSON columns as
    JSON text, missing values as NaN/None (an empty unquoted CSV field is NULL). Returns rows sent.
    """
    columns = list(columns or df.columns)
    buffer = io.StringIO()
    df[columns].to_csv(buffer, index=False, header=False)
    buffer.seek(0)
    column_list = ", ".join(f'"{c}"' for c in columns)
    with cur.copy(f"COPY {table} ({column_list}) FROM STDIN WITH (FORMAT csv)") as copy:
        while chunk := buffer.read(1 << 20):   # stream 1 MB at a time
            copy.write(chunk)
    return len(df)


def _self_test():
    with connect("builder") as conn:
        row = conn.execute("SELECT current_user, current_setting('search_path'), "
                           "(SELECT count(*) FROM pg_tables WHERE schemaname = 'pms')").fetchone()
        print(f"builder: connected as {row[0]} | search_path {row[1]} | tables in pms: {row[2]}")
    with connect("app") as conn:
        row = conn.execute("SELECT current_user, current_setting('transaction_read_only')").fetchone()
        print(f"app:     connected as {row[0]} | read-only transaction: {row[1]}")


if __name__ == "__main__":
    _self_test()
