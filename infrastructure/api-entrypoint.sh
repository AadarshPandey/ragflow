#!/usr/bin/env sh
set -eu

echo "[api-entrypoint] Running Alembic migrations with PostgreSQL advisory lock..."
python - <<'PY'
import os
import subprocess
import sys
import time
import psycopg

raw_url = os.environ.get("RAG_DATABASE_URL", "")
if not raw_url:
    print("[api-entrypoint] RAG_DATABASE_URL not set; skipping migrations", flush=True)
    sys.exit(0)

# Convert SQLAlchemy driver prefix to plain libpq URL for advisory lock connection
dsn = raw_url.replace("postgresql+psycopg://", "postgresql://", 1)
LOCK_KEY = 918273645123
max_wait_s = int(
    os.environ.get("RAG_DB_WAIT_TIMEOUT_S") or os.environ.get("DB_WAIT_TIMEOUT_S") or "60"
)
retry_interval_s = 2.0
deadline = time.monotonic() + max_wait_s

conn = None
attempt = 0
while True:
    attempt += 1
    try:
        conn = psycopg.connect(dsn, autocommit=True, connect_timeout=5)
        break
    except psycopg.OperationalError as exc:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(
                f"[api-entrypoint] PostgreSQL unavailable after {max_wait_s}s "
                f"({attempt} attempts): {exc}",
                file=sys.stderr,
                flush=True,
            )
            raise
        sleep_s = min(retry_interval_s, remaining)
        print(
            f"[api-entrypoint] Waiting for PostgreSQL (attempt {attempt}, "
            f"retrying in {sleep_s:.1f}s): {exc}",
            flush=True,
        )
        time.sleep(sleep_s)

with conn:
    with conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_lock(%s)", (LOCK_KEY,))
        try:
            subprocess.run(["alembic", "upgrade", "head"], check=True)
        finally:
            cur.execute("SELECT pg_advisory_unlock(%s)", (LOCK_KEY,))
PY

echo "[api-entrypoint] Launching Uvicorn..."
exec uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers "${UVICORN_WORKERS:-1}"
