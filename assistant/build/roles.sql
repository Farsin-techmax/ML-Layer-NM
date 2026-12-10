-- Database users for the PMS assistant. Run once, as the Postgres superuser, BEFORE schema.sql.
-- Passwords are passed in as psql variables (never stored in this file -- the repo is public):
--
--   psql -v ON_ERROR_STOP=1 -v builder_pw=... -v app_pw=... -f roles.sql
--
-- Two users, two jobs:
--   pms_builder  the Python build pipeline: owns the tables, loads and replaces data.
--   pms_app      the TypeScript API: may only READ. Even if the agent asked for a write,
--                the database itself would refuse.

-- CREATE ROLE has no "IF NOT EXISTS", and psql variables are not expanded inside DO blocks,
-- so build the statement with format() and run it with \gexec only when the role is missing.
SELECT format('CREATE ROLE pms_builder LOGIN PASSWORD %L', :'builder_pw')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'pms_builder') \gexec

SELECT format('CREATE ROLE pms_app LOGIN PASSWORD %L', :'app_pw')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'pms_app') \gexec

-- Belt and braces: every transaction pms_app opens is read-only by default,
-- on top of it only ever being GRANTed SELECT (see schema.sql).
ALTER ROLE pms_app     SET default_transaction_read_only = on;

-- Both users find the project's tables without writing "pms." everywhere.
ALTER ROLE pms_builder SET search_path = pms, public;
ALTER ROLE pms_app     SET search_path = pms, public;
