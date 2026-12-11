# PMS Assistant — data stores

An agentic layer over the PMS turn-up prediction project. Users ask about the docs (RAG), search and filter scored vehicle lists, and propose exports or tasks. A local LLM does the reasoning and all data stays on company machines.

This folder holds the local infrastructure. Inference (Ollama) runs on a separate GPU machine and is not started here.

## Services

| Service | Image | Host port | Role |
|---|---|---|---|
| PostgreSQL 17 + pgvector 0.8 | `pgvector/pgvector:pg17` | `127.0.0.1:5433` | Facts: build-pipeline tables, embeddings, full-text keyword index. The app only reads from it |
| MongoDB 8.0 | `mongo:8.0` | `127.0.0.1:27017` | Durable app writes: conversations, LangGraph checkpoints, action proposals, audit log, eval runs |
| Redis 8 (with search, JSON, Bloom, TimeSeries modules) | `redis:8` | `127.0.0.1:6379` | Fast, temporary state: semantic and exact answer caches, session memory, and later a job queue |

Each store has one responsibility: facts in Postgres, durable writes in Mongo, short-lived state in Redis.

## First-time setup

```powershell
copy assistant\.env.example assistant\.env      # then set real passwords in assistant\.env
docker compose -f assistant/docker-compose.yaml up -d --wait
```

`assistant/.env` is git-ignored. Never commit credentials: the repository is public.

## Database schema

`assistant/build/roles.sql` creates the two Postgres users. `assistant/build/schema.sql` creates the `pms` schema: tables, partitions, the `vehicle_matrix` view and the grants. Both files are safe to re-run.

```bash
# from the repo root, Git Bash, with the stack running
set -a; . assistant/.env; set +a
docker exec -i -e BPW="$PMS_BUILDER_PASSWORD" -e APW="$PMS_APP_PASSWORD" pms-postgres \
  sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -q -v ON_ERROR_STOP=1 -v builder_pw="$BPW" -v app_pw="$APW" -f -' < assistant/build/roles.sql
docker exec -i pms-postgres \
  sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -q -v ON_ERROR_STOP=1 -f -' < assistant/build/schema.sql
```

| User | Used by | Can |
|---|---|---|
| `pms_builder` | Python build pipeline | Own the tables, load and replace data |
| `pms_app` | TypeScript API | Read only: granted `SELECT` only, and every transaction is read-only by default |

## Daily use

```powershell
docker compose -f assistant/docker-compose.yaml up -d --wait   # start; returns once all health checks pass
docker compose -f assistant/docker-compose.yaml ps             # status
docker compose -f assistant/docker-compose.yaml stop           # stop and keep the data
docker compose -f assistant/docker-compose.yaml down -v        # remove everything, INCLUDING the data volumes
```

## Design notes

- **Ports are published on `127.0.0.1` only.** Docker's usual `"5432:5432"` form listens on every network interface, and these stores will hold customer data.
- **Postgres uses host port 5433**, because 5432 is taken by a native PostgreSQL install on the dev laptop.
- **Memory limits:** Postgres 1 GB, Mongo 1 GB (WiredTiger cache capped at 0.5 GB), Redis 384 MB (`maxmemory` 256 MB). Without the cap, WiredTiger sizes its cache from the host's RAM rather than the container limit.
- **Redis eviction is `volatile-lru`.** Only keys with a TTL (caches, sessions) can be evicted. Queue keys carry no TTL and are never evicted, which a job queue requires.
- **The Redis `command` must start with `redis-server`.** The image's entrypoint only loads its bundled modules in that case. A `sh -c` wrapper silently starts Redis without `FT.SEARCH`.
- **Data lives in named Docker volumes** (`pg_data`, `mongo_data`, `redis_data`), not in the repository folder.
