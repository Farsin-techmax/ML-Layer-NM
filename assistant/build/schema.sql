-- PMS assistant -- Postgres schema (the "facts store").
-- Run as the Postgres superuser AFTER roles.sql:
--
--   psql -v ON_ERROR_STOP=1 -f schema.sql
--
-- Safe to re-run: everything is CREATE ... IF NOT EXISTS / CREATE OR REPLACE.
-- Tables are owned by pms_builder (the Python build); pms_app (the API) can only read.
--
-- Design decisions (agreed 2026-12-02/03):
--   * One row = one car expected for one milestone in one quarter. Unique by (milestone, quarter, VIN):
--     VIN, because a resold car gets a new Vehicle_Key but keeps its VIN.
--   * target_flag      = came in for the milestone within the STRICT quarter (the headline metric;
--                        matches the D' training label).
--     came_in_by_45d   = came in between quarter start and quarter end + 45 days (business view only).
--   * The two model families are kept on ONE row per car, with on_production_list / on_dprime_list,
--     so the truth (target_flag) is stored once and both models are judged against it.
--   * Scores live in their own table (store narrow) and are shown side by side by a view (present wide).
--   * The 1/0 prediction is never stored: the view computes prob >= threshold from model_registry,
--     so changing a threshold can never leave stale flags behind.
--   * Model features differ by family and milestone (99-212 columns), so they are stored as JSONB
--     next to typed core columns.
--   * Big tables are partitioned by milestone: a 30k query only ever touches the 30k partition.

CREATE EXTENSION IF NOT EXISTS vector;                       -- pgvector, for doc embeddings
CREATE SCHEMA IF NOT EXISTS pms AUTHORIZATION pms_builder;

SET ROLE pms_builder;                                        -- everything below is owned by the builder
SET search_path = pms, public;                               -- public holds the pgvector type and operators

-- ---------------------------------------------------------------------------------------------
-- Domains: reusable column types that carry their own rules.
-- serve_quarter is the assistant's scope guard, enforced by the database itself:
-- a row for any quarter other than 2026 Q1-Q3 cannot be stored.
-- ---------------------------------------------------------------------------------------------
DO $$ BEGIN
  CREATE DOMAIN milestone_km AS smallint
    CHECK (VALUE BETWEEN 20 AND 100 AND VALUE % 10 = 0);
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
  CREATE DOMAIN serve_quarter AS text
    CHECK (VALUE IN ('2026Q1', '2026Q2', '2026Q3'));
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
  CREATE DOMAIN quarter_code AS text
    CHECK (VALUE ~ '^[0-9]{4}Q[1-4]$');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
  CREATE DOMAIN model_family AS text
    CHECK (VALUE IN ('production_nn', 'dprime_tree'));
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
  CREATE DOMAIN flag01 AS smallint
    CHECK (VALUE IN (0, 1));
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

-- ---------------------------------------------------------------------------------------------
-- model_registry: one row = one trained model.
-- 9 production NNs, 27 D' tree seeds, 9 D' seed-averaged "serving" models.
-- ---------------------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_registry (
  model_id          text PRIMARY KEY,                      -- e.g. production_nn_30k, dprime_tree_30k_s7, dprime_tree_30k_avg
  family            model_family NOT NULL,
  milestone         milestone_km NOT NULL,
  seed              integer,                               -- NULL for a seed-averaged model
  role              text NOT NULL CHECK (role IN ('seed', 'serving')),
  status            text NOT NULL CHECK (status IN ('delivered', 'candidate')),
  threshold         real CHECK (threshold BETWEEN 0 AND 1),
  threshold_source  text,                                  -- where the threshold came from, in words
  trained_through   date NOT NULL,                         -- last day of training data
  file_path         text,                                  -- model file on disk (files stay out of the DB)
  file_sha256       char(64),                              -- proves which exact file produced the scores
  n_features        integer,
  feature_list      jsonb,
  metrics           jsonb,
  notes             text,
  UNIQUE (model_id, milestone),                            -- lets model_scores check model and milestone agree
  CHECK (role = 'seed' OR threshold IS NOT NULL)           -- a serving model must have a threshold
);
-- Exactly one serving model per family x milestone ("which model is live" is data, not code).
CREATE UNIQUE INDEX IF NOT EXISTS model_registry_one_serving
  ON model_registry (family, milestone) WHERE role = 'serving';

-- ---------------------------------------------------------------------------------------------
-- expected_vehicles: one row = one car expected for one milestone in one 2026 quarter.
-- ---------------------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS expected_vehicles (
  milestone            milestone_km  NOT NULL,
  quarter              serve_quarter NOT NULL,
  vin                  text NOT NULL CHECK (vin <> ''),
  vehicle_key          text,                               -- current key (secondary id)
  vehicle_keys         text[],                             -- every key this VIN has had (resale rule)
  on_production_list   boolean NOT NULL DEFAULT false,
  on_dprime_list       boolean NOT NULL DEFAULT false,
  production_due_date  date,                               -- production's projected due date
  dprime_burn_date     date,                               -- D' due-date legs
  dprime_last6_date    date,
  dprime_avg_date      date,
  dprime_n_legs        smallint,
  target_flag          flag01 NOT NULL,                    -- came in within the strict quarter
  came_in_by_45d       flag01 NOT NULL,                    -- came in by quarter end + 45 days
  came_in_date         date,                               -- proof: the visit that set the flag
  came_in_wip_no       text,
  features_production  jsonb,
  features_dprime      jsonb,
  PRIMARY KEY (milestone, quarter, vin),
  CHECK (on_production_list OR on_dprime_list),            -- every row belongs to at least one list
  CHECK (target_flag = 0 OR came_in_by_45d = 1),           -- in the quarter implies within the +45 window
  CHECK (came_in_by_45d = 0 OR came_in_date IS NOT NULL),  -- a 1 always has its proof visit
  CHECK (NOT on_production_list OR features_production IS NOT NULL),
  CHECK (NOT on_dprime_list     OR features_dprime     IS NOT NULL)
) PARTITION BY LIST (milestone);

CREATE INDEX IF NOT EXISTS expected_vehicles_vin ON expected_vehicles (vin);

-- ---------------------------------------------------------------------------------------------
-- model_scores: one row = one model's score for one car in one quarter.
-- The composite foreign keys make the database refuse a score for a car that is not on the list,
-- or a 30k model's score filed under 40k.
-- ---------------------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_scores (
  model_id   text          NOT NULL,
  milestone  milestone_km  NOT NULL,
  quarter    serve_quarter NOT NULL,
  vin        text          NOT NULL,
  prob       real          NOT NULL CHECK (prob BETWEEN 0 AND 1),   -- catches logits stored by mistake
  reasons    jsonb,                                                 -- top SHAP features and values
  PRIMARY KEY (model_id, milestone, quarter, vin),
  FOREIGN KEY (model_id, milestone)     REFERENCES model_registry (model_id, milestone),
  FOREIGN KEY (milestone, quarter, vin) REFERENCES expected_vehicles (milestone, quarter, vin)
) PARTITION BY LIST (milestone);

CREATE INDEX IF NOT EXISTS model_scores_rank ON model_scores (model_id, quarter, prob DESC);

-- ---------------------------------------------------------------------------------------------
-- service_visits: one row = one service visit (the evidence behind every flag).
-- Not unique on wip_no: the raw history has duplicate same-day lines for one job.
-- ---------------------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS service_visits (
  visit_id       bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  vin            text,
  vehicle_key    text NOT NULL,
  vehicle_magic  text,                                     -- bridge id used by the Appointments file
  wip_no         text,
  service_date   date NOT NULL,                            -- parsed by date_utils.parse_dates()
  service_code   text,
  service_num    smallint NOT NULL,                        -- features.resolve_service_num(); 0 = non-PMS
  description    text,
  mileage        integer,
  branch         text,
  source_file    text NOT NULL                             -- which history file the row came from
);
CREATE INDEX IF NOT EXISTS service_visits_vin_date ON service_visits (vin, service_date);
CREATE INDEX IF NOT EXISTS service_visits_key      ON service_visits (vehicle_key);
CREATE INDEX IF NOT EXISTS service_visits_wip      ON service_visits (wip_no);

-- ---------------------------------------------------------------------------------------------
-- training_rows: one row = one car in one training quarter, per model family.
-- Stored exactly as each model was trained -- labels are NOT recomputed. Reference only.
-- ---------------------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS training_rows (
  family       model_family NOT NULL,
  milestone    milestone_km NOT NULL,
  due_quarter  quarter_code NOT NULL CHECK (due_quarter <= '2025Q4'),   -- training ends 2025 Q4
  vin          text NOT NULL,
  label        flag01 NOT NULL,                            -- that family's own training label
  due_date     date,
  features     jsonb NOT NULL,
  PRIMARY KEY (family, milestone, due_quarter, vin)
) PARTITION BY LIST (milestone);

-- ---------------------------------------------------------------------------------------------
-- caveats: one row = one warning the agent must show when it applies. NULL = applies to all.
-- ---------------------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS caveats (
  caveat_id  integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  family     model_family,
  milestone  milestone_km,
  quarter    serve_quarter,
  severity   text NOT NULL CHECK (severity IN ('info', 'warning', 'critical')),
  text       text NOT NULL,
  source     text                                          -- doc section the caveat comes from
);

-- ---------------------------------------------------------------------------------------------
-- doc_chunks: one row = one passage of one document (the RAG store).
-- tsv is computed by Postgres for keyword search; embedding is filled later by the GPU machine.
-- ---------------------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS doc_chunks (
  chunk_id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  source_file      text NOT NULL,
  chunk_no         integer NOT NULL,
  heading_path     text,                                   -- e.g. "Production rollout > Q3 2026 outcomes"
  status           text NOT NULL CHECK (status IN ('current', 'superseded', 'experiment')),
  doc_date         date,
  content          text NOT NULL,
  token_count      integer,
  tsv              tsvector GENERATED ALWAYS AS
                     (to_tsvector('english', coalesce(heading_path, '') || ' ' || content)) STORED,
  embedding        vector(768),                            -- 768 = nomic-embed-text; NULL until embedded
  embedding_model  text,
  UNIQUE (source_file, chunk_no)
);
CREATE INDEX IF NOT EXISTS doc_chunks_tsv       ON doc_chunks USING gin  (tsv);
CREATE INDEX IF NOT EXISTS doc_chunks_embedding ON doc_chunks USING hnsw (embedding vector_cosine_ops);

-- ---------------------------------------------------------------------------------------------
-- Partitions: one per milestone for the three big tables.
-- ---------------------------------------------------------------------------------------------
DO $$
DECLARE
  m int;
  t text;
BEGIN
  FOREACH t IN ARRAY ARRAY['expected_vehicles', 'model_scores', 'training_rows'] LOOP
    FOR m IN 20..100 BY 10 LOOP
      EXECUTE format('CREATE TABLE IF NOT EXISTS %I PARTITION OF %I FOR VALUES IN (%s)',
                     t || '_' || m || 'k', t, m);
    END LOOP;
  END LOOP;
END $$;

-- ---------------------------------------------------------------------------------------------
-- vehicle_matrix: the side-by-side "matrix" view (present wide).
-- Flags are computed here from each serving model's threshold -- never stored.
-- ---------------------------------------------------------------------------------------------
CREATE OR REPLACE VIEW vehicle_matrix AS
SELECT
  e.milestone, e.quarter, e.vin, e.vehicle_key,
  e.on_production_list, e.on_dprime_list,
  e.target_flag, e.came_in_by_45d, e.came_in_date, e.came_in_wip_no,
  p.prob                          AS production_prob,
  (p.prob >= rp.threshold)::int   AS production_flag,
  d.prob                          AS dprime_prob,
  (d.prob >= rd.threshold)::int   AS dprime_flag
FROM expected_vehicles e
LEFT JOIN model_registry rp
       ON rp.family = 'production_nn' AND rp.milestone = e.milestone AND rp.role = 'serving'
LEFT JOIN model_scores p
       ON p.model_id = rp.model_id AND p.milestone = e.milestone AND p.quarter = e.quarter AND p.vin = e.vin
LEFT JOIN model_registry rd
       ON rd.family = 'dprime_tree' AND rd.milestone = e.milestone AND rd.role = 'serving'
LEFT JOIN model_scores d
       ON d.model_id = rd.model_id AND d.milestone = e.milestone AND d.quarter = e.quarter AND d.vin = e.vin;

-- ---------------------------------------------------------------------------------------------
-- Permissions: the API user can read everything in the schema and nothing else.
-- Default privileges cover tables the builder creates later, too.
-- ---------------------------------------------------------------------------------------------
GRANT USAGE  ON SCHEMA pms TO pms_app;
GRANT SELECT ON ALL TABLES IN SCHEMA pms TO pms_app;
ALTER DEFAULT PRIVILEGES FOR ROLE pms_builder IN SCHEMA pms GRANT SELECT ON TABLES TO pms_app;

RESET ROLE;
