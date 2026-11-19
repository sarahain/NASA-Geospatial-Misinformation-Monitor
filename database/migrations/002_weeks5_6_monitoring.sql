-- 002 (Weeks 5-6): posts, claim categories, NASA/USGS observations, evidence,
-- verification results, ingestion jobs and manual review.
-- Raw source payloads are kept separate from normalized rows (raw_payload JSONB)
-- so normalisation can be re-run without re-downloading. All statements are
-- idempotent; apply with:  python src/db_store.py migrate
CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version    TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Social-media posts. post text is real user content: keep this database private.
CREATE TABLE IF NOT EXISTS posts (
    post_id        TEXT PRIMARY KEY,                -- platform's own ID (dedupe key)
    platform       TEXT NOT NULL DEFAULT 'X',
    text           TEXT,
    created_at     TIMESTAMPTZ,
    lang           TEXT,
    collected_at   TIMESTAMPTZ DEFAULT now(),
    source_query   TEXT,
    raw_payload    JSONB
);
CREATE INDEX IF NOT EXISTS idx_posts_created ON posts (created_at);

CREATE TABLE IF NOT EXISTS claim_categories (
    category        TEXT PRIMARY KEY,
    status          TEXT,          -- implemented | partial | planned
    verifiable_with TEXT[]
);

CREATE TABLE IF NOT EXISTS post_claims (
    claim_id           TEXT PRIMARY KEY,           -- = post_id for one claim per post
    post_id            TEXT REFERENCES posts(post_id),
    category           TEXT REFERENCES claim_categories(category),
    claim_relevance    TEXT,
    llm_category       TEXT,
    event_date         DATE,
    date_method        TEXT,
    date_uncertainty_days INTEGER,
    location_text      TEXT,
    latitude           DOUBLE PRECISION,
    longitude          DOUBLE PRECISION,
    location_confidence DOUBLE PRECISION,
    geom               GEOGRAPHY(POINT, 4326),
    classifier_version TEXT
);
CREATE INDEX IF NOT EXISTS idx_post_claims_geom ON post_claims USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_post_claims_cat_date ON post_claims (category, event_date);

CREATE TABLE IF NOT EXISTS nasa_observations (
    detection_key  TEXT PRIMARY KEY,               -- lat|lon|date|time|satellite|product
    product        TEXT NOT NULL,
    satellite      TEXT,
    instrument     TEXT,
    acq_date       DATE,
    acq_time       TEXT,
    acquired_at    TIMESTAMPTZ,
    latitude       DOUBLE PRECISION,
    longitude      DOUBLE PRECISION,
    frp            DOUBLE PRECISION,
    confidence     TEXT,
    daynight       TEXT,
    geom           GEOGRAPHY(POINT, 4326),
    retrieved_at   TIMESTAMPTZ,
    raw_payload    JSONB
);
CREATE INDEX IF NOT EXISTS idx_nasa_obs_geom ON nasa_observations USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_nasa_obs_date ON nasa_observations (acq_date);

CREATE TABLE IF NOT EXISTS usgs_stations (
    monitoring_location_id TEXT PRIMARY KEY,       -- e.g. USGS-01403060
    agency_code            TEXT,
    name                   TEXT,
    site_type_code         TEXT,
    state_name             TEXT,
    county_name            TEXT,
    hydrologic_unit_code   TEXT,
    drainage_area_sq_mi    DOUBLE PRECISION,
    latitude               DOUBLE PRECISION,
    longitude              DOUBLE PRECISION,
    geom                   GEOGRAPHY(POINT, 4326),
    source_url             TEXT,
    retrieved_at           TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_usgs_stations_geom ON usgs_stations USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_usgs_stations_huc ON usgs_stations (hydrologic_unit_code);

CREATE TABLE IF NOT EXISTS usgs_time_series (
    time_series_id         TEXT PRIMARY KEY,
    monitoring_location_id TEXT REFERENCES usgs_stations(monitoring_location_id),
    parameter_code         TEXT,
    statistic_id           TEXT,
    unit_of_measure        TEXT,
    begin_time             TIMESTAMPTZ,
    end_time               TIMESTAMPTZ,
    is_primary             TEXT,
    last_modified          TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_usgs_ts_station ON usgs_time_series (monitoring_location_id, parameter_code);

-- Continuous values have an instant (obs_time); daily values a local calendar
-- date (obs_date) and NULL obs_time -- the two are never conflated.
CREATE TABLE IF NOT EXISTS usgs_observations (
    observation_id         TEXT PRIMARY KEY,        -- USGS feature id
    collection             TEXT NOT NULL,           -- continuous | daily | latest-*
    time_kind              TEXT NOT NULL CHECK (time_kind IN ('instant', 'daily')),
    time_series_id         TEXT,
    monitoring_location_id TEXT,
    parameter_code         TEXT,
    statistic_id           TEXT,
    obs_time               TIMESTAMPTZ,
    obs_date               DATE,
    value                  DOUBLE PRECISION,
    unit_of_measure        TEXT,
    approval_status        TEXT,
    qualifier              TEXT,
    last_modified          TIMESTAMPTZ,
    retrieved_at           TIMESTAMPTZ,
    UNIQUE (time_series_id, obs_time, obs_date)
);
CREATE INDEX IF NOT EXISTS idx_usgs_obs_station_time ON usgs_observations (monitoring_location_id, parameter_code, obs_time);
CREATE INDEX IF NOT EXISTS idx_usgs_obs_station_date ON usgs_observations (monitoring_location_id, parameter_code, obs_date);

CREATE TABLE IF NOT EXISTS verification_results (
    result_id          BIGSERIAL PRIMARY KEY,
    claim_id           TEXT NOT NULL,
    verdict            TEXT NOT NULL CHECK (verdict IN ('Supported', 'Contradicted', 'Inconclusive',
                                    'Insufficient evidence', 'Not verifiable using integrated sources')),
    category           TEXT,
    scientific_sources TEXT,
    distance_km        DOUBLE PRECISION,
    temporal_difference_hours DOUBLE PRECISION,
    uncertainty        TEXT,
    explanation        TEXT,
    limitations        JSONB,
    evidence           JSONB,
    model_version      TEXT NOT NULL,
    processed_at       TIMESTAMPTZ NOT NULL,
    UNIQUE (claim_id, model_version, processed_at)
);
CREATE INDEX IF NOT EXISTS idx_verif_claim ON verification_results (claim_id);

CREATE TABLE IF NOT EXISTS evidence_observations (
    result_id      BIGINT REFERENCES verification_results(result_id) ON DELETE CASCADE,
    source         TEXT NOT NULL,         -- usgs | nasa_firms
    observation_id TEXT NOT NULL,
    PRIMARY KEY (result_id, source, observation_id)
);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    job_id           BIGSERIAL PRIMARY KEY,
    job              TEXT NOT NULL,       -- e.g. usgs-continuous:New Jersey
    status           TEXT NOT NULL,
    started_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    records_new      INTEGER,
    records_total    INTEGER,
    last_observation TEXT,
    error            TEXT
);
CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_job ON ingestion_jobs (job, started_at DESC);

-- Manual review never overwrites automated results or original labels.
CREATE TABLE IF NOT EXISTS manual_reviews (
    review_id        BIGSERIAL PRIMARY KEY,
    claim_id         TEXT NOT NULL,
    reviewer         TEXT,
    reviewer_verdict TEXT,
    reviewer_note    TEXT,
    reviewed_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
