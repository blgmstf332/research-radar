-- ResearchRadar V6/V8 PostgreSQL Migration

BEGIN;

-- 1. Keyword katalog tablosu
CREATE TABLE IF NOT EXISTS public.keywords (
    keyword_id TEXT PRIMARY KEY,
    keyword_name TEXT NOT NULL,
    catalog_works_count BIGINT,
    sampling_band TEXT
);

-- 2. Keyword yillik yayin sayilari
CREATE TABLE IF NOT EXISTS public.keyword_year_counts (
    keyword_id TEXT NOT NULL,
    year INTEGER NOT NULL,
    publication_count BIGINT NOT NULL
        CHECK (publication_count >= 0),
    source TEXT,
    publication_types TEXT,

    PRIMARY KEY (keyword_id, year),

    FOREIGN KEY (keyword_id)
        REFERENCES public.keywords(keyword_id)
);

-- Yila gore sorgulari hizlandirmak icin index
CREATE INDEX IF NOT EXISTS idx_keyword_counts_year
    ON public.keyword_year_counts(year);

-- 3. Guncel Topic ozellikleri
CREATE TABLE IF NOT EXISTS public.topic_year_features (
    topic_id TEXT NOT NULL,
    topic_name TEXT NOT NULL,
    domain TEXT,
    field TEXT,
    subfield TEXT,
    year INTEGER NOT NULL,

    publication_count BIGINT NOT NULL
        CHECK (publication_count >= 0),
    retrieved_at_utc TIMESTAMPTZ,

    prev_year_count BIGINT,
    count_2y_ago BIGINT,
    count_3y_ago BIGINT,

    growth_1y_pct DOUBLE PRECISION,
    growth_2y_pct DOUBLE PRECISION,
    growth_3y_pct DOUBLE PRECISION,
    growth_acceleration DOUBLE PRECISION,
    growth_stability DOUBLE PRECISION,

    citation_sample_size INTEGER,
    citation_velocity_1y DOUBLE PRECISION,
    citation_velocity_median DOUBLE PRECISION,
    early_citation_mean DOUBLE PRECISION,

    PRIMARY KEY (topic_id, year),

    FOREIGN KEY (topic_id, year)
        REFERENCES public.topic_year_counts(topic_id, year)
);


-- 4. V6 Topic atif ozellikleri
CREATE TABLE IF NOT EXISTS public.topic_year_citations (
    topic_id TEXT NOT NULL,
    year INTEGER NOT NULL,

    citation_sample_size INTEGER
        CHECK (citation_sample_size >= 0),
    citation_velocity_1y DOUBLE PRECISION,
    citation_velocity_median DOUBLE PRECISION,
    early_citation_mean DOUBLE PRECISION,

    PRIMARY KEY (topic_id, year),

    FOREIGN KEY (topic_id, year)
        REFERENCES public.topic_year_counts(topic_id, year)
);


-- Topic ozellik ve atif indeksleri
CREATE INDEX IF NOT EXISTS idx_topic_features_year
    ON public.topic_year_features(year);

CREATE INDEX IF NOT EXISTS idx_topic_citations_year
    ON public.topic_year_citations(year);

-- 5. Keyword yillik atif ozellikleri
CREATE TABLE IF NOT EXISTS public.keyword_year_features (
    keyword_id TEXT NOT NULL,
    keyword_name TEXT NOT NULL,
    sampling_band TEXT,
    year INTEGER NOT NULL,

    publication_count BIGINT NOT NULL
        CHECK (publication_count >= 0),

    citation_sample_size INTEGER
        CHECK (citation_sample_size >= 0),

    citation_velocity_1y DOUBLE PRECISION,
    citation_velocity_median DOUBLE PRECISION,
    early_citation_mean DOUBLE PRECISION,

    citation_works_sampled INTEGER,
    citation_retracted_excluded INTEGER,
    citation_missing_history INTEGER,
    citation_source_method TEXT,

    PRIMARY KEY (keyword_id, year),

    FOREIGN KEY (keyword_id, year)
        REFERENCES public.keyword_year_counts(keyword_id, year)
);

CREATE INDEX IF NOT EXISTS idx_keyword_features_year
    ON public.keyword_year_features(year);

-- 6. V6 Topic model tahminleri
CREATE TABLE IF NOT EXISTS public.topic_predictions_v6 (
    topic_id TEXT NOT NULL,
    topic_name TEXT NOT NULL,
    domain TEXT,
    field TEXT,

    year INTEGER NOT NULL,
    prediction_year INTEGER NOT NULL DEFAULT 2026,

    growth_3y_pct DOUBLE PRECISION,
    expert TEXT,

    score DOUBLE PRECISION
        CHECK (score BETWEEN 0 AND 1),

    prediction SMALLINT
        CHECK (prediction IN (0, 1)),

    status TEXT NOT NULL,

    PRIMARY KEY (topic_id, year, prediction_year),

    FOREIGN KEY (topic_id, year)
        REFERENCES public.topic_year_counts(topic_id, year),

    CHECK (prediction_year > year)
);

-- V6 tahmin sorgulari icin indeks
CREATE INDEX IF NOT EXISTS idx_topic_predictions_v6_score
    ON public.topic_predictions_v6(prediction_year, score DESC);

-- 7. V7 Keyword model tahminleri
CREATE TABLE IF NOT EXISTS public.keyword_predictions_v7 (
    keyword_id TEXT NOT NULL,
    keyword_name TEXT NOT NULL,
    sampling_band TEXT,

    feature_year INTEGER NOT NULL,
    prediction_year INTEGER NOT NULL,

    publication_count_2024 BIGINT
        CHECK (publication_count_2024 >= 0),
    publication_count_2025 BIGINT
        CHECK (publication_count_2025 >= 0),

    growth_2025_pct DOUBLE PRECISION,

    citation_sample_size INTEGER
        CHECK (citation_sample_size >= 0),
    citation_velocity_1y DOUBLE PRECISION,
    citation_velocity_median DOUBLE PRECISION,
    early_citation_mean DOUBLE PRECISION,

    model_score DOUBLE PRECISION NOT NULL
        CHECK (model_score BETWEEN 0 AND 1),

    strong_candidate_050 BOOLEAN,
    watch_candidate_0375 BOOLEAN,

    score_type TEXT,
    model_version TEXT,

    PRIMARY KEY (
        keyword_id, feature_year, prediction_year
    ),

    FOREIGN KEY (keyword_id, feature_year)
        REFERENCES public.keyword_year_counts(keyword_id, year),

    CHECK (prediction_year > feature_year)
);

-- V7 tahmin siralamasi icin indeks
CREATE INDEX IF NOT EXISTS idx_keyword_predictions_v7_score
    ON public.keyword_predictions_v7(
        prediction_year, model_score DESC
    );

-- 8. V8 Keyword model tahminleri
CREATE TABLE IF NOT EXISTS public.keyword_predictions_v8 (
    keyword_id TEXT NOT NULL,
    keyword_name TEXT NOT NULL,
    sampling_band TEXT,

    year INTEGER NOT NULL,
    prediction_year INTEGER NOT NULL DEFAULT 2026,

    publication_count BIGINT NOT NULL
        CHECK (publication_count >= 0),

    log_publication_count DOUBLE PRECISION,

    growth_1y_pct DOUBLE PRECISION,
    growth_2y_pct DOUBLE PRECISION,
    growth_3y_pct DOUBLE PRECISION,
    growth_acceleration DOUBLE PRECISION,
    growth_stability DOUBLE PRECISION,

    publication_count_cite BIGINT,
    citation_sample_size INTEGER
        CHECK (citation_sample_size >= 0),

    citation_velocity_1y DOUBLE PRECISION,
    citation_velocity_median DOUBLE PRECISION,
    early_citation_mean DOUBLE PRECISION,

    prior_peak DOUBLE PRECISION,
    required_next_count DOUBLE PRECISION,
    previous_count DOUBLE PRECISION,

    peak_gap_pct DOUBLE PRECISION,
    trend_log_slope DOUBLE PRECISION,
    trend_log_residual DOUBLE PRECISION,
    trend_positive_fraction DOUBLE PRECISION,
    recent_vs_prior_pct DOUBLE PRECISION,

    citation_mean_median_gap DOUBLE PRECISION,
    citation_coverage DOUBLE PRECISION,
    early_to_next_citation_ratio DOUBLE PRECISION,

    model_score DOUBLE PRECISION NOT NULL
        CHECK (model_score BETWEEN 0 AND 1),

    PRIMARY KEY (keyword_id, year, prediction_year),

    FOREIGN KEY (keyword_id, year)
        REFERENCES public.keyword_year_counts(keyword_id, year),

    CHECK (prediction_year > year)
);

-- V8 tahmin siralamasi icin indeks
CREATE INDEX IF NOT EXISTS idx_keyword_predictions_v8_score
    ON public.keyword_predictions_v8(
        prediction_year, model_score DESC
    );

COMMIT;