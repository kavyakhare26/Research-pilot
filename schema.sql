-- ResearchPilot PostgreSQL Database Schema
-- Compatible with PostgreSQL 14+ (tested on PostgreSQL 18)

CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    email VARCHAR(255) NOT NULL UNIQUE,
    full_name VARCHAR(255) NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);

CREATE TABLE IF NOT EXISTS projects (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name VARCHAR(255) NOT NULL,
    description TEXT,
    chroma_collection VARCHAR(255) NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_projects_user_id ON projects(user_id);

CREATE TABLE IF NOT EXISTS papers (
    id SERIAL PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    title VARCHAR(500) NOT NULL,
    filename VARCHAR(500) NOT NULL,
    file_path TEXT NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 0,
    paper_type VARCHAR(32) NOT NULL DEFAULT 'empirical' CHECK (paper_type IN ('empirical', 'benchmark', 'review', 'theory')),
    status VARCHAR(50) NOT NULL DEFAULT 'uploaded',
    ingestion_status VARCHAR(32) NOT NULL DEFAULT 'uploaded',
    ingestion_error TEXT,
    extraction_status VARCHAR(32) NOT NULL DEFAULT 'uploaded',
    extraction_error TEXT,
    pages_json JSONB,
    full_text TEXT,
    vision_status VARCHAR(255),
    images_count INTEGER NOT NULL DEFAULT 0,
    scanned_pages_count INTEGER NOT NULL DEFAULT 0,
    evidence_score DOUBLE PRECISION,
    evidence_reasons JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_papers_project_id ON papers(project_id);
CREATE INDEX IF NOT EXISTS idx_papers_status ON papers(status);

-- Safe idempotent migrations for existing ResearchPilot databases (preserve all papers)
ALTER TABLE papers ADD COLUMN IF NOT EXISTS extraction_status VARCHAR(32) NOT NULL DEFAULT 'uploaded';
ALTER TABLE papers ADD COLUMN IF NOT EXISTS extraction_error TEXT;
CREATE INDEX IF NOT EXISTS idx_papers_extraction_status ON papers(extraction_status);

CREATE TABLE IF NOT EXISTS chunks (
    id SERIAL PRIMARY KEY,
    paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    content TEXT NOT NULL,
    chroma_id VARCHAR(255) NOT NULL UNIQUE,
    chunk_type VARCHAR(32) NOT NULL DEFAULT 'text',
    image_path TEXT,
    image_mime_type VARCHAR(64),
    image_data BYTEA,
    vision_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_paper_id ON chunks(paper_id);
CREATE INDEX IF NOT EXISTS idx_chunks_project_id ON chunks(project_id);
CREATE INDEX IF NOT EXISTS idx_chunks_chroma_id ON chunks(chroma_id);

CREATE TABLE IF NOT EXISTS extractions (
    id SERIAL PRIMARY KEY,
    paper_id INTEGER NOT NULL UNIQUE REFERENCES papers(id) ON DELETE CASCADE,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    paper_type VARCHAR(32) NOT NULL DEFAULT 'empirical' CHECK (paper_type IN ('empirical', 'benchmark', 'review', 'theory')),
    task TEXT,
    method TEXT,
    dataset TEXT,
    dataset_size VARCHAR(255),
    dataset_size_num BIGINT,
    real_world_tested BOOLEAN NOT NULL DEFAULT FALSE,
    code_available BOOLEAN NOT NULL DEFAULT FALSE,
    raw_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_extractions_paper_id ON extractions(paper_id);
CREATE INDEX IF NOT EXISTS idx_extractions_project_id ON extractions(project_id);
CREATE INDEX IF NOT EXISTS idx_extractions_raw_json_gin ON extractions USING GIN (raw_json);

CREATE TABLE IF NOT EXISTS metrics (
    id SERIAL PRIMARY KEY,
    paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name VARCHAR(255) NOT NULL,
    value DOUBLE PRECISION,
    raw_value VARCHAR(255) NOT NULL,
    unit VARCHAR(64),
    dataset VARCHAR(255),
    page_number INTEGER,
    source_type VARCHAR(32) NOT NULL DEFAULT 'text',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_metrics_paper_id ON metrics(paper_id);
CREATE INDEX IF NOT EXISTS idx_metrics_project_id ON metrics(project_id);
CREATE INDEX IF NOT EXISTS idx_metrics_name ON metrics(name);

CREATE TABLE IF NOT EXISTS claims (
    id SERIAL PRIMARY KEY,
    paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    claim_text TEXT NOT NULL,
    task VARCHAR(500),
    dataset VARCHAR(500),
    method VARCHAR(500),
    metric_name VARCHAR(255),
    metric_value DOUBLE PRECISION,
    unit VARCHAR(64),
    page_number INTEGER,
    source_type VARCHAR(32) NOT NULL DEFAULT 'text',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_claims_paper_id ON claims(paper_id);
CREATE INDEX IF NOT EXISTS idx_claims_project_id ON claims(project_id);
CREATE INDEX IF NOT EXISTS idx_claims_task_dataset ON claims(task, dataset);

CREATE TABLE IF NOT EXISTS gaps (
    id SERIAL PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    cluster_id INTEGER NOT NULL,
    paper_count INTEGER NOT NULL DEFAULT 0,
    gap_statement TEXT NOT NULL,
    suggested_direction TEXT NOT NULL,
    paper_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_gaps_project_id ON gaps(project_id);
CREATE INDEX IF NOT EXISTS idx_gaps_project_cluster ON gaps(project_id, cluster_id);

CREATE TABLE IF NOT EXISTS limitations (
    id SERIAL PRIMARY KEY,
    paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    limitation_text TEXT NOT NULL,
    page_number INTEGER,
    cluster_id INTEGER,
    gap_id INTEGER REFERENCES gaps(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_limitations_paper_id ON limitations(paper_id);
CREATE INDEX IF NOT EXISTS idx_limitations_project_id ON limitations(project_id);
CREATE INDEX IF NOT EXISTS idx_limitations_cluster_id ON limitations(cluster_id);

CREATE TABLE IF NOT EXISTS contradictions (
    id SERIAL PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    claim_a_id INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    claim_b_id INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    task VARCHAR(500),
    dataset VARCHAR(500),
    metric_name VARCHAR(255),
    metric_diff DOUBLE PRECISION,
    label VARCHAR(50) NOT NULL CHECK (label IN ('agree', 'disagree', 'unrelated')),
    explanation TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_contradictions_project_id ON contradictions(project_id);
CREATE INDEX IF NOT EXISTS idx_contradictions_claim_a ON contradictions(claim_a_id);
CREATE INDEX IF NOT EXISTS idx_contradictions_claim_b ON contradictions(claim_b_id);
CREATE INDEX IF NOT EXISTS idx_contradictions_label ON contradictions(label);

CREATE TABLE IF NOT EXISTS llm_cache (
    cache_key VARCHAR(64) PRIMARY KEY,
    model VARCHAR(128) NOT NULL,
    purpose VARCHAR(128) NOT NULL,
    prompt_hash VARCHAR(64) NOT NULL,
    response_text TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_llm_cache_purpose ON llm_cache(purpose);

CREATE TABLE IF NOT EXISTS vision_uploads (
    id SERIAL PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    title VARCHAR(500) NOT NULL,
    filename VARCHAR(500) NOT NULL,
    image_path TEXT NOT NULL,
    image_mime_type VARCHAR(64),
    image_data BYTEA,
    image_type VARCHAR(32) NOT NULL DEFAULT 'figure',
    description TEXT,
    vision_json JSONB,
    question TEXT,
    answer TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_vision_uploads_project_id ON vision_uploads(project_id);

CREATE TABLE IF NOT EXISTS paper_images (
    id SERIAL PRIMARY KEY,
    paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    image_type VARCHAR(32) NOT NULL DEFAULT 'figure',
    source_kind VARCHAR(32) NOT NULL DEFAULT 'page_render',
    image_path TEXT,
    mime_type VARCHAR(64) NOT NULL DEFAULT 'image/png',
    image_data BYTEA NOT NULL,
    vision_status VARCHAR(32) NOT NULL DEFAULT 'pending',
    vision_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_paper_images_paper_id ON paper_images(paper_id);
CREATE INDEX IF NOT EXISTS idx_paper_images_project_id ON paper_images(project_id);

-- Idempotent column upgrades for existing databases
ALTER TABLE papers ADD COLUMN IF NOT EXISTS paper_type VARCHAR(32) NOT NULL DEFAULT 'empirical';
ALTER TABLE papers ADD COLUMN IF NOT EXISTS ingestion_status VARCHAR(32) NOT NULL DEFAULT 'uploaded';
ALTER TABLE papers ADD COLUMN IF NOT EXISTS ingestion_error TEXT;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS pages_json JSONB;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS full_text TEXT;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS vision_status VARCHAR(255);
ALTER TABLE papers ADD COLUMN IF NOT EXISTS images_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS scanned_pages_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS chunk_type VARCHAR(32) NOT NULL DEFAULT 'text';
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS image_path TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS image_mime_type VARCHAR(64);
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS image_data BYTEA;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS vision_json JSONB;
ALTER TABLE vision_uploads ADD COLUMN IF NOT EXISTS image_mime_type VARCHAR(64);
ALTER TABLE vision_uploads ADD COLUMN IF NOT EXISTS image_data BYTEA;
ALTER TABLE extractions ADD COLUMN IF NOT EXISTS paper_type VARCHAR(32) NOT NULL DEFAULT 'empirical';
ALTER TABLE metrics ADD COLUMN IF NOT EXISTS source_type VARCHAR(32) NOT NULL DEFAULT 'text';
ALTER TABLE claims ADD COLUMN IF NOT EXISTS method VARCHAR(500);
ALTER TABLE claims ADD COLUMN IF NOT EXISTS unit VARCHAR(64);
ALTER TABLE claims ADD COLUMN IF NOT EXISTS source_type VARCHAR(32) NOT NULL DEFAULT 'text';

