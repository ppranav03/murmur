-- Run once in the Supabase SQL editor. Safe to re-run.
create extension if not exists vector;

create table if not exists documents (
    id bigserial primary key,
    source text not null,              -- 'techcrunch', 'hackernews', ...
    url text not null,
    title text not null,
    published_at timestamptz,
    chunk_index int not null,
    content text not null,
    embedding vector(384),             -- bge-small-en-v1.5
    -- Lexical search column for hybrid search later; title is weighted above the body
    fts tsvector generated always as (
        setweight(to_tsvector('english', title), 'A') ||
        setweight(to_tsvector('english', content), 'B')
    ) stored,
    ingested_at timestamptz not null default now(),
    unique (url, chunk_index)          -- makes re-running ingestion idempotent
);

create index if not exists documents_embedding_idx
    on documents using hnsw (embedding vector_cosine_ops);
create index if not exists documents_fts_idx on documents using gin (fts);
create index if not exists documents_published_idx on documents (published_at desc);
