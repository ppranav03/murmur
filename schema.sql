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
    -- The "meaning" of the chunk, stored as a list of 384 numbers. The embedding model
    -- (bge-small-en-v1.5) produces this list. Chunks with similar meaning get similar
    -- lists, which is how we find relevant chunks for a question.
    embedding vector(384),
    -- A second way to search: by exact words, like a search engine. This column is filled in
    -- automatically by Postgres ("generated always ... stored"), so we never write it ourselves.
    -- to_tsvector turns text into a list of searchable words (lowercased, with endings like
    -- "-ing" trimmed, and filler words like "the" dropped). setweight marks title words 'A'
    -- (most important) and content words 'B', so a title match ranks higher. The || joins
    -- the two lists into one.
    fts tsvector generated always as (
        setweight(to_tsvector('english', title), 'A') ||
        setweight(to_tsvector('english', content), 'B')
    ) stored,
    -- When we saved this row. Fills itself in with the current time if we don't give one.
    ingested_at timestamptz not null default now(),
    -- No two rows may share the same article url and chunk number. If ingestion runs
    -- twice, the second run will update the existing rows instead of adding copies.
    unique (url, chunk_index)
);

-- An index works like the index at the back of a book: it lets Postgres jump to matches
-- instead of reading every row. "if not exists" means re-running this file is harmless.

-- Fast "find the closest meaning" search. hnsw is a method that finds approximately the
-- nearest vectors quickly. vector_cosine_ops says "closeness" is measured by cosine
-- similarity (the angle between two lists of numbers).
create index if not exists documents_embedding_idx
    on documents using hnsw (embedding vector_cosine_ops);
-- Fast exact-word search over the fts column. gin is an index type built for
-- columns that hold many words per row.
create index if not exists documents_fts_idx on documents using gin (fts);
-- Fast filtering and sorting by date, newest first (for questions like "this week").
create index if not exists documents_published_idx on documents (published_at desc);
