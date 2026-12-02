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


-- ---------------------------------------------------------------------------------
-- Hybrid search (Phase 3). Run this part in the Supabase SQL editor too; safe to re-run.
--
-- Two searches run side by side, then their rankings are merged:
--   dense   = closest MEANING (the embedding column)
--   lexical = shared WORDS (the fts column), like a classic search engine
-- Merging uses Reciprocal Rank Fusion (RRF): each search gives a chunk 1 / (60 + rank) points,
-- where rank is its place in that search's list (1 = best). A chunk found by both searches
-- gets both scores added, so it rises to the top. Only ranks are used, not raw scores,
-- because the two searches score on different scales and can't be compared directly.
create or replace function hybrid_search(
    query_text text,                 -- the question, used for the word search
    query_embedding vector(384),     -- the same question as numbers, used for the meaning search
    match_count int default 5,       -- how many chunks to return
    candidates int default 30,       -- how many chunks each search contributes before merging
    rrf_k int default 60             -- 60 is the usual RRF constant; larger flattens the rank differences
)
returns table (
    id bigint, source text, url text, title text, published_at timestamptz,
    chunk_index int, content text, score double precision, dense_rank int, lexical_rank int
)
language sql stable as $$
    with dense as (
        -- the `candidates` closest chunks by meaning, numbered 1, 2, 3...
        select id, row_number() over (order by dist) as rank
        from (
            select id, embedding <=> query_embedding as dist
            from documents order by dist limit candidates
        ) nearest
    ),
    lexical as (
        -- the question turned into a word query. plainto_tsquery drops filler words and
        -- joins the rest with AND; replacing & with | makes it OR, so a chunk only needs to
        -- match SOME of the words (questions contain words that no single article has).
        -- Chunks are then ranked by how well they match.
        select id, row_number() over (order by score desc) as rank
        from (
            select d.id, ts_rank_cd(d.fts, q.query) as score
            from documents d,
                 (select replace(plainto_tsquery('english', query_text)::text, '&', '|')::tsquery as query) q
            where d.fts @@ q.query
            order by score desc limit candidates
        ) matched
    ),
    fused as (
        -- full outer join keeps chunks that only one search found (missing rank = 0 points)
        select coalesce(d.id, l.id) as id,
               coalesce(1.0 / (rrf_k + d.rank), 0) + coalesce(1.0 / (rrf_k + l.rank), 0) as score,
               d.rank as dense_rank, l.rank as lexical_rank
        from dense d full outer join lexical l on d.id = l.id
    )
    select doc.id, doc.source, doc.url, doc.title, doc.published_at, doc.chunk_index, doc.content,
           f.score::double precision, f.dense_rank::int, f.lexical_rank::int
    from fused f join documents doc on doc.id = f.id
    order by f.score desc
    limit match_count;
$$;
