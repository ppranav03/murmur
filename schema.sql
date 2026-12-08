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
-- The function's list of inputs changed (max_df, then the date range, were added), and Postgres treats a
-- different list as a different function, so the old version is removed first to avoid two competing copies.
drop function if exists hybrid_search(text, vector, int, int, int, double precision);

create or replace function hybrid_search(
    query_text text,                 -- the question, used for the word search
    query_embedding vector(384),     -- the same question as numbers, used for the meaning search
    match_count int default 5,       -- how many chunks to return
    candidates int default 30,       -- how many chunks each search contributes before merging
    rrf_k int default 60,            -- 60 is the usual RRF constant; larger flattens the rank differences
    max_df double precision default 0.2, -- the word search ignores any word found in more than this share of
                                         -- chunks (0.2 = 20%). 1.0 keeps every word, the original behaviour.
    since timestamptz default null,      -- only chunks published at or after this time (null = no start)
    until timestamptz default null       -- only chunks published before this time (null = no end)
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
            from documents
            where (since is null or published_at >= since) and (until is null or published_at < until)
            order by dist limit candidates
        ) nearest
    ),
    terms as (
        -- the question's searchable words (lowercased, trimmed, filler words dropped), each
        -- with the number of chunks that contain it (df = "document frequency")
        select w, (select count(*) from documents d where d.fts @@ quote_literal(w)::tsquery) as df
        from unnest(tsvector_to_array(to_tsvector('english', query_text))) as w
    ),
    lexical_query as (
        -- Postgres ranks a match by how often the word appears, not by how RARE it is, so a common
        -- word like "use" (in nearly half the chunks) can outrank a rare, telling word like
        -- "mythos". Fix: keep only the words found in at most max_df of all chunks. If every word
        -- is common, fall back to all of them so the search still has something to match.
        -- string_agg joins the words with | (OR); a chunk only needs to match SOME of them.
        select coalesce(
            (select string_agg(quote_literal(w), ' | ') from terms
              where df <= max_df * (select count(*) from documents)),
            (select string_agg(quote_literal(w), ' | ') from terms)
        )::tsquery as query
    ),
    lexical as (
        -- chunks matching that word query, best match first, numbered 1, 2, 3...
        select id, row_number() over (order by score desc) as rank
        from (
            select d.id, ts_rank_cd(d.fts, q.query) as score
            from documents d, lexical_query q
            where d.fts @@ q.query
              and (since is null or d.published_at >= since) and (until is null or d.published_at < until)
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
