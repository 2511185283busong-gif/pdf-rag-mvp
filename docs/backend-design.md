# Backend Design

This document describes the HTTP service in `backend/` and why it is built the way
it is. For how to run it, see the "HTTP API" and "Run with Docker" sections of the
[README](../README.md).

## Goal and Scope

The command-line pipeline parses, chunks and embeds a PDF every time it answers a
question. The service does that work once per upload and stores the result, so a
question only embeds the question itself.

In scope:

- Upload a PDF, process it in the background and report its status.
- Ask questions about one document and get an answer with cited pages.
- List and delete documents.
- Run in a container without network access to Hugging Face.

Out of scope for now: user accounts and authentication, rate limiting, search across
several documents, OCR for scanned pages, and a separate job queue.

## Changes to `scripts/` First

Calling the existing scripts from a server had four problems:

| Problem | Effect on a server |
| --- | --- |
| Retrieval and reranking loaded their models inside each call | Every question paid several seconds of model loading |
| Every chunk was embedded again on each search | Question latency grew with document size |
| Functions took JSON file paths | Chunks held in a database could not be passed in |
| DeepSeek timeouts and HTTP errors raised the same `RuntimeError` | The API could not tell a `504` from a `502` |

The functions now accept already loaded models, chunk lists and precomputed vectors
(`retrieve_candidates(..., model=, passage_vectors=)`, `rerank_chunks`,
`build_context_from_chunks`, `answer_from_context`, `build_chunks_from_parsed`).
DeepSeek failures raise `DeepSeekError`, and timeouts raise its subclass
`DeepSeekTimeout`. The command-line behaviour did not change. Every existing test
still passed, and the retrieval evaluation gave identical rankings while running in
about 6 seconds instead of 20, because it now loads each model once.

## Layout

```text
backend/
  main.py      FastAPI app, settings, endpoints and startup
  schemas.py   Pydantic request and response models
  db.py        Schema, connections and every SQL statement
  pipeline.py  The only module that calls scripts/: processing and answering
tests/
  test_backend_db.py  Database functions against an in-memory SQLite
  test_api.py         Endpoints through TestClient with fake models and DeepSeek
  pdf_fixture.py      Builds small text PDFs in code
```

The entry point is `backend/main.py` because the Streamlit demo already uses
`app.py` at the repository root.

## Data Model

```sql
CREATE TABLE documents (
    id              INTEGER PRIMARY KEY,
    file_name       TEXT    NOT NULL,
    sha256          TEXT    NOT NULL UNIQUE,
    status          TEXT    NOT NULL CHECK (status IN ('processing', 'ready', 'failed')),
    error           TEXT,
    page_count      INTEGER,
    ocr_pages       INTEGER,
    embedding_model TEXT,
    created_at      TEXT    NOT NULL
);

CREATE TABLE chunks (
    id            INTEGER PRIMARY KEY,
    document_id   INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index   INTEGER NOT NULL,
    text          TEXT    NOT NULL,
    page_range    TEXT,
    source_pages  TEXT    NOT NULL,  -- JSON array, such as [3, 4]
    page_segments TEXT    NOT NULL,  -- JSON, used to place [p#] markers
    embedding     BLOB    NOT NULL,  -- 384 float32 values, 1536 bytes
    UNIQUE (document_id, chunk_index)
);
```

- **`sha256 UNIQUE`.** The same file uploaded twice maps to one document. The
  constraint, not only the lookup before the insert, decides this, so two parallel
  uploads of one file cannot create two rows. The loser catches the
  `IntegrityError` and returns the winner's document.
- **`status`.** Processing takes seconds, so an upload is stored as `processing`
  and a background task moves it to `ready` or `failed`, with the reason in `error`.
- **`embedding_model`.** Vectors are only comparable with vectors from the same
  model. Recording the model lets the API refuse to search a document embedded by a
  model the server no longer loads, instead of returning a ranking that looks valid
  but is meaningless.
- **`ON DELETE CASCADE`.** Deleting a document deletes its chunks. SQLite ignores
  foreign keys unless each connection runs `PRAGMA foreign_keys = ON`, so
  `db.connect` does that, and a test fails if it is removed.
- **`UNIQUE (document_id, chunk_index)`.** Prevents duplicate chunks and gives an
  index starting with `document_id`, which loading a document's chunks uses.
- **Vectors as BLOBs.** A question loads one document's vectors in one query and
  scores them with numpy. A document has tens to hundreds of chunks, so this takes
  milliseconds and needs no vector database.
- **One transaction per save.** `save_chunks` inserts every chunk and sets the
  status to `ready` in one transaction. If an insert fails, nothing is stored.

`GET /documents` returns each document with its chunk count in a single
`LEFT JOIN ... GROUP BY` query rather than one count query per document. `LEFT JOIN`
keeps documents that have no chunks yet.

## Endpoints

| Method and path | Success | Errors |
| --- | --- | --- |
| `POST /documents` | `202` new or retried upload, processing; `200` already uploaded | `413` too large, `415` not a PDF, `422` no file |
| `GET /documents` | `200` | |
| `GET /documents/{id}` | `200` | `404` |
| `POST /documents/{id}/questions` | `200` | `404`; `409` not ready or embedded with another model; `422` invalid request; `502` DeepSeek error; `503` no API key; `504` DeepSeek timeout |
| `DELETE /documents/{id}` | `204` | `404`, `409` still processing |
| `GET /health` | `200` with the loaded model names | |

A question has `question` (1 to 1000 characters after trimming), `top_k` (1 to 5,
default 2) and `candidate_k` (1 to 50, default 20). A `model_validator` rejects
`top_k` greater than `candidate_k` with `422`. The answer contains the text, the
sources with their pages and rerank scores, the citation check and token usage.
With no source above the rerank floor, it returns a fixed reply without calling
DeepSeek.

## Upload Flow

1. Read at most the size limit plus one byte. More than the limit returns `413`
   without reading the rest.
2. Check that the file starts with `%PDF-`. The file name and content type come from
   the client and prove nothing, so a mismatch returns `415`.
3. Hash the bytes and look the document up by `sha256`:
   - **Not found:** insert it as `processing`.
   - **Failed:** reset it to `processing` and process it again (see below).
   - **Processing or ready:** return it with `200` and do nothing else.
4. Write the bytes to a temporary file, schedule the background task and return
   `202` with the document id.
5. The task parses, chunks, embeds and saves in one transaction. Any exception is
   stored as `failed` with its message. A PDF with no text layer fails with a message
   saying it may need OCR. The temporary file is deleted in every case.

At startup, documents still `processing` are set to `failed`, because their
background tasks died with the previous process.

### Retrying a Failed Document

A failed document would otherwise block its file forever, since the hash is unique
and uploading it again only returned the failure. Now uploading the same file again
retries it. `db.restart_failed` deletes the old chunks, clears the error and the
recorded model, and sets the status to `processing` in one transaction. Its
`UPDATE ... WHERE status = 'failed'` only matches once, so when two retries arrive
together, one restarts the document and the other gets the current state with
`200`.

## Embedding Model Check

Before answering, the endpoint compares the document's `embedding_model` with the
model the server loaded. If they differ, it returns `409` and asks the client to
delete and upload the document again. Re-embedding automatically would hide a slow,
unexpected job inside a question request.

## Runtime Decisions

- **Models load once in `lifespan`** and live in `app.state`. The server accepts
  requests only after loading finishes, so `/health` needs no loading state. Tests
  pass fake models to `create_app`, so CI never downloads a model.
- **Endpoints are `def`, not `async def`.** Model inference, SQLite and the
  DeepSeek request all block. FastAPI runs `def` endpoints in a thread pool, so one
  slow question does not stall other requests. In an `async def` endpoint the same
  calls would block the event loop.
- **One SQLite connection per request.** A connection should not move between the
  pool's threads, and opening one costs well under a millisecond.
- **Background tasks instead of a queue.** FastAPI's `BackgroundTasks` keeps the
  deployment to one process. The cost is that a restart loses running tasks, which
  the startup check and the retry path handle. A separate worker becomes worth it
  once several server processes or long OCR jobs are involved.
- **Configuration.** `Settings.from_env` reads `RAG_DB_PATH`, `RAG_MAX_UPLOAD_MB`
  and `RAG_ALLOW_MODEL_DOWNLOAD` after loading `.env`, so these settings work from
  the file as well as from the environment. A variable already set in the
  environment wins over the file. The DeepSeek key, base URL and model come from the
  same file.

## Docker Image

- **CPU-only PyTorch.** The default Linux wheel bundles CUDA libraries, several GB
  the service never uses.
- **Models are downloaded at build time,** and the image sets `HF_HUB_OFFLINE=1`, so
  a container starts without network access and every container runs the same model
  files.
- **Non-root user.** The image creates the `app` user and switches to it before
  downloading the models, so the model cache belongs to the user the server runs as.
  Downloading as root and then running `chown -R` would copy the roughly 1 GB cache
  into another layer.
- **`/app/data` is a volume** holding the SQLite database, so documents survive a
  new container.
- **A `HEALTHCHECK`** calls `/health` with the Python standard library, so the slim
  image needs no `curl`.

## Testing

- `tests/test_backend_db.py` runs every database function against an in-memory
  SQLite: cascading deletes, rollback of a failed save, the single list query, the
  startup check and the retry rules.
- `tests/test_api.py` drives the endpoints through `TestClient`. Fake models with
  fixed vectors and scores replace the real ones, and a patched DeepSeek call returns
  a fixed reply or raises its errors. Uploads use small PDFs built in
  `tests/pdf_fixture.py`, so they go through the real parser and chunker. The tests
  check that a question embeds only the question, not the stored chunks.
- CI runs all tests on Python 3.11 and 3.13. A second job builds the Docker image,
  starts it, waits for `/health`, uploads a generated PDF and waits until it is
  `ready`.

## Future Work

- **PostgreSQL with pgvector** for search across documents and an approximate
  nearest-neighbour index once the number of chunks grows.
- **Authentication and per-user documents,** then rate limiting on uploads and
  questions, since each question costs a DeepSeek call.
- **A job queue** (for example, a worker reading jobs from the database) if
  processing moves to several processes or includes OCR.
- **Re-embedding on model change** as an explicit admin operation, using the
  recorded `embedding_model`.
