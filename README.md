# PDF RAG MVP

[![Tests](https://github.com/2511185283busong-gif/pdf-rag-mvp/actions/workflows/tests.yml/badge.svg)](https://github.com/2511185283busong-gif/pdf-rag-mvp/actions/workflows/tests.yml)

A local, traceable question-answering prototype for text-layer PDFs. It parses a
PDF into page-aware JSON, creates provenance-preserving chunks, retrieves
evidence with multilingual dense embeddings, reranks candidates with a
cross-encoder, and asks DeepSeek to generate an answer with source-page
citations.

This repository is intentionally an MVP. Its purpose is to make the retrieval
and answer-generation path inspectable, not to claim support for every PDF
layout or production-scale indexing.

## Pipeline

```mermaid
flowchart LR
    PDF[Text Layer PDF] --> PARSE[Page Parser]
    PARSE --> CHUNK[Semantic Chunker]
    CHUNK --> RETRIEVE[Dense Retriever]
    RETRIEVE --> RERANK[Cross Encoder Reranker]
    RERANK --> CONTEXT[Context Builder]
    CONTEXT --> LLM[DeepSeek Answer]
    LLM --> ANSWER[Cited Answer]

    CHUNK -.-> EVAL[Retrieval Evaluation]
    RETRIEVE -.-> EVAL
    RERANK -.-> EVAL
```

## Highlights

- Page-level PDF parsing with page metadata carried through to final citations.
- Font-size-aware word spacing, small-capital glyph recovery, and removal of
  repeated headers, footers, and formula noise.
- Rule-based chunking on paragraphs, bullets, headings, and English or Chinese
  sentences, with overlap and source-page provenance.
- Multilingual dense retrieval using `intfloat/multilingual-e5-small`.
- Cross-encoder reranking using `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.
- Evidence-bounded DeepSeek answers citing source IDs and exact pages, with a check
  that flags citations outside the retrieved sources.
- A Streamlit demo for PDF upload, question answering, and source inspection.
- A FastAPI service that processes uploads in the background and stores chunks and
  vectors in SQLite.
- Manually labelled retrieval evaluation with Hit@K and MRR@K on two documents,
  plus unit tests in CI.

## What the Evaluation Changed

Most of this project's lessons came from measuring it, and several came from
results that contradicted the plan.

**A perfect score hid a weakness.** After the first extraction fixes, the original
questions reached Top 2 Hit 1.00. Narrower rewordings of the same questions scored
0.75. Formula slides turned out to be about half `(cid:N)` placeholders, and those
chunks outranked real evidence. Removing that noise raised the reworded score to 0.94.

**Citations looked right but were not.** Context only gave each chunk's page range,
so the model guessed a page inside it. Only 6 of 25 answers cited the page holding
the evidence. Marking each page in the context raised that to 24 of 25 in one run;
the other cited page 81, which repeats the theorem on page 80.

**Three ideas lost to the data and were not built.**

| Idea | Result | Decision |
| --- | --- | --- |
| Hybrid keyword and reranker retrieval | Original Top 2 Hit fell from 1.00 to 0.80 | Kept the reranker alone |
| Agent retries or query fusion | Original question, rewrite and fusion all hit 25 of 26 | Search with the user's own question, since rewrites only added variance |
| Smaller chunks | 300 characters scored best, but 200 and 400 were worse | Kept the default until another document can confirm it |

**A second document found what the first could not.** A generated Chinese manual
showed that a noise filter was deleting real table rows, and that some PDFs encode
common ideographs as look-alike radicals. Both are fixed. Its near-perfect scores are
not treated as evidence of quality, because the same author wrote the manual and its
questions.

**Regression checks caught my own fixes.** The noise filter first deleted pseudo-code
lines written in small capitals, and the table fix first brought subscripts back.
Rerunning the lecture exposed both before they shipped.

What remains weak is listed under [Limitations](#limitations). In particular, no
relevance threshold cleanly separates answerable from unanswerable questions, and no
real Chinese document has been tested.

## Verified Retrieval Improvement

On a 101-page lecture split into 19 chunks, two manually verified question sets
were used to compare dense-retrieval ordering with reranked ordering. The original
set has 10 Chinese questions. The reworded set has 16 narrower Chinese and English
questions about the same evidence. These are small results from one real document,
not a general performance claim for all PDFs. A generated Chinese manual is covered
in [evals/README.md](evals/README.md).

| Question set | Candidate K | Method | Final sources | Hit | MRR |
| --- | ---: | --- | ---: | ---: | ---: |
| Original | 10 | Dense embedding only | 3 | 0.90 | 0.62 |
| Original | 20 | Dense embedding + reranking | 3 | 1.00 | 0.90 |
| Original | 20 | Dense embedding + reranking (answer default) | 2 | 1.00 | 0.90 |
| Original | 20 | Dense embedding + reranking | 1 | 0.80 | 0.80 |
| Reworded | 20 | Dense embedding only | 3 | 0.81 | 0.73 |
| Reworded | 20 | Dense embedding + reranking | 3 | 0.94 | 0.91 |
| Reworded | 20 | Dense embedding + reranking (answer default) | 2 | 0.94 | 0.91 |
| Reworded | 20 | Dense embedding + reranking | 1 | 0.88 | 0.88 |

See [evals/README.md](evals/README.md) for labelling rules, commands, result
interpretation, and worked examples.

## Supported Scope

| Capability | Status |
| --- | --- |
| Text-layer PDF parsing and page tracking | Supported |
| English and Chinese dense retrieval | Supported |
| Cross-encoder reranking and source citations | Supported |
| Evidence-grounded DeepSeek answer generation | Supported |
| OCR for scanned PDFs and image understanding | Not implemented |
| Structured recovery for complex tables or double-column layouts | Not implemented |
| HTTP API storing each document's chunks and vectors in SQLite | Supported |
| Vector database or search across several documents | Not implemented |

## Quick Start: Ask a PDF

1. Install the dependencies with Python 3.11 or newer:

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements-semantic.txt
```

2. Create a local API-key file:

```bash
cp .env.example .env
```

Set `DEEPSEEK_API_KEY` in `.env`. The file is ignored by Git and is never
committed.

3. Ask a question in one command:

```bash
.venv/bin/python scripts/ask_pdf.py \
  /path/to/course.pdf \
  "What is the main conclusion of this document?" \
  --candidate-k 20 \
  --top-k 2
```

The command writes `parsed/<pdf-name>.json` and
`chunks/<pdf-name>_chunks.json`, then retrieves, reranks, builds context, and
generates a cited answer. On a first run without local models, add
`--allow-download`.

## Streamlit Demo

The repository also includes a single-page demo for uploading a text-layer PDF,
asking a question, and reviewing source pages and rerank scores. Uploaded files
are processed in a temporary directory and do not write to `parsed/` or
`chunks/`.

```bash
.venv/bin/python -m pip install -r requirements-demo.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed by Streamlit. If the embedding or reranking models
are not available locally yet, enable **Allow first-time model download** in the
sidebar for the initial run.

### Demo Screenshots

The screenshots below use a public research paper and show the complete local
workflow: PDF upload, question entry, cited answer, source pages, and rerank
scores.

![PDF upload and question](assets/demo-upload-and-question.png)

![Cited answer and sources](assets/demo-answer-and-sources.png)

## HTTP API

`backend/` serves the same pipeline over HTTP with FastAPI. An upload is parsed,
chunked and embedded once in the background, and its chunks and vectors are stored
in SQLite, so a question only embeds the question itself.

```bash
.venv/bin/python -m pip install -r requirements-semantic.txt -r requirements-backend.txt
```

```bash
.venv/bin/uvicorn backend.main:app
```

The models load at startup. Set `RAG_ALLOW_MODEL_DOWNLOAD=1` on a first run without
cached models. The database defaults to `data/rag.db`; set `RAG_DB_PATH` to change it.
These settings and `RAG_MAX_UPLOAD_MB` (default 20) can be set in `.env` or in the
environment, which takes precedence.
Interactive documentation is at `http://localhost:8000/docs`.

```bash
curl -F "file=@/path/to/course.pdf" http://localhost:8000/documents
```

```bash
curl http://localhost:8000/documents/1
```

```bash
curl -H "content-type: application/json" \
  -d '{"question": "What is the main conclusion of this document?"}' \
  http://localhost:8000/documents/1/questions
```

| Endpoint | Purpose | Responses |
| --- | --- | --- |
| `POST /documents` | Upload a PDF | `202` accepted for processing (uploading a failed file again retries it), `200` already uploaded, `413` too large, `415` not a PDF |
| `GET /documents` | List documents with chunk counts | `200` |
| `GET /documents/{id}` | Processing status and page counts | `200`, `404` |
| `POST /documents/{id}/questions` | Answer with cited sources | `200`, `404`, `409` not ready or embedded with a different model, `422` invalid request, `502`/`504` DeepSeek error or timeout, `503` no API key |
| `DELETE /documents/{id}` | Delete a document and its chunks | `204`, `404`, `409` still processing |
| `GET /health` | Loaded model names | `200` |

On the 101-page evaluation lecture, an upload returned in under 10 ms and was ready
about 3 seconds later. A question took about 1 second including the DeepSeek call,
and retrieved the same sources as `context_builder.py`. The design and its reasons
are in [docs/backend-design.md](docs/backend-design.md).

### Run with Docker

The image installs CPU-only PyTorch and downloads both models at build time, so a
container starts without network access. CI builds it and uploads a PDF to it on
every pull request.

```bash
docker build -t pdf-rag .
```

```bash
docker run -p 8000:8000 --env-file .env -v pdf-rag-data:/app/data pdf-rag
```

`--env-file .env` passes `DEEPSEEK_API_KEY`, and the `pdf-rag-data` volume keeps the
database across container restarts.

## Optional Experiment: Bounded Tool Calling

`scripts/ask_agent.py` adds a small DeepSeek tool-calling experiment to the
existing pipeline. For each accepted request, Python permits exactly one call
to one of two local tools:

- `retrieve_pdf` returns reranked evidence and source-page citations.
- `document_status` reports document metadata and pages flagged for OCR review;
  it does not perform OCR.

Python validates the tool name and JSON arguments before executing a tool. A
successful run makes two non-thinking model requests: one to choose the tool,
then one to answer from its result. There is no tool loop, shell execution,
arbitrary API access, multi-agent planning, or long-term memory. The model chooses
the tool, but `retrieve_pdf` always searches with the user's own question because
a rewritten query can lose the evidence. This experiment does not change PDF
parsing, and no retrieval improvement over the direct pipeline has been measured
for it.

After installing the semantic dependencies and setting `DEEPSEEK_API_KEY` as
above, prepare a text-layer PDF of your own, then try a content question:

```bash
.venv/bin/python scripts/parse_pdf.py /path/to/course.pdf -o parsed/course.json
.venv/bin/python scripts/chunk_json.py parsed/course.json -o chunks/course_chunks.json
.venv/bin/python scripts/ask_agent.py \
  chunks/course_chunks.json \
  "What is the main conclusion of this document?" \
  --llm-model deepseek-flash \
  --candidate-k 20 \
  --top-k 2
```

For the retrieval tool, add `--allow-download` on the first run if the local
embedding and reranking models are missing. A document-status question uses
the same prepared document without loading those models:

```bash
.venv/bin/python scripts/ask_agent.py \
  chunks/course_chunks.json \
  "How many pages and chunks are in this document, and which pages need OCR review?" \
  --llm-model deepseek-flash
```

Output includes the selected tool, validated arguments, final answer, and
retrieved sources when applicable. Add `--json` for the trace and result as JSON.
Once dependencies are installed, run the offline unit tests without an API key
or model downloads:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Design Decisions

### Why not embed whole pages?

A page can contain definitions, examples, and unrelated material. Embedding the
whole page mixes these meanings, reduces retrieval precision, and places too
much text in the LLM context. This project first forms units from paragraphs,
bullets, and headings, splits oversized units at sentence boundaries, then packs
them into target-sized chunks.

### Why preserve page metadata?

A retrieval system should let a user check the source, not only provide an
answer. Every chunk stores `source_pages` and a page range. The context builder
formats these as source labels such as `[S1, pages 1-2]`, which the final answer
can cite.

### Why use dense recall followed by reranking?

Dense embeddings efficiently recall candidates from many chunks, but encode the
query and passage independently. A cross-encoder reads a query and candidate
together, giving a more precise relevance score to a small candidate set.
`candidate-k` is therefore a recall-versus-compute tradeoff: reranking cannot
recover evidence missed by the first stage.

### Why not use TF-IDF as the main retriever?

TF-IDF is a useful baseline and teaching tool, but it relies on lexical overlap
and is sensitive to paraphrases, cross-language queries, and vocabulary gaps.
The main path uses multilingual dense embeddings. TF-IDF experiments remain in
the repository to make those limitations observable.

## Running Individual Stages

### Parse a PDF

```bash
python3 scripts/parse_pdf.py /path/to/course.pdf
```

The default output is `parsed/course.json`. Use `-o` to choose another output
path:

```bash
python3 scripts/parse_pdf.py /path/to/course.pdf -o parsed/course.json
```

The output records document metadata and page-level text:

```json
{
  "schema_version": "0.4.0",
  "source": {
    "path": "/path/to/course.pdf",
    "file_name": "course.pdf",
    "size_bytes": 123456,
    "sha256": "..."
  },
  "document": { "page_count": 10 },
  "pages": [
    {
      "page_index": 0,
      "page_number": 1,
      "char_count": 800,
      "word_count": 320,
      "has_text": true,
      "needs_ocr": false,
      "text": "..."
    }
  ]
}
```

### Create chunks

```bash
python3 scripts/chunk_json.py parsed/course.json
```

The default output is `chunks/course_chunks.json`. Chunks are built from
paragraph, bullet, and heading units, then packed to a target length. Size limits
count a CJK ideograph as two characters because it costs roughly twice as many
model tokens. Page numbers are provenance metadata, not hard chunk boundaries.
`page_segments` keeps each page's text so answers can cite the page holding a fact.

Parsing and chunking changes alter chunk ids. Rebuild `parsed/` and `chunks/`
after upgrading, and re-verify any retrieval labels against the new chunks.

```json
{
  "chunk_id": "course_chunk_0000",
  "text": "A self-contained semantic passage...",
  "source_pages": [1, 2],
  "page_segments": [{ "page": 1, "text": "..." }, { "page": 2, "text": "..." }],
  "page_range": "1-2",
  "start_page": 1,
  "end_page": 2,
  "char_count": 760
}
```

### Keyword retrieval baseline

```bash
python3 scripts/search_chunks.py chunks/course_chunks.json "RAG data pipeline"
```

This is a lightweight BM25-style lexical baseline. It returns a chunk ID,
score, source pages, and a snippet. It is not vector retrieval and does not use
an LLM.

### TF-IDF vector experiment

```bash
python3 scripts/vector_search_demo.py \
  chunks/resume2_chunks.json \
  "Has he built an ETL data processing project?"
```

The script converts up to 10 chunks and the query into TF-IDF vectors, computes
cosine similarity locally, and returns the Top-K results with source pages. It
does not use a vector database, Chroma, FAISS, an LLM, or extra Python
dependencies.

To test paraphrases and a synthetic keyword distractor:

```bash
python3 scripts/tfidf_wording_experiment.py chunks/resume2_chunks.json
```

The experiment does not modify the original chunk JSON. It illustrates how
keyword frequency, paraphrasing, and cross-language queries affect TF-IDF.

### Dense semantic retrieval

Install the semantic-retrieval dependencies:

```bash
.venv/bin/python -m pip install -r requirements-semantic.txt
```

Then run dense retrieval:

```bash
.venv/bin/python scripts/semantic_search.py \
  chunks/resume2_chunks.json \
  "Has he built a system that moves and transforms data?"
```

The default model is `intfloat/multilingual-e5-small`. It supports English and
Chinese, creates normalized 384-dimensional vectors, and uses their dot product
as cosine similarity. Models are cached under `.models/`; if a model is not yet
available, use `--allow-download` while connected to the internet.

For a direct comparison with the TF-IDF experiment:

```bash
.venv/bin/python scripts/embedding_wording_experiment.py chunks/resume2_chunks.json
```

### Two-stage reranking

```bash
.venv/bin/python scripts/rerank_search.py \
  chunks/resume2_chunks.json \
  "Has he built a system that moves and transforms data?" \
  --candidate-k 20 \
  --top-k 3
```

The first stage uses `intfloat/multilingual-e5-small` for dense recall. The
second stage uses `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` to rerank those
candidates. Output includes the rerank score, original embedding rank, and
base similarity. It does not use a vector database or an LLM.

To use a different reranker:

```bash
.venv/bin/python scripts/rerank_search.py \
  chunks/resume2_chunks.json \
  "RAG retrieval optimization" \
  --rerank-model cross-encoder/ms-marco-MiniLM-L6-v2 \
  --allow-download
```

### Build LLM context

```bash
.venv/bin/python scripts/context_builder.py \
  chunks/resume2_chunks.json \
  "What data-processing projects has the candidate completed?" \
  --candidate-k 3 \
  --top-k 3
```

The context contains reranked chunk text, source labels such as `[S1]`, source
pages, rerank scores, and original ranks. Add `--prompt` to print the complete
LLM prompt or `--json` for machine-readable output. Use `--allow-download` on
the initial run when models are not cached locally.

### Generate a DeepSeek answer

```bash
.venv/bin/python scripts/answer_question.py \
  chunks/resume2_chunks.json \
  "What data-processing projects has the candidate completed?" \
  --candidate-k 3 \
  --top-k 1
```

Defaults:

- API base URL: `https://api.deepseek.com`
- Model: `deepseek-flash`
- Thinking: `disabled`
- Evidence: source labels, source pages, and chunk text from `context_builder.py`

Enable reasoning with:

```bash
.venv/bin/python scripts/answer_question.py \
  chunks/resume2_chunks.json \
  "What data-processing projects has the candidate completed?" \
  --candidate-k 3 \
  --top-k 1 \
  --thinking enabled \
  --reasoning-effort high
```

Use `--json` for machine-readable output.

## Retrieval Evaluation

A single answer cannot establish whether reranking actually improves retrieval.
`evaluate_retrieval.py` uses manually labelled questions and relevant chunk IDs
to calculate embedding-only and reranked `Hit@K` and `MRR@K`. It does not call
DeepSeek, so the result is reproducible and has no API cost.

Copy the example and replace its questions and `relevant_chunk_ids` for your
own PDF:

```bash
cp evals/example_retrieval_cases.json evals/my_pdf_cases.json
```

Then run:

```bash
.venv/bin/python scripts/evaluate_retrieval.py \
  chunks/resume2_chunks.json \
  evals/my_pdf_cases.json \
  --candidate-k 3 \
  --top-k 3 \
  --output reports/resume2_retrieval_eval.json
```

`Hit@K` checks whether a relevant chunk appears in the first K results.
`MRR@K` also rewards placing it earlier. Use at least 8-15 questions covering
different document topics before comparing methods.

## Limitations

- Designed for PDFs with an embedded text layer.
- Scanned PDFs may produce little text and are marked `needs_ocr: true`; OCR is
  not implemented.
- Complex double-column layouts and tables are not structurally reconstructed.
- The command-line scripts recompute embeddings in memory for each run. The HTTP API
  stores them in SQLite, but searches one document at a time without a vector index.
- The semantic models read at most 512 tokens, so overly long chunks are
  truncated by the model. Symbol-heavy text can still exceed this limit.
- Short pages such as slides are packed together, so one chunk can cite several
  pages (median 5 and at most 12 on the evaluation lecture). Context marks each
  page with `[p#]` so answers can cite one page, and `citation_check` flags a
  citation outside the retrieved sources. It cannot prove that the cited page holds
  the fact, and overlap text from an earlier page keeps the next page's marker.
- Sources scoring below -5.0 on the default reranker are left out of the context,
  and another reranker needs its own value. With no sources left, a fixed reply is
  returned without calling the model. Relevant chunks scored as low as -4.4 and half
  of the Chinese manual's unanswerable questions scored above -5.0, so many
  unanswerable questions still rely on the model to decline.
- Answers can come back in the language of the context instead of the question,
  especially for English questions about Chinese documents.
- Glyphs without a Unicode mapping and lines with no word or multi-digit number
  are dropped, so formulas and figure labels are largely absent from retrieval.
  Rows of single digits are kept only at body text size, so small table text can
  be lost.
  Removals are counted in the parsed JSON.
- Chunking is rule-based. Headings set off only by font size are not detected.
