# Ingestion data flow (default configuration)

This document traces a document end-to-end through the ingestion service — from
Open WebUI's ingest call to the points written in Qdrant — **for the default
configuration as actually deployed by the parent stack**.

## 1. Effective default configuration

| Setting | Standalone default | **Effective (parent stack)** |
| --- | --- | --- |
| `EXTRACTION_ENGINE` | `auto` | `auto` |
| ↳ `EXTRACTION_ROUTER_DEFAULT` | `kreuzberg` | **`kreuzberg`** |
| ↳ `EXTRACTION_ROUTER_DIAGRAM_ENGINE` | `hybrid-diagram` | **`hybrid-diagram`** |
| ↳ `EXTRACTION_ROUTER_DIAGRAM_PROFILE` | `diagram` | **`diagram-topology`** |
| `CHUNK_SPLIT_BY` | `markdown` | `markdown` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `400` / `80` | `400` / `80` |
| `CHUNK_MIN_SIZE` | `100` | `100` _(not set → default)_ |
| `TOKENIZER_MODEL` / `TOKENIZER_REVISION` | _(empty → `EMBEDDING_MODEL`)_ / _(empty)_ | `intfloat/multilingual-e5-large`, pinned revision |
| `EMBEDDING_PROVIDER` | `openai-compat` | `openai-compat` @ `https://embed.itkdev.dk/v1` |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `intfloat/multilingual-e5-large` / `1024` | same |
| `EMBEDDING_PREFIX_DOC` | `"passage: "` | `"passage: "` |
| `ENABLE_SPARSE_EMBEDDINGS` | `true` | `true` |
| `SPARSE_EMBEDDING_MODEL` | `Qdrant/bm42-all-minilm-l6-v2-attentions` | same |
| `QDRANT_URI` / `QDRANT_INDEX` | `http://qdrant:6333` / `ingestion_files` | same |
| `INGEST_MAX_CONCURRENCY` | `4` | `4` _(not set → default)_ |
| `S3_*` | MinIO | MinIO (`http://minio:9000`), allowlisted to bucket `openwebui` |

The **Effective** column is what the parent stack's `docker-compose.yml` sets;
where it sets nothing, the service's own defaults apply.

Sidecars in play for the default flow:

| Sidecar | Role | Used by |
| --- | --- | --- |
| **MinIO** | object storage; Open WebUI stores uploaded files here | S3 fetch (JSON mode) |
| **kreuzberg** | default text/structure extraction (HTTP sidecar) | router default route |
| **gotenberg** | office→PDF→PNG rendering for the vision pass | hybrid-diagram route |
| **embed.itkdev.dk** | OpenAI-compatible dense embeddings (e5-large) | dense embedder |
| **Qdrant** | vector store (dense + sparse named vectors) | writer |

---

## 2. System context (overview)

```mermaid
flowchart LR
    OWUI["Open WebUI<br/>(EXTERNAL_INGESTION_ENGINE=external)"]
    subgraph SVC["ingestion service (FastAPI, :8000)"]
        ROUTE["PUT /api/v1/ingest"]
        PIPE["Haystack indexing pipeline"]
    end
    MINIO[("MinIO<br/>bucket: openwebui")]
    KRZ["kreuzberg sidecar"]
    GOT["gotenberg sidecar"]
    EMB["embed.itkdev.dk<br/>(e5-large dense)"]
    QDR[("Qdrant<br/>index: ingestion_files")]

    OWUI -->|"PUT (Bearer, 900s)<br/>JSON: s3_bucket/s3_key"| ROUTE
    ROUTE -->|"fetch file from S3"| MINIO
    ROUTE --> PIPE
    PIPE -->|"extract (default route)"| KRZ
    PIPE -.->|"extract (diagram route):<br/>office→PDF→PNG"| GOT
    PIPE -->|"dense embeddings"| EMB
    PIPE -->|"write points"| QDR
    ROUTE -->|"IngestResponse / IngestError"| OWUI
```

**Caller-budget contract.** The ingest PUT is fully synchronous — Open WebUI
blocks on it with a single `requests.put(timeout=EXTERNAL_INGESTION_TIMEOUT)`
(default **900s**, no retry) and marks the file `failed` if it expires. That
budget must exceed the sum of the service's slowest component read timeouts on the
vision/hybrid-diagram route — `GOTENBERG_READ_TIMEOUT` (120s) +
N×`VISION_LLM_READ_TIMEOUT` (180s per call) + embedding + Qdrant write — otherwise
the client gives up while the worker thread keeps running and, via the blue/green
overwrite, still commits a good version: the UI shows `failed` but Qdrant is
indexed. Raising the budget to 900s clears the realistic single-doc worst case; a
pathological multi-call document can still exceed it (the residual accepted for
this sync model — async ingest is the durable fix). Time spent queued behind
`INGEST_MAX_CONCURRENCY` also counts against this budget.

## 3. Request lifecycle (entry layer)

A single handler authenticates, dispatches on `Content-Type`, builds and
validates `meta` **before** touching S3 or disk, lands the file on local disk,
then offloads the blocking pipeline run to a worker thread.

```mermaid
flowchart TD
    START["PUT /api/v1/ingest"] --> AUTH{"Bearer token<br/>matches API_KEY?"}
    AUTH -->|"no / missing"| E401["401 Unauthorized<br/>(WWW-Authenticate: Bearer)"]
    AUTH -->|yes| CT{"Content-Type?"}

    CT -->|application/json| J1["validate JSON body → meta<br/>(file_id, filename,<br/>collection_name, user_id,<br/>s3_bucket, s3_key, overwrite)"]
    J1 --> JB{"collection binding OK?"}
    JB -->|no| E403b["403 INVALID_REQUEST"]
    JB -->|yes| J2{"bucket on the<br/>S3 allowlist?"}
    J2 -->|no| E403["403 INVALID_REQUEST"]
    J2 -->|yes| J3["fetch object from S3<br/>to a tempfile<br/>(size-checked, worker thread)"]
    J3 --> RUN

    CT -->|multipart/form-data| M0{"declared Content-Length<br/>> MAX_UPLOAD_BYTES + 1 MiB?"}
    M0 -->|yes| E413["413 INVALID_REQUEST<br/>(body never parsed)"]
    M0 -->|no| M1["parse form; read fields → meta<br/>(required fields)"]
    M1 --> MB{"collection binding OK?"}
    MB -->|no| E403c["403 INVALID_REQUEST"]
    MB -->|yes| M2["stream file part to tempfile<br/>(1 MB chunks, size-capped)"]
    M2 --> RUN

    CT -->|other| E415["415 Unsupported Media Type"]

    RUN["wait for a slot<br/>(INGEST_MAX_CONCURRENCY)<br/>→ run indexing pipeline<br/>(worker thread)"]
    RUN --> RESP["200 IngestResponse<br/>{status, collection_name,<br/>chunks_count, extraction}"]
    RUN -->|exception| EMAP["map error →<br/>500 + IngestError code"]

    RESP --> FIN["tempfile always deleted"]
    EMAP --> FIN
```

The collection-binding check (`user-memory-` / `file-` prefixes must match
`user_id` / `file_id`) runs before any download or disk write, so a rejected
request (400/403/413) leaves no tempfile behind.

**Threading model.** Both the blocking S3 fetch and the synchronous Haystack
pipeline run happen in worker threads, so the event loop — and the `/health` /
`/health/ready` probes — stay responsive during a long ingest. At most
`INGEST_MAX_CONCURRENCY` pipeline runs (default 4, per uvicorn worker, `0` =
unlimited) hold a thread at once; the rest wait, keeping the shared thread pool
free for S3 fetches and `DELETE`s. The tempfile is always removed, on both
success and failure.

The `meta` dict that flows into the pipeline carries:
`file_id`, `filename`, `collection_name`, `collection_type`, `user_id`,
`overwrite`, `name`, `source`. `overwrite` is a control field — stripped before
`meta` reaches Qdrant.

---

## 4. Auto-routing detail (`EXTRACTION_ENGINE=auto`)

The cached pipeline has one fixed converter slot, so the per-document engine
decision lives _inside_ a routing converter. It builds one inner converter per
routable engine at startup, then classifies and delegates per source.
Classification looks at `.csv`/`.tsv` (by extension), `.docx` (by content) and
`.pdf` (by paint order); everything else takes the default route.

```mermaid
flowchart TD
    SRC["source file"] --> CLS["classify the document"]
    CLS --> CSVX{"suffix .csv / .tsv?"}
    CSVX -->|yes| CSV["engine = csv<br/>signal = csv<br/>(row-per-chunk splitting)"]
    CSVX -->|no| EXT{"suffix == .docx?"}
    EXT -->|no| PDFX{"suffix == .pdf?"}
    PDFX -->|no| DEF["signal = default"]
    PDFX -->|yes| OCC{"occluded signal:<br/>text covered by a later opaque fill,<br/>vision endpoint set AND<br/>≤ VISION_LLM_MAX_PAGES pages?"}
    OCC -->|yes| VIS["engine = vision-llm<br/>signal = occluded<br/>profile = general"]
    OCC -->|no| DEF

    EXT -->|yes| TB{"textbox signal:<br/>≥ 20 shape/textbox text units<br/>AND ≥ 2× more text in shapes<br/>than in the body?"}
    TB -->|yes| DIAG["engine = hybrid-diagram<br/>signal = textbox<br/>profile = diagram-topology"]
    TB -->|no| RAS{"raster signal:<br/>enough large images<br/>in the document body?"}
    RAS -->|yes| DIAGR["engine = hybrid-diagram<br/>signal = raster<br/>profile = figure"]
    RAS -->|no| DEF

    DEF --> KRZ["route → EXTRACTION_ROUTER_DEFAULT<br/>= kreuzberg"]
    DIAG --> HYB["route → hybrid-diagram"]
    DIAGR --> HYB
    CSV --> STAMP
    VIS --> STAMP

    KRZ --> STAMP["stamp meta.extraction_engine<br/>+ meta.extraction_route<br/>{signal, ...metrics}"]
    HYB --> STAMP
    STAMP --> LOG["surfaced 3 ways:<br/>INFO log 'routing X -> engine=…'<br/>response.extraction<br/>meta on every chunk"]
    EXT -.->|"yes, but a zip member<br/>declares > 50 MB"| FAIL["ExtractionError →<br/>EXTRACTION_FAILED"]
```

Detection reads only the document body (plus the document properties for the
body-word count), so header/footer logos never trip the raster signal. Every
zip member read is size-capped: a member declaring more than 50 MB (a zip bomb)
raises `ExtractionError` and fails the ingest with `EXTRACTION_FAILED` rather
than being forwarded to the default engine. The thresholds are all tunable via
the `EXTRACTION_ROUTER_*` settings; the raster gate has a third, opt-in
condition not shown above: `EXTRACTION_ROUTER_MIN_IMAGE_WORD_RATIO` (default
`0` = off) additionally requires the image-area-to-word-count ratio to clear a
floor, guarding against a lone large decorative photo in a prose-heavy doc. On
any other structural surprise classification returns the **default** route.

> **Where the profile is really chosen.** The router itself only decides
> _engine + signal_ and passes along the configured
> `EXTRACTION_ROUTER_DIAGRAM_PROFILE`. The profile boxes above pair each signal
> with the profile it _yields_ in practice, because `hybrid-diagram` ignores
> the passed value on its main `.docx` path and re-inspects the file itself:
> `diagram-topology` when the labels are native text, `figure` when they are
> raster pixels. The configured value only bites for hybrid's empty-docx
> fallback or when a plain `vision-llm` diagram engine is configured instead.

**The diagram route (`hybrid-diagram`)** pairs the two engine families by their
strengths:

- **Native docx text** is the authoritative body — every label pulled verbatim
  from the document package.
- **The vision model supplies only the diagram.** Rendering goes office→PDF via
  the **Gotenberg** sidecar, then PDF→PNG locally (each page capped at 16 MP),
  then a multimodal LLM reconstructs structure. Profile is `diagram-topology`
  (Mermaid graph, labels grounded in the native text) for a _vector_ flowchart,
  or `figure` (read labels from pixels) for a flattened _raster_ image.
- Non-`.docx` sources fall through to the plain vision path.

---

## 5. Haystack indexing pipeline

Built once at startup and cached. Every stage is instrumented, so per-stage
latency shows up in the `pipeline_stage_duration_seconds` metric. For the
effective default (sparse **on**):

```mermaid
flowchart LR
    IN["sources=[file_path]<br/>meta (per request)"] --> CONV

    subgraph PIPE["cached Haystack Pipeline"]
        CONV["converter<br/>(auto-routing →<br/>kreuzberg / hybrid-diagram)"]
        SPLIT["splitter<br/>MarkdownChunker<br/>(CHUNK_SPLIT_BY=markdown)"]
        DENSE["dense embedder<br/>(e5-large @ embed.itkdev.dk)"]
        SPARSE["sparse embedder<br/>(BM42, in-process)"]
        GUARD["embedding_guard<br/>(no dense vector → fail)"]
        WRITE["writer<br/>→ Qdrant"]
    end

    CONV -->|documents| SPLIT
    SPLIT -->|documents| DENSE
    DENSE -->|documents| SPARSE
    SPARSE -->|documents| GUARD
    GUARD -->|documents| WRITE
    WRITE --> OUT["documents_written (count)"]
```

> When `ENABLE_SPARSE_EMBEDDINGS=false`, the sparse
> embedder is absent and the dense embedder feeds the guard directly. The guard
> is the last hop before the writer in both configurations.

**Chunking — the markdown chunker.** Two stages plus a merge pass:

1. Split on `#`/`##`/`###` headings (heading lines stay in the content).
2. Merge pass: sections smaller than `CHUNK_MIN_SIZE` (100) tokens absorb the
   next section while they stay under the minimum and the combined size fits
   `CHUNK_SIZE`; a trailing tiny section folds backward into the previous
   chunk when it fits. A tiny section next to a huge one is emitted alone
   rather than creating something step 3 would re-split. Merged chunks carry
   the longest common prefix of their sections' heading paths as
   `headers` / `headers_breadcrumb` (empty prefix → no breadcrumb; each
   section's own heading line survives in the content). `0` disables.
3. Token-pack only the sections that exceed the section's **effective content
   budget** using the e5-large tokenizer, with `CHUNK_OVERLAP` (80). The budget
   is `min(CHUNK_SIZE, EMBEDDING_MAX_TOKENS − prefix − breadcrumb − specials −
   margin)`, recomputed per section: the `"passage: "` prefix, this section's
   `headers_breadcrumb`, and the tokenizer's `<s>`/`</s>` all ride along at
   embed time but are invisible to `CHUNK_SIZE`. Two sections of identical
   length can therefore split differently — the one under a deep heading path
   has less room for content. A `CHUNK_SIZE` that already fits (400 under a
   512-token model) is used as-is.

Each output chunk's `meta` inherits the request `meta` and gains:

- `headers` — outermost-first breadcrumb of the section heading hierarchy
  (`[]` outside any heading),
- `headers_breadcrumb` — the same path joined with `" > "` (e.g.
  `"Setup > Docker > Networking"`); omitted when there are no headings,
- `split_id` — monotonic chunk index across the whole document,
- `extraction_engine` / `extraction_route` — stamped by the router upstream.

**Embedding.** The dense embedder is a network call to the OpenAI-compatible
endpoint (`embed.itkdev.dk`), applying the `"passage: "` document prefix. The sparse
embedder runs the BM42 model in-process, thread-capped (`EMBEDDING_THREADS`)
so it doesn't starve the event loop.

Requests go out in batches of 32, and the endpoint rejects an entire batch if
any single input exceeds `EMBEDDING_MAX_TOKENS` — which is why the chunk budget
above accounts for the prefix and breadcrumb, and why `raise_on_failure=True`
is set on the dense embedder. A `DenseEmbeddingGuard` sits between the last
embedder and the writer as a final check: Qdrant accepts a point carrying only
its sparse vector, so a dropped dense embedding would otherwise be stored as a
chunk that no vector search can ever return.

With `EMBED_HEADERS_BREADCRUMB=true` (default) both embedders prepend the
breadcrumb to the text they encode, so the vector sees
`passage: Setup > Docker > Networking\n<chunk content>` — the full section
path steers the vector (and BM42's keyword weights) while the stored
`content` stays clean; the retrieval agent hands stored content verbatim to
the answering LLM, so the breadcrumb never leaks into answer context. Chunks
without a breadcrumb embed unchanged.

---

## 6. Qdrant write, idempotency & teardown

The ingestion run wraps the pipeline with a per-`file_id` lock and a
**versioned (blue/green) overwrite**: each run stamps a fresh
`meta.ingest_version` onto its chunks (which also changes their content-hashed
document IDs), so the new version is written _alongside_ the old points — the
old version is only swept after the new one fully landed, and a failed run
tears down only its own points.

```mermaid
sequenceDiagram
    participant R as ingestion run
    participant L as per-file_id lock
    participant Q as Qdrant
    participant P as Haystack pipeline

    R->>L: acquire (serialize same file_id)
    R->>R: drop control fields from meta,<br/>stamp fresh meta.ingest_version
    R->>P: run pipeline with sources and meta
    alt success
        P-->>R: documents_written
        alt overwrite is true (default) AND chunks > 0
            R->>Q: sweep older versions of this file
            Note over Q: delete file_id points whose<br/>ingest_version differs from this run's<br/>(also sweeps pre-versioning points)
        end
        Note over R: chunks == 0 → sweep skipped:<br/>empty extraction never replaces<br/>a good index (warning + metric)
        R->>R: build extraction summary for the response
    else exception
        R->>Q: tear down only this run's points
        Note over Q: the previous version stays live.<br/>collection-not-found is swallowed
        R->>R: re-raise, route maps to IngestError code
    end
    R->>L: release
```

The old version stays searchable for the whole reindex — the only anomaly
window is the moment between write-complete and sweep, where a query can see
both versions (duplicates, not absence). If the sweep itself fails it is
swallowed with a WARNING; the next successful overwrite cleans up. Same for an
orphaned teardown: any leftover partial version matches the next sweep's
"different `ingest_version`" filter.

**Vector store.** The Qdrant collection is configured with
`embedding_dim=1024`, sparse embeddings enabled, and multitenancy HNSW
(no global graph, per-tenant subgraphs). Each point carries **two named
vectors** — a dense vector (used by the per-tenant HNSW) and a sparse vector
(`text-sparse`, Qdrant's inverted index) with the **IDF modifier**: BM42
stores only in-document term weights, so Qdrant applies collection-wide IDF
at query time. A collection created before IDF was enabled is migrated in
place at startup (no reindex).

**Startup.** `init_pipeline` forces the collection into existence, then the
startup hooks add the payload indexes and the IDF modifier — so both exist
from first boot, and `DELETE` before the first ingest returns
`chunks_deleted: 0` instead of failing. Payload indexes:

- `meta.collection_name` — keyword index marked as the tenant key; gives each
  collection its own HNSW subgraph.
- `meta.collection_type` — keyword index for admin queries.
- `meta.languages` — keyword index on the list field (MatchAny-ready).
- `meta.file_id` — keyword index; every point op (versioned sweep/teardown,
  `DELETE /api/v1/documents/{file_id}`) filters on it.
- `meta.ingest_version` — keyword index backing the blue/green overwrite's
  filters.

---

## Appendix A — Qdrant point schema

Each written point's payload:

```python
{
    "content": "<chunk text>",
    "meta": {
        "file_id":         "<Open WebUI file UUID>",   # delete/idempotency key
        "collection_name": "<file-{uuid} | knowledge_id | user-memory-{uid} | ...>",  # tenant key
        "collection_type": "file | knowledge | memory | web-search | hash-based",
        "name":            "<filename>",
        "source":          "<filename>",
        "user_id":         "<user UUID>",
        "ingest_version":  "<uuid hex>",           # blue/green overwrite key, stamped per run
        "headers":         ["<h1>", "<h2>", ...],  # markdown chunking breadcrumb
        "headers_breadcrumb": "<h1> > <h2> > ...",  # joined form, embedded when EMBED_HEADERS_BREADCRUMB; omitted when no headings
        "split_id":        <int>,                  # chunk index within file
        # Auto-routing classification (EXTRACTION_ENGINE=auto):
        "extraction_engine": "kreuzberg | hybrid-diagram | csv | ...",
        "extraction_route":  {"signal": "textbox|raster|csv|default", ...metrics},
        # Optional document-level metadata (e.g. from kreuzberg): title, subject,
        # authors, created_at, languages — omitted when missing/empty.
    }
}
```

## Appendix B — Error-code map

The route layer maps pipeline exceptions to an `IngestError` code:

| Failure | HTTP | `code` |
| --- | --- | --- |
| Bad/missing Bearer token | 401 | _(not IngestError)_ |
| Validation / bad bucket / collection mismatch / bad content-type | 400 / 403 / 415 | `INVALID_REQUEST` |
| Upload, declared multipart `Content-Length`, or S3 object exceeds `MAX_UPLOAD_BYTES` | 413 | `INVALID_REQUEST` |
| S3 fetch (404 / auth / network) | 500 | `S3_FETCH_FAILED` |
| Extraction (kreuzberg incl. non-JSON reply, vision, oversized docx member, etc.) | 500 | `EXTRACTION_FAILED` |
| Dense embedding | 500 | `EMBEDDING_FAILED` |
| Sparse embedding | 500 | `SPARSE_EMBEDDING_FAILED` |
| Qdrant write | 500 | `QDRANT_WRITE_FAILED` |
| Unclassified pipeline error | 500 | `PIPELINE_FAILED` |
| **Success** | 200 | _(IngestResponse)_ |

---

_Diagrams reflect the effective default configuration set by the parent
stack's `docker-compose.yml`; re-verify the config table against that file if
the parent stack changes._
