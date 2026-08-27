# DocIntel — Project Documentation

> **This is the living technical doc.** It describes how the project actually
> works today: every file, the data flow, the tuning knobs, and the current
> state of work.
>
> `README.md` is the public-facing overview (what the project is and why it's
> good). **This file** is the internal one (how it works and where things live).
>
> **Keep it current.** Any code change must be reflected here in the same
> change — see [Maintaining this file](#maintaining-this-file).

**Last updated:** 2026-08-27

---

## 1. What this project is

DocIntel is a document question-answering system (RAG). You upload company
documents — PDF, DOCX, TXT, Markdown, or a webpage URL — and ask questions in
plain English. It answers using only what's actually in those documents, and
shows you the exact passages it used.

Three things it does beyond a basic RAG demo:

1. **Multi-stage retrieval** — hybrid search, reranking, and diversity
   selection, instead of one vector lookup.
2. **A confidence guardrail** — if retrieval is clearly bad, it skips the
   (paid) LLM call entirely instead of paying for a refusal.
3. **Multi-company workspace** — documents are grouped by company, and you can
   compare company-vs-company or document-vs-document.

---

## 2. How to run it

Two processes. Both must be running.

```bash
# Terminal 1 — backend
source venv/bin/activate
cd backend
uvicorn main:app --reload          # http://127.0.0.1:8000  (docs at /docs)

# Terminal 2 — frontend
source venv/bin/activate
cd frontend
streamlit run frontend.py          # http://localhost:8501
```

**Requirements:** Python 3.12, an `OPENAI_API_KEY` in `.env`, and Tesseract OCR
installed system-wide (`brew install tesseract`) for reading images inside PDFs.

**Common problem:** `address already in use` means the backend is already
running. Kill it first:

```bash
lsof -ti:8000 | xargs kill -9
```

**Common problem:** frontend shows `ConnectionError ... port=8000`. The backend
isn't running. Start Terminal 1 first.

---

## 3. Project layout

```
DocIntel/
├── backend/
│   ├── main.py                 FastAPI app — all routes, all pipelines
│   ├── document_ingestion.py   Read PDF / DOCX / TXT / MD / webpage → text
│   ├── chunking.py             Split text into chunks, redact PII
│   ├── pii_redaction.py        Regex redaction of emails and passwords
│   ├── embedding.py            Turn text into vectors (local model)
│   ├── chroma_db.py            Vector store: ingest, list, delete, dedupe
│   ├── retriever.py            Hybrid search, rerank, MMR, confidence
│   ├── call_llm.py             All LLM prompts and calls
│   ├── sessions_db.py          SQLite chat-history storage
│   ├── chroma_db/              Vector database files (gitignored)
│   ├── sessions.db             Chat history database (gitignored)
│   ├── uploads/                Uploaded files land here
│   └── docintel.log            Structured log of every ask/compare
├── frontend/
│   └── frontend.py             Streamlit UI — 3 tabs + session sidebar
├── README.md                   Public overview
├── PROJECT.md                  ← this file
├── requirements.txt
└── .env                        OPENAI_API_KEY (gitignored)
```

---

## 4. File-by-file: what each one does

### `backend/main.py` (~1,358 lines)
The FastAPI application. Every HTTP route lives here, and so do the three
pipelines (ask, compare-companies, compare-documents). Pipelines are written as
**generators** that stream NDJSON — one line per real stage — so the UI can show
what's actually happening instead of a fake spinner.

Key functions:

| Function | Line | Does |
|---|---|---|
| `run_ask_pipeline` | 615 | The main Q&A flow: rewrite → retrieve → guardrail → LLM |
| `run_compare_pipeline` | 878 | Same question asked against two companies |
| `run_compare_documents_pipeline` | 1044 | Diff two specific documents |
| `stream_ndjson` | 605 | Formats one streaming status line |

**History compaction** (`§2b` in the file): `HISTORY_TOKEN_BUDGET = 1200`,
`MIN_WINDOW_TURNS = 2`, `find_window_start`, `compact_history`. See §5 for how
it fits the ask flow.

`get_chat_session_context` (route `GET /sessions/{id}/context`) reports the
current split for the UI Memory bar. It reuses the same `find_window_start()`
the ask flow uses, so the displayed numbers are the real ones rather than an
estimate — and it makes no LLM call, so the frontend can safely hit it on
every Streamlit rerun.

### `backend/document_ingestion.py`
Turns any supported file into a list of `{text, content_type, page_number, ...}`
dicts. `extract_document()` dispatches by extension.

- `extract_pdf` — PyMuPDF. Pulls **text**, **tables**, and runs **OCR** on
  embedded images via pytesseract.
- `extract_docx` — python-docx
- `extract_plain_text` — .txt and .md
- `extract_webpage` — fetches and strips a live URL

### `backend/chunking.py`
Splits extracted content into retrieval-sized pieces using LangChain's
`RecursiveCharacterTextSplitter`. Tables get kept whole as one chunk (splitting a
table destroys it). PII redaction happens **here**, before anything is stored.

- `CHUNK_SIZE = 1000`
- `CHUNK_OVERLAP = 100`

Each chunk carries metadata: `chunk_id`, `document_name`, `page_number`,
`content_type`, plus `company`, `category`, and `source_hash` added later.

### `backend/pii_redaction.py`
Two regexes — email addresses and labeled passwords — replaced with placeholders.
Applied at chunk time, so raw PII never reaches the vector store or the LLM.

### `backend/embedding.py`
Local embedding model. No API cost, no network.
- `MODEL_NAME = "all-MiniLM-L6-v2"` (384 dimensions, normalized)

### `backend/chroma_db.py`
Everything that touches the vector database.

| Function | Does |
|---|---|
| `process_document` | Full pipeline: extract → chunk → classify → embed |
| `classify_and_summarize` | One LLM call that returns both category and summary |
| `store_chunks` | Writes chunks + metadata into Chroma |
| `find_duplicate` | Content-hash check (files) or URL check (webpages) |
| `list_documents` | Documents grouped with chunk counts and metadata |
| `delete_document` | Removes all chunks for one document |
| `get_document_chunks` | Pulls a document's text for comparison (capped at 60 chunks) |

- `COLLECTION_NAME = "docintel_documents"`
- `CHROMA_PATH = backend/chroma_db/`

### `backend/retriever.py`
The retrieval brain. This is where answer quality is decided.

| Function | Does |
|---|---|
| `hybrid_retrieve` | Vector search + BM25 keyword search, merged by RRF |
| `rerank` | Cross-encoder re-scores candidates by reading query+passage together |
| `mmr_select` | Picks the final set, avoiding near-duplicate chunks |
| `compute_confidence` | Turns retrieval distance into a 0–100% score |
| `confidence_band` | Maps that percent to `good` / `warn` / `critical` |

Tuning constants (**change these to change answer quality**):

```python
RRF_K              = 60     # rank-fusion smoothing
FUSION_POOL_SIZE   = 20     # candidates pulled from each search method
RERANK_POOL_SIZE   = 20     # candidates the cross-encoder reads
MMR_LAMBDA         = 0.7    # 1.0 = pure relevance, 0.0 = pure diversity
CONFIDENCE_FLOOR   = 0.35   # calibrated against real queries
CONFIDENCE_CEILING = 1.5
```

Final chunks passed to the LLM: **5** (`top_k=5` in `run_ask_pipeline`).

### `backend/call_llm.py`
Every prompt template and every LLM call. Model: OpenAI `gpt-4o-mini`.

| Function | Does |
|---|---|
| `call_llm` | Main answer generation, with `[N]` citation markers |
| `classify_document` | Assigns one of 9 categories |
| `summarize_document` | One-line document summary |
| `rewrite_query_with_history` | Turns "what about theirs?" into a standalone question |
| `format_chat_history` | Formats the rolling summary + verbatim turns for a prompt |
| `update_history_summary` | Folds aged-out turns into the rolling session summary |
| `count_tokens` / `count_turn_tokens` | Token counting (tiktoken) for the history window |
| `compare_answer` | Company-vs-company comparison |
| `compare_document_versions` | Document-vs-document Added/Removed/Changed diff |

The 9 categories: HR · Legal & Compliance · Security & IT · Engineering &
Product · Finance · Sales & Marketing · Operations & Facilities · Executive &
Strategy · Other.

`LLM_MODEL` is the single source of truth for the model name — both
`ChatOpenAI` and the tiktoken encoding derive from it, so the token counter
can never end up measuring with the wrong tokenizer.

**Rolling conversation summary.** `update_history_summary` is deliberately
*not* prose. It emits three fixed sections — companies/documents discussed,
key topics, last referent — because the summary's only job here is letting
`rewrite_query_with_history` resolve a reference like "their pricing" many
turns later. Facts never come from history (the answer prompt forbids it);
they come from retrieved chunks. So what has to survive compaction is entity
identity, not narrative — and an entity list compresses far better than a
paragraph, since a 200-turn session about five companies still only names five
companies. Sections cap independently, so when the summary is squeezed the
oldest *topics* drop while the companies list stays intact.

`SUMMARY_TOKEN_BUDGET = 1000` (~750 words) caps the summary, **enforced** by
counting the result and re-compressing once if it is over — a word cap can
only be requested of an LLM, never enforced. It is bounded rather than
unlimited because the summary is sent through *both* the rewrite chain and the
answer chain, so its size is paid twice per question.

### `backend/sessions_db.py`
ChatGPT-style chat history, stored in SQLite (`sessions.db`) — a **separate**
database from Chroma, because this holds conversations, not embeddings.

Two tables:

```sql
sessions (id, title, created_at, updated_at,
          history_summary, summarized_turns)
messages (id, session_id, question, answer, sources,
          confidence, scope_document, created_at)
```

`create_session`, `list_sessions`, `get_session_messages`, `add_message`,
`rename_session`, `delete_session`. Session titles are auto-derived from the
first question, capped at `TITLE_MAX_LENGTH = 50`.

**History compaction storage.** `history_summary` and `summarized_turns` are
read/written by `get_history_summary` and `set_history_summary`. The second is
a **watermark**: how many turns from the start of the conversation the summary
already covers. Without it there is no way to tell which turns have been
folded in, so turns would be either summarized twice or skipped silently.

These two columns are added by an `ALTER TABLE` migration in `init_db()`,
guarded on `PRAGMA table_info` — `CREATE TABLE IF NOT EXISTS` will not add
columns to a table that already exists, and `init_db()` runs on every import.
Existing rows get `NULL` / `0`, which the code already reads as "nothing
summarized yet".

`set_history_summary` is an `UPDATE` on the single sessions row, not an
append, so storage per session stays **flat** however long the conversation
runs. The `messages` table still keeps every turn verbatim — compaction only
decides what the *LLM* sees, never what the UI can replay.

### `frontend/frontend.py` (~1,378 lines)
Streamlit UI. Talks to the backend at `API_URL = http://127.0.0.1:8000`.

- **Sidebar** — chat session list: new chat, switch, rename, delete
- **Tab: Chat** — ask questions, "Ask about" document scope dropdown, streaming
  status trace, answer with hover citations, confidence meter
- **Tab: Documents** — upload files or URLs, grouped by company, category
  badges, chunk counts, delete
- **Tab: Compare** — company-vs-company or document-vs-document

Helper functions: `render_confidence`, `render_category_badge`,
`render_answer_with_citations`, `render_memory_bar`,
`fetch_session_context`.

**The Memory bar** (top of the Chat tab) shows how the session's history is
currently split — e.g. `3 summarized · 7 verbatim · 1,083/1,200 tokens`. It is
deliberately a **split** bar rather than a filling gauge: compaction here is
continuous (one turn at a time, roughly every question once past the budget),
not a single threshold event, so a fill-up-then-reset gauge would pin at ~100%
for the rest of the session and read as a permanent warning. The
summarized-vs-verbatim ratio keeps changing meaningfully instead. It renders
before the first fold too (`all 2 turns verbatim`), since a bar that appeared
out of nowhere at turn 7 would confuse more than it explains.
`fetch_session_context` returns `None` on any request failure — a missing
memory bar must never break the chat.

---

## 5. How a question gets answered

```
User types a question
   │
   ├─ compact_history()  — split history into (summary, verbatim window)
   │     ├─ find_window_start(): walk back from newest, keeping turns
   │     │                       while they fit HISTORY_TOKEN_BUDGET
   │     │                       (never fewer than MIN_WINDOW_TURNS)
   │     └─ any turn past the watermark that fell out of the window
   │        ──▶ update_history_summary() folds it in, saved to sessions.db
   │
   ├─ Is there chat history?  ── yes ──▶ rewrite_query_with_history()
   │                                     "what about theirs?"
   │                                       → "what is Atlassian's refund policy?"
   ▼
hybrid_retrieve(top_k=5)
   ├─ Vector search      → top 20
   ├─ BM25 keyword search → top 20
   ├─ Reciprocal Rank Fusion merges both
   ├─ Cross-encoder reranks all 20
   └─ MMR picks final 5 (relevance vs. variety)
   ▼
compute_confidence() → percent + band
   │
   ├─ band == "critical" AND not scoped to one document
   │     └──▶ GUARDRAIL: skip the LLM entirely, return "no answer"
   │          (saves the API call — it would only refuse anyway)
   │
   └─ otherwise ──▶ call_llm() with those 5 chunks only
   ▼
Answer with [1] [2] citation markers
   ▼
Frontend renders: answer + hover citations + confidence meter
   ▼
add_message() saves the turn to sessions.db
```

**Why the window is measured in tokens, not turns.** Answer length varies
enormously here — the answer prompt asks for reformatted markdown tables and
`### Topic` sections, so one table-heavy answer can cost 10x a one-line
refusal. "Last N turns" would therefore mean wildly different prompt costs for
the same setting. A token budget keeps more turns when they are cheap and
fewer when they are expensive.

`MIN_WINDOW_TURNS = 2` is a hard floor that overrides the budget, because a
single huge answer could otherwise exceed the whole budget by itself and leave
the window **empty** — exactly when a follow-up is most likely, and with
nothing verbatim for the rewriter to resolve it against. Note the floor turns
still *count* against the budget; the floor only guarantees a minimum turn
count.

`find_window_start` is monotonic in history length (past turns' token counts
never change), which is what keeps the `summarized_turns` watermark
consistent — if the boundary could move backwards, turns would be summarized
twice.

**Cost shape:** short sessions never summarize at all — until the window
crosses the budget, nothing has aged out and no summary call happens. In
steady state it is roughly one extra call per question (measured: 20 questions
→ 17 fold calls), but each one is small and *fixed size* — the existing
summary plus the one turn that just aged out — whether you are on question 10
or question 200. Without compaction, question 200 would send 200 turns through
two chains.

**Compaction is skipped entirely** when there is no `session_id` (nowhere to
persist a summary): older turns are just dropped, and no extra LLM call is
made.

**Important detail about the guardrail:** it only short-circuits for
*whole-corpus* questions. If you scoped the question to one document with the
"Ask about" dropdown, low confidence just means the wording doesn't match well —
not that the answer is missing. (Confirmed in testing: the LLM answered
correctly from scoped chunks even at 2% confidence.)

## 6. How a document gets in

```
Upload (PDF / DOCX / TXT / MD / URL)
   ▼
find_duplicate()  ── already have it? ──▶ stop, tell the user
   ▼
extract_document()      text + tables + image OCR
   ▼
chunk_document()        1000 chars, 100 overlap
   ▼
redact_pii()            emails and passwords stripped
   ▼
classify_and_summarize()  ONE LLM call → category + summary
   ▼
embed locally (MiniLM-L6-v2, no API cost)
   ▼
store_chunks() → ChromaDB
   ▼
Show the summary to the user
```

---

## 7. API routes

| Method | Route | Does |
|---|---|---|
| `GET` | `/` | Health check |
| `POST` | `/documents/upload` | Upload a file |
| `POST` | `/documents/upload-url` | Ingest a webpage |
| `GET` | `/documents` | List all documents |
| `DELETE` | `/documents` | Delete a document |
| `POST` | `/ask` | Ask a question (streams NDJSON) |
| `POST` | `/compare` | Compare two companies |
| `POST` | `/compare-documents` | Diff two documents |
| `POST` | `/sessions` | New chat session |
| `GET` | `/sessions` | List sessions |
| `GET` | `/sessions/{id}` | Get one session's messages |
| `GET` | `/sessions/{id}/context` | How history splits between summary and verbatim window (powers the UI Memory bar) |
| `PATCH` | `/sessions/{id}` | Rename a session |
| `DELETE` | `/sessions/{id}` | Delete a session |

Interactive docs: <http://127.0.0.1:8000/docs>

---

## 8. Tech stack and why

| Layer | Choice | Why this one |
|---|---|---|
| API | FastAPI + Uvicorn | Streaming NDJSON, auto docs |
| Orchestration | LangChain (LCEL) | Standard chains, swappable pieces |
| LLM | OpenAI `gpt-4o-mini` | Cheap enough to call per question |
| Embeddings | `all-MiniLM-L6-v2` (local) | Free, fast, no network |
| Vector store | ChromaDB (persistent) | Local, no server to run |
| Keyword search | `rank-bm25` | Tiny dependency, transparent |
| Reranking | `sentence-transformers` CrossEncoder | **Zero** new dependencies — already installed for embeddings |
| Chat history | SQLite | Single-machine app; no Postgres needed |
| Token counting | `tiktoken` | **Zero** new dependencies — already pulled in by `langchain-openai` |
| Frontend | Streamlit | Fast to build, Python-only |
| PDF parsing | PyMuPDF + pytesseract | Text, tables, and OCR in one library |

**Cost note:** embedding and reranking are both local and free. The only paid
calls are: one classify+summarize call per upload, one rewrite call per
follow-up question, one answer call per question, and — only once a session
grows past `HISTORY_TOKEN_BUDGET` — one small history-compaction call per
question. That last one replaces an unbounded cost: without it, history grows
linearly and is paid twice per question (rewrite + answer).

---

## 9. Current state

**Working and tested**
- Multi-format ingestion (PDF/DOCX/TXT/MD/URL) with tables and image OCR
- Hybrid search + cross-encoder reranking + MMR
- Conversational query rewriting for follow-ups
- Token-based history compaction with a rolling per-session summary, with a
  "Memory" bar in the Chat tab showing the summarized/verbatim split
- Confidence meter, calibrated
- Two-layer guardrail (pre-LLM skip + post-LLM cleanup)
- Inline `[N]` citations with hover popups
- Duplicate detection by content hash / URL
- 9-category auto-classification + auto-summary
- PII redaction (emails, labeled passwords)
- Multi-company grouping and document management
- Compare: company-vs-company and document-vs-document
- Streaming "what it's doing" trace + structured logging
- Document-scoped search ("Ask about" dropdown)

**In progress — not yet committed** (as of 2026-08-27)
- Chat session history, ChatGPT-style: `backend/sessions_db.py` (new),
  plus session routes in `main.py` and the sidebar in `frontend.py`.
  `git status` shows these as modified/untracked.
- Token-based history compaction (2026-08-27): the `§2b` block in `main.py`,
  the summarizer in `call_llm.py`, and the two new `sessions` columns.
  Boundary math is covered by an offline test (LLM stubbed, no API calls).
  First live folds confirmed on 2026-08-27: the summary correctly preserved
  both `Atlassian` and the exact filename `Atlassian_Customer_Agreement.pdf`
  in its COMPANIES / DOCUMENTS section, which is the property the design
  depends on. Still unverified: whether a pronoun-only follow-up that depends
  on an already-folded turn gets rewritten correctly.

**Known gaps / not done**
- No automated tests (except the throwaway compaction boundary check, which
  lives in the scratchpad and is not in the repo)
- History compaction is lossy by design: at extreme session length the oldest
  *topics* fall off the summary. The lossless alternative — embedding aged-out
  turns into a second Chroma collection and *retrieving* past turns by
  relevance instead of compressing them — was considered and deferred, since
  it needs a separate collection (conversation turns must never surface as
  citable document sources) plus per-session filtering and deletion wiring
- No RAGAS or formal evaluation harness
- Single-user; no authentication
- Multilingual works incidentally (embeddings are multilingual-ish) but was
  never explicitly designed or tested for it

---

## 10. Things that bit us before

Recorded so they don't get re-litigated:

- **Two `chroma_db/` folders.** A stray one was created at the repo root because
  of a relative path. `CHROMA_PATH` is now anchored to `Path(__file__).parent`.
  Both are gitignored.
- **Uploading a PDF and asking about it gave nothing.** Whole-corpus search
  didn't know which document you meant. Fixed with the "Ask about" dropdown, and
  the guardrail was then made scope-aware.
- **Webpage uploads double-embedded.** `create_embeddings()` was called, then
  `store_chunks()` re-embedded via the vectorstore anyway.
- **Answers came back topic-by-topic instead of as prose.** Prompt template
  issue in `call_llm.py`.
- **Confidence read 0% on valid questions.** `CONFIDENCE_FLOOR` / `CEILING`
  needed recalibration against real relevant *and* irrelevant queries. Current
  values are 0.35 / 1.5.

---

## 11. Maintaining this file

This file is only useful if it is true. The rule lives in `CLAUDE.md`, and it is:

> **After any code change, update `PROJECT.md` in the same change.**

Specifically, update:

| If you change... | Update this section |
|---|---|
| Added/removed/renamed a file | §3 layout and §4 file-by-file |
| Changed a tuning constant | §4 (`retriever.py` block) |
| Changed the ask or ingest flow | §5 or §6 diagram |
| Added/changed a route | §7 |
| Added a dependency | §8 |
| Finished or started a feature | §9 current state |
| Hit and fixed a confusing bug | §10 |

And bump **Last updated** at the top.
