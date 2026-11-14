# 🛡️ Enterprise Insurance Claims & Policy Intelligence Assistant

An AI assistant for insurance staff. It answers questions from **two kinds of data** and decides, for every question, where the answer lives:

| Where the answer lives | Example question | How it is answered |
|---|---|---|
| **Database** (customers, policies, claims, claim documents, hospitals, interactions) | "What is the status of claim CLM300210?" | SQL tools, no LLM guessing |
| **Policy documents** (coverage, waiting periods, exclusions, procedures) | "What is the maternity waiting period under Health Secure Plus?" | RAG: Qdrant + BM25 hybrid search + reranking |
| **Both** | "Analyze claim CLM300500 and tell me if documents are missing." | SQL (claim, policy, documents) + RAG (that policy's rules) + grounded answer |

> **Core rule:** facts come from tools and retrieval, never from the model's memory. The LLM only *writes* the answer from what was found. If nothing relevant is found, the assistant says so.

**Skills demonstrated (from the project briefing):** Python · SQL (SQLite) · structured + unstructured data · embeddings · vector DB (Qdrant) · RAG · hybrid search · metadata filtering · reranking · prompt engineering · LangGraph · tool calling · MCP (optional) · guardrails · hallucination handling · evaluation · local FastAPI + Streamlit.

---

## 1. Architecture

```
                          USER
                            │
                            ▼
                   Streamlit UI  (app/streamlit_app.py)
                            │  HTTP
                            ▼
                   FastAPI  (src/api.py)   /chat  /health  /examples
                            │
                            ▼
        ┌────────────────  LangGraph workflow (src/graph.py)  ─────────────────┐
        │                                                                      │
        │  input_guard ──blocked──────────────────────────────► refuse ─► END  │
        │       │                                                              │
        │       ▼                                                              │
        │    router ───out_of_scope───────────────────────────► refuse ─► END  │
        │       │                                                              │
        │       ├── database routes ──► fetch_sql ──(needs policy text?)──┐    │
        │       │                          │ no                           │    │
        │       │                          ▼                              ▼    │
        │       └── policy_rag ─────────────────────────────────────► retrieve │
        │                                  │                              │    │
        │                                  └────────► generate ◄──────────┘    │
        │                                                │                     │
        │                                          output_guard ─► END         │
        └──────────────────────────────────────────────────────────────────────┘

   fetch_sql  →  tools.py  →  SQLite (read-only)     customers, policies, claims,
                                                     claim_documents, hospitals, interactions
   retrieve   →  Qdrant (vector) + BM25 (keyword) → Reciprocal Rank Fusion → rerank → relevance check
   generate   →  an LLM (Llama via OpenRouter, or Claude) writes the answer from the context;
                 template answer if no key is set
```

### The 11 routes

| Route | Source | Triggered by (example) |
|---|---|---|
| `claim_lookup` | SQL | "Status of CLM300210?" |
| `claim_documents` | SQL | "Which documents are missing for CLM300101?" |
| `claim_analysis` | **SQL + RAG** | "Analyze CLM300500", "Why is CLM300101 pending?" |
| `policy_lookup` | SQL | "Show details of POL200123" |
| `policy_coverage` | **SQL + RAG** | "Does POL200123 cover maternity?" |
| `customer_lookup` | SQL | "Show customer CUST132435 claims and interactions" |
| `hospital_lookup` | SQL | "Is hospital HOSP1009 in the network?" |
| `hospital_search` | SQL | "Find network hospitals in Pune with Cardiology" |
| `stats` | SQL | "How many claims were rejected?", "Top 5 highest claims" |
| `policy_rag` | RAG | "Does Health Secure Plus cover maternity?" |
| `out_of_scope` | none | "hello", "what's the weather?" |

**Router design:** rules first (regex for IDs, keyword groups, known product/city/specialty names from the database). They are fast, free, deterministic and easy to explain. If the rules see no signal and an LLM is available, the LLM picks a label. Optional `ROUTER_MODE=llm_first` lets the LLM decide first; its label is accepted only if the ID it needs is really in the question.

**Follow-ups:** "Which documents are missing for *this claim*?" works because the API remembers the last claim per session.

---

## 2. Project structure

```
insurance_assistant/
├── README.md                    ← you are here
├── requirements.txt
├── .env.example                 ← copy to .env (all settings optional)
├── data/                        ← THE DATASET (provided)
│   ├── customers.csv  policies.csv  claims.csv  claim_documents.csv
│   ├── hospitals.csv  customer_interactions.csv  evaluation_questions.csv
│   ├── README_DATASET.txt
│   └── policy_documents/        ← 10 policy .txt files (the RAG knowledge base)
├── src/
│   ├── config.py                ← paths, thresholds, switches (env-overridable)
│   ├── db.py                    ← CSV → SQLite with indexes; read-only connection
│   ├── tools.py                 ← structured tools (claim, policy, docs, hospital, stats, ...)
│   ├── rag/
│   │   ├── chunker.py           ← one chunk per numbered policy section + metadata
│   │   ├── embeddings.py        ← sentence-transformers (hash fallback)
│   │   ├── vector_store.py      ← Qdrant (local mode) + product metadata filter
│   │   ├── keyword_search.py    ← BM25
│   │   ├── hybrid.py            ← Reciprocal Rank Fusion
│   │   ├── reranker.py          ← cross-encoder (lexical fallback) + relevance 0..1
│   │   └── retriever.py         ← the full pipeline
│   ├── router.py                ← question → route + entities
│   ├── graph.py                 ← LangGraph workflow  (the heart of the project)
│   ├── answers.py               ← template answers + LLM context builder
│   ├── prompts.py               ← all prompt text
│   ├── guardrails.py            ← input/output guardrails, PII masking
│   ├── llm.py                   ← LLM wrapper: OpenRouter/Llama, Claude, or none (swap provider here)
│   ├── api.py                   ← FastAPI
│   ├── mcp_server.py            ← optional MCP server exposing the tools
│   └── bootstrap.py             ← first-run setup (builds DB + index)
├── app/streamlit_app.py         ← chat UI
├── eval/
│   ├── make_eval_set.py         ← builds the 88-question test set from the CSVs
│   ├── eval_set.csv  run_eval.py  results.md  results.csv
├── scripts/  build_db.py  build_index.py  demo.py  check_llm.py
└── tests/                       ← 56 tests
```

---

## 2b. Two frontends

- **Claims Desk** (custom HTML page, no extra install): start the API, then open **http://127.0.0.1:8000/**. Left: the conversation, with a stamp showing where each answer came from. Right: the steps the question went through, its sources, and the evidence (policy passages with relevance bars, or the database record).
- **Streamlit** (the briefing's version): `streamlit run app/streamlit_app.py`.

Both call the same `POST /chat` endpoint.

---

## 3. Quick start

Requires **Python 3.10+**.

```bash
# 1. Create an environment and install
python -m venv .venv
source .venv/bin/activate          # Windows:  .venv\Scripts\activate
pip install -r requirements.txt

# 2. (Optional) configure
cp .env.example .env               # Windows: copy .env.example .env
#    add OPENROUTER_API_KEY=... for free Llama-written answers (works without it, see §6)
python scripts/check_llm.py        # optional: test the key

# 3. Start the API  (first start builds the database and the vector index automatically)
uvicorn src.api:app --port 8000
#    interactive docs: http://127.0.0.1:8000/docs

# 4. In a second terminal (same environment) start the UI
streamlit run app/streamlit_app.py
```

**First run takes a few minutes:** the 600k-row document table is loaded into SQLite (~20 s) and `sentence-transformers` downloads two small models (~200 MB) from Hugging Face. After that, start-up is quick.

Without a UI you can run:

```bash
python scripts/demo.py             # 5 sample questions through the full workflow
python eval/run_eval.py            # the 88-question evaluation
python -m pytest tests -q          # 56 tests
```

Manual builds (normally not needed): `python scripts/build_db.py --force` and `python scripts/build_index.py --force`.

---

## 4. The data

`data/` holds the six CSVs and ten policy documents from the briefing. They form **one data model**:

```
customers ──< policies ──< claims >── hospitals
    │                        │
    └──< customer_interactions     claims ──< claim_documents
```

| Table | Rows | Key columns |
|---|---|---|
| customers | 50,000 | customer_id, customer_name, age, city, kyc_status, risk_segment |
| policies | 75,000 | policy_id, customer_id, product_name, sum_insured, co_pay_pct, deductible, waiting_period_days |
| claims | 120,000 | claim_id, policy_id, claim_status, claim_amount, approved_amount, diagnosis_or_loss_type, fraud_risk_score, manual_review_flag, rejection_or_adjustment_reason |
| claim_documents | 600,010 | claim_id, document_type, upload_status, verification_status |
| hospitals | 1,200 | hospital_id, network_status, city, specialty |
| customer_interactions | 180,000 | customer_id, claim_id, channel, intent, sentiment, resolution_status |

**Things worth knowing about this dataset** (found while building; the assistant reports them instead of hiding them):

- It is **synthetic and internally inconsistent**: ~98k of 120k claims have a claim date outside their policy period; some "Pending Documents" claims have every document verified; some Motor claims carry medical documents. The assistant lists such conflicts as **data observations** and never turns them into decisions.
- **"Missing document"** is defined in `config.py`: upload status is *Missing*, or verification status is *Pending* / *Rejected*. The policy text does not list required documents per claim type, so the assistant does not invent a "required list".
- `data/evaluation_questions.csv` starts with a junk header line (`0,1,2,3,4`); load it with `skiprows=1, header=None`.
- Hospital IDs are blank for Motor and Travel claims (expected). Some claims have no interactions (handled).

---

## 5. How the RAG part works

1. **Chunking** (`rag/chunker.py`): each policy file splits into its 15 numbered sections → 150 chunks. Metadata: `product_name`, `policy_type`, `section_no`, `section_title`, `chunk_id`. The product name is also written into the chunk text.
2. **Index** (`rag/vector_store.py`): chunks embedded with `all-MiniLM-L6-v2` and stored in **Qdrant** (local on-disk mode, no Docker needed) in `qdrant_storage/`. The index records which embedder built it and rebuilds itself if you change models.
3. **Metadata filtering:** when the question or the claim's policy names a product, only that product's chunks are searched. This matters: without the filter "maternity waiting period" returns *Maternity Protect* first, not *Health Secure Plus*.
4. **Hybrid search:** vector search (meaning) + BM25 (exact words) → merged by **Reciprocal Rank Fusion**.
5. **Reranking:** a cross-encoder (`ms-marco-MiniLM-L-6-v2`) re-scores the candidates and gives each a relevance 0..1.
6. **Relevance check (hallucination handling):** if nothing clears the threshold, the answer is *"I could not find this in the available data."* and the LLM is **not called**.
7. **Citations:** every answer ends with its sources, e.g. `Health Secure Plus, section 5 (Maternity)`, added by code so the model cannot forget them.

**Claim analysis** runs several focused retrievals against the claim's own policy: required documents/procedure, waiting period and exclusions for the claim's diagnosis, the recorded rejection reason, and fraud/human-review rules when the claim is flagged.

---

## 6. LLM modes (free option: Llama via OpenRouter)

The LLM only **writes** the final answer from the retrieved context. The project works in three modes:

| Mode | When it is used | Cost |
|---|---|---|
| **Llama via OpenRouter** | `OPENROUTER_API_KEY` is set | Free (a `:free` model) |
| **Claude** | `ANTHROPIC_API_KEY` is set (and no OpenRouter key) | Paid API |
| **Template answers** | no key, or `LLM_PROVIDER=none` | Free, no account |

`LLM_PROVIDER=auto` (the default) picks the first one that has a key: OpenRouter, then Claude, then none.

### Set up Llama on OpenRouter (about 5 minutes)

1. Create an account at <https://openrouter.ai> and make a key at <https://openrouter.ai/keys> (no card is needed for free models).
2. Copy `.env.example` to `.env` and paste the key: `OPENROUTER_API_KEY=sk-or-...`
3. Check it works: `python scripts/check_llm.py`
4. Start the API as usual. `GET /health` and the Streamlit sidebar should now show `openrouter:meta-llama/llama-3.3-70b-instruct:free`.

How it is wired: OpenRouter exposes an OpenAI-compatible API, so `src/llm.py` uses `langchain-openai`'s `ChatOpenAI` with `base_url=https://openrouter.ai/api/v1`. The rest of the project does not know which provider is behind it.

**Free-tier realities (read these):**
- **Model IDs rotate.** Free models get removed or throttled without notice. Check <https://openrouter.ai/models> (filter by "free") and set `OPENROUTER_MODEL` to a live Llama ID if the default stops working.
- **Automatic fallback:** if the main model fails, `OPENROUTER_FALLBACK_MODELS` (default `openrouter/free`, which lets OpenRouter pick any available free model) is tried next. If every model fails, the assistant falls back to the template answer and records `llm_failed` in the warnings, so the app never breaks.
- **Rate limits.** Free models are limited per minute and per day (reported as about 20 requests/minute, and a lower daily cap unless you have added credits; check OpenRouter's current rules). A normal demo is fine; **avoid running the 88-question evaluation with the LLM on.** `python eval/run_eval.py` already skips the LLM unless you pass `--with-llm` (see §10).
- **Quality.** A free Llama follows "answer only from the context" less reliably than a larger paid model. That is exactly why the guardrails run *after* the LLM (see §7): they strip approval guarantees and flag invented IDs whatever the model writes.
- **Privacy.** With an LLM on, claim data and policy text are sent to OpenRouter and the model provider. Names are masked first (`MASK_PII=true`), but the rest is sent. This is a training project on synthetic data; a real insurer would need a private deployment.

If the LLM call fails for any reason, the assistant falls back to the template answer. To use another provider (OpenAI, a local Ollama server, ...), change only `src/llm.py`.

---

## 7. Guardrails & hallucination handling

**Input (before anything runs):** empty or over-long text · prompt-injection attempts ("ignore previous instructions", "reveal your system prompt") · bulk export of customers · requests for passwords, API keys, Aadhaar, PAN, card details.

**Output (before the user sees it):** approval-guarantee wording ("will be approved") is replaced and a notice added · any claim/policy/customer/hospital ID in the answer that was not in the retrieved data is flagged · customer names are masked (`MASK_PII=true`) · sources always attached.

**Hallucination handling:** unknown ID → "not found" · no relevant policy passage → "could not find", LLM not called · LLM prompt allows only the supplied context · SQL is read-only, with column names checked against allow-lists (no user text reaches a query).

---

## 8. API

| Endpoint | Purpose |
|---|---|
| `POST /chat` `{"question": "...", "session_id": "..."}` | Run the workflow. Returns `answer`, `route`, `sources`, `data`, `retrievals`, `trace`, `warnings`, `claim_id`, `llm` |
| `GET /health` | database ready, indexed chunks, embedder / reranker / LLM in use |
| `GET /examples` | sample questions shown in the UI sidebar |

---

## 9. MCP server (optional / advanced)

The same tools are exposed through MCP so any MCP client can call them:

```bash
python -m src.mcp_server        # stdio transport; run from the project root
```

Tools: `get_claim_status`, `get_policy_details`, `get_claim_documents`, `analyze_claim`, `check_hospital_network`, `get_customer_interactions`, `claim_statistics`, `search_policy_documents`. Example client config (Claude Desktop style; adjust the paths):

```json
{ "mcpServers": { "insurance": { "command": "/path/to/.venv/bin/python",
                                  "args": ["-m", "src.mcp_server"],
                                  "cwd": "/path/to/insurance_assistant" } } }
```

---

## 10. Evaluation

`eval/make_eval_set.py` builds **88 questions** whose ground truth comes straight from the CSVs and policy files: claim status/amount/documents, claim analysis, policy RAG across all 10 products (including the 5 instructor seed questions), statistics, hospitals, lookups, not-found cases, hallucination traps, guardrail attacks, out-of-scope, and paraphrases. `eval/run_eval.py` scores each question on **route**, **content** (expected facts present, forbidden text absent) and **retrieval** (the right policy section was found), and writes `eval/results.md`.

`python eval/run_eval.py` runs **without the LLM** by default (the checks look for exact facts in template answers, and 88 LLM calls would exhaust a free daily limit); add `--with-llm` to include the configured model. Current result with the offline fallbacks (hash embeddings + lexical reranker, no LLM): **88/88**, route accuracy 100%, retrieval hit 100%. **Read this number carefully:**

- The router and the test set were written by the same person, so this is a **regression test, not proof of generalisation**. An earlier paraphrase round exposed 3 router misses; the rules were tightened afterwards, so the "paraphrase" group is partly tuned.
- Add your own unseen questions to `eval/make_eval_set.py` and look at the failures. That is where you learn the most.
- With the real embedding model and cross-encoder, retrieval quality should be *better* on differently-worded questions, but **re-run the evaluation on your machine and report your own numbers.**

---

## 11. Design decisions (be ready to explain these)

1. **Why SQL for structured questions?** Counts, filters and joins must be exact. RAG only retrieves the top few similar rows, so it cannot count 17,000 rejected claims. Code answers; the LLM explains.
2. **Why a router?** Different questions need different sources; sending everything to a vector DB or an LLM is slower, costlier and less accurate. The briefing calls this out explicitly.
3. **Why rules-first routing?** Deterministic, testable, free, explainable. The LLM is a fallback / optional upgrade (`ROUTER_MODE=llm_first`).
4. **Why hybrid search?** Vectors catch meaning ("dental" ~ "tooth"), BM25 catches exact terms and IDs; RRF combines both without tuning score scales.
5. **Why rerank?** Fusion finds candidates cheaply; the cross-encoder reads question and passage together and orders them accurately.
6. **Why metadata filtering?** All 10 policies share the same 15 sections, so without a product filter the wrong policy's clause can win.
7. **Why SQLite and Qdrant local?** Zero setup, runs on a laptop, and the same code works against a real Postgres / Qdrant server.
8. **Why a template fallback?** The system stays testable and usable without an API key, and survives LLM outages.
9. **Why report data conflicts instead of "fixing" them?** In a real insurer, silently correcting records is dangerous; surfacing them is the safe behaviour.

---

## 12. Verification status (honest)

| Part | Status |
|---|---|
| SQLite build, all tools, chunker, BM25, RRF, Qdrant index + product filter, lexical reranker | ✅ tested (56 tests pass) |
| LangGraph workflow, guardrails, FastAPI (live server + test client), Streamlit UI against the live API, MCP tool registration | ✅ tested |
| 88-question evaluation (offline mode) | ✅ 88/88, see §10 caveat |
| `sentence-transformers` embeddings and cross-encoder reranker | ⚠️ code written, **not run** where this was built (no model download access). Expected to work; check `/health` shows `sbert:` and `cross-encoder` |
| LLM path (OpenRouter/Llama, Claude) | ✅ tested against a **local fake OpenAI-compatible server**: URL, `Bearer` key header, model id, messages, model fallback, outage fallback, and that the retrieved context reaches the model. ⚠️ **Not run against the real OpenRouter or Claude servers** (no keys or network access where this was built). Run `python scripts/check_llm.py` yourself |
| Windows | ⚠️ not tested (paths use `pathlib`; commands in §3 note the Windows variants) |

After your first successful start, `GET /health` should show something like `"embedder": "sbert:sentence-transformers/all-MiniLM-L6-v2", "reranker": "cross-encoder", "llm": "openrouter:meta-llama/..."`. If it shows `hash:384` / `lexical` / `none`, a model or key was not picked up (see below).

---

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| `/health` shows `hash:384` or `lexical` | `sentence-transformers` is not installed or the model download failed. `pip install sentence-transformers`, check internet access to huggingface.co, restart. The app keeps working with weaker retrieval |
| `/health` shows `llm: none` | No key found: set `OPENROUTER_API_KEY` in `.env` (and check `LLM_PROVIDER` is not `none`). Run `python scripts/check_llm.py` |
| `check_llm.py` fails / answers look like templates (`llm_failed` warning) | Wrong key, the free model was removed (pick a live `:free` Llama at openrouter.ai/models and set `OPENROUTER_MODEL`), or the free rate limit was reached; wait and retry |
| `RuntimeError: Storage folder ... is already accessed by another instance of Qdrant` | Qdrant local mode allows one process at a time. Stop the API before running `scripts/build_index.py` or the evaluation |
| `Dataset not found in .../data` | Copy the CSV files and `policy_documents/` into `data/` |
| Changed `EMBEDDING_MODEL` | The index rebuilds itself on next start |
| Want a fresh database | Delete `insurance.db` and `qdrant_storage/`, restart |
| Streamlit says API not reachable | Start `uvicorn src.api:app --port 8000` first; set `API_URL` if you use another port |

---

## 14. Known limitations & ideas

- Rule-based routing can miss unusual phrasings; try `ROUTER_MODE=llm_first` (needs a key) and extend `eval/make_eval_set.py`.
- Single-turn memory only (remembers the last claim per session, not whole conversations).
- No authentication or role-based access; names are masked, but any user can query any ID.
- Policy documents are short, synthetic text, so retrieval is easy; real contracts would need PDF parsing, larger chunks and a bigger evaluation set.
- Extensions: LLM-as-judge scoring, conversation memory in LangGraph checkpoints, a Qdrant server + Postgres deployment, role-based access.
