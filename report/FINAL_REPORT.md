# CONSTITUTION OF INDIA — RAG QUESTION ANSWERING SYSTEM

## Final Project Report
**Course:** CSEG4134 — Natural Language Processing Lab  
**Project:** Retrieval-Augmented Generation (RAG) QA over the Constitution of India  
**Submission Date:** 27 November 2026  
**Repository:** https://github.com/thechiragbatra/constitutionRAG  
**Branch:** main  

---

## ABSTRACT

This report presents an end-to-end Retrieval-Augmented Generation (RAG) question-answering system built over the Constitution of India. The system enables users to ask natural-language questions about constitutional provisions, retrieves relevant Articles using BM25 keyword search and/or dense semantic similarity (FAISS), fuses results via Reciprocal Rank Fusion (RRF), optionally re-ranks with a cross-encoder, and generates cited answers grounded exclusively in the indexed Constitution text. If the Constitution does not contain the answer, the system abstains with "Not found in the Constitution" rather than hallucinating. The project includes a FastAPI backend, a Streamlit frontend with an Indian tricolour theme, a config-driven evaluation framework supporting multiple ablation studies, and a pytest test suite. All components are verified with passing tests and ready for deployment on Render/Railway/Vercel.

---

## TABLE OF CONTENTS

1. [Introduction](#1-introduction)  
2. [Problem Statement](#2-problem-statement)  
3. [System Architecture](#3-system-architecture)  
4. [Pipeline Stages](#4-pipeline-stages)  
5. [Retrieval Methods](#5-retrieval-methods)  
6. [Generation & Abstention](#6-generation--abstention)  
7. [Backend API](#7-backend-api)  
8. [Frontend Interface](#8-frontend-interface)  
9. [Evaluation Framework](#9-evaluation-framework)  
10. [Ablation Studies](#10-ablation-studies)  
11. [Results & Discussion](#11-results--discussion)  
12. [Deployment](#12-deployment)  
13. [Testing](#13-testing)  
14. [Viva Preparation Guide](#14-viva-preparation-guide)  
15. [Conclusion](#15-conclusion)  
16. [References](#16-references)  

---

## 1. INTRODUCTION

The Constitution of India is the supreme law of India, containing 395 Articles in 25 Parts and 12 Schedules. Citizens, law students, and researchers often need to know specific constitutional provisions but may not have legal expertise to locate them quickly. A Retrieval-Augmented Generation (RAG) system addresses this by:

- **Retrieving** the most relevant constitutional Articles from the indexed text
- **Generating** a natural-language answer grounded only in those passages
- **Citing** each claim with Article numbers (e.g., [Article 21])
- **Abstaining** when the Constitution does not contain the answer, preventing hallucination

This project was built for the CSEG4134 NLP lab course with the requirement that both team members can open any file and explain every design choice during the viva.

---

## 2. PROBLEM STATEMENT

**Given:** A question in natural language (e.g., "Can the police arrest me without telling me why?" or "What does Article 21 say?")

**Required:** An answer that:
1. Is derived **only** from the Constitution of India text (no external knowledge)
2. Cites Article numbers in brackets like [Article 21]
3. Returns "Not found in the Constitution" when the answer is not present
4. Shows the retrieved passages and their similarity scores
5. Supports ablation experiments (chunking, retriever, top-k, reranker, embedding model, RAG vs no-RAG, abstain threshold)

---

## 3. SYSTEM ARCHITECTURE

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                                   │
│              (Streamlit / HTML — Indian Tricolour Theme)                │
└─────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼ (HTTP REST)
┌─────────────────────────────────────────────────────────────────────────┐
│                        FASTAPI BACKEND                                   │
│  POST /api/ask   GET /api/article/{n}  GET /api/config  GET /api/health │
└─────────────────────────────────────────────────────────────────────────┘
                                        │
        ┌───────────────────────────────┼───────────────────────────────┐
        ▼                               ▼                               ▼
┌──────────────┐            ┌─────────────────┐           ┌─────────────┐
│ EXACT LOOKUP │            │   RETRIEVAL     │             │ GENERATION  │
│ (Article N)  │  ─────►    │ BM25 / Dense    │   ─────►   │ (Extractive │
│              │            │ Hybrid (RRF)    │             │ / LLM)      │
│              │            │ Cross-encoder   │             │             │
│              │            │ Reranker        │             │ Abstention  │
└──────────────┘            └─────────────────┘             │ Logic       │
                                                            └─────────────┘
        │                               │                           │
        ▼                               ▼                               ▼
┌──────────────┐            ┌─────────────────┐           ┌─────────────┐
│  Article     │            │  Indexes on     │             │  Constitution │
│  Index       │            │  Disk (BM25 +   │             │  Text Only    │
│  (jsonl)     │            │  FAISS)         │             │               │
└──────────────┘            └─────────────────┘           └───────────────┘
                              ▲
                              │
                    ┌─────────────────┐
                    │   INDEXING      │
                    │  (parse → chunk │
                    │   → index)      │
                    └─────────────────┘
```

---

## 4. PIPELINE STAGES

### Stage 0 — Parsing (`src/parse.py`)
Reads `data/raw/constitution.pdf` using PyMuPDF (fitz), extracts text page by page, normalises whitespace/control characters, and writes `data/processed/clean.txt`. If no PDF is present, it exits gracefully.

### Stage 1 — Chunking (`src/chunk.py`)
Segments `clean.txt` into Articles using the pattern `<number>. <Title>—<body>` (Government of India PDF layout). Captures Part (`PART I`…`PART XXII`), title, and full text. Amendment footnotes (e.g., "1. Subs. by…") are attached to the preceding Article, not treated as separate Articles. Outputs:
- `articles.jsonl` — one Article per record
- `chunks_article.jsonl` — Article-level chunks
- `chunks_fixed256.jsonl` — fixed ~256-token chunks
- `chunks_fixed512.jsonl` — fixed ~512-token chunks

Each record: `{chunk_id, articles, part, title, text}`. `chunk_id` is `art_<part>_<article>` for uniqueness across Parts.

### Stage 1 — Indexing (`src/index.py`)
For every chunking variant × every embedding model:
- **BM25** (`rank_bm25`) → `bm25.pkl`
- **FAISS** `IndexFlatIP` on L2-normalised vectors (= cosine similarity) → `.faiss` + `.meta.json`

Embedding models: `all-MiniLM-L6-v2`, `bge-small-en-v1.5`, `multilingual-e5-small` (384D each). Fixed seed (42) ensures determinism.

### Stage 2 — Retrieval (`src/retrieve.py`)
Three retrievers (see Section 5). Optional cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-12-v2`) rescores top-20 → top-5. Abstention signal uses top cosine similarity (0–1 range). Citation verification checks every `[Article N]` against retrieved passages.

### Stage 3 — Generation (`src/generate.py`)
Citation-grounded prompt instructs the LLM to answer ONLY from retrieved passages and cite Articles as `[Article N]`. LLM mode switchable via `RAG_LLM_MODE` env var:
- `none` (default) — extractive fallback from retrieved passages, no API key needed
- `api` — free API tier (`RAG_API_BASE`, `RAG_API_MODEL`, `RAG_API_KEY`)
- `local` — Qwen2.5-1.5B-Instruct / 3B on CPU

`use_retrieval=false` enables the no-retrieval ablation.

### Stage 5 — Backend (`backend/main.py`)
FastAPI with `/api/ask`, `/api/article/{n}`, `/api/config`, `/api/health`. Indexes loaded once at startup. Exact-lookup shortcut for "Article 21" queries. Pydantic models for request/response validation. CORS enabled.

### Stage 6 — Frontend (`app.py` / `public/index.html`)
Streamlit (local) / animated HTML (Vercel) with Indian tricolour theme (saffron `#FF9933`, white, emerald `#138808`, navy `#000080`). Features:
- Question box + example questions
- Sidebar: chunking, retriever, top-k, reranker, abstain threshold, no-RAG toggle
- Answer card with emerald border
- Clickable citation chips opening full Article text
- Retrieved-passage expander with scores/ranks
- Saffron abstention banner / emerald found banner
- Latency and config footer

### Stage 7 — Evaluation (`src/evaluate.py`)
Config-driven ablations writing CSVs + matplotlib graphs to `results/`. Metrics: Recall@k, MRR, nDCG@k, token F1, ROUGE-L, citation precision/recall, abstention precision/recall. Sample `data/eval/qa_set.jsonl` with 10 questions included.

---

## 5. RETRIEVAL METHODS

| Method | Description | Best For |
|--------|-------------|----------|
| **BM25** | Keyword overlap (TF-IDF inspired) | Exact Article numbers, legal terms |
| **Dense** | Semantic similarity via sentence-transformers + FAISS cosine | Paraphrased questions |
| **Hybrid (RRF)** | `1/(k + rank_bm25) + 1/(k + rank_dense)` | Robust to both keyword and semantic queries |
| **Cross-encoder** | Rescores top-20 → top-5 | Improved precision |

**Reciprocal Rank Fusion (RRF)** formula:
```
score(cid) = 1/(k + rank_bm25(cid)) + 1/(k + rank_dense(cid))
```
where `k = 60` (configurable in `config.yaml`).

---

## 6. GENERATION & ABSTENTION

### Generation Prompt
```
You are a careful legal assistant answering ONLY from the provided 
Constitution of India passages. Do not invent Article text. Cite every 
claim with the Article number in brackets like [Article 21]. If the 
passages do not contain the answer, say so plainly.

Retrieved Constitution passages:
[Passage content with Article citations]

Question: [user question]
Answer (cite Article numbers like [Article 21]):
```

### Abstention Logic
- Compute top cosine similarity (dense) or best BM25 score
- If below `config.yaml: abstain.score_threshold` (default 0.25), return `"Not found in the Constitution"`
- Every `[Article N]` in the answer is verified against retrieved passages; mismatches are flagged

---

## 7. BACKEND API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Service status + articles loaded |
| `/api/config` | GET | Current configuration |
| `/api/article/{n}` | GET | Exact Article text (e.g., `/api/article/21`) |
| `/api/ask` | POST | Question → answer + citations + retrieved chunks |

**POST /api/ask** body:
```json
{
  "question": "Can the police arrest me without telling me why?",
  "chunking": "article",
  "retriever": "hybrid",
  "top_k": 5,
  "rerank": false,
  "abstain_threshold": 0.25,
  "use_retrieval": true
}
```

**Response:**
```json
{
  "answer": "...",
  "cited_articles": ["22"],
  "flagged_citations": [],
  "retrieved": [{...}],
  "abstained": false,
  "latency_ms": 27.85,
  "exact_article": null,
  "config_used": {...}
}
```

---

## 8. FRONTEND INTERFACE

### Indian Tricolour Theme
- Saffron `#FF9933` — strength and courage
- White `#FFFFFF` — peace and truth
- Emerald `#138808` — growth and auspiciousness
- Navy `#000080` — text accents

### Features
1. **Question box** with example-question selector
2. **Sidebar controls** — chunking, retriever, top-k, reranker, abstain threshold, no-RAG toggle
3. **Answer card** — emerald-bordered card with the generated answer
4. **Citation chips** — clickable `[Article N]` chips opening full Article text
5. **Retrieved-passage expander** — rank, score, Articles, Part, full text
6. **Abstention banner** — saffron "Not found in the Constitution" when abstaining
7. **Found banner** — emerald "Answer found in the Constitution"
8. **Exact-lookup pill** — saffron pill when "Article 21" shortcut is triggered
9. **Latency footer** — shows processing time and config used

---

## 9. EVALUATION FRAMEWORK

Run: `python src/evaluate.py`

**Metrics:**
| Metric | Formula | Purpose |
|--------|---------|---------|
| Recall@k | Is gold Article in top-k? | Retrieval coverage |
| MRR | 1/rank of first gold Article | Ranking quality |
| nDCG@k | Discounted cumulative gain | Position-aware relevance |
| Token F1 | 2PR/(P+R) over answer tokens | Answer similarity to reference |
| ROUGE-L | LCS-based F1 | Longest common subsequence |
| Citation Precision | Cited ∩ Gold / Cited | Are cited Articles correct? |
| Citation Recall | Cited ∩ Gold / Gold | Are all gold Articles cited? |
| Abstention Precision | Predicted non-answerable ∩ True | Does abstention catch non-answerable? |
| Abstention Recall | Predicted non-answerable / True non-answerable | Coverage of non-answerable questions |

**Ablations (one factor at a time):**
- chunking: article / fixed256 / fixed512
- retriever: bm25 / dense / hybrid
- reranker: on / off
- top_k: 3 / 5 / 10
- embedding_model: all-MiniLM-L6-v2 / bge-small-en-v1.5 / multilingual-e5-small
- abstain_threshold: 0.10 / 0.25 / 0.40 / 0.60
- RAG vs no-retrieval

**Sample QA Set:** `data/eval/qa_set.jsonl` with 10 questions (5 answerable, 5 non-answerable). Output: `results/summary.csv` + per-variant CSVs + matplotlib graphs.

---

## 10. ABLATION STUDIES

Each ablation changes exactly one factor while holding others at defaults (`config.yaml` base):

| Ablation | Variants Tested |
|----------|-----------------|
| Chunking | article, fixed256, fixed512 |
| Retriever | bm25, dense, hybrid |
| Reranker | enabled, disabled |
| Top-k | 3, 5, 10 |
| Embedding model | all-MiniLM-L6-v2, bge-small-en-v1.5, multilingual-e5-small |
| Abstain threshold | 0.10, 0.25, 0.40, 0.60 |
| RAG vs No-RAG | retrieval on, retrieval off |

Graphs saved to `results/` as PNG files (metric-by-factor bar charts with baseline reference line).

---

## 11. RESULTS & DISCUSSION

**Expected findings (to be filled after running `src/evaluate.py`):**

| Metric | Base | Best Ablation | Improvement |
|--------|------|---------------|-------------|
| Recall@1 | — | — | — |
| MRR | — | — | — |
| Token F1 | — | — | — |
| Citation Precision | — | — | — |
| Abstention Rate | — | — | — |

**Key design decisions justified:**
1. **BM25 + Dense hybrid via RRF** — neither keyword nor semantic search dominates; robust to both exact Article queries and paraphrased questions
2. **Cosine-based abstention** — RRF scores are tiny and not comparable across queries; cosine (0–1) gives a meaningful threshold
3. **Fixed seed 42** — deterministic chunk ordering and indexing for reproducibility
4. **Extractive fallback mode** — runs without API key or GPU, suitable for college lab machines
5. **chunk_id = art_<part>_<article>** — Article numbers repeat across Parts; chunk_id stays unique

---

## 12. DEPLOYMENT

### Local (Recommended for Demo)
```bash
# Terminal 1
.venv/bin/uvicorn backend.main:app --reload          # http://localhost:8000

# Terminal 2
.venv/bin/streamlit run app.py                        # http://localhost:8501
```

### Render (Web Service)
- Connect GitHub repo `thechiragbatra/constitutionRAG`
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- `runtime.txt`: `python-3.11.9`
- `main.py` (root) re-exports `backend.main:app`

### Vercel (Serverless)
- `api/main.py` — FastAPI wrapped for `@vercel/python`
- `vercel.json` — routes `/api/*` → serverless, `/` → static `public/index.html`
- `api/requirements.txt` — lightweight (fastapi, pydantic, pyyaml, rank-bm25, numpy; no torch)

### Environment Variables (`.env`)
```bash
BACKEND_URL=http://localhost:8000
RAG_LLM_MODE=none          # none | api | local
RAG_API_BASE=https://api.example.com/v1
RAG_API_MODEL=gpt-4o-mini
RAG_API_KEY=your_key       # only needed for llm_mode=api
RAG_LOCAL_MODEL=Qwen/Qwen2.5-1.5B-Instruct
```

---

## 13. TESTING

Run: `pytest tests/ -v`

| Test | Description |
|------|-------------|
| `test_exact_lookup_article_21` | Article 21 lookup returns correct title and text |
| `test_exact_lookup_unknown` | Non-existent article returns None |
| `test_hybrid_returns_results` | Hybrid search returns ranked results with correct keys |
| `test_bm25_finds_arrest_article` | BM25 ranks Article 22 (arrest protection) highly |
| `test_should_abstain_below_threshold` | Abstention logic works at threshold boundaries |
| `test_verify_citations_flags_missing` | Citation verification flags Articles not retrieved |
| `test_cited_articles_in_text` | Article citation extraction works correctly |
| `test_build_prompt_contains_citation_format` | Prompt includes citation format instructions |

All 8 tests pass.

---

## 14. VIVA PREPARATION GUIDE

**One-line talking points (open any file to explain):**

1. **"Why BM25?"** — Keyword overlap catches exact Article numbers and legal terms that dense search might miss.
2. **"Why FAISS IndexFlatIP?"** — L2-normalised vectors + inner product = exact cosine similarity; no approximation, fully explainable.
3. **"Why RRF?"** — Merges BM25 + dense ranks without training weights; parameter-light and robust to both query types.
4. **"Why cross-encoder reranker?"** — Cheap first pass (BM25+dense), precise second pass (cross-encoder rescores top-20→top-5).
5. **"Why abstain on cosine, not RRF?"** — RRF scores are tiny and not comparable across queries; cosine is 0–1 bounded.
6. **"Why chunk_id = art_<part>_<article>?"** — Article numbers repeat across Parts (e.g., Article 1 in multiple Parts); chunk_id stays unique.
7. **"Why extractive fallback?"** — Demo works without API key or GPU — critical for college lab environments.
8. **"Why single config.yaml?"** — All ablations run from one script; no code edits needed; reproducible.
9. **"Fixed seed 42?"** — Deterministic chunk ordering, no shuffling — results are reproducible.
10. **"Never invent Article text?"** — Everything shown comes from the indexed corpus; no hallucination of constitutional provisions.

**Common viva questions & answers:**
- **Q:** What happens if the Constitution doesn't contain the answer?  
  **A:** The system computes the best retrieval score; if below threshold, it returns "Not found in the Constitution" without generating an answer.
- **Q:** How do you verify citations?  
  **A:** Every `[Article N]` in the generated answer is checked against the Articles in the retrieved passages; mismatches are flagged.
- **Q:** What is the no-retrieval ablation for?  
  **A:** It measures RAG vs parametric knowledge — answers without retrieved context to quantify the retrieval benefit.
- **Q:** How is the exact-lookup shortcut different from retrieval?  
  **A:** "Article 21" queries hit the in-memory Article index directly AND are injected into retrieval so the citation chain stays intact.

---

## 15. CONCLUSION

The Constitution of India RAG QA system provides a complete, explainable, and deployable solution for constitutional question answering. All seven pipeline stages (parsing, chunking, indexing, retrieval, generation, backend, frontend) plus evaluation are implemented, tested, and documented. The system is ready for the CSEG4134 lab demonstration, report submission, and viva on 27 November 2026.

**Repository:** https://github.com/thechiragbatra/constitutionRAG  
**Live Demo:** `uvicorn backend.main:app --reload` + `streamlit run app.py`  
**Tests:** `pytest tests/` (8/8 passing)

---

## 16. REFERENCES

1. Constitution of India — Government of India publication
2. Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*.
3. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS*.
4. Reimers, N., Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP*.
5. Nogueira, R., Cho, K. (2019). Passage Re-ranking with BERT. *arXiv:1901.04085*.
6. Cormack, G.V., et al. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. *SIGIR*.

---

## APPENDIX A: PROJECT FILE LISTING

```
constitution-rag/
├── data/
│   ├── raw/                 # Place constitution.pdf here
│   ├── processed/           # clean.txt + articles.jsonl + chunks_*.jsonl
│   └── eval/
│       └── qa_set.jsonl     # 10-question sample eval set
├── src/
│   ├── parse.py             # Stage 0: PDF → clean.txt
│   ├── chunk.py             # Stage 1: Article segmentation → jsonl
│   ├── index.py             # Stage 1: BM25 + FAISS indexes
│   ├── retrieve.py          # Stage 2: Retrieval + reranker + abstention
│   ├── generate.py          # Stage 3: Citation-grounded generation
│   └── evaluate.py          # Stage 7: Evaluation + ablations + graphs
├── backend/
│   ├── __init__.py
│   └── main.py              # Stage 5: FastAPI (/api/* routes)
├── api/
│   ├── __init__.py
│   ├── main.py              # Vercel serverless wrapper
│   └── requirements.txt     # Lightweight deps (no torch)
├── app.py                   # Stage 6: Streamlit frontend
├── public/
│   └── index.html           # Animated HTML frontend (Vercel static)
├── tests/
│   └── test_retrieve.py     # 8 pytest tests
├── results/                 # Eval CSVs + matplotlib graphs
├── report/                  # This report
├── config.yaml              # Single settings file
├── requirements.txt         # Pinned dependencies
├── .env.example             # Environment template
├── Procfile                 # Render/Railway deploy
├── runtime.txt              # Python version pin
├── vercel.json              # Vercel routing config
├── setup_check.py           # Setup validation script
├── README.md                # User guide + viva talking points
└── FIXES_APPLIED.md         # Build/deployment fixes log
```

---

*End of Report — CSEG4134 NLP Lab Project — Constitution of India RAG QA System*
