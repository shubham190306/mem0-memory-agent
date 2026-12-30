# Memory Agent — Long-Term Memory for AI Agents

An AI agent that remembers facts about its users across sessions: it
extracts facts from conversation, stores them as searchable memories,
recalls the relevant ones when asked, updates them when they change,
and deletes them on request.

Built to explore how production memory systems (Mem0-style) work under
the hood — implemented locally in Python so every part is inspectable,
with a measured evaluation of recall quality. Runs **free and offline,
with no API key**.

## Simple explanation

Normal chatbot = student with no notebook. Chat ends, everything forgotten.

This agent = student with a notebook:
1. You tell it a fact → it writes the fact in the notebook.
2. Later (even after restart) you ask a question → it searches the
   notebook, finds the matching page, answers from it.
3. Fact changes ("I live in Bengaluru now") → it crosses out the old
   line and writes the new one. No duplicates.
4. You say "forget ..." → it tears out that page.

"Self-learning" does **not** mean the model retrains itself. It means
long-term memory stored outside the model. This is RAG where the
documents are the user's own facts.

## Architecture

| Stage | Production memory systems | This implementation |
|---|---|---|
| Extract facts from chat | LLM extraction (e.g. Mem0) | Rule-based extractor (regex patterns) |
| Text → vector | Embedding model | bge-small sentence embeddings (384-dim, local ONNX); GloVe + hashing fallbacks |
| Vector storage/search | Vector database (e.g. Qdrant) | JSON store + cosine similarity, per-user isolation |
| Answer using memories | LLM with retrieved context | Template answer citing the memory + match score |

`mem0_real.py` contains the Mem0 Cloud / Mem0 OSS + Qdrant integration
path for production use. It is reference code, not run by the demo.

## Run it

```bash
python3 demo.py              # scripted: learn -> restart -> recall -> update -> forget
python3 memory_agent.py      # chat (auto-picks strongest embedder available)
python3 -m unittest -v       # 10 tests, zero dependencies
pip install -r requirements.txt   # optional: real semantic embeddings
python3 eval_recall.py       # golden-set recall eval across embedders
```

Try in interactive mode: `My name is Aarav`, stop it, start it again,
ask `What is my name?` — it still knows. That restart is the whole point.

## Recall evaluation (golden set, `eval_recall.py`)

8 seeded memories, 24 questions: 18 answerable (half paraphrased with no
shared keywords, e.g. "Which food is dangerous for me?" → allergy) and 6
unanswerable, where recalling anything is a false alarm.

| Embedder | Ranking top-1 | Top-1 after threshold | False alarms | Median latency |
|---|---|---|---|---|
| Hashing (word match) | 9/18 | 8/18 | 3/6 | 0.06 ms |
| GloVe (word meaning) | 13/18 | 8/18 | 5/6 | 0.08 ms |
| **bge-small (sentence meaning)** | **17/18** | 10/18 | **0/6** | ~7 ms |

The interesting result: bge *ranks* the right memory first 17/18 times,
but similarity alone can't separate "What is my mother's name?" (0.63)
from real questions — so the shipped threshold (0.65) is precision-first,
trading recall for **zero false memories**. A wrong memory is worse than
no memory. Lowering the threshold buys recall at the cost of bluffing;
that tradeoff, measured, is the product decision. (Small hand-built
golden set — directional, not a benchmark claim.)

## Product decisions built in (interview material)

- **Per-user isolation** — Priya can never recall Aarav's memories.
- **Conflict update, not duplication** — new city replaces old city,
  old value kept in `history` for audit.
- **Forget command** — user can delete a memory (privacy/consent).
- **No bluffing** — unknown question gets "I don't have a memory for
  that", never an invented answer.
- **Precision guard** — synonyms boost ranking but an exact word must
  match, so "favourite project" can't wrongly recall "likes Python"
  after the real memory is deleted. (Found by running the demo, fixed,
  covered by a test.)

## Honest limits

- Rule extractor only catches known sentence shapes; an LLM extractor
  (Mem0) catches free-form facts. This is the biggest gap.
- Semantic recall needs the optional dependencies; without them the
  hashing fallback matches words, not meaning (44% vs 94% ranking).
- No LLM answer generation, so replies quote the memory directly.
- JSON file is fine for a demo; Qdrant/pgvector is the production step.

## Interview lines

- "I built a long-term-memory agent: fact extraction, bge sentence
  embeddings, similarity retrieval, conflict resolution, and a forget
  flow — Mem0-style architecture, implemented locally so every part is
  inspectable, with a golden-set eval comparing three embedders."
- "Memory is a product decision, not just a feature: in OfferShield I
  deliberately stored nothing for privacy; here remembering *is* the
  value, so I added per-user isolation and deletion."
- Cross-questions to expect: wrong memory saved? stale/conflicting
  facts? consent and deletion? how do you eval recall precision?
  cost/latency of retrieving on every message?
