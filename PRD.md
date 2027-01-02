# Memory Agent — PRD & Case Study

## Problem
A chatbot forgets everything when the session ends. Users repeat their
name, city, allergies and preferences forever, and the assistant cannot
personalise anything. Production systems (Mem0-style) fix this with
long-term memory outside the model: extract facts, store them as
searchable memories, recall the relevant ones, update them when they
change, delete them on request. This project implements that loop
locally in Python — free, offline, no API key — so every part is
inspectable, with recall quality measured instead of claimed.

## Users
- **Builders** learning how production memory systems work under the
  hood (extraction → embedding → vector search → grounded answer).
- **Anyone prototyping a personal assistant** who needs per-user
  memory with privacy controls before paying for a hosted service.

## Product principles
1. **A wrong memory is worse than no memory.** Recall is
   precision-first: unknown questions get "I don't have a memory for
   that", never a bluffed answer. Measured on the golden set: 0/6
   false alarms for the shipped defaults.
2. **Deletion is the strictest match in the system.** "Forget …"
   requires the normal recall threshold *plus* every content word of
   the request present in the memory, and ambiguous matches delete
   nothing. Privacy controls must never be the loosest code path.
3. **Secrets are never stored.** Passwords, OTPs, API keys and card
   numbers are refused at write time and redacted in replies if they
   somehow pre-exist.
4. **Persistence cannot silently lose data.** Atomic writes
   (temp file + rename), cross-process locking, reload before every
   operation, 0600 permissions, corrupt files quarantined.
5. **Per-user isolation always.** One user can never recall another
   user's memories.
6. **Honest numbers.** Small hand-built golden set (8 memories,
   24 questions) — directional, not a benchmark claim. Embedder rows
   are labelled with when/how they were measured.

## Measured results (golden set, `eval_recall.py`)
18 answerable questions (half paraphrased with no shared keywords),
6 unanswerable where recalling anything is a false alarm.

| Embedder | Ranking top-1 | Top-1 after threshold | False alarms |
|---|---|---|---|
| Hashing (word match, default) | 12/18 | 8/18 | **0/6** |
| GloVe (word meaning) ⚠️ | 13/18 | 8/18 | 5/6 |
| bge-small (sentence meaning) | 17/18 | 10/18 | **0/6** |

Hashing is the default despite bge ranking better: at its
precision-first threshold bge misses even "What is my name?" on this
set, while guarded hashing answers common questions with zero
dependencies and 0/6 false alarms. `auto` opts into bge when
installed. GloVe is kept only as a measured comparison — do not use
it. Hashing row re-measured Jan 2027 after the precision-guard fix;
GloVe/bge rows preserved from the previous run (their code paths
unchanged) and should be re-run where fastembed/gensim are installed.

## Deep-audit hardening (2 Jan 2027)
A senior-developer audit found 2 critical / 7 major / 6 minor issues
while all 10 tests were green — including "forget my favourite movie"
deleting the favourite *project*, and non-atomic persistence that
could corrupt the store on crash. All fixed, each with a regression
test from the audit repro; suite is now 51 tests. Also fixed:
hashing false alarms 3/6 → 0/6 (query-coverage precision guard),
Hindi/Devanagari store + recall (previously invisible), compound and
negated statements, runtime embedder fallback.

## Honest limits
- Rule-based extractor only catches known sentence shapes; an LLM
  extractor (Mem0) catches free-form facts. Biggest gap.
- Hashing matches words, not meaning (8/18 after threshold);
  keyword-free paraphrases mostly miss without optional embeddings.
- bge-small is English-only: Hindi exact-word recall works, Hindi
  semantic paraphrase does not. Hindi extractor covers name/city/like.
- Forget is deliberately strict: vague requests delete nothing.
- No LLM answer generation; replies quote the memory directly.
- JSON store is demo-grade; Qdrant/pgvector is the production step
  (`mem0_real.py` shows the Mem0 + Qdrant path, reference only).

## Roadmap
- Re-run `eval_recall.py` where fastembed/gensim are installed to
  refresh bge/GloVe rows under the current ranking definition.
- LLM extraction option behind the same store/recall interface.
- Vector DB backend (Qdrant/pgvector) with the same eval harness.
