"""
Golden-set recall evaluation: which embedder actually remembers best?

Seeds 8 memories, then asks 24 questions — 18 answerable (half of them
paraphrases with no shared keywords, e.g. "Which food is dangerous for
me?" -> allergy) and 6 unanswerable (correct behaviour: recall nothing,
don't bluff).

Metrics per embedder:
  top-1 accuracy   — answerable questions whose top memory is the right one
                     (after the shipped threshold + precision guards; this
                     is the user-facing number)
  ranking top-1    — pure ranking with threshold/guards off, so it is not
                     flattered or filtered by the precision guard
  false alarms     — unanswerable questions that wrongly recalled something
  median latency   — per search, after warm-up

Results are MERGED into eval_results.json: re-running with only some
embedders installed updates those entries and preserves the rest, so a
hashing-only run can never downgrade recorded bge/glove results.

Run:  python3 eval_recall.py            (hashing only, zero dependencies)
      pip install -r requirements.txt   (adds GloVe + bge-small)
      python3 eval_recall.py
"""

import json
import os
import statistics
import tempfile
import time

from embeddings import get_embedder
from memory_agent import MemoryAgent

SEED_MESSAGES = [
    "My name is Aarav",
    "I live in Pune",
    "I study Computer Science at IIIT Naya Raipur",
    "I love Python",
    "My favourite project is OfferShield",
    "I am allergic to peanuts",
    "I work as a product intern",
    "My goal is to land a remote internship",
]

# (question, expected memory key or None if unanswerable)
GOLDEN = [
    ("What is my name?", "name"),
    ("Who am I?", "name"),
    ("What should you call me?", "name"),
    ("Where do I live?", "city"),
    ("Which city is home for me?", "city"),
    ("Where am I based?", "city"),
    ("What do I study?", "education"),
    ("Which college do I attend?", "education"),
    ("What degree am I pursuing?", "education"),
    ("Do I like Python?", "like:python"),
    ("What programming language do I enjoy?", "like:python"),
    ("What is my favourite project?", "favourite_project"),
    ("Which project am I most proud of?", "favourite_project"),
    ("What am I allergic to?", "allergy:peanuts"),
    ("Which food is dangerous for me?", "allergy:peanuts"),
    ("What should I avoid eating?", "allergy:peanuts"),
    ("What is my job?", "job"),
    ("What am I aiming for?", "goal"),
    # Unanswerable — recalling anything here is a false alarm.
    ("What is my blood group?", None),
    ("What is my favourite movie?", None),
    ("What is my mother's name?", None),
    ("What is my phone number?", None),
    ("What is my salary?", None),
    ("What is my pet's name?", None),
]


def evaluate(embedder_name):
    fd, db = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    os.remove(db)
    try:
        agent = MemoryAgent(db, embedder=get_embedder(embedder_name))
        for msg in SEED_MESSAGES:
            agent.chat("aarav", msg)
        seeded = agent.store.get_all("aarav")
        if len(seeded) != len(SEED_MESSAGES):
            raise RuntimeError(
                f"seed extraction shrank the set: {len(seeded)}/"
                f"{len(SEED_MESSAGES)} memories stored — fix the "
                f"extractor before trusting these numbers")
        agent.store.search("aarav", "warm up")     # model warm-up, untimed

        correct = false_alarms = rank_correct = 0
        answerable = sum(1 for _, k in GOLDEN if k)
        unanswerable = len(GOLDEN) - answerable
        latencies, misses = [], []
        for question, expected in GOLDEN:
            start = time.perf_counter()
            hits = agent.store.search("aarav", question, top_k=1)
            latencies.append((time.perf_counter() - start) * 1000)
            top_key = hits[0][1]["key"] if hits else None
            ranked = agent.store.search("aarav", question, top_k=1,
                                        threshold=-1.0, apply_guards=False)
            if expected and ranked and ranked[0][1]["key"] == expected:
                rank_correct += 1
            if expected is None:
                if top_key is not None:
                    false_alarms += 1
                    misses.append((question, None, top_key))
            elif top_key == expected:
                correct += 1
            else:
                misses.append((question, expected, top_key))
        return {
            "embedder": embedder_name,
            "top1_accuracy": f"{correct}/{answerable}",
            "top1_pct": round(100 * correct / answerable, 1),
            "ranking_top1": f"{rank_correct}/{answerable}",
            "false_alarms": f"{false_alarms}/{unanswerable}",
            "median_latency_ms": round(statistics.median(latencies), 2),
            "misses": misses,
        }
    finally:
        if os.path.exists(db):
            os.remove(db)


def merge_results(results, path="eval_results.json"):
    """Merge new results into the recorded file, preserving embedders
    that were not re-run (a hashing-only run must not erase bge/glove)."""
    merged = {}
    if os.path.exists(path):
        try:
            with open(path) as f:
                for old in json.load(f):
                    merged[old["embedder"]] = old
        except (ValueError, KeyError, TypeError):
            merged = {}
    for result in results:
        merged[result["embedder"]] = result
    ordered = [merged[name] for name in ("hashing", "glove", "bge")
               if name in merged]
    with open(path, "w") as f:
        json.dump(ordered, f, indent=2)
    return ordered


if __name__ == "__main__":
    results = []
    for name in ("hashing", "glove", "bge"):
        try:
            result = evaluate(name)
        except Exception as exc:      # optional dependency not installed
            print(f"{name:8} skipped ({type(exc).__name__}: {exc})")
            continue
        results.append(result)
        print(f"{name:8} top-1 {result['top1_accuracy']} "
              f"({result['top1_pct']}%, ranking {result['ranking_top1']})  "
              f"false alarms "
              f"{result['false_alarms']}  median "
              f"{result['median_latency_ms']} ms/search")
        for q, expected, got in result["misses"]:
            print(f"         miss: {q!r} expected {expected}, got {got}")
    ordered = merge_results(results)
    print("\nSaved eval_results.json (merged; preserved: "
          + ", ".join(r["embedder"] for r in ordered) + ")")
