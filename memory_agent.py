"""
Self-learning AI agent with long-term memory — local, zero-API-key version.

Architecture (same as the Mem0 video, swapped for free local parts):
  Video (Mem0 + Qdrant + LLM)          This demo (pure Python stdlib)
  -----------------------------------   -----------------------------------
  LLM extracts facts from chat       -> Rule-based fact extractor
  Embedding model turns text->vector -> bge-small sentence embeddings
                                        (GloVe / hashing fallbacks, see
                                        embeddings.py + eval_recall.py)
  Qdrant vector database             -> JSON file + cosine similarity
  LLM answers using memories         -> Template answer citing the memory

Swap path to the real thing: see mem0_real.py.
"""

import json
import os
import re
import uuid
from datetime import datetime, timezone

from embeddings import get_embedder, tokenize


# ------------------------------------------------------------ fact extractor

def _clean(value):
    return value.strip().strip(".!,").strip()


# (regex, key template, memory text template) — {1}, {2} = captured groups.
# Same key again = update (conflict resolution). Multi-value keys embed the
# value in the key so e.g. two different "likes" can coexist.
PATTERNS = [
    (r"my name is ([a-z][a-z ]+)", "name", "User's name is {1}"),
    (r"i live in ([a-z][a-z ]+?)(?: now)?$", "city", "User lives in {1}"),
    (r"i (?:study|am studying) (.+?) at (.+)", "education",
     "User studies {1} at {2}"),
    (r"my favou?rite (\w+) is (.+)", "favourite_{1}",
     "User's favourite {1} is {2}"),
    (r"i am allergic to (.+)", "allergy:{1}", "User is allergic to {1}"),
    (r"i (?:really )?(?:like|love|prefer) (.+)", "like:{1}", "User likes {1}"),
    (r"i work as (.+)", "job", "User works as {1}"),
    (r"i work at (.+)", "job", "User works at {1}"),
    (r"my goal is (.+)", "goal", "User's goal is {1}"),
    (r"remember (?:that )?(.+)", "note:{1}", "User asked to remember: {1}"),
]


def extract_facts(message):
    """Return list of {key, text, value} facts found in one user message."""
    text = message.strip().rstrip(".!")
    facts = []
    for pattern, key_tpl, text_tpl in PATTERNS:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if not m:
            continue
        groups = [_clean(g) for g in m.groups()]
        key = key_tpl
        rendered = text_tpl
        for i, g in enumerate(groups, start=1):
            key = key.replace("{%d}" % i, g.lower().replace(" ", "_"))
            rendered = rendered.replace("{%d}" % i, g)
        facts.append({"key": key, "text": rendered, "value": groups[-1]})
        break  # one fact per message keeps the demo predictable
    return facts


# -------------------------------------------------------------- memory store

class MemoryStore:
    """Qdrant's job in the video: store vectors, search by similarity."""

    def __init__(self, path="memories.json", embedder="hashing"):
        self.path = path
        self.embedder = (get_embedder(embedder)
                         if isinstance(embedder, str) else embedder)
        self._vector_cache = {}   # (memory id, text) -> vector
        self.memories = []
        if os.path.exists(path):
            with open(path) as f:
                self.memories = json.load(f)

    def _save(self):
        with open(self.path, "w") as f:
            json.dump(self.memories, f, indent=2)

    def add(self, user_id, fact):
        """Add a fact; same user+key updates in place (old value -> history)."""
        now = datetime.now(timezone.utc).isoformat()
        for mem in self.memories:
            if mem["user_id"] == user_id and mem["key"] == fact["key"]:
                if mem["text"] == fact["text"]:
                    return mem, "already known"
                mem.setdefault("history", []).append(
                    {"text": mem["text"], "replaced_at": now})
                mem.update(text=fact["text"], value=fact["value"],
                           updated_at=now)
                self._save()
                return mem, "updated"
        mem = {
            "id": uuid.uuid4().hex[:8], "user_id": user_id,
            "key": fact["key"], "text": fact["text"], "value": fact["value"],
            "created_at": now, "updated_at": now, "history": [],
        }
        self.memories.append(mem)
        self._save()
        return mem, "saved"

    def search(self, user_id, query, top_k=3, threshold=None):
        if threshold is None:
            threshold = self.embedder.threshold
        q_vec = self.embedder.embed(query)
        q_tokens = set(tokenize(query))
        scored = []
        for mem in self.memories:
            if mem["user_id"] != user_id:      # per-user isolation
                continue
            # Precision guard (word-matching embedder only): synonyms may
            # boost ranking, but at least one exact word must match — else
            # "favourite project" would recall "likes Python" through the
            # favourite~like synonym bridge. Semantic embedders don't need
            # it; meaning-matching is their whole point.
            if self.embedder.needs_exact_token and not (
                    q_tokens & set(tokenize(f"{mem['key']} {mem['text']}"))):
                continue
            cache_key = (mem["id"], mem["text"])
            if cache_key not in self._vector_cache:
                self._vector_cache[cache_key] = self.embedder.embed(
                    self.embedder.memory_text(mem))
            score = self.embedder.cosine(q_vec, self._vector_cache[cache_key])
            if score >= threshold:
                scored.append((score, mem))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:top_k]

    def get_all(self, user_id):
        return [m for m in self.memories if m["user_id"] == user_id]

    def delete_matching(self, user_id, query):
        """Forget: delete the best-matching memory for this user."""
        hits = self.search(user_id, query, top_k=1, threshold=0.05)
        if not hits:
            return None
        victim = hits[0][1]
        self.memories = [m for m in self.memories if m["id"] != victim["id"]]
        self._save()
        return victim


# --------------------------------------------------------------------- agent

QUESTION_STARTERS = ("what", "where", "who", "when", "how", "do i", "did i",
                     "am i", "is my", "tell me")


class MemoryAgent:
    def __init__(self, store_path="memories.json", embedder="hashing"):
        self.store = MemoryStore(store_path, embedder=embedder)

    def chat(self, user_id, message):
        msg = message.strip()
        low = msg.lower()

        if low.startswith("forget"):
            gone = self.store.delete_matching(user_id, msg[6:])
            return (f"Forgotten: {gone['text']}" if gone
                    else "I couldn't find a matching memory to forget.")

        if "what do you remember" in low:
            mems = self.store.get_all(user_id)
            if not mems:
                return "I don't remember anything about you yet."
            return "Here's what I remember:\n" + "\n".join(
                f"  - {m['text']}" for m in mems)

        if low.startswith(QUESTION_STARTERS) or msg.endswith("?"):
            hits = self.store.search(user_id, msg)
            if not hits:
                return ("I don't have a memory that answers that yet. "
                        "Tell me, and I'll remember it.")
            score, mem = hits[0]
            return f"{mem['text']}. (from memory, match {score:.2f})"

        facts = extract_facts(msg)
        if not facts:
            return ("I couldn't spot a fact to remember in that. Try: "
                    "'My name is ...', 'I live in ...', 'I like ...'")
        replies = []
        for fact in facts:
            _, status = self.store.add(user_id, fact)
            replies.append(f"Memory {status}: {fact['text']}")
        return "\n".join(replies)


if __name__ == "__main__":
    import sys
    chosen = sys.argv[1] if len(sys.argv) > 1 else "auto"
    agent = MemoryAgent(embedder=chosen)
    print(f"Memory agent ready (embedder: {agent.store.embedder.name}). "
          "Chat as user 'demo'. Ctrl+C to stop.")
    print("Try: 'My name is Aarav' -> restart -> 'What is my name?'")
    while True:
        try:
            user_msg = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            break
        print("Agent:", agent.chat("demo", user_msg))
