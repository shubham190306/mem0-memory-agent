"""
Self-learning AI agent with long-term memory — local, zero-API-key version.

Architecture (Mem0-style, implemented with free local parts):
  Production (Mem0 + Qdrant + LLM)     This implementation
  -----------------------------------   -----------------------------------
  LLM extracts facts from chat       -> Rule-based fact extractor
  Embedding model turns text->vector -> bge-small sentence embeddings
                                        (hashing default/fallback,
                                        glove experimental; embeddings.py)
  Qdrant vector database             -> JSON file + cosine similarity
  LLM answers using memories         -> Template answer citing the memory

Safety properties (deep-audit fixes, Jan 2027):
  * Forget is the strictest match in the system, never the loosest:
    normal recall threshold + every content word of the forget request
    must be present in the memory + ambiguous matches delete nothing.
  * Persistence is atomic (temp file + os.replace), file-locked,
    reloaded before every operation (two instances/processes cannot
    silently overwrite each other), 0600 permissions, and a corrupt
    file is quarantined instead of crashing the agent.
  * Secrets (passwords, OTPs, API keys, card numbers...) are refused,
    never stored; pre-existing secret-looking memories are redacted
    in chat replies.
  * Compound statements store every fact; negations store nothing;
    Hindi (roman + Devanagari) name/city/like patterns are supported.

Swap path to the real thing: see mem0_real.py.
"""

import json
import math
import os
import re
import tempfile
import threading
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone

try:
    import fcntl
except ImportError:            # non-POSIX: threading lock only
    fcntl = None

from embeddings import (SYNONYMS, TRANSLATIONS, HashingEmbedder,
                        get_embedder, tokenize)

MAX_MESSAGE_CHARS = 4000       # longer input is truncated for matching
MAX_HISTORY = 5                # replaced values kept per memory
MAX_CACHE_ENTRIES = 512        # bounded vector/token cache

# ------------------------------------------------------------ secret guard

# Assignment-shaped secrets only: "I like password managers" is a fact,
# "my password is hunter2" is a secret and must never be stored.
_SECRET_RE = re.compile(
    r"\b(?:password|passwd|pwd|passcode|pin|otp|one[- ]time (?:code|password)|"
    r"api[_ ]?key|secret(?: key)?|access token|auth token|private key|"
    r"credit card|debit card|cvv)\b\s*(?:is|:|=)\s*\S+",
    re.IGNORECASE)
_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_SECRET_NOUN_RE = re.compile(
    r"\b(?:password|passwd|passcode|otp|api[_ ]?key|private key|"
    r"access token|auth token|cvv)\b", re.IGNORECASE)


def looks_like_secret(text):
    if not isinstance(text, str):
        return False
    if _SECRET_RE.search(text):
        return True
    for m in _CARD_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            return True
    return False


def _luhn_ok(digits):
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def _redact(text):
    """Never echo a secret-looking memory back in a chat reply."""
    return "[redacted: secret-looking memory]" if looks_like_secret(text) \
        else text


# ------------------------------------------------------------ fact extractor

_TRAILING_FILLER = ("please", "thanks", "thank you", "now", "currently",
                    "today", "hai", "है")
_BAD_VALUES = {"what", "who", "where", "when", "how", "which", "not",
               "never", "no", "nothing", "unknown",
               "kya", "kaun", "kahan", "kab", "kaise",
               "क्या", "कौन", "कहाँ", "कहां", "कब", "कैसे"}


def _clean(value):
    value = " ".join(value.strip().strip(".!,।").split())
    changed = True
    while changed:
        changed = False
        for filler in _TRAILING_FILLER:
            if value.lower().endswith(" " + filler):
                value = value[: -len(filler)].strip().strip(".!,।")
                changed = True
    return value


def _key_part(value):
    """Normalise a value embedded in a key: case/punctuation-insensitive,
    so 'like:Python!' and 'like:python' are the same memory."""
    return re.sub(r"[^\w\u0900-\u097f\u0300-\u036f]+", "_",
                  value.lower(), flags=re.UNICODE).strip("_") or "value"


# A capture ends at a new clause ("... and I live in ...", "... aur main
# ..."), a sentence boundary, or end of message — never greedily eats the
# rest of a compound statement.
_TERM = (r"(?=\s+and\s+(?:i|my)\b|,\s+(?:i|my)\b"
         r"|\s+aur\s+(?:main|mera|mujhe)\b|\s+is\b|[.;!?।]|$)")
_WORD = r"(?!(?:is|are|was|were)\b)[^\W\d_][\w'’\-]*"
_NAME = _WORD + r"(?: " + _WORD + r"){0,3}?"

# (regex, key template, memory text template, split value on and/comma?)
# Same key again = update (conflict resolution). Multi-value keys embed
# the value in the key so e.g. two different "likes" can coexist.
PATTERNS = [
    (r"my name is (" + _NAME + r")(?=\s+(?:and|is)\b|[.,;!?]|$)",
     "name", "User's name is {1}", False),
    (r"mera naam (" + _NAME + r")(?=\s+(?:hai|aur)\b|[.,;!?]|$)",
     "name", "User's name is {1}", False),
    (r"मेरा नाम (.+?)(?=\s+है\b|[.,;!?।]|$)",
     "name", "User's name is {1}", False),
    (r"i (?:live|am living|stay) in (" + _NAME + r")"
     r"(?:\s*,\s*" + _NAME + r")?" + _TERM,
     "city", "User lives in {1}", False),
    (r"(?:main|mai) (" + _NAME + r") (?:mein|me) "
     r"(?:rehta|rehti|rahta|rahti)\b",
     "city", "User lives in {1}", False),
    (r"मैं (.+?) में (?:रहता|रहती)(?=\s|[.;!?।]|$)",
     "city", "User lives in {1}", False),
    (r"i (?:study|am studying) (.+?) at (.+?)" + _TERM, "education",
     "User studies {1} at {2}", False),
    (r"my favou?rite (\w+) is (.+?)" + _TERM, "favourite_{1}",
     "User's favourite {1} is {2}", False),
    (r"i am allergic to (.+?)" + _TERM, "allergy:{1}",
     "User is allergic to {1}", True),
    (r"i (?:really )?(?:like|love|prefer) (.+?)" + _TERM, "like:{1}",
     "User likes {1}", True),
    (r"mujhe (.+?) pasand hai\b", "like:{1}", "User likes {1}", True),
    (r"मुझे (.+?) पसंद है(?=\s|[.;!?।]|$)", "like:{1}", "User likes {1}", True),
    (r"i work as (.+?)" + _TERM, "job", "User works as {1}", False),
    (r"i work at (.+?)" + _TERM, "job", "User works at {1}", False),
    (r"my goal is (.+?)" + _TERM, "goal", "User's goal is {1}", False),
    (r"remember (?:that )?(.+?)(?=[.;!?।]|$)", "note:{1}",
     "User asked to remember: {1}", False),
]

_NEGATED_VALUE = re.compile(r"^(?:not|never|no longer)\b", re.IGNORECASE)


def extract_facts(message):
    """Return list of {key, text, value} facts found in one user message.

    Every matching pattern contributes (compound statements store all
    their facts); negated values ("my name is not Aarav") and secrets
    store nothing.
    """
    if not isinstance(message, str):
        return []
    text = message.strip()[:MAX_MESSAGE_CHARS].rstrip(".!")
    if looks_like_secret(text):
        return []
    facts = []
    for pattern, key_tpl, text_tpl, split_value in PATTERNS:
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            groups = [_clean(g) for g in m.groups()]
            if any(not g or g.lower() in _BAD_VALUES
                   or _NEGATED_VALUE.match(g) for g in groups):
                continue
            values = [groups[-1]]
            if split_value:
                values = [_clean(v) for v in
                          re.split(r"\s+and\s+|\s*,\s*", groups[-1])]
                values = [v for v in values
                          if v and v.lower() not in _BAD_VALUES
                          and not _NEGATED_VALUE.match(v)]
            for value in values:
                rendered_groups = groups[:-1] + [value]
                key = key_tpl
                rendered = text_tpl
                for i, g in enumerate(rendered_groups, start=1):
                    key = key.replace("{%d}" % i, _key_part(g))
                    rendered = rendered.replace("{%d}" % i, g)
                if looks_like_secret(rendered):
                    continue
                facts.append({"key": key, "text": rendered, "value": value})
    # A generic "remember that ..." note is dropped when a specific fact
    # was extracted from the same message (no duplicate storage).
    if len(facts) > 1:
        specific = [f for f in facts if not f["key"].startswith("note:")]
        if specific:
            facts = specific
    # Same key twice in one message: last statement wins.
    by_key = {}
    for fact in facts:
        by_key[fact["key"]] = fact
    return list(by_key.values())


# -------------------------------------------------------------- memory store

def _now():
    return datetime.now(timezone.utc).isoformat()


def _normalise_key(key):
    prefix, sep, rest = key.partition(":")
    prefix = _key_part(prefix)
    return f"{prefix}:{_key_part(rest)}" if sep else prefix


def _normalise_text(text):
    return " ".join(tokenize(text)) or text.strip().lower()


class MemoryStore:
    """Vector store: persist memories, search by similarity.

    Default embedder is hashing: zero-dependency, deterministic, and
    precision-guarded. Pass embedder="auto" for bge semantic recall
    when fastembed is installed (its precision-first threshold trades
    some recall for zero false memories — see README eval table).
    """

    def __init__(self, path="memories.json", embedder="hashing"):
        self.path = path
        self.embedder = (get_embedder(embedder)
                         if isinstance(embedder, str) else embedder)
        self.embedder_fell_back = False
        self.recovered_from_corrupt = None   # quarantine path, if any
        self.dropped_invalid_entries = 0
        # (embedder id, embedder name, memory id, text) -> (vector, tokens)
        self._cache = OrderedDict()
        self._thread_lock = threading.RLock()
        self.memories = []
        with self._locked():
            self._load_locked()

    # -- persistence -----------------------------------------------------

    @contextmanager
    def _locked(self):
        """Thread lock + cross-process file lock (POSIX flock)."""
        with self._thread_lock:
            if fcntl is None:
                yield
                return
            parent = os.path.dirname(os.path.abspath(self.path))
            try:
                os.makedirs(parent, exist_ok=True)
                lock_fd = os.open(self.path + ".lock",
                                  os.O_CREAT | os.O_RDWR, 0o600)
            except OSError:
                yield   # read-only directory: thread lock only
                return
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                yield
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)

    def _load_locked(self):
        """(Re)load from disk. Caller must hold the lock.

        Reloading before every operation means two instances/processes
        on one file see each other's writes instead of overwriting.
        Corrupt JSON is quarantined (preserved for recovery), invalid
        entries are dropped, duplicate ids are reassigned, and stale
        duplicate user+key rows are reconciled to the latest update.
        """
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8") as f:
                raw = json.load(f)
            if not isinstance(raw, list):
                raise ValueError("memory file is not a list")
        except (ValueError, UnicodeDecodeError, OSError):
            quarantine = "%s.corrupt-%s" % (
                self.path, datetime.now(timezone.utc)
                .strftime("%Y%m%dT%H%M%S%f"))
            try:
                os.replace(self.path, quarantine)
                self.recovered_from_corrupt = quarantine
            except OSError:
                self.recovered_from_corrupt = self.path
            self.memories = []
            self._save_locked()
            return

        cleaned, seen_ids, changed = [], set(), False
        for entry in raw:
            if (not isinstance(entry, dict)
                    or not all(isinstance(entry.get(k), str) and entry[k]
                               for k in ("user_id", "key", "text"))):
                self.dropped_invalid_entries += 1
                changed = True
                continue
            mem = dict(entry)
            mem.setdefault("value", mem["text"])
            mem.setdefault("created_at", _now())
            mem.setdefault("updated_at", mem["created_at"])
            if not isinstance(mem.get("history"), list):
                mem["history"] = []
                changed = True
            mem["history"] = mem["history"][-MAX_HISTORY:]
            if not isinstance(mem.get("id"), str) or mem["id"] in seen_ids:
                mem["id"] = uuid.uuid4().hex   # duplicate/missing id
                changed = True
            seen_ids.add(mem["id"])
            cleaned.append(mem)

        # Reconcile stale duplicate user+key rows: latest update wins.
        latest = {}
        for mem in cleaned:
            slot = (mem["user_id"], _normalise_key(mem["key"]))
            if slot not in latest or \
                    mem["updated_at"] >= latest[slot]["updated_at"]:
                latest[slot] = mem
        if len(latest) != len(cleaned):
            changed = True
        self.memories = list(latest.values())
        if changed:
            try:
                self._save_locked()
            except OSError:
                pass   # read-only filesystem: cleaned copy still usable

    def _save_locked(self):
        """Atomic write: temp file in the same directory, fsync,
        os.replace, 0600. A crash mid-write cannot corrupt the store."""
        parent = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(parent, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=parent, prefix=".memories-",
                                   suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.memories, f, indent=2, ensure_ascii=False)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        try:   # fsync the directory so the rename itself is durable
            dir_fd = os.open(parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass

    # -- embedding with runtime fallback ---------------------------------

    def _embed(self, text):
        try:
            return self.embedder.embed(text)
        except Exception:
            if self.embedder.name == "hashing":
                raise
            # Runtime failure (corrupt model, OOM...): degrade to the
            # always-available embedder instead of crashing chat.
            self.embedder = HashingEmbedder()
            self.embedder_fell_back = True
            self._cache.clear()
            return self.embedder.embed(text)

    def _memory_vector_tokens(self, mem):
        cache_key = (id(self.embedder), self.embedder.name,
                     mem["id"], mem["text"])
        hit = self._cache.get(cache_key)
        if hit is not None:
            self._cache.move_to_end(cache_key)
            return hit
        vector = self._embed(self.embedder.memory_text(mem))
        tokens = frozenset(tokenize(
            f"{mem['key']} {mem['text']} "
            f"{self.embedder.memory_text(mem)}"))
        self._cache[cache_key] = (vector, tokens)
        while len(self._cache) > MAX_CACHE_ENTRIES:
            self._cache.popitem(last=False)
        return vector, tokens

    def _purge_cache(self, memory_id):
        for key in [k for k in self._cache if k[2] == memory_id]:
            del self._cache[key]

    @staticmethod
    def _coverage(query_tokens, memory_tokens):
        """Fraction of query content words present in the memory
        (synonyms count as present)."""
        if not query_tokens:
            return 0.0
        covered = sum(
            1 for tok in query_tokens
            if tok in memory_tokens
            or TRANSLATIONS.get(tok) in memory_tokens
            or any(syn in memory_tokens for syn in SYNONYMS.get(tok, [])))
        return covered / len(query_tokens)

    # -- public API --------------------------------------------------------

    def add(self, user_id, fact):
        """Add a fact; same user+key updates in place (old value -> history,
        capped). Identical fact under any key is 'already known'."""
        if not isinstance(fact, dict) or not all(
                isinstance(fact.get(k), str) and fact[k]
                for k in ("key", "text", "value")):
            raise ValueError("fact must have non-empty key/text/value")
        if looks_like_secret(fact["text"]) or looks_like_secret(fact["value"]):
            raise ValueError("refusing to store a secret-looking fact")
        key = _normalise_key(fact["key"])
        now = _now()
        with self._locked():
            self._load_locked()
            for mem in self.memories:
                if mem["user_id"] != user_id:
                    continue
                if _normalise_key(mem["key"]) == key:
                    if _normalise_text(mem["text"]) == \
                            _normalise_text(fact["text"]):
                        return mem, "already known"
                    mem.setdefault("history", []).append(
                        {"text": mem["text"], "replaced_at": now})
                    mem["history"] = mem["history"][-MAX_HISTORY:]
                    mem.update(key=key, text=fact["text"],
                               value=fact["value"], updated_at=now)
                    self._purge_cache(mem["id"])
                    self._save_locked()
                    return mem, "updated"
                if _normalise_text(mem["text"]) == \
                        _normalise_text(fact["text"]):
                    return mem, "already known"
            mem = {
                "id": uuid.uuid4().hex, "user_id": user_id,
                "key": key, "text": fact["text"], "value": fact["value"],
                "created_at": now, "updated_at": now, "history": [],
            }
            self.memories.append(mem)
            self._save_locked()
            return mem, "saved"

    def search(self, user_id, query, top_k=3, threshold=None,
               apply_guards=True):
        """Return [(score, memory), ...] best first; equal scores break
        toward the most recently updated memory.

        apply_guards=False is for pure ranking measurement in the eval
        harness only — user-facing recall keeps the precision guards.
        """
        if not isinstance(query, str) or not query.strip():
            return []
        if not isinstance(top_k, int) or isinstance(top_k, bool) \
                or top_k <= 0:
            return []
        if threshold is not None and (not isinstance(threshold, (int, float))
                                      or math.isnan(threshold)):
            raise ValueError("threshold must be a number, not NaN")
        with self._thread_lock:
            with self._locked():
                self._load_locked()
                snapshot = list(self.memories)
            return self._search_snapshot(user_id, query, top_k, threshold,
                                         apply_guards, snapshot)

    def _search_snapshot(self, user_id, query, top_k, threshold,
                         apply_guards, memories):
        query = query[:MAX_MESSAGE_CHARS]
        q_tokens = set(tokenize(query))
        # One retry if the embedder falls back mid-search, so query and
        # memory vectors always come from the same embedder.
        for _attempt in range(2):
            embedder_before = id(self.embedder)
            effective_threshold = (self.embedder.threshold
                                   if threshold is None else threshold)
            q_vec = self._embed(query)
            scored = []
            for mem in memories:
                if mem["user_id"] != user_id:  # per-user isolation
                    continue
                vector, mem_tokens = self._memory_vector_tokens(mem)
                if id(self.embedder) != embedder_before:
                    break
                if apply_guards and self.embedder.needs_exact_token:
                    # Precision guards (word-matching embedder): synonyms
                    # may boost ranking, but at least one exact word must
                    # match AND a strict majority of the question's
                    # content words must be covered — else "mother's
                    # name" recalls the user's name and "favourite
                    # movie" recalls the favourite project.
                    exact = any(
                        tok in mem_tokens
                        or TRANSLATIONS.get(tok) in mem_tokens
                        for tok in q_tokens)
                    if not q_tokens or not exact:
                        continue
                    if self._coverage(q_tokens, mem_tokens) <= 0.5:
                        continue
                score = self.embedder.cosine(q_vec, vector)
                if score >= effective_threshold:
                    scored.append((score, mem))
            if id(self.embedder) == embedder_before:
                scored.sort(
                    key=lambda pair: (pair[0], pair[1]["updated_at"]),
                    reverse=True)
                return scored[:top_k]
        return []

    def get_all(self, user_id):
        with self._locked():
            self._load_locked()
            return [m for m in self.memories if m["user_id"] == user_id]

    def delete_matching(self, user_id, query):
        """Forget: delete the one memory the request unambiguously names.

        Stricter than recall, never looser: score must clear the normal
        recall threshold, EVERY content word of the request must be
        present in the memory (so "forget my favourite movie" cannot
        delete the favourite project), and if two memories match
        almost equally well, nothing is deleted. Returns the deleted
        memory, or None.
        """
        if not isinstance(query, str):
            return None
        q_tokens = set(tokenize(query[:MAX_MESSAGE_CHARS]))
        if not q_tokens:
            return None
        with self._thread_lock:
            with self._locked():
                self._load_locked()
                hits = self._search_snapshot(
                    user_id, query, top_k=len(self.memories) or 1,
                    threshold=None, apply_guards=True,
                    memories=list(self.memories))
                candidates = []
                for score, mem in hits:
                    _, mem_tokens = self._memory_vector_tokens(mem)
                    if self._coverage(q_tokens, mem_tokens) >= 1.0:
                        candidates.append((score, mem))
                if not candidates:
                    return None
                if len(candidates) > 1 and \
                        candidates[0][0] - candidates[1][0] < 0.05:
                    return None   # ambiguous: delete nothing
                victim = candidates[0][1]
                # Remove exactly this row (id + user), never every row
                # that happens to share an id.
                for i, mem in enumerate(self.memories):
                    if mem["id"] == victim["id"] and \
                            mem["user_id"] == user_id:
                        del self.memories[i]
                        break
                self._purge_cache(victim["id"])
                self._save_locked()
                return victim


# --------------------------------------------------------------------- agent

QUESTION_STARTERS = ("what", "where", "who", "when", "how", "which",
                     "do i", "did i", "am i", "is my", "tell me")
_FORGET_RE = re.compile(
    r"^(?:please\s+)?forget\s+(?:about\s+|that\s+)?(.+)$", re.IGNORECASE)
_DONT_FORGET_RE = re.compile(
    r"^(?:please\s+)?(?:don'?t|do not|never)\s+forget\s+(?:that\s+)?(.+)$",
    re.IGNORECASE)
_DUMP_RE = re.compile(
    r"^(?:please\s+)?what do you remember(?:\s+about me)?\s*[?.!]*$",
    re.IGNORECASE)


class MemoryAgent:
    def __init__(self, store_path="memories.json", embedder="hashing"):
        self.store = MemoryStore(store_path, embedder=embedder)

    def chat(self, user_id, message):
        if not isinstance(message, str):
            return "Please send that as text and I'll remember it."
        msg = message.strip()[:MAX_MESSAGE_CHARS]
        if not msg:
            return ("Tell me a fact to remember, e.g. 'My name is ...', "
                    "'I live in ...', 'I like ...'")
        low = msg.lower()

        dont_forget = _DONT_FORGET_RE.match(msg)
        if dont_forget:   # "don't forget my name is X" stores, never deletes
            msg = dont_forget.group(1).strip()
            low = msg.lower()
        else:
            forget = _FORGET_RE.match(msg)
            if forget:
                gone = self.store.delete_matching(
                    user_id, forget.group(1).strip().rstrip(".!"))
                return (f"Forgotten: {_redact(gone['text'])}" if gone
                        else "I couldn't find one clear matching memory "
                             "to forget — nothing was deleted. Be more "
                             "specific, e.g. 'forget my favourite project'.")
            if low == "forget" or low == "please forget":
                return ("What should I forget? E.g. 'forget my "
                        "favourite project'.")

        if looks_like_secret(msg) or (
                _SECRET_NOUN_RE.search(msg)
                and not re.search(r"\b(?:like|love|prefer|favourite|"
                                  r"favorite)\b", low)):
            # Also catches "remember my password hunter2" (no "is"),
            # while "I like password managers" stays a normal fact.
            return ("I won't store secrets like passwords, OTPs or API "
                    "keys — please don't share them with me. Nothing "
                    "was saved.")

        if _DUMP_RE.match(msg):
            mems = self.store.get_all(user_id)
            if not mems:
                return "I don't remember anything about you yet."
            return "Here's what I remember:\n" + "\n".join(
                f"  - {_redact(m['text'])}" for m in mems)

        starts_question = any(
            low == starter or low.startswith(starter + " ")
            for starter in QUESTION_STARTERS) or bool(
            set(tokenize(msg)) & {"kya", "kaun", "kahan",
                                  "क्या", "कौन", "कहाँ", "कहां"})
        facts = extract_facts(msg)
        # "Tell me my name is Aarav" is a statement, not a question.
        tell_me_statement = low.startswith("tell me ") and facts and not any(
            low.startswith(f"tell me {w} ")
            for w in ("what", "where", "who", "when", "how", "which"))
        is_question = starts_question and not tell_me_statement
        if msg.endswith("?") and not facts:
            is_question = True
        # A declarative fact with a stray "?" still stores; a real
        # question ("What is my name?") extracts no fact and searches.
        if is_question or (msg.endswith("?") and starts_question):
            hits = self.store.search(user_id, msg)
            if not hits:
                return ("I don't have a memory that answers that yet. "
                        "Tell me, and I'll remember it.")
            score, mem = hits[0]
            return (f"{_redact(mem['text'])}. "
                    f"(from memory, match {score:.2f})")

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
