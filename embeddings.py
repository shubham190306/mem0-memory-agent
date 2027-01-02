"""
Three interchangeable embedders, weakest to strongest:

1. HashingEmbedder  — zero dependencies. Matches *words* (sparse TF vectors,
   synonyms, stemming). Always available; the default and the fallback.
   Precision-guarded in MemoryStore.search (exact-token + query-coverage
   guard), so shared-word questions like "What is my mother's name?" do
   not recall the user's own name.
2. GloveEmbedder    — real pretrained word embeddings (glove-twitter-25 via
   gensim), mean-pooled. EXPERIMENTAL / not recommended: on the golden set
   it false-alarms 5/6 (worse than hashing) and out-of-vocabulary text
   (e.g. Hindi/Devanagari) embeds to a zero vector = silent no-recall.
   Explicit opt-in only; `auto` never picks it.
3. BgeEmbedder      — real sentence embeddings (BAAI/bge-small-en-v1.5,
   384-dim, local ONNX via fastembed). Matches sentence meaning, so
   "Which city is home for me?" finds "User lives in Pune" with no shared
   keywords. English model: Hindi/Devanagari semantic paraphrase is not
   supported (exact-word Hindi recall works via the hashing embedder).

`get_embedder("auto")` picks bge when its dependency is present, else
hashing. `eval_recall.py` measures all three on a golden recall set.
"""

import math
import re
import warnings
from collections import Counter

STOPWORDS = {
    "the", "a", "an", "is", "are", "am", "i", "my", "me", "do", "does",
    "what", "where", "who", "when", "how", "which", "in", "at", "of", "to",
    "and", "you", "your", "it", "that", "this", "for", "on", "with", "s",
    "please", "tell",
    # Roman Hindi function words.
    "mera", "meri", "mere", "hai", "hain", "hoon", "hun", "hu", "mein",
    "me", "ka", "ki", "ke", "kya", "main", "mai", "mujhe", "aur",
    # Devanagari function words.
    "मेरा", "मेरी", "मेरे", "है", "हैं", "हूँ", "हूं", "में", "का", "की",
    "के", "क्या", "मैं", "मुझे", "और",
}

SYNONYMS = {
    "live": ["city", "home"], "city": ["live", "home"], "home": ["live", "city"],
    "study": ["college", "course", "degree"], "college": ["study", "university"],
    "university": ["college", "study"], "course": ["study", "degree"],
    "like": ["favourite", "prefer", "love"], "love": ["like", "favourite"],
    "favourite": ["like", "prefer"], "favorite": ["like", "prefer"],
    "prefer": ["like", "favourite"], "name": ["called", "naam", "नाम"],
    "called": ["name"], "naam": ["name"], "नाम": ["name"],
    "allergic": ["allergy"], "allergy": ["allergic"],
    "work": ["job"], "job": ["work"], "goal": ["want", "aim"],
    "pasand": ["like"], "पसंद": ["like"],
    "rehta": ["live", "city"], "rehti": ["live", "city"],
    "रहता": ["live", "city"], "रहती": ["live", "city"],
    "ghar": ["home", "city"], "घर": ["home", "city"],
}


# Translation equivalents: same meaning in another language/script.
# Unlike loose synonyms (favourite~like), these count as an exact match
# for the precision guard, so "मेरा नाम क्या है?" can recall the name
# memory whose canonical text is English.
TRANSLATIONS = {
    "naam": "name", "नाम": "name", "name": "naam",
    "shahar": "city", "शहर": "city",
    "pasand": "like", "पसंद": "like",
    "rehta": "live", "rehti": "live", "रहता": "live", "रहती": "live",
    "ghar": "home", "घर": "home",
}


def _stem(token):
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


# Unicode-aware: [^\W_] alone splits Devanagari words at combining marks
# (मेरा -> म + र), so the Devanagari block and combining-diacritic range
# are allowed as token continuations. Underscore stays a separator so
# keys like favourite_project tokenise as favourite + project.
_TOKEN_RE = re.compile(r"(?:[^\W_]|[\u0900-\u097f\u0300-\u036f])+")


def tokenize(text):
    if not isinstance(text, str):
        return []
    return [_stem(t) for t in _TOKEN_RE.findall(text.lower())
            if t not in STOPWORDS]


# Index-time keyword enrichment for semantic embedders: a memory is stored
# with the words a future question might use for it (metadata indexing,
# the same idea as Mem0's memory categories). Generic domain synonyms,
# not tuned to any specific question.
KEY_KEYWORDS = {
    "name": "name called identity",
    "city": "city home lives based location",
    "education": "college university degree course studies student",
    "like": "likes enjoys favourite",
    "favourite": "favourite proud best",
    "allergy": "allergic allergy food avoid dangerous health",
    "job": "job work profession career",
    "goal": "goal aiming wants ambition",
}


def _keywords_for(key):
    return KEY_KEYWORDS.get(key.split(":")[0].split("_")[0], "")


class HashingEmbedder:
    name = "hashing"
    threshold = 0.25
    needs_exact_token = True   # precision guard, see MemoryStore.search

    @staticmethod
    def memory_text(mem):
        return f"{mem['key']} {mem['text']}"

    def embed(self, text):
        tokens = tokenize(text)
        counts = Counter(tokens)
        for tok in tokens:
            for syn in SYNONYMS.get(tok, []):
                counts[syn] += 0.5
        for a, b in zip(tokens, tokens[1:]):
            counts[f"{a}_{b}"] += 1
        norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
        return {k: v / norm for k, v in counts.items()}

    @staticmethod
    def cosine(vec_a, vec_b):
        if not isinstance(vec_a, dict) or not isinstance(vec_b, dict):
            return 0.0   # cross-embedder vectors are never comparable
        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a
        return sum(w * vec_b.get(k, 0.0) for k, w in vec_a.items())


class _DenseEmbedder:
    needs_exact_token = False

    @staticmethod
    def memory_text(mem):
        keywords = _keywords_for(mem["key"])
        return f"{mem['text']}. {keywords}" if keywords else mem["text"]

    @staticmethod
    def cosine(vec_a, vec_b):
        if (not isinstance(vec_a, (list, tuple))
                or not isinstance(vec_b, (list, tuple))
                or len(vec_a) != len(vec_b) or not vec_a):
            return 0.0   # dimension/type mismatch: no score, never zip-truncate
        dot = sum(x * y for x, y in zip(vec_a, vec_b))
        na = math.sqrt(sum(x * x for x in vec_a))
        nb = math.sqrt(sum(y * y for y in vec_b))
        return dot / (na * nb) if na and nb else 0.0


class GloveEmbedder(_DenseEmbedder):
    name = "glove"
    threshold = 0.85   # glove cosines run very high; see eval_recall.py

    def __init__(self):
        warnings.warn(
            "GloveEmbedder is experimental and not recommended: 5/6 false "
            "alarms on the golden set, and out-of-vocabulary text (e.g. "
            "Hindi) embeds to a zero vector. Prefer 'bge' or 'hashing'.",
            UserWarning, stacklevel=2)
        import gensim.downloader as api
        self.kv = api.load("glove-twitter-25")   # cached after first download
        self.dim = 25

    def embed(self, text):
        words = [w for w in _TOKEN_RE.findall(text.lower())
                 if w not in STOPWORDS]
        vecs = [self.kv[w] for w in words if w in self.kv]
        if not vecs:
            return [0.0] * self.dim   # OOV: zero vector, cosine 0 (documented)
        return [float(sum(v[i] for v in vecs) / len(vecs))
                for i in range(self.dim)]


class BgeEmbedder(_DenseEmbedder):
    name = "bge"
    threshold = 0.65   # precision-first: 0 false alarms on the golden set

    def __init__(self):
        from fastembed import TextEmbedding
        self.model = TextEmbedding("BAAI/bge-small-en-v1.5")
        self.dim = 384

    def embed(self, text):
        return [float(x) for x in next(iter(self.model.embed([text])))]


_BUILDERS = {"hashing": HashingEmbedder, "glove": GloveEmbedder,
             "bge": BgeEmbedder}


def get_embedder(name="auto"):
    """'auto' = bge if available, else hashing (glove is explicit-only:
    it false-alarms more than hashing on the golden set)."""
    if name != "auto":
        if name not in _BUILDERS:
            raise ValueError(
                f"unknown embedder {name!r}; choose from "
                f"{sorted(_BUILDERS)} or 'auto'")
        try:
            return _BUILDERS[name]()
        except Exception as exc:
            raise RuntimeError(
                f"embedder {name!r} unavailable ({type(exc).__name__}: "
                f"{exc}); install requirements.txt or use 'auto'/'hashing'"
            ) from exc
    try:
        return BgeEmbedder()
    except Exception:
        return HashingEmbedder()
