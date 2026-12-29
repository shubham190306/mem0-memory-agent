"""
Three interchangeable embedders, weakest to strongest:

1. HashingEmbedder  — zero dependencies. Matches *words* (sparse TF vectors,
   synonyms, stemming). Always available; the fallback.
2. GloveEmbedder    — real pretrained word embeddings (glove-twitter-25 via
   gensim), mean-pooled. Matches word *meaning* somewhat.
3. BgeEmbedder      — real sentence embeddings (BAAI/bge-small-en-v1.5,
   384-dim, local ONNX via fastembed). Matches sentence meaning, so
   "Which city is home for me?" finds "User lives in Pune" with no shared
   keywords. This is the production-style choice (same family Mem0/Qdrant
   setups use), running locally with no API key.

`get_embedder("auto")` picks the strongest one whose dependency is present.
`eval_recall.py` measures all three on a golden recall set.
"""

import math
import re
from collections import Counter

STOPWORDS = {
    "the", "a", "an", "is", "are", "am", "i", "my", "me", "do", "does",
    "what", "where", "who", "when", "how", "in", "at", "of", "to", "and",
    "you", "your", "it", "that", "this", "for", "on", "with",
}

SYNONYMS = {
    "live": ["city", "home"], "city": ["live", "home"], "home": ["live", "city"],
    "study": ["college", "course", "degree"], "college": ["study", "university"],
    "university": ["college", "study"], "course": ["study", "degree"],
    "like": ["favourite", "prefer", "love"], "love": ["like", "favourite"],
    "favourite": ["like", "prefer"], "favorite": ["like", "prefer"],
    "prefer": ["like", "favourite"], "name": ["called"], "called": ["name"],
    "allergic": ["allergy"], "allergy": ["allergic"],
    "work": ["job"], "job": ["work"], "goal": ["want", "aim"],
}


def _stem(token):
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text):
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower())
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
        dot = sum(x * y for x, y in zip(vec_a, vec_b))
        na = math.sqrt(sum(x * x for x in vec_a))
        nb = math.sqrt(sum(y * y for y in vec_b))
        return dot / (na * nb) if na and nb else 0.0


class GloveEmbedder(_DenseEmbedder):
    name = "glove"
    threshold = 0.85   # glove cosines run very high; see eval_recall.py

    def __init__(self):
        import gensim.downloader as api
        self.kv = api.load("glove-twitter-25")   # cached after first download
        self.dim = 25

    def embed(self, text):
        words = [w for w in re.findall(r"[a-z]+", text.lower())
                 if w not in STOPWORDS]
        vecs = [self.kv[w] for w in words if w in self.kv]
        if not vecs:
            return [0.0] * self.dim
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
    """'auto' = strongest available (bge > glove > hashing)."""
    if name != "auto":
        return _BUILDERS[name]()
    for candidate in ("bge", "glove"):
        try:
            return _BUILDERS[candidate]()
        except Exception:
            continue
    return HashingEmbedder()
