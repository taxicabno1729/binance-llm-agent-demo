"""Pure-Python BM25 retriever for the offline demo (no external deps)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small English stop-word list so questions like "What is the capital of X?"
# do not match every document through common function words.
_STOPWORDS = frozenset(
    """
    a an and are as at be by for from has have how in is it its of on or that
    the to was were what when where which who why will with do does did can
    """.split()
)


def tokenise(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


@dataclass
class Document:
    id: str
    title: str
    text: str


@dataclass
class Hit:
    doc: Document
    score: float
    rank: int


class BM25Retriever:
    """Okapi BM25 over a list of Documents."""

    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self._doc_tokens = [tokenise(f"{d.title} {d.text}") for d in docs]
        self._doc_len = [len(t) for t in self._doc_tokens]
        self._avg_len = (sum(self._doc_len) / len(docs)) if docs else 0.0
        self._df: dict[str, int] = {}
        self._tf: list[dict[str, int]] = []
        for tokens in self._doc_tokens:
            counts: dict[str, int] = {}
            for tok in tokens:
                counts[tok] = counts.get(tok, 0) + 1
            self._tf.append(counts)
            for tok in counts:
                self._df[tok] = self._df.get(tok, 0) + 1

    def search(self, query: str, k: int = 3) -> list[Hit]:
        terms = tokenise(query)
        if not terms or not self.docs:
            return []
        n = len(self.docs)
        scores = []
        for i, counts in enumerate(self._tf):
            dl = self._doc_len[i]
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self._avg_len)
                score += idf * (tf * (self.k1 + 1)) / denom
            if score > 0:
                scores.append((score, i))
        scores.sort(key=lambda x: (-x[0], x[1]))
        return [
            Hit(doc=self.docs[i], score=round(s, 4), rank=r)
            for r, (s, i) in enumerate(scores[:k], start=1)
        ]


def build_default_retriever() -> BM25Retriever:
    from src.corpus import DOCUMENTS

    return BM25Retriever([Document(**d) for d in DOCUMENTS])
