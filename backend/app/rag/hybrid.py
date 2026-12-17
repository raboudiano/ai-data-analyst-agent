"""Hybrid retrieval helpers: BM25 (keywords) + dense (meaning) fused with RRF.

Same idea as course labs 15 / 15bis, and as backend/benchmarks/scripts/evaluate_hybrid.py
(which measured recall@5 0.56 dense -> 0.68 hybrid on our 25-question benchmark).
"""
from __future__ import annotations

import math
import re
from collections import Counter

RRF_K = 60


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def bm25_rank(query: str, corpus: dict[str, str], k1: float = 1.5, b: float = 0.75) -> list[str]:
    """Return corpus ids ordered from best to worst keyword match (score > 0 only)."""
    if not corpus:
        return []
    tokens = {cid: tokenize(text) for cid, text in corpus.items()}
    n = len(tokens)
    avgdl = sum(len(t) for t in tokens.values()) / n or 1.0
    df: Counter[str] = Counter()
    for t in tokens.values():
        df.update(set(t))
    query_terms = set(tokenize(query))
    scores: dict[str, float] = {}
    for cid, t in tokens.items():
        freq = Counter(t)
        score = 0.0
        for term in query_terms:
            tf = freq[term]
            if tf == 0:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(t) / avgdl))
        if score > 0:
            scores[cid] = score
    return sorted(scores, key=scores.get, reverse=True)


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Reciprocal Rank Fusion: score = sum over rankings of 1 / (k + rank)."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused
