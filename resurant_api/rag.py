import csv
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from rank_bm25 import BM25Okapi

MENU = Path(__file__).with_name("data") / "menu.csv"
index_lock = Lock()


def tokens(text):
    return re.findall(r"\w+", text.casefold())


@lru_cache(maxsize=1)
def models():
    from sentence_transformers import CrossEncoder, SentenceTransformer

    return (
        SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2"),
        CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2"),
    )


@lru_cache(maxsize=1)
def build_index(documents):
    encoder, _ = models()
    vectors = encoder.encode(list(documents), normalize_embeddings=True)
    return BM25Okapi([tokens(doc) for doc in documents]), vectors


def search_menu(query: str, limit: int = 5) -> list[dict]:
    with MENU.open(encoding="utf-8-sig", newline="") as source:
        rows = [row for row in csv.DictReader(source) if row["record_type"] == "menu"]

    query = query.strip()
    if not query or not rows:
        return rows
    words = tokens(query)
    if not words:
        return []

    documents = tuple(
        f"{row['name']}. {row['description']}. {row['category']}. "
        f"{row['diet']}. {row['spoken_aliases'].replace('|', ', ')}"
        for row in rows
    )
    with index_lock:
        bm25, vectors = build_index(documents)
        encoder, reranker = models()

    count = max(20, limit)
    terms = set(words) - {"a", "an", "the", "to", "for", "is", "my", "i", "with"}
    scores = bm25.get_scores(terms)
    lexical = [i for i in scores.argsort()[::-1] if scores[i] > 0][:count]
    similarity = vectors @ encoder.encode(query, normalize_embeddings=True)
    nearest = similarity.argsort()[::-1][:count]
    candidates = list(dict.fromkeys([*nearest, *lexical]))
    pairs = [(query, documents[i]) for i in candidates]
    relevance = reranker.predict(pairs)
    def normalize(values):
        return (values - values.min()) / max(float(np.ptp(values)), 1e-8)

    # A single shared word in a longer request is only a partial match.
    coverage = np.array([
        len(terms.intersection(tokens(documents[i]))) / max(len(terms), 1)
        for i in candidates
    ])
    keyword = normalize(scores[candidates]) * coverage**2
    semantic = 0.8 * normalize(similarity[candidates]) + 0.2 * normalize(relevance)
    combined = dict(zip(candidates, 0.5 * keyword + 0.5 * semantic))

    def priority(i):
        row = rows[i]
        names = [row["name"], *row["spoken_aliases"].split("|")]
        exact = any(tokens(name) == words for name in names)
        return exact, combined[i]

    ranked = sorted(candidates, key=priority, reverse=True)
    return [rows[i] for i in ranked[:limit]]
