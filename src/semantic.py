import re
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_NAME = "intfloat/multilingual-e5-base"
WORDS_PER_CHUNK = 150
MAX_CHUNKS = 12
RRF_K = 60
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def e5_prefixes(model_name):
    if "e5" in model_name.lower():
        return "query: ", "passage: "
    return "", ""


def make_chunks(data, words_per_chunk=WORDS_PER_CHUNK, max_chunks=MAX_CHUNKS):
    rows = []
    for pos, row in enumerate(data.itertuples()):
        words = re.sub(r"\s+", " ", str(row.content)).split()
        pieces = [" ".join(words[i:i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)] or [""]
        for idx, piece in enumerate(pieces[:max_chunks]):
            rows.append({"doc_pos": pos, "doc_id": row.doc_id, "chunk_id": idx, "title": row.title, "text": piece})
    return pd.DataFrame(rows)


def rank_from_scores(scores, top_k=None):
    order = np.lexsort((np.arange(len(scores)), -np.asarray(scores)))
    return order[:top_k] if top_k else order


def reciprocal_rank_fusion(rankings, k=RRF_K, top_k=None):
    fused = {}
    for ranking in rankings:
        for rank, pos in enumerate(ranking, 1):
            fused[pos] = fused.get(pos, 0.0) + 1.0 / (k + rank)
    ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:top_k] if top_k else ordered


class SemanticIndex:
    def __init__(self, model, model_name, chunks, embeddings, n_docs):
        self.model = model
        self.model_name = model_name
        self.chunks = chunks
        self.embeddings = embeddings
        self.n_docs = n_docs
        self.query_prefix, self.passage_prefix = e5_prefixes(model_name)
        self.chunk_doc = chunks["doc_pos"].to_numpy()
        self.is_lead = (chunks["chunk_id"] == 0).to_numpy()

    @classmethod
    def build(cls, data, model_name=MODEL_NAME, cache_dir=None, batch_size=32, show_progress=True):
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        chunks = make_chunks(data)
        cache = Path(cache_dir) / "chunk_embeddings.npy" if cache_dir else None
        meta = Path(cache_dir) / "chunk_embeddings.meta.txt" if cache_dir else None
        signature = f"{model_name}|{len(chunks)}|{WORDS_PER_CHUNK}|{MAX_CHUNKS}"
        if cache is not None and cache.exists() and meta.exists() and meta.read_text(encoding="utf-8") == signature:
            embeddings = np.load(cache)
        else:
            prefix = e5_prefixes(model_name)[1]
            texts = [f"{prefix}{t}. {c}" for t, c in zip(chunks["title"], chunks["text"])]
            embeddings = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                      show_progress_bar=show_progress).astype("float32")
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, embeddings)
                meta.write_text(signature, encoding="utf-8")
        return cls(model, model_name, chunks, embeddings, len(data))

    def encode_query(self, query):
        vector = self.model.encode([self.query_prefix + query], normalize_embeddings=True)
        return np.asarray(vector, dtype="float32")[0]

    def doc_scores(self, query, mode="maxp"):
        sims = self.embeddings @ self.encode_query(query)
        scores = np.full(self.n_docs, -1.0, dtype="float32")
        mask = self.is_lead if mode == "lead" else np.ones_like(self.is_lead)
        np.maximum.at(scores, self.chunk_doc[mask], sims[mask])
        best_chunk = np.full(self.n_docs, -1, dtype=int)
        for idx in np.flatnonzero(mask):
            d = self.chunk_doc[idx]
            if sims[idx] >= scores[d] - 1e-9 and best_chunk[d] == -1:
                best_chunk[d] = idx
        return scores, best_chunk

    def search(self, query, top_k=5, mode="maxp"):
        scores, best_chunk = self.doc_scores(query, mode)
        order = rank_from_scores(scores, top_k)
        return [(int(p), float(scores[p]), self.chunks.loc[best_chunk[p], "text"]) for p in order]
