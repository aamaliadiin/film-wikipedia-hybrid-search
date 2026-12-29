import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.search_engine import SearchEngine
from src.semantic import MODEL_NAME, RRF_K, make_chunks, rank_from_scores, reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parent.parent
DEPTH = 100
NO_MODEL_NOTE = (
    "Semantic dan Hybrid untuk query bebas memerlukan model E5, yang tidak dimuat pada versi online ini. "
    "Pilih query contoh atau query uji, atau jalankan secara lokal."
)


def normalize(query):
    return re.sub(r"\s+", " ", query.strip().lower())


def trim(text, limit=380):
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " ..."


def clean(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def unit(vector):
    vector = np.asarray(vector, dtype="float32")
    return vector / (np.linalg.norm(vector) or 1.0)


class Encoder:
    """Mengubah query menjadi vektor: vektor tersimpan, lalu model lokal, lalu API Hugging Face."""

    def __init__(self, stored, token=None):
        self.stored = stored
        self.token = token
        self.model = None
        self.local_failed = False

    def encode(self, query):
        key = normalize(query)
        if key in self.stored:
            return self.stored[key], None
        vector = self._local(query)
        if vector is not None:
            return vector, None
        return self._remote(query)

    def _local(self, query):
        if self.local_failed:
            return None
        try:
            if self.model is None:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(MODEL_NAME)
            return unit(self.model.encode(["query: " + query], normalize_embeddings=True)[0])
        except Exception:
            self.local_failed = True
            return None

    def _remote(self, query):
        if not self.token:
            return None, NO_MODEL_NOTE
        try:
            from huggingface_hub import InferenceClient

            raw = np.asarray(InferenceClient(token=self.token).feature_extraction("query: " + query, model=MODEL_NAME), dtype="float32")
            if raw.ndim > 1:
                raw = raw.reshape(-1, raw.shape[-1]).mean(axis=0)
            if raw.shape[0] != 768:
                raise ValueError(f"dimensi vektor {raw.shape[0]}, diharapkan 768")
            return unit(raw), None
        except Exception as error:
            return None, f"Model E5 melalui API Hugging Face tidak dapat dipakai ({error}). {NO_MODEL_NOTE}"


def load_stored_vectors():
    path = ROOT / "data" / "query_vectors.npz"
    if not path.exists():
        return {}
    data = np.load(path, allow_pickle=False)
    return {normalize(q): unit(v) for q, v in zip(data["queries"].tolist(), data["vectors"])}


class Searcher:
    def __init__(self, engine, encoder):
        self.engine = engine
        self.encoder = encoder
        self.chunks = make_chunks(engine.data)
        self.embeddings = np.load(ROOT / "embeddings" / "chunk_embeddings.npy")
        if len(self.embeddings) != len(self.chunks):
            raise RuntimeError("Jumlah embedding tidak sama dengan jumlah potongan teks. Hitung ulang embedding di notebook.")
        self.chunk_doc = self.chunks["doc_pos"].to_numpy()
        self.n_docs = len(engine.data)
        self.meta = self._meta()
        self.id_to_pos = {d["id"]: d["pos"] for d in self.meta}

    def _meta(self):
        coords = {}
        path = ROOT / "data" / "peta_film.json"
        if path.exists():
            coords = {r["doc_id"]: r for r in json.loads(path.read_text(encoding="utf-8"))}
        posters = {}
        path = ROOT / "data" / "poster_urls.json"
        if path.exists():
            posters = json.loads(path.read_text(encoding="utf-8"))
        docs = []
        for pos, row in self.engine.data.reset_index(drop=True).iterrows():
            xy = coords.get(row["doc_id"], {})
            year = row.get("release_year")
            docs.append({
                "pos": int(pos), "id": row["doc_id"], "title": clean(row["title"]), "url": clean(row["url"]),
                "year": int(year) if pd.notna(year) else None,
                "genres": [g.strip() for g in clean(row.get("genre")).split(";") if g.strip()],
                "country": clean(row.get("country")).replace(";", ", "),
                "director": clean(row.get("director")).replace(";", ", "),
                "poster": posters.get(row["doc_id"], ""),
                "lead": trim(row["content"], 420),
                "words": int(row["word_count"]) if pd.notna(row.get("word_count")) else None,
                "x": xy.get("x", 0.5), "y": xy.get("y", 0.5),
            })
        return docs

    def semantic_scores(self, vector):
        sims = self.embeddings @ vector
        scores = np.full(self.n_docs, -1.0, dtype="float32")
        np.maximum.at(scores, self.chunk_doc, sims)
        best = np.full(self.n_docs, -1, dtype=int)
        for idx in range(len(sims)):
            doc = self.chunk_doc[idx]
            if best[doc] == -1 and sims[idx] >= scores[doc] - 1e-9:
                best[doc] = idx
        return scores, best

    def bm25_ranking(self, query):
        scores = self.engine.scores(self.engine.prep.process(query), "bm25")
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [(int(p), float(s)) for p, s in ordered if s > 0][:DEPTH]

    def search(self, query, k=10):
        started = time.perf_counter()
        terms = self.engine.prep.process(query)
        bm_pairs = self.bm25_ranking(query)
        bm_rank = [p for p, _ in bm_pairs]
        bm_score = dict(bm_pairs)
        vector, note = self.encoder.encode(query)
        has_sem = vector is not None

        results = {"semantic": [], "bm25": [], "hybrid": []}
        rank_of = {"bm25": {p: i + 1 for i, p in enumerate(bm_rank)}, "semantic": {}, "hybrid": {}}
        heat = [0.25] * self.n_docs
        if has_sem:
            scores, best = self.semantic_scores(vector)
            sem_rank = [int(p) for p in rank_from_scores(scores, DEPTH)]
            fused = reciprocal_rank_fusion([bm_rank, sem_rank], top_k=DEPTH)
            hyb_rank = [p for p, _ in fused]
            hyb_score = dict(fused)
            rank_of["semantic"] = {p: i + 1 for i, p in enumerate(sem_rank)}
            rank_of["hybrid"] = {p: i + 1 for i, p in enumerate(hyb_rank)}
            low, high = float(scores.min()), float(scores.max())
            heat = [round((float(s) - low) / ((high - low) or 1.0), 3) for s in scores]

        def scale(values):
            values = list(values)
            if not values:
                return lambda v: 0.0
            low, high = min(values), max(values)
            return (lambda v: 1.0) if high == low else (lambda v: (v - low) / (high - low))

        def item(pos, rank, score, evidence, bar):
            return {
                "pos": pos, "rank": rank, "score": round(float(score), 4), "bar": round(bar, 3), "evidence": trim(evidence),
                "ranks": {m: rank_of[m].get(pos) for m in ("bm25", "semantic", "hybrid")},
            }

        bar = scale(bm_score.values())
        term_set = set(terms)
        results["bm25"] = [
            item(p, i + 1, bm_score[p], self.engine.make_snippet(self.engine.data.loc[p, "content"], term_set), bar(bm_score[p]))
            for i, p in enumerate(bm_rank[:k])
        ]
        if has_sem:
            sbar = scale([float(scores[p]) for p in sem_rank])
            hbar = scale(hyb_score.values())
            results["semantic"] = [
                item(p, i + 1, scores[p], self.chunks.loc[best[p], "text"], sbar(float(scores[p]))) for i, p in enumerate(sem_rank[:k])
            ]
            results["hybrid"] = [
                item(p, i + 1, hyb_score[p], self.chunks.loc[best[p], "text"], hbar(hyb_score[p])) for i, p in enumerate(hyb_rank[:k])
            ]
        return {
            "query": query, "k": k, "terms": terms, "results": results, "heat": heat, "note": note,
            "available": {"semantic": has_sem, "bm25": True, "hybrid": has_sem},
            "ms": round((time.perf_counter() - started) * 1000),
        }

    def test_queries(self):
        frame = pd.read_csv(ROOT / "evaluation" / "queries_task3.csv")
        rows = []
        for r in frame.itertuples():
            ids = [i for i in str(r.relevant_doc_ids).split(";") if i in self.id_to_pos]
            rows.append({"id": r.query_id, "query": r.query, "set": r.set, "relevant": [self.id_to_pos[i] for i in ids]})
        return rows

    def eval_rows(self):
        path = ROOT / "evaluation" / "hasil_evaluasi_task3.csv"
        if not path.exists():
            return []
        return pd.read_csv(path).rename(columns={"RR": "MRR", "AP@10": "MAP@10"}).round(4).to_dict(orient="records")


def load(token=None):
    engine = SearchEngine.from_dataset(verbose=False, language_intent=False)
    return Searcher(engine, Encoder(load_stored_vectors(), token))


__all__ = ["Searcher", "load", "MODEL_NAME", "RRF_K"]
