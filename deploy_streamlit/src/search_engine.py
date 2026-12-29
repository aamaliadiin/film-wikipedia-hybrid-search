import argparse
import re

import pandas as pd

from src.bm25 import BM25Model
from src.boolean_retrieval import BooleanRetrieval
from src.config import (
    B, DATASET_PREPROCESSED, DATASET_RAW, INDEX_PATH, INDEX_TABLE_PATH, K1, LEAD_BOOST, SNIPPET_CHARS, TOP_K,
)
from src.indexing import build_inverted_index, candidate_docs, index_to_table, save_index
from src.language_query import LanguageIndex
from src.preprocessing import prepare_collection, save_preprocessed
from src.tfidf_retrieval import TfidfModel

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
METHOD_LABEL = {"tfidf": "TF-IDF", "vsm": "VSM (Cosine Similarity)", "bm25": "BM25"}


def normalize_scores(score_dict):
    if not score_dict:
        return {}
    low, high = min(score_dict.values()), max(score_dict.values())
    if high == low:
        return {pos: 1.0 for pos in score_dict}
    return {pos: (score - low) / (high - low) for pos, score in score_dict.items()}


def rank_scores(score_dict, top_k):
    ordered = sorted(score_dict.items(), key=lambda item: (-item[1], item[0]))
    return [(pos, score) for pos, score in ordered[:top_k] if score > 0]


class SearchEngine:
    def __init__(self, data, prep, index, k1=K1, b=B, language_intent=True):
        self.data = data
        self.language_intent = language_intent
        self.language = LanguageIndex(data)
        self.prep = prep
        self.index = index
        self.doc_ids = data["doc_id"].tolist()
        self.doc_pos = {d: i for i, d in enumerate(self.doc_ids)}
        self.doc_len = data["doc_len"].to_numpy(dtype=float)
        self.tfidf = TfidfModel(index, self.doc_ids, self.doc_len)
        self.bm25 = BM25Model(index, self.doc_ids, self.doc_len, k1, b)
        self.boolean = BooleanRetrieval(prep, index, self.doc_pos)

    @classmethod
    def from_dataset(cls, path=DATASET_RAW, k1=K1, b=B, verbose=True, lead_boost=LEAD_BOOST, language_intent=True):
        raw = pd.read_csv(path)
        data, prep, _ = prepare_collection(raw, verbose=verbose, lead_boost=lead_boost)
        index = build_inverted_index(data["doc_id"].tolist(), data["tokens"].tolist())
        return cls(data, prep, index, k1, b, language_intent)

    def save_artifacts(self):
        save_preprocessed(self.data, DATASET_PREPROCESSED)
        save_index(self.index, self.doc_ids, self.doc_len, INDEX_PATH)
        index_to_table(self.index, len(self.doc_ids)).to_csv(INDEX_TABLE_PATH, index=False, encoding="utf-8")

    def candidates(self, tokens):
        return candidate_docs(self.index, self.doc_pos, tokens)

    def scores(self, tokens, method, k1=None, b=None):
        if method == "tfidf":
            return self.tfidf.score_tfidf(tokens, self.candidates(tokens))
        if method == "vsm":
            return self.tfidf.score_vsm(tokens, self.candidates(tokens))
        if method == "bm25":
            return self.bm25.score(tokens, k1, b)
        raise ValueError(f"Metode harus salah satu dari {list(METHOD_LABEL)}")

    def parse_language(self, query):
        return self.language.parse(query) if self.language_intent else None

    def language_scores(self, intent, method, k1=None, b=None):
        tokens = self.prep.process(intent.remaining) if intent.remaining.strip() else []
        if not intent.known:
            return tokens, {}
        if not [t for t in tokens if t != "film"]:
            return tokens, {p: (1.0 if p in intent.primary else 0.5) for p in intent.positions}
        raw = self.scores(tokens, method, k1, b)
        return tokens, {p: s for p, s in raw.items() if p in intent.positions}

    def ranked_ids(self, query, method, top_k=10, k1=None, b=None):
        intent = self.parse_language(query)
        if intent is not None:
            _, scores = self.language_scores(intent, method, k1, b)
        else:
            scores = self.scores(self.prep.process(query), method, k1, b)
        return [self.doc_ids[p] for p, _ in rank_scores(scores, top_k)]

    def make_snippet(self, content, q_terms, max_chars=SNIPPET_CHARS):
        sentences = SENTENCE_SPLIT.split(content)
        best, best_hits = sentences[0], -1
        for sentence in sentences:
            hits = len(set(self.prep.process(sentence)) & q_terms)
            if hits > best_hits:
                best, best_hits = sentence, hits
        if len(best) <= max_chars:
            return best
        return best[:max_chars].rsplit(" ", 1)[0] + " ..."

    def search(self, query, method="bm25", top_k=TOP_K, k1=None, b=None):
        info = {"query": query, "method": method, "tokens": [], "candidates": 0, "message": None}
        columns = ["rank", "doc_id", "title", "url", "score", "score_norm", "snippet"]
        empty = pd.DataFrame(columns=columns)

        if method not in METHOD_LABEL:
            raise ValueError(f"Metode harus salah satu dari {list(METHOD_LABEL)}")
        if not query or not query.strip():
            info["message"] = "Query kosong. Masukkan kata kunci pencarian."
            return empty, info

        intent = self.parse_language(query)
        if intent is not None:
            return self._search_language(query, intent, method, top_k, k1, b, columns, empty, info)

        tokens = self.prep.process(query)
        info["tokens"] = tokens
        if not tokens:
            info["message"] = "Query hanya berisi kata umum (stopword) sehingga tidak ada kata kunci yang dapat dicari."
            return empty, info

        cands = self.candidates(tokens)
        info["candidates"] = len(cands)
        if not cands:
            info["message"] = f'Tidak ditemukan dokumen yang sesuai untuk query "{query}". Coba gunakan kata kunci lain.'
            return empty, info

        all_scores = self.scores(tokens, method, k1, b)
        norm = normalize_scores(all_scores)
        ranked = rank_scores(all_scores, top_k)
        q_terms = set(tokens)
        rows = [
            {"rank": r, "doc_id": self.doc_ids[p], "title": self.data.loc[p, "title"], "url": self.data.loc[p, "url"],
             "score": round(s, 4), "score_norm": round(norm[p], 4), "snippet": self.make_snippet(self.data.loc[p, "content"], q_terms)}
            for r, (p, s) in enumerate(ranked, 1)
        ]
        return pd.DataFrame(rows, columns=columns), info

    def _search_language(self, query, intent, method, top_k, k1, b, columns, empty, info):
        info["language"] = intent.language
        info["language_docs"] = len(intent.positions)
        if not intent.known:
            info["message"] = f'Tidak ada film berbahasa "{intent.language}" pada koleksi. Periksa penulisan nama bahasa.'
            return empty, info
        tokens, scores = self.language_scores(intent, method, k1, b)
        info["tokens"] = tokens
        info["candidates"] = len(intent.positions)
        if not scores:
            info["message"] = (f"Tidak ada film berbahasa {intent.language} yang memuat kata lain pada query "
                               f'"{intent.remaining}". Coba query yang lebih singkat.')
            return empty, info
        norm = normalize_scores(scores)
        q_terms = set(tokens)
        rows = [
            {"rank": r, "doc_id": self.doc_ids[p], "title": self.data.loc[p, "title"], "url": self.data.loc[p, "url"],
             "score": round(s, 4), "score_norm": round(norm[p], 4),
             "snippet": self.make_snippet(self.data.loc[p, "content"], q_terms)}
            for r, (p, s) in enumerate(rank_scores(scores, top_k), 1)
        ]
        return pd.DataFrame(rows, columns=columns), info

    def show(self, query, method="bm25", top_k=TOP_K):
        methods = list(METHOD_LABEL) if method == "all" else [method]
        for m in methods:
            result, info = self.search(query, m, top_k)
            print("=" * 100)
            print(f"Query   : {query}")
            print(f"Metode  : {METHOD_LABEL[m]}   |   Top-{top_k}")
            if info.get("language"):
                print(f"Bahasa  : {info['language']} ({info['language_docs']} film pada koleksi)")
            if info["tokens"]:
                print(f"Token   : {info['tokens']}   |   Kandidat: {info['candidates']} dokumen")
            print("-" * 100)
            if info["message"]:
                print(info["message"])
                continue
            for _, row in result.iterrows():
                print(f"{row['rank']:2d}. {row['title']}   [skor {row['score']:.4f} | norm {row['score_norm']:.3f}]")
                print(f"    {row['url']}")
                print(f"    {row['snippet']}\n")

    def boolean_search(self, query):
        positions = self.boolean.search(query)
        return self.data.loc[positions, ["doc_id", "title", "url"]].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Mesin pencari film Wikipedia Bahasa Indonesia")
    parser.add_argument("query", nargs="?", help="Query pencarian. Kosongkan untuk mode interaktif.")
    parser.add_argument("--method", choices=["tfidf", "vsm", "bm25", "all"], default="bm25")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--boolean", action="store_true", help="Gunakan Boolean Retrieval (AND, OR, NOT)")
    parser.add_argument("--build", action="store_true", help="Bangun ulang dataset_preprocessed.csv dan inverted_index.json")
    args = parser.parse_args()

    engine = SearchEngine.from_dataset()
    if args.build:
        engine.save_artifacts()
        print(f"Artefak disimpan: {DATASET_PREPROCESSED}, {INDEX_PATH}, dan {INDEX_TABLE_PATH}")
        return

    def run(query):
        if args.boolean:
            print(engine.boolean_search(query).to_string(index=False))
        else:
            engine.show(query, args.method, args.top_k)

    if args.query:
        run(args.query)
        return
    print("Mesin pencari film. Ketik 'keluar' untuk berhenti.")
    while True:
        query = input("\nQuery: ").strip()
        if query.lower() in {"keluar", "exit", "quit"}:
            break
        run(query)


if __name__ == "__main__":
    main()