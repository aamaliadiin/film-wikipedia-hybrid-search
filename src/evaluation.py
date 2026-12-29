import pandas as pd

import argparse

from src.config import EVAL_DIR, FRESH_QUERIES_PATH, HELDOUT_QUERIES_PATH, LANGUAGE_QUERIES_PATH, LEAD_BOOST, QUERIES_PATH
from src.search_engine import SearchEngine

METRICS = ["P@5", "P@10", "R@5", "R@10", "F1@5", "F1@10", "AP@10"]
MODELS = ["tfidf", "vsm", "bm25"]
LABEL = {"tfidf": "TF-IDF", "vsm": "VSM (Cosine)", "bm25": "BM25"}


def precision_at_k(ranked, relevant, k):
    return sum(1 for d in ranked[:k] if d in relevant) / k


def recall_at_k(ranked, relevant, k):
    return sum(1 for d in ranked[:k] if d in relevant) / len(relevant)


def f1_at_k(ranked, relevant, k):
    p, r = precision_at_k(ranked, relevant, k), recall_at_k(ranked, relevant, k)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def average_precision_at_k(ranked, relevant, k):
    hits, total = 0, 0.0
    for i, d in enumerate(ranked[:k], 1):
        if d in relevant:
            hits += 1
            total += hits / i
    return total / min(len(relevant), k)


def load_queries(path=QUERIES_PATH):
    frame = pd.read_csv(path)
    frame["relevant"] = frame["relevant_doc_ids"].map(lambda s: set(str(s).split(";")))
    return frame


def evaluate(engine, queries, k1=None, b=None):
    rows = []
    for q in queries.itertuples():
        for method in MODELS:
            ranked = engine.ranked_ids(q.query, method, 10, k1, b)
            row = {"query_id": q.query_id, "query": q.query, "metode": method}
            for k in (5, 10):
                row[f"P@{k}"] = precision_at_k(ranked, q.relevant, k)
                row[f"R@{k}"] = recall_at_k(ranked, q.relevant, k)
                row[f"F1@{k}"] = f1_at_k(ranked, q.relevant, k)
            row["AP@10"] = average_precision_at_k(ranked, q.relevant, 10)
            rows.append(row)
    return pd.DataFrame(rows)


def macro_average(results):
    table = results.groupby("metode")[METRICS].mean().loc[MODELS]
    table.index = [LABEL[m] for m in table.index]
    return table


def main():
    parser = argparse.ArgumentParser(description="Evaluasi TF-IDF, VSM, dan BM25")
    parser.add_argument("--heldout", action="store_true", help="Pakai kueri uji terpisah (queries_heldout.csv)")
    parser.add_argument("--fresh", action="store_true", help="Pakai set kueri baru untuk validasi prapemrosesan (queries_fresh.csv)")
    parser.add_argument("--language", action="store_true", help="Pakai kueri berdasarkan bahasa film (queries_language.csv)")
    parser.add_argument("--no-language-fix", action="store_true", help="Matikan penanganan kueri bahasa (pencarian teks biasa)")
    parser.add_argument("--lead-boost", type=int, default=LEAD_BOOST, help="Jumlah pengulangan kalimat pertama (0 = tanpa penguatan)")
    args = parser.parse_args()

    engine = SearchEngine.from_dataset(verbose=False, lead_boost=args.lead_boost, language_intent=not args.no_language_fix)
    path = (LANGUAGE_QUERIES_PATH if args.language else FRESH_QUERIES_PATH if args.fresh
            else HELDOUT_QUERIES_PATH if args.heldout else QUERIES_PATH)
    queries = load_queries(path)
    results = evaluate(engine, queries)
    summary = macro_average(results)
    tag = "language" if args.language else "fresh" if args.fresh else "heldout" if args.heldout else "dev"
    print(f"Evaluasi {len(queries)} query ({tag}), lead_boost = {args.lead_boost}")
    print(summary.round(3).to_string())
    if args.language:
        print("Catatan: dokumen yang diharapkan berasal dari metadata bahasa yang sama dengan filter, jadi skor setelah perbaikan tidak independen.")
    if args.lead_boost == LEAD_BOOST and not args.no_language_fix:
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        suffix = "_language" if args.language else "_fresh" if args.fresh else "_heldout" if args.heldout else ""
        results.to_csv(EVAL_DIR / f"hasil_evaluasi{suffix}.csv", index=False, encoding="utf-8")
        summary.round(4).to_csv(EVAL_DIR / f"ringkasan_evaluasi{suffix}.csv", encoding="utf-8")


if __name__ == "__main__":
    main()