import numpy as np
import pandas as pd


def precision_at_k(ranked, relevant, k):
    return sum(1 for d in ranked[:k] if d in relevant) / k


def recall_at_k(ranked, relevant, k):
    return sum(1 for d in ranked[:k] if d in relevant) / len(relevant)


def reciprocal_rank(ranked, relevant):
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def average_precision_at_k(ranked, relevant, k):
    hits, total = 0, 0.0
    for i, d in enumerate(ranked[:k], 1):
        if d in relevant:
            hits += 1
            total += hits / i
    return total / min(len(relevant), k)


def load_queries(path):
    frame = pd.read_csv(path)
    frame["relevant"] = frame["relevant_doc_ids"].map(lambda s: set(str(s).split(";")))
    return frame


def evaluate(rankers, queries, depth=100):
    rows = []
    for q in queries.itertuples():
        for name, ranker in rankers.items():
            ranked = ranker(q.query, depth)
            rows.append({
                "query_id": q.query_id, "set": q.set, "query": q.query, "metode": name,
                "P@5": precision_at_k(ranked, q.relevant, 5), "P@10": precision_at_k(ranked, q.relevant, 10),
                "R@5": recall_at_k(ranked, q.relevant, 5), "R@10": recall_at_k(ranked, q.relevant, 10),
                "RR": reciprocal_rank(ranked, q.relevant), "AP@10": average_precision_at_k(ranked, q.relevant, 10),
            })
    return pd.DataFrame(rows)


def summarize(results, order, by=None):
    cols = ["P@5", "P@10", "R@5", "R@10", "RR", "AP@10"]
    group = ["metode"] if by is None else [by, "metode"]
    table = results.groupby(group)[cols].mean()
    table = table.rename(columns={"RR": "MRR", "AP@10": "MAP@10"})
    return table.reindex(order, level="metode") if by is None else table.reindex(
        pd.MultiIndex.from_product([sorted(results[by].unique()), order], names=[by, "metode"]))
