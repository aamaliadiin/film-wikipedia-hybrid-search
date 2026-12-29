import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from layar.searcher import normalize, unit
from src.semantic import make_chunks, rank_from_scores


def main():
    stored = np.load(ROOT / "data" / "query_vectors.npz", allow_pickle=False)
    vectors = {normalize(q): unit(v) for q, v in zip(stored["queries"].tolist(), stored["vectors"])}
    data = pd.read_csv(ROOT / "data" / "dataset_crawling_ir.csv")
    chunks = make_chunks(data)
    embeddings = np.load(ROOT / "embeddings" / "chunk_embeddings.npy")
    owner = chunks["doc_pos"].to_numpy()
    doc_ids = list(data["doc_id"])
    queries = pd.read_csv(ROOT / "evaluation" / "queries_task3.csv")
    reference = pd.read_csv(ROOT / "evaluation" / "hasil_evaluasi_task3.csv")
    reference = reference[reference["metode"] == "Semantic (E5)"].set_index("query_id")["AP@10"]

    differences = []
    for row in queries.itertuples():
        key = normalize(row.query)
        if key not in vectors:
            print(f"{row.query_id}: vektor query tidak ada")
            differences.append(row.query_id)
            continue
        chunk_scores = embeddings @ vectors[key]
        doc_scores = np.full(len(data), -9.0)
        np.maximum.at(doc_scores, owner, chunk_scores)
        top = rank_from_scores(doc_scores, 10)
        relevant = set(row.relevant_doc_ids.split(";"))
        hits = [doc_ids[i] in relevant for i in top]
        ap = sum(sum(hits[: i + 1]) / (i + 1) for i in range(10) if hits[i]) / min(len(relevant), 10)
        if abs(ap - reference[row.query_id]) > 1e-3:
            print(f"{row.query_id}: AP@10 {ap:.4f}, notebook {reference[row.query_id]:.4f}")
            differences.append(row.query_id)
    if differences:
        print(f"{len(differences)} dari {len(queries)} query tidak cocok dengan notebook. Jalankan ulang tools/make_query_vectors.py.")
    else:
        print(f"Semua {len(queries)} query cocok dengan hasil notebook.")


if __name__ == "__main__":
    main()
