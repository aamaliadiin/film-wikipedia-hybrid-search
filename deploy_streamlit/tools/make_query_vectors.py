import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from layar.config import EXAMPLES
from layar.searcher import normalize
from src.semantic import MODEL_NAME


def main():
    queries = list(pd.read_csv(ROOT / "evaluation" / "queries_task3.csv")["query"]) + list(EXAMPLES)
    extra = ROOT / "data" / "query_tambahan.txt"
    if extra.exists():
        queries += [line.strip() for line in extra.read_text(encoding="utf-8").splitlines() if line.strip()]
    cleaned = [" ".join(q.split()) for q in queries]
    unique = list({normalize(q): q for q in reversed(cleaned)}.values())[::-1]

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode(["query: " + q for q in unique], normalize_embeddings=True, show_progress_bar=True)
    target = ROOT / "data" / "query_vectors.npz"
    np.savez_compressed(target, queries=np.array(unique), vectors=vectors.astype("float32"))
    print(f"{len(unique)} query disimpan ke {target}")


if __name__ == "__main__":
    main()
