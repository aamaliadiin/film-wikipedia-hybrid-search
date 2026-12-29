from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
PAIRS = [
    ("Semantic (E5)", "BM25"),
    ("Hybrid RRF (BM25 + Semantic)", "BM25"),
    ("Hybrid RRF (BM25 + Semantic)", "Semantic (E5)"),
    ("Semantic (E5)", "VSM (Cosine)"),
    ("BM25", "VSM (Cosine)"),
    ("BM25", "TF-IDF"),
    ("Hybrid RRF (BM25 + Semantic)", "VSM (Cosine)"),
]


def main():
    results = pd.read_csv(ROOT / "evaluation" / "hasil_evaluasi_task3.csv")
    ap = results.pivot(index="query_id", columns="metode", values="AP@10")
    ap = ap.loc[[f"Q{i:02d}" for i in range(1, 11)] + [f"M{i:02d}" for i in range(1, 11)]]
    rng = np.random.default_rng(42)
    rows = []
    for a, b in PAIRS:
        diff = (ap[a] - ap[b]).to_numpy()
        wins = int((diff > 1e-9).sum())
        losses = int((diff < -1e-9).sum())
        boot = [rng.choice(diff, len(diff)).mean() for _ in range(10000)]
        low, high = np.percentile(boot, [2.5, 97.5])
        rows.append({
            "pasangan": f"{a} - {b}",
            "menang": wins,
            "seri": len(diff) - wins - losses,
            "kalah": losses,
            "selisih_rata2": round(diff.mean(), 4),
            "ci95_bawah": round(low, 4),
            "ci95_atas": round(high, 4),
            "p_wilcoxon": round(wilcoxon(diff, zero_method="wilcox").pvalue, 4),
        })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    print(f"\nAmbang Bonferroni untuk {len(PAIRS)} pasangan: {0.05 / len(PAIRS):.4f}")
    table.to_csv(ROOT / "evaluation" / "hasil_uji_statistik_task3.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
