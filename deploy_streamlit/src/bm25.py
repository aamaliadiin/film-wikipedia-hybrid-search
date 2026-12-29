import math
from collections import defaultdict

import numpy as np

from src.config import B, K1


class BM25Model:
    def __init__(self, inverted_index, doc_ids, doc_len, k1=K1, b=B):
        self.index = inverted_index
        self.doc_pos = {d: i for i, d in enumerate(doc_ids)}
        self.doc_len = np.asarray(doc_len, dtype=float)
        self.N = len(doc_ids)
        self.avgdl = float(self.doc_len.mean())
        self.k1, self.b = k1, b
        self.idf = {t: math.log(1.0 + (self.N - e["df"] + 0.5) / (e["df"] + 0.5)) for t, e in inverted_index.items()}

    def tf_component(self, tf, dl, k1=None, b=None):
        k1 = self.k1 if k1 is None else k1
        b = self.b if b is None else b
        return tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl / self.avgdl))

    def score(self, q_tokens, k1=None, b=None):
        scores = defaultdict(float)
        for term in q_tokens:
            entry = self.index.get(term)
            if not entry:
                continue
            for doc_id, tf in entry["postings"]:
                pos = self.doc_pos[doc_id]
                scores[pos] += self.idf[term] * self.tf_component(tf, self.doc_len[pos], k1, b)
        return dict(scores)
