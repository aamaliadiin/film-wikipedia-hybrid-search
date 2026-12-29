from collections import Counter

import numpy as np
from scipy import sparse


class TfidfModel:
    def __init__(self, inverted_index, doc_ids, doc_len):
        self.doc_ids = list(doc_ids)
        self.doc_pos = {d: i for i, d in enumerate(self.doc_ids)}
        self.doc_len = np.asarray(doc_len, dtype=float)
        self.terms = sorted(inverted_index)
        self.term_pos = {t: i for i, t in enumerate(self.terms)}
        self.N = len(self.doc_ids)
        self.V = len(self.terms)
        self.df = np.array([inverted_index[t]["df"] for t in self.terms], dtype=float)
        self.idf = np.log(self.N / self.df)

        rows, cols, vals = [], [], []
        for t in self.terms:
            j = self.term_pos[t]
            for doc_id, tf in inverted_index[t]["postings"]:
                pos = self.doc_pos[doc_id]
                rows.append(pos)
                cols.append(j)
                vals.append(tf / self.doc_len[pos] * self.idf[j])
        self.matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(self.N, self.V))
        self.norms = np.sqrt(np.asarray(self.matrix.multiply(self.matrix).sum(axis=1)).ravel())

    def query_weights(self, q_tokens):
        length = len(q_tokens)
        if length == 0:
            return {}
        weights = {}
        for term, count in Counter(q_tokens).items():
            if term in self.term_pos:
                weights[term] = count / length * self.idf[self.term_pos[term]]
        return weights

    def query_vector(self, q_tokens):
        weights = self.query_weights(q_tokens)
        if not weights:
            return None, weights
        cols = [self.term_pos[t] for t in weights]
        vec = sparse.csr_matrix((list(weights.values()), ([0] * len(cols), cols)), shape=(1, self.V))
        return vec, weights

    def score_tfidf(self, q_tokens, candidates):
        counts = Counter(t for t in q_tokens if t in self.term_pos)
        if not counts or not len(candidates):
            return {}
        cols = [self.term_pos[t] for t in counts]
        u = sparse.csr_matrix((list(counts.values()), (cols, [0] * len(cols))), shape=(self.V, 1))
        sums = (self.matrix[candidates] @ u).toarray().ravel()
        return {int(c): float(s) for c, s in zip(candidates, sums)}

    def score_vsm(self, q_tokens, candidates):
        vec, _ = self.query_vector(q_tokens)
        if vec is None or not len(candidates):
            return {}
        dots = (self.matrix[candidates] @ vec.T).toarray().ravel()
        denom = self.norms[candidates] * np.linalg.norm(vec.data)
        cosine = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
        return {int(c): float(s) for c, s in zip(candidates, cosine)}
