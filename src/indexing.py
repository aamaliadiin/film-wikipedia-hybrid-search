import json
import math
from collections import Counter, defaultdict

import pandas as pd

from src.config import INDEX_PATH


def build_inverted_index(doc_ids, token_lists):
    order = {doc_id: i for i, doc_id in enumerate(doc_ids)}
    raw_index = defaultdict(dict)
    for doc_id, tokens in zip(doc_ids, token_lists):
        for term, tf in Counter(tokens).items():
            raw_index[term][doc_id] = tf
    index = {}
    for term in sorted(raw_index):
        postings = sorted(raw_index[term].items(), key=lambda item: order[item[0]])
        index[term] = {"df": len(postings), "postings": [[d, tf] for d, tf in postings]}
    return index


def candidate_docs(index, doc_pos, q_tokens):
    cands = set()
    for term in set(q_tokens):
        entry = index.get(term)
        if entry:
            cands.update(doc_pos[d] for d, _ in entry["postings"])
    return sorted(cands)


def save_index(index, doc_ids, doc_len, path=INDEX_PATH):
    payload = {
        "meta": {"num_docs": len(doc_ids), "avg_doc_length": float(sum(doc_len) / len(doc_ids)), "vocabulary_size": len(index)},
        "doc_length": {d: int(l) for d, l in zip(doc_ids, doc_len)},
        "index": index,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_index(path=INDEX_PATH):
    return json.loads(path.read_text(encoding="utf-8"))


def index_to_table(index, num_docs):
    rows = []
    for term, entry in index.items():
        rows.append({
            "term": term,
            "df": entry["df"],
            "idf": round(math.log(num_docs / entry["df"]) + 1.0, 4),
            "total_tf": sum(tf for _, tf in entry["postings"]),
            "postings": "; ".join(f"{d}({tf})" for d, tf in entry["postings"]),
        })
    return pd.DataFrame(rows)


def term_document_matrix(index, terms, doc_ids):
    table = pd.DataFrame(0, index=terms, columns=doc_ids)
    for term in terms:
        for doc_id, tf in index.get(term, {"postings": []})["postings"]:
            if doc_id in table.columns:
                table.loc[term, doc_id] = tf
    table.index.name = "term"
    return table
