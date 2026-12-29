import json
import re
import time
import unicodedata
from collections import Counter

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

from src.config import (
    DATASET_PREPROCESSED, INDEX_FIELDS, LEAD_BOOST, NAME_MAX_DF, PHRASE_FIELDS, PROTECTED_FIELDS,
    REQUIRED_COLUMNS, STEM_CACHE_PATH,
)

SASTRAWI_STOPWORDS = set(StopWordRemoverFactory().get_stop_words())
EXTRA_STOPWORDS_ID = {
    "sebuah", "seorang", "suatu", "tersebut", "menjadi", "kemudian", "bersama", "merupakan",
    "berdasarkan", "selama", "beberapa", "lebih", "hingga", "atas", "mana", "sedang", "sama",
    "salah", "lalu", "sendiri", "semua", "banyak", "sangat", "hampir", "sejak", "bahkan",
}
EXTRA_STOPWORDS_EN = {"the", "of", "and", "for", "with", "from", "to", "on", "at", "by", "an"}
STOPWORD_KEEP = {"dua"}
STOPWORDS = (SASTRAWI_STOPWORDS | EXTRA_STOPWORDS_ID | EXTRA_STOPWORDS_EN) - STOPWORD_KEEP

STEM_OVERRIDES = {
    "pemeran": "peran", "memerankan": "peran", "berperan": "peran", "perankan": "peran",
    "menikah": "nikah", "menikahi": "nikah", "dinikahi": "nikah", "pernikahan": "nikah",
    "penghargaan": "penghargaan", "pengalaman": "pengalaman", "perasaan": "perasaan",
    "mengerikan": "ngeri", "memperoleh": "peroleh", "telugu": "telugu",
}

VARIANT_MAP = {
    "horror": "horor", "romansa": "romantis", "romantik": "romantis", "triler": "thriller",
    "laga": "aksi", "hongkong": ["hong", "kong"],
}

CHAR_MAP = str.maketrans({"ø": "o", "ł": "l", "đ": "d", "æ": "ae", "œ": "oe", "ß": "ss", "ð": "d", "þ": "th"})
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


class Preprocessor:
    def __init__(self, stopwords=STOPWORDS, protected=None, phrases=None, overrides=None, cache=None,
                 use_stemming=True, variants=None):
        self.stopwords = set(stopwords)
        self.variants = dict(VARIANT_MAP if variants is None else variants)
        self.protected = set(protected or ())
        self.phrases = set(phrases or ())
        self.overrides = dict(STEM_OVERRIDES if overrides is None else overrides)
        self.cache = dict(cache or {})
        self.use_stemming = use_stemming
        self.stemmer = StemmerFactory().create_stemmer() if use_stemming else None

    def normalize(self, text):
        text = unicodedata.normalize("NFKC", str(text)).replace("\u00a0", " ")
        text = re.sub(r"\[(?:\d+|[a-zA-Z]|catatan \d+|butuh rujukan)\]", " ", text)
        text = text.lower().translate(CHAR_MAP)
        text = unicodedata.normalize("NFKD", text)
        text = "".join(ch for ch in text if not unicodedata.combining(ch))
        text = re.sub(r"(?<=\d)\.(?=\d{3}(?!\d))", "", text)
        return re.sub(r"[\u2013\u2014\u2212]", " ", text)

    def tokenize(self, text):
        tokens = []
        for tok in TOKEN_RE.findall(text):
            if "-" not in tok:
                tokens.append(tok)
                continue
            parts = tok.split("-")
            if len(set(parts)) == 1:
                tokens.append(tok)
            else:
                tokens.extend(parts)
        normalized = []
        for tok in tokens:
            replacement = self.variants.get(tok, tok)
            normalized.extend(replacement if isinstance(replacement, list) else [replacement])
        return normalized

    def phrase_tokens(self, tokens):
        found = []
        for i in range(len(tokens)):
            for size in (3, 2, 1):
                key = tuple(tokens[i:i + size])
                if len(key) == size and key in self.phrases:
                    found.append("_".join(key).replace("-", "_"))
        return found

    def stem_token(self, tok):
        if not self.use_stemming or tok.isdigit():
            return tok
        if tok in self.overrides:
            return self.overrides[tok]
        if tok in self.protected:
            return tok
        if "-" in tok:
            return self.stem_token(tok.split("-")[0])
        if tok not in self.cache:
            self.cache[tok] = self.stemmer.stem(tok)
        return self.cache[tok]

    def stages(self, text):
        normalized = self.normalize(text)
        tokens = self.tokenize(normalized)
        kept = [t for t in tokens if len(t) > 1 or t.isdigit()]
        no_stop = [t for t in kept if t not in self.stopwords]
        stemmed = [self.stem_token(t) for t in no_stop]
        phrases = self.phrase_tokens(kept)
        return {
            "normalized": normalized,
            "tokens": tokens,
            "no_stopword": no_stop,
            "stemmed": stemmed,
            "phrases": phrases,
            "final": [t for t in stemmed if t] + phrases,
        }

    def process(self, text):
        return self.stages(text)["final"]

    def candidate_stems(self, texts):
        needed = set()
        for text in texts:
            for tok in self.tokenize(self.normalize(text)):
                if len(tok) < 2 or tok in self.stopwords or tok.isdigit():
                    continue
                if tok in self.overrides or tok in self.protected:
                    continue
                base = tok.split("-")[0] if "-" in tok else tok
                if len(base) < 2 or base.isdigit() or base in self.stopwords:
                    continue
                if base in self.overrides or base in self.protected:
                    continue
                needed.add(base)
        return needed - set(self.cache)


def normalize_for_dedup(text):
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"\W+", " ", text).strip()


def clean_collection(df):
    data = df.copy()
    log = [("Dokumen awal", len(data), 0)]
    for col in ("title", "content"):
        data[col] = data[col].fillna("").astype(str).str.strip()

    def drop_step(label, keep):
        nonlocal data
        before = len(data)
        data = data[keep(data)]
        log.append((label, len(data), before - len(data)))

    drop_step("Judul atau isi kosong", lambda d: (d["title"] != "") & (d["content"] != ""))
    drop_step("doc_id ganda", lambda d: ~d["doc_id"].duplicated())
    drop_step("URL ganda", lambda d: ~d["url"].str.lower().str.rstrip("/").duplicated())
    drop_step("Isi ganda", lambda d: ~d["content"].map(normalize_for_dedup).duplicated())

    data = data.reset_index(drop=True)
    data["doc_text"] = data[INDEX_FIELDS].agg(". ".join, axis=1)
    return data, pd.DataFrame(log, columns=["Langkah", "Sisa dokumen", "Dihapus"])


def meta_values(df, fields):
    for field in fields:
        if field not in df.columns:
            continue
        for value in df[field].dropna().astype(str):
            for item in re.split(r"\s*;\s*", value):
                if item.strip():
                    yield item.strip()


def load_stem_cache(path=STEM_CACHE_PATH):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_stem_cache(cache, path=STEM_CACHE_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def build_preprocessor(data, cache=None):
    bootstrap = Preprocessor(use_stemming=False)

    phrase_counter = Counter()
    for value in meta_values(data, PHRASE_FIELDS):
        toks = bootstrap.tokenize(bootstrap.normalize(value))
        if 2 <= len(toks) <= 3 or (len(toks) == 1 and "-" in toks[0]):
            phrase_counter[tuple(toks)] += 1
    phrases = {p for p, n in phrase_counter.items() if n >= 2}

    doc_freq = Counter()
    for text in data["doc_text"]:
        doc_freq.update(set(bootstrap.tokenize(bootstrap.normalize(text))))

    names = set()
    for value in meta_values(data, PROTECTED_FIELDS):
        names.update(t for t in bootstrap.tokenize(bootstrap.normalize(value)) if not t.isdigit())
    protected = {t for t in names if doc_freq[t] <= NAME_MAX_DF and t not in STOPWORDS}

    return Preprocessor(protected=protected, phrases=phrases, cache=cache)


def warm_up_stemming(prep, texts, cache_path=STEM_CACHE_PATH, verbose=True):
    pending = prep.candidate_stems(texts)
    if not pending:
        return
    if verbose:
        print(f"Stemming {len(pending)} kata baru (proses pertama dapat memakan beberapa menit)")
    start = time.time()
    for i, word in enumerate(sorted(pending), 1):
        prep.stem_token(word)
        if verbose and i % 2000 == 0:
            print(f"  {i}/{len(pending)} kata ({time.time() - start:.0f} detik)")
    save_stem_cache(prep.cache, cache_path)


def lead_sentence(content):
    return re.split(r"(?<=[.!?])\s", str(content), maxsplit=1)[0]


def prepare_collection(raw_df, cache_path=STEM_CACHE_PATH, verbose=True, lead_boost=LEAD_BOOST):
    missing = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan pada dataset: {missing}")
    data, log = clean_collection(raw_df)
    prep = build_preprocessor(data, cache=load_stem_cache(cache_path))
    warm_up_stemming(prep, data["doc_text"], cache_path, verbose)
    body_tokens = data["doc_text"].map(prep.process)
    lead_tokens = data["content"].map(lambda c: prep.process(lead_sentence(c)))
    data["tokens"] = [body + lead * lead_boost for body, lead in zip(body_tokens, lead_tokens)]
    data["doc_len"] = data["tokens"].map(len)
    data["text_preprocessed"] = data["tokens"].map(" ".join)
    return data, prep, log


def save_preprocessed(data, path=DATASET_PREPROCESSED):
    path.parent.mkdir(parents=True, exist_ok=True)
    data.drop(columns=["tokens"]).to_csv(path, index=False, encoding="utf-8")
