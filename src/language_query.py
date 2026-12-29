import re
from collections import namedtuple

import pandas as pd

LANGUAGE_PREFIX_MAP = {
    "inggris": "inggris", "english": "inggris", "kanton": "kanton", "cantonese": "kanton", "korean": "korea",
    "thailand": "thai", "persian": "persia", "ceska": "ceko", "isyarat": "isyarat", "perancis": "prancis",
}
LANGUAGE_FAMILIES = {"tionghoa": {"tionghoa", "mandarin", "kanton", "hunan", "tiochiu"}}
NOT_A_LANGUAGE = {"", "tidak ada dialog", "film bisu", "bisu"}

LanguageIntent = namedtuple("LanguageIntent", ["language", "known", "remaining", "matched_text", "positions", "primary"])


def normalize_language(value):
    text = re.sub(r"\(.*?\)", " ", str(value).lower())
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^bahasa\s+", "", text)
    for prefix, canonical in LANGUAGE_PREFIX_MAP.items():
        if text == prefix or text.startswith(prefix + " "):
            return canonical
    return text


def split_language_values(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    parts = (normalize_language(part) for part in re.split(r"[;,/]", str(value)))
    return [part for part in parts if part not in NOT_A_LANGUAGE]


class LanguageIndex:
    def __init__(self, data):
        self.doc_languages = []
        for _, row in data.iterrows():
            field = split_language_values(row.get("language"))
            from_categories = [normalize_language(m) for m in re.findall(r"[Ff]ilm berbahasa ([^;]+)", str(row.get("categories", "")))]
            merged = list(dict.fromkeys(field + [c for c in from_categories if c not in NOT_A_LANGUAGE]))
            self.doc_languages.append(merged)
        self.primary_language = [langs[0] if langs else None for langs in self.doc_languages]
        self.names = {lang for langs in self.doc_languages for lang in langs}
        self.surface_names = self.names | set(LANGUAGE_PREFIX_MAP) | set(LANGUAGE_FAMILIES)
        ordered = sorted(self.surface_names, key=len, reverse=True)
        names_pattern = "|".join(re.escape(name) for name in ordered)
        self.known_pattern = re.compile(rf"\b(berbahasa|bahasa)\s+({names_pattern})\b", re.IGNORECASE)
        self.strict_pattern = re.compile(r"\bberbahasa\s+([a-z]+)\b", re.IGNORECASE)

    def members(self, canonical):
        return LANGUAGE_FAMILIES.get(canonical, {canonical})

    def parse(self, query):
        match = self.known_pattern.search(query)
        if match:
            canonical = normalize_language(match.group(2))
            targets = self.members(canonical)
            positions = {p for p, langs in enumerate(self.doc_languages) if targets & set(langs)}
            primary = {p for p in positions if self.primary_language[p] in targets}
            remaining = (query[:match.start()] + " " + query[match.end():]).strip()
            return LanguageIntent(canonical, True, remaining, match.group(0), positions, primary)
        strict = self.strict_pattern.search(query)
        if strict:
            remaining = (query[:strict.start()] + " " + query[strict.end():]).strip()
            return LanguageIntent(strict.group(1).lower(), False, remaining, strict.group(0), set(), set())
        return None