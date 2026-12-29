import re


def merge_and(p1, p2):
    i = j = 0
    out = []
    while i < len(p1) and j < len(p2):
        if p1[i] == p2[j]:
            out.append(p1[i])
            i += 1
            j += 1
        elif p1[i] < p2[j]:
            i += 1
        else:
            j += 1
    return out


def merge_or(p1, p2):
    i = j = 0
    out = []
    while i < len(p1) or j < len(p2):
        if j == len(p2) or (i < len(p1) and p1[i] < p2[j]):
            out.append(p1[i])
            i += 1
        elif i == len(p1) or p2[j] < p1[i]:
            out.append(p2[j])
            j += 1
        else:
            out.append(p1[i])
            i += 1
            j += 1
    return out


def merge_not(postings, universe_size):
    banned = set(postings)
    return [d for d in range(universe_size) if d not in banned]


class BooleanRetrieval:
    def __init__(self, preprocessor, index, doc_pos):
        self.prep = preprocessor
        self.index = index
        self.doc_pos = doc_pos
        self.universe_size = len(doc_pos)

    def postings_positions(self, term):
        entry = self.index.get(term)
        return [] if entry is None else [self.doc_pos[d] for d, _ in entry["postings"]]

    def search(self, query):
        self.tokens = re.findall(r'\(|\)|"[^"]+"|[^\s()"]+', query)
        self.pos = 0
        result = self._or()
        if self.pos != len(self.tokens):
            raise ValueError("Ekspresi Boolean tidak lengkap atau tidak seimbang")
        return result

    def _peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    @staticmethod
    def _starts_operand(tok):
        return tok is not None and (tok in {"(", "NOT"} or tok not in {"AND", "OR", ")"})

    def _or(self):
        left = self._and()
        while self._peek() == "OR":
            self.pos += 1
            left = merge_or(left, self._and())
        return left

    def _and(self):
        left = self._not()
        while self._peek() == "AND" or self._starts_operand(self._peek()):
            if self._peek() == "AND":
                self.pos += 1
            left = merge_and(left, self._not())
        return left

    def _not(self):
        if self._peek() == "NOT":
            self.pos += 1
            return merge_not(self._not(), self.universe_size)
        return self._atom()

    def _atom(self):
        tok = self._peek()
        if tok is None:
            raise ValueError("Ekspresi Boolean berakhir tiba-tiba")
        self.pos += 1
        if tok == "(":
            inner = self._or()
            if self._peek() != ")":
                raise ValueError("Tanda kurung tutup tidak ditemukan")
            self.pos += 1
            return inner
        terms = self.prep.process(tok.strip('"'))
        if not terms:
            return []
        result = self.postings_positions(terms[0])
        for term in terms[1:]:
            result = merge_and(result, self.postings_positions(term))
        return result
