"""Lexical evidence overlap: the answerability signal that cosine similarity lacks.

Dense cosine says "this chunk is about the same topic". Near-domain unsupported questions (a bank's
chargeback time, a late-express compensation amount) are on-topic for the policies yet unanswerable, so
their cosine overlaps with that of supported questions. Lexical support asks a different question: how
much of the question's *information* does one retrieved chunk actually contain?

    support = sum idf(t) for question terms t found in the chunk / sum idf(t) for all question terms

Terms are stemmed content words; chunk terms include the title (as in the embedding input); idf is the
Okapi BM25 idf over this corpus' chunks. A question word that never occurs in the corpus is weighted
with the largest idf, so asking about something the policies never mention costs points. Idea adapted
from the rag-pipeline-project's lexical evidence gate.
"""

from __future__ import annotations

import math
from collections import Counter

from .models import Chunk
from .text import content_terms


class LexicalEvidence:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.terms = {c.chunk_id: set(content_terms(f"{c.title} {c.text}")) for c in chunks}
        n = len(chunks)
        df = Counter(t for terms in self.terms.values() for t in terms)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.unseen = max(self.idf.values(), default=1.0)

    def support(self, question: str, chunk: Chunk) -> tuple[float, list[str]]:
        """Return (score in [0,1], missing terms) for one chunk."""
        wanted = list(dict.fromkeys(content_terms(question)))
        if not wanted:
            return 0.0, []
        have = self.terms.get(chunk.chunk_id) or set(content_terms(f"{chunk.title} {chunk.text}"))
        weight = {t: self.idf.get(t, self.unseen) for t in wanted}
        total = sum(weight.values())
        found = sum(weight[t] for t in wanted if t in have)
        return found / total, [t for t in wanted if t not in have]
