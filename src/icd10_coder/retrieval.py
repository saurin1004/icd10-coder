"""Retrieval baseline: match note clauses to CMS code descriptions.

No training on notes. The only text the scorer sees for each code is its CMS
short and long description. The one tuned value is the similarity threshold,
picked on the val split.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from icd10_coder.codes import Code

SECTION_RE = re.compile(r"^(HPI|PMH|Social history|Family history|Assessment and plan):\s*", re.I)
ITEM_RE = re.compile(r"^\d+\.\s*")
# Clauses that mention a condition the patient does not have (or might not have).
NEGATION_RE = re.compile(
    r"\b(denies|no|not|negative for|ruled out|rule out|workup negative|without evidence)\b", re.I
)
UNCERTAIN_RE = re.compile(r"\b(possible|suspected|probable|likely|rule out|concern for)\b", re.I)


@dataclass
class Clause:
    text: str
    section: str
    skip_reason: str | None = None


def split_clauses(note: str) -> list[Clause]:
    """Split a note into short clauses tagged with their section."""
    clauses: list[Clause] = []
    section = "header"
    for line in note.splitlines():
        line = line.strip()
        m = SECTION_RE.match(line)
        if m:
            section = m.group(1).lower()
            line = line[m.end() :]
        line = ITEM_RE.sub("", line)
        if not line:
            continue
        if section == "assessment and plan":
            line = line.split(" - ")[0]  # drop the plan part of "Dx - plan."
        for sent in re.split(r"(?<=\.)\s+", line):
            parts = sent.split(",") if section == "pmh" else [sent]
            for part in parts:
                part = part.strip().rstrip(".").strip()
                if part:
                    clauses.append(Clause(part, section))
    return clauses


def apply_rules(clauses: list[Clause]) -> list[Clause]:
    """Mark clauses that should not be coded: family history, negated, uncertain."""
    for c in clauses:
        if c.section == "family history":
            c.skip_reason = "family"
        elif c.section == "header":
            c.skip_reason = "header"
        elif UNCERTAIN_RE.search(c.text):
            c.skip_reason = "uncertain"
        elif NEGATION_RE.search(c.text):
            c.skip_reason = "negated"
    return clauses


def code_documents(subset: list[Code]) -> list[str]:
    return [f"{c.short}. {c.long}" if c.short != c.long else c.long for c in subset]


class TfidfScorer:
    name = "tfidf"

    def __init__(self) -> None:
        self.vec = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ]
        )
        self.doc_matrix = None

    def fit(self, docs: list[str]) -> TfidfScorer:
        self.doc_matrix = self.vec.fit_transform(docs)
        return self

    def score(self, texts: list[str]) -> np.ndarray:
        q = self.vec.transform(texts)
        # Each sub-vectorizer is L2-normalized, so divide by 2 to keep cosine in [0, 1].
        return (q @ self.doc_matrix.T).toarray() / 2.0


class EmbeddingScorer:
    name = "embed"

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.doc_emb = None

    def fit(self, docs: list[str]) -> EmbeddingScorer:
        self.doc_emb = self.model.encode(docs, normalize_embeddings=True)
        return self

    def score(self, texts: list[str]) -> np.ndarray:
        q = self.model.encode(texts, normalize_embeddings=True, batch_size=64)
        return q @ self.doc_emb.T


class RetrievalCoder:
    """Assign the best-matching code to each kept clause if it clears the threshold."""

    def __init__(self, scorer, subset: list[Code], use_rules: bool = True) -> None:
        self.scorer = scorer.fit(code_documents(subset))
        self.codes = [c.code for c in subset]
        self.use_rules = use_rules

    def clause_scores(self, note: str) -> tuple[list[Clause], np.ndarray]:
        clauses = split_clauses(note)
        if self.use_rules:
            clauses = apply_rules(clauses)
        kept = [c for c in clauses if c.skip_reason is None]
        if not kept:
            return kept, np.zeros((0, len(self.codes)))
        return kept, self.scorer.score([c.text for c in kept])

    def predict_from_scores(self, scores: np.ndarray, threshold: float) -> list[str]:
        if scores.shape[0] == 0:
            return []
        best = scores.argmax(axis=1)
        best_score = scores.max(axis=1)
        hits = zip(best, best_score, strict=True)
        return sorted({self.codes[i] for i, s in hits if s >= threshold})

    def predict(self, note: str, threshold: float) -> list[str]:
        return self.predict_from_scores(self.clause_scores(note)[1], threshold)
