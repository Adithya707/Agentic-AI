"""PDF loading and lightweight, page-aware document tools."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


_TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)
_STOP_WORDS = {
    "about", "after", "also", "and", "are", "because", "been", "before",
    "being", "between", "but", "can", "could", "does", "during", "each",
    "for", "from", "has", "have", "into", "its", "may", "more", "most",
    "not", "our", "out", "over", "such", "than", "that", "the", "their",
    "them", "there", "these", "they", "this", "those", "through", "under",
    "was", "were", "what", "when", "where", "which", "while", "with", "would",
}


def _tokens(text: str) -> list[str]:
    return [
        token.lower()
        for token in _TOKEN_RE.findall(text)
        if token.lower() not in _STOP_WORDS
    ]


@dataclass(frozen=True)
class Page:
    number: int
    text: str


class PdfDocument:
    """A loaded PDF with simple search and extractive-summary tools."""

    def __init__(self, pages: list[Page], name: str = "document"):
        self.pages = [page for page in pages if page.text.strip()]
        self.name = name
        if not self.pages:
            raise ValueError("The PDF contains no extractable text.")

    @classmethod
    def from_path(cls, path: str | Path) -> "PdfDocument":
        pdf_path = Path(path)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        reader = PdfReader(str(pdf_path))
        pages = [
            Page(number=index + 1, text=page.extract_text() or "")
            for index, page in enumerate(reader.pages)
        ]
        return cls(pages, name=pdf_path.name)

    def search(self, query: str, limit: int = 5) -> list[dict[str, object]]:
        """Return the most relevant page excerpts, ranked by TF-IDF overlap."""
        query_terms = set(_tokens(query))
        if not query_terms:
            return []

        page_terms = [_tokens(page.text) for page in self.pages]
        document_frequency = Counter(
            term for terms in page_terms for term in set(terms)
        )
        scored: list[tuple[float, Page]] = []
        for page, terms in zip(self.pages, page_terms):
            counts = Counter(terms)
            score = sum(
                (1 + math.log(counts[term]))
                * (math.log(1 + len(self.pages) / (1 + document_frequency[term])))
                for term in query_terms
                if counts[term]
            )
            if score:
                scored.append((score, page))

        scored.sort(key=lambda result: result[0], reverse=True)
        return [
            {
                "page": page.number,
                "score": round(score, 4),
                "text": page.text[:1200],
            }
            for score, page in scored[: max(1, limit)]
        ]

    def summarize(self, sentence_limit: int = 8) -> list[dict[str, object]]:
        """Select representative sentences while preserving their page citations."""
        sentences: list[tuple[int, int, str, list[str]]] = []
        for page in self.pages:
            for sentence in re.split(r"(?<=[.!?])\s+", page.text.strip()):
                terms = _tokens(sentence)
                if len(terms) >= 5:
                    sentences.append((page.number, len(sentences), sentence, terms))
        if not sentences:
            return []

        frequencies = Counter(
            term for _, _, _, terms in sentences for term in set(terms)
        )
        max_frequency = max(frequencies.values())
        ranked = []
        for page_number, position, sentence, terms in sentences:
            score = sum(frequencies[term] for term in set(terms)) / (
                max_frequency * math.sqrt(len(terms))
            )
            ranked.append((score, position, page_number, sentence))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        selected = sorted(ranked[: max(1, sentence_limit)], key=lambda item: item[1])
        return [
            {"page": page_number, "text": sentence}
            for _, _, page_number, sentence in selected
        ]
