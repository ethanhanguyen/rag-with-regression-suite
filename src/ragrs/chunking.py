"""Structural, heading-aware chunking.

Contracts and legal documents have hierarchy (articles, sections, numbered clauses).
Chunk boundaries follow the document's own structure; heading-line content is kept in
the chunk body (it carries the operative sentence); each chunk id encodes its breadcrumb
so golden sets and citations stay stable across runs.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

_MD_HEADING = re.compile(r"^(?P<hash>#{1,6})\s+(?P<title>.+)$")
_ARTICLE = re.compile(r"^(?P<title>ARTICLE\s+[IVXLC0-9]+\b.*)$", re.IGNORECASE)
_SECTION = re.compile(r"^(?P<num>SECTION\s+[0-9.]+)\s+(?P<rest>.+)$", re.IGNORECASE)
_EXHIBIT = re.compile(r"^(?P<title>EXHIBIT\s+[A-Z0-9]+\b.*)$", re.IGNORECASE)
_NUMBERED = re.compile(r"^(?P<num>[0-9]{1,2}\.)\s+(?P<rest>.+)$")

_WINDOW = 900       # fallback window size (chars)
_OVERLAP = 150      # fallback overlap (chars)


@dataclass
class Chunk:
    """A retrievable unit of one document."""

    id: str
    doc_id: str
    text: str
    heading_path: list[str] = field(default_factory=list)
    index: int = 0

    @property
    def breadcrumb(self) -> str:
        return " > ".join(self.heading_path) if self.heading_path else "(preamble)"


def _slug(text: str) -> str:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())[:4]
    return "--".join(words) if words else "part"


def _corpus_id(doc_id: str, text: str) -> str:
    """Stable document fingerprint — feeds cache invalidation and chunk ids."""
    digest = hashlib.sha256(f"{doc_id}\n{text}".encode()).hexdigest()[:12]
    return f"{doc_id}-{digest}"


def _title_from_sentence(rest: str) -> tuple[str, str]:
    """Split 'Title sentence. Body...' into (title, body)."""
    m = re.match(r"^(?P<title>[^.!?]+[.!?])\s+(?P<body>.*)$", rest, re.DOTALL)
    if m:
        return m.group("title").strip(), m.group("body").strip()
    return rest.strip(), ""


def chunk_document(doc_id: str, text: str) -> list[Chunk]:
    """Split one document into heading-aligned chunks (sliding-window fallback).

    Deterministic: same text always produces the same chunk ids.
    """
    fp = _corpus_id(doc_id, text)
    lines = text.splitlines()
    sections: list[tuple[list[str], list[str]]] = []  # (heading_path, body_lines)
    md_path: list[str] = []
    current_article: str | None = None

    for line in lines:
        stripped = line.strip()

        md = _MD_HEADING.match(stripped)
        art = _ARTICLE.match(stripped)
        sec = _SECTION.match(stripped)
        exh = _EXHIBIT.match(stripped)
        num = _NUMBERED.match(stripped)

        if md:
            level = len(md.group("hash"))
            md_path = md_path[: max(level - 1, 0)] + [md.group("title").strip()]
            sections.append((list(md_path), []))
        elif art:
            current_article = art.group("title").strip()
            sections.append(([current_article], []))
        elif exh:
            current_article = None
            sections.append(([exh.group("title").strip()], []))
        elif sec:
            rest = sec.group("rest")
            title_sentence, body = _title_from_sentence(rest)
            title = f"{sec.group('num')} {title_sentence}"
            path = ([current_article] if current_article else []) + [title]
            sections.append((path, [body] if body else []))
        elif num:
            rest = num.group("rest")
            title_sentence, body = _title_from_sentence(rest)
            title = f"{num.group('num')} {title_sentence}"
            md_path = []  # flat numbered doc: each top-level clause resets
            sections.append(([title], [body] if body else []))
        else:
            if not sections:
                sections.append(([], []))
            sections[-1][1].append(line)

    chunks: list[Chunk] = []
    for i, (hpath, body) in enumerate(sections):
        body_text = "\n".join(body).strip()
        if not body_text and hpath:
            body_text = " ".join(hpath)
        cid = f"{fp}#{'--'.join(_slug(h) for h in hpath) or 'preamble'}--{i:03d}"
        chunks.append(Chunk(id=cid, doc_id=doc_id, text=body_text, heading_path=list(hpath), index=i))

    # No structure at all -> sliding window so retrieval still has grain.
    if len(chunks) <= 1 and len(text) > _WINDOW * 1.5:
        chunks = []
        step = _WINDOW - _OVERLAP
        for i, start in enumerate(range(0, max(len(text) - _OVERLAP, 1), step)):
            cid = f"{fp}#win--{i:03d}"
            chunks.append(Chunk(id=cid, doc_id=doc_id, text=text[start : start + _WINDOW], index=i))
    return chunks


def chunk_corpus(documents: dict[str, str]) -> tuple[list[Chunk], str]:
    """Chunk a whole corpus; returns (chunks, corpus_fingerprint)."""
    chunks: list[Chunk] = []
    for doc_id in sorted(documents):
        chunks.extend(chunk_document(doc_id, documents[doc_id]))
    digest = hashlib.sha256(
        "\x00".join(f"{c.doc_id}:{len(c.text)}" for c in chunks).encode()
    ).hexdigest()[:12]
    return chunks, digest
