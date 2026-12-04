"""Structural, heading-aware chunking over the abstract document model.

Contracts and legal documents have hierarchy (articles, sections, numbered clauses).
Chunk boundaries follow the document's own structure; heading-line content is kept in
the chunk body (it carries the operative sentence); each chunk id encodes its breadcrumb
so golden sets and citations stay stable across runs.

The chunker consumes ``Block`` lists (see ``document.py``) — markdown and PDF both
compile into the same model, so chunk behavior is source-independent. Legal markers
(ARTICLE / SECTION / EXHIBIT / numbered clauses) are recognized semantically whether
the source rendered them as headings (PDF font size) or plain lines (markdown).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import settings
from .document import Block, blocks_to_text, parse_markdown, parse_pdf

_ARTICLE = re.compile(r"^(?P<title>ARTICLE\s+[IVXLC0-9]+\b.*)$", re.IGNORECASE)
_SECTION = re.compile(r"^(?P<num>SECTION\s+[0-9.]+)\s+(?P<rest>.+)$", re.IGNORECASE)
_EXHIBIT = re.compile(r"^(?P<title>EXHIBIT\s+[A-Z0-9]+\b.*)$", re.IGNORECASE)
_NUMBERED = re.compile(r"^(?P<num>[0-9]{1,2}\.)\s+(?P<rest>.+)$")



@dataclass
class Chunk:
    """A retrievable unit of one document."""

    id: str
    doc_id: str
    text: str
    heading_path: list[str] = field(default_factory=list)
    index: int = 0
    page_start: int | None = None
    page_end: int | None = None
    kind: str = "text"  # "text" | "table"

    @property
    def breadcrumb(self) -> str:
        return " > ".join(self.heading_path) if self.heading_path else "(preamble)"

    @property
    def page_span(self) -> str | None:
        if self.page_start is None:
            return None
        return f"p.{self.page_start}" if self.page_start == self.page_end else f"pp.{self.page_start}-{self.page_end}"


def _slug(text: str) -> str:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())[: settings.SLUG_MAX_WORDS]
    return "--".join(words) if words else "part"


def _corpus_id(doc_id: str, text: str) -> str:
    """Stable document fingerprint — feeds cache invalidation and chunk ids."""
    digest = hashlib.sha256(f"{doc_id}\n{text}".encode()).hexdigest()[: settings.FINGERPRINT_HEX_CHARS]
    return f"{doc_id}-{digest}"


def _title_from_sentence(rest: str) -> tuple[str, str]:
    """Split 'Title sentence. Body...' into (title, body)."""
    m = re.match(r"^(?P<title>[^.!?]+[.!?])\s+(?P<body>.*)$", rest, re.DOTALL)
    if m:
        return m.group("title").strip(), m.group("body").strip()
    return rest.strip(), ""


def stitch_cross_page(blocks: list[Block]) -> list[Block]:
    """Merge a paragraph that a page break cut in half.

    PDF extraction splits text at page boundaries mid-sentence. If a paragraph
    does not end with terminal punctuation and the next block is a paragraph
    on a later page starting lowercase, they are one paragraph. Only applies
    to PDF blocks (markdown paragraphs are already whole); headings never merge.
    """
    out: list[Block] = []
    for b in blocks:
        prev = out[-1] if out else None
        if (
            prev is not None
            and prev.kind == "paragraph"
            and b.kind == "paragraph"
            and prev.page is not None
            and b.page is not None
            and b.page > prev.page
            and not prev.text.endswith((".", "!", "?", ":", ";", "…"))
            and (b.text[:1].islower() or b.text[:1] in "(“\"")
        ):
            prev.text = f"{prev.text} {b.text}"
            prev.meta["stitched_pages"] = [prev.page, b.page]
            prev.page = b.page if b.page > prev.page else prev.page
            continue
        out.append(b)
    return out


def chunk_blocks(doc_id: str, blocks: list[Block]) -> list[Chunk]:
    """Split one document's blocks into heading-aligned chunks.

    Deterministic: same blocks always produce the same chunk ids.
    """
    text = blocks_to_text(blocks)
    fp = _corpus_id(doc_id, text)
    sections: list[_Section] = []
    md_path: list[str] = []
    current_article: str | None = None

    def new_section(hpath: list[str], first_body: list[str], *, kind: str = "text",
                    page: int | None = None) -> None:
        sections.append(_Section(hpath=hpath, body=list(first_body), kind=kind,
                                 page_start=page, page_end=page))

    def legal_heading(stripped: str) -> tuple[str, re.Match] | None:
        art = _ARTICLE.match(stripped)
        if art:
            return ("art", art)
        exh = _EXHIBIT.match(stripped)
        if exh:
            return ("exh", exh)
        sec = _SECTION.match(stripped)
        if sec:
            return ("sec", sec)
        num = _NUMBERED.match(stripped)
        if num:
            return ("num", num)
        return None

    for block in blocks:
        if block.is_heading():
            stripped = block.text.strip()
            legal = legal_heading(stripped) if stripped else None
            if legal is not None:
                tag, m = legal
                if tag == "art":
                    article_title = m.group("title").strip()
                    current_article = article_title
                    new_section([article_title], [], page=block.page)
                elif tag == "exh":
                    current_article = None
                    new_section([m.group("title").strip()], [], page=block.page)
                elif tag == "sec":
                    rest = m.group("rest")
                    title_sentence, body = _title_from_sentence(rest)
                    title = f"{m.group('num')} {title_sentence}"
                    path = ([current_article] if current_article else []) + [title]
                    new_section(path, [body] if body else [], page=block.page)
                else:  # numbered clause
                    rest = m.group("rest")
                    title_sentence, body = _title_from_sentence(rest)
                    title = f"{m.group('num')} {title_sentence}"
                    md_path = []  # flat numbered doc: each top-level clause resets
                    new_section([title], [body] if body else [], page=block.page)
            else:
                md_path = md_path[: max(block.level - 1, 0)] + [block.text.strip()]
                new_section(list(md_path), [], page=block.page)
            continue

        if block.kind == "table":
            path = list(md_path)
            if current_article and (not path or current_article not in path):
                path = [current_article]
            new_section(path + ["(table)"], [block.text], kind="table", page=block.page)
            continue

        # paragraph: feed its lines through the legal-marker state machine so
        # markdown-embedded legal headings behave exactly as before.
        for line in block.text.splitlines():
            stripped_line = line.strip()
            legal = legal_heading(stripped_line) if stripped_line else None
            if legal is not None:
                tag, m = legal
                if tag == "art":
                    article_title = m.group("title").strip()
                    current_article = article_title
                    new_section([article_title], [], page=block.page)
                elif tag == "exh":
                    current_article = None
                    new_section([m.group("title").strip()], [], page=block.page)
                elif tag == "sec":
                    rest = m.group("rest")
                    title_sentence, body = _title_from_sentence(rest)
                    title = f"{m.group('num')} {title_sentence}"
                    path = ([current_article] if current_article else []) + [title]
                    new_section(path, [body] if body else [], page=block.page)
                else:
                    rest = m.group("rest")
                    title_sentence, body = _title_from_sentence(rest)
                    title = f"{m.group('num')} {title_sentence}"
                    md_path = []
                    new_section([title], [body] if body else [], page=block.page)
            else:
                if not sections:
                    new_section([], [], page=block.page)
                sections[-1].body.append(line)
                if block.page is not None:
                    if sections[-1].page_start is None:
                        sections[-1].page_start = block.page
                    sections[-1].page_end = block.page

    chunks: list[Chunk] = []
    for i, s in enumerate(sections):
        body_text = "\n".join(s.body).strip()
        if not body_text and s.hpath:
            body_text = " ".join(s.hpath)
        cid = f"{fp}#{'--'.join(_slug(h) for h in s.hpath) or 'preamble'}--{i:03d}"
        chunks.append(
            Chunk(
                id=cid,
                doc_id=doc_id,
                text=body_text,
                heading_path=list(s.hpath),
                index=i,
                page_start=s.page_start,
                page_end=s.page_end,
                kind=s.kind,
            )
        )

    # Oversized sections -> split at paragraph boundaries (breadcrumb preserved,
    # ids stay deterministic). CHUNK_MAX_CHARS=0 keeps sections whole (the
    # default: the shipped baseline was measured with unsplit sections).
    if settings.CHUNK_MAX_CHARS > 0:
        chunks = _split_oversized(chunks, fp)

    # No structure at all -> sliding window so retrieval still has grain.
    if len(chunks) <= 1 and len(text) > settings.CHUNK_WINDOW * 1.5:
        chunks = []
        step = settings.CHUNK_WINDOW - settings.CHUNK_OVERLAP
        for i, start in enumerate(range(0, max(len(text) - settings.CHUNK_OVERLAP, 1), step)):
            cid = f"{fp}#win--{i:03d}"
            chunks.append(Chunk(id=cid, doc_id=doc_id, text=text[start : start + settings.CHUNK_WINDOW], index=i))
    return chunks


@dataclass
class _Section:
    hpath: list[str]
    body: list[str]
    kind: str = "text"
    page_start: int | None = None
    page_end: int | None = None


def _split_oversized(chunks: list[Chunk], fp: str) -> list[Chunk]:
    """Split chunks longer than CHUNK_MAX_CHARS at paragraph boundaries.

    Each part keeps the parent's heading path; ids gain a ``--part{nn}`` suffix
    so golden sets that match on breadcrumb still resolve. CHUNK_OVERLAP_PARAS
    paragraphs from the previous part are prepended to the next so a fact that
    straddles a split is retrievable from both sides — same reason sliding
    windows overlap, but paragraph-aligned so splits never cut mid-sentence.
    """
    out: list[Chunk] = []
    for chunk in chunks:
        if len(chunk.text) <= settings.CHUNK_MAX_CHARS:
            out.append(chunk)
            continue
        # paragraph units: double newline if present, else single lines
        units = [p for p in chunk.text.split("\n\n") if p.strip()] if "\n\n" in chunk.text else [
            ln for ln in chunk.text.split("\n") if ln.strip()
        ]
        if len(units) < 2:
            out.append(chunk)
            continue
        parts: list[list[str]] = []
        current: list[str] = []
        size = 0
        for para in units:
            if current and size + len(para) > settings.CHUNK_MAX_CHARS:
                parts.append(current)
                overlap = list(parts[-1][-settings.CHUNK_OVERLAP_PARAS :]) if settings.CHUNK_OVERLAP_PARAS else []
                current = overlap
                size = sum(len(p) for p in current)
            current.append(para)
            size += len(para)
        if current:
            parts.append(current)
        if len(parts) <= 1:
            out.append(chunk)
            continue
        for n, part in enumerate(parts):
            out.append(
                Chunk(
                    id=f"{chunk.id}--part{n:02d}",
                    doc_id=chunk.doc_id,
                    text="\n\n".join(part).strip(),
                    heading_path=list(chunk.heading_path),
                    index=chunk.index,
                    page_start=chunk.page_start if n == 0 else None,
                    page_end=chunk.page_end if n == len(parts) - 1 else None,
                    kind=chunk.kind,
                )
            )
    return out


def chunk_document(doc_id: str, text: str) -> list[Chunk]:
    """Split one plain-text (markdown) document into chunks."""
    return chunk_blocks(doc_id, parse_markdown(text))


def chunk_pdf(doc_id: str, path: str | Path) -> list[Chunk]:
    """Split one PDF into structural chunks (needs the [pdf] extra)."""
    blocks = stitch_cross_page(parse_pdf(path))
    return chunk_blocks(doc_id, blocks)


def ingest_path(path: str | Path, doc_id: str | None = None) -> tuple[str, list[Chunk]]:
    """Load any supported file (.md/.txt/.pdf) → (doc_id, chunks)."""
    path = Path(path)
    doc_id = doc_id or path.stem
    if path.suffix.lower() == ".pdf":
        return doc_id, chunk_pdf(doc_id, path)
    return doc_id, chunk_document(doc_id, path.read_text())


def chunk_corpus(documents: dict[str, str]) -> tuple[list[Chunk], str]:
    """Chunk a whole corpus; returns (chunks, corpus_fingerprint)."""
    chunks: list[Chunk] = []
    for doc_id in sorted(documents):
        chunks.extend(chunk_document(doc_id, documents[doc_id]))
    digest = hashlib.sha256(
        "\x00".join(f"{c.doc_id}:{len(c.text)}" for c in chunks).encode()
    ).hexdigest()[:12]
    return chunks, digest
