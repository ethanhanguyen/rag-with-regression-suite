"""Abstract document model — the single input to structural chunking.

Both markdown and PDF compile into the same block list, so the chunker never
knows where the text came from. A block is the smallest layout unit that
survives extraction: a heading (with depth), a paragraph, or a table.

Design rule: parsers are allowed to be imperfect (PDF extraction always is),
but they must be *deterministic* and they must record what they were unsure
about in ``Block.meta`` — the chunker and the eval logs surface it, nothing
fails silently.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_MD_HEADING = re.compile(r"^(?P<hash>#{1,6})\s+(?P<title>.+)$")
_MD_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_MD_TABLE_DIV = re.compile(r"^\s*\|[\s:|-]+\|\s*$")


@dataclass
class Block:
    """One layout unit of a document."""

    kind: str  # "heading" | "paragraph" | "table"
    text: str
    level: int = 0  # heading depth (1-6); 0 for non-headings
    page: int | None = None  # 1-based page number (PDF); None for markdown
    meta: dict = field(default_factory=dict)

    def is_heading(self) -> bool:
        return self.kind == "heading"


def parse_markdown(text: str) -> list[Block]:
    """Markdown → blocks. Headings become heading blocks; table runs become
    one table block; everything else groups into paragraphs."""
    blocks: list[Block] = []
    para: list[str] = []
    table: list[str] = []

    def flush_para() -> None:
        if para:
            blocks.append(Block("paragraph", "\n".join(para).strip()))
            para.clear()

    def flush_table() -> None:
        if table:
            blocks.append(Block("table", "\n".join(table).strip()))
            table.clear()

    for line in text.splitlines():
        stripped = line.strip()
        md = _MD_HEADING.match(stripped)
        if md:
            flush_para()
            flush_table()
            blocks.append(Block("heading", md.group("title").strip(), level=len(md.group("hash"))))
            continue
        if _MD_TABLE_ROW.match(stripped):
            flush_para()
            if not table and _MD_TABLE_DIV.match(stripped):
                continue  # separator row — record only real rows
            table.append(stripped)
            continue
        flush_table()
        if not stripped:
            flush_para()
            continue
        para.append(line)
    flush_para()
    flush_table()
    return blocks


def parse_pdf(path: str | Path, max_pages: int = 200) -> list[Block]:
    """PDF → blocks via pdfminer.six (MIT, pure python).

    Heading detection is font-size based: pdfminer reports each text line with
    its font size; the modal body size is the baseline, and lines rendering
    significantly larger become headings (depth from size ranking). Table
    detection is a line-shape heuristic (aligned column gaps), recorded in
    ``meta['table_like']`` — honest about being a heuristic, unlike real table
    extraction which this parser deliberately does not attempt.

    Deterministic: same file always yields the same blocks.
    """
    try:
        from pdfminer.high_level import extract_pages
        from pdfminer.layout import LTChar, LTFigure, LTTextContainer
    except ImportError as exc:  # pragma: no cover - exercised only without [pdf] extra
        raise ImportError(
            "PDF support needs the [pdf] extra: uv sync --extra pdf (installs pdfminer.six)"
        ) from exc

    path = Path(path)
    blocks: list[Block] = []

    # First pass: collect (page, y, size, text) lines to find the body-size mode.
    lines: list[tuple[int, float, float, str]] = []
    for page_no, page_layout in enumerate(extract_pages(str(path), maxpages=max_pages), start=1):
        for element in page_layout:
            if isinstance(element, LTFigure):
                continue  # figures hold logos/watermarks, not content
            if not isinstance(element, LTTextContainer):
                continue
            for line in element:
                text = line.get_text().strip()
                if not text:
                    continue
                sizes = [c.size for c in line if isinstance(c, LTChar)]
                size = max(sizes) if sizes else 0.0
                lines.append((page_no, line.y1, size, text))
    if not lines:
        return blocks

    # Modal font size below the 90th percentile = body text baseline.
    sizes = sorted(s for _, _, s, _ in lines)
    p90 = sizes[int(len(sizes) * 0.9)]
    body_size = _modal([s for s in sizes if s <= p90]) or p90
    heading_sizes = sorted({s for s in sizes if s > body_size * 1.15}, reverse=True)
    size_to_level = {s: i + 1 for i, s in enumerate(heading_sizes[:6])}

    # Second pass: emit blocks in reading order (page desc, top-down).
    ordered = sorted(lines, key=lambda t: (t[0], -t[1]))
    for page_no, _, size, text in ordered:
        if size in size_to_level:
            blocks.append(Block("heading", text, level=size_to_level[size], page=page_no))
        elif _pdf_table_like(text):
            blocks.append(Block("table", text, page=page_no, meta={"table_like": True}))
        else:
            # collapse justified-text spacing artifacts ("SECTION  2.1" → "SECTION 2.1")
            blocks.append(
                Block("paragraph", re.sub(r"\s{2,}", " ", text).strip(), page=page_no, meta={"size": round(size, 1)})
            )
    return _coalesce_tables(blocks)


def _modal(values: list[float]) -> float | None:
    if not values:
        return None
    counts: dict[float, int] = {}
    for v in values:
        counts[round(v, 1)] = counts.get(round(v, 1), 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _pdf_table_like(text: str) -> bool:
    """A line with 2+ wide (3+ space) column gaps smells like a table row.

    3+ spaces, not 2: justified body text often extracts with double spaces,
    but real table rows separate columns by much more.
    """
    return len(re.findall(r"\S\s{3,}\S", text)) >= 2


def _coalesce_tables(blocks: list[Block]) -> list[Block]:
    """Merge runs of adjacent table-like lines into one table block."""
    out: list[Block] = []
    for b in blocks:
        prev = out[-1] if out else None
        if (
            b.kind == "table"
            and prev is not None
            and prev.kind == "table"
            and prev.page is not None
            and b.page is not None
            and b.page - prev.page <= 1
        ):
            prev.text = f"{prev.text}\n{b.text}"
            prev.page = b.page
            continue
        out.append(b)
    return out


def blocks_to_text(blocks: list[Block]) -> str:
    """Render blocks back to plain text (used for fingerprints and fallbacks)."""
    parts: list[str] = []
    for b in blocks:
        if b.is_heading():
            parts.append("#" * b.level + " " + b.text)
        elif b.kind == "table":
            parts.append(b.text)
        else:
            parts.append(b.text)
    return "\n\n".join(parts)
