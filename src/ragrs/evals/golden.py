"""Golden-set loading and relevance resolution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ..chunking import Chunk

DEFAULT_GOLDEN = Path(__file__).parent / "data" / "golden_qa.yaml"


@dataclass
class GoldenCase:
    question: str
    doc: str
    section: str

    def relevant_ids(self, chunks: list[Chunk]) -> set[str]:
        """Resolve to chunk ids: chunk belongs to the doc and its breadcrumb
        contains the expected section title (case-insensitive)."""
        out = set()
        for c in chunks:
            if c.doc_id != self.doc:
                continue
            if self.section.lower() in " ".join(c.heading_path).lower():
                out.add(c.id)
        return out


def load_golden(path: Path | str | None = None) -> list[GoldenCase]:
    path = Path(path or DEFAULT_GOLDEN)
    raw = yaml.safe_load(path.read_text())
    return [GoldenCase(question=c["question"], doc=c["doc"], section=c["section"]) for c in raw["cases"]]
