"""Golden-set loading and relevance resolution.

Case types (`expect`):
  present   — question must retrieve the named doc/section (hit/MRR/recall)
  absent    — the named doc must NOT lead the top-2 ranking (distractor guard → FPR)
  no_answer — nothing in the corpus answers it (evaluated only by the LLM judge's
              abstention check; excluded from retrieval aggregates)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ..chunking import Chunk

DEFAULT_GOLDEN = Path(__file__).parent / "data" / "golden_qa.yaml"

_EXPECT_VALUES = ("present", "absent", "no_answer")


@dataclass
class GoldenCase:
    question: str
    doc: str
    section: str = ""
    expect: str = "present"

    def __post_init__(self) -> None:
        if self.expect not in _EXPECT_VALUES:
            raise ValueError(f"invalid expect={self.expect!r}; expected one of {_EXPECT_VALUES}")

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
    return [
        GoldenCase(
            question=c["question"],
            doc=c.get("doc", ""),
            section=c.get("section", ""),
            expect=c.get("expect", "present"),
        )
        for c in raw["cases"]
    ]
