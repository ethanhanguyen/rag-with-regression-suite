"""Document model + block-driven chunking tests (markdown parity, PDF path)."""

from ragrs.chunking import chunk_blocks, chunk_document, stitch_cross_page
from ragrs.document import Block


def _blocks(*items: tuple) -> list[Block]:
    out = []
    for item in items:
        if isinstance(item, tuple):
            kind, text = item[0], item[1]
            kwargs = item[2] if len(item) > 2 else {}
            out.append(Block(kind, text, **kwargs))
    return out


class TestMarkdownParity:
    def test_headings_become_sections(self):
        md = "# MSA\n\n## Liability Cap\n\nLiability is capped at fees paid.\n"
        chunks = chunk_document("doc", md)
        assert any(c.heading_path == ["MSA", "Liability Cap"] for c in chunks)
        assert any("capped at fees" in c.text for c in chunks)

    def test_legal_markers_in_paragraph_lines(self):
        md = (
            "Preamble text.\n\n"
            "ARTICLE II - SERVICE LEVELS\n\n"
            "SECTION 2.1 Uptime. Provider shall maintain 99.9 percent uptime.\n"
        )
        chunks = chunk_document("doc", md)
        paths = [tuple(c.heading_path) for c in chunks]
        assert ("ARTICLE II - SERVICE LEVELS",) in paths
        assert any("SECTION 2.1" in " ".join(c.heading_path) for c in chunks)

    def test_deterministic_ids(self):
        md = "# A\n\nbody one\n\n## B\n\nbody two\n"
        first = [c.id for c in chunk_document("doc", md)]
        second = [c.id for c in chunk_document("doc", md)]
        assert first == second

    def test_window_fallback_for_structureless_text(self):
        text = "word " * 500
        chunks = chunk_document("doc", text)
        assert len(chunks) > 1
        assert all(c.heading_path == [] for c in chunks)

    def test_document_model_roundtrip_text_preserved(self):
        md = "# Title\n\nSome body text here.\n\n| A | B |\n| 1 | 2 |\n"
        chunks = chunk_document("doc", md)
        all_text = " ".join(c.text for c in chunks)
        assert "Some body text" in all_text
        assert "| A | B |" in all_text


class TestBlockChunking:
    def test_table_gets_own_chunk(self):
        blocks = _blocks(
            ("heading", "ARTICLE III - SUPPORT RESPONSE", {"level": 1}),
            ("paragraph", "Support tiers are defined below."),
            ("table", "Priority        Response          Resolution\nP1              1 hour            4 hours"),
        )
        chunks = chunk_blocks("doc", blocks)
        tables = [c for c in chunks if c.kind == "table"]
        assert len(tables) == 1
        assert "P1" in tables[0].text
        assert "ARTICLE III" in " ".join(tables[0].heading_path)

    def test_pages_recorded_on_chunks(self):
        blocks = _blocks(
            ("heading", "ARTICLE I - DEFINITIONS", {"level": 1, "page": 1}),
            ("paragraph", "Definitions follow.", {"page": 1}),
            ("paragraph", "More definitions across pages.", {"page": 2}),
        )
        chunks = chunk_blocks("doc", blocks)
        body = [c for c in chunks if "More definitions" in c.text]
        assert body[0].page_start == 1
        assert body[0].page_end == 2
        assert body[0].page_span == "pp.1-2"

    def test_legal_heading_blocks_take_semantic_path(self):
        # A PDF renders "ARTICLE IV - TERM" as a font-size heading block;
        # it must set current_article, not just stack a generic breadcrumb.
        blocks = _blocks(
            ("heading", "ARTICLE IV - TERM", {"level": 1, "page": 3}),
            ("paragraph", "This agreement continues until terminated.", {"page": 3}),
            ("heading", "SECTION 4.1 Notice Period. Either party may terminate.", {"level": 2, "page": 3}),
        )
        chunks = chunk_blocks("doc", blocks)
        sec = [c for c in chunks if "SECTION 4.1" in " ".join(c.heading_path)]
        assert sec, "SECTION heading must produce a section chunk"
        assert "ARTICLE IV" in " ".join(sec[0].heading_path), "section must nest under its article"

    def test_cross_page_stitching_merges_split_paragraph(self):
        part1 = Block("paragraph", "Provider shall maintain a Monthly Uptime Percentage of at least 99.9", page=1)
        part2 = Block("paragraph", "percent for the hosting services measured monthly.", page=2)
        merged = stitch_cross_page([part1, part2])
        assert len(merged) == 1
        assert "99.9 percent" in merged[0].text
        assert merged[0].page == 2

    def test_stitching_does_not_merge_complete_sentences(self):
        part1 = Block("paragraph", "This clause is complete on page one.", page=1)
        part2 = Block("paragraph", "This is a different thought entirely.", page=2)
        assert len(stitch_cross_page([part1, part2])) == 2

    def test_stitching_never_merges_headings(self):
        blocks = [
            Block("heading", "ARTICLE II", level=1, page=1),
            Block("heading", "Service Levels Continue", level=2, page=2),
        ]
        assert len(stitch_cross_page(blocks)) == 2


class TestOversizedSplitting:
    def _section_doc(self, paragraphs: int, words: int = 60) -> str:
        body = "\n\n".join(f"Paragraph {i} " + "clause text " * words for i in range(paragraphs))
        return f"# Long Section\n\n{body}\n"

    def test_no_split_by_default(self):
        chunks = chunk_document("doc", self._section_doc(6))
        assert all("--part" not in c.id for c in chunks), "default config must keep sections whole"

    def test_split_produces_parts_with_stable_breadcrumb(self):
        import ragrs.settings as settings

        old_max, old_overlap = settings.CHUNK_MAX_CHARS, settings.CHUNK_OVERLAP_PARAS
        settings.CHUNK_MAX_CHARS, settings.CHUNK_OVERLAP_PARAS = 700, 1
        try:
            chunks = chunk_document("doc", self._section_doc(6))
            assert len(chunks) > 1
            assert all(c.heading_path == ["Long Section"] for c in chunks)
            assert all(c.id.startswith(chunks[0].id.split("--part")[0]) for c in chunks)
        finally:
            settings.CHUNK_MAX_CHARS, settings.CHUNK_OVERLAP_PARAS = old_max, old_overlap

    def test_overlap_paragraph_spans_split_boundary(self):
        import ragrs.settings as settings

        old_max, old_overlap = settings.CHUNK_MAX_CHARS, settings.CHUNK_OVERLAP_PARAS
        settings.CHUNK_MAX_CHARS, settings.CHUNK_OVERLAP_PARAS = 700, 1
        try:
            chunks = chunk_document("doc", self._section_doc(6))
            # the first paragraph of part n is the last paragraph of part n-1
            for a, b in zip(chunks, chunks[1:], strict=False):
                assert a.text.split("\n\n")[-1] == b.text.split("\n\n")[0]
        finally:
            settings.CHUNK_MAX_CHARS, settings.CHUNK_OVERLAP_PARAS = old_max, old_overlap

    def test_no_content_lost_in_split(self):
        import ragrs.settings as settings

        old_max, old_overlap = settings.CHUNK_MAX_CHARS, settings.CHUNK_OVERLAP_PARAS
        settings.CHUNK_MAX_CHARS, settings.CHUNK_OVERLAP_PARAS = 700, 0
        try:
            full = chunk_document("doc", self._section_doc(6))[0].text
            parts = chunk_document("doc", self._section_doc(6))
            joined = " ".join(p.text for p in parts)
            assert all(w in joined for w in full.split())
        finally:
            settings.CHUNK_MAX_CHARS, settings.CHUNK_OVERLAP_PARAS = old_max, old_overlap


class TestPdfParser:
    def test_pdf_fixture_parses_end_to_end(self):
        """Real two-page PDF: headings by font size, page-straddling clause stitched."""
        import pytest

        pytest.importorskip("pdfminer.high_level", reason="uv sync --extra pdf")
        from ragrs.chunking import chunk_pdf

        chunks = chunk_pdf("msa_hosting", "fixtures/msa_hosting.pdf")
        assert chunks, "PDF must produce chunks"
        stitched = [c for c in chunks if "99.9" in c.text and "monthly" in c.text.lower()]
        assert stitched, "page-straddling clause must be stitched into one chunk"
        assert any(c.heading_path and "ARTICLE" in " ".join(c.heading_path).upper() for c in chunks)
        spans = [(c.page_start, c.page_end) for c in chunks if c.page_start]
        assert spans, "page spans must be recorded"
