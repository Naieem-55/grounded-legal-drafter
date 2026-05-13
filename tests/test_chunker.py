from src.ingestion.chunker import chunk_blocks
from src.processing.schema import PageBlock, SourceType


def test_chunker_preserves_char_spans():
    text = (
        "This is sentence one with several words about contracts. "
        "Here is sentence two describing the parties and the dispute. "
        "A third sentence mentions $4,500,000 and damages. "
        "The fourth talks about the deposition on May 22, 2024."
    )
    blocks = [PageBlock(page=1, text=text, source_type=SourceType.digital)]
    chunks = chunk_blocks("doc1", blocks, target_tokens=10, overlap_tokens=4)
    assert chunks, "chunker should produce at least one chunk"
    for c in chunks:
        s, e = c.char_span
        assert 0 <= s < e <= len(text)
        assert c.text == text[s:e]
        assert c.doc_id == "doc1"
        assert c.page == 1


def test_chunker_handles_empty():
    assert chunk_blocks("doc1", []) == []


def test_chunker_section_hint():
    text = "The parties agree as follows. Plaintiff is Jessica."
    blocks = [PageBlock(page=1, text=text, source_type=SourceType.digital)]
    chunks = chunk_blocks("doc1", blocks)
    assert any(c.section_hint for c in chunks)
