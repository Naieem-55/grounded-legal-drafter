from src.edits.capture import diff_section


def test_diff_detects_replace_and_delete_and_insert():
    orig = [
        {"text": "Plaintiff claims that defendant breached.",
         "evidence": [{"chunk_id": "c1"}]},
        {"text": "Damages are approximately $4,500,000.",
         "evidence": [{"chunk_id": "c2"}]},
        {"text": "The defendant possibly concealed liabilities.",
         "evidence": [{"chunk_id": "c3"}]},
    ]
    edited = [
        {"text": "Plaintiff alleges that defendant breached.",
         "evidence": [{"chunk_id": "c1"}]},
        {"text": "Damages are approximately $4,500,000.",
         "evidence": [{"chunk_id": "c2"}]},
        {"text": "See Schedule 2 for disclosed liabilities.",
         "evidence": [{"chunk_id": "c4"}]},
    ]
    rows = diff_section("allegations", orig, edited)
    types = [r.op_type for r in rows]
    assert "replace" in types
    assert "delete" in types or "insert" in types


def test_diff_citation_change_only():
    orig = [{"text": "Same sentence.", "evidence": [{"chunk_id": "c1"}]}]
    edited = [{"text": "Same sentence.", "evidence": [{"chunk_id": "c2"}]}]
    rows = diff_section("parties", orig, edited)
    assert any(r.op_type == "citation_change" for r in rows)
