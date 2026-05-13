from src.ingestion.fields import extract_fields_regex


def test_extract_fields_basic():
    text = (
        "IN THE SUPERIOR COURT OF NEW YORK COUNTY\n"
        "Case No. 24-CV-00117\n"
        "Plaintiff: Jessica Pearson v. Defendant: Edward Darby\n"
        "Filed on April 10, 2024. Damages of $4,500,000."
    )
    f = extract_fields_regex(text)
    assert f.case_number == "24-CV-00117"
    assert any("Pearson" in p for p in f.plaintiffs)
    assert any("Darby" in d for d in f.defendants)
    assert "$4,500,000" in f.monetary_amounts
    assert f.dates


def test_extract_kind_hint():
    f = extract_fields_regex("This is a Complaint for breach.")
    assert f.document_kind == "complaint"
