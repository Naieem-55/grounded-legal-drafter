from src.drafting.guardrails import check_support


def test_support_high_overlap():
    sent = "The integration payment is $4,500,000."
    ev = (
        "Section 1. Integration Payment. Darby shall pay to Pearson the sum "
        "of $4,500,000 on the Closing Date."
    )
    supported, score, reason = check_support(sent, ev, use_llm=False)
    assert supported
    assert score > 0.5


def test_support_numeric_mismatch():
    sent = "The integration payment is $9,000,000."
    ev = "Darby shall pay to Pearson the sum of $4,500,000."
    supported, score, reason = check_support(sent, ev, use_llm=False)
    assert not supported
    assert reason == "numeric_mismatch"


def test_support_low_overlap():
    sent = "Defendant traveled to Mars in March 2024."
    ev = "Darby shall pay $4,500,000 to Pearson at closing."
    supported, score, reason = check_support(sent, ev, use_llm=False)
    assert not supported
