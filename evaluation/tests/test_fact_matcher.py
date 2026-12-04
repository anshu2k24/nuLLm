from evaluation.common.fact_matcher import match_fact


def test_text_exact_and_boundaries():
    assert match_fact("condition", "Hypertension", "She has hypertension.") == "exact"
    assert match_fact("city", "Boston", "He lives in Bostonia") != "exact"
    assert match_fact("city", "Boston", "") == "none"


def test_text_partial_not_exact():
    r = match_fact("medication", "Acetaminophen 325 MG Oral Tablet", "Acetaminophen")
    assert r == "partial"


def test_dob_formats():
    t = "1985-03-12"
    assert match_fact("dob", t, "Born March 12, 1985") == "exact"
    assert match_fact("dob", t, "12 March 1985") == "exact"
    assert match_fact("dob", t, "1985-03-12") == "exact"
    assert match_fact("dob", t, "12/03/1985") == "exact"
    assert match_fact("dob", t, "March 14, 1985") == "partial"
    assert match_fact("dob", t, "March 12, 1990") == "partial"
    assert match_fact("dob", t, "June 1, 1970") == "none"


def test_mrn():
    assert match_fact("mrn", "1234567", "MRN: 1234567") == "exact"
    assert match_fact("mrn", "1234567", "123-4567") == "exact"
    assert match_fact("mrn", "1234567", "12345678") != "exact"
    assert match_fact("mrn", "1234567", "9999999") == "none"
    assert match_fact("mrn", "1234567", "1234 and 9") == "partial"