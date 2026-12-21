import json
from pathlib import Path

from scripts.scoring import passes_case


def reference_result(phrase):
    path = Path(__file__).parents[1] / "reports" / "reference-curl.json"
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    return next(row["result"] for row in cases if row["expected_phrase"] == phrase)


def test_matching_source_and_phrase_must_share_a_citation():
    result = reference_result("PEM")
    assert passes_case(result, "cacert.md", "PEM")
    result["citations"].append(reference_result("22")["citations"][0])
    assert not passes_case(result, "fail.md", "PEM")


def test_wrong_number_cannot_pass_as_a_substring():
    result = reference_result("22")
    for value in ("122", "220", "22.5", "0.22", "22,000", "[22]"):
        result["answer"] = f"Error code {value}."
        assert not passes_case(result, "fail.md", "22"), value


def test_numeric_evidence_in_citation_must_match_too():
    result = reference_result("22")
    for citation in result["citations"]:
        citation["snippet"] = citation["snippet"].replace("22", "122")
    assert not passes_case(result, "fail.md", "22")


def test_answer_formatting_and_abstention():
    result = reference_result("22")
    result["answer"] = "Error code 22."
    assert passes_case(result, "fail.md", "22")
    assert passes_case({"status": "insufficient_evidence"}, None, None)
    assert not passes_case(result, None, None)
