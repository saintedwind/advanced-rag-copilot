"""Shared scoring for extractive, local and HTTP evaluation runs."""

import re


def passes_case(result, source, phrase):
    """Require the answer and an excerpt from the expected source to match."""
    if source is None:
        return result["status"] == "insufficient_evidence"
    if result["status"] != "evidence_found" or not phrase:
        return False

    # Keep numeric expectations distinct from longer values and citation IDs.
    pattern = re.escape(phrase)
    if phrase[0].isdigit():
        pattern = r"(?<!\w)(?<!\d[.,])(?<!\[)" + pattern
    if phrase[-1].isdigit():
        pattern += r"(?!\w|[.,]\d)"
    match = re.compile(pattern, re.IGNORECASE).search
    return bool(match(result["answer"])) and any(
        citation["source"] == source and match(citation["snippet"])
        for citation in result["citations"]
    )
