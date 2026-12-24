"""Offline tests for the answer checks in helpers.py. No model calls."""

import pytest
from langchain_core.documents import Document

from plantpal.utils.helpers import (
    ANSWER_LABEL,
    bullet_list,
    format_docs,
    invents_frequency,
    quote_found,
    real_claims,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Feed it monthly in spring.", True),
        ("Fertilise every 4 weeks.", True),
        ("Feed it once a month.", True),
        ("Feed 2 to 3 times a year.", True),
        ("Feed every 4-6 weeks.", True),
        ("Feed every 4\u20136 weeks.", True),  # en dash
        ("Feed 2-3 times a year.", True),
        ("The sheet doesn't say how often to feed it.", False),
        ("It is toxic to cats.", False),
    ],
)
def test_invents_frequency(text, expected):
    assert invents_frequency(text) is expected


CONTEXT = (
    "[english_ivy]\nEnglish Ivy (light: medium; toxicity: toxic to pets)\n\n## Pets\nToxic to pets."
)


def test_quote_found_exact():
    assert quote_found("Toxic to pets.", CONTEXT)


def test_quote_found_ignores_case_and_spacing():
    assert quote_found("toxic   to\npets.", CONTEXT)


@pytest.mark.parametrize("quote", ["Causes vomiting and diarrhea.", "", "   "])
def test_quote_found_rejects_made_up_and_empty_quotes(quote):
    assert not quote_found(quote, CONTEXT)


def test_bullet_list():
    assert bullet_list(["a claim", "another"]) == "- a claim\n- another"
    assert bullet_list([]) == "none"


def test_format_docs_labels_each_sheet_with_its_id():
    docs = [
        Document(page_content="Water when dry.", metadata={"id": "pothos"}),
        Document(page_content="Toxic to cats.", metadata={"id": "peace_lily"}),
    ]
    assert format_docs(docs) == "[pothos]\nWater when dry.\n\n---\n\n[peace_lily]\nToxic to cats."


@pytest.mark.parametrize(
    "claim",
    [
        "The care sheet doesn't cover symptoms of toxicity.",
        "Feeding frequency is not covered in the care sheets.",
    ],
)
def test_real_claims_drops_not_covered_statements(claim):
    assert real_claims([claim]) == []


def test_real_claims_keeps_an_invented_claim():
    claim = "Fertilize your ZZ plant every few months."
    assert real_claims([claim]) == [claim]


def test_real_claims_keeps_a_bare_topic_the_answer_does_not_mention():
    assert real_claims(["Feeding frequency"]) == ["Feeding frequency"]


def test_real_claims_drops_topics_the_answer_says_are_not_covered():
    honest = "It is toxic to cats [snake_plant]. The care sheet doesn't cover feeding frequency or fertilizer type."
    assert real_claims(["feeding frequency", "fertilizer type"], honest) == []


def test_real_claims_keeps_an_invented_sentence_beside_a_not_covered_line():
    claim = "Fertilize your ZZ plant every few months."
    answer = claim + " The care sheet doesn't cover fertilization frequency."
    assert real_claims([claim], answer) == [claim]


@pytest.mark.parametrize(
    "text", ["Answer:\nIt is toxic to cats.", "  answer: It is toxic to cats."]
)
def test_answer_label_is_stripped(text):
    assert ANSWER_LABEL.sub("", text) == "It is toxic to cats."
