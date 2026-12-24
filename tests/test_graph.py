"""Offline tests for the routers and the fallback answer. No model calls."""

from langchain_core.documents import Document
from langgraph.graph import END

from plantpal.graph.self_rag_graph import (
    MAX_REVISIONS,
    MAX_REWRITES,
    NOT_COVERED,
    build_fallback,
    route_after_decide,
    route_after_relevance,
    route_after_sup,
    route_after_use,
)

POTHOS = Document(page_content="x", metadata={"id": "pothos"})
SNAKE = Document(
    page_content="Snake Plant (light: low; toxicity: toxic to cats and dogs)\n\n## Pets\nToxic to cats and dogs if eaten.",
    metadata={"id": "snake_plant"},
)


def test_limits_from_config():
    assert MAX_REVISIONS == 1
    assert MAX_REWRITES == 1


def test_route_after_decide():
    assert route_after_decide({"need_retrieval": True}) == "retrieve"
    assert route_after_decide({"need_retrieval": False}) == "answer_direct"


def test_route_after_relevance():
    assert route_after_relevance({"relevant_docs": [POTHOS]}) == "generate"
    assert route_after_relevance({"relevant_docs": []}) == "rewrite_query"
    assert route_after_relevance({}) == "rewrite_query"
    assert route_after_relevance({"relevant_docs": [], "rewrites": 1}) == "no_answer"


def test_route_after_sup():
    assert route_after_sup({"issup": "fully_supported", "revisions": 0}) == "is_use"
    assert route_after_sup({"issup": "partially_supported"}) == "revise"
    assert route_after_sup({"issup": "no_support", "revisions": 0}) == "revise"
    assert route_after_sup({"issup": "partially_supported", "revisions": 1}) == "fallback"


def test_route_after_use():
    assert route_after_use({"isuse": "useful"}) == END
    assert route_after_use({"isuse": "not_useful"}) == "rewrite_query"
    assert route_after_use({"isuse": "not_useful", "rewrites": 1}) == END
    # The right sheet was found, so a rewrite would not help.
    assert route_after_use({"isuse": "not_useful", "relevant_docs": [POTHOS]}) == END


def test_build_fallback_keeps_only_verified_quotes_with_their_plant_id():
    reply = build_fallback(["Toxic to cats and dogs if eaten.", "Feed every 4 weeks."], [SNAKE])
    assert reply == (
        "From the care sheets:\n"
        '- "Toxic to cats and dogs if eaten." [snake_plant]\n'
        "The care sheets don't cover the rest of your question."
    )


def test_build_fallback_drops_duplicates_and_blank_quotes():
    reply = build_fallback(
        ["Toxic to cats and dogs if eaten.", "toxic to cats and dogs if eaten.", "  "], [SNAKE]
    )
    assert reply.count("[snake_plant]") == 1


def test_build_fallback_without_verified_quotes():
    assert build_fallback(["Feed every 4 weeks."], [SNAKE]) == NOT_COVERED
    assert build_fallback([], [SNAKE]) == NOT_COVERED
    assert NOT_COVERED == "The care sheets don't cover that."
