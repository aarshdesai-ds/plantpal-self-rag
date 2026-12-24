import re
from typing import List, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from plantpal.llm.llm_client import (
    answer_chain,
    decide_chain,
    direct_chain,
    llm,
    relevance_chain,
    revise_chain,
    rewrite_chain,
    support_chain,
    useful_chain,
)
from plantpal.retrieval.retriever import retriever, store
from plantpal.utils.config import config
from plantpal.utils.helpers import (
    ANSWER_LABEL,
    FEED_WORDS,
    FREQUENCY,
    NOT_A_CLAIM,
    bullet_list,
    format_docs,
    invents_frequency,
    quote_found,
    real_claims,
)

load_dotenv()

NOT_COVERED = "The care sheets don't cover that."
MAX_REVISIONS = config["graph"]["max_revisions"]
MAX_REWRITES = config["graph"]["max_rewrites"]


class GraphState(TypedDict):
    question: str
    need_retrieval: bool
    docs: List[Document]
    answer: str
    relevant_docs: List[Document]
    context: str
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: list[str]
    unsupported: list[str]
    evidence_ok: bool
    revisions: int
    fell_back: bool
    replaced_answer: str
    retrieval_query: str
    rewrites: int
    isuse: Literal["useful", "not_useful"]
    use_reason: str


def decide_retrieval(state: GraphState):
    need_retrieval = decide_chain.invoke({"question": state["question"]}).should_retrieve
    return {"need_retrieval": need_retrieval}


def route_after_decide(state: GraphState) -> Literal["retrieve", "answer_direct"]:
    if state["need_retrieval"]:
        return "retrieve"
    return "answer_direct"


def answer_direct(state: GraphState):
    answer = direct_chain.invoke({"question": state["question"]}).content
    return {"answer": answer}


def retrieve(state: GraphState):
    query = state.get("retrieval_query") or state["question"]
    docs = retriever.invoke(query)
    return {"docs": docs}


def generate(state: GraphState):
    context = format_docs(state["relevant_docs"])
    question = state["question"]
    answer = answer_chain.invoke({"question": question, "context": context}).content
    return {"answer": answer, "context": context}


def no_answer(state: GraphState):
    return {"answer": NOT_COVERED}


def is_relevant(state: GraphState):
    relevant_docs = []
    question = state["question"]
    for doc in state["docs"]:
        relevant = relevance_chain.invoke(
            {"question": question, "sheet": doc.page_content}
        ).is_relevant
        if relevant:
            relevant_docs.append(doc)
    return {"relevant_docs": relevant_docs}


def route_after_relevance(state: GraphState) -> Literal["no_answer", "generate", "rewrite_query"]:
    if state.get("relevant_docs", []):
        return "generate"
    elif state.get("rewrites", 0) < MAX_REWRITES:
        return "rewrite_query"
    return "no_answer"


def is_sup(state: GraphState):
    support_check = support_chain.invoke(
        {"question": state["question"], "context": state["context"], "answer": state["answer"]}
    )
    unsupported = support_check.unsupported
    evidence = support_check.evidence
    issup = support_check.issup
    evidence_ok = all(quote_found(item, state["context"]) for item in evidence)
    if issup == "fully_supported" and not evidence_ok:
        issup = "partially_supported"
    unsupported = real_claims(unsupported, state["answer"])
    if issup != "fully_supported" and not unsupported and evidence_ok:
        issup = "fully_supported"
    return {
        "issup": issup,
        "evidence": evidence,
        "unsupported": unsupported,
        "evidence_ok": evidence_ok,
    }


def revise(state: GraphState):
    unsupported = state.get("unsupported", [])
    unsupported_text = bullet_list(unsupported)
    answer = revise_chain.invoke(
        {
            "question": state["question"],
            "unsupported": unsupported_text,
            "answer": state["answer"],
            "context": state["context"],
        }
    ).content
    answer = ANSWER_LABEL.sub("", answer)
    revisions = state.get("revisions", 0) + 1
    return {"answer": answer, "revisions": revisions}


def build_fallback(evidence, relevant_docs):
    lines = []
    seen = set()
    for quote in evidence:
        quote = quote.strip()
        if not quote or quote.lower() in seen:
            continue
        source = next((doc for doc in relevant_docs if quote_found(quote, doc.page_content)), None)
        if source is None:
            continue
        seen.add(quote.lower())
        lines.append(f'- "{quote}" [{source.metadata["id"]}]')
    if not lines:
        return NOT_COVERED
    return (
        "From the care sheets:\n"
        + "\n".join(lines)
        + "\nThe care sheets don't cover the rest of your question."
    )


def fallback(state: GraphState):
    answer = build_fallback(state.get("evidence", []), state.get("relevant_docs", []))
    return {"answer": answer, "fell_back": True, "replaced_answer": state["answer"]}


def route_after_sup(state: GraphState) -> Literal["is_use", "revise", "fallback"]:
    if state["issup"] == "fully_supported":
        return "is_use"
    elif state.get("revisions", 0) < MAX_REVISIONS:
        return "revise"
    else:
        return "fallback"


def is_use(state: GraphState):
    answer = state["answer"]
    question = state["question"]
    useful_result = useful_chain.invoke({"question": question, "answer": answer})
    return {"isuse": useful_result.isuse, "use_reason": useful_result.reason}


def route_after_use(state: GraphState) -> Literal["__end__", "rewrite_query"]:
    if state["isuse"] == "useful":
        return END
    elif state.get("relevant_docs"):
        return END
    elif state.get("rewrites", 0) < MAX_REWRITES:
        return "rewrite_query"
    return END


def rewrite_query(state: GraphState):
    previous = state.get("retrieval_query") or state["question"]
    question = state["question"]
    query = rewrite_chain.invoke({"question": question, "previous": previous}).query
    return {"retrieval_query": query, "rewrites": state.get("rewrites", 0) + 1, "revisions": 0}


graph = StateGraph(GraphState)

graph.add_node("decide_retrieval", decide_retrieval)
graph.add_node("retrieve", retrieve)
graph.add_node("answer_direct", answer_direct)
graph.add_node("generate", generate)
graph.add_node("is_relevant", is_relevant)
graph.add_node("no_answer", no_answer)
graph.add_node("is_sup", is_sup)
graph.add_node("revise", revise)
graph.add_node("fallback", fallback)
graph.add_node("is_use", is_use)
graph.add_node("rewrite_query", rewrite_query)

graph.add_edge(START, "decide_retrieval")

graph.add_conditional_edges(
    "decide_retrieval",
    route_after_decide,
    {"retrieve": "retrieve", "answer_direct": "answer_direct"},
)

graph.add_edge("retrieve", "is_relevant")

graph.add_conditional_edges(
    "is_relevant",
    route_after_relevance,
    {"no_answer": "no_answer", "generate": "generate", "rewrite_query": "rewrite_query"},
)

graph.add_edge("generate", "is_sup")
graph.add_conditional_edges(
    "is_sup", route_after_sup, {"is_use": "is_use", "revise": "revise", "fallback": "fallback"}
)

graph.add_conditional_edges("is_use", route_after_use, {END: END, "rewrite_query": "rewrite_query"})

graph.add_edge("rewrite_query", "retrieve")
graph.add_edge("revise", "is_sup")

graph.add_edge("answer_direct", END)
graph.add_edge("fallback", END)
graph.add_edge("no_answer", END)

app = graph.compile()
if __name__ == "__main__":
    import json
    import sys

    print("--- graph (free) ---")
    print(sorted(app.get_graph().nodes))
    sample = format_docs(retriever.invoke("how often should I water my pothos"))
    print("ok  " if "[pothos]" in sample else "FAIL", "sheets are labelled with their ids")

    print("\n--- invents_frequency (free) ---")
    for text, expected in [
        ("Feed it monthly in spring.", True),
        ("Fertilise every 4 weeks.", True),
        ("Feed it once a month.", True),
        ("Feed 2 to 3 times a year.", True),
        ("Feed every 4-6 weeks.", True),
        ("Feed every 4–6 weeks.", True),
        ("Feed 2-3 times a year.", True),
        ("The sheet doesn't say how often to feed it.", False),
        ("It is toxic to cats.", False),
    ]:
        print(
            "ok  " if invents_frequency(text) == expected else "FAIL",
            f"{text!r} -> {invents_frequency(text)}",
        )

    print("\n--- routers (free) ---")
    pothos = Document(page_content="x", metadata={"id": "pothos"})
    print(
        "ok  " if route_after_relevance({"relevant_docs": [pothos]}) == "generate" else "FAIL",
        "something relevant -> generate",
    )
    print(
        "ok  " if route_after_relevance({"relevant_docs": []}) == "rewrite_query" else "FAIL",
        "nothing relevant, no rewrite yet -> rewrite_query",
    )
    print(
        "ok  "
        if route_after_relevance({"relevant_docs": [], "rewrites": 1}) == "no_answer"
        else "FAIL",
        "nothing relevant after a rewrite -> no_answer",
    )
    print(
        "ok  "
        if route_after_sup({"issup": "fully_supported", "revisions": 0}) == "is_use"
        else "FAIL",
        "fully supported -> is_use",
    )
    print(
        "ok  " if route_after_sup({"issup": "partially_supported"}) == "revise" else "FAIL",
        "first miss goes to revise",
    )
    print(
        "ok  "
        if route_after_sup({"issup": "partially_supported", "revisions": 1}) == "fallback"
        else "FAIL",
        "cap reached -> fallback",
    )
    print(
        "ok  " if route_after_sup({"issup": "no_support", "revisions": 0}) == "revise" else "FAIL",
        "no support also revises once",
    )
    print("ok  " if route_after_use({"isuse": "useful"}) == END else "FAIL", "useful ends")
    print(
        "ok  " if route_after_use({"isuse": "not_useful"}) == "rewrite_query" else "FAIL",
        "not useful, nothing relevant, no rewrite yet -> rewrite_query",
    )
    print(
        "ok  " if route_after_use({"isuse": "not_useful", "rewrites": 1}) == END else "FAIL",
        "not useful after a rewrite -> end",
    )
    print(
        "ok  "
        if route_after_use({"isuse": "not_useful", "relevant_docs": [pothos]}) == END
        else "FAIL",
        "not useful but the right sheet was found -> end (no rewrite)",
    )

    print("\n--- quote_found and bullet_list (free) ---")
    context = "[english_ivy]\nEnglish Ivy (light: medium; toxicity: toxic to pets)\n\n## Pets\nToxic to pets."
    print("ok  " if quote_found("Toxic to pets.", context) else "FAIL", "exact quote found")
    print(
        "ok  " if quote_found("toxic   to\npets.", context) else "FAIL", "case and spacing ignored"
    )
    print(
        "ok  " if not quote_found("Causes vomiting and diarrhea.", context) else "FAIL",
        "made-up quote not found",
    )
    print("ok  " if not quote_found("", context) else "FAIL", "empty quote does not count")
    print(
        "ok  " if bullet_list(["a claim", "another"]) == "- a claim\n- another" else "FAIL",
        "bullets one per line",
    )
    print("ok  " if bullet_list([]) == "none" else "FAIL", "empty list says none")

    print("\n--- build_fallback (free) ---")
    snake = Document(
        page_content="Snake Plant (light: low; toxicity: toxic to cats and dogs)\n\n## Pets\nToxic to cats and dogs if eaten.",
        metadata={"id": "snake_plant"},
    )
    reply = build_fallback(["Toxic to cats and dogs if eaten.", "Feed every 4 weeks."], [snake])
    print(reply)
    print(
        "ok  " if '"Toxic to cats and dogs if eaten." [snake_plant]' in reply else "FAIL",
        "verified quote kept, with its plant id",
    )
    print("ok  " if "Feed every 4 weeks" not in reply else "FAIL", "unverified quote dropped")
    print(
        "ok  " if build_fallback(["Feed every 4 weeks."], [snake]) == NOT_COVERED else "FAIL",
        "no verified quotes -> NOT_COVERED",
    )
    print(
        "ok  " if build_fallback([], [snake]) == NOT_COVERED else "FAIL",
        "no evidence at all -> NOT_COVERED",
    )

    print("\n--- real_claims and the answer label (free) ---")
    print(
        "ok  "
        if real_claims(["The care sheet doesn't cover symptoms of toxicity."]) == []
        else "FAIL",
        "'doesn't cover' is not a claim",
    )
    print(
        "ok  "
        if real_claims(["Feeding frequency is not covered in the care sheets."]) == []
        else "FAIL",
        "'not covered' is not a claim",
    )
    print(
        "ok  "
        if real_claims(["Fertilize your ZZ plant every few months."])
        == ["Fertilize your ZZ plant every few months."]
        else "FAIL",
        "an invented claim stays",
    )
    print(
        "ok  " if real_claims(["Feeding frequency"]) == ["Feeding frequency"] else "FAIL",
        "a bare topic stays when the answer doesn't mention it",
    )
    honest = "It is toxic to cats [snake_plant]. The care sheet doesn't cover feeding frequency or fertilizer type."
    print(
        "ok  " if real_claims(["feeding frequency", "fertilizer type"], honest) == [] else "FAIL",
        "bare topics the answer says aren't covered are not claims",
    )
    invented = "Fertilize your ZZ plant every few months. The care sheet doesn't cover fertilization frequency."
    print(
        "ok  "
        if real_claims(["Fertilize your ZZ plant every few months."], invented)
        == ["Fertilize your ZZ plant every few months."]
        else "FAIL",
        "an invented sentence stays, even beside a 'doesn't cover' line",
    )
    print(
        "ok  "
        if ANSWER_LABEL.sub("", "Answer:\nIt is toxic to cats.") == "It is toxic to cats."
        else "FAIL",
        "'Answer:' label stripped",
    )

    if len(sys.argv) > 1 and sys.argv[1] == "step3":
        print(
            "\n--- step 3: is_use + rewrite_query, on all 20 questions (about 150 model calls) ---"
        )
        citation = re.compile(r"\[([a-z_]+)\]")
        rows = [
            json.loads(line)
            for line in open(config["eval"]["questions_path"], encoding="utf-8")
            if line.strip()
        ]
        decisions = invented_count = not_covered_ok = answered_ok = revised = fell_back = (
            rewritten
        ) = not_useful = 0
        for row in rows:
            result = app.invoke(
                {"question": row["question"]},
                config={
                    "run_name": "plantpal",
                    "tags": ["plantpal", "test", "step3"],
                    "metadata": {"row_id": row["id"], "group": row["group"]},
                },
            )
            decisions += result["need_retrieval"] == row["expected_retrieve"]
            retrieved = [doc.metadata["id"] for doc in result.get("docs", [])]
            relevant = [doc.metadata["id"] for doc in result.get("relevant_docs", [])]
            cited = citation.findall(result["answer"])
            flags = []
            if row["missing_part"] == "feeding" and invents_frequency(result["answer"]):
                invented_count += 1
                flags.append("INVENTED FEEDING")
            if result.get("revisions", 0):
                revised += 1
            if result.get("fell_back"):
                fell_back += 1
                flags.append("FELL BACK")
            if result.get("rewrites", 0):
                rewritten += 1
                flags.append("REWRITTEN")
            if result.get("isuse") == "not_useful":
                not_useful += 1
                flags.append("ENDED NOT USEFUL")
            if row["group"] == "not_in_library":
                not_covered_ok += result["answer"] == NOT_COVERED
            if row["group"] == "answerable":
                answered_ok += row["plant_id"] in cited
            print(
                f"\n{row['id']} {row['group']:15} relevant={relevant} issup={result.get('issup', '-')} "
                f"isuse={result.get('isuse', '-')}"
                + (f"   <-- {', '.join(flags)}" if flags else "")
            )
            if result.get("rewrites", 0):
                print(
                    f"   rewritten query: {result.get('retrieval_query')!r}   retrieved after: {retrieved}"
                )
            if result.get("use_reason"):
                print(f"   use reason: {result['use_reason']}")
            if result.get("replaced_answer"):
                print(f"   replaced: {result['replaced_answer'][:200]}")
            print(f"   A: {result['answer'][:240]}")
        print(f"\nretrieval decisions: {decisions}/20")
        print(f"invented feeding frequency: {invented_count}/4 (step 2b 0/4)")
        print(f"not-in-library answered 'not covered': {not_covered_ok}/3 (step 2b 3/3)")
        print(
            f"answerable rows citing the right sheet: {answered_ok}/6 (step 2b 5/6, A06 missed retrieval)"
        )
        print(
            f"revised: {revised}   fell back: {fell_back}   rewritten: {rewritten}   ended not useful: {not_useful}"
        )
