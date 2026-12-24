import re

FEED_WORDS = re.compile(r"\b(feed|feeding|fed|fertili[sz](e|er|ing))\b", re.IGNORECASE)
FREQUENCY = re.compile(
    r"\b(daily|weekly|fortnightly|monthly|yearly|annually"
    r"|every\s+(\d+\s*(to|-|–)\s*)?\d+\s+(day|week|month)s?"
    r"|every\s+(other\s+|few\s+)?(day|week|month)s?"
    r"|(once|twice)\s+(a|per|every)\s+(day|week|month|year)"
    r"|\d+\s*((to|-|–)\s*\d+\s*)?times\s+(a|per)\s+(week|month|year))\b",
    re.IGNORECASE,
)

NOT_A_CLAIM = re.compile(
    r"\b(doesn't|does not|don't|do not|isn't|is not|aren't|are not)\s+(cover|say|specify|mention|state|include|list)\b"
    r"|\bnot\s+(covered|specified|mentioned|stated|listed|included)\b",
    re.IGNORECASE,
)

ANSWER_LABEL = re.compile(r"^\s*answer:\s*", re.IGNORECASE)


def real_claims(unsupported, answer=""):
    not_covered = [s.lower() for s in re.split(r"(?<=[.!?])\s+", answer) if NOT_A_CLAIM.search(s)]
    return [
        claim
        for claim in unsupported
        if not NOT_A_CLAIM.search(claim)
        and not any(claim.lower().strip(" .") in sentence for sentence in not_covered)
    ]


def invents_frequency(answer):
    sentences = re.split(r"(?<=[.!?])\s+", answer)
    return any(FEED_WORDS.search(s) and FREQUENCY.search(s) for s in sentences)


def format_docs(docs):
    blocks = []
    for doc in docs:
        block = f"[{doc.metadata['id']}]\n{doc.page_content}"
        blocks.append(block)
    return "\n\n---\n\n".join(blocks)


def quote_found(quote, context):
    quote = re.sub(r"\s+", " ", quote).lower().strip()
    context = re.sub(r"\s+", " ", context).lower().strip()
    if quote:
        return quote in context
    return False


def bullet_list(items):
    if not items:
        return "none"
    lines = ["- " + line for line in items]
    return "\n".join(lines)
