from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from plantpal.prompts.prompt_templates import (
    answer_prompt,
    decide_prompt,
    direct_prompt,
    relevance_prompt,
    revise_prompt,
    rewrite_prompt,
    support_prompt,
    useful_prompt,
)
from plantpal.utils.config import config

load_dotenv()

llm = ChatOpenAI(model=config["llm"]["model"], temperature=config["llm"]["temperature"])


class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ...,
        description="True if answering needs care facts about a specific plant from the care sheets",
    )


decide_chain = decide_prompt | llm.with_structured_output(RetrieveDecision)

direct_chain = direct_prompt | llm

answer_chain = answer_prompt | llm


class Relevance(BaseModel):
    is_relevant: bool = Field(
        ...,
        description="True only if this care sheet is about the plant the question asks about. False for a different plant, even if it covers the same topic",
    )


relevance_model = llm.with_structured_output(Relevance)
relevance_chain = relevance_prompt | relevance_model


class SupportCheck(BaseModel):
    issup: Literal["fully_supported", "partially_supported", "no_support"] = Field(
        ..., description="Whether every claim in the answer is stated in the care sheets"
    )
    evidence: list[str] = Field(
        default=[],
        description="Up to 3 short quotes copied word for word from the care sheets that support the answer",
    )
    unsupported: list[str] = Field(
        default=[], description="Each claim in the answer that the care sheets do not state"
    )


support_chain = support_prompt | llm.with_structured_output(SupportCheck)

revise_chain = revise_prompt | llm


class Usefulness(BaseModel):
    isuse: Literal["useful", "not_useful"] = Field(
        ...,
        description="useful if the answer gives specific facts for the question, or its main part. not_useful if it only says nothing is covered, answers a different question, or gives generic advice",
    )
    reason: str = Field(..., description="One short line explaining the judgement")


useful_chain = useful_prompt | llm.with_structured_output(Usefulness)


class SearchQuery(BaseModel):
    query: str = Field(
        ...,
        description="4-10 search keywords for the plant care sheets: the plant's name, any other common names, and the care topic. No full sentence, and no answer",
    )


rewrite_chain = rewrite_prompt | llm.with_structured_output(SearchQuery)
