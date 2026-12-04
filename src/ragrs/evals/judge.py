"""LLM-as-judge: faithfulness scoring of generated answers against cited context.

Uses the same configured LLM as generation (self-judging caveat: a model grading
its own output is biased toward agreement — noted in the README). Scores are
conservative: an unparseable judge reply counts as 0 and is logged, never silent.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

JUDGE_SYSTEM = (
    "You grade answer faithfulness. Given a question, an answer, and cited passages, "
    "output a single integer from 0 to 10: 10 means every claim in the answer is directly "
    "supported by the cited passages; 0 means the answer contradicts them or states things "
    "they do not support. Output only the integer."
)

_JUDGE_USER = """Question: {question}

ANSWER:
{answer}

CITED PASSAGES:
{context}

Faithfulness score (0-10):"""


def judge_faithfulness(llm, question: str, answer: str, context: str) -> float:
    """Score one answer 0.0-1.0; unparseable replies score 0.0 with a logged warning."""
    raw = llm.complete(JUDGE_SYSTEM, _JUDGE_USER.format(question=question, answer=answer, context=context))
    match = re.search(r"\b(10|[0-9])\b", raw)
    if not match:
        logger.warning("judge returned unparseable score %r for question %r", raw[:80], question)
        return 0.0
    return int(match.group(1)) / 10.0
