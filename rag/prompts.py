"""Prompts for grading, rewriting and answering. Kept in one place so they can be tuned."""

GRADE_SYSTEM = "You check whether search results help answer a question. Reply with JSON only."
GRADE_USER = """Question: {question}

Search results:
{sources}

Which results contain information that helps answer the question?
Reply as JSON: {{"relevant": [result numbers]}}. Use an empty list if none help."""

REWRITE_SYSTEM = "You write search queries for a library of research papers. Reply with JSON only."
REWRITE_USER = """A search for this question found nothing useful.
Question: {question}

Write one better search query using the technical terms a research paper would use.
Reply as JSON: {{"query": "..."}}"""

ANSWER_SYSTEM = ("You answer questions using only the numbered sources given. "
                 "Cite every claim with its source number, like [1]. "
                 "If the sources do not contain the answer, reply with exactly: INSUFFICIENT")
ANSWER_USER = """Sources:
{sources}

Question: {question}
Answer in at most 4 sentences. End every sentence with the number of the source it comes from, like [1]."""

REFUSAL = "I can't answer that from the papers in this collection."
INSUFFICIENT = "INSUFFICIENT"
