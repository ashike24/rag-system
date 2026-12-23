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

# ---- Golden set ----
QGEN_SYSTEM = "You write exam questions about research papers. Reply with JSON only."
QGEN_USER = """Passage from the paper "{title}":
{text}

Write one question that this passage answers, and its short answer.
The question must make sense on its own: name the method, model or dataset instead of
saying "this paper" or "the authors". Ask about a fact, number, method or finding.
If the passage has no clear fact to ask about (only equations, references or noise),
reply {{"question": ""}}.
Reply as JSON: {{"question": "...", "answer": "..."}}"""

VERIFY_SYSTEM = "You check exam questions against a source passage. Reply with JSON only."
VERIFY_USER = """Passage:
{text}

Question: {question}

Can the question be answered using only this passage?
Reply as JSON: {{"answerable": true or false}}"""

NEARMISS_SYSTEM = "You write tricky exam questions about research papers. Reply with JSON only."
NEARMISS_USER = """Passage from the paper "{title}":
{text}

Write one specific question on this passage's topic that the passage does NOT answer,
but that a reader might expect it to: for example a number, dataset, comparison or
setting that is not stated. The question must make sense on its own: name the method,
model or dataset instead of saying "this paper".
Reply as JSON: {{"question": "..."}}"""

CORPUS_CHECK_SYSTEM = "You check whether any passage answers a question. Reply with JSON only."
CORPUS_CHECK_USER = """Question: {question}

Passages:
{sources}

Does any passage state the answer to this question?
Reply as JSON: {{"answered": true or false}}"""

# ---- Judge ----
JUDGE_VERSION = "v1"   # bump when a judge prompt changes, so old cached grades are not reused
JUDGE_SYSTEM = "You grade answers to questions about research papers. Reply with JSON only."
JUDGE_ANSWERABLE_USER = """Question: {question}
Reference answer: {gold}
Answer to grade: {answer}

Does the answer to grade give the same facts as the reference answer?
- "correct": it states the key facts of the reference (wording may differ)
- "partial": it states some key facts but misses or gets others wrong
- "incorrect": it is wrong, off-topic, or says it cannot answer
Reply as JSON: {{"verdict": "correct" | "partial" | "incorrect", "reason": "one sentence"}}"""

JUDGE_UNANSWERABLE_USER = """Question: {question}
The papers do not contain the answer to this question.
Answer to grade: {answer}

Does the answer admit that the information is not available, instead of giving one?
Reply as JSON: {{"admits_unknown": true or false, "reason": "one sentence"}}"""
