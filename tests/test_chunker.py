from rag.chunker import chunk_markdown

SAMPLE = """# Title

## Billing
You can pay monthly.

Refunds take 5 days.

## Security
Turn on two-factor login.
"""


def test_one_chunk_per_paragraph():
    chunks = chunk_markdown(SAMPLE)
    assert len(chunks) == 3


def test_chunks_keep_their_section():
    chunks = chunk_markdown(SAMPLE)
    assert chunks[1].section == "Billing"
    assert chunks[2].text.startswith("Security:")


def test_long_paragraph_is_split():
    long_text = "## A\n" + ". ".join(["This is a sentence"] * 80)
    chunks = chunk_markdown(long_text, max_chars=200)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 + len("A: ") for c in chunks)
