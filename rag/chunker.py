"""Split a markdown knowledge base into small, self-contained chunks."""
from dataclasses import dataclass


@dataclass
class Chunk:
    id: str
    section: str
    text: str


def chunk_markdown(markdown: str, max_chars: int = 600) -> list[Chunk]:
    """One chunk per paragraph, prefixed with its '## ' section heading.

    Long paragraphs are split on sentence boundaries so no chunk exceeds max_chars.
    """
    chunks: list[Chunk] = []
    section = "General"
    for block in markdown.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if block.startswith("# ") and not block.startswith("## "):
            continue  # document title
        if block.startswith("## "):
            first_line, _, rest = block.partition("\n")
            section = first_line[3:].strip()
            block = rest.strip()
            if not block:
                continue
        for piece in _split_long(block, max_chars):
            chunks.append(Chunk(id=f"c{len(chunks):03d}", section=section,
                                text=f"{section}: {piece}"))
    return chunks


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    pieces, current = [], ""
    for sentence in text.replace("\n", " ").split(". "):
        candidate = f"{current}. {sentence}" if current else sentence
        if len(candidate) > max_chars and current:
            pieces.append(current.strip())
            current = sentence
        else:
            current = candidate
    if current:
        pieces.append(current.strip())
    return pieces
