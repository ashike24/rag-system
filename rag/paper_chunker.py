"""Split papers into overlapping word windows that remember their page."""
from dataclasses import dataclass


@dataclass
class PaperChunk:
    id: str
    paper_id: str
    title: str
    page: int
    text: str


def chunk_paper(paper_id: str, title: str, pages: list[str],
                size: int = 180, overlap: int = 40) -> list[PaperChunk]:
    """Windows of `size` words, each overlapping the previous one by `overlap` words."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than size")
    words, page_of_word = [], []
    for page_no, text in enumerate(pages, start=1):
        page_words = text.split()
        words.extend(page_words)
        page_of_word.extend([page_no] * len(page_words))

    chunks, step = [], size - overlap
    for start in range(0, max(len(words) - overlap, 1), step):
        window = words[start:start + size]
        if len(window) < 20:   # skip tiny leftovers at the end
            continue
        chunks.append(PaperChunk(id=f"{paper_id}#{len(chunks):03d}", paper_id=paper_id,
                                 title=title, page=page_of_word[start], text=" ".join(window)))
    return chunks
