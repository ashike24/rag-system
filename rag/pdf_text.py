"""Extract clean text from paper PDFs, page by page, without the reference list."""
import re
from pathlib import Path

REFERENCE_HEADINGS = {"references", "bibliography", "reference"}


def clean(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)   # re-join words hyphenated across lines
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def strip_references(pages: list[str]) -> list[str]:
    """Drop everything from the 'References' heading on, if it is in the back half."""
    start = len(pages) * 2 // 5
    for page_no in range(start, len(pages)):
        lines = pages[page_no].split("\n")
        for line_no, line in enumerate(lines):
            if line.strip().lower().rstrip(":") in REFERENCE_HEADINGS:
                kept = "\n".join(lines[:line_no])
                return pages[:page_no] + ([kept] if kept.strip() else [])
    return pages


def extract_pages(pdf_path: Path) -> list[str]:
    from pypdf import PdfReader
    reader = PdfReader(str(pdf_path))
    raw = [page.extract_text() or "" for page in reader.pages]
    return [clean(page) for page in strip_references(raw)]
