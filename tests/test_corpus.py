import pytest

from rag.arxiv import parse_feed
from rag.paper_chunker import chunk_paper
from rag.pdf_text import clean, strip_references

FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2101.00001v2</id>
    <title>Physics-Informed
      Neural Networks</title>
    <published>2021-01-01T00:00:00Z</published>
    <author><name>A. Author</name></author>
    <author><name>B. Author</name></author>
  </entry>
</feed>"""


def test_parse_feed():
    papers = parse_feed(FEED)
    assert papers == [{"id": "2101.00001v2", "title": "Physics-Informed Neural Networks",
                       "published": "2021-01-01", "authors": ["A. Author", "B. Author"]}]


def test_clean_rejoins_hyphenated_words():
    assert clean("physics-in-\nformed   neural\nnets") == "physics-informed neural nets"


def test_strip_references_cuts_at_heading_in_back_half():
    pages = ["intro", "method", "results", "conclusion\nReferences\n[1] Someone", "[2] More refs"]
    assert strip_references(pages) == ["intro", "method", "results", "conclusion"]


def test_strip_references_ignores_early_heading():
    pages = ["References\nin the intro", "body", "body", "body", "body"]
    assert strip_references(pages) == pages


def test_chunks_overlap_and_track_pages():
    pages = [" ".join(f"a{i}" for i in range(100)), " ".join(f"b{i}" for i in range(100))]
    chunks = chunk_paper("2101.00001", "T", pages, size=80, overlap=20)
    assert chunks[0].id == "2101.00001#000"
    assert chunks[0].text.split()[-20:] == chunks[1].text.split()[:20]
    assert chunks[0].page == 1 and chunks[-1].page == 2


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_paper("x", "T", ["a b c"], size=10, overlap=10)
