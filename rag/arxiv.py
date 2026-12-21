"""Search arXiv and download paper PDFs (polite: one request every 3 seconds)."""
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

try:  # use the operating system's certificate store (fixes SSL errors on Windows)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

API_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
USER_AGENT = "rag-system/2.0 (research project; github.com/ashike24/rag-system)"
DELAY_SECONDS = 3.0


def _get(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def parse_feed(xml_bytes: bytes) -> list[dict]:
    """Turn an arXiv Atom feed into a list of paper records."""
    feed = ET.fromstring(xml_bytes)
    papers = []
    for entry in feed.findall(f"{ATOM}entry"):
        arxiv_id = entry.find(f"{ATOM}id").text.rsplit("/abs/", 1)[-1]
        papers.append({
            "id": arxiv_id,
            "title": " ".join(entry.find(f"{ATOM}title").text.split()),
            "published": entry.find(f"{ATOM}published").text[:10],
            "authors": [a.find(f"{ATOM}name").text for a in entry.findall(f"{ATOM}author")],
        })
    return papers


def search(query: str, max_results: int = 25) -> list[dict]:
    params = urllib.parse.urlencode({"search_query": query, "start": 0,
                                     "max_results": max_results, "sortBy": "relevance"})
    papers = parse_feed(_get(f"{API_URL}?{params}"))
    time.sleep(DELAY_SECONDS)
    return papers


def download_pdf(arxiv_id: str, folder: Path) -> Path:
    """Download one paper's PDF unless it is already on disk."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{arxiv_id.replace('/', '_')}.pdf"
    if path.exists() and path.stat().st_size > 0:
        return path
    path.write_bytes(_get(f"https://arxiv.org/pdf/{arxiv_id}", timeout=120))
    time.sleep(DELAY_SECONDS)
    return path
