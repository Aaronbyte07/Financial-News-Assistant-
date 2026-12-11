"""Turn pasted text, a URL or an uploaded file into a ``SourceDocument``:
clean text split into numbered sentences (S1, S2, ...) that every extracted
item must cite."""

from __future__ import annotations

import io
import ipaddress
import re
import socket
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlparse

MAX_CHARS = 30_000  # roughly 7-8k tokens; keeps cost and latency bounded
MAX_DOWNLOAD_BYTES = 3_000_000
MAX_UPLOAD_BYTES = 5_000_000
MIN_CHARS = 80
URL_TIMEOUT = 10
SUPPORTED_FILES = (".txt", ".md", ".html", ".htm", ".pdf", ".docx")

_ABBREV = ("Mr", "Mrs", "Ms", "Dr", "Inc", "Corp", "Ltd", "Co", "St", "No", "vs", "U.S", "U.K", "Jan", "Feb",
           "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Oct", "Nov", "Dec", "approx", "e.g", "i.e")
_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9$£€])")


class IngestError(ValueError):
    """User-facing ingestion problem; the message is safe to display."""


@dataclass(frozen=True)
class SourceDocument:
    text: str
    sentences: tuple[str, ...]
    title: str | None
    source_type: str  # "text" | "url" | "file"
    reference: str
    retrieved_at: str
    truncated: bool

    @property
    def sentence_map(self) -> dict[str, str]:
        return {f"S{i}": s for i, s in enumerate(self.sentences, start=1)}

    def numbered(self) -> str:
        return "\n".join(f"[{sid}] {s}" for sid, s in self.sentence_map.items())


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalise(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    return "\n\n".join(p for p in paras if p)


def split_sentences(text: str) -> list[str]:
    """Regex sentence splitter with a guard for common abbreviations.
    Good enough for news prose; not a full NLP tokenizer."""
    out: list[str] = []
    for para in text.split("\n\n"):
        para = para.replace("\n", " ").strip()
        if not para:
            continue
        pieces = _SPLIT.split(para)
        buf = ""
        for piece in pieces:
            buf = f"{buf} {piece}".strip() if buf else piece
            last_word = buf.rstrip(".!?\"')]").split(" ")[-1] if buf else ""
            if last_word in _ABBREV or re.fullmatch(r"[A-Z]", last_word or "x"):
                continue
            out.append(buf)
            buf = ""
        if buf:
            out.append(buf)
    return out


def build_document(raw: str, source_type: str, reference: str, title: str | None = None) -> SourceDocument:
    text = normalise(raw or "")
    if len(text) < MIN_CHARS:
        raise IngestError(f"The article is too short to analyse (under {MIN_CHARS} characters).")
    truncated = len(text) > MAX_CHARS
    if truncated:
        cut = text[:MAX_CHARS]
        text = cut[: cut.rfind(" ")] if " " in cut else cut
    sentences = split_sentences(text)
    if not title:
        first = sentences[0] if sentences else ""
        title = first if len(first) <= 160 else None
    return SourceDocument(text, tuple(sentences), title, source_type, reference, _now(), truncated)


def from_text(text: str) -> SourceDocument:
    if not text or not text.strip():
        raise IngestError("Paste an article first.")
    return build_document(text, "text", "pasted text")


# ------------------------------------------------------------------ URL
def _check_url(url: str) -> str:
    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise IngestError("Enter a full http(s) URL, e.g. https://example.com/article.")
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror as exc:
        raise IngestError(f"Could not resolve host '{parsed.hostname}'.") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise IngestError("URLs pointing to private or local network addresses are not allowed.")
    return url


def html_to_text(html: str) -> tuple[str | None, str]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "figure"]):
        tag.decompose()
    title = None
    if soup.find("h1"):
        title = soup.find("h1").get_text(" ", strip=True)
    elif soup.title:
        title = soup.title.get_text(" ", strip=True)
    root = soup.find("article") or soup.find("main") or soup.body or soup
    paras = [p.get_text(" ", strip=True) for p in root.find_all("p")]
    paras = [p for p in paras if len(p.split()) >= 5]
    text = "\n\n".join(paras) if paras else root.get_text("\n", strip=True)
    return title, text


def from_url(url: str, session=None, check_host: bool = True) -> SourceDocument:
    """Download a page and keep its article text. Paywalled or script-rendered
    pages often return little text; the user is told to paste instead."""
    import requests

    url = _check_url(url) if check_host else url.strip()
    http = session or requests
    try:
        resp = http.get(
            url,
            timeout=URL_TIMEOUT,
            headers={"User-Agent": "Mozilla/5.0 (research assistant; +https://github.com/Aaronbyte07)"},
            stream=True,
            allow_redirects=True,
        )
    except requests.RequestException as exc:
        raise IngestError(f"Could not download the page ({exc.__class__.__name__}).") from exc
    if resp.status_code in (401, 402, 403):
        raise IngestError(f"The site refused access (HTTP {resp.status_code}); it may be paywalled. Paste the text instead.")
    if resp.status_code >= 400:
        raise IngestError(f"The page returned HTTP {resp.status_code}.")
    ctype = resp.headers.get("Content-Type", "").lower()
    if ctype and not any(t in ctype for t in ("text/html", "text/plain", "application/xhtml")):
        raise IngestError(f"Unsupported content type '{ctype.split(';')[0]}'. Download the file and upload it instead.")
    body = b""
    for chunk in resp.iter_content(65_536):
        body += chunk
        if len(body) > MAX_DOWNLOAD_BYTES:
            raise IngestError("The page is too large to process.")
    html = body.decode(resp.encoding or "utf-8", errors="replace")
    title, text = html_to_text(html) if "plain" not in ctype else (None, html)
    if len(normalise(text)) < MIN_CHARS:
        raise IngestError("Very little article text was found (the page may be paywalled or built with JavaScript). Paste the text instead.")
    return build_document(text, "url", url, title)


# ------------------------------------------------------------------ files
def from_file(filename: str, data: bytes) -> SourceDocument:
    name = (filename or "").lower()
    if not data:
        raise IngestError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise IngestError(f"File is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB.")
    if not name.endswith(SUPPORTED_FILES):
        raise IngestError(f"Unsupported file type. Use one of: {', '.join(SUPPORTED_FILES)}.")
    title = None
    try:
        if name.endswith(".pdf"):
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
        elif name.endswith(".docx"):
            import docx

            document = docx.Document(io.BytesIO(data))
            text = "\n\n".join(p.text for p in document.paragraphs)
        elif name.endswith((".html", ".htm")):
            title, text = html_to_text(data.decode("utf-8", errors="replace"))
        else:
            if b"\x00" in data[:4096]:
                raise IngestError("This does not look like a text file.")
            text = data.decode("utf-8-sig", errors="replace")
    except IngestError:
        raise
    except Exception as exc:  # corrupt PDF/DOCX
        raise IngestError(f"Could not read the file ({exc.__class__.__name__}). Is it a valid {name.rsplit('.', 1)[-1].upper()}?") from exc
    if not text.strip():
        raise IngestError("No text could be extracted (scanned PDFs need OCR first).")
    return build_document(text, "file", filename, title)
