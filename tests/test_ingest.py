import io

import pytest

from news_intel.ingest import (
    MAX_CHARS,
    IngestError,
    _check_url,
    from_file,
    from_text,
    from_url,
    html_to_text,
    split_sentences,
)


def test_sentences_are_numbered(doc):
    assert list(doc.sentence_map)[:2] == ["S1", "S2"]
    assert doc.sentence_map["S2"].startswith("The company raised")
    assert "[S1] Northwind" in doc.numbered()


def test_splitter_keeps_abbreviations_together():
    s = split_sentences("Shares in Acme Inc. rose 3% in the U.S. on Monday. Mr. Smith said demand was strong.")
    assert s == ["Shares in Acme Inc. rose 3% in the U.S. on Monday.", "Mr. Smith said demand was strong."]


def test_splitter_does_not_break_decimals():
    assert len(split_sentences("Inflation was 2.4% in October. It fell to 2.2% in November.")) == 2


@pytest.mark.parametrize("bad", ["", "   ", "Too short."])
def test_from_text_rejects_empty_or_short(bad):
    with pytest.raises(IngestError):
        from_text(bad)


def test_long_text_is_truncated_and_flagged():
    d = from_text("Revenue rose sharply this quarter. " * 2000)
    assert d.truncated and len(d.text) <= MAX_CHARS


def test_title_defaults_to_first_sentence(doc):
    assert doc.title.startswith("Northwind Energy plc")


# ------------------------------------------------------------------ files
def test_txt_and_md_files(article):
    assert from_file("a.txt", article.encode()).sentences[0].startswith("Northwind")
    assert from_file("a.md", ("# Title\n\n" + article).encode()).source_type == "file"


def test_html_file_strips_boilerplate(article):
    html = f"<html><head><script>x()</script></head><body><nav>Menu items here for site</nav><h1>Headline</h1><article><p>{article}</p></article></body></html>"
    d = from_file("page.html", html.encode())
    assert d.title == "Headline"
    assert "Menu" not in d.text and "x()" not in d.text


def test_docx_file(article):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    for para in article.split("\n\n"):
        document.add_paragraph(para)
    buf = io.BytesIO()
    document.save(buf)
    assert from_file("note.docx", buf.getvalue()).sentences[0].startswith("Northwind")


def test_corrupt_pdf_gives_clear_error():
    pytest.importorskip("pypdf")
    with pytest.raises(IngestError, match="Could not read"):
        from_file("x.pdf", b"%PDF-1.4 not really a pdf")


@pytest.mark.parametrize("name,data,msg", [
    ("a.exe", b"abc", "Unsupported"),
    ("a.txt", b"", "empty"),
    ("a.txt", b"\x00\x01\x02binary", "text file"),
])
def test_bad_files(name, data, msg):
    with pytest.raises(IngestError, match=msg):
        from_file(name, data)


# ------------------------------------------------------------------ URLs
class FakeResponse:
    def __init__(self, status=200, body=b"", ctype="text/html; charset=utf-8"):
        self.status_code, self._body, self.headers, self.encoding = status, body, {"Content-Type": ctype}, "utf-8"

    def iter_content(self, n):
        yield self._body


class FakeSession:
    def __init__(self, resp):
        self.resp, self.urls = resp, []

    def get(self, url, **kw):
        self.urls.append(url)
        return self.resp


def test_url_success(article):
    html = f"<html><body><h1>Northwind lifts outlook</h1><article><p>{article}</p></article></body></html>"
    d = from_url("https://news.example/a", session=FakeSession(FakeResponse(body=html.encode())), check_host=False)
    assert d.source_type == "url" and d.reference == "https://news.example/a"
    assert d.title == "Northwind lifts outlook"


@pytest.mark.parametrize("resp,msg", [
    (FakeResponse(status=403), "paywalled"),
    (FakeResponse(status=500), "HTTP 500"),
    (FakeResponse(ctype="application/pdf", body=b"%PDF"), "Unsupported content type"),
    (FakeResponse(body=b"<html><body><p>Subscribe.</p></body></html>"), "Very little article text"),
])
def test_url_failures(resp, msg):
    with pytest.raises(IngestError, match=msg):
        from_url("https://news.example/a", session=FakeSession(resp), check_host=False)


@pytest.mark.parametrize("url", ["ftp://x.com/a", "not a url", "http://127.0.0.1/admin", "http://localhost:8501", "http://10.0.0.5/"])
def test_url_guard_blocks_bad_schemes_and_private_hosts(url):
    with pytest.raises(IngestError):
        _check_url(url)


def test_html_without_paragraphs_falls_back_to_text():
    title, text = html_to_text("<html><title>T</title><body><div>Line one of text</div></body></html>")
    assert title == "T" and "Line one" in text
