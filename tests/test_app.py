"""Headless tests of the Streamlit app with Streamlit's AppTest.
Skipped when Streamlit is not installed; CI installs it."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from conftest import ARTICLE, FakeLLM  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def make_app(monkeypatch, client=None):
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    at = AppTest.from_file(APP, default_timeout=60)
    if client is not None:
        at.session_state["_llm_client"] = client
    at.run()
    assert not at.exception
    return at


def analyse_pasted(at, text=ARTICLE):
    at.text_area(key="article_text").input(text).run()
    at.button(key="analyse").click().run()
    assert not at.exception
    return at


def test_loads_in_demo_mode_without_key(monkeypatch):
    at = make_app(monkeypatch)
    assert at.title[0].value == "Financial News Intelligence Assistant"
    assert any("demo mode" in i.value for i in at.sidebar.info)


def test_demo_analysis(monkeypatch):
    at = analyse_pasted(make_app(monkeypatch))
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Mode"] == "Demo"
    assert int(metrics["Entities"]) >= 3
    assert any("Demo mode" in w.value for w in at.warning)


def test_llm_analysis_with_fake_client(monkeypatch):
    at = analyse_pasted(make_app(monkeypatch, client=FakeLLM()))
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Mode"] == "LLM"
    assert metrics["Verified facts"] == "2"


def test_empty_input_warns(monkeypatch):
    at = make_app(monkeypatch)
    at.button(key="analyse").click().run()
    assert any("Paste an article" in w.value for w in at.warning)


def test_bad_url_warns_without_network(monkeypatch):
    at = make_app(monkeypatch)
    at.radio(key="source").set_value("URL").run()
    at.text_input(key="article_url").input("ftp://example.com/x").run()
    at.button(key="analyse").click().run()
    assert not at.exception
    assert any("http(s) URL" in w.value for w in at.warning)


def test_llm_failure_shown_not_raised(monkeypatch):
    at = analyse_pasted(make_app(monkeypatch, client=FakeLLM("not json")))
    assert any("LLM step failed" in e.value for e in at.error)
