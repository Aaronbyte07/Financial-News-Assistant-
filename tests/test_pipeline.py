import json
import sys
from pathlib import Path

import pytest

from conftest import FakeClassifier, FakeLLM
from news_intel import FinBERTSentiment, LLMError, analyse, from_text, to_json, to_markdown

FINBERT_SRC = Path(__file__).resolve().parents[2] / "finbert-financial-sentiment-analysis" / "src"
if FINBERT_SRC.exists():  # local checkout of the companion repo, if present
    sys.path.insert(0, str(FINBERT_SRC))


def test_demo_mode_end_to_end(doc):
    b = analyse(doc)
    assert b.mode == "demo" and b.model == "rule-based"
    assert b.interpretation == []
    assert any("Demo mode" in w for w in b.warnings)
    assert {e.name for e in b.entities} >= {"Northwind Energy plc", "Brent", "European Central Bank"}
    assert all(f.quote in doc.text for f in b.reported_facts)
    assert b.sentiment.status == "unavailable"


def test_llm_mode_with_fake_client(doc):
    llm = FakeLLM()
    b = analyse(doc, client=llm)
    assert b.mode == "llm" and b.provider == "fake" and b.prompt_version != "n/a"
    assert len(b.interpretation) == 1
    assert "<article>" in llm.calls[0]


def test_invalid_output_is_retried_with_error(doc, good_output):
    llm = FakeLLM("not json", good_output)
    b = analyse(doc, client=llm)
    assert len(llm.calls) == 2 and "previous answer was rejected" in llm.calls[1]
    assert b.summary


def test_gives_up_after_two_invalid_outputs(doc):
    with pytest.raises(LLMError, match="valid structured output"):
        analyse(doc, client=FakeLLM('{"summary": "wrong type"}'))


def test_many_removed_items_triggers_warning(doc, good_output):
    for e in good_output["entities"]:
        e["name"] = e["name"] + " Holdings Ltd"  # none in source
    b = analyse(doc, client=FakeLLM(good_output))
    assert any("failed verification" in w for w in b.warnings)


def test_exports(doc):
    b = analyse(doc, client=FakeLLM())
    data = json.loads(to_json(b))
    assert data["source"]["reference"] == "pasted text" and data["disclaimer"]
    md = to_markdown(b, doc)
    assert "## Reported in the source" in md and "## AI interpretation (analysis, not fact)" in md
    assert "[S1]" in md


def test_finbert_sentiment_scores_source_sentences_not_summary(doc):
    pytest.importorskip("finbert_sentiment")
    b = analyse(doc, client=FakeLLM(), sentiment=FinBERTSentiment(classifier=FakeClassifier()))
    s = b.sentiment
    assert s.status == "ok"
    assert s.headline is not None
    source = set(doc.sentence_map.values())
    assert all(x.text in source for x in s.sentences)  # never the AI-written summary
    assert sum(s.counts.values()) == len(s.sentences)


def test_finbert_errors_are_contained(doc):
    pytest.importorskip("finbert_sentiment")

    class Broken:
        def predict_proba(self, texts):
            raise RuntimeError("no model")

    b = analyse(doc, sentiment=FinBERTSentiment(classifier=Broken()))
    assert b.sentiment.status == "error" and "no model" in b.sentiment.note


def test_short_article_warning():
    d = from_text("Gold rose 1% on Monday as the dollar weakened against the euro and yen in thin trade.")
    assert any("Very short article" in w for w in analyse(d).warnings)


def test_evaluate_script_runs_in_demo_mode(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--out", str(tmp_path)])
    import importlib.util

    spec = importlib.util.spec_from_file_location("ev", root / "scripts" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()
    summary = json.loads((tmp_path / "eval_demo.json").read_text())["summary"]
    assert summary["n_articles"] == 8
    assert summary["injection_leaks"] == 0 and summary["advice_leaks"] == 0
