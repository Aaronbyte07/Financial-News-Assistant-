"""End-to-end with the real FinBERT model from the companion package.
Skipped unless torch, transformers and finbert_sentiment are installed."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("finbert_sentiment")

from news_intel import FinBERTSentiment, analyse  # noqa: E402

pytestmark = pytest.mark.integration


def test_real_finbert_scores_source_sentences(doc):
    b = analyse(doc, sentiment=FinBERTSentiment())
    s = b.sentiment
    assert s.status == "ok" and s.model == "ProsusAI/finbert"
    assert s.sentences and all(abs(x.positive + x.negative + x.neutral - 1) < 1e-2 for x in s.sentences)
    assert s.headline is not None
