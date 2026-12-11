"""FinBERT integration.

Reuses the ``finbert_sentiment`` package from the companion repository
(https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis) rather
than copying its code. Install it with ``pip install -r requirements-finbert.txt``.

Design choice: FinBERT scores the article's OWN sentences (the headline and
the sentences cited as reported facts), never the AI-written summary. Scoring
generated text would measure the LLM's wording, not the source.
"""

from __future__ import annotations

from collections.abc import Sequence

from .ingest import SourceDocument
from .schema import SentenceSentiment, SentimentBlock

NOTE = ("FinBERT tone of the source text (not of the AI summary). Tone is not a "
        "price forecast or a trading signal.")


class FinBERTSentiment:
    """Lazy wrapper. ``classifier`` can be injected (tests use a fake)."""

    def __init__(self, classifier=None, max_sentences: int = 12):
        self._classifier = classifier
        self.max_sentences = max_sentences
        self.model_name = None

    def _load(self):
        if self._classifier is None:
            from finbert_sentiment import MODEL_NAME, FinBERTClassifier

            self._classifier = FinBERTClassifier()
            self.model_name = MODEL_NAME
        return self._classifier

    @staticmethod
    def available() -> bool:
        try:
            import finbert_sentiment  # noqa: F401
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False
        return True

    def score(self, doc: SourceDocument, sentence_ids: Sequence[str]) -> SentimentBlock:
        try:
            from finbert_sentiment import score_texts
        except ImportError:
            return SentimentBlock(
                status="unavailable",
                note="FinBERT is not installed. Run: pip install -r requirements-finbert.txt",
            )
        smap = doc.sentence_map
        ids = list(dict.fromkeys(i for i in sentence_ids if i in smap))[: self.max_sentences]
        items = ([("headline", doc.title)] if doc.title else []) + [(i, smap[i]) for i in ids]
        if not items:
            return SentimentBlock(status="unavailable", note="No source sentences to score.")
        try:
            results = score_texts([t for _, t in items], self._load())
        except ImportError:
            return SentimentBlock(
                status="unavailable",
                note="FinBERT needs torch and transformers. Run: pip install -r requirements-finbert.txt",
            )
        except Exception as exc:  # model download or runtime failure
            return SentimentBlock(status="error", note=f"FinBERT failed: {exc.__class__.__name__}: {exc}")

        scored = [
            SentenceSentiment(
                sentence_id=sid, text=r.text, label=r.label, positive=r.positive,
                negative=r.negative, neutral=r.neutral,
                confidence=max(r.positive, r.negative, r.neutral),
            )
            for (sid, _), r in zip(items, results)
        ]
        headline = scored[0] if scored and scored[0].sentence_id == "headline" else None
        body = scored[1:] if headline else scored
        counts = {lab: sum(s.label == lab for s in body) for lab in ("positive", "negative", "neutral")}
        return SentimentBlock(
            status="ok", model=self.model_name or getattr(self._classifier, "model_name", "custom"),
            note=NOTE, headline=headline, sentences=body, counts=counts,
        )
