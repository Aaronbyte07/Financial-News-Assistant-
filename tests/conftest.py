import json

import pytest

ARTICLE = (
    "Northwind Energy plc (LSE: NWE) said on Tuesday that third-quarter revenue rose 12% to "
    "£4.1 billion, helped by higher Brent crude prices.\n\n"
    "The company raised its full-year guidance and announced a £500 million share buyback.\n\n"
    "Analysts at a broker kept a buy rating on the stock. "
    "The European Central Bank held rates at 2.5%, and the euro was little changed against the dollar."
)

GOOD_OUTPUT = {
    "summary": [
        {"text": "Northwind Energy's third-quarter revenue rose 12% to £4.1 billion.", "sentence_ids": ["S1"]},
        {"text": "It raised guidance and announced a £500 million buyback.", "sentence_ids": ["S2"]},
    ],
    "entities": [
        {"name": "Northwind Energy plc", "type": "company", "ticker": "NWE", "sentence_ids": ["S1"]},
        {"name": "Brent", "type": "commodity", "ticker": None, "sentence_ids": ["S1"]},
        {"name": "European Central Bank", "type": "central_bank", "ticker": None, "sentence_ids": ["S4"]},
    ],
    "events": [
        {"category": "earnings", "description": "Quarterly revenue rose 12%.", "sentence_ids": ["S1"]},
        {"category": "monetary_policy", "description": "The ECB held rates at 2.5%.", "sentence_ids": ["S4"]},
    ],
    "reported_facts": [
        {"statement": "Revenue rose 12% to £4.1 billion.", "quote": "revenue rose 12% to £4.1 billion",
         "sentence_ids": ["S1"]},
        {"statement": "A broker kept a buy rating.", "quote": "kept a buy rating on the stock", "sentence_ids": ["S3"]},
    ],
    "interpretation": [
        {"text": "Higher Brent prices supported revenue, so results may be sensitive to oil prices.",
         "sentence_ids": ["S1"]},
    ],
}


class FakeLLM:
    """Returns canned responses in order; records prompts."""

    provider = "fake"
    model = "fake-model"

    def __init__(self, *responses):
        self.responses = list(responses) or [json.dumps(GOOD_OUTPUT)]
        self.calls = []

    def complete_json(self, system, user, schema):
        self.calls.append(user)
        r = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        return r if isinstance(r, str) else json.dumps(r)


class FakeClassifier:
    """Stand-in for FinBERT with the same predict_proba interface."""

    model_name = "fake-finbert"

    def predict_proba(self, texts):
        out = []
        for t in texts:
            low = t.lower()
            if any(w in low for w in ("rose", "raised", "jump")):
                out.append({"positive": 0.85, "negative": 0.05, "neutral": 0.10})
            elif any(w in low for w in ("fell", "fine", "cut")):
                out.append({"positive": 0.05, "negative": 0.85, "neutral": 0.10})
            else:
                out.append({"positive": 0.10, "negative": 0.10, "neutral": 0.80})
        return out


@pytest.fixture
def article():
    return ARTICLE


@pytest.fixture
def doc(article):
    from news_intel import from_text

    return from_text(article)


@pytest.fixture
def good_output():
    return json.loads(json.dumps(GOOD_OUTPUT))
