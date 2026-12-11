"""Demo mode: a rule-based extractor used when no LLM API key is configured.

It is NOT an LLM and the app labels its output as such. It exists so the
whole pipeline (ingestion, guardrails, FinBERT, UI, export) can be run and
tested without a paid API, and as a transparent baseline to compare the LLM
against in ``scripts/evaluate.py``.

Method: dictionary + pattern matching for entities, keyword rules for
events, and an extractive summary (the article's own sentences, chosen by a
simple score). It writes no interpretation, because a rule system has none.
"""

from __future__ import annotations

import re

from .ingest import SourceDocument
from .schema import Entity, Event, LLMExtraction, ReportedFact, SummaryPoint

COMMODITIES = {
    "crude oil": "crude oil", "oil": "oil", "brent": "Brent", "wti": "WTI", "gold": "gold",
    "silver": "silver", "copper": "copper", "natural gas": "natural gas", "lng": "LNG",
    "wheat": "wheat", "corn": "corn", "soybeans": "soybeans", "coffee": "coffee",
    "cocoa": "cocoa", "sugar": "sugar", "aluminium": "aluminium", "aluminum": "aluminum",
    "iron ore": "iron ore", "lithium": "lithium", "nickel": "nickel",
}
INDICES = (
    "S&P 500", "Nasdaq-100", "Nasdaq 100", "Nasdaq Composite", "Nasdaq", "Dow Jones", "FTSE 100",
    "FTSE 250", "DAX", "CAC 40", "Stoxx 600", "Euro Stoxx 50", "Nikkei 225", "Nikkei", "Hang Seng",
    "MSCI World", "Russell 2000", "VIX",
)
CENTRAL_BANKS = (
    "Federal Reserve", "the Fed", "Fed", "European Central Bank", "ECB", "Bank of England", "BoE",
    "Bank of Japan", "BoJ", "People's Bank of China", "PBoC", "Swiss National Bank", "SNB",
)
ORGANISATIONS = ("OPEC+", "OPEC", "IMF", "World Bank", "London Metal Exchange", "CME")
CURRENCIES = ("dollar", "euro", "sterling", "pound", "yen", "yuan", "Swiss franc", "bitcoin")
REGULATORS = ("SEC", "FCA", "CMA", "European Commission", "Treasury", "Department of Justice", "FTC")

_COMPANY = re.compile(
    r"\b((?:[A-Z][A-Za-z0-9&'\-]+\s){0,3}[A-Z][A-Za-z0-9&'\-]+)\s"
    r"(Inc|Corp|Corporation|plc|PLC|Ltd|Limited|Group|Holdings|AG|SE|SA|NV|LLC|Co)\b\.?"
)
_TICKER = re.compile(r"\((?:NYSE|NASDAQ|Nasdaq|LSE|LON|XETRA|ETR)\s*:\s*([A-Z.]{1,6})\)|\$([A-Z]{1,5})\b")
_NUMBER = re.compile(r"\d")

EVENT_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("monetary_policy", ("interest rate", "rates", "basis points", "bps", "rate cut", "rate hike",
                         "monetary policy", "central bank", "quantitative")),
    ("earnings", ("quarterly results", "earnings", "revenue", "net income", "profit", "loss per share",
                  "eps", "operating margin", "first-quarter", "second-quarter", "third-quarter",
                  "fourth-quarter", "full-year results")),
    ("guidance", ("guidance", "outlook", "forecast", "expects full-year", "raised its", "lowered its", "cut its forecast")),
    ("merger_acquisition", ("acquire", "acquisition", "merger", "takeover", "bid for", "buyout", "deal to buy")),
    ("supply_disruption", ("outage", "disruption", "shutdown", "output cut", "production cut", "strike",
                           "pipeline", "blockade", "supply cut", "force majeure")),
    ("macro_data", ("inflation", "cpi", "gdp", "unemployment", "payrolls", "pmi", "retail sales", "jobs report")),
    ("regulation_legal", ("regulator", "lawsuit", "fine", "antitrust", "investigation", "probe", "settlement", "sanction")),
    ("management_change", ("chief executive", "ceo", "cfo", "resign", "appointed", "steps down", "chairman")),
    ("capital_markets", ("ipo", "share buyback", "buyback", "bond issue", "rights issue", "dividend", "listing")),
    ("geopolitical", ("war", "conflict", "tariff", "election", "tensions", "ceasefire")),
]


def _word(term: str) -> re.Pattern[str]:
    flags = 0 if term.isupper() or term[0].isupper() else re.IGNORECASE
    return re.compile(rf"(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])", flags)


def _ids_containing(sentences: dict[str, str], pattern: re.Pattern[str]) -> list[str]:
    return [sid for sid, s in sentences.items() if pattern.search(s)]


def extract_entities(doc: SourceDocument) -> list[Entity]:
    sents = doc.sentence_map
    found: dict[tuple[str, str], Entity] = {}

    def add(name: str, etype: str, ids: list[str], ticker: str | None = None) -> None:
        key = (name.lower(), etype)
        if ids and key not in found:
            found[key] = Entity(name=name, type=etype, ticker=ticker, sentence_ids=ids)

    tickers: dict[str, str] = {}
    for sid, s in sents.items():
        for m in _COMPANY.finditer(s):
            name = f"{m.group(1)} {m.group(2)}".strip()
            name = re.sub(r"^(The|A|An|Shares in|Shares of)\s", "", name)
            after = s[m.end(): m.end() + 30]
            t = _TICKER.search(after)
            if t:
                tickers[name] = t.group(1) or t.group(2)
            add(name, "company", _ids_containing(sents, _word(name)), tickers.get(name))
    for term in sorted(COMMODITIES, key=len, reverse=True):
        if any(term in e.name.lower() for (n, t), e in found.items() if t == "commodity"):
            continue  # "oil" already covered by "crude oil"
        add(COMMODITIES[term], "commodity", _ids_containing(sents, _word(term)))
    for idx in INDICES:
        if any(idx in e.name for (n, t), e in found.items() if t == "index"):
            continue
        add(idx, "index", _ids_containing(sents, _word(idx)))
    for cb in CENTRAL_BANKS:
        if cb in ("Fed", "the Fed") and ("federal reserve", "central_bank") in found:
            continue
        add(cb.removeprefix("the "), "central_bank", _ids_containing(sents, _word(cb)))
    for org in ORGANISATIONS:
        if org == "OPEC" and ("opec+", "other") in found:
            continue
        add(org, "other", _ids_containing(sents, _word(org)))
    for cur in CURRENCIES:
        add(cur, "currency", _ids_containing(sents, _word(cur)))
    for reg in REGULATORS:
        add(reg, "government_or_regulator", _ids_containing(sents, _word(reg)))
    return list(found.values())


def classify_events(doc: SourceDocument) -> list[Event]:
    events = []
    for category, keywords in EVENT_RULES:
        ids = [sid for sid, s in doc.sentence_map.items()
               if any(re.search(rf"\b{re.escape(k)}\b", s, re.IGNORECASE) for k in keywords)]
        if ids:
            events.append(Event(category=category, description=doc.sentence_map[ids[0]], sentence_ids=ids[:5]))
    return events


def extractive_summary(doc: SourceDocument, entities: list[Entity], k: int = 3) -> list[SummaryPoint]:
    """Lead sentence plus the sentences with the most entities and figures."""
    sents = doc.sentence_map
    mentions: dict[str, int] = {}
    for e in entities:
        for sid in e.sentence_ids:
            mentions[sid] = mentions.get(sid, 0) + 1
    order = list(sents)

    def score(sid: str) -> float:
        s = sents[sid]
        return mentions.get(sid, 0) + 0.5 * len(_NUMBER.findall(s)) ** 0.5 - 0.05 * order.index(sid)

    chosen = [order[0]] + sorted((sid for sid in order[1:] if len(sents[sid].split()) >= 6),
                                 key=score, reverse=True)[: k - 1]
    chosen.sort(key=order.index)
    return [SummaryPoint(text=sents[sid], sentence_ids=[sid]) for sid in chosen]


def reported_facts(doc: SourceDocument, limit: int = 6) -> list[ReportedFact]:
    """Sentences that state figures are the most checkable facts."""
    facts = []
    for sid, s in doc.sentence_map.items():
        if _NUMBER.search(s) and len(s.split()) >= 6:
            facts.append(ReportedFact(statement=s, quote=s, sentence_ids=[sid]))
        if len(facts) >= limit:
            break
    return facts


def demo_extract(doc: SourceDocument) -> LLMExtraction:
    entities = extract_entities(doc)
    return LLMExtraction(
        summary=extractive_summary(doc, entities),
        entities=entities,
        events=classify_events(doc),
        reported_facts=reported_facts(doc),
        interpretation=[],
    )
