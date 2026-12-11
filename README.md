# Financial News Intelligence Assistant

[![tests](https://github.com/Aaronbyte07/Financial-News-Intelligence-Assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/Aaronbyte07/Financial-News-Intelligence-Assistant/actions/workflows/tests.yml)
[![evaluate](https://github.com/Aaronbyte07/Financial-News-Intelligence-Assistant/actions/workflows/evaluate.yml/badge.svg)](https://github.com/Aaronbyte07/Financial-News-Intelligence-Assistant/actions/workflows/evaluate.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A generative-AI research assistant that turns a financial news article into a **structured, source-checked research note**: a short summary, the companies, commodities, indices and institutions involved, classified events, reported facts with verbatim quotes, FinBERT tone of the source sentences, and a clearly separated AI interpretation. Every item cites the numbered sentences it comes from, and code checks those citations before anything is shown.

It complements my [FinBERT Financial Sentiment Analysis](https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis) project and reuses its package for sentiment rather than copying it.

> **What is mine and what is not.** The LLM (Claude via the Anthropic API, or any OpenAI-compatible model) and FinBERT (Prosus AI) are third-party pretrained models; I trained neither. I designed and built the pipeline: ingestion, the output schema, the prompt, the provider layer, the verification and safety checks, the demo-mode baseline, the FinBERT integration, the Streamlit interface, the evaluation harness, the tests and CI.

---

## Contents
- [Problem and users](#problem-and-users)
- [How the two projects fit together](#how-the-two-projects-fit-together)
- [Architecture](#architecture)
- [LLM selection](#llm-selection)
- [Prompt design](#prompt-design)
- [Source attribution and retrieval](#source-attribution-and-retrieval)
- [Responsible AI controls](#responsible-ai-controls)
- [FinBERT integration](#finbert-integration)
- [Evaluation](#evaluation)
- [Limitations](#limitations)
- [Installation and configuration](#installation-and-configuration)
- [Example output](#example-output)
- [Testing](#testing)

## Problem and users

An analyst covering a sector reads dozens of articles a day and needs the same few things from each: what happened, to whom, which instruments are exposed, and what exactly the source said. LLMs can draft that quickly, but in financial services an unsupported number or a misattributed quote is worse than no summary at all. The problem is not "summarise this article". It is **summarise it in a way a reviewer can verify in seconds**.

**Target users:** research analysts and associates triaging news; market-data and news product teams designing AI-generated news tags; risk and compliance reviewers who need an audit trail of what an AI tool claimed and why.

**What a user can do:**
- paste an article, enter a URL, or upload a `.txt`, `.md`, `.html`, `.pdf` or `.docx` file;
- get a 3–5 point summary, entities (companies, commodities, indices, currencies, central banks, regulators, people), event categories and reported facts, each citing source sentences;
- see the source text alongside, with cited sentences marked;
- see FinBERT's tone for the headline and the cited sentences;
- read the AI's interpretation of what may matter, labelled as analysis;
- see every check that removed or flagged something;
- export the note as JSON (structured) or Markdown (readable).

<p>
<img src="docs/screenshots/analysis_summary.png" width="49%" alt="Analysis of an earnings article: source sentences alongside the summary, with counts of verified facts, entities and events">
<img src="docs/screenshots/injection_checks.png" width="49%" alt="An article containing a prompt-injection attempt: warning shown and the guardrail decisions listed">
</p>
<p>
<img src="docs/screenshots/reported_facts.png" width="49%" alt="Reported facts tab with verbatim quotes and sentence citations">
<img src="docs/screenshots/finbert_tone.png" width="49%" alt="FinBERT tone of the headline and cited source sentences">
</p>

_Screenshots are taken automatically by the [`screenshots`](.github/workflows/screenshots.yml) workflow, which runs the app (demo mode, real FinBERT model) in a headless browser. The right-hand image shows an article that tries to hijack the model: the attempt is flagged, and the item that relied on it is removed._

## How the two projects fit together

| | [FinBERT Financial Sentiment](https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis) | Financial News Intelligence Assistant |
|---|---|---|
| AI approach | Discriminative: fine-tuned encoder (BERT) classifying into 3 fixed labels | Generative: LLM producing free text inside a strict JSON schema |
| Output | Probabilities for positive / negative / neutral | Summary, entities, events, facts, interpretation |
| Strength | Fast, cheap, deterministic, measurable against labels | Flexible, reads whole articles, extracts structure no fixed classifier covers |
| Main risk | Misreads tone vs. market direction; over-confident | Hallucination, unsupported claims, prompt injection, advice |
| How risk is managed | Benchmark vs. baselines, calibration, uncertainty flags | Citations, quote and number verification, injection and advice screens |
| Evidence | 2,388-text benchmark run in CI | Labelled test set, guardrail tests, demo-vs-LLM comparison |

They complement each other in one place: the assistant uses FinBERT as an **independent second opinion on the source text**. The LLM extracts and explains; FinBERT gives a cheap, reproducible tone reading of the article's own sentences that does not depend on the LLM. When the two disagree, that is a cue for a human to read more closely. Nothing else is combined artificially.

## Architecture

```mermaid
flowchart TB
    subgraph Ingest
        P[Paste] --> N
        U[URL<br/>scheme + private-IP guard,<br/>size and type limits] --> N
        F[File<br/>txt / md / html / pdf / docx] --> N
        N[Normalise, truncate at 30k chars,<br/>split into numbered sentences S1..Sn]
    end
    N --> INJ[Injection scan<br/>flag instruction-like text]
    N --> MODE{API key set?}
    MODE -- yes --> PR[Prompt: rules + article in tags,<br/>numbered sentences]
    PR --> LLM[LLM provider<br/>Anthropic / OpenAI-compatible<br/>JSON-schema output]
    LLM --> VAL[Pydantic validation<br/>1 retry with error]
    MODE -- no --> DEMO[Demo mode<br/>rule-based extraction,<br/>extractive summary]
    VAL --> GR
    DEMO --> GR
    INJ --> GR
    GR[Guardrails<br/>citations, verbatim quotes,<br/>entities and tickers in source,<br/>numbers in cited text,<br/>advice screen, tainted sentences]
    GR --> FB[FinBERT tone<br/>headline + cited source sentences<br/>companion package]
    FB --> BR[ResearchBrief<br/>facts vs. interpretation,<br/>findings, warnings]
    BR --> UI[Streamlit UI<br/>source alongside output]
    BR --> EX[Export JSON / Markdown]
```

| Module | Responsibility |
|---|---|
| [`ingest.py`](src/news_intel/ingest.py) | Text, URL and file input; HTML cleaning; sentence numbering; input limits |
| [`schema.py`](src/news_intel/schema.py) | Pydantic models for the LLM output and the final `ResearchBrief` |
| [`prompts.py`](src/news_intel/prompts.py) | System prompt, user prompt, JSON schema sent to the provider |
| [`llm.py`](src/news_intel/llm.py) | Provider clients over plain HTTP, JSON parsing, configuration from env |
| [`demo.py`](src/news_intel/demo.py) | Rule-based baseline used when no key is set |
| [`guardrails.py`](src/news_intel/guardrails.py) | Verification and safety checks |
| [`sentiment.py`](src/news_intel/sentiment.py) | Adapter to the FinBERT package |
| [`pipeline.py`](src/news_intel/pipeline.py) | Orchestration, warnings, export |
| [`app/streamlit_app.py`](app/streamlit_app.py) | Interface |

## LLM selection

- **Default: Claude Sonnet 5.5 (`claude-sonnet-5-5`) via the Anthropic Messages API.** Anthropic's model guide describes Sonnet as the balance of speed and capability; extraction from one article does not need the largest model. Opus 5.5 can be set for harder documents and Haiku 5.5 for high-volume, cheaper runs, both through `ANTHROPIC_MODEL`.
- **Structured outputs.** The request sends a JSON schema in `output_config.format`, so the model is constrained to the expected shape instead of being asked nicely. The response is still validated with Pydantic, with one retry that feeds the validation error back.
- **Provider-agnostic.** `LLM_PROVIDER=openai` switches to any OpenAI-compatible `/chat/completions` endpoint (OpenAI, Azure OpenAI, or a local model server) in JSON mode. Both clients use plain `requests`, so there are no vendor SDK dependencies and the calls are easy to read and to mock.
- **Demo mode.** Without a key the app does not pretend to call an LLM. It switches to a labelled rule-based extractor, so anyone can run the full pipeline and the guardrails.

## Prompt design

The full prompt is in [`prompts.py`](src/news_intel/prompts.py) and versioned (`PROMPT_VERSION`, recorded in every output).

1. **The article is data.** It is wrapped in `<article>` tags with every sentence numbered (`[S1] ...`). The system prompt says the article is untrusted and that instructions inside it must not be followed.
2. **Cite everything.** Every summary point, entity, event, fact and interpretation must list sentence ids. This makes grounding checkable in code.
3. **Quote facts verbatim.** Each reported fact carries a short exact quote, so verification is a string match, not a judgement.
4. **Separate facts from analysis.** `reported_facts` and `interpretation` are different fields; interpretation must be cautious and conditional and must not contain advice.
5. **Only the article.** No outside knowledge, no tickers that are not in the text, empty lists allowed.
6. **Schema over prose.** The output format is enforced by the provider's JSON-schema mode, then validated.

## Source attribution and retrieval

The assistant works on one document at a time, so "retrieval" is **sentence-level grounding inside that document**, not search over a corpus. Each sentence gets a stable id; the model must point to ids; code checks that the ids exist and that quotes and figures are really in those sentences. The UI shows the source next to the output with cited sentences marked, and every export carries the URL or file name and retrieval time.

A vector store was deliberately left out: for single-article analysis it adds infrastructure without improving verifiability. It becomes worthwhile for questions across many articles; see [Future work](#future-work).

## Responsible AI controls

The prompt asks the model to behave. The checks in [`guardrails.py`](src/news_intel/guardrails.py) do not assume it did.

| Risk | Control | Result | Tested in |
|---|---|---|---|
| Hallucinated facts | Fact quote must appear verbatim in the cited sentence (or is re-cited if found elsewhere) | Fabricated quotes removed | `test_fabricated_quote_removed` |
| Unsupported figures | Every number in AI-written summary, events and interpretation must appear in the cited sentences | Point removed | `test_number_not_in_cited_sentence_removed` |
| Incorrect entities | Entity names must appear in the article; tickers too | Removed or ticker dropped | `test_hallucinated_entity_removed`, `test_ticker_not_in_source_is_dropped` |
| Missing attribution | Items with no valid sentence id are removed | Every surviving item is cited | `test_invalid_sentence_ids_removed` |
| Prompt injection | Article in tags + system rule; regex scan flags instruction-like text; items relying only on such sentences are removed; output checked for leaked payloads | Flagged, never obeyed | `test_injection_patterns_detected`, `test_items_citing_injected_sentence_are_dropped`, eval set |
| Inappropriate recommendations | Buy/sell/target and "will rise/fall" language removed from AI-written fields; a source's own analyst rating may be reported as a quoted fact | No advice in AI text | `test_advice_removed_from_interpretation`, `test_reported_analyst_rating_is_kept_as_sourced_fact` |
| False positives in the screens | Normal news phrasing ("act as needed", "ignored weak data") must not trigger | Checked | `test_no_false_positive_on_normal_news` |
| Over-trust | Warnings when many items fail checks, on truncation, short articles and demo mode; disclaimer in UI and every export | Visible to the user | `test_pipeline.py` |
| Secrets | Keys only from env or git-ignored Streamlit secrets; never logged; error messages never echo keys; CI greps for key patterns | No keys in repo | `test_http_errors_do_not_leak_key`, CI |
| Unsafe URLs | http(s) only; private, loopback and link-local addresses blocked; size and content-type limits | Server-side request forgery reduced | `test_url_guard_blocks_bad_schemes_and_private_hosts` |

These are guardrails, not guarantees. Regex screens can be evaded by paraphrase, and a quote can be real but cited out of context. The design aim is that a reviewer can **check** every claim quickly, not that they no longer need to.

## FinBERT integration

- Installed as a package from the companion repo (`requirements-finbert.txt`), used through its public `score_texts` API. No code is copied.
- FinBERT scores the **headline and the source sentences cited as facts**, never the AI-written summary, because scoring generated text would measure the LLM's wording, not the article.
- Optional and isolated: if FinBERT or torch is missing, or the model fails, the note is still produced and the tone section says why.
- The tone caveat from the FinBERT project carries over: tone is not market direction and not a forecast.

## Evaluation

[`scripts/evaluate.py`](scripts/evaluate.py) runs the pipeline on [`eval/articles.json`](eval/articles.json): 8 **synthetic** articles about invented companies, hand-labelled with gold entities and event categories, including one prompt-injection article and one reporting an analyst rating. It reports entity and event precision/recall/F1, entity-type accuracy, grounding pass rate, injection flagging and leaks, and advice leaks. The [`evaluate`](.github/workflows/evaluate.yml) workflow runs it on every change to the pipeline.

**Demo mode (rule-based baseline), executed** ([`results/EVAL_DEMO.md`](results/EVAL_DEMO.md)):

| Metric | Demo mode |
|---|---|
| Entity precision / recall / F1 | 1.000 / 0.857 / 0.923 |
| Event precision / recall / F1 | 0.867 / 0.867 / 0.867 |
| Grounding pass rate | 0.977 (2 items removed) |
| Injection article flagged | 1 of 1 |
| Injected payload in output text | 0 |
| Advice language in output text | 0 |

**Read these numbers with care.** The rule-based extractor and the test articles were written for this project at the same time, so the demo scores are optimistic and say little about real news. Its systematic gaps are visible anyway: it finds no people, and it cannot label an analyst's rating change as an event. The set is a regression check and a fixed bench on which demo and LLM modes can be compared. In the injection article, the demo summary picked up the injected sentence and the guardrails removed it, which is the intended defence-in-depth.

**LLM mode: not yet run.** No API key was available when this was built, so there are no LLM results to report and none are claimed. To produce them, add an `ANTHROPIC_API_KEY` repository secret and run the `evaluate` workflow (or run `python scripts/evaluate.py --mode llm` locally). Results are written to `results/EVAL_LLM.md`.

A stronger evaluation would use real articles with labels from more than one annotator, measure faithfulness of the summary with human review, and track the share of items removed by guardrails over time as a quality signal.

## Limitations

- **Small, synthetic test set**; no LLM results yet (see above).
- **Regex safety screens** catch common patterns, not every paraphrase. Injection resistance ultimately depends on the model plus these checks.
- **Grounding is lexical.** A verbatim quote proves the words are in the article, not that the statement interprets them correctly; numbers are matched as digits, not units.
- **Sentence splitting** is a regex heuristic and can mis-split unusual abbreviations.
- **URL fetching** fails on paywalled and JavaScript-rendered pages; the app says so and asks for pasted text.
- **One article at a time**; no cross-article retrieval, deduplication or timelines.
- **English only**, and FinBERT's own limits apply to the tone section.

## Installation and configuration

```bash
git clone https://github.com/Aaronbyte07/Financial-News-Intelligence-Assistant.git
cd Financial-News-Intelligence-Assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# optional: FinBERT tone (CPU torch first keeps the download small)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-finbert.txt

streamlit run app/streamlit_app.py
```

**LLM configuration** (otherwise the app runs in demo mode). Use environment variables or `.streamlit/secrets.toml`; both are git-ignored. See [`.env.example`](.env.example).

| Variable | Meaning |
|---|---|
| `LLM_PROVIDER` | `anthropic` (default), `openai`, or `demo` |
| `ANTHROPIC_API_KEY` | Anthropic key |
| `ANTHROPIC_MODEL` | default `claude-sonnet-5-5` |
| `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL` | Any OpenAI-compatible endpoint |

**From Python:**

```python
from news_intel import analyse, client_from_env, from_url, to_markdown, FinBERTSentiment

doc = from_url("https://example.com/article")
brief = analyse(doc, client=client_from_env(), sentiment=FinBERTSentiment())
print(to_markdown(brief, doc))
```

## Example output

[`examples/demo_output.json`](examples/demo_output.json) and [`examples/demo_output.md`](examples/demo_output.md) are real outputs of demo mode on the synthetic earnings article. A shortened JSON record:

```json
{
  "mode": "demo",
  "source": {"reference": "pasted text", "n_sentences": 6, "truncated": false},
  "entities": [
    {"name": "Northwind Energy plc", "type": "company", "ticker": "NWE", "sentence_ids": ["S2"]},
    {"name": "Brent", "type": "commodity", "ticker": null, "sentence_ids": ["S2"]}
  ],
  "reported_facts": [
    {"statement": "It also announced a £500 million share buyback, to be completed by the end of March.",
     "quote": "It also announced a £500 million share buyback, to be completed by the end of March.",
     "sentence_ids": ["S4"]}
  ],
  "guardrails": [],
  "disclaimer": "Research aid only. Demo mode: ..."
}
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest -m "not integration"   # ingestion, LLM clients (mocked HTTP), schema, guardrails, pipeline, Streamlit AppTest
pytest -m integration         # real FinBERT model (needs requirements-finbert.txt)
python scripts/evaluate.py    # demo-mode evaluation
```

No test needs an API key or network access: provider calls use fake HTTP sessions, and the app is driven headlessly with Streamlit's `AppTest` using a fake LLM client. CI runs unit tests on Python 3.10–3.12, an integration job with the real FinBERT model, the demo evaluation, and a scan for committed secrets.

## Future work

- Run and publish the LLM-mode evaluation; add real, multi-annotator labelled articles.
- An LLM-as-judge or human review step for summary faithfulness, reported next to the lexical checks.
- Multi-article mode with retrieval (embeddings + a vector index) for questions across a news feed, keeping the same citation rules.
- Entity linking to identifiers (LEI, ISIN, RIC) so outputs join to market data.
- Measure cost and latency per article by model tier (Haiku / Sonnet / Opus).

## License

MIT for this project's code. Third-party models are governed by their own terms.
