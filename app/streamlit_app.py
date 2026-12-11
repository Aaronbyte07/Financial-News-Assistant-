"""Streamlit interface for the Financial News Intelligence Assistant.

    pip install -r requirements.txt
    streamlit run app/streamlit_app.py

Runs in demo mode without an API key. To use an LLM, set ANTHROPIC_API_KEY
(or LLM_PROVIDER=openai with OPENAI_API_KEY and OPENAI_MODEL) in the
environment or in .streamlit/secrets.toml (git-ignored).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from news_intel import (  # noqa: E402
    FinBERTSentiment,
    IngestError,
    LLMError,
    analyse,
    client_from_env,
    from_file,
    from_text,
    from_url,
    to_json,
    to_markdown,
)

FINBERT_REPO = "https://github.com/Aaronbyte07/FinBERT-Financial-Sentiment-Analysis"
CONFIG_KEYS = ("LLM_PROVIDER", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_VERSION",
               "OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL")

st.set_page_config(page_title="Financial News Intelligence", page_icon="🗞️", layout="wide")


def md(text: str) -> str:
    """Escape characters Streamlit markdown would treat as formatting ($ starts LaTeX)."""
    for ch in ("\\", "$", "*", "_", "`", "~", "#", "[", "]"):
        text = text.replace(ch, "\\" + ch)
    return text


def settings() -> dict:
    env = {k: v for k, v in os.environ.items() if k in CONFIG_KEYS}
    try:
        env.update({k: str(st.secrets[k]) for k in CONFIG_KEYS if k in st.secrets})
    except Exception:  # no secrets file
        pass
    return env


def get_client(force_demo: bool):
    if "_llm_client" in st.session_state:  # tests inject a fake client
        return None if force_demo else st.session_state["_llm_client"]
    if force_demo:
        return None
    return client_from_env(settings())


@st.cache_resource(show_spinner="Loading FinBERT...")
def _finbert():
    return FinBERTSentiment()


def get_sentiment(enabled: bool):
    if not enabled:
        return None
    return st.session_state.get("_sentiment") or _finbert()


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Configuration")
    try:
        configured = get_client(False)
        config_error = None
    except LLMError as exc:
        configured, config_error = None, str(exc)
    force_demo = st.toggle("Demo mode (no LLM)", value=configured is None, disabled=configured is None,
                           key="force_demo")
    if config_error:
        st.error(config_error)
    if configured is None:
        st.info("No API key found, so the app runs in **demo mode**: keyword rules and sentences "
                "copied from the article. Set `ANTHROPIC_API_KEY` to use an LLM (see README).")
    elif not force_demo:
        st.success(f"LLM: {configured.provider} / `{configured.model}`")

    finbert_ok = "_sentiment" in st.session_state or FinBERTSentiment.available()
    use_finbert = st.toggle("Add FinBERT tone of source sentences", value=finbert_ok, disabled=not finbert_ok,
                            key="use_finbert")
    if not finbert_ok:
        st.caption(f"FinBERT not installed. `pip install -r requirements-finbert.txt` ([repo]({FINBERT_REPO})).")

    st.divider()
    with st.expander("How outputs are checked"):
        st.markdown(
            "- Every point cites numbered source sentences.\n"
            "- Fact quotes must appear verbatim in the article.\n"
            "- Entities must be named in the article; tickers too.\n"
            "- Figures in AI text must appear in the cited sentences.\n"
            "- Buy/sell/target language is removed from AI text.\n"
            "- Instruction-like text in the article is flagged and never used as evidence.\n\n"
            "Anything that fails is removed and listed under **Checks**."
        )
    st.caption("Research aid only. Not investment advice.")

st.title("Financial News Intelligence Assistant")
st.caption("Turn a financial news article into a structured, source-checked research note: summary, "
           "entities, events, reported facts with quotes, FinBERT tone and clearly labelled AI interpretation.")

# ---------------------------------------------------------------- input
source = st.radio("Article source", ["Paste text", "URL", "Upload file"], horizontal=True, key="source")
pasted = url = upload = None
if source == "Paste text":
    pasted = st.text_area("Article text", height=220, key="article_text",
                          placeholder="Paste the full article, including the headline.")
elif source == "URL":
    url = st.text_input("Article URL", key="article_url", placeholder="https://...")
    st.caption("Paywalled or JavaScript-heavy pages often return little text; paste the article instead.")
else:
    upload = st.file_uploader("File (.txt, .md, .html, .pdf, .docx)",
                              type=["txt", "md", "html", "htm", "pdf", "docx"])

if st.button("Analyse article", type="primary", key="analyse"):
    try:
        if source == "Paste text":
            doc = from_text(pasted or "")
        elif source == "URL":
            if not (url or "").strip():
                raise IngestError("Enter a URL first.")
            with st.spinner("Downloading..."):
                doc = from_url(url)
        else:
            if upload is None:
                raise IngestError("Upload a file first.")
            doc = from_file(upload.name, upload.getvalue())
    except IngestError as exc:
        st.warning(str(exc))
    else:
        try:
            with st.spinner("Analysing..."):
                brief = analyse(doc, client=get_client(force_demo), sentiment=get_sentiment(use_finbert))
        except LLMError as exc:
            st.error(f"LLM step failed: {exc}")
        except Exception as exc:  # keep the app alive on unexpected failures
            st.error(f"Analysis failed: {exc.__class__.__name__}: {exc}")
        else:
            st.session_state["result"] = (doc, brief)

# ---------------------------------------------------------------- output
if "result" in st.session_state:
    doc, brief = st.session_state["result"]
    st.divider()
    for w in brief.warnings:
        st.warning(w)

    removed = sum(f.severity == "removed" for f in brief.guardrails)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Mode", "LLM" if brief.mode == "llm" else "Demo")
    c2.metric("Verified facts", len(brief.reported_facts))
    c3.metric("Entities", len(brief.entities))
    c4.metric("Events", len(brief.events))
    c5.metric("Items removed by checks", removed)

    left, right = st.columns([5, 7], gap="large")
    cited = {sid for f in brief.reported_facts for sid in f.sentence_ids} | \
            {sid for p in brief.summary for sid in p.sentence_ids}
    with left:
        st.subheader("Source")
        st.markdown(f"**{md(brief.headline or 'Untitled')}**")
        ref = brief.source.reference
        st.caption(f"{brief.source.source_type}: {ref} · retrieved {brief.source.retrieved_at} · "
                   f"{brief.source.n_sentences} sentences" + (" · truncated" if brief.source.truncated else ""))
        with st.container(height=520, border=True):
            for sid, sentence in doc.sentence_map.items():
                mark = "🔵 " if sid in cited else ""
                st.markdown(f"{mark}**{sid}** {md(sentence)}")
        st.caption("🔵 = cited in the summary or facts.")

    with right:
        t_sum, t_facts, t_ent, t_tone, t_int, t_checks, t_json = st.tabs(
            ["Summary", "Reported facts", "Entities & events", "FinBERT tone", "AI interpretation", "Checks", "JSON"])
        with t_sum:
            label = "AI-generated summary" if brief.mode == "llm" else "Extractive summary (sentences from the article)"
            st.subheader(label)
            if not brief.summary:
                st.info("No summary points passed verification.")
            for p in brief.summary:
                st.markdown(f"- {md(p.text)} `{' '.join(p.sentence_ids)}`")
        with t_facts:
            st.subheader("Reported in the source")
            st.caption("Each fact has a verbatim quote that was checked against the article.")
            for f in brief.reported_facts:
                st.markdown(f"**{md(f.statement)}** `{' '.join(f.sentence_ids)}`")
                st.markdown(f"> {md(f.quote)}")
            if not brief.reported_facts:
                st.info("No facts passed verification.")
        with t_ent:
            st.subheader("Entities")
            ents = pd.DataFrame([{"name": e.name, "type": e.type, "ticker": e.ticker or "",
                                  "sentences": " ".join(e.sentence_ids)} for e in brief.entities])
            st.dataframe(ents, hide_index=True, width="stretch")
            st.subheader("Events")
            evs = pd.DataFrame([{"category": e.category, "description": e.description,
                                 "sentences": " ".join(e.sentence_ids)} for e in brief.events])
            st.dataframe(evs, hide_index=True, width="stretch")
        with t_tone:
            s = brief.sentiment
            st.subheader("FinBERT tone of source sentences")
            st.caption(s.note)
            if s.status == "ok":
                if s.headline:
                    st.metric("Headline tone", s.headline.label, f"{s.headline.confidence:.0%} confidence",
                              delta_color="off")
                st.dataframe(pd.DataFrame([x.model_dump() for x in s.sentences]), hide_index=True, width="stretch")
            elif s.status == "error":
                st.error(s.note)
            else:
                st.info(s.note)
        with t_int:
            st.subheader("AI interpretation")
            st.caption("Analysis written by the model, based on the cited sentences. Not a fact and not advice.")
            if brief.mode == "demo":
                st.info("Demo mode writes no interpretation.")
            elif not brief.interpretation:
                st.info("No interpretation passed the checks.")
            for i in brief.interpretation:
                st.markdown(f"- {md(i.text)} `based on {' '.join(i.sentence_ids)}`")
        with t_checks:
            st.subheader("Guardrail decisions")
            if brief.guardrails:
                st.dataframe(pd.DataFrame([g.model_dump() for g in brief.guardrails]), hide_index=True, width="stretch")
            else:
                st.success("All extracted items passed every check.")
        with t_json:
            st.json(brief.model_dump(mode="json"), expanded=False)

    d1, d2 = st.columns(2)
    d1.download_button("Download JSON", to_json(brief), "research_note.json", "application/json", key="dl_json")
    d2.download_button("Download Markdown", to_markdown(brief, doc), "research_note.md", "text/markdown", key="dl_md")
    st.caption(brief.disclaimer)
