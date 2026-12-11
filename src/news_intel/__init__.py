"""Financial News Intelligence Assistant: grounded, structured research notes
from financial news, using an LLM (or a rule-based demo mode) plus FinBERT."""

from .ingest import IngestError, SourceDocument, from_file, from_text, from_url
from .llm import LLMError, client_from_env
from .pipeline import analyse, to_json, to_markdown
from .sentiment import FinBERTSentiment

__all__ = [
    "FinBERTSentiment", "IngestError", "LLMError", "SourceDocument", "analyse",
    "client_from_env", "from_file", "from_text", "from_url", "to_json", "to_markdown",
]
__version__ = "0.1.0"
