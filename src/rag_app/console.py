"""Helpers shared by the scripts in scripts/: quiet model loading, clean error messages."""
import logging
import os
import sys
from contextlib import contextmanager


def setup() -> None:
    """Hide model-loading progress bars and library chatter. Call before importing models."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    for name in ("torch.distributed.elastic.multiprocessing.redirects", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)


@contextmanager
def clean_errors():
    """Expected setup problems (no index, no API key, Groq down) exit with one line, not a traceback."""
    try:
        yield
    except Exception as exc:
        from rag_app.generation.llm_client import LLMUnavailableError
        from rag_app.ingestion.indexer import IndexNotReadyError

        if isinstance(exc, (IndexNotReadyError, LLMUnavailableError, ValueError, FileNotFoundError,
                            FileExistsError)):
            sys.exit(f"error: {exc}")
        raise
