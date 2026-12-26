"""Imported first by every script: puts src/ on the import path, so the scripts work
with or without `pip install -e .`, and quiets model loading."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_app.console import setup  # noqa: E402

setup()
