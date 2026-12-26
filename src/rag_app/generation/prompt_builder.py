"""Builds prompts from the versioned files in prompts/ and formats retrieved context.

Placeholders are replaced with str.replace, not str.format, so braces inside
retrieved text can't break rendering.
"""
from functools import lru_cache
from pathlib import Path

from rag_app.schemas import ScoredChunk

PROMPT_DIR = Path(__file__).parent / "prompts"


@lru_cache
def load_prompt(name: str) -> str:
    path = PROMPT_DIR / f"{name}.txt"
    if not path.exists():
        available = sorted(p.stem for p in PROMPT_DIR.glob("*.txt"))
        raise ValueError(f"Unknown prompt '{name}'. Available: {available}")
    return path.read_text(encoding="utf-8")


def render(template: str, **values: str) -> str:
    for key, value in values.items():
        template = template.replace("{" + key + "}", value)
    return template


def _escape(text: str) -> str:
    """Stop retrieved text from closing or opening a <source> tag (spotlighting)."""
    return text.replace("</source", "&lt;/source").replace("<source", "&lt;source")


def _attr(value: str) -> str:
    """A metadata value safe to put inside a source tag attribute."""
    return _escape(str(value)).replace('"', "'")


def format_context(chunks: list[ScoredChunk], max_chars: int) -> tuple[str, list[ScoredChunk]]:
    """Render chunks as <source> blocks labelled S1..Sn, within a character budget.
    Returns the context string and the chunks actually included (in label order)."""
    blocks, used, total = [], [], 0
    for sc in chunks:
        c = sc.chunk
        label = f"S{len(used) + 1}"
        updated = c.metadata.get("last_updated", "unknown")
        status = "".join(f' {key}="{_attr(c.metadata[key])}"' for key in ("status", "applies_to")
                         if c.metadata.get(key))
        block = (f'<source id="{label}" title="{_escape(c.title)}" section="{_escape(c.section or c.title)}" '
                 f'updated="{updated}"{status}>\n{_escape(c.text)}\n</source>')
        if used and total + len(block) > max_chars:
            break
        blocks.append(block)
        used.append(sc)
        total += len(block)
    if not blocks:
        return "(no sources found)", []
    return "\n\n".join(blocks), used


def format_history(history: list[dict]) -> str:
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in history)
