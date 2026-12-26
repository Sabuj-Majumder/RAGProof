"""LLM-as-judge: versioned templates, strict JSON, corrective retry, disk cache.

The cache key includes the judge model, the template text and the rendered
prompt, so editing a template or switching judge invalidates old verdicts.
Parsed results are cached (not raw text), so a bad-JSON reply is never cached.
"""
import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rag_app.generation.llm_client import LLMCache, LLMClient
from rag_app.generation.prompt_builder import render

TEMPLATE_DIR = Path(__file__).parent / "judge_prompts"
THINK = re.compile(r"<think>.*?</think>", re.S)
RETRY_MESSAGE = "That reply was not a valid JSON object. Reply again with only the JSON object described above."


class JudgeError(RuntimeError):
    """The judge did not return usable JSON after a retry."""


@lru_cache
def load_template(name: str) -> str:
    return (TEMPLATE_DIR / f"{name}.txt").read_text(encoding="utf-8")


def template_hashes() -> dict[str, str]:
    return {p.stem: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in sorted(TEMPLATE_DIR.glob("*.txt"))}


def parse_json(text: str) -> dict:
    text = THINK.sub("", text or "")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in reply")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("JSON reply is not an object")
    return data


@dataclass
class JudgeStats:
    judgments: int = 0
    cache_hits: int = 0
    retries: int = 0
    failures: int = 0


class Judge:
    def __init__(self, llm: LLMClient, model: str, cache: LLMCache | None = None, max_tokens: int = 2048,
                 company: str = "the company"):
        self.llm = llm
        self.model = model
        self.company = company
        self.cache = cache
        self.max_tokens = max_tokens
        self.stats = JudgeStats()

    def run(self, template: str, **inputs: str) -> dict:
        text = load_template(template)
        prompt = render(text, company=self.company, **inputs)
        key = LLMCache.key(template=template, template_text=text, model=self.model, prompt=prompt)
        if self.cache and (hit := self.cache.get(key)) is not None:
            self.stats.cache_hits += 1
            return hit

        messages = [{"role": "user", "content": prompt}]
        for attempt in range(2):
            resp = self.llm.complete(messages, model=self.model, temperature=0.0, max_tokens=self.max_tokens)
            try:
                data = parse_json(resp.text)
            except ValueError:
                if attempt == 0:
                    self.stats.retries += 1
                    messages = messages + [{"role": "assistant", "content": resp.text},
                                           {"role": "user", "content": RETRY_MESSAGE}]
                    continue
                self.stats.failures += 1
                raise JudgeError(f"{template}: unparseable reply: {resp.text[:200]!r}")
            self.stats.judgments += 1
            if self.cache:
                self.cache.set(key, data)
            return data
        raise JudgeError(f"{template}: no reply")  # unreachable


def format_sources(contexts: list[dict]) -> str:
    """Contexts as the judge sees them: [S1] Title > Section (updated ..., archived: applies to ...) + text.
    The judge must see what the generator saw: if the bot is told an article is archived and
    what it applies to, a claim built on that is supported, not made up."""
    if not contexts:
        return "(no sources)"
    blocks = []
    for i, c in enumerate(contexts, 1):
        header = c["title"] if not c.get("section") or c["section"] == c["title"] else f"{c['title']} > {c['section']}"
        info = f"updated {c.get('last_updated', 'unknown')}"
        if c.get("status"):
            info += f", {c['status']}" + (f": applies to {c['applies_to']}" if c.get("applies_to") else "")
        blocks.append(f"[S{i}] {header} ({info})\n{c['text']}")
    return "\n\n".join(blocks)


def format_history(history: list[dict]) -> str:
    if not history:
        return "(none)"
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in history)
