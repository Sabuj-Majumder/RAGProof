"""Shared helpers and label maps for the judge-based metrics."""
import re

VERDICT = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
RELEVANCE = {"relevant": 1.0, "partial": 0.5, "irrelevant": 0.0}
EXPECTED_BEHAVIOR = {"answer": "answered", "abstain": "abstained", "clarify": "clarified", "decline": "declined"}
ANSWERABLE = ("answer", "clarify")

# Judge prompt versions in use. Older versions stay in judge_prompts/ as a record
# of how the judge was calibrated (see docs/evaluation.md).
CONTEXT_RELEVANCE = "context_relevance_v1"
FAITHFULNESS = "faithfulness_v3"
ANSWER_RELEVANCE = "answer_relevance_v1"
REFERENCE = "reference_v3"
STYLE = "style_v1"
CITATION_SUPPORT = "citation_support_v1"

MARKER_GROUP = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")


def as_dicts(value) -> list[dict]:
    return [v for v in value or [] if isinstance(v, dict)]


def label(value) -> str:
    return str(value or "").strip().lower()
