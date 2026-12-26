"""Level 1b, component: the generator in isolation.

The generator gets the golden evidence sections as context (retrieval is
skipped), so any failure here is the generator's, not the retriever's.
"""
from rag_eval.judge import Judge
from rag_eval.metrics.application import reference
from rag_eval.metrics.triad import answer_relevance, faithfulness


def score_generator(judge: Judge, item: dict, pred: dict, today: str) -> dict:
    """Generator in isolation: the context is the golden evidence sections."""
    return {**faithfulness(judge, item, pred["contexts"], pred["answer"], today),
            **answer_relevance(judge, item, pred["answer"]),
            **reference(judge, item, pred["answer"])}
