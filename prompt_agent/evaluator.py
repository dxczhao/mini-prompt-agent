from __future__ import annotations

import re
from dataclasses import dataclass

from .llm import ClaudeHaikuLLM
from .tasks import ClassificationTask, Example


DEFAULT_PROMPT_TEMPLATE = """Classify the question into exactly one of the allowed labels.

Allowed labels:
{labels}

Use the label descriptions carefully. Some questions ask for a description or definition, while others ask for a location, person, entity, abbreviation, or number.

Question:
{input}

Return only the label name and no other text."""


@dataclass
class Prediction:
    example_id: str
    input_text: str
    expected: str
    predicted: str
    raw_output: str
    correct: bool


@dataclass
class EvalResult:
    iteration: int
    prompt_template: str
    accuracy: float
    predictions: list[Prediction]

    @property
    def failures(self) -> list[Prediction]:
        return [p for p in self.predictions if not p.correct]

    def confusion_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for p in self.failures:
            key = f"{p.expected}->{p.predicted}"
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def summary_dict(self) -> dict:
        return {
            "iteration": self.iteration,
            "accuracy": self.accuracy,
            "num_examples": len(self.predictions),
            "num_failures": len(self.failures),
            "confusion_counts": self.confusion_counts(),
            "prompt_template": self.prompt_template,
        }


def render_prompt(task: ClassificationTask, prompt_template: str, example: Example) -> str:
    # Literal replacement instead of str.format: optimizer-proposed templates are
    # LLM output and may contain stray braces (JSON snippets, etc.), which would
    # raise KeyError under .format and kill the run mid-loop.
    return (
        prompt_template
        .replace("{labels}", task.labels_block())
        .replace("{input}", example.text)
    )


def normalize_prediction(raw_output: str, labels: list[str]) -> str:
    """
    Parse a model response into one of the allowed labels.

    The evaluator tells Claude to return only a label, but this parser tolerates
    extra punctuation, Markdown, or short explanations.
    """
    text = raw_output.strip()
    text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    # Exact match after trimming common punctuation.
    stripped = text.strip(" .,:;\"'`").strip()
    for label in labels:
        if stripped == label:
            return label

    # Case-insensitive exact match.
    for label in labels:
        if stripped.lower() == label.lower():
            return label

    # Find a standalone label token in the output.
    for label in labels:
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(label)}(?![A-Za-z0-9_])", text, flags=re.IGNORECASE):
            return label

    return "__invalid__"


def evaluate_prompt(
    *,
    task: ClassificationTask,
    llm: ClaudeHaikuLLM,
    prompt_template: str,
    examples: list[Example],
    iteration: int,
    temperature: float = 0.0,
) -> EvalResult:
    predictions: list[Prediction] = []

    for ex in examples:
        user_prompt = render_prompt(task, prompt_template, ex)
        raw = llm.complete(
            [
                {
                    "role": "system",
                    "content": "You are a careful text classification model.",
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            temperature=temperature,
            max_tokens=32,
        )
        pred = normalize_prediction(raw, task.labels)
        predictions.append(
            Prediction(
                example_id=ex.id,
                input_text=ex.text,
                expected=ex.label,
                predicted=pred,
                raw_output=raw,
                correct=(pred == ex.label),
            )
        )

    accuracy = sum(p.correct for p in predictions) / max(1, len(predictions))
    return EvalResult(
        iteration=iteration,
        prompt_template=prompt_template,
        accuracy=accuracy,
        predictions=predictions,
    )
