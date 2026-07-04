from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .evaluator import EvalResult, Prediction
from .llm import ClaudeHaikuLLM
from .tasks import ClassificationTask


@dataclass
class PromptProposal:
    prompt_template: str
    rationale: str


def _json_from_text(text: str) -> dict:
    """
    Extract the first JSON object from a model response.
    """
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in optimizer response: {text[:500]}")
    return json.loads(match.group(0))


def _format_failures(failures: list[Prediction], *, max_failures: int = 12) -> str:
    if not failures:
        return "No failures."

    lines = []
    for p in failures[:max_failures]:
        lines.append(
            "\n".join(
                [
                    f"Input: {p.input_text}",
                    f"Expected: {p.expected}",
                    f"Predicted: {p.predicted}",
                    f"Raw output: {p.raw_output.strip()}",
                ]
            )
        )
    return "\n\n".join(lines)


class PromptOptimizer:
    def __init__(self, llm: ClaudeHaikuLLM):
        self.llm = llm

    def propose_next(
        self,
        *,
        task: ClassificationTask,
        current_result: EvalResult,
        history: list[dict],
    ) -> PromptProposal:
        """
        Ask Claude Haiku to improve the prompt using the latest score, confusion counts,
        and a small sample of failures.

        The proposed prompt is a template. It must contain:
          - {labels}
          - {input}
        """
        history_brief = [
            {
                "iteration": h["iteration"],
                "accuracy": h["accuracy"],
                "num_failures": h["num_failures"],
                "confusion_counts": h["confusion_counts"],
            }
            for h in history[-6:]
        ]

        optimizer_prompt = f"""You are optimizing a prompt for a labeled text classification task.

Task name: {task.name}

Allowed labels:
{task.labels_block()}

Current prompt template:
{current_result.prompt_template}

Current accuracy: {current_result.accuracy:.4f}

Recent attempt history:
{json.dumps(history_brief, indent=2)}

Failure examples from the current prompt:
{_format_failures(current_result.failures)}

Propose ONE revised prompt template to improve accuracy.

Rules:
- The prompt template must include the literal placeholder {{labels}} where the allowed labels will be inserted.
- The prompt template must include the literal placeholder {{input}} where the input text will be inserted.
- The model using this prompt should return exactly one allowed label.
- Do not add few-shot examples unless they are generic and do not contain labels from the dev/test data above.
- Prefer simple changes based on observed errors.
- Return valid JSON only, with keys "rationale" and "prompt_template".
"""

        raw = self.llm.complete(
            [
                {"role": "system", "content": "You are a rigorous prompt optimization agent. Return valid JSON only."},
                {"role": "user", "content": optimizer_prompt},
            ],
            temperature=0.7,
            max_tokens=1200,
        )

        data = _json_from_text(raw)
        prompt_template = str(data["prompt_template"])

        if "{labels}" not in prompt_template or "{input}" not in prompt_template:
            raise ValueError("Optimizer returned a prompt_template missing {labels} or {input}")

        return PromptProposal(
            prompt_template=prompt_template,
            rationale=str(data.get("rationale", "")),
        )
