from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Any

from .llm import ClaudeLLM


DEFAULT_ESSAY_PROMPT_TEMPLATE = """Write a concise, polished essay of about {target_words} words.

Topic: {topic}

Audience: {audience}

Source context:
{source_context}

Requirements:
- Make a clear central argument.
- Use concrete examples rather than vague generalities.
- Organize the essay with a beginning, middle, and end.
- Avoid filler, hedging, and generic concluding sentences.
- Stay close to {target_words} words.
- If source context is provided, use it accurately; do not invent facts beyond it.
- If source context contains URLs or source titles, use them only for factual grounding; do not include a bibliography unless asked.

Return only the essay text."""


DEFAULT_ESSAY_RUBRIC = """Score the essay using the full 0-100 scale. Do not cluster competent essays in the 85-90 range.

Score anchors:
- 95-100: exceptional, publishable, original, sharply argued, specific, elegant, and nearly flawless. Rare.
- 85-94: very strong, but with identifiable limitations.
- 75-84: good/competent, clear enough, but generic, underdeveloped, or stylistically ordinary.
- 65-74: adequate but noticeably flawed: vague thesis, thin evidence, uneven structure, or filler.
- 50-64: weak: mostly generic, poorly supported, unfocused, or poorly controlled.
- 0-49: fails the assignment, major factual problems, incoherent, or unusable.

Criteria:
1. Thesis and focus: clear, specific central claim.
2. Organization: coherent flow and paragraph structure.
3. Evidence and specificity: concrete examples, not generic filler.
4. Style: readable, concise, and polished prose.
5. Topic fit: directly answers the requested topic and audience.
6. Length control: close to the requested word count without padding.
7. Source use: if source context was provided, uses it accurately and avoids unsupported factual overreach."""


@dataclass(frozen=True)
class EssayTask:
    topic: str
    target_words: int = 500
    audience: str = "an educated general reader"
    rubric: str = DEFAULT_ESSAY_RUBRIC
    source_context: str = "No external source context provided."


@dataclass
class EssayEvalResult:
    iteration: int
    prompt_template: str
    essay: str
    score: float
    word_count: int
    subscores: dict[str, float]
    strengths: list[str]
    weaknesses: list[str]
    revision_advice: str
    raw_evaluator_output: str

    @property
    def accuracy(self) -> float:
        """
        Compatibility shim with the classification loop vocabulary.
        """
        return self.score / 100.0

    def summary_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "score": self.score,
            "accuracy": self.accuracy,
            "word_count": self.word_count,
            "subscores": self.subscores,
            "strengths": self.strengths,
            "weaknesses": self.weaknesses,
            "revision_advice": self.revision_advice,
            "prompt_template": self.prompt_template,
            "essay": self.essay,
            "raw_evaluator_output": self.raw_evaluator_output,
        }


@dataclass
class EssayPairwiseResult:
    iteration: int
    candidate_label: str
    reference_label: str
    winner: str
    margin: int
    reasons: list[str]
    candidate_better: bool
    raw_evaluator_output: str
    candidate_relative_score: int = 0
    candidate_side: str = ""
    reference_side: str = ""
    candidate_feedback: list[str] | None = None

    def summary_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "candidate_label": self.candidate_label,
            "reference_label": self.reference_label,
            "winner": self.winner,
            "margin": self.margin,
            "candidate_relative_score": self.candidate_relative_score,
            "candidate_side": self.candidate_side,
            "reference_side": self.reference_side,
            "reasons": self.reasons,
            "candidate_feedback": self.candidate_feedback or [],
            "candidate_better": self.candidate_better,
            "raw_evaluator_output": self.raw_evaluator_output,
        }


def count_words(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def render_essay_prompt(task: EssayTask, prompt_template: str) -> str:
    # Literal replacement instead of str.format: optimizer-proposed templates are
    # LLM output and may contain stray braces, which would raise KeyError under
    # .format and kill the run mid-loop.
    return (
        prompt_template
        .replace("{topic}", task.topic)
        .replace("{target_words}", str(task.target_words))
        .replace("{audience}", task.audience)
        .replace("{rubric}", task.rubric)
        .replace("{source_context}", task.source_context)
    )


def json_from_text(text: str) -> dict[str, Any]:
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
        raise ValueError(f"No JSON object found in model response: {text[:500]}")
    return json.loads(match.group(0))


def make_web_search_tool(
    *,
    max_uses: int = 3,
    tool_type: str = "web_search_20250305",
) -> dict[str, Any]:
    """
    Anthropic server-side web_search tool definition.

    The basic `web_search_20250305` version is the most conservative default.
    Newer versions such as `web_search_20260318` add response-inclusion controls
    and dynamic filtering, but may have narrower model/tool prerequisites.
    """
    return {
        "type": tool_type,
        "name": "web_search",
        "max_uses": max_uses,
    }


def build_web_research_context(
    *,
    topic: str,
    audience: str,
    target_words: int,
    research_llm: ClaudeLLM,
    max_uses: int = 3,
    tool_type: str = "web_search_20250305",
    max_tokens: int = 2400,
) -> str:
    """
    Use a web-search-capable Claude model to produce a compact research brief.

    Haiku does not need direct web-search access in this design. Instead, this
    function produces a logged source brief that is inserted into Haiku's normal
    source_context field. That keeps experiments reproducible: every essay can be
    traced back to the exact brief shown to the writer.
    """
    prompt = f"""Research the topic below using web search, then produce a concise source brief for another model that will write a {target_words}-word essay.

Topic: {topic}
Audience: {audience}

Return only the brief, not the essay.

Brief requirements:
- Include 5-10 bullet points of factual context, concrete examples, or current developments relevant to the topic.
- Include source names and URLs inline where possible.
- Prefer primary or high-quality sources.
- Flag uncertainty or disagreement between sources.
- Do not pad the brief with generic background.
"""

    return research_llm.complete(
        [
            {
                "role": "system",
                "content": "You are a careful web research assistant. Use web search for current or external facts. Be concise and source-grounded.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=None,
        max_tokens=max_tokens,
        tools=[make_web_search_tool(max_uses=max_uses, tool_type=tool_type)],
    ).strip()


def generate_essay(
    *,
    task: EssayTask,
    writer_llm: ClaudeLLM,
    prompt_template: str,
    temperature: float | None = 0.7,
) -> str:
    prompt = render_essay_prompt(task, prompt_template)
    system = "You are a skilled essay writer. Follow the user's requested prompt exactly."

    return writer_llm.complete(
        [
            {
                "role": "system",
                "content": system,
            },
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max(1600, int(task.target_words * 4.0)),
    ).strip()


class OpusEssayEvaluator:
    def __init__(self, llm: ClaudeLLM):
        self.llm = llm

    def evaluate(
        self,
        *,
        task: EssayTask,
        prompt_template: str,
        essay: str,
        iteration: int,
    ) -> EssayEvalResult:
        words = count_words(essay)
        evaluator_prompt = f"""Evaluate this essay as a strict but fair writing judge.

Evaluate this essay independently. Do not assume access to prior drafts or prior evaluations. Score only the essay shown here. Do not infer who wrote it.

Topic:
{task.topic}

Audience:
{task.audience}

Target word count: {task.target_words}
Actual word count: {words}

Rubric:
{task.rubric}

Source context available to the writer:
{task.source_context}

Essay:
{essay}

Return valid JSON only with this schema:
{{
  "score": number from 0 to 100,
  "subscores": {{
    "thesis_focus": number from 0 to 100,
    "organization": number from 0 to 100,
    "evidence_specificity": number from 0 to 100,
    "style": number from 0 to 100,
    "topic_fit": number from 0 to 100,
    "length_control": number from 0 to 100,
    "source_use": number from 0 to 100
  }},
  "strengths": ["..."],
  "weaknesses": ["..."],
  "revision_advice": "specific advice for improving the next prompt/template"
}}

Judge the essay, not the prompt. Penalize generic filler, weak structure, factual overreach, poor use of provided source context, and major length misses.

Use the whole scale. A competent but generic essay should usually be 70-80, not 85-90. Reserve 90+ for essays that would stand out among strong submissions. If the essay is merely polished but predictable, score it below 85. Identify at least one concrete weakness unless the essay is truly exceptional."""

        raw = self.llm.complete(
            [
                {
                    "role": "system",
                    "content": "You are an exacting essay evaluator. Return valid JSON only.",
                },
                {"role": "user", "content": evaluator_prompt},
            ],
            temperature=None,
            max_tokens=1400,
        )

        data = json_from_text(raw)
        score = float(data.get("score", 0.0))
        score = max(0.0, min(100.0, score))

        subscores_raw = data.get("subscores", {}) or {}
        subscores = {str(k): float(v) for k, v in subscores_raw.items() if isinstance(v, (int, float))}

        return EssayEvalResult(
            iteration=iteration,
            prompt_template=prompt_template,
            essay=essay,
            score=score,
            word_count=words,
            subscores=subscores,
            strengths=[str(x) for x in data.get("strengths", [])],
            weaknesses=[str(x) for x in data.get("weaknesses", [])],
            revision_advice=str(data.get("revision_advice", "")),
            raw_evaluator_output=raw,
        )


    def compare(
        self,
        *,
        task: EssayTask,
        candidate_essay: str,
        reference_essay: str,
        iteration: int,
        candidate_label: str = "candidate",
        reference_label: str = "reference",
    ) -> EssayPairwiseResult:
        """
        Blind pairwise comparison between a candidate essay and a reference essay.

        The evaluator sees anonymized Essay A / Essay B, and the order is
        deterministically randomized from the labels + iteration. This is useful
        when the reference is an Opus baseline: Opus should not be told which essay
        it wrote.
        """
        candidate_words = count_words(candidate_essay)
        reference_words = count_words(reference_essay)

        rng = random.Random(f"{iteration}|{candidate_label}|{reference_label}|{candidate_words}|{reference_words}")
        candidate_is_a = rng.random() < 0.5

        if candidate_is_a:
            essay_a = candidate_essay
            essay_b = reference_essay
            essay_a_words = candidate_words
            essay_b_words = reference_words
            candidate_side = "A"
            reference_side = "B"
        else:
            essay_a = reference_essay
            essay_b = candidate_essay
            essay_a_words = reference_words
            essay_b_words = candidate_words
            candidate_side = "B"
            reference_side = "A"

        prompt = f"""Compare two anonymized essays for the same assignment.

Judge independently. Do not infer or favor either author. The essays are intentionally anonymized.
Choose the better essay for the stated topic, audience, source context, and target word count.

Topic:
{task.topic}

Audience:
{task.audience}

Target word count: {task.target_words}

Rubric:
{task.rubric}

Source context available to both writers:
{task.source_context}

Essay A word count: {essay_a_words}
Essay A:
{essay_a}

Essay B word count: {essay_b_words}
Essay B:
{essay_b}

Return valid JSON only with this schema:
{{
  "winner": "A" | "B" | "tie",
  "margin": integer from 0 to 3,
  "reasons": ["specific reason 1", "specific reason 2"],
  "candidate_feedback": ["specific advice for improving the candidate essay"]
}}

Margin scale:
0 = indistinguishable or tie
1 = slight preference
2 = clear preference
3 = decisive preference

Prefer pairwise discrimination over politeness. If both essays are decent, still choose the one that better satisfies the assignment unless they are genuinely indistinguishable."""

        raw = self.llm.complete(
            [
                {
                    "role": "system",
                    "content": "You are a strict comparative essay judge. Return valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=None,
            max_tokens=900,
        )

        data = json_from_text(raw)
        raw_winner = str(data.get("winner", "tie")).strip().lower()

        # Support both the new blind A/B schema and older candidate/reference outputs.
        if raw_winner in {"a", "essay a"}:
            winner_side = "A"
        elif raw_winner in {"b", "essay b"}:
            winner_side = "B"
        elif raw_winner in {"candidate"}:
            winner_side = candidate_side
        elif raw_winner in {"reference"}:
            winner_side = reference_side
        else:
            winner_side = "tie"

        try:
            margin = int(data.get("margin", 0))
        except Exception:
            margin = 0
        margin = max(0, min(3, margin))

        if winner_side == candidate_side:
            winner = "candidate"
            candidate_better = True
            candidate_relative_score = margin
        elif winner_side == reference_side:
            winner = "reference"
            candidate_better = False
            candidate_relative_score = -margin
        else:
            winner = "tie"
            candidate_better = False
            candidate_relative_score = 0
            margin = 0

        return EssayPairwiseResult(
            iteration=iteration,
            candidate_label=candidate_label,
            reference_label=reference_label,
            winner=winner,
            margin=margin,
            reasons=[str(x) for x in data.get("reasons", [])],
            candidate_better=candidate_better,
            raw_evaluator_output=raw,
            candidate_relative_score=candidate_relative_score,
            candidate_side=candidate_side,
            reference_side=reference_side,
            candidate_feedback=[str(x) for x in data.get("candidate_feedback", [])],
        )



class EssayPromptOptimizer:
    def __init__(self, llm: ClaudeLLM):
        self.llm = llm

    def propose_next(
        self,
        *,
        task: EssayTask,
        current_result: EssayEvalResult,
        history: list[dict[str, Any]],
    ) -> tuple[str, str]:
        history_brief = [
            {
                "iteration": h["iteration"],
                "score": h["score"],
                "word_count": h["word_count"],
                "subscores": h.get("subscores", {}),
                "weaknesses": h.get("weaknesses", []),
                "revision_advice": h.get("revision_advice", ""),
                "relative_to_opus_baseline": h.get("relative_to_opus_baseline"),
                "pairwise_against_opus_baseline": h.get("pairwise_against_opus_baseline", {}),
            }
            for h in history[-5:]
        ]

        optimizer_prompt = f"""You are optimizing a writer prompt template for Claude Haiku.

The writer must produce a short essay. Claude Opus evaluated the latest essay and gave feedback.

Topic: {task.topic}
Audience: {task.audience}
Target words: {task.target_words}
Source context was provided: {task.source_context != 'No external source context provided.'}

Current writer prompt template:
{current_result.prompt_template}

Latest score: {current_result.score:.1f}/100
Latest word count: {current_result.word_count}
Latest strengths: {json.dumps(current_result.strengths, ensure_ascii=False)}
Latest weaknesses: {json.dumps(current_result.weaknesses, ensure_ascii=False)}
Latest revision advice: {current_result.revision_advice}

Recent history:
{json.dumps(history_brief, indent=2, ensure_ascii=False)}

Propose ONE revised writer prompt template.

Rules:
- The template must include {{topic}}, {{target_words}}, {{audience}}, and {{source_context}}.
- The prompt should cause the writer to return only the essay text.
- Make the smallest useful change based on the evaluator feedback.
- Do not overfit by hardcoding the exact essay text.
- If source context is available, encourage accurate use of it. If it is not available, do not ask for citations.
- Return valid JSON only with keys "rationale" and "prompt_template"."""

        raw = self.llm.complete(
            [
                {
                    "role": "system",
                    "content": "You are a rigorous prompt optimization agent. Return valid JSON only.",
                },
                {"role": "user", "content": optimizer_prompt},
            ],
            temperature=0.7,
            max_tokens=1600,
        )
        data = json_from_text(raw)
        prompt_template = str(data["prompt_template"])
        for required in ("{topic}", "{target_words}", "{audience}", "{source_context}"):
            if required not in prompt_template:
                raise ValueError(f"Optimizer returned a prompt_template missing {required}")
        return prompt_template, str(data.get("rationale", ""))
