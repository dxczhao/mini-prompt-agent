from __future__ import annotations

import argparse
import os
import re
import time
import urllib.request
from pathlib import Path

from prompt_agent.essay import (
    DEFAULT_ESSAY_PROMPT_TEMPLATE,
    EssayPromptOptimizer,
    EssayTask,
    OpusEssayEvaluator,
    build_web_research_context,
    generate_essay,
)
from prompt_agent.llm import ClaudeHaikuLLM, ClaudeOpusLLM, DEFAULT_HAIKU_MODEL, DEFAULT_OPUS_MODEL
from prompt_agent.logging_utils import append_jsonl, write_json


def _strip_html(text: str) -> str:
    text = re.sub(r"(?is)<script.*?</script>", " ", text)
    text = re.sub(r"(?is)<style.*?</style>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _read_source_files(paths: list[str]) -> list[tuple[str, str]]:
    sources: list[tuple[str, str]] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser()
        text = path.read_text(encoding="utf-8", errors="replace")
        sources.append((str(path), text))
    return sources


def _read_source_urls(urls: list[str]) -> list[tuple[str, str]]:
    sources: list[tuple[str, str]] = []
    for url in urls:
        request = urllib.request.Request(url, headers={"User-Agent": "prompt-agent/0.1"})
        with urllib.request.urlopen(request, timeout=20) as response:
            raw = response.read()
            charset = response.headers.get_content_charset() or "utf-8"
        text = raw.decode(charset, errors="replace")
        if "<html" in text[:5000].lower() or "<!doctype html" in text[:5000].lower():
            text = _strip_html(text)
        sources.append((url, text))
    return sources


def build_source_context(
    *,
    source_files: list[str],
    source_urls: list[str],
    max_source_chars: int,
) -> str:
    sources = []
    sources.extend(_read_source_files(source_files))
    sources.extend(_read_source_urls(source_urls))

    if not sources:
        return "No external source context provided."

    blocks = []
    remaining = max_source_chars
    for i, (name, text) in enumerate(sources, start=1):
        if remaining <= 0:
            break
        clean = re.sub(r"\s+", " ", text).strip()
        excerpt = clean[:remaining]
        remaining -= len(excerpt)
        blocks.append(f"[Source {i}: {name}]\n{excerpt}")

    return "\n\n".join(blocks)


def combine_source_contexts(*contexts: str) -> str:
    useful = [c.strip() for c in contexts if c and c.strip() and c.strip() != "No external source context provided."]
    if not useful:
        return "No external source context provided."
    return "\n\n".join(useful)


def run_opus_baseline(
    *,
    task: EssayTask,
    evaluator: OpusEssayEvaluator,
    opus_llm: ClaudeOpusLLM,
    prompt_template: str,
    run_dir: Path,
) -> dict:
    print("\n=== Opus baseline ===")
    essay = generate_essay(
        task=task,
        writer_llm=opus_llm,
        prompt_template=prompt_template,
        temperature=None,
    )
    result = evaluator.evaluate(
        task=task,
        prompt_template=prompt_template,
        essay=essay,
        iteration=-100,
    )
    summary = result.summary_dict()
    (run_dir / "opus_baseline_essay.txt").write_text(essay, encoding="utf-8")
    write_json(run_dir / "opus_baseline_eval.json", summary)
    print(f"Opus baseline score: {result.score:.1f}/100 | Words: {result.word_count}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Haiku essay prompt optimization with Opus as evaluator.")
    parser.add_argument("--topic", type=str, required=True)
    parser.add_argument("--target-words", type=int, default=500)
    parser.add_argument("--audience", type=str, default="an educated general reader")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--target-score", type=float, default=90.0)
    parser.add_argument("--writer-temperature", type=float, default=0.7)
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument("--source-file", action="append", default=[], help="Text/Markdown source file to include as writer context. Repeatable.")
    parser.add_argument("--source-url", action="append", default=[], help="URL to fetch and include as writer context. Repeatable; best for simple text/HTML pages.")
    parser.add_argument("--max-source-chars", type=int, default=12000)
    parser.add_argument("--enable-web-search", action="store_true", help="Use Anthropic server-side web_search to create a source brief before Haiku writes.")
    parser.add_argument("--web-search-max-uses", type=int, default=3)
    parser.add_argument("--web-search-tool-type", type=str, default="web_search_20250305", help="Anthropic web_search tool version, e.g. web_search_20250305 or web_search_20260318.")
    parser.add_argument("--research-model", type=str, default=None, help="Model used for web research. Defaults to the Opus model because Haiku may not support server-side web_search.")
    parser.add_argument("--opus-baseline", action=argparse.BooleanOptionalAction, default=True, help="Generate one Opus essay and score it with the same Opus evaluator before Haiku iterations.")
    parser.add_argument("--selection-mode", choices=["baseline", "best", "score"], default="baseline", help="How to choose the best Haiku essay. baseline compares each candidate against the fixed Opus baseline; best compares against the current best Haiku essay; score uses absolute 0-100 scores.")
    parser.add_argument("--target-relative-score", type=int, default=3, help="In baseline mode, stop once Haiku beats the Opus baseline by at least this margin on the -3..+3 relative scale.")
    args = parser.parse_args()

    haiku_model = os.environ.get("CLAUDE_HAIKU_MODEL") or os.environ.get("CLAUDE_MODEL") or DEFAULT_HAIKU_MODEL
    opus_model = os.environ.get("CLAUDE_OPUS_MODEL") or DEFAULT_OPUS_MODEL
    research_model = args.research_model or os.environ.get("CLAUDE_RESEARCH_MODEL") or opus_model

    if args.selection_mode == "baseline" and not args.opus_baseline:
        raise ValueError("--selection-mode baseline requires --opus-baseline. Either keep the baseline enabled or use --selection-mode best/score.")

    writer_llm = ClaudeHaikuLLM(model=haiku_model)
    optimizer_llm = ClaudeHaikuLLM(model=haiku_model)
    evaluator_llm = ClaudeOpusLLM(model=opus_model)
    research_llm = ClaudeOpusLLM(model=research_model)

    explicit_source_context = build_source_context(
        source_files=args.source_file,
        source_urls=args.source_url,
        max_source_chars=args.max_source_chars,
    )

    web_research_context = ""
    if args.enable_web_search:
        print("Building web research brief with Anthropic web_search...")
        web_research_context = build_web_research_context(
            topic=args.topic,
            audience=args.audience,
            target_words=args.target_words,
            research_llm=research_llm,
            max_uses=args.web_search_max_uses,
            tool_type=args.web_search_tool_type,
        )

    source_context = combine_source_contexts(explicit_source_context, web_research_context)

    task = EssayTask(
        topic=args.topic,
        target_words=args.target_words,
        audience=args.audience,
        source_context=source_context,
    )

    safe_name = "".join(c.lower() if c.isalnum() else "-" for c in args.topic[:60]).strip("-") or "essay"
    run_dir = Path(args.run_dir or f"runs/essay_{safe_name}_{int(time.time())}")
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "source_context.txt").write_text(task.source_context, encoding="utf-8")
    if web_research_context:
        (run_dir / "web_research_context.txt").write_text(web_research_context, encoding="utf-8")

    prompt_template = DEFAULT_ESSAY_PROMPT_TEMPLATE
    optimizer = EssayPromptOptimizer(optimizer_llm)
    evaluator = OpusEssayEvaluator(evaluator_llm)

    history: list[dict] = []
    best_summary: dict | None = None
    best_essay: str | None = None
    best_result = None  # EssayEvalResult of the current best essay
    best_prompt = prompt_template
    opus_baseline_summary: dict | None = None

    print(f"Run directory: {run_dir}")
    print(f"Writer/optimizer model: {haiku_model}")
    print(f"Evaluator model: {opus_model}")
    print(f"Research model: {research_model}")
    print(f"Topic: {task.topic}")
    print(f"External source context: {'yes' if task.source_context != 'No external source context provided.' else 'no'}")
    print(f"Web search: {'enabled' if args.enable_web_search else 'disabled'}")
    print(f"Selection mode: {args.selection_mode}")

    if args.opus_baseline:
        opus_baseline_summary = run_opus_baseline(
            task=task,
            evaluator=evaluator,
            opus_llm=evaluator_llm,
            prompt_template=prompt_template,
            run_dir=run_dir,
        )

    for iteration in range(args.iterations):
        print(f"\n=== Iteration {iteration} ===")
        essay = generate_essay(
            task=task,
            writer_llm=writer_llm,
            prompt_template=prompt_template,
            temperature=args.writer_temperature,
        )
        result = evaluator.evaluate(
            task=task,
            prompt_template=prompt_template,
            essay=essay,
            iteration=iteration,
        )
        summary = result.summary_dict()
        history.append(summary)

        (run_dir / f"essay_iter_{iteration:03d}.txt").write_text(essay, encoding="utf-8")
        (run_dir / f"prompt_iter_{iteration:03d}.txt").write_text(prompt_template, encoding="utf-8")

        print(f"Score: {result.score:.1f}/100 | Words: {result.word_count}")
        if result.weaknesses:
            print("Weaknesses:", "; ".join(result.weaknesses[:3]))
        if result.revision_advice:
            print("Revision advice:", result.revision_advice[:500])

        is_new_best = False

        if args.selection_mode == "baseline":
            assert opus_baseline_summary is not None
            baseline_pairwise = evaluator.compare(
                task=task,
                candidate_essay=essay,
                reference_essay=str(opus_baseline_summary.get("essay", "")),
                iteration=iteration,
                candidate_label=f"iteration_{iteration:03d}",
                reference_label="opus_baseline",
            )
            baseline_pairwise_summary = baseline_pairwise.summary_dict()
            baseline_pairwise_summary["candidate_score"] = result.score
            baseline_pairwise_summary["reference_score"] = opus_baseline_summary["score"]
            summary["pairwise_against_opus_baseline"] = baseline_pairwise_summary
            summary["relative_to_opus_baseline"] = baseline_pairwise.candidate_relative_score
            append_jsonl(run_dir / "pairwise_against_opus_baseline.jsonl", baseline_pairwise_summary)

            print(
                f"Pairwise vs Opus baseline: winner={baseline_pairwise.winner}, "
                f"relative={baseline_pairwise.candidate_relative_score:+d}, "
                f"candidate_better={baseline_pairwise.candidate_better}"
            )
            if baseline_pairwise.reasons:
                print("Pairwise reasons:", "; ".join(baseline_pairwise.reasons[:3]))
            if baseline_pairwise.candidate_feedback:
                print("Candidate feedback:", "; ".join(baseline_pairwise.candidate_feedback[:3]))

            if best_summary is None:
                is_new_best = True
            else:
                previous_relative = int(best_summary.get("relative_to_opus_baseline", -999))
                current_relative = int(summary.get("relative_to_opus_baseline", -999))
                is_new_best = (
                    current_relative > previous_relative
                    or (
                        current_relative == previous_relative
                        and result.score > float(best_summary["score"])
                    )
                )

        elif best_summary is None or best_essay is None:
            is_new_best = True
        elif args.selection_mode == "score":
            is_new_best = result.score > float(best_summary["score"])
        else:
            pairwise = evaluator.compare(
                task=task,
                candidate_essay=essay,
                reference_essay=best_essay,
                iteration=iteration,
                candidate_label=f"iteration_{iteration:03d}",
                reference_label="current_best",
            )
            pairwise_summary = pairwise.summary_dict()
            pairwise_summary["candidate_score"] = result.score
            pairwise_summary["reference_score"] = best_summary["score"]
            summary["pairwise_against_best"] = pairwise_summary
            append_jsonl(run_dir / "pairwise_against_best.jsonl", pairwise_summary)
            print(
                f"Pairwise vs current best: winner={pairwise.winner}, "
                f"relative={pairwise.candidate_relative_score:+d}, "
                f"candidate_better={pairwise.candidate_better}"
            )
            if pairwise.reasons:
                print("Pairwise reasons:", "; ".join(pairwise.reasons[:3]))
            is_new_best = pairwise.candidate_better

        # Log the attempt only after pairwise fields have been attached to
        # `summary`; previously attempts.jsonl always recorded
        # relative_to_opus_baseline as missing.
        append_jsonl(run_dir / "attempts.jsonl", summary)

        if is_new_best:
            best_summary = summary
            best_essay = essay
            best_prompt = prompt_template
            best_result = result
            (run_dir / "best_essay.txt").write_text(essay, encoding="utf-8")
            (run_dir / "best_prompt.txt").write_text(best_prompt, encoding="utf-8")

        if args.selection_mode == "score" and result.score >= args.target_score:
            print("Target score reached.")
            break

        if args.selection_mode == "baseline" and int(summary.get("relative_to_opus_baseline", -999)) >= args.target_relative_score:
            print("Target relative-to-baseline score reached.")
            break

        if iteration + 1 >= args.iterations:
            break

        # Greedy hill climbing: if this candidate was not a new best, revise the
        # best prompt instead of chaining off the regression. The failed
        # attempt's feedback is still visible to the optimizer through
        # `history` (weaknesses, revision advice, pairwise result).
        base_result = result if is_new_best or best_result is None else best_result

        try:
            next_prompt, rationale = optimizer.propose_next(
                task=task,
                current_result=base_result,
                history=history,
            )
        except Exception as exc:
            # One malformed optimizer response should not destroy the run.
            print(f"Optimizer proposal failed ({exc}); keeping current prompt.")
            continue

        append_jsonl(
            run_dir / "proposals.jsonl",
            {
                "after_iteration": iteration,
                "rationale": rationale,
                "prompt_template": next_prompt,
            },
        )
        print("Optimizer rationale:", rationale)
        prompt_template = next_prompt

    assert best_summary is not None
    assert best_essay is not None

    haiku_vs_opus_baseline = None
    if opus_baseline_summary:
        if args.selection_mode == "baseline" and best_summary.get("pairwise_against_opus_baseline"):
            haiku_vs_opus_baseline = best_summary["pairwise_against_opus_baseline"]
            write_json(run_dir / "best_haiku_vs_opus_baseline_pairwise.json", haiku_vs_opus_baseline)
        else:
            print("\n=== Best Haiku vs Opus baseline, pairwise ===")
            baseline_pairwise = evaluator.compare(
                task=task,
                candidate_essay=best_essay,
                reference_essay=str(opus_baseline_summary.get("essay", "")),
                iteration=-200,
                candidate_label="best_haiku",
                reference_label="opus_baseline",
            )
            haiku_vs_opus_baseline = baseline_pairwise.summary_dict()
            write_json(run_dir / "best_haiku_vs_opus_baseline_pairwise.json", haiku_vs_opus_baseline)

        print(
            f"Best Haiku vs Opus baseline: winner={haiku_vs_opus_baseline.get('winner')}, "
            f"relative={int(haiku_vs_opus_baseline.get('candidate_relative_score', 0)):+d}, "
            f"candidate_better={haiku_vs_opus_baseline.get('candidate_better')}"
        )

    report = {
        "task_type": "essay_generation",
        "topic": task.topic,
        "target_words": task.target_words,
        "audience": task.audience,
        "writer_model": haiku_model,
        "optimizer_model": haiku_model,
        "evaluator_model": opus_model,
        "research_model": research_model,
        "selection_mode": args.selection_mode,
        "best_score": best_summary["score"],
        "best_word_count": best_summary["word_count"],
        "best_relative_to_opus_baseline": best_summary.get("relative_to_opus_baseline"),
        "best_prompt": best_prompt,
        "opus_baseline": opus_baseline_summary,
        "haiku_vs_opus_baseline_pairwise": haiku_vs_opus_baseline,
        "source_files": args.source_file,
        "source_urls": args.source_url,
        "enable_web_search": args.enable_web_search,
        "web_search_tool_type": args.web_search_tool_type,
        "web_search_max_uses": args.web_search_max_uses,
        "run_dir": str(run_dir),
    }
    write_json(run_dir / "final_report.json", report)
    print(f"\nBest Haiku diagnostic score: {best_summary['score']:.1f}/100")
    if best_summary.get("relative_to_opus_baseline") is not None:
        print(f"Best Haiku relative to Opus baseline: {int(best_summary['relative_to_opus_baseline']):+d}")
    if opus_baseline_summary:
        print(f"Opus baseline score: {opus_baseline_summary['score']:.1f}/100")
    print(f"Artifacts written to: {run_dir}")


if __name__ == "__main__":
    main()
