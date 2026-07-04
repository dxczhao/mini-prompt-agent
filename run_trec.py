from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

from prompt_agent.evaluator import DEFAULT_PROMPT_TEMPLATE, EvalResult, evaluate_prompt
from prompt_agent.llm import ClaudeHaikuLLM
from prompt_agent.logging_utils import append_jsonl, write_json, write_jsonl
from prompt_agent.optimizer import PromptOptimizer
from prompt_agent.tasks import load_trec_task


def predictions_to_rows(result: EvalResult) -> list[dict]:
    return [asdict(p) for p in result.predictions]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a minimal agentic prompt optimizer on TREC using Claude Haiku.")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--dev-size", type=int, default=100)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--label-level", choices=["coarse", "fine"], default="coarse")
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument("--target-accuracy", type=float, default=1.0)
    parser.add_argument("--eval-temperature", type=float, default=0.0)
    args = parser.parse_args()

    task = load_trec_task(
        dev_size=args.dev_size,
        test_size=args.test_size,
        seed=args.seed,
        label_level=args.label_level,
    )

    llm = ClaudeHaikuLLM()
    optimizer = PromptOptimizer(llm)

    run_dir = Path(args.run_dir or f"runs/trec_{args.label_level}_{int(time.time())}")
    run_dir.mkdir(parents=True, exist_ok=True)

    prompt = DEFAULT_PROMPT_TEMPLATE
    history: list[dict] = []
    best_result: EvalResult | None = None
    best_prompt = prompt

    print(f"Run directory: {run_dir}")
    print(f"Model: {llm.model}")
    print(f"Task: {task.name}")
    print(f"Labels: {', '.join(task.labels)}")
    print(f"Dev examples: {len(task.dev_examples)} | Test examples: {len(task.test_examples)}")

    for iteration in range(args.iterations):
        print(f"\n=== Iteration {iteration} ===")
        result = evaluate_prompt(
            task=task,
            llm=llm,
            prompt_template=prompt,
            examples=task.dev_examples,
            iteration=iteration,
            temperature=args.eval_temperature,
        )

        summary = result.summary_dict()
        history.append(summary)

        append_jsonl(run_dir / "attempts.jsonl", summary)
        write_jsonl(run_dir / f"predictions_iter_{iteration:03d}.jsonl", predictions_to_rows(result))

        print(f"Accuracy: {result.accuracy:.4f} ({len(result.failures)} failures)")
        if result.confusion_counts():
            print(f"Top confusions: {list(result.confusion_counts().items())[:5]}")

        if best_result is None or result.accuracy > best_result.accuracy:
            best_result = result
            best_prompt = prompt
            (run_dir / "best_prompt.txt").write_text(best_prompt, encoding="utf-8")

        if result.accuracy >= args.target_accuracy:
            print("Target accuracy reached.")
            break

        if iteration + 1 >= args.iterations:
            break

        # Greedy hill climbing: if this prompt regressed, revise the best prompt
        # instead of chaining off the regression. The failed attempt is still
        # visible to the optimizer through `history`.
        base_result = best_result if best_result.accuracy > result.accuracy else result

        try:
            proposal = optimizer.propose_next(
                task=task,
                current_result=base_result,
                history=history,
            )
        except Exception as exc:
            # One malformed optimizer response should not destroy the run.
            print(f"Optimizer proposal failed ({exc}); retrying once.")
            try:
                proposal = optimizer.propose_next(
                    task=task,
                    current_result=base_result,
                    history=history,
                )
            except Exception as exc2:
                print(f"Retry also failed ({exc2}); keeping current prompt.")
                continue

        append_jsonl(
            run_dir / "proposals.jsonl",
            {
                "after_iteration": iteration,
                "rationale": proposal.rationale,
                "prompt_template": proposal.prompt_template,
            },
        )

        print(f"Optimizer rationale: {proposal.rationale}")
        prompt = proposal.prompt_template

    assert best_result is not None

    print("\n=== Held-out test evaluation for best prompt ===")
    test_result = evaluate_prompt(
        task=task,
        llm=llm,
        prompt_template=best_prompt,
        examples=task.test_examples,
        iteration=-1,
        temperature=args.eval_temperature,
    )
    write_jsonl(run_dir / "predictions_test_best.jsonl", predictions_to_rows(test_result))

    final_report = {
        "model": llm.model,
        "task": task.name,
        "labels": task.labels,
        "dev_size": len(task.dev_examples),
        "test_size": len(task.test_examples),
        "best_dev_accuracy": best_result.accuracy,
        "test_accuracy": test_result.accuracy,
        "best_prompt": best_prompt,
        "run_dir": str(run_dir),
    }
    write_json(run_dir / "final_report.json", final_report)

    print(f"Best dev accuracy: {best_result.accuracy:.4f}")
    print(f"Test accuracy: {test_result.accuracy:.4f}")
    print(f"Artifacts written to: {run_dir}")


if __name__ == "__main__":
    main()
