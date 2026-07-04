# Tiny Agentic Prompt Optimizer for Claude

This repo contains two agentic loops based on Anthropic Claude:

1. **TREC classification prompt optimizer**
   - Claude Haiku classifies labeled examples.
   - Claude Haiku proposes prompt revisions from failures.
   - Accuracy is computed against known labels.

2. **Essay-writing prompt optimizer**
   - Claude Haiku writes a short essay, approximately 500 words by default.
   - Claude Opus evaluates the essay with a JSON rubric.
   - Claude Haiku revises the writer prompt based on Opus feedback.

The code is intentionally minimal for clarity

## Repo layout

```text
run_trec.py                    TREC classification loop
run_essay.py                   Haiku writer + Opus evaluator essay loop
prompt_agent/llm.py            Anthropic Messages API wrapper
prompt_agent/tasks.py          Generic classification task + TREC loader
prompt_agent/evaluator.py      Classification evaluator
prompt_agent/optimizer.py      Classification prompt optimizer
prompt_agent/essay.py          Essay task, evaluator, and prompt optimizer
prompt_agent/logging_utils.py  JSON/JSONL helpers
requirements.txt               Python dependencies
.env.example                   Environment variable template
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configure

```bash
export ANTHROPIC_API_KEY="..."
export CLAUDE_HAIKU_MODEL="claude-haiku-4-5"
export CLAUDE_OPUS_MODEL="claude-opus-4-8"
```

## Run the TREC classification loop

```bash
python run_trec.py --iterations 10 --dev-size 100 --test-size 200
```

TREC outputs are written under `runs/trec_*`:

```text
attempts.jsonl
proposals.jsonl
predictions_iter_000.jsonl
predictions_test_best.jsonl
best_prompt.txt
final_report.json
```

## Run the essay loop

```bash
python run_essay.py \
  --topic "Who is the greatest soccer player of all time?" \
  --iterations 5 \
  --target-words 500
```

Essay outputs are written under `runs/essay_*`:

```text
attempts.jsonl
proposals.jsonl
essay_iter_000.txt
prompt_iter_000.txt
best_essay.txt
best_prompt.txt
final_report.json
```

## Architecture

This is a simple generation-evaluation-revision loop which can use numeric feedback (TREC classification accuracy) or a most sophisticated model feedback (Opus vs. Haiku).

```text
prompt/template
  -> generate candidate output
  -> evaluate candidate output
  -> record attempt
  -> propose prompt revision
  -> repeat
```