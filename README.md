# qwen-text2sql-grpo

Reinforcement-learning a small local model (Qwen3-4B) to write SQL, with GRPO and optional distillation from Claude.

## Text-to-SQL (`t2s/`, `scripts/sql/`)

The model reads a database schema and a question, writes a short `<reasoning>` (the tables it needs and a plan) and a
`<sql>` query. Queries are scored by **running them**, not by comparing text:

- **Execution accuracy**: the query's result matches the reference query's result on the original Spider database.
- **Test-suite accuracy** (main metric): it also matches on 3 altered copies of each database (random rows deleted,
  foreign keys kept consistent), which catches queries that are right only by coincidence.

Queries run read-only, with a time limit. Results are compared as multisets, allowing columns in a different order,
and row order matters only when the reference uses `ORDER BY`.

### Results so far (Spider dev, 1,034 questions, greedy decoding)

| Model | Test-suite acc. | Execution acc. | SQL errors |
|---|---|---|---|
| Qwen3-4B, untrained | 67.2% | 68.6% | 3.1% |
| + GRPO, 200 steps (no teacher) | **74.3%** | 75.7% | 3.0% |

The GRPO model is right on 103 questions the base model missed and wrong on 30 it had right (sign test p ≈ 1e-10).
The run took about 1 h 45 min on one H100 on Modal.

### Pipeline

| Step | Script |
|---|---|
| Prepare Spider, build the altered database copies | `scripts/sql/00_prepare.py` |
| Teacher answers from Claude (Message Batches), keep only verified ones | `scripts/sql/01_teacher.py` |
| SFT on the teacher answers (LoRA) | `scripts/03_train_sft.py` |
| Keep training questions the model sometimes (not always) gets right | `scripts/sql/03_rl_filter.py` |
| GRPO with an execution reward (TRL + vLLM) | `scripts/sql/04_train_grpo.py` |
| Evaluate | `scripts/sql/05_evaluate.py` |
| Comparison table | `scripts/sql/06_report.py` |
| Re-score saved answers without generating again | `scripts/sql/07_rescore.py` |

Rewards: +1 correct result, 0 wrong, −0.5 SQL error or broken format, +0.1 for the right format. Optional step rewards
(`--steps`) add small credit for naming the right tables and for SQL that is valid against the schema. They are capped,
so a correct answer always scores higher than any wrong one.

### Running on a cloud GPU

- Modal: `modal run cloud/sql_modal.py --stages base,rl_nosft,grpo_nosft,eval_grpo_nosft --gpu H100 --extra "--max-steps 200"`
- Colab (Colab CLI): `python colab/sql_remote.py --stages ...`

Configs: `configs/sql/spider.yaml` (full run) and `configs/sql/smoke.yaml` (Qwen3-0.6B, runs on a laptop).

Data: Spider (CC BY-SA 4.0), not included. `00_prepare.py` builds `data/spider` from the extracted release.

## Know-when-to-ask router (`kwa/`, `scripts/0*.py`)

An earlier experiment in the same repo: training Qwen to choose per question whether to answer fast, think, or escalate
to a cloud model, with a reward that charges for tokens and escalations (GSM8K).

## Tests

`pip install -e '.[dev]' && pytest`
