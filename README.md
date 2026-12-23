# ToolForge

**Execution-verified tool-use training and evaluation for small language models.**

ToolForge trains and evaluates a small open model (target: Qwen3-0.6B → 1.7B-class, QLoRA)
on tool-use tasks inside six deterministic, sandboxed mock environments. Task success is
computed from the **actual resulting environment state** — not from text similarity with a
reference answer — which makes the same verifier usable for benchmarking, rejection-sampled
SFT data, and GRPO rewards.

**Central research question:** *Can execution-verified SFT followed by GRPO improve the
task-completion accuracy of a small open model on tool-use tasks, including unseen tool
families, without an unacceptable increase in latency or inference cost?* The experiments
will determine the answer; nothing is assumed.

> **Status: all six build phases complete (code).** Foundation, evaluation
> harness, SFT data + training, GRPO, ablations/reporting, Colab notebook, and
> Streamlit demo are implemented and tested (457 CPU tests; training paths
> verified on tiny models + the real Qwen3 tokenizer). **The experiments
> themselves have not been run yet — they need your GPU — so no results are
> reported anywhere in this repository until real runs exist.**

---

## Architecture

```mermaid
flowchart LR
    subgraph Benchmark
        TB[tasks_builders.py\n192 deterministic tasks\n12 categories, 6 families] --> TJ[benchmark_v1.jsonl\nfixture + expected outcome + split]
    end
    subgraph Episode
        P[Policy\nscripted / base / SFT / SFT+GRPO] -->|one JSON action per turn| EX[Executor\nvalidate → route → execute]
        EX -->|structured observation| P
        EX <--> ENV[6 mock environments\ncalendar · email · files\ncrm · sql · todo]
    end
    TJ --> EX
    EX -->|trace + state snapshots| V[Verifier\nstate checks, not text similarity]
    TJ -->|expected outcome| V
    V -->|success, failure categories| M[Metrics / plots / reports]
    V -.->|Phase 3–4: rejection sampling + reward| TR[SFT / GRPO training]
```

## Repository layout (Phase 1)

```text
ToolForge/
├── configs/base.yaml            # env/benchmark/paths settings (strict key validation)
├── configs/evaluation.yaml      # evaluation defaults: split, repeat, generation, model
├── src/toolforge/
│   ├── config.py                # dataclass configs, YAML loading, ConfigError on typos
│   ├── schemas.py               # action grammar (+ GRAMMAR_VERSION), ToolSpec, schema validator
│   ├── timeutils.py             # date/time helpers, free-range computation (fixed simulated clock)
│   ├── registry.py              # EnvironmentRegistry + ToolRouter (multi-family episodes)
│   ├── executor.py              # episode loop: parse → validate → execute → trace, loop guard
│   ├── verifier.py              # declarative state checks, side-effect diffing, verdicts
│   ├── tasks.py                 # Task/ExpectedOutcome model, splits, leakage checks, JSONL I/O
│   ├── tasks_builders.py        # deterministic benchmark construction (templates + handwritten)
│   ├── inference.py             # policies: HuggingFace (+adapter), Random baseline, OpenAI-compatible
│   ├── metrics.py               # aggregation, Wilson + bootstrap CIs, clarification P/R/F1
│   ├── evaluation.py            # preflight, resumable runner, per-task prediction records
│   ├── benchmarking.py          # latency/throughput/token/cost measurement (labeled estimates)
│   ├── rewards.py               # verifier-backed reward components + dominance validation
│   ├── trajectories.py          # trajectory records (request, messages, verdict, reward, provenance)
│   ├── reference_solutions.py   # compiles verified action scripts from expected-outcome specs
│   ├── data_generation.py       # reference + rollout collection, rejection sampling, SFT mixing
│   ├── sft_data.py              # messages -> masked token ids (assistant-only loss), collator data
│   ├── sft.py                   # QLoRA/LoRA training on the masked data (transformers 4.5x/5.x shims)
│   ├── grpo.py                  # custom GRPO: executor rollouts, group advantages, clipped surrogate
│   ├── comparison.py            # run loading + integrity, compatibility checks, paired/McNemar, report
│   ├── plots.py                 # ablation figures from loaded artifacts only (never fabricated)
│   ├── checkpointing.py         # fingerprints, atomic metadata, resume discovery, adapter merge/export
│   ├── mcp_adapter.py           # OPTIONAL MCP server over the same envs (core never imports it)
│   └── environments/            # base.py, calendar.py, email.py, files.py, crm.py, sql.py,
│                                # todo.py, pools.py, registry.py
├── scripts/generate_tasks.py    # regenerate data/tasks/benchmark_v1.jsonl
├── scripts/evaluate.py          # evaluate any policy on any split (resumable)
├── scripts/benchmark_inference.py  # latency / throughput / token / cost measurement
├── scripts/generate_trajectories.py  # reference solutions + rejection-sampled rollouts
├── scripts/prepare_sft_data.py  # trajectories -> messages-level SFT JSONL (mix + hygiene)
├── scripts/train_sft.py         # QLoRA/LoRA training (--smoke for a 2-step stack check)
├── scripts/train_grpo.py        # GRPO on top of an SFT checkpoint (--smoke, --resume)
├── scripts/compare_models.py    # ablations: tables, paired analysis, plots, REPORT.md
├── scripts/build_colab_notebook.py  # regenerates notebooks/ToolForge_Colab.ipynb (validated)
├── scripts/export_model.py      # merge adapter into base weights (licensing noted)
├── scripts/check_train_env.py   # compatibility probe: run on the training machine first
├── scripts/validate_qwen3_serialization.py  # masking validation on the real tokenizer
├── configs/sft.yaml             # SFT settings (strict validation)
├── configs/grpo.yaml            # GRPO settings incl. reward components (strict validation)
├── notebooks/ToolForge_Colab.ipynb  # 17-section end-to-end pipeline (smoke/full modes)
├── demo/app.py + demo/core.py   # Streamlit demo (UI thin; logic headless-tested)
├── requirements-evaluation.txt  # Hugging Face inference dependencies (no direct PyTorch pin)
├── requirements-train*.txt      # backend-neutral training and optional CUDA/XPU files
├── requirements-report.txt      # matplotlib for ablation figures
├── requirements-demo.txt        # streamlit for the demo
├── tests/                       # 457 CPU-only tests (no model downloads; torch tests skip if absent)
├── data/tasks/                  # generated benchmark (JSONL + summary)
├── data/trajectories/           # collected trajectories + stats (generated)
├── data/sft/                    # tokenizer-free SFT records (generated)
└── configs, LICENSE (.env.example, requirements*.txt, pyproject.toml)
```

Deliberate deviations from the original tree: `tasks.py` + `tasks_builders.py` +
`verifier.py` + `timeutils.py` were added (benchmark content vs. plumbing separation),
task management lives in `environments/todo.py` (name collision with benchmark tasks),
and there is a single registry (`registry.py`) plus default-registration
(`environments/registry.py`). `rewards.py`, `data_generation.py`,
`checkpointing.py` and training scripts arrive in Phases 3–4.

## Installation (CPU-only core)

```bash
git clone <this repo> && cd ToolForge
python -m pip install -r requirements-dev.txt   # PyYAML + pytest
# or: python -m pip install -e ".[dev]"
```

Python ≥ 3.10. The core has **no torch/transformers dependency** — environments,
executor, verifier, and benchmark generation run on any CPU (verified on 3.11).

## Tests

```bash
python -m pytest tests/ -q          # 457 tests, CPU-only, no model downloads
                                    # (training-stack tests skip cleanly without torch)
```

Covered: schema validation and action parsing (incl. malformed-output categories),
environment determinism/isolation/reset, per-family state transitions, SQL safety
(authorizer denials, multi-statement rejection, runaway-CTE abort), executor loop
(step limit, loop guard, error feedback, context hygiene), verifier checks and
failure categories, benchmark determinism, split integrity, and leakage prevention.

## Benchmark

```bash
python scripts/generate_tasks.py --config configs/base.yaml
# -> data/tasks/benchmark_v1.jsonl (192 tasks) + benchmark_v1_summary.json
```

| Split | Tasks | Notes |
|---|---|---|
| train | 116 | excludes the held-out family entirely |
| val | 17 | hyperparameter selection only |
| test | 59 | includes all 31 `crm` (held-out family) tasks |

- **12 categories**: single-step selection (31), argument construction (25), multi-step
  workflows (28), retrieve-then-act (28), dependent actions (15), ambiguous→clarify (13),
  missing-info→no-action (9), invalid-tool bait (12), indirect reference (10), error
  recovery (11), conflicting constraints (4), impossible tasks (6).
- **6 families**: calendar (38), email (33), files (30), crm (31 — *held out from
  training*), sql (27), todo (33).
- Splits are assigned by a stable hash of `(salt, task_id)`; held-out families go
  entirely to test; every category is guaranteed ≥1 test task; `check_no_leakage` fails
  loudly on any violation. Building twice is byte-identical (tested).
- Every task embeds its **full explicit fixture**, so expected outcomes can never drift
  when generators change.

### Task record (JSONL, abbreviated)

```json
{"task_id": "tf-cal-ss-001", "family": "calendar", "category": "single_step_selection",
 "request": "Create a calendar event titled 'Project review' on 2026-03-04 from 13:00 to 14:00.",
 "fixture": {"current_date": "2026-03-02", "events": [...], ...},
 "tool_families": ["calendar"], "max_steps": 3, "split": "train",
 "expected": {"terminal_action": "final_answer", "forbid_state_changes": false,
   "checks": [{"check": "record_exists", "collection": "events",
               "where": {"title": "Project review", "date": "2026-03-04",
                          "start": "13:00", "end": "14:00", "status": "scheduled"}}]}}
```

## Action grammar (frozen — used identically in training, inference, and evaluation)

The model emits exactly one JSON object per turn:

```json
{"action": "tool_call", "tool": "calendar.create_event", "arguments": {"title": "...", "date": "2026-03-04", "start": "13:00", "end": "14:00"}}
{"action": "clarify", "question": "Which day works for you?"}
{"action": "final_answer", "content": "Done — created the event."}
```

Parsing tolerates prose around the JSON and ```` ```json ```` fences, but is strict about
structure. Failures are categorized (`invalid_json`, `unknown_action`, `missing_field`,
`field_type_error`, `unexpected_field`, `tool_name_format`) and fed back to the model as
structured error observations; they count toward the step budget and the invalid-call
metrics.

## Environments and verifier

Six deterministic mock environments with in-memory state, a fixed simulated clock
(`current_date = 2026-03-02`, never the system time), isolated per-episode instances,
JSON-serializable snapshots, and structured tool errors (`not_found`,
`invalid_argument`, `already_exists`, `ambiguous`, `unsafe_operation`, `unsupported`,
`limit_exceeded`, `unknown_tool`, `internal_error`). The SQL family enforces read-only
execution with a SQLite authorizer (writes/DDL/ATTACH/PRAGMA denied), single-statement
queries, a VM-step cap against runaway recursion, and row truncation.

The **verifier** decides success from:
1. terminal action (final_answer vs clarify vs none) against the expected behavior,
2. a forbidden-side-effect diff between initial and final state snapshots (ignoring each
   family's declared volatile keys, e.g. email `read` flags),
3. declarative checks — `record_exists/absent`, `record_count`, `field_equals`,
   `no_overlaps`, `tool_called(+arguments_match)`, `tool_not_called`,
   `answer_contains_all/any`, `invalid_calls_at_most` — where ground truth was **computed
   from the fixture at build time**,
4. step-limit / loop-guard termination.

Anti-reward-hacking properties (all tested): claiming success without acting fails;
acting when forbidden fails even with a correct answer; a no-op episode passes **zero**
of the 192 tasks; no-action tasks must also surface the missing information; the
model-visible context provably never contains expected outcomes; repeated identical
calls trigger the loop guard instead of accumulating reward. Lexical answer checks are
used only where state cannot express correctness (information retrieval, refusals) and
are documented as such.

## Evaluation (Phase 2)

One interface for every model — base, SFT adapter, SFT+GRPO adapter, or an
optional external teacher API. All policies face identical tasks, tool
definitions, step limits, initial states, and verifier rules.

```bash
# CPU smoke test, no model download (random baseline policy):
python scripts/evaluate.py --policy random --split test --limit 12 --run-name random-smoke

# Base model on the test split (needs pip install -e ".[hf]"; GPU recommended):
python scripts/evaluate.py --policy hf --model-id Qwen/Qwen3-0.6B --split test \
    --run-name base-0.6b

# Adapter checkpoint (SFT or GRPO), main-experiment model:
python scripts/evaluate.py --policy hf --model-id Qwen/Qwen3-1.7B \
    --adapter-id outputs/checkpoints/sft-final --split test

# Repeat-run variability with sampling (3 passes, per-run seeds recorded):
python scripts/evaluate.py --policy hf --do-sample --repeat 3 --split val

# Optional teacher API (only with an explicitly configured key env var):
export OPENAI_API_KEY=...   # never hardcoded, never required by the core
python scripts/evaluate.py --policy api --api-model gpt-4o-mini --split test
```

Each run writes to `outputs/eval/<run-name>/`:

- `predictions.jsonl` — per-task records: verdict, failure categories, full
  tool-call trace, initial+final environment states, token counts, timings,
  sampling seed, policy id. **Metrics recompute from this file alone**
  (`toolforge.evaluation.reaggregate`) — verified by tests.
- `metrics.json` / `metrics.csv` — aggregates (below).
- `run_config.json` — grammar version, tool-catalog fingerprints, generation
  and model settings, full config snapshot, argv.

Guarantees (all tested):

- **Preflight before compute**: every fixture loads and every check spec
  resolves before the first generation; broken tasks abort the run.
- **Schema-compatibility fingerprints**: the tool catalog + grammar version are
  hashed per run; Phase 5 comparisons refuse to diff runs with mismatched
  fingerprints.
- **Resumable**: predictions flush per task; interrupted Colab sessions resume
  by skipping completed `(task_id, run_index)` pairs. `--no-resume` refuses to
  touch an existing predictions file.
- **Policy failures are data, not silence**: exceptions become recorded
  `policy_error` episodes; error storms (>50% of tasks) abort the run instead
  of reporting infrastructure failure as model quality.

### Metrics

Reported per run (exact formulas in `src/toolforge/metrics.py`): success rate
overall / by category / by family / by difficulty / by split; **held-out family
success**; multi-step and workflow-like success; **clarification precision /
recall / F1** (tasks accepting either terminal action are excluded from the
label set); invalid-JSON rate; invalid-tool-call rate; argument-validation
failure rate; step-limit and loop-guard rates; unwanted-side-effect rate;
failure-category counts; tool calls and turns per task; completion sizes;
latency (mean/median/p95) split into policy vs. environment time;
time-to-successful-completion; token totals when the policy tracks them.

Success-rate intervals: Wilson 95% and a seeded percentile bootstrap over
tasks (`ci_type: "bootstrap_over_tasks"`). Run-to-run *training* variability is
a different quantity and will be labeled as such in Phase 5.

### Inference benchmarking

```bash
python scripts/benchmark_inference.py --policy random --n-tasks 6          # CPU smoke
python scripts/benchmark_inference.py --policy hf --model-id Qwen/Qwen3-0.6B \
    --n-tasks 12 --ttft --gpu-cost-per-hour 0.35 --hardware-label "rented T4"
```

Reports model-load time, warm-up, time-to-first-token (streaming; `null` when
the policy cannot measure it — never substituted), per-turn and per-episode
latency (median/p95 with n), throughput, peak accelerator memory (CUDA or XPU),
token totals, and cost per 1,000 tasks **only** when you
supply an hourly rate — then labeled as an estimate with its basis and
hardware string. Policy time and CPU environment time are reported separately.

### MCP adapter (optional)

`src/toolforge/mcp_adapter.py` exposes any environment family as an MCP server
over stdio, using the identical `ToolSpec` schemas and validation:

```bash
pip install "mcp>=2.0"
python -m toolforge.mcp_adapter calendar --seed 0
```

Distinction: the **internal executor** routes tool calls in-process and is the
only path used by benchmarking/training/evaluation; the **adapter** is a
compatibility surface for external MCP clients. The core package never imports
`mcp` (enforced by a subprocess test); adapter calls return the same
structured `{"ok": ..., "error": {...}}` payloads as the executor.
Developed against mcp 2.3.0 (v2 low-level API, with a v1 fallback path).

## Training data & SFT (Phase 3)

### Trajectory collection

```bash
# 1) Deterministic reference solutions (CPU, no model, ~1s):
python scripts/generate_trajectories.py --source reference
#    -> data/trajectories/reference_trainval.jsonl (133/133 verified, 100% coverage)

# 2) Self-generated rollouts with rejection sampling (GPU; base or SFT policy):
python scripts/generate_trajectories.py --source rollout --policy hf \
    --model-id Qwen/Qwen3-0.6B --samples-per-task 4 --do-sample

# 3) Optional teacher rollouts (only with an explicitly configured API key):
python scripts/generate_trajectories.py --source rollout --policy api \
    --api-model <teacher> --source-label teacher --samples-per-task 2
```

- **Reference solutions are compiled from the tasks' declarative expected
  outcomes** (`reference_solutions.py`), then executed and verifier-checked —
  only verified episodes are kept, with coverage reported per category (never
  forced). Retrieval trajectories always *observe* the answer in a tool result
  before stating it (evidence-first compilation), and multi-step flows use
  runtime-resolved placeholders (`{"$prev": "draft.id"}`) so draft→send and
  create→update chains carry real ids.
- **Rejection sampling** for model rollouts: keep verifier-passed episodes;
  stats record rejection rate, per-category rejections, and failure categories.
  A measured random-policy baseline verifies ~1.5% — reference data is the
  working seed, exactly as the spec anticipates for unaided small models.
- **Split hygiene is enforced in code**: collecting on `test` raises; the SFT
  mix refuses test-split and held-out-family (`crm`) trajectories loudly.

### SFT data preparation (tokenizer-free) and serialization

```bash
python scripts/prepare_sft_data.py \
    --trajectories data/trajectories/reference_trainval.jsonl \
    --catalog compact --max-per-task 2
# -> data/sft/sft_train.jsonl (116), sft_val.jsonl (17), sft_stats.json
```

Serialization contract (one grammar everywhere — training, inference, eval):

- Records are message lists rendered by the tokenizer's own chat template.
- **Loss on assistant tokens only.** Masking is character-offset based
  (`return_offsets_mapping`), locating each assistant message's content in the
  full render and extending to the template's end-of-turn tokens; tool
  observations, system text, and template artifacts are never supervised. A
  strict token-prefix fallback covers offset-less tokenizers and *raises*
  rather than guessing. Verified against the real Qwen3 template
  (`scripts/validate_qwen3_serialization.py`), including Qwen3's
  position-dependent empty-think injection under `enable_thinking=False`.
- Over-long samples are **dropped and counted**, never silently truncated.
- **Compact tool catalog** (`--catalog compact`, default): the full JSON
  catalog costs ~1.7k tokens/family; the compact one-line-per-tool rendering
  keeps all information at ~⅓ the size. Measured with the real Qwen3
  tokenizer on the reference set: median 1400→790 tokens/sample, >1024-token
  share 85%→35%. Checkpoints trained on compact catalogs must be evaluated
  with `evaluate.py --compact-catalog` (recorded in run metadata).

### Training

```bash
python scripts/check_train_env.py            # compatibility probe — run first
python scripts/train_sft.py --config configs/sft.yaml --smoke   # 2-step stack check
python scripts/train_sft.py --config configs/sft.yaml --use-4bit --gradient-checkpointing
python scripts/train_sft.py --config configs/sft.yaml --resume    # after an interrupted session
python scripts/export_model.py --adapter outputs/checkpoints/sft/adapter-final \
    --base-model Qwen/Qwen3-0.6B --out outputs/merged/sft-0.6b
```

- Plain `transformers.Trainer` + PEFT LoRA (r=16, α=32, all attention+MLP
  projections) + optional CUDA-only 4-bit NF4 via bitsandbytes. Neither SFT nor
  the custom verifier-backed GRPO implementation requires TRL.
- Version shims support transformers 4.5x **and** 5.x (`torch_dtype`/`dtype`,
  `evaluation_strategy`/`eval_strategy`); `check_train_env.py` reports the
  resolved backend and dtype.
- Every run writes `run_metadata.json`: settings, seeds, library versions,
  data-file fingerprints, dataset stats (incl. dropped-too-long counts),
  trainable-parameter count, final train/eval loss, resume provenance.
- 4-bit without CUDA **fails loudly** — no silent precision fallbacks.
- The full training path (load → LoRA → masked data → Trainer → checkpoint →
  resume → adapter save/reload → metadata) is tested end-to-end on a tiny
  random-weight model in CI (`tests/test_sft_integration.py`); real Qwen3 runs
  require an explicit local or cloud smoke test.

### Local Intel Arc XPU profiles

These are separate from the existing experiment configs. The starter profile
uses the 0.6B model, BF16, batch size 1, gradient accumulation 8, gradient
checkpointing, zero dataloader workers, and no 4-bit quantization. Change the
model, sequence/token limits, rollout count, and data paths in YAML to fit the
machine; SFT records dropped for exceeding `max_seq_len` remain reported.
The GRPO profile preserves the default reward weights and group size.

Install the matching PyTorch XPU build first, then the shared training stack.
PEFT/Accelerate may require Torch transitively, so verify XPU availability after
installation:

```powershell
python -m pip install -r requirements-train-xpu.txt
python scripts/check_train_env.py
```

Provide prepared trajectory/SFT data and the task benchmark, then run:

```powershell
python scripts/train_sft.py --config configs/local-sft-xpu.yaml
python scripts/train_grpo.py --config configs/local-grpo-xpu.yaml
python scripts/train_grpo.py --config configs/local-grpo-xpu.yaml --resume
python scripts/evaluate.py --config configs/local-evaluation-xpu.yaml --policy hf
```

Periodic SFT/GRPO checkpoints check available disk space before writes and
resume from the latest complete checkpoint. Benchmark reports include XPU
allocated/reserved and peak memory when the installed PyTorch backend exposes
those counters.

### Reward function (groundwork for Phase 4 GRPO)

`rewards.py` computes shaped rewards strictly from verifier verdicts:
verified success (+1.0) dominates; invalid calls, executed-call cost,
step-limit, loop-guard, wrong-clarification, and policy-error are non-positive
penalties; `format_bonus` defaults to 0 and is capped at 10% of success.
`partial_progress_reward` is also off by default; the GRPO config enables a
0.1 maximum bonus proportional to passed verifier checks on failed episodes,
and withholds it whenever the verifier detects forbidden state changes.
`RewardConfig.validate(max_steps)` **rejects configurations where the worst
successful episode could score below the best failed episode** — dominance is
enforced at startup, not hoped for. Every component is returned for logging.
Adversarial cases are unit-tested (lying final answers earn 0; repeated no-ops
can never accumulate reward).

## GRPO reinforcement learning (Phase 4)

### Implementation decision (evidence-based, per spec §9)

TRL's `GRPOTrainer` dispatches tools through
**OpenAI-style native `tool_calls`** parsed by the chat-template harness
(`_tool_call_loop` → `name(**arguments)` on stateless functions). ToolForge's
grammar is a single JSON action object inside message *content*
(`tool_call`/`clarify`/`final_answer`), and rewards require isolated per-rollout
environment execution plus final-state verification — TRL's loop would never
detect our actions, and its `reward_funcs(prompts, completions)` protocol cannot
see environment state. Adopting it would force the whole project onto
template-native tool calls, breaking the one-grammar contract across benchmark,
SFT, and evaluation. **Therefore GRPO is implemented directly**
(`src/toolforge/grpo.py`, DeepSeekMath formulation) — not a renamed SFT loop:

1. Sample `G` episodes per task from the current policy **through the same
   executor used for evaluation** (environments/verifier on CPU, GPU only
   generates/trains).
2. Reward each episode with the verifier-backed reward (`rewards.py`) — actual
   final state, never textual claims.
3. Group-relative advantages `A_g = (r_g − mean)/ (std + ε)`; zero-variance
   groups are skipped (logged), never faked.
4. Token-level clipped surrogate (`clip_eps=0.2`) over **assistant tokens only**
   (identical masking to SFT), `ppo_epochs` passes per rollout batch, optional
   KL (k3 estimator) against the **adapter-disabled base model** — no second
   model in memory.
5. Linear LR warmup then constant; AdamW; gradient clipping.

### Integrity features (all tested)

- **Independent validation**: every `eval_every` iterations the current policy
  is evaluated greedily on a fixed val-split subset through the standard
  verifier — training reward and validated accuracy are logged side by side in
  `history.jsonl`.
- **Divergence detector**: when mean training reward rises while validated
  success falls by more than `divergence_threshold`, a `DIVERGENCE WARNING` is
  logged and flagged in history — the spec's "reward improves but accuracy
  does not" case.
- Frozen base weights asserted in tests; zero-advantage groups produce
  exactly zero parameter movement; `policy_error` episodes are excluded from
  gradients; step-limit/loop-guard episodes train on the tokens up to the
  policy's last action (trailing tool observation trimmed).
- Resumable at iteration boundaries (adapter + optimizer + RNG + history),
  because Colab sessions die; checkpoints pruned to `save_total_limit`.
- Split hygiene: `GrpoSettings.validate()` refuses `split="test"`.
- Rollout stats log mean and maximum tokenized episode lengths (including
  over-limit sequences); the current generation cap is 128 tokens per turn
  while the 1,536-token episode limit remains unchanged.

### Commands

```bash
python scripts/check_train_env.py                  # backend, precision, and API probes
python scripts/train_grpo.py --config configs/grpo.yaml --smoke \
    --adapter-id outputs/checkpoints/sft/adapter-final --compact-catalog
python scripts/train_grpo.py --config configs/grpo.yaml \
    --adapter-id outputs/checkpoints/sft/adapter-final --compact-catalog
python scripts/train_grpo.py ... --resume          # after a session drop
# Independent evaluation of the result (Phase 5 compares all three checkpoints):
python scripts/evaluate.py --policy hf --model-id Qwen/Qwen3-0.6B \
    --adapter-id outputs/checkpoints/grpo/checkpoint-iter00059 --split test --compact-catalog
```

Budget note (measured mechanics, not invented speed): each iteration runs
`rollout_batch_size × num_generations` multi-turn episodes; on a T4 this is
generation-bound. Defaults (60 iterations × 2 tasks × 6 rollouts) are sized for
0.6B on a T4; watch `history.jsonl` `seconds` per iteration and scale
`total_iterations` to your session budget — resume makes long runs safe.

## Ablations & reporting (Phase 5)

```bash
# The standard three-way ablation (base vs SFT vs SFT+GRPO evaluation runs):
python scripts/compare_models.py \
    --run base=outputs/eval/base-0.6b \
    --run sft=outputs/eval/sft-0.6b \
    --run sft-grpo=outputs/eval/grpo-0.6b \
    --history sft-grpo=outputs/checkpoints/grpo/history.jsonl \
    --out reports/ablations

# Data-amount ablation: SFT trained on different trajectory subsets, compared
# the same way (--run sft-25=... --run sft-50=...); each run's metadata records
# its training-sample count.
# Repeated-training variability (independently trained runs, one config):
python scripts/compare_models.py ... --group sft=eval/sft-seed1,eval/sft-seed2
# Documentation-only preview with loud fake-data watermarking:
python scripts/compare_models.py --illustrative --out /tmp/preview
```

Outputs: `REPORT.md` (every number read from the supplied artifacts),
`comparison.json/csv`, `paired.json`, `provenance.json` (input paths + SHA-256
prefixes), and five+ figures: overall success with Wilson-95% bars, success by
category, seen vs held-out family, invalid/side-effect rates, latency-vs-success
scatter, and — when GRPO histories are supplied — **training reward vs
independently validated accuracy** with divergence warnings marked.

Hard integrity guarantees (tested):

- `metrics.json` is **re-verified against `predictions.jsonl`** on load; edited
  aggregates are refused ("tampered or stale").
- Runs must share grammar version, tool-catalog fingerprints, and split, or the
  comparison fails; `--allow-incompatible` records every violation in the report.
- Paired analysis on the task intersection with an **exact McNemar test**
  (pure-python binomial, no scipy); reports both/neither/only-A/only-B.
- CI vocabulary is explicit: per-run Wilson/bootstrap-over-tasks vs
  repeated-training std (only with `--group`), never conflated.
- Missing data → `PlotDataError`, never a padded figure. `--illustrative` mode
  is watermarked, filename-prefixed, and refuses to look like a result.
- Overlapping CIs are reported as "not statistically distinguishable" — the
  report does not claim wins the data does not support.

## Colab notebook (Phase 6)

`notebooks/ToolForge_Colab.ipynb` — a valid nbformat-4.5 notebook (generated by
`scripts/build_colab_notebook.py`, validated, every code cell checked to parse
under Python 3.11) covering all 17 required sections: GPU/disk check → repo →
pinned installs + compatibility probe → CPU tests → benchmark → base smoke →
reference trajectories → SFT data (+ real-tokenizer serialization check) → SFT
(smoke & full, `--smoke`/`--resume`) → SFT eval → GRPO smoke → GRPO full
(resumable, budget guidance from measured `history.jsonl` seconds) → test-split
evaluation of all three checkpoints with identical serialization → ablation
plots/report inline → inference benchmark (TTFT, peak memory, labeled cost) →
adapter export + artifact persistence → optional gated HF publishing (token via
`getpass`, never stored).

Properties the notebook enforces by construction: ⚠️ GPU markers on every
GPU-consuming cell; `run_if_missing()` markers so expensive stages never re-run
accidentally (`FORCE=True` to override); `RUN_MODE="smoke"|"full"` switch;
optional Google-Drive persistence (`USE_DRIVE`) with an explicit ephemeral-VM
warning otherwise; no hardcoded personal paths (env vars + Section-0 config);
no secrets by default.

## Demo (Phase 6)

```bash
pip install -r requirements-demo.txt
streamlit run demo/app.py
```

Four tabs: **Playground** (freeform requests — honestly labeled as
completion-checked only, since freeform has no ground truth), **Benchmark
tasks** (real verified tasks with per-check pass/fail, state diffs, failure
explanations, reward breakdown), **Compare checkpoints** (reference vs random
vs any loaded HF checkpoint side by side), **Tools & grammar** (schemas +
executor-vs-MCP explanation). Safety: nothing downloads at startup (HF weights
load only behind an explicit button stating the size), no secrets are read, a
permanent banner states everything is simulated, and every tab works without
trained checkpoints via the compiled reference policy. Logic lives in
`demo/core.py` (streamlit-free, 17 headless tests); `app.py` is presentation
only and executes cleanly in Streamlit bare mode (verified).

## Results

| Model | Overall success | Seen families | Held-out (crm) | Invalid-call rate | Latency/task |
|---|---|---|---|---|---|
| Qwen3-0.6B base | *pending first GPU run* | *pending* | *pending* | *pending* | *pending* |
| + SFT (QLoRA) | *pending first GPU run* | *pending* | *pending* | *pending* | *pending* |
| + SFT + GRPO | *pending first GPU run* | *pending* | *pending* | *pending* | *pending* |

No cell in this table will be filled from anything other than saved evaluation
runs (`outputs/eval/*/metrics.json` + `predictions.jsonl`). The pipeline to fill
it is fully implemented and CPU-tested; it awaits your GPU sessions
(`notebooks/ToolForge_Colab.ipynb`, Sections 6–14).

## Roadmap

- **Phase 2 — done** (evaluation harness: policies, metrics + CIs, resumable
  runner, preflight/fingerprints, benchmarking, MCP adapter).
- **Phase 3 — done** (reference-solution compiler at 100% train/val coverage,
  rejection-sampled rollouts, rewards with enforced dominance, offset-based
  assistant-only masking validated on the real Qwen3 template, compact catalog,
  QLoRA/LoRA training path tested end-to-end on a tiny model, pinned+probed
  training stack).
- **Phase 4 — done** (custom GRPO with executor-grounded rollouts, verifier
  rewards, group-relative advantages, clipped surrogate, adapter-disabled KL
  reference, independent val evaluation + divergence detector, resumable
  checkpoints; TRL incompatibility documented with evidence).
- **Phase 5 — done** (comparison harness with artifact-integrity and
  compatibility hard-checks, paired McNemar analysis, repeat-group training
  variability, publication-style plots from real files only, auto-generated
  honest REPORT.md, watermarked illustrative mode).
- **Phase 6 — done** (validated 17-section Colab notebook with smoke/full
  modes, markers, Drive persistence, and gated publishing; Streamlit demo with
  headless-tested core and no-startup-download behavior; research-report
  outline in `reports/REPORT_OUTLINE.md`).
- **Remaining work is experimental, not code**: run the pipeline on your GPU
  (notebook Sections 6–16), then fill `reports/` from real artifacts.

## Installation extras

```bash
python -m pip install -e ".[dev]"   # tests (CPU-only)
python -m pip install -e ".[hf]"    # model-backed evaluation/inference
python -m pip install -e ".[hf,training]"  # SFT/GRPO + model-backed inference
python -m pip install -e ".[mcp]"         # optional MCP adapter
```

Qwen3 needs `transformers>=4.51.0,<6.0`. PEFT and Accelerate may pull PyTorch
transitively even though it is not a direct project dependency. Install the
desired backend build first, avoid blindly upgrading dependencies, and verify
the installed version and backend afterward. Use `requirements-train-cuda.txt`
when optional bitsandbytes 4-bit CUDA quantization is needed (Linux only).

## Known limitations

### Phase 1 (foundation)

- **Lexical answer checks**: retrieval/refusal tasks verify computed ground-truth values
  by case-insensitive substring containment; a model can theoretically pass by mentioning
  a value without a correct sentence (mitigated by requesting exact values; state checks
  dominate elsewhere). Count answers can substring-collide with dates/ids (e.g. `3` in
  `2026-03-03`) — requests instruct "answer with the exact number", and Phase 2 metrics
  will report per-category results so any distortion is visible.
- **Single-turn JSON grammar**: no streaming/partial JSON; a turn that emits two JSON
  objects uses the first one.
- **Held-out family = crm only** (configurable): "unseen combinations of known tools"
  (multi-family tasks) are supported by the executor/router but not yet populated in v1
  of the benchmark; they arrive with Phase 2 evaluation slices.
- **Simulated clock**: all fixtures use a fixed `current_date`; relative-time reasoning
  ("tomorrow") is resolved at build time in requests/expectations.
- **SQL dialect**: SQLite; recursive CTEs are allowed but step-capped. The authorizer
  denies `PRAGMA`, so schema discovery goes through `list_tables`/`describe_table`.

### Phase 2 (evaluation)

- **Pretrained-model inference has not been run**: the transformers code path and
  local tiny-model XPU generation are tested without downloads. Run a small
  `--policy hf` evaluation with a local/pre-cached model before a full evaluation.
- **No batched generation**: episodes generate one turn at a time (simplest correct
  path for 0.6B on a T4; vLLM/batching is an optional later optimization and would be
  reported as a separate configuration).
- **Clarification P/R** excludes tasks whose expected terminal action is `any`
  (clarify is acceptable there), so it is computed on the labeled subset only.
- **Cost numbers** are estimates derived from measured wall time and a user-supplied
  hourly rate; no rental-GPU cost measurement exists in this workspace.
- **MCP adapter** is verified against mcp 2.3.0 in-process; the v1 fallback path is
  present but not exercised by tests (mcp<2 is not installed here).

### Phase 3 (data & SFT)

- **Pretrained Qwen3 SFT has not run in this workspace**: a tiny random-weight
  model completed a real BF16 XPU optimizer update, and serialization/masking is
  validated against the real Qwen3 *tokenizer*. Run `train_sft.py --smoke` with
  a locally available model before a full run.
- **Reference-solution quality**: compiled trajectories are verifier-optimal but
  stylistically terse (final answers are formulaic). They are a *seed* set; self/teacher
  rollouts (Phase 3 collection path) are the mechanism for more natural diversity.
- **Compact catalog** changes only the system prompt's tool-list rendering; grammar,
  action format, and tool semantics are untouched. Mixing checkpoints trained with
  different catalog renderings is flagged via run metadata — do not compare them
  without re-training (Phase 5 enforces fingerprint checks).
- At `max_seq_len=1536`, ~16% of reference samples (long SQL/evidence chains) are still
  dropped; the count is reported in every run's metadata rather than hidden.

### Phase 4 (GRPO)

- **Custom implementation, deliberately**: TRL 1.16's GRPO cannot host the ToolForge
  grammar/verifier loop (evidence in the section above and in `grpo.py`'s module
  docstring). If you prefer the TRL-native path, that is a project-wide grammar change —
  an explicit decision, not a silent one.
- **Pretrained-model GRPO has not run in this workspace**: the full loop
  (rollouts → verifier rewards → advantages → clipped updates → eval → checkpoint →
  resume) is tested on a tiny random-weight PEFT model, including an XPU rollout,
  optimizer update, checkpoint, and RNG restore.
- Rollout cost scales as `iterations × tasks × G × turns × generation`; defaults are
  sized for a T4 + 0.6B. `history.jsonl` records per-iteration seconds so you can
  project the budget after the first iterations and stop/resume freely.
- GRPO does not use vLLM-style batched generation (single-sequence `model.generate`);
  throughput is adequate at 0.6B but this is the first thing to optimize if needed.

### Phase 5 (ablations & reporting)

- Plots need `matplotlib` (`requirements-report.txt`); everything else is stdlib.
- `REPORT.md` "Next experiments" guidance is intentionally NOT auto-generated prose —
  the report lists regressions/failure modes/limitations from data and leaves
  interpretation to the author; auto-generated causal claims would be fabrication risk.
- McNemar is exact-binomial (conservative at small n); with ~59 test tasks, only large
  paired differences will reach significance — stated plainly in the report's limitations.

### Phase 6 (notebook & demo)

- The notebook is **generated + validated** (nbformat, per-cell Python-3.11 parse) but
  has not been executed on a live Colab VM from this workspace; its commands mirror the
  CLI paths that ARE tested here, and Section 3's `check_train_env.py` is the on-device
  gate before any GPU spend. Expect to report back after the first live run.
- The Streamlit UI is verified by bare-mode execution + 17 headless core tests; the
  browser experience (widget layout, session-state edge cases) should be spot-checked
  with `streamlit run demo/app.py`.
- Notebook time estimates are deliberately absent except as "measure your own" — quoting
  unmeasured GPU durations would be fabrication.

## License

Code and generated benchmark: MIT (see `LICENSE`). Base model weights are **not**
redistributed and remain under their upstream licenses; adapter publishing (Phase 6)
will document the base-model terms separately. All data is synthetic — no real emails,
files, contacts, or database contents.
