# Bayes-TTRL

Implementation for **Bayesian Test Time Reinforcement Learning** (CPSC 5585, Yale University).

Bayes-TTRL replaces hard majority-vote rewards in test-time reinforcement learning with an open-universe Beta--Pitman--Yor answer posterior that includes an explicit missing outcome ($\perp$) for all-wrong sample batches. It removes group standard-deviation division so updates stay scaled by $s = 1 - q(\perp \mid x)$, and trains a four-adapter anchored LoRA ensemble with label-free BALD early stopping.

## Repository Layout

- `src/bayes_posterior.py`: Open-universe Beta--Pitman--Yor and multiple-choice Dirichlet posteriors, trace overlap discounting, and token-uncertainty EM weighting.
- `src/partition_model.py`: Marginal likelihood and prior sensitivity utilities.
- `src/rewards_baselines.py`: Posterior-weighted standard-deviation-free advantages and baselines (`vanilla_ttrl`, `drgrpo_ttrl`, `scrl`, `csc_entropy`, `csc_snr`, `oracle_rl`).
- `src/lora_ensemble.py`: Four-adapter anchored LoRA ensemble with per-adapter prompt bootstrapping and KL regularization.
- `src/rollout_engine.py`: Multi-LoRA vLLM rollout generation and chunked PyTorch token scoring.
- `src/stopping_guard.py`: Label-free BALD epistemic disagreement stopping monitor.
- `src/trainer.py`: Unified training, checkpointing, and evaluation loop.
- `src/data_loader.py`, `src/answer_parser.py`, `src/metrics.py`: Benchmark loading, math/MCQ answer normalization, Pass@k, Brier loss, and calibration metrics.
- `scripts/`: CLI entry points for training (`run_ttrl.py`), non-training rollout collection/analysis (`exp1_*.py`), BALD/OOD evaluation (`exp5_bald_analysis.py`), and result aggregation (`aggregate_results.py`).
- `plotting/make_figures.py`: Generates the main accuracy/Pass@32, open-universe Brier loss, and appendix diagnostic figures.
- `tests/`: Unit tests for posterior inference, Proposition 1 advantage weighting, and CPU LoRA optimizer smoke checks.

## Setup

CPU inference and unit tests:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

GPU training (PyTorch, vLLM, Transformers, PEFT):

```bash
.venv/bin/python -m pip install -r requirements-gpu.txt
```

## Running Tests

All tests run on CPU without downloading model weights or datasets:

```bash
python tests/test_core_unit.py
python tests/test_revision.py
python tests/policy_cpu.py
```

## Running Experiments

### Non-training model comparison

Collect rollouts from an untrained model and compare Majority Vote, Closed Dirichlet, Untempered Beta--PYP, and Bayes-TTRL:

```bash
python scripts/exp1_collect_rollouts.py \
  --model_name Qwen/Qwen2.5-Math-1.5B \
  --datasets amc23 aime25 math500 minerva gpqa_diamond mmlu_pro_math \
  --num_rollouts 32

python scripts/exp1_analyze_models.py --pools_root results/exp1_pools
```

### Test-time reinforcement learning

Train `bayes_ttrl` or `vanilla_ttrl` under identical sample budgets and hyperparameters:

```bash
python scripts/run_ttrl.py \
  --method bayes_ttrl \
  --model_name Qwen/Qwen2.5-Math-1.5B \
  --dataset amc23 \
  --epochs 16 \
  --num_rollouts 16 \
  --eval_num_rollouts 32 \
  --lr 1e-4 \
  --adv_scale 2.5 \
  --beta_kl 0.01 \
  --run_name amc23_bayes_s42 \
  --output_dir results/exp2/q15b/amc23/bayes_ttrl/s42
```

### Generating report figures

```bash
python plotting/make_figures.py --results-dir results --out-dir figures
```
