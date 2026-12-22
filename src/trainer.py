"""Unified TTRL training, evaluation, and diagnostic logging loop.

Supports:
  - All methods: base, vanilla_ttrl, drgrpo_ttrl, scrl, csc_entropy, csc_snr,
                 pc_drdpo, bayes_ttrl, oracle_rl
  - All Experiment 4 ablations (A1..A7) via clean config flags
  - Step-0 Stratum A/B/C prompt tagging for Experiment 3 long-horizon dynamics
  - Label-free agreement and disagreement guard (with simultaneous
    logging of fixed-final-epoch metrics AND selected checkpoint metrics)
  - Zero-shot OOD evaluation of saved adapters (Experiment 5)
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .answer_parser import grade_answer
from .bayes_posterior import BayesPosteriorConfig, EMState, infer_batch_posteriors
from .data_loader import PromptItem, load_benchmark
from .lora_ensemble import AnchoredLoRAEnsemble, LoRAEnsembleConfig
from .metrics import compute_bald_decomposition, evaluate_posteriors_against_gold
from .rewards_baselines import build_pc_drdpo_pairs, compute_batch_advantages
from .rollout_engine import VLLMRolloutEngine, collect_and_score_batch
from .stopping_guard import PrequentialStoppingGuard


@dataclass
class RunConfig:
    # Experiment identity
    run_name: str = "debug_run"
    output_dir: str = "results/debug_run"
    method: str = "bayes_ttrl"
    seed: int = 42

    # Model & dataset
    model_name: str = "Qwen/Qwen2.5-Math-1.5B"
    dataset: str = "math500"
    max_samples: Optional[int] = None
    eval_ood_datasets: List[str] = field(default_factory=list)

    # Rollout & decoding
    num_rollouts: int = 32
    eval_num_rollouts: int = 32
    temperature: float = 0.8
    eval_temperature: float = 0.8
    top_p: float = 0.95
    max_tokens: int = 2048
    max_model_len: int = 4096
    vllm_gpu_mem_util: float = 0.42
    particle_temp_jitter: float = 0.0  # e.g., 0.15 spreads M=4 temps around temperature

    # Training schedule
    epochs: int = 10
    batch_size: int = 16
    eval_every_epochs: int = 2
    score_micro_batch_size: int = 8

    # LoRA & optimization
    lora: LoRAEnsembleConfig = field(default_factory=LoRAEnsembleConfig)

    # Bayesian posterior
    posterior: BayesPosteriorConfig = field(default_factory=BayesPosteriorConfig)
    delta_fmt: float = 0.10
    adv_scale: float = 2.0
    reinforcement: str = "posterior"
    paired_streams: bool = False
    ablate_std_div: bool = False         # Ablation A1
    ablate_raw_maj_deploy: bool = False  # Ablation A7

    # Posterior-vote agreement guard
    enable_stopping_guard: bool = False  # if True, saves and evaluates the selected snapshot
    stop_early_halt: bool = False        # if True, halts training upon guard trigger; if False, logs stopped_ckpt & continues to full E_max!
    stop_patience: int = 3
    stop_min_epochs: int = 2
    save_final_adapters: bool = False


def _particle_temperatures(base_temp: float, M: int, jitter: float) -> Optional[List[float]]:
    if M <= 1 or jitter <= 0.0:
        return None
    offsets = np.linspace(-jitter, jitter, M)
    return [float(np.clip(base_temp + o, 0.3, 1.4)) for o in offsets]


def _tag_step0_strata(
    posteriors,
    gold_answers: Sequence[str],
    task_types: Sequence[str],
) -> Dict[str, str]:
    """Tag every prompt uid into Stratum A (true maj), B (false maj, gold in pool), C (unseen)."""
    strata: Dict[str, str] = {}
    for pr, gold, ttype in zip(posteriors, gold_answers, task_types):
        raw_maj_right = False
        gold_present = False
        if len(pr.canonical_answers) > 0:
            maj_ans = pr.canonical_answers[int(np.argmax(pr.raw_counts))]
            raw_maj_right = grade_answer(maj_ans, gold, ttype)
            gold_present = any(grade_answer(a, gold, ttype) for a in pr.canonical_answers)
        if raw_maj_right:
            strata[pr.uid] = "A"
        elif gold_present:
            strata[pr.uid] = "B"
        else:
            strata[pr.uid] = "C"
    return strata


def _compute_stratum_metrics(
    posteriors,
    extracted_lists,
    gold_answers,
    task_types,
    strata: Dict[str, str],
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for st in ("A", "B", "C"):
        idxs = [i for i, pr in enumerate(posteriors) if strata.get(pr.uid) == st]
        if not idxs:
            continue
        p1, maj_ok, bayes_ok, lockin = [], [], [], []
        for i in idxs:
            pr = posteriors[i]
            ext = extracted_lists[i]
            gold = gold_answers[i]
            tt = task_types[i]
            p1.append(sum(1 for a in ext if grade_answer(a, gold, tt)) / max(len(ext), 1))
            if len(pr.canonical_answers) > 0:
                mi = int(np.argmax(pr.raw_counts))
                maj_ok.append(1.0 if grade_answer(pr.canonical_answers[mi], gold, tt) else 0.0)
                kappa = float(pr.raw_counts[mi] / max(float(np.sum(pr.raw_counts)), 1.0))
                lockin.append(float(not maj_ok[-1] and kappa >= .95 and pr.raw_counts.sum() >= 8))
            else:
                maj_ok.append(0.0)
                lockin.append(0.0)
            bayes_ok.append(1.0 if grade_answer(pr.top_answer, gold, tt) else 0.0)

        out[f"stratum_{st}_n"] = float(len(idxs))
        out[f"stratum_{st}_pass1"] = float(np.mean(p1))
        out[f"stratum_{st}_maj_acc"] = float(np.mean(maj_ok))
        out[f"stratum_{st}_bayes_acc"] = float(np.mean(bayes_ok))
        out[f"stratum_{st}_lockin95"] = float(np.mean(lockin))
    return out


def evaluate_dataset(
    items: Sequence[PromptItem],
    tokenizer: Any,
    model_name: str,
    rollout_engine: VLLMRolloutEngine,
    peft_model: torch.nn.Module,
    device: torch.device,
    posterior_cfg: BayesPosteriorConfig,
    adapter_names: Optional[Sequence[str]],
    adapter_paths: Optional[Sequence[Optional[str]]],
    num_rollouts: int = 32,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    eval_batch_size: int = 64,
    score_micro_batch_size: int = 16,
    seed: int = 42,
    ablate_raw_maj_deploy: bool = False,
    need_old_scoring: bool = True,
    strata: Optional[Dict[str, str]] = None,
    save_per_prompt_path: Optional[str] = None,
) -> Tuple[Dict[str, float], List[Any], List[List[str]]]:
    """Run full-dataset evaluation returning metrics dict and per-prompt posteriors."""
    all_prompt_data = []
    all_pids = []
    all_extracted = []
    gold_answers = [it.gold_answer for it in items]
    task_types = [it.task_type for it in items]
    need_hid = need_old_scoring and (posterior_cfg.corr_mode in ("hidden_cosine", "hybrid"))
    # Only request vLLM logprobs when quality likelihood actually uses them!
    need_vllm_lp = need_old_scoring and (not need_hid) and posterior_cfg.use_quality_likelihood and (posterior_cfg.quality_signal != "self_certainty")

    for s0 in range(0, len(items), eval_batch_size):
        chunk = items[s0 : s0 + eval_batch_size]
        scored = collect_and_score_batch(
            items=chunk,
            tokenizer=tokenizer,
            model_name=model_name,
            rollout_engine=rollout_engine,
            peft_model=peft_model,
            device=device,
            num_samples=num_rollouts,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            adapter_names=adapter_names,
            adapter_paths=adapter_paths,
            compute_old_logprobs=(need_old_scoring and not need_vllm_lp and (need_hid or posterior_cfg.use_quality_likelihood)),
            compute_ref_logprobs=False,
            need_hidden_states=need_hid,
            use_vllm_fast_stats=need_vllm_lp,
            score_micro_batch_size=score_micro_batch_size,
            seed=seed + s0,
        )
        all_prompt_data.extend(scored.prompt_data)
        all_pids.extend(scored.particle_ids)
        all_extracted.extend([rd.extracted_answers for rd in scored.prompt_data])

    eval_cfg = posterior_cfg
    if ablate_raw_maj_deploy:
        eval_cfg = BayesPosteriorConfig(
            prior_type="raw_mv",
            corr_mode="none",
            gamma_corr=0.0,
            use_quality_likelihood=False,
            tau_likelihood=0.0,
        )

    posteriors, em_state = infer_batch_posteriors(all_prompt_data, eval_cfg)
    M = len(adapter_names) if adapter_names else 1
    metrics = evaluate_posteriors_against_gold(
        posteriors=posteriors,
        extracted_lists=all_extracted,
        gold_answers=gold_answers,
        task_types=task_types,
        particle_ids_list=all_pids,
        num_particles=M,
    )
    metrics["em_mu1"] = em_state.mu1
    metrics["em_mu0"] = em_state.mu0

    if strata is not None:
        metrics.update(_compute_stratum_metrics(posteriors, all_extracted, gold_answers, task_types, strata))

    if save_per_prompt_path is not None:
        os.makedirs(os.path.dirname(save_per_prompt_path), exist_ok=True)
        with open(save_per_prompt_path, "w") as f:
            for it, rd, pr, pids in zip(items, all_prompt_data, posteriors, all_pids):
                ht, ha, mi = compute_bald_decomposition(
                    pr.rollout_to_cluster, len(pr.canonical_answers), pids, M
                )
                rec = {
                    "uid": it.uid,
                    "gold": it.gold_answer,
                    "task_type": it.task_type,
                    "top_answer": pr.top_answer,
                    "top_prob": pr.top_prob,
                    "post_perp": pr.post_perp,
                    "raw_maj_answer": pr.canonical_answers[int(np.argmax(pr.raw_counts))] if len(pr.canonical_answers) > 0 else "INVALID",
                    "raw_kappa": float(np.max(pr.raw_counts) / max(float(np.sum(pr.raw_counts)), 1.0)) if len(pr.raw_counts) > 0 else 0.0,
                    "canonical_answers": pr.canonical_answers,
                    "num_choices": it.num_choices,
                    "cluster_ids": list(map(int, pr.rollout_to_cluster)),
                    "particle_ids": list(map(int, pids)) if pids is not None else None,
                    "entropy_by_rollout": rd.mean_entropies.tolist(),
                    "cluster_hits": [bool(grade_answer(a, it.gold_answer, it.task_type)) for a in pr.canonical_answers],
                    "raw_counts": pr.raw_counts.tolist(),
                    "eff_counts": pr.eff_counts.tolist(),
                    "post_probs": pr.post_probs.tolist(),
                    "mean_entropy": float(np.mean(rd.mean_entropies)),
                    "mean_self_certainty": float(np.mean(rd.self_certainties)),
                    "h_total": ht,
                    "h_aleatoric": ha,
                    "bald_mi": mi,
                    "epistemic_ratio": float(mi / (ht + 1e-6)),
                    "n_correct": sum(1 for a in rd.extracted_answers if grade_answer(a, it.gold_answer, it.task_type)),
                    "G": len(rd.extracted_answers),
                    "bayes_correct": int(grade_answer(pr.top_answer, it.gold_answer, it.task_type)),
                    "maj_correct": int(
                        len(pr.canonical_answers) > 0
                        and grade_answer(pr.canonical_answers[int(np.argmax(pr.raw_counts))], it.gold_answer, it.task_type)
                    ),
                }
                f.write(json.dumps(rec) + "\n")

    return metrics, posteriors, all_extracted


def run_ttrl_experiment(cfg: RunConfig) -> Dict[str, Any]:
    """Execute one complete TTRL training + evaluation run with full diagnostic logging."""
    if cfg.ablate_std_div and cfg.reinforcement != "posterior":
        raise ValueError("Use a separate arm for the normalization ablation")
    os.makedirs(cfg.output_dir, exist_ok=True)
    with open(os.path.join(cfg.output_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    t_start = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load benchmark & tokenizer
    items = load_benchmark(cfg.dataset, max_samples=cfg.max_samples, seed=42)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 2. Initialize colocated vLLM Multi-LoRA engine FIRST (so vLLM claims its fixed KV cache budget cleanly)
    enable_lora = (cfg.method != "base")
    rollout_engine = VLLMRolloutEngine(
        model_name=cfg.model_name,
        max_model_len=cfg.max_model_len,
        gpu_memory_utilization=cfg.vllm_gpu_mem_util,
        enable_lora=enable_lora,
        max_loras=max(cfg.lora.num_particles, 4),
        max_lora_rank=max(cfg.lora.rank, 32),
        dtype="bfloat16",
        seed=cfg.seed,
    )

    rollout_engine.per_prompt_seeds = cfg.paired_streams

    # 3. Initialize frozen bf16 PyTorch backbone + float32 Anchored LoRA Ensemble
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device)

    ensemble: Optional[AnchoredLoRAEnsemble] = None
    if cfg.method != "base":
        ensemble = AnchoredLoRAEnsemble(base_model, cfg.lora, seed=cfg.seed)
        actor_model = ensemble.model
    else:
        actor_model = base_model

    summary: Dict[str, Any] = {
        "run_name": cfg.run_name,
        "method": cfg.method,
        "model_name": cfg.model_name,
        "dataset": cfg.dataset,
        "seed": cfg.seed,
        "n_prompts": len(items),
        "epochs_history": [],
    }

    try:
        # Step 0 baseline evaluation & Stratum A/B/C tagging
        print(f"[{cfg.run_name}] Step-0 baseline evaluation on {cfg.dataset} ({len(items)} prompts)...", flush=True)
        step0_post_cfg = cfg.posterior if cfg.method == "bayes_ttrl" else BayesPosteriorConfig(
            prior_type="raw_mv", corr_mode="none", gamma_corr=0.0, use_quality_likelihood=False, tau_likelihood=0.0
        )
        step0_metrics, step0_post, _ = evaluate_dataset(
            items=items,
            tokenizer=tokenizer,
            model_name=cfg.model_name,
            rollout_engine=rollout_engine,
            peft_model=actor_model,
            device=device,
            posterior_cfg=step0_post_cfg,
            adapter_names=None,
            adapter_paths=None,
            num_rollouts=cfg.eval_num_rollouts,
            temperature=cfg.eval_temperature,
            top_p=cfg.top_p,
            max_tokens=cfg.max_tokens,
            score_micro_batch_size=cfg.score_micro_batch_size,
            seed=cfg.seed,
            ablate_raw_maj_deploy=cfg.ablate_raw_maj_deploy,
            need_old_scoring=(cfg.method == "bayes_ttrl") and (not cfg.ablate_raw_maj_deploy),
            save_per_prompt_path=os.path.join(cfg.output_dir, "eval_epoch0.jsonl"),
        )
        strata = _tag_step0_strata(
            step0_post, [it.gold_answer for it in items], [it.task_type for it in items]
        )
        step0_metrics["epoch"] = 0
        step0_metrics["wall_sec"] = time.time() - t_start
        summary["step0_metrics"] = step0_metrics
        summary["epochs_history"].append(step0_metrics)
        print(
            f"  [Epoch 0] pass@1={step0_metrics['pass@1']:.4f} maj@G={step0_metrics['maj@G']:.4f} "
            f"bayes@G={step0_metrics['bayes_mbr@G']:.4f} pass@G={step0_metrics['pass@G']:.4f} "
            f"ECE={step0_metrics['ece_15']:.4f} Brier={step0_metrics['brier']:.4f}",
            flush=True,
        )

        if cfg.method == "base" or cfg.epochs <= 0:
            summary["final_metrics"] = step0_metrics
            summary["total_wall_sec"] = time.time() - t_start
            with open(os.path.join(cfg.output_dir, "summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            return summary

        assert ensemble is not None
        guard = PrequentialStoppingGuard(
            beta_kl=cfg.lora.beta_kl,
            patience=cfg.stop_patience,
            min_epochs=cfg.stop_min_epochs,
        )
        best_preq_snapshot = ensemble.snapshot_to_cpu()
        stopped_snapshot = None
        stopped_epoch = None
        stop_reason = ""
        em_state: Optional[EMState] = None
        unanimous_cache: List[Any] = []
        ptemps = _particle_temperatures(cfg.temperature, ensemble.M, cfg.particle_temp_jitter)
        prev_export_dir: Optional[str] = None
        step_log_path = os.path.join(cfg.output_dir, "train_steps.jsonl")

        # For paired comparisons, keep the schedule independent of all bootstrap draws.
        bootstrap_rng = np.random.default_rng([cfg.seed, 37]) if cfg.paired_streams else rng
        global_step = 0
        for epoch in range(1, cfg.epochs + 1):
            t_ep = time.time()
            perm = rng.permutation(len(items))
            ep_audit: List[Dict[str, float]] = []
            ep_opt: List[Dict[str, float]] = []

            for b0 in range(0, len(items), cfg.batch_size):
                batch_idxs = perm[b0 : b0 + cfg.batch_size]
                batch_items = [items[int(i)] for i in batch_idxs]
                global_step += 1

                # Export current adapters for vLLM Multi-LoRA generation
                cur_export_tag = f"step_{global_step}"
                adapter_paths = ensemble.export_adapters_to_dir(rollout_engine._tmp_root, cur_export_tag)
                if prev_export_dir is not None and os.path.exists(prev_export_dir):
                    shutil.rmtree(prev_export_dir, ignore_errors=True)
                prev_export_dir = os.path.join(rollout_engine._tmp_root, cur_export_tag)

                need_hid = (cfg.method == "bayes_ttrl") and (cfg.posterior.corr_mode in ("hidden_cosine", "hybrid"))
                need_ent = (cfg.method in ("scrl", "legacy_entropy")) or (cfg.method == "bayes_ttrl" and cfg.posterior.use_quality_likelihood)
                use_vllm_fast = need_ent and cfg.method != "scrl" and (cfg.lora.ppo_epochs == 1) and (not need_hid) and (
                    cfg.method != "bayes_ttrl" or cfg.posterior.quality_signal != "self_certainty"
                )
                need_old = (cfg.method == "pc_drdpo") or (cfg.lora.ppo_epochs > 1) or (need_ent and not use_vllm_fast)
                scored = collect_and_score_batch(
                    items=batch_items,
                    tokenizer=tokenizer,
                    model_name=cfg.model_name,
                    rollout_engine=rollout_engine,
                    peft_model=ensemble.model,
                    device=device,
                    num_samples=cfg.num_rollouts,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    max_tokens=cfg.max_tokens,
                    adapter_names=ensemble.adapter_names,
                    adapter_paths=adapter_paths,
                    particle_temperatures=ptemps,
                    compute_old_logprobs=need_old,
                    compute_ref_logprobs=(cfg.method != "pc_drdpo") and (cfg.lora.beta_kl > 0.0 or cfg.enable_stopping_guard),
                    need_hidden_states=need_hid,
                    use_vllm_fast_stats=use_vllm_fast,
                    score_micro_batch_size=cfg.score_micro_batch_size,
                    seed=cfg.seed * 10000 + global_step,
                )

                # Compute Bayesian posterior (or raw counts for baselines)
                post_cfg = cfg.posterior if cfg.method == "bayes_ttrl" else BayesPosteriorConfig(
                    prior_type="raw_mv", corr_mode="none", gamma_corr=0.0, use_quality_likelihood=False, tau_likelihood=0.0
                )
                posteriors, em_state = infer_batch_posteriors(scored.prompt_data, post_cfg, init_em_state=em_state)

                # Policy update step
                golds_b = [it.gold_answer for it in batch_items]
                if cfg.method == "pc_drdpo":
                    pairs_b = [build_pc_drdpo_pairs(pr, max_pairs_per_prompt=8, rng=rng) for pr in posteriors]
                    opt_stats = ensemble.pc_drdpo_update_step(
                        scored_batch=scored,
                        pairs_per_prompt=pairs_b,
                        unanimous_cache=unanimous_cache,
                        pad_token_id=tokenizer.pad_token_id,
                        device=device,
                    )
                    audit_stats = {}
                else:
                    adv_out = compute_batch_advantages(
                        method=cfg.method,
                        batch_rollouts=scored.prompt_data,
                        posteriors=posteriors,
                        gold_answers=golds_b,
                        delta_fmt=cfg.delta_fmt,
                        ablate_std_div=cfg.ablate_std_div,
                        adv_scale=cfg.adv_scale,
                        reinforcement=cfg.reinforcement,
                    )
                    opt_stats = ensemble.rl_update_step(
                        scored_batch=scored,
                        advantages=adv_out.advantages,
                        pad_token_id=tokenizer.pad_token_id,
                        device=device,
                        rng=bootstrap_rng,
                    )
                    audit_stats = adv_out.audit_stats
                    audit_stats["train_invalid_rate"] = float(np.mean([1 - pr.valid_mask.mean() for pr in posteriors]))
                    audit_stats["train_coverage_weight"] = float(np.mean([1 - pr.post_perp for pr in posteriors]))

                # Pre-update KL to fixed pi_0 (exact from on-policy ppo_epochs==1 forward pass before opt.step!)
                mean_batch_kl = float(opt_stats.get("kl_loss", 0.0))
                guard.observe_batch_pre_update(
                    posteriors=posteriors,
                    particle_ids_list=scored.particle_ids,
                    num_particles=ensemble.M,
                    batch_mean_kl=mean_batch_kl,
                )

                ep_opt.append(opt_stats)
                if audit_stats:
                    ep_audit.append(audit_stats)

                with open(step_log_path, "a") as sf:
                    rec = {"epoch": epoch, "step": global_step, "mean_kl_pre": mean_batch_kl, **opt_stats, **audit_stats}
                    sf.write(json.dumps(rec) + "\n")

            # End-of-epoch agreement guard check
            ep_guard = guard.end_epoch(epoch)
            if guard.best_epoch == epoch:
                best_preq_snapshot = ensemble.snapshot_to_cpu()
            if cfg.enable_stopping_guard and stopped_epoch is None and ep_guard.should_stop:
                stopped_epoch = guard.best_epoch
                stop_reason = ep_guard.stop_reason
                stopped_snapshot = {
                    k: {pn: t.clone() for pn, t in v.items()} for k, v in best_preq_snapshot.items()
                }
                print(f"  [Guard Triggered @ Epoch {epoch}] {stop_reason} -> recorded rollback ckpt e*={stopped_epoch}", flush=True)

            # Periodic or final evaluation
            should_eval = (epoch % cfg.eval_every_epochs == 0) or (epoch == cfg.epochs) or (
                cfg.stop_early_halt and stopped_epoch is not None
            )
            ep_entry: Dict[str, Any] = {
                "epoch": epoch,
                "epoch_sec": time.time() - t_ep,
                "wall_sec": time.time() - t_start,
                "preq_guard": asdict(ep_guard),
                "train_opt": {k: float(np.mean([d[k] for d in ep_opt])) for k in ep_opt[0]} if ep_opt else {},
                "train_audit": {k: float(np.mean([d[k] for d in ep_audit])) for k in ep_audit[0]} if ep_audit else {},
            }

            if should_eval:
                eval_tag = f"eval_ep{epoch}"
                eval_paths = ensemble.export_adapters_to_dir(rollout_engine._tmp_root, eval_tag)
                ev_metrics, _, _ = evaluate_dataset(
                    items=items,
                    tokenizer=tokenizer,
                    model_name=cfg.model_name,
                    rollout_engine=rollout_engine,
                    peft_model=ensemble.model,
                    device=device,
                    posterior_cfg=cfg.posterior if cfg.method == "bayes_ttrl" else BayesPosteriorConfig(
                        prior_type="raw_mv", corr_mode="none", gamma_corr=0.0, use_quality_likelihood=False, tau_likelihood=0.0
                    ),
                    adapter_names=ensemble.adapter_names,
                    adapter_paths=eval_paths,
                    num_rollouts=cfg.eval_num_rollouts,
                    temperature=cfg.eval_temperature,
                    top_p=cfg.top_p,
                    max_tokens=cfg.max_tokens,
                    score_micro_batch_size=cfg.score_micro_batch_size,
                    seed=cfg.seed + epoch * 31,
                    ablate_raw_maj_deploy=cfg.ablate_raw_maj_deploy,
                    need_old_scoring=(cfg.method == "bayes_ttrl") and (not cfg.ablate_raw_maj_deploy),
                    strata=strata,
                    save_per_prompt_path=(
                        os.path.join(cfg.output_dir, f"eval_epoch{epoch}.jsonl")
                    ),
                )
                shutil.rmtree(os.path.join(rollout_engine._tmp_root, eval_tag), ignore_errors=True)
                ep_entry.update(ev_metrics)
                print(
                    f"  [Epoch {epoch:2d}/{cfg.epochs}] pass@1={ev_metrics['pass@1']:.4f} maj@G={ev_metrics['maj@G']:.4f} "
                    f"bayes@G={ev_metrics['bayes_mbr@G']:.4f} pass@G={ev_metrics['pass@G']:.4f} "
                    f"ECE={ev_metrics['ece_15']:.4f} Brier={ev_metrics['brier']:.4f} "
                    f"agreement={ep_guard.preq_log_evidence:.3f} ER={ep_guard.epistemic_ratio:.3f} "
                    f"({ep_entry['epoch_sec']:.1f}s)",
                    flush=True,
                )

            summary["epochs_history"].append(ep_entry)

            # Save intermediate summary after every epoch for crash resilience
            with open(os.path.join(cfg.output_dir, "summary.json"), "w") as f:
                json.dump(summary, f, indent=2)

            if cfg.stop_early_halt and stopped_epoch is not None:
                break

        # Record final-epoch metrics
        final_eval_entries = [e for e in summary["epochs_history"] if "pass@1" in e]
        summary["final_metrics"] = final_eval_entries[-1]

        # Evaluate the selected checkpoint with fresh draws.
        if cfg.enable_stopping_guard:
            use_snap = stopped_snapshot if stopped_snapshot is not None else best_preq_snapshot
            use_ep = stopped_epoch if stopped_epoch is not None else guard.best_epoch
            ensemble.restore_from_cpu(use_snap)
            stop_tag = "eval_preq_stopped"
            stop_paths = ensemble.export_adapters_to_dir(rollout_engine._tmp_root, stop_tag)
            stopped_metrics, _, _ = evaluate_dataset(
                items=items,
                tokenizer=tokenizer,
                model_name=cfg.model_name,
                rollout_engine=rollout_engine,
                peft_model=ensemble.model,
                device=device,
                posterior_cfg=cfg.posterior if cfg.method == "bayes_ttrl" else BayesPosteriorConfig(
                    prior_type="raw_mv", corr_mode="none", gamma_corr=0.0, use_quality_likelihood=False, tau_likelihood=0.0
                ),
                adapter_names=ensemble.adapter_names,
                adapter_paths=stop_paths,
                num_rollouts=cfg.eval_num_rollouts,
                temperature=cfg.eval_temperature,
                top_p=cfg.top_p,
                max_tokens=cfg.max_tokens,
                score_micro_batch_size=cfg.score_micro_batch_size,
                seed=cfg.seed + 9999,
                ablate_raw_maj_deploy=cfg.ablate_raw_maj_deploy,
                need_old_scoring=(cfg.method == "bayes_ttrl") and (not cfg.ablate_raw_maj_deploy),
                strata=strata,
                save_per_prompt_path=os.path.join(cfg.output_dir, "eval_preq_stopped.jsonl"),
            )
            shutil.rmtree(os.path.join(rollout_engine._tmp_root, stop_tag), ignore_errors=True)
            stopped_metrics["selected_epoch"] = use_ep
            stopped_metrics["stop_reason"] = stop_reason or f"best_preq_epoch({use_ep})"
            summary["preq_stopped_metrics"] = stopped_metrics
            print(
                f"  [Preq-Stopped @ e*={use_ep}] pass@1={stopped_metrics['pass@1']:.4f} "
                f"bayes@G={stopped_metrics['bayes_mbr@G']:.4f} ECE={stopped_metrics['ece_15']:.4f}",
                flush=True,
            )

        # Optional zero-shot OOD evaluation (Experiment 5)
        if cfg.eval_ood_datasets:
            ood_tag = "eval_ood"
            ood_paths = ensemble.export_adapters_to_dir(rollout_engine._tmp_root, ood_tag)
            summary["ood_metrics"] = {}
            for ood_ds in cfg.eval_ood_datasets:
                ood_items = load_benchmark(ood_ds, seed=42)
                print(f"[{cfg.run_name}] Zero-shot OOD eval on {ood_ds} ({len(ood_items)} prompts)...", flush=True)
                ood_m, _, _ = evaluate_dataset(
                    items=ood_items,
                    tokenizer=tokenizer,
                    model_name=cfg.model_name,
                    rollout_engine=rollout_engine,
                    peft_model=ensemble.model,
                    device=device,
                    posterior_cfg=cfg.posterior if cfg.method == "bayes_ttrl" else BayesPosteriorConfig(
                        prior_type="raw_mv", corr_mode="none", gamma_corr=0.0, use_quality_likelihood=False, tau_likelihood=0.0
                    ),
                    adapter_names=ensemble.adapter_names,
                    adapter_paths=ood_paths,
                    num_rollouts=cfg.eval_num_rollouts,
                    temperature=cfg.eval_temperature,
                    top_p=cfg.top_p,
                    max_tokens=cfg.max_tokens,
                    score_micro_batch_size=cfg.score_micro_batch_size,
                    seed=cfg.seed + 555,
                    ablate_raw_maj_deploy=cfg.ablate_raw_maj_deploy,
                    need_old_scoring=(cfg.method == "bayes_ttrl") and (not cfg.ablate_raw_maj_deploy),
                    save_per_prompt_path=os.path.join(cfg.output_dir, f"eval_ood_{ood_ds}.jsonl"),
                )
                summary["ood_metrics"][ood_ds] = ood_m
            shutil.rmtree(os.path.join(rollout_engine._tmp_root, ood_tag), ignore_errors=True)

        if cfg.save_final_adapters:
            ensemble.save_final_adapters(os.path.join(cfg.output_dir, "adapters"))

        summary["total_wall_sec"] = time.time() - t_start
        with open(os.path.join(cfg.output_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

    finally:
        rollout_engine.cleanup_tmp()

    return summary
