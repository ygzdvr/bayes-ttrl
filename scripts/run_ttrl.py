"""Unified CLI runner for all Bayes-TTRL experiments (Exps 2, 3, 4, 5, 6)."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.bayes_posterior import BayesPosteriorConfig
from src.lora_ensemble import LoRAEnsembleConfig
from src.trainer import RunConfig, run_ttrl_experiment


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run a Bayes-TTRL or baseline TTRL experiment.")
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument(
        "--method",
        type=str,
        required=True,
        choices=[
            "base",
            "vanilla_ttrl",
            "drgrpo_ttrl",
            "scrl",
            "legacy_entropy",
            "csc_entropy",
            "csc_snr",
            "pc_drdpo",
            "bayes_ttrl",
            "oracle_rl",
        ],
    )
    p.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-Math-1.5B")
    p.add_argument("--dataset", type=str, default="math500")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--eval_ood_datasets", type=str, nargs="*", default=[])
    p.add_argument("--seed", type=int, default=42)

    # Rollout / training
    p.add_argument("--num_rollouts", type=int, default=32)
    p.add_argument("--eval_num_rollouts", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--eval_temperature", type=float, default=0.8)
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--max_model_len", type=int, default=4096)
    p.add_argument("--vllm_gpu_mem_util", type=float, default=0.42)
    p.add_argument("--particle_temp_jitter", type=float, default=0.10)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--eval_every_epochs", type=int, default=2)
    p.add_argument("--score_micro_batch_size", type=int, default=8)

    # LoRA & optimization
    p.add_argument("--num_particles", type=int, default=None)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--beta_kl", type=float, default=0.01)
    p.add_argument("--use_rolling_ref", action="store_true")
    p.add_argument("--lambda_w_base", type=float, default=1e-4)
    p.add_argument("--anchor_noise_std", type=float, default=1e-3)
    p.add_argument("--no_bootstrap_weights", action="store_true")
    p.add_argument("--train_micro_batch_size", type=int, default=12)
    p.add_argument("--no_grad_ckpt", action="store_true")

    # Bayesian posterior (default: exact Beta-PYP EPPF + hinged correlation + neg_entropy EM)
    p.add_argument("--prior_type", type=str, default="beta_pyp_eppf")
    p.add_argument("--a_theta", type=float, default=1.0)
    p.add_argument("--b_theta", type=float, default=1.5)
    p.add_argument("--alpha_e", type=float, default=2.0)
    p.add_argument("--d_e", type=float, default=0.50)
    p.add_argument("--temper_bf", type=float, default=0.70)
    p.add_argument("--log_prior_perp", type=float, default=1.0)
    p.add_argument("--pyp_alpha", type=float, default=2.0)
    p.add_argument("--pyp_d", type=float, default=0.50)
    p.add_argument("--mcq_alpha", type=float, default=2.0)
    p.add_argument("--corr_mode", type=str, default="ngram_jaccard")
    p.add_argument("--corr_style", type=str, default="hinged_log")
    p.add_argument("--gamma_corr", type=float, default=0.40)
    p.add_argument("--corr_hinge", type=float, default=0.30)
    p.add_argument("--no_quality_likelihood", action="store_true")
    p.add_argument("--quality_signal", type=str, default="neg_entropy")
    p.add_argument("--quality_norm", type=str, default="global")
    p.add_argument("--tau_likelihood", type=float, default=0.35)
    p.add_argument("--rho_prompt_quality", type=float, default=0.25)
    p.add_argument("--delta_fmt", type=float, default=0.10)
    p.add_argument("--adv_scale", type=float, default=2.0)

    # Ablations & guard
    p.add_argument("--paired_streams", action="store_true")
    p.add_argument("--reinforcement", choices=["posterior", "unit", "matched", "frequency"], default="posterior")
    p.add_argument("--legacy_mcq", action="store_true", help="Replay historical floor for MCQ scores")
    p.add_argument("--ablate_std_div", action="store_true")
    p.add_argument("--ablate_raw_maj_deploy", action="store_true")
    p.add_argument("--enable_stopping_guard", action="store_true")
    p.add_argument("--stop_early_halt", action="store_true")
    p.add_argument("--stop_patience", type=int, default=3)
    p.add_argument("--stop_min_epochs", type=int, default=2)
    p.add_argument("--save_final_adapters", action="store_true")
    return p


def main():
    args = build_parser().parse_args()

    # Default M=4 for bayes_ttrl, M=1 for single-model baselines unless overridden
    if args.num_particles is None:
        num_particles = 4 if args.method == "bayes_ttrl" else 1
    else:
        num_particles = args.num_particles

    lora_cfg = LoRAEnsembleConfig(
        num_particles=num_particles,
        rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lr=args.lr,
        beta_kl=args.beta_kl,
        use_rolling_ref=args.use_rolling_ref or (args.method == "pc_drdpo"),
        lambda_w_base=args.lambda_w_base if args.method == "bayes_ttrl" else 0.0,
        anchor_noise_std=args.anchor_noise_std if num_particles > 1 else 0.0,
        use_bootstrap_weights=(not args.no_bootstrap_weights) and (num_particles > 1),
        train_micro_batch_size=args.train_micro_batch_size,
        use_grad_checkpointing=not args.no_grad_ckpt,
    )

    post_cfg = BayesPosteriorConfig(
        prior_type=args.prior_type,
        a_theta=args.a_theta,
        legacy_mcq=args.legacy_mcq,
        b_theta=args.b_theta,
        alpha_e=args.alpha_e,
        d_e=args.d_e,
        temper_bf=args.temper_bf,
        log_prior_perp=args.log_prior_perp,
        pyp_alpha=args.pyp_alpha,
        pyp_d=args.pyp_d,
        mcq_alpha=args.mcq_alpha,
        corr_mode=args.corr_mode,
        corr_style=args.corr_style,
        gamma_corr=args.gamma_corr,
        corr_hinge=args.corr_hinge,
        use_quality_likelihood=not args.no_quality_likelihood,
        quality_signal=args.quality_signal,
        quality_norm=args.quality_norm,
        tau_likelihood=args.tau_likelihood,
        rho_prompt_quality=args.rho_prompt_quality,
    )

    run_cfg = RunConfig(
        run_name=args.run_name,
        output_dir=args.output_dir,
        method=args.method,
        seed=args.seed,
        model_name=args.model_name,
        dataset=args.dataset,
        max_samples=args.max_samples,
        eval_ood_datasets=args.eval_ood_datasets,
        num_rollouts=args.num_rollouts,
        eval_num_rollouts=args.eval_num_rollouts,
        temperature=args.temperature,
        eval_temperature=args.eval_temperature,
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
        vllm_gpu_mem_util=args.vllm_gpu_mem_util,
        particle_temp_jitter=args.particle_temp_jitter if num_particles > 1 else 0.0,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_every_epochs=args.eval_every_epochs,
        score_micro_batch_size=args.score_micro_batch_size,
        lora=lora_cfg,
        posterior=post_cfg,
        delta_fmt=args.delta_fmt,
        reinforcement=args.reinforcement,
        paired_streams=args.paired_streams,
        adv_scale=args.adv_scale,
        ablate_std_div=args.ablate_std_div,
        ablate_raw_maj_deploy=args.ablate_raw_maj_deploy,
        enable_stopping_guard=args.enable_stopping_guard,
        stop_early_halt=args.stop_early_halt,
        stop_patience=args.stop_patience,
        stop_min_epochs=args.stop_min_epochs,
        save_final_adapters=args.save_final_adapters,
    )

    run_ttrl_experiment(run_cfg)


if __name__ == "__main__":
    main()
