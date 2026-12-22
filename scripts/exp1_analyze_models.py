"""Experiment 1 Analyzer: Nested Bayesian Model Comparison (M0 -> M4) & Signal Audit.

Evaluates all completed Experiment 1 rollout pools across:
  - M0: Raw Majority Vote (plus Vanilla GRPO & SCRL reward advantage audit)
  - M1: Closed-Universe Dirichlet-Multinomial (i.i.d. counts, no unseen atom)
  - M2: Open-Universe Beta-PYP EPPF (exact competence marginalization + PYP/MCQ error EPPF)
  - M3: M2 + Hinged Correlated-Reasoning Effective Sample Size discounting
  - M4: Full Bayes-TTRL (M3 + Empirical-Bayes NIG CoT-Quality Mixture)
"""

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.bayes_posterior import (
    BayesPosteriorConfig,
    PromptRolloutData,
    infer_batch_posteriors,
    make_nested_model_config,
)
from src.metrics import evaluate_posteriors_against_gold
from src.rewards_baselines import compute_batch_advantages


def load_pool(pool_dir: str) -> Tuple[List[PromptRolloutData], List[str], List[str]]:
    records = []
    with open(os.path.join(pool_dir, "rollouts.jsonl")) as f:
        for line in f:
            records.append(json.loads(line))
    feats = np.load(os.path.join(pool_dir, "features.npz"))
    ents = feats["mean_entropies"]
    scs = feats["self_certainties"]
    if float(np.mean(scs)) < 0.0:
        scs = -scs
    mlps = feats["mean_logprobs"]
    hids = feats["hidden_states"].astype(np.float32)

    rds: List[PromptRolloutData] = []
    golds: List[str] = []
    ttypes: List[str] = []
    for i, rec in enumerate(records):
        rds.append(
            PromptRolloutData(
                uid=rec["uid"],
                task_type=rec["task_type"],
                num_choices=int(rec["num_choices"]),
                texts=rec["texts"],
                extracted_answers=rec["extracted_answers"],
                mean_entropies=ents[i],
                self_certainties=scs[i],
                mean_logprobs=mlps[i],
                hidden_states=hids[i],
            )
        )
        golds.append(rec["gold_answer"])
        ttypes.append(rec["task_type"])
    return rds, golds, ttypes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools_root", type=str, default="results/exp1_pools")
    parser.add_argument("--output_json", type=str, default="results/exp1_audit_summary.json")
    args = parser.parse_args()

    pool_dirs = sorted(
        d for d in glob.glob(os.path.join(args.pools_root, "*"))
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "features.npz"))
    )
    if not pool_dirs:
        print(f"No completed pools found under {args.pools_root}")
        return

    variants = [
        ("M0_RawMV", make_nested_model_config("M0"), "vanilla_ttrl"),
        ("M1_ClosedDir", make_nested_model_config("M1"), "bayes_ttrl"),
        ("M2_OpenEPPF", make_nested_model_config("M2"), "bayes_ttrl"),
        ("M3_CorrNG", make_nested_model_config("M3"), "bayes_ttrl"),
        ("M4_Full_NegEnt", make_nested_model_config("M4"), "bayes_ttrl"),
        ("M4_Full_FixSC", make_nested_model_config("M4", quality_signal="self_certainty"), "bayes_ttrl"),
        ("M4_Full_HybridQ", make_nested_model_config("M4", quality_signal="hybrid"), "bayes_ttrl"),
    ]

    all_results: Dict[str, dict] = {}
    agg = {
        name: {"acc": [], "bri": [], "nll": [], "ece": [], "aurc": [], "aucc": [], "aucu": [], "wadv": [], "rec": 0, "cor": 0}
        for name, _, _ in variants
    }
    scrl_wadvs = []

    print(f"Auditing {len(pool_dirs)} completed Experiment 1 pools...")
    hdr = f"{'Model':17s} | {'Acc':6s} | {'Brier':6s} | {'NLL':6s} | {'ECE':6s} | {'AURC':6s} | {'AUC_c':6s} | {'AUC_u':6s} | {'Rec/Cor':8s} | {'WPosAdv':7s}"

    for pdir in pool_dirs:
        pname = os.path.basename(pdir)
        rds, golds, ttypes = load_pool(pdir)
        posts_m0, _ = infer_batch_posteriors(rds, make_nested_model_config("M0"))
        scrl_aud = compute_batch_advantages("scrl", rds, posts_m0, gold_answers=golds).audit_stats
        scrl_wadvs.append(scrl_aud["wrong_maj_mean_pos_adv"])

        print(f"\n=== {pname} (N={len(rds)}, SCRL_WrongPosAdv={scrl_aud['wrong_maj_mean_pos_adv']:.3f}) ===")
        print(hdr)
        print("-" * len(hdr))

        pool_out = {"n_prompts": len(rds), "scrl_audit": scrl_aud, "models": {}}
        for name, cfg, adv_meth in variants:
            posts, em = infer_batch_posteriors(rds, cfg)
            m = evaluate_posteriors_against_gold(
                posteriors=posts,
                extracted_lists=[rd.extracted_answers for rd in rds],
                gold_answers=golds,
                task_types=ttypes,
            )
            aud = compute_batch_advantages(adv_meth, rds, posts, gold_answers=golds).audit_stats
            m["wrong_maj_mean_pos_adv"] = aud["wrong_maj_mean_pos_adv"]
            m["spurious_pos_adv_frac"] = aud["spurious_pos_adv_frac"]
            m["reward_fp_rate"] = aud["reward_fp_rate"]
            m["em_mu1"] = em.mu1
            m["em_mu0"] = em.mu0
            pool_out["models"][name] = m

            acc = m["bayes_mbr@G"] * 100.0
            rec, cor = int(m["n_minority_recovered"]), int(m["n_maj_corrupted"])
            rec_str = f"+{rec}/-{cor}"
            print(
                f"{name:17s} | {acc:5.1f}% | {m['brier']:.4f} | {m['nll']:.3f} | {m['ece_15']:.4f} | "
                f"{m['aurc']:.4f} | {m['auroc_correct']:.3f}  | {m['auroc_unseen']:.3f}  | {rec_str:8s} | {aud['wrong_maj_mean_pos_adv']:.3f}"
            )
            d = agg[name]
            d["acc"].append(acc)
            d["bri"].append(m["brier"])
            d["nll"].append(m["nll"])
            d["ece"].append(m["ece_15"])
            d["aurc"].append(m["aurc"])
            d["wadv"].append(aud["wrong_maj_mean_pos_adv"])
            if not np.isnan(m["auroc_correct"]):
                d["aucc"].append(m["auroc_correct"])
            if not np.isnan(m["auroc_unseen"]):
                d["aucu"].append(m["auroc_unseen"])
            d["rec"] += rec
            d["cor"] += cor

        all_results[pname] = pool_out

    print("\n================ MACRO AVERAGE ACROSS ALL COMPLETED POOLS ================")
    print(hdr)
    print("-" * len(hdr))
    macro_summary = {}
    for name, _, _ in variants:
        d = agg[name]
        rec_str = f"+{d['rec']}/-{d['cor']}"
        row = {
            "acc": float(np.mean(d["acc"])),
            "brier": float(np.mean(d["bri"])),
            "nll": float(np.mean(d["nll"])),
            "ece_15": float(np.mean(d["ece"])),
            "aurc": float(np.mean(d["aurc"])),
            "auroc_correct": float(np.mean(d["aucc"])) if d["aucc"] else float("nan"),
            "auroc_unseen": float(np.mean(d["aucu"])) if d["aucu"] else float("nan"),
            "wrong_maj_mean_pos_adv": float(np.mean(d["wadv"])),
            "n_recovered": d["rec"],
            "n_corrupted": d["cor"],
        }
        macro_summary[name] = row
        print(
            f"{name:17s} | {row['acc']:5.2f}% | {row['brier']:.4f} | {row['nll']:.3f} | {row['ece_15']:.4f} | "
            f"{row['aurc']:.4f} | {row['auroc_correct']:.3f}  | {row['auroc_unseen']:.3f}  | {rec_str:8s} | {row['wrong_maj_mean_pos_adv']:.3f}"
        )
    print(f"  [Ref] SCRL mean WrongPosAdv = {np.mean(scrl_wadvs):.3f}")

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump({"pools": all_results, "macro_average": macro_summary}, f, indent=2)
    print(f"\nSaved Experiment 1 audit summary to {args.output_json}")


if __name__ == "__main__":
    main()
