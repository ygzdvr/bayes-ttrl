"""Master aggregator across all Bayes-TTRL experiments (Exps 1..6).

Produces:
  - Clean multi-seed summary tables (Pass@1, Vote/MBR@32, Pass@32, ECE, Brier, AURC,
    Invalid%, Stratum A/B/C, prequential-stopped checkpoints, collapse counts)
  - Experiment 1 24-pool offline Bayesian audit summary
  - Experiment 4 7-row ablation summary
  - Experiment 6 sensitivity sweep summary
  - Paired bootstrap 95% CIs (10,000 resamples) on per-prompt eval_*.jsonl files
    for accuracy, Brier score, and Pass@1 head-to-head comparisons.
  - Saves structured JSON to results/master_report.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import paired_bootstrap_ci, record_brier


def load_all_summaries(results_root: str) -> List[Dict[str, Any]]:
    paths = sorted(glob.glob(os.path.join(results_root, "**", "summary.json"), recursive=True))
    out = []
    for p in paths:
        if "/smoke/" in p:
            continue
        try:
            with open(p) as f:
                data = json.load(f)
            data["_path"] = p
            out.append(data)
        except Exception as e:
            print(f"[WARN] Failed reading {p}: {e}")
    return out


def _get_latest_eval_entry(summary: Dict[str, Any], use_preq: bool = False) -> Dict[str, Any]:
    if use_preq and "preq_stopped_metrics" in summary:
        return summary["preq_stopped_metrics"]
    if "final_metrics" in summary and summary["final_metrics"]:
        return summary["final_metrics"]
    hist = [e for e in summary.get("epochs_history", []) if "pass@1" in e]
    return hist[-1] if hist else summary.get("step0_metrics", {})


def _find_latest_eval_jsonl(run_dir: str, prefer_preq: bool = False) -> Optional[str]:
    if prefer_preq:
        pq = os.path.join(run_dir, "eval_preq_stopped.jsonl")
        if os.path.exists(pq):
            return pq
    eps = []
    for p in glob.glob(os.path.join(run_dir, "eval_epoch*.jsonl")):
        base = os.path.basename(p)
        try:
            ep = int(base.replace("eval_epoch", "").replace(".jsonl", ""))
            if ep > 0:
                eps.append((ep, p))
        except ValueError:
            pass
    if eps:
        eps.sort()
        return eps[-1][1]
    return None


def compute_jsonl_bootstrap(path_a: str, path_b: str, is_a_bayes: bool = True, is_b_bayes: bool = False) -> Dict[str, Any]:
    """Compute paired bootstrap 95% CIs on accuracy, Brier, and Pass@1 across shared UIDs."""
    def load_map(path: str) -> Dict[str, dict]:
        m = {}
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r["uid"] in m:
                    raise ValueError(f"Duplicate question in {path}")
                m[r["uid"]] = r
        return m

    ma, mb = load_map(path_a), load_map(path_b)
    uids = sorted(set(ma.keys()) & set(mb.keys()))
    if len(uids) != len(ma) or len(uids) != len(mb):
        raise ValueError("Unpaired evaluations")
    if len(uids) < 5:
        return {"n_shared": len(uids)}

    acc_a = [float(ma[u]["bayes_correct"] if is_a_bayes else ma[u]["maj_correct"]) for u in uids]
    acc_b = [float(mb[u]["bayes_correct"] if is_b_bayes else mb[u]["maj_correct"]) for u in uids]
    p1_a = [float(ma[u]["n_correct"]) / max(float(ma[u]["G"]), 1.0) for u in uids]
    p1_b = [float(mb[u]["n_correct"]) / max(float(mb[u]["G"]), 1.0) for u in uids]
    pg_a = [1.0 if int(ma[u]["n_correct"]) > 0 else 0.0 for u in uids]
    pg_b = [1.0 if int(mb[u]["n_correct"]) > 0 else 0.0 for u in uids]
    bri_a = [record_brier(ma[u], is_a_bayes) for u in uids]
    bri_b = [record_brier(mb[u], is_b_bayes) for u in uids]

    return {
        "n_shared": len(uids),
        "acc_diff_ci": paired_bootstrap_ci(acc_a, acc_b),
        "pass1_diff_ci": paired_bootstrap_ci(p1_a, p1_b),
        "passG_diff_ci": paired_bootstrap_ci(pg_a, pg_b),
        "brier_diff_ci": paired_bootstrap_ci(bri_a, bri_b),
    }


def summarize_exp2(summaries: List[Dict[str, Any]], use_preq: bool = False) -> List[Dict[str, Any]]:
    groups = defaultdict(list)
    for s in summaries:
        if "/exp2/" not in s["_path"]:
            continue
        # Distinguish h200 duplicate dir cleanly if both exist
        rel = s["_path"].split("/exp2/")[1]
        parts = rel.split("/")
        # parts: [model_tag, dataset, method_dir, seed, summary.json]
        m_tag, ds, meth_dir = parts[0], parts[1], parts[2]
        groups[(m_tag, ds, meth_dir, s.get("method", ""))].append(s)

    metrics_keys = [
        "pass@1", "maj@G", "bayes_mbr@G", "pass@G", "ece_15", "brier",
        "nll", "aurc", "invalid_rate", "auroc_correct", "auroc_unseen",
        "stratum_A_maj_acc", "stratum_A_bayes_acc",
        "stratum_B_maj_acc", "stratum_B_bayes_acc",
        "stratum_C_lockin95", "unseen_lockin_rate",
    ]
    rows = []
    for (m_tag, ds, meth_dir, method), runs in sorted(groups.items()):
        agg: Dict[str, Any] = {
            "model_tag": m_tag,
            "model": runs[0].get("model_name", ""),
            "dataset": ds,
            "method_dir": meth_dir,
            "method": method,
            "n_seeds": len(runs),
            "seeds": sorted([r.get("seed", 0) for r in runs]),
            "epochs_done": sorted([_get_latest_eval_entry(r, use_preq).get("epoch", r.get("preq_stopped_metrics", {}).get("selected_epoch", -1)) for r in runs]),
            "all_finished": all("final_metrics" in r for r in runs),
        }
        collapses = 0
        for k in metrics_keys:
            vals = []
            for r in runs:
                m = _get_latest_eval_entry(r, use_preq)
                if k in m and m[k] is not None and not np.isnan(m[k]):
                    vals.append(float(m[k]))
            if vals:
                agg[f"{k}_mean"] = float(np.mean(vals))
                agg[f"{k}_std"] = float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
        for r in runs:
            base_p1 = r.get("step0_metrics", {}).get("pass@1", 0.0)
            fin = _get_latest_eval_entry(r, use_preq)
            if base_p1 > 0.02 and fin.get("pass@1", 0.0) < 0.5 * base_p1:
                collapses += 1
            if "preq_stopped_metrics" in r:
                agg.setdefault("preq_stopped", []).append({
                    "seed": r.get("seed", 0),
                    "selected_epoch": r["preq_stopped_metrics"].get("selected_epoch"),
                    "stop_reason": r["preq_stopped_metrics"].get("stop_reason"),
                    "pass@1": r["preq_stopped_metrics"].get("pass@1"),
                    "bayes_mbr@G": r["preq_stopped_metrics"].get("bayes_mbr@G"),
                    "pass@G": r["preq_stopped_metrics"].get("pass@G"),
                    "ece_15": r["preq_stopped_metrics"].get("ece_15"),
                    "brier": r["preq_stopped_metrics"].get("brier"),
                    "aurc": r["preq_stopped_metrics"].get("aurc"),
                })
        agg["collapses"] = collapses
        rows.append(agg)
    return rows


def summarize_flat_dir(summaries: List[Dict[str, Any]], tag: str) -> List[Dict[str, Any]]:
    rows = []
    for s in summaries:
        if f"/{tag}/" not in s["_path"]:
            continue
        rel = s["_path"].split(f"/{tag}/")[1]
        parts = rel.split("/")
        ds, cfg_name = parts[0], parts[1]
        fin = _get_latest_eval_entry(s, False)
        is_b = (s.get("method") == "bayes_ttrl") and (not s.get("ablate_raw_maj_deploy", False))
        rows.append({
            "dataset": ds,
            "config": cfg_name,
            "method": s.get("method"),
            "seed": s.get("seed", 42),
            "finished": "final_metrics" in s,
            "epoch": fin.get("epoch", -1),
            "pass@1": fin.get("pass@1", 0.0),
            "maj@G": fin.get("maj@G", 0.0),
            "bayes_mbr@G": fin.get("bayes_mbr@G", 0.0),
            "pass@G": fin.get("pass@G", 0.0),
            "ece_15": fin.get("ece_15", 0.0),
            "brier": fin.get("brier", 0.0),
            "aurc": fin.get("aurc", 0.0),
            "invalid_rate": fin.get("invalid_rate", 0.0),
            "stratum_A": fin.get("stratum_A_bayes_acc" if is_b else "stratum_A_maj_acc", -1.0),
            "stratum_B": fin.get("stratum_B_bayes_acc" if is_b else "stratum_B_maj_acc", -1.0),
            "stratum_C_lockin": fin.get("stratum_C_lockin95", -1.0),
        })
    return sorted(rows, key=lambda r: (r["dataset"], r["config"], r["seed"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=str, default="results")
    parser.add_argument("--output_json", type=str, default="results/master_report.json")
    args = parser.parse_args()

    summaries = load_all_summaries(args.results_root)
    exp2_rows = summarize_exp2(summaries, use_preq=False)
    exp4_rows = summarize_flat_dir(summaries, "exp4")
    exp6_rows = summarize_flat_dir(summaries, "exp6")

    # Paired bootstrap CIs for key head-to-head runs on seed 42
    bootstraps: Dict[str, Any] = {}
    h2h_specs = [
        ("amc23_bt_vs_van_s42", "results/exp2/q15b/amc23/bayes_ttrl/s42", "results/exp2/q15b/amc23/vanilla_ttrl/s42", False),
        ("amc23_bt_vs_csc_s42", "results/exp2/q15b/amc23/bayes_ttrl/s42", "results/exp2/q15b/amc23/csc_entropy/s42", False),
        ("amc23_bt_vs_drgrpo_s42", "results/exp2/q15b/amc23/bayes_ttrl/s42", "results/exp2/q15b/amc23/drgrpo_ttrl/s42", False),
        ("aime25_bt_vs_van_s42", "results/exp2/q15b/aime25/bayes_ttrl/s42", "results/exp2/q15b/aime25/vanilla_ttrl/s42", False),
        ("aime25_bt_vs_drgrpo_s42", "results/exp2/q15b/aime25/bayes_ttrl/s42", "results/exp2/q15b/aime25/drgrpo_ttrl/s42", False),
        ("aime25_bt_vs_csc_s42", "results/exp2/q15b/aime25/bayes_ttrl/s42", "results/exp2/q15b/aime25/csc_entropy/s42", False),
        ("minerva15_bt_vs_csc_s42", "results/exp2/q15b/minerva/bayes_ttrl/s42", "results/exp2/q15b/minerva/csc_entropy/s42", False),
        ("minerva15_bt_vs_van_s42", "results/exp2/q15b/minerva/bayes_ttrl/s42", "results/exp2/q15b/minerva/vanilla_ttrl/s42", False),
        ("minerva7b_bt_vs_van_s42", "results/exp2/q7b/minerva/bayes_ttrl/s42", "results/exp2/q7b/minerva/vanilla_ttrl/s42", False),
        ("math500_bt_vs_van_s42", "results/exp2/q15b/math500/bayes_ttrl_h200/s42", "results/exp2/q15b/math500/vanilla_ttrl/s42", False),
        ("gpqa3b_preq_vs_van_s42", "results/exp2/q3b/gpqa_diamond/bayes_ttrl/s42", "results/exp2/q3b/gpqa_diamond/vanilla_ttrl/s42", True),
    ]
    for name, dir_a, dir_b, pref_preq in h2h_specs:
        dir_a, dir_b = (os.path.join(args.results_root, d.removeprefix("results/")) for d in (dir_a, dir_b))
        fa = _find_latest_eval_jsonl(dir_a, prefer_preq=pref_preq)
        fb = _find_latest_eval_jsonl(dir_b, prefer_preq=False)
        if fa and fb and os.path.basename(fa) == os.path.basename(fb):
            bootstraps[name] = compute_jsonl_bootstrap(fa, fb, is_a_bayes=True, is_b_bayes=False)

    print(f"=== EXP 2/3 MAIN BENCHMARKS ({len(exp2_rows)} groups) ===")
    hdr = f"{'Mod':5s} | {'Dataset':13s} | {'Method':16s} | {'N':2s} | {'Ep':6s} | {'Pass@1':11s} | {'Vote/MBR':11s} | {'Pass@G':11s} | {'ECE':6s} | {'Brier':6s} | {'AURC':6s} | {'Inv%':5s} | {'sA':4s} {'sB':4s} {'cL':4s}"
    print(hdr)
    print("-" * len(hdr))
    for r in exp2_rows:
        is_b = r["method"] == "bayes_ttrl"
        vk = "bayes_mbr@G" if is_b else "maj@G"
        sa_k = "stratum_A_bayes_acc_mean" if is_b else "stratum_A_maj_acc_mean"
        sb_k = "stratum_B_bayes_acc_mean" if is_b else "stratum_B_maj_acc_mean"
        ep_str = ",".join(str(x) for x in r["epochs_done"])[:6]
        p1 = f"{r.get('pass@1_mean',0)*100:5.1f}+/-{r.get('pass@1_std',0)*100:3.1f}"
        vm = f"{r.get(f'{vk}_mean',0)*100:5.1f}+/-{r.get(f'{vk}_std',0)*100:3.1f}"
        pg = f"{r.get('pass@G_mean',0)*100:5.1f}+/-{r.get('pass@G_std',0)*100:3.1f}"
        print(
            f"{r['model_tag']:5s} | {r['dataset']:13s} | {r['method_dir']:16s} | {r['n_seeds']:2d} | {ep_str:6s} | "
            f"{p1:11s} | {vm:11s} | {pg:11s} | "
            f"{r.get('ece_15_mean',0):.3f}  | {r.get('brier_mean',0):.3f}  | {r.get('aurc_mean',0):.3f}  | "
            f"{r.get('invalid_rate_mean',0)*100:5.1f} | {r.get(sa_k,-1):.2f} {r.get(sb_k,-1):.2f} {r.get('stratum_C_lockin95_mean',-1):.2f}"
        )

    print(f"\n=== EXP 4 ABLATIONS ({len(exp4_rows)} runs) ===")
    for r in exp4_rows:
        print(
            f"  {r['dataset']:8s} | {r['config']:14s} | ep={r['epoch']:2d} | "
            f"p1={r['pass@1']*100:5.1f} maj={r['maj@G']*100:5.1f} bay={r['bayes_mbr@G']*100:5.1f} pG={r['pass@G']*100:5.1f} | "
            f"ECE={r['ece_15']:.3f} Bri={r['brier']:.3f} AURC={r['aurc']:.3f} | sA={r['stratum_A']:.2f} sB={r['stratum_B']:.2f}"
        )

    print(f"\n=== EXP 6 SENSITIVITY ({len(exp6_rows)} runs) ===")
    for r in exp6_rows:
        print(
            f"  {r['dataset']:8s} | {r['config']:14s} | ep={r['epoch']:2d} | "
            f"p1={r['pass@1']*100:5.1f} maj={r['maj@G']*100:5.1f} bay={r['bayes_mbr@G']*100:5.1f} pG={r['pass@G']*100:5.1f} | "
            f"ECE={r['ece_15']:.3f} Bri={r['brier']:.3f} AURC={r['aurc']:.3f} | sA={r['stratum_A']:.2f} sB={r['stratum_B']:.2f}"
        )

    print(f"\n=== PAIRED BOOTSTRAP 95% CIs ({len(bootstraps)} pairs) ===")
    for name, b in bootstraps.items():
        if "brier_diff_ci" in b:
            ac = b["acc_diff_ci"]
            br = b["brier_diff_ci"]
            print(
                f"  {name:26s} (N={b['n_shared']:3d}): "
                f"dAcc={ac['mean_diff']*100:+5.2f}pp [{ac['ci_lo']*100:+5.2f}, {ac['ci_hi']*100:+5.2f}] | "
                f"dBrier={br['mean_diff']:+.3f} [{br['ci_lo']:+.3f}, {br['ci_hi']:+.3f}]"
            )

    report = {
        "exp2_main": exp2_rows,
        "exp4_ablations": exp4_rows,
        "exp6_sensitivity": exp6_rows,
        "paired_bootstraps": bootstraps,
    }
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {args.output_json}")


if __name__ == "__main__":
    main()
