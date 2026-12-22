"""Comprehensive evaluation metrics for Bayes-TTRL.

Covers:
  - Accuracy & Reachability: Pass@1 (Avg@K), unbiased Pass@K, Maj@K, Bayes-MBR@K
  - Proper Scoring Rules: Open-Universe Brier Score, Open-Universe NLL (with a* -> perp)
  - Calibration & Selective Prediction: 15-bin ECE, AURC, Risk@60%/80%/100% coverage
  - Discrimination & Stratification: Correctness AUROC, Unseen-Answer AUROC,
    Stratum-B Minority Recovery vs Stratum-A Majority Corruption, Stratum-C Lock-In
  - Epistemic Uncertainty: Exact BALD Mutual Information I(A; m | x)
  - Statistical Rigor: Paired Bootstrap 95% intervals
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from .answer_parser import INVALID_ANSWER, grade_answer
from .bayes_posterior import PromptPosteriorResult


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al. (2021) unbiased estimator of Pass@k from n samples with c correct."""
    if not (0 <= c <= n and 0 <= k <= n):
        raise ValueError("Expected c and k between zero and the sample size")
    if n - c < k:
        return 1.0
    return 1.0 - float(math.comb(n - c, k)) / float(math.comb(n, k))


def canonical_scores(probs, unseen, hits, eps=1e-4):
    """Brier, clipped NLL, q(gold) on observed classes plus missing truth.

    Merge multiple equivalent matches for scoring only, without changing
    ranking. The release also reports sensitivity excluding ambiguous rows.
    """
    p = np.asarray(probs, dtype=float)
    h = np.asarray(hits, dtype=bool)
    if p.ndim != 1 or h.shape != p.shape or np.any(p < 0) or unseen < 0:
        raise ValueError("Invalid categorical scores")
    if not np.isclose(p.sum() + unseen, 1., atol=1e-7, rtol=1e-7):
        raise ValueError("Posterior is not normalized")
    target = float(p[h].sum()) if h.any() else float(unseen)
    rest = float(p[~h] @ p[~h]) + (unseen**2 if h.any() else 0)
    return (1-target)**2 + rest, -math.log(max(target, eps)), target


def record_hits(row):
    if "cluster_hits" in row:
        return np.asarray(row["cluster_hits"], dtype=bool)
    return np.array([grade_answer(a, row["gold"], row["task_type"])
                     for a in row["canonical_answers"]], dtype=bool)


def record_brier(row, posterior=True):
    n = np.asarray(row["raw_counts"], dtype=float)
    if not n.size:
        return 0.  # sole category is missing truth, generation coverage is zero
    p, u = ((row["post_probs"], row["post_perp"]) if posterior else (n / n.sum(), 0.))
    return canonical_scores(p, u, record_hits(row))[0]


def compute_ece(confidences: np.ndarray, accuracies: np.ndarray, n_bins: int = 15) -> float:
    """Standard 15-bin Expected Calibration Error (ECE)."""
    conf = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    acc = np.asarray(accuracies, dtype=np.float64)
    n = len(conf)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def compute_aurc(confidences: np.ndarray, accuracies: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """Area Under Risk-Coverage Curve (lower is better) and risk at 60%, 80%, 100% coverage."""
    conf = np.asarray(confidences, dtype=np.float64)
    acc = np.asarray(accuracies, dtype=np.float64)
    n = len(conf)
    if n == 0:
        return 0.0, {"risk@60": 0.0, "risk@80": 0.0, "risk@100": 0.0}
    order = np.argsort(-conf, kind="mergesort")
    errors = 1.0 - acc[order]
    cum_err = np.cumsum(errors)
    ks = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_err / ks
    aurc = float(np.mean(risks))

    def _risk_at(frac: float) -> float:
        idx = max(0, min(n - 1, int(round(frac * n)) - 1))
        return float(risks[idx])

    return aurc, {
        "risk@60": _risk_at(0.60),
        "risk@80": _risk_at(0.80),
        "risk@100": _risk_at(1.00),
    }


def safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """AUROC returning NaN if only one class is present."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def compute_bald_decomposition(
    rollout_to_cluster: Sequence[int],
    num_clusters: int,
    particle_ids: Sequence[int],
    num_particles: int,
) -> Tuple[float, float, float]:
    """Exact BALD decomposition over M LoRA particles:
        H(p_bar) = (1/M) sum_m H(p^(m)) + I(A; m | x).
    Ignore invalid generations and drop particles with no valid generations.
    """
    if num_particles <= 1 or num_clusters == 0:
        # Compute simple empirical entropy over valid answers
        counts = np.zeros(num_clusters, dtype=np.float64)
        for c in rollout_to_cluster:
            if c >= 0:
                counts[c] += 1.0
        tot = float(np.sum(counts))
        if tot <= 0:
            return 0.0, 0.0, 0.0
        p = counts / tot
        h = float(-np.sum(p[p > 0] * np.log(p[p > 0])))
        return h, h, 0.0

    # Per-particle empirical answer distributions over valid clusters
    part_dists: List[np.ndarray] = []
    for m in range(num_particles):
        counts = np.zeros(num_clusters, dtype=np.float64)
        for c, pid in zip(rollout_to_cluster, particle_ids):
            if pid == m and c >= 0:
                counts[c] += 1.0
        tot = float(np.sum(counts))
        if tot > 0:
            part_dists.append(counts / tot)

    if len(part_dists) == 0:
        return 0.0, 0.0, 0.0

    mat = np.stack(part_dists, axis=0)  # (M_eff, K)
    p_bar = np.mean(mat, axis=0)
    h_total = float(-np.sum(p_bar[p_bar > 0] * np.log(p_bar[p_bar > 0])))
    h_each = []
    for row in mat:
        h_each.append(float(-np.sum(row[row > 0] * np.log(row[row > 0]))))
    h_aleatoric = float(np.mean(h_each))
    bald_mi = max(0.0, h_total - h_aleatoric)
    return h_total, h_aleatoric, bald_mi


def evaluate_posteriors_against_gold(
    posteriors: Sequence[PromptPosteriorResult],
    extracted_lists: Sequence[Sequence[str]],
    gold_answers: Sequence[str],
    task_types: Sequence[str],
    particle_ids_list: Optional[Sequence[Optional[np.ndarray]]] = None,
    num_particles: int = 1,
    eps: float = 1e-4,
) -> Dict[str, float]:
    """Evaluate a full dataset of posteriors & rollouts against ground-truth answers."""
    n = len(posteriors)
    if n == 0:
        return {}

    pass1_list = []
    passk_list = []
    maj_correct = []
    bayes_correct = []
    top_confs = []
    raw_kappas = []
    perp_probs = []
    unseen_labels = []
    briers = []
    nlls = []
    invalid_rates = []
    h_totals, h_aleas, bald_mis = [], [], []

    # Stratification counters
    n_maj_wrong_with_gold = 0
    n_minority_recovered = 0
    n_maj_right = 0
    n_maj_corrupted = 0
    n_unseen = 0
    n_unseen_lockin = 0

    for i in range(n):
        pr = posteriors[i]
        ext = extracted_lists[i]
        gold = gold_answers[i]
        ttype = task_types[i]
        G = len(ext)

        # Rollout-level correctness
        corr_vec = [1 if grade_answer(a, gold, ttype) else 0 for a in ext]
        c_cnt = sum(corr_vec)
        pass1_list.append(c_cnt / max(G, 1))
        passk_list.append(unbiased_pass_at_k(G, c_cnt, G))
        invalid_rates.append(sum(1 for a in ext if a == INVALID_ANSWER) / max(G, 1))

        # Raw majority vote answer (index 0 in canonical_answers since sorted by descending raw count)
        if len(pr.canonical_answers) > 0:
            raw_maj_idx = int(np.argmax(pr.raw_counts))
            raw_maj_ans = pr.canonical_answers[raw_maj_idx]
            raw_maj_is_right = int(grade_answer(raw_maj_ans, gold, ttype))
            raw_kappa = float(pr.raw_counts[raw_maj_idx] / max(float(np.sum(pr.raw_counts)), 1.0))
        else:
            raw_maj_ans = INVALID_ANSWER
            raw_maj_is_right = 0
            raw_kappa = 0.0

        maj_correct.append(raw_maj_is_right)
        raw_kappas.append(raw_kappa)

        # Bayes top-1 answer
        bayes_is_right = int(grade_answer(pr.top_answer, gold, ttype))
        bayes_correct.append(bayes_is_right)
        top_confs.append(pr.top_prob)
        perp_probs.append(pr.post_perp)

        matched = [grade_answer(a, gold, ttype) for a in pr.canonical_answers]
        is_unseen = int(not any(matched))
        unseen_labels.append(is_unseen)
        brier, nll, _ = canonical_scores(pr.post_probs, pr.post_perp, matched, eps)
        briers.append(brier)
        nlls.append(nll)

        # Minority recovery vs majority corruption vs unseen lock-in
        if raw_maj_is_right:
            n_maj_right += 1
            if not bayes_is_right:
                n_maj_corrupted += 1
        else:
            if not is_unseen:
                n_maj_wrong_with_gold += 1
                if bayes_is_right:
                    n_minority_recovered += 1
            else:
                n_unseen += 1
                if raw_kappa >= 0.95 and pr.raw_counts.sum() >= 8:
                    n_unseen_lockin += 1

        if particle_ids_list is not None and particle_ids_list[i] is not None:
            ht, ha, mi = compute_bald_decomposition(
                pr.rollout_to_cluster, len(pr.post_probs), particle_ids_list[i], num_particles
            )
            h_totals.append(ht)
            h_aleas.append(ha)
            bald_mis.append(mi)

    top_confs_arr = np.asarray(top_confs, dtype=np.float64)
    bayes_corr_arr = np.asarray(bayes_correct, dtype=np.float64)
    raw_kappas_arr = np.asarray(raw_kappas, dtype=np.float64)
    maj_corr_arr = np.asarray(maj_correct, dtype=np.float64)

    aurc, risk_dict = compute_aurc(top_confs_arr, bayes_corr_arr)
    aurc_raw, _ = compute_aurc(raw_kappas_arr, maj_corr_arr)

    metrics: Dict[str, float] = {
        "n_prompts": float(n),
        "pass@1": float(np.mean(pass1_list)),
        "pass@G": float(np.mean(passk_list)),
        "maj@G": float(np.mean(maj_corr_arr)),
        "bayes_mbr@G": float(np.mean(bayes_corr_arr)),
        "invalid_rate": float(np.mean(invalid_rates)),
        "brier": float(np.mean(briers)),
        "brier_top": float(np.mean((top_confs_arr - bayes_corr_arr)**2)),
        "brier_missing": float(np.mean((np.array(perp_probs)-np.array(unseen_labels))**2)),
        "valid_prompt_fraction": float(np.mean([len(p.raw_counts)>0 for p in posteriors])),
        "nll": float(np.mean(nlls)),
        "ece_15": compute_ece(top_confs_arr, bayes_corr_arr, n_bins=15),
        "ece_15_raw_maj": compute_ece(raw_kappas_arr, maj_corr_arr, n_bins=15),
        "aurc": aurc,
        "aurc_raw_maj": aurc_raw,
        "risk@60": risk_dict["risk@60"],
        "risk@80": risk_dict["risk@80"],
        "risk@100": risk_dict["risk@100"],
        "auroc_correct": safe_auroc(bayes_corr_arr, top_confs_arr),
        "auroc_correct_raw_maj": safe_auroc(maj_corr_arr, raw_kappas_arr),
        "auroc_unseen": safe_auroc(np.asarray(unseen_labels), np.asarray(perp_probs)),
        "mean_perp_prob": float(np.mean(perp_probs)),
        "unseen_rate": float(np.mean(unseen_labels)),
        "n_minority_recovered": float(n_minority_recovered),
        "n_maj_wrong_with_gold": float(n_maj_wrong_with_gold),
        "minority_recovery_rate": float(n_minority_recovered / max(n_maj_wrong_with_gold, 1)),
        "n_maj_corrupted": float(n_maj_corrupted),
        "n_maj_right": float(n_maj_right),
        "maj_corruption_rate": float(n_maj_corrupted / max(n_maj_right, 1)),
        "net_flips": float(n_minority_recovered - n_maj_corrupted),
        "unseen_lockin_rate": float(n_unseen_lockin / max(n_unseen, 1)),
    }
    if bald_mis:
        metrics["mean_h_total"] = float(np.mean(h_totals))
        metrics["mean_h_aleatoric"] = float(np.mean(h_aleas))
        metrics["mean_bald_mi"] = float(np.mean(bald_mis))
        metrics["epistemic_ratio"] = float(np.mean(bald_mis) / (float(np.mean(h_totals)) + 1e-6))
    return metrics


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired percentile bootstrap 95% interval for mean(a - b)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diff[idx].mean(axis=1)
    obs = float(diff.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean_diff": obs, "ci_lo": float(lo), "ci_hi": float(hi)}
