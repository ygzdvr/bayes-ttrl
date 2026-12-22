"""Reward and advantage computations for Bayes-TTRL and all label-free TTRL baselines.

Implements:
  - vanilla_ttrl : Binary majority vote + GRPO std division (Zuo et al., NeurIPS 2025)
  - drgrpo_ttrl  : Binary majority vote, std-free (isolates std removal)
  - scrl         : Selective positive + entropy-gated negative + dynamic shaped GRPO (Yan et al., 2026)
  - csc_entropy  : Leave-one-out negative empirical answer entropy (Cordero-Encinar & Duncan, 2025)
  - csc_snr      : Leave-one-out empirical SNR reward (Cordero-Encinar & Duncan, 2025)
  - bayes_ttrl   : Open-universe Bayesian posterior-expected std-free advantages (Ours)
  - oracle_rl    : Ground-truth binary reward upper bound
  - pc_drdpo     : Historical pairwise DPO variant (retained CLI identifier)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .answer_parser import grade_answer
from .bayes_posterior import PromptPosteriorResult, PromptRolloutData


@dataclass
class AdvantageBatchOutput:
    advantages: List[np.ndarray]          # per-prompt shape (G,)
    raw_rewards: List[np.ndarray]         # per-prompt shape (G,)
    audit_stats: Dict[str, float]         # FP/FN funnel & spurious positive mass (post-hoc audit)


def _grpo_normalize(rewards: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = float(np.mean(rewards))
    std = float(np.std(rewards))
    if std < eps:
        return np.zeros_like(rewards, dtype=np.float64)
    return (rewards - mean) / (std + eps)


def _drgrpo_center(rewards: np.ndarray) -> np.ndarray:
    return rewards - float(np.mean(rewards))


def compute_vanilla_ttrl_advantages(
    pr: PromptPosteriorResult,
    use_std_div: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    G = len(pr.rollout_to_cluster)
    rewards = np.zeros(G, dtype=np.float64)
    if len(pr.raw_counts) > 0:
        maj_cid = int(np.argmax(pr.raw_counts))
        for i, cid in enumerate(pr.rollout_to_cluster):
            if cid == maj_cid:
                rewards[i] = 1.0
    adv = _grpo_normalize(rewards) if use_std_div else _drgrpo_center(rewards)
    return adv, rewards


def compute_scrl_advantages(rd, pr, tau_pos=.375, tau_marg=.125, tau_neg=.125, lambda_h=.1):
    """Yan et al. (2026), Eqs. 4, 7-9. We treat invalid strings as one extra
    cluster for entropy shaping and negative rewards, ineligible for winning.
    The offline audit uses full-vocabulary entropy.
    """
    cid = np.asarray(pr.rollout_to_cluster)
    entropy = np.asarray(rd.mean_entropies, dtype=float)
    mean = entropy.mean()
    freq = pr.raw_counts / len(cid)
    accept = (len(freq) > 0 and freq[0] >= tau_pos and
              freq[0] - (freq[1] if len(freq) > 1 else 0) > tau_marg)
    rewards = np.zeros(len(cid))
    for k in np.unique(cid):
        mask = cid == k
        p = mask.mean()
        h = entropy[mask].mean()
        positive = p if accept and k == 0 else 0.
        negative = p - tau_neg if p < tau_neg and h >= mean else 0.
        rewards[mask] = positive + negative - lambda_h * (h - mean)
    return _grpo_normalize(rewards), rewards


def compute_legacy_entropy_advantages(
    rd: PromptRolloutData,
    pr: PromptPosteriorResult,
    tau_pos: float = 0.375,
    tau_marg: float = 0.125,
    tau_neg: float = 0.125,
    lambda_h: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Historical selective entropy heuristic (distinct from SCRL).
      - Selective positive: R_pos = 1 if top-1 freq >= tau_pos and (top1 - top2) >= tau_marg
      - Entropy-gated negative: R_neg = -1 if cluster freq <= tau_neg and rollout entropy < median entropy
      - Dynamic shaped reward: R_i = R_pseudo_i - lambda_H * z_H_i (where lower token entropy gets bonus)
      - Standard GRPO group normalization.
    """
    G = len(pr.rollout_to_cluster)
    freqs = pr.raw_counts / max(float(G), 1.0)
    top1 = float(freqs[0]) if len(freqs) >= 1 else 0.0
    top2 = float(freqs[1]) if len(freqs) >= 2 else 0.0

    accept_pos = (len(freqs) >= 1) and (top1 >= tau_pos) and ((top1 - top2) >= tau_marg)
    h_vec = np.asarray(rd.mean_entropies, dtype=np.float64)
    h_med = float(np.median(h_vec))
    h_std = float(np.std(h_vec)) + 1e-6
    z_h = np.clip((h_vec - float(np.mean(h_vec))) / h_std, -3.0, 3.0)

    r_pseudo = np.zeros(G, dtype=np.float64)
    for i, cid in enumerate(pr.rollout_to_cluster):
        if cid < 0:
            r_pseudo[i] = -1.0 if h_vec[i] <= h_med else 0.0
            continue
        if accept_pos and cid == 0:
            r_pseudo[i] = 1.0
        elif float(freqs[cid]) <= tau_neg and h_vec[i] < h_med:
            r_pseudo[i] = -1.0

    # Dynamic entropy shaping: rewards lower-entropy rollouts (-lambda_H * z_h)
    rewards = r_pseudo - lambda_h * z_h
    adv = _grpo_normalize(rewards)
    return adv, rewards


def compute_csc_advantages(
    pr: PromptPosteriorResult,
    mode: str = "entropy",
) -> Tuple[np.ndarray, np.ndarray]:
    """Leave-one-out entropy and SNR baselines inspired by Cordero-Encinar and Duncan.

    Uses leave-one-out empirical answer distribution p_{-i} to assign each rollout i
    its marginal contribution to reducing empirical entropy (-H) or increasing SNR (||p||_2^2).
    """
    G = len(pr.rollout_to_cluster)
    K = len(pr.raw_counts)
    rewards = np.zeros(G, dtype=np.float64)
    if K == 0 or G < 2:
        return rewards, rewards

    # Treat each invalid rollout as its own singleton bucket to match empirical output distribution
    n_invalid = sum(1 for c in pr.rollout_to_cluster if c < 0)
    counts = np.zeros(K + n_invalid, dtype=np.float64)
    counts[:K] = pr.raw_counts
    inv_map: Dict[int, int] = {}
    nxt = K
    for i, cid in enumerate(pr.rollout_to_cluster):
        if cid < 0:
            inv_map[i] = nxt
            counts[nxt] = 1.0
            nxt += 1

    # Full distribution statistic
    p_full = counts / float(G)
    if mode == "entropy":
        stat_full = -float(-np.sum(p_full[p_full > 0] * np.log(p_full[p_full > 0])))
    else:
        # SNR proxy: collision probability / purity sum_k p_k^2 (monotone with SNR)
        stat_full = float(np.sum(p_full ** 2))

    for i, cid in enumerate(pr.rollout_to_cluster):
        bucket = cid if cid >= 0 else inv_map[i]
        c_loo = counts.copy()
        c_loo[bucket] -= 1.0
        p_loo = c_loo / float(G - 1)
        if mode == "entropy":
            stat_loo = -float(-np.sum(p_loo[p_loo > 0] * np.log(p_loo[p_loo > 0])))
        else:
            stat_loo = float(np.sum(p_loo ** 2))
        # Contribution of adding rollout i (higher when rollout i agrees with concentrated modes)
        rewards[i] = float(G) * stat_full - float(G - 1) * stat_loo

    adv = _grpo_normalize(rewards)
    return adv, rewards


def conditional_advantage(pr):
    """Mean over valid trajectories, including multiplicities. Zero if undefined."""
    a = np.zeros(len(pr.valid_mask), dtype=float)
    valid = pr.valid_mask
    s = float(pr.post_probs.sum())
    if valid.sum() >= 2 and s > 0:
        r = pr.rollout_post_probs[valid] / s
        a[valid] = r - r.mean()
    return a


def batch_weights(posteriors, rule):
    """Label-free scalar per prompt. Match raw positive mass before bootstrap and PPO."""
    s = np.array([p.post_probs.sum() for p in posteriors])
    if rule == "posterior":
        return s
    if rule == "unit":
        return np.ones_like(s)
    if rule == "frequency":
        return np.array([max(p.raw_counts, default=0) / max(1, p.raw_counts.sum()) for p in posteriors])
    if rule == "matched":
        mass = np.array([np.maximum(conditional_advantage(p), 0).sum() for p in posteriors])
        return np.full_like(s, s @ mass / mass.sum() if mass.sum() > 0 else 0.)
    raise ValueError(rule)


def compute_bayes_ttrl_advantages(pr: PromptPosteriorResult, delta_fmt: float = .1,
                                  ablate_std_div: bool = False, adv_scale: float = 2.,
                                  weight: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Proposition 1 centering over all G rollouts (invalid outputs have q_i = 0)."""
    valid = pr.valid_mask
    rewards = pr.rollout_post_probs.copy()
    if valid.sum() == 0:
        return np.full_like(rewards, -delta_fmt), rewards
    if weight is not None and weight != pr.post_probs.sum():
        rewards = rewards * (weight / pr.post_probs.sum()) if pr.post_probs.sum() else np.zeros_like(rewards)
    if ablate_std_div:
        adv = _grpo_normalize(rewards)
        return adv, rewards
    mean_q = float(np.mean(rewards))
    adv = adv_scale * (rewards - mean_q)
    if np.any(~valid):
        adv[~valid] = np.minimum(adv[~valid], -delta_fmt)
    return adv, rewards


def compute_oracle_advantages(
    rd: PromptRolloutData,
    gold_answer: str,
    use_std_div: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    rewards = np.array(
        [1.0 if grade_answer(a, gold_answer, rd.task_type) else 0.0 for a in rd.extracted_answers],
        dtype=np.float64,
    )
    adv = _grpo_normalize(rewards) if use_std_div else 2.0 * _drgrpo_center(rewards)
    return adv, rewards


def compute_batch_advantages(
    method: str,
    batch_rollouts: Sequence[PromptRolloutData],
    posteriors: Sequence[PromptPosteriorResult],
    gold_answers: Optional[Sequence[str]] = None,
    delta_fmt: float = 0.10,
    ablate_std_div: bool = False,
    adv_scale: float = 2.0,
    reinforcement: str = "posterior",
) -> AdvantageBatchOutput:
    """Compute per-rollout advantages for a batch + optional post-hoc ground-truth FP/FN audit."""
    adv_list: List[np.ndarray] = []
    rew_list: List[np.ndarray] = []

    m = method.lower().strip()
    weights = batch_weights(posteriors, reinforcement) if m == "bayes_ttrl" else None
    for idx, (rd, pr) in enumerate(zip(batch_rollouts, posteriors)):
        if m == "vanilla_ttrl":
            adv, rew = compute_vanilla_ttrl_advantages(pr, use_std_div=True)
        elif m == "drgrpo_ttrl":
            adv, rew = compute_vanilla_ttrl_advantages(pr, use_std_div=False)
            adv = adv_scale * adv
        elif m == "legacy_entropy":
            adv, rew = compute_legacy_entropy_advantages(rd, pr)
        elif m == "scrl":
            adv, rew = compute_scrl_advantages(rd, pr)
        elif m == "csc_entropy":
            adv, rew = compute_csc_advantages(pr, mode="entropy")
        elif m == "csc_snr":
            adv, rew = compute_csc_advantages(pr, mode="snr")
        elif m == "bayes_ttrl":
            adv, rew = compute_bayes_ttrl_advantages(
                pr, delta_fmt=delta_fmt, ablate_std_div=ablate_std_div, adv_scale=adv_scale, weight=weights[idx]
            )
        elif m == "oracle_rl":
            assert gold_answers is not None, "oracle_rl requires gold_answers"
            adv, rew = compute_oracle_advantages(rd, gold_answers[idx], use_std_div=False)
        else:
            raise ValueError(f"Unknown RL advantage method: {method}")

        adv_list.append(adv)
        rew_list.append(rew)

    audit: Dict[str, float] = {}
    if gold_answers is not None:
        n_pos_pred = 0
        n_fp = 0
        n_true_corr = 0
        n_fn = 0
        spurious_pos_adv_sum = 0.0
        true_pos_adv_sum = 0.0
        wrong_maj_prompts = 0
        wrong_maj_pos_adv_sum = 0.0

        for idx, (rd, pr, adv) in enumerate(zip(batch_rollouts, posteriors, adv_list)):
            gold = gold_answers[idx]
            is_corr = np.array(
                [1 if grade_answer(a, gold, rd.task_type) else 0 for a in rd.extracted_answers],
                dtype=np.int32,
            )
            pos_mask = adv > 1e-4
            n_pos_pred += int(np.sum(pos_mask))
            n_fp += int(np.sum(pos_mask & (is_corr == 0)))
            n_true_corr += int(np.sum(is_corr == 1))
            n_fn += int(np.sum((~pos_mask) & (is_corr == 1)))
            spurious_pos_adv_sum += float(np.sum(np.maximum(adv[is_corr == 0], 0.0)))
            true_pos_adv_sum += float(np.sum(np.maximum(adv[is_corr == 1], 0.0)))

            # Check if raw majority is wrong
            raw_maj_right = False
            if len(pr.canonical_answers) > 0:
                maj_ans = pr.canonical_answers[int(np.argmax(pr.raw_counts))]
                raw_maj_right = grade_answer(maj_ans, gold, rd.task_type)
            if not raw_maj_right:
                wrong_maj_prompts += 1
                wrong_maj_pos_adv_sum += float(np.mean(np.maximum(adv[is_corr == 0], 0.0))) if np.any(is_corr == 0) else 0.0

        audit = {
            "wrong_positive_mass": spurious_pos_adv_sum,
            "correct_positive_mass": true_pos_adv_sum,
            "reward_fp_rate": float(n_fp / max(n_pos_pred, 1)),
            "reward_fn_rate": float(n_fn / max(n_true_corr, 1)),
            "spurious_pos_adv_frac": float(
                spurious_pos_adv_sum / max(spurious_pos_adv_sum + true_pos_adv_sum, 1e-6)
            ),
            "wrong_maj_mean_pos_adv": float(wrong_maj_pos_adv_sum / max(wrong_maj_prompts, 1)),
            "mean_abs_adv": float(np.mean([float(np.mean(np.abs(a))) for a in adv_list])),
        }

    return AdvantageBatchOutput(advantages=adv_list, raw_rewards=rew_list, audit_stats=audit)


def build_pc_drdpo_pairs(
    pr: PromptPosteriorResult,
    max_pairs_per_prompt: int = 8,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[Tuple[int, int]], float, Optional[int]]:
    """Build winner/loser rollout index pairs for the historical pairwise DPO variant.

    Returns:
      - pairs: list of (win_idx, lose_idx) rollout indices
      - kappa: majority fraction in [0, 1] (used for beta_x = 2 * kappa)
      - unanimous_winner_idx: representative winner index if unanimous (for NLL replay cache), else None
    """
    if rng is None:
        rng = np.random.default_rng(0)
    G = len(pr.rollout_to_cluster)
    if len(pr.raw_counts) == 0:
        return [], 0.0, None

    maj_cid = int(np.argmax(pr.raw_counts))
    kappa = float(pr.raw_counts[maj_cid] / max(float(G), 1.0))
    winners = [i for i, c in enumerate(pr.rollout_to_cluster) if c == maj_cid]
    losers = [i for i, c in enumerate(pr.rollout_to_cluster) if c != maj_cid]

    if len(losers) == 0:
        # Unanimous prompt -> eligible for unanimous NLL cache
        return [], kappa, int(winners[0])

    if len(winners) == 0:
        return [], kappa, None

    n_pairs = min(max_pairs_per_prompt, max(len(winners), len(losers)))
    w_sel = rng.choice(winners, size=n_pairs, replace=len(winners) < n_pairs)
    l_sel = rng.choice(losers, size=n_pairs, replace=len(losers) < n_pairs)
    pairs = [(int(w), int(l)) for w, l in zip(w_sel, l_sel)]
    return pairs, kappa, None
