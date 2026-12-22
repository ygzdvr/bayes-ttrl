"""Open-Universe, Correlation-Aware Empirical-Bayes Posterior over Latent Truth a*.

Implements the hierarchical Beta-Binomial + Pitman-Yor EPPF generative model:
  - Latent competence theta ~ Beta(a_theta, b_theta)
  - Each independent rollout i draws z_i ~ Bernoulli(theta):
      * z_i = 1: emits a_i = a*, trace quality s_i ~ N(mu_1, sigma_1^2)
      * z_i = 0: emits wrong answer a_i ~ PYP(alpha_e, d_e) (open-ended math)
                 or Dir(alpha_e / (C-1)) over C-1 wrong options (closed MCQ),
                 trace quality s_i ~ N(mu_0, sigma_0^2)
  - Integrating out theta in closed form yields exact analytic log Bayes factors
    comparing each observed answer hypothesis H_k against the open-universe unseen
    hypothesis H_perp ("none of the sampled answers is right").

Also preserves nested models M0 -> M4 for Experiment 1 Bayesian model comparison:
  - M0: Raw Majority Vote plug-in distribution
  - M1: Closed-Universe Dirichlet-Multinomial (i.i.d. counts, no unseen atom)
  - M2: Open-Universe Beta-PYP EPPF (explicit unseen-answer atom perp)
  - M3: M2 + Hinged Correlation-Discounted Effective Counts (Kish / log-damped)
  - M4: Full Bayes-TTRL (M3 + Hierarchical Empirical-Bayes NIG CoT-Quality Mixture)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import gammaln

from .answer_parser import INVALID_ANSWER, cluster_answers, strip_final_answer_from_cot


def _log_beta(a: float, b: float) -> float:
    return float(gammaln(a) + gammaln(b) - gammaln(a + b))


@dataclass
class BayesPosteriorConfig:
    # Generative model / prior family:
    #   "beta_pyp_eppf" (default, exact Beta-Binomial + PYP/MCQ-Dirichlet EPPF)
    #   "pyp" (predictive PYP), "dirichlet_mcq", "dirichlet_closed", "raw_mv"
    prior_type: str = "beta_pyp_eppf"

    # Beta-PYP EPPF generative parameters
    a_theta: float = 1.0
    b_theta: float = 1.5
    alpha_e: float = 2.0
    d_e: float = 0.50
    temper_bf: float = 0.70       # effective-sample tempering accounting for shared-prompt rollout correlation
    log_prior_perp: float = 1.0   # extra log weight, zero for exact open partition model
    legacy_mcq: bool = False  # for exact replay of the historical training runs only

    # Legacy predictive PYP / Dirichlet parameters (used when prior_type != beta_pyp_eppf)
    pyp_alpha: float = 2.0
    pyp_d: float = 0.50
    mcq_alpha: float = 2.0

    # Correlated-reasoning discounting (hinged log-damped or classic Kish)
    corr_mode: str = "ngram_jaccard"  # "none", "hidden_cosine", "ngram_jaccard", "hybrid"
    corr_style: str = "hinged_log"    # "hinged_log", "kish"
    gamma_corr: float = 0.40
    corr_hinge: float = 0.30          # only discounts excess copy-paste similarity above hinge
    ngram_n: int = 3

    # Asymmetric Empirical-Bayes CoT-quality likelihood
    use_quality_likelihood: bool = True
    quality_signal: str = "neg_entropy"  # "neg_entropy", "self_certainty", "mean_logprob", "hybrid"
    quality_norm: str = "global"         # "global", "prompt", "both"
    tau_likelihood: float = 0.35
    rho_prompt_quality: float = 0.25     # intra-prompt random-effect correlation capping cluster LLR weight
    em_iters: int = 3
    mu1_prior: float = 0.45
    mu0_prior: float = -0.25
    kappa0: float = 25.0
    nu0: float = 25.0
    sigma0_sq: float = 1.0
    min_mu_gap: float = 0.05
    max_llr_clip: float = 6.0


@dataclass
class PromptRolloutData:
    """Per-prompt observations extracted from G rollouts."""
    uid: str
    task_type: str  # "math" or "mcq"
    num_choices: int
    texts: List[str]
    extracted_answers: List[str]
    mean_entropies: np.ndarray        # shape (G,) - mean token entropy h_bar_i
    self_certainties: np.ndarray      # shape (G,) - mean KL(U || pi) >= 0 (higher = sharper)
    mean_logprobs: np.ndarray         # shape (G,) - length-normalized log-prob
    hidden_states: Optional[np.ndarray] = None  # shape (G, D) l2-normalized response mean-pooled hidden states
    particle_ids: Optional[np.ndarray] = None   # shape (G,) int in [0, M-1]
    cached_excess: Optional[np.ndarray] = None  # precomputed excess n-gram similarities
    cached_clusters: Optional[Tuple[List[str], List[int], List[List[int]]]] = None


@dataclass
class PromptPosteriorResult:
    uid: str
    canonical_answers: List[str]      # length K
    rollout_to_cluster: List[int]     # length G (-1 for INVALID)
    cluster_members: List[List[int]]  # length K
    raw_counts: np.ndarray            # shape (K,)
    eff_counts: np.ndarray            # shape (K,)
    within_corrs: np.ndarray          # shape (K,)
    prior_probs: np.ndarray           # shape (K,)
    prior_perp: float
    cluster_llrs: np.ndarray          # shape (K,)
    post_probs: np.ndarray            # shape (K,)  q(a^(k) | x)
    post_perp: float                  # q(perp | x)
    rollout_post_probs: np.ndarray    # shape (G,)  q(a_i | x), 0.0 for INVALID
    valid_mask: np.ndarray            # shape (G,) bool
    top_answer: str
    top_prob: float
    log_marginal_evidence: float      # log Z(x) under the model


@dataclass
class EMState:
    mu1: float
    var1: float
    mu0: float
    var0: float


def _extract_token_ngrams(text: str, n: int = 3) -> set:
    cot = strip_final_answer_from_cot(text)[:2500].lower()
    tokens = re.findall(r"[a-z0-9]+|[+\-*/=^(){}\[\]\\]", cot)[:300]
    if len(tokens) < n:
        return set(tokens)
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _compute_similarity_matrix(
    rollout_data: PromptRolloutData,
    valid_indices: List[int],
    corr_mode: str,
    ngram_n: int = 3,
) -> Optional[np.ndarray]:
    gv = len(valid_indices)
    if corr_mode == "none" or gv < 2:
        return None

    sim_hidden = None
    sim_ngram = None

    if corr_mode in ("hidden_cosine", "hybrid"):
        if rollout_data.hidden_states is not None:
            H = rollout_data.hidden_states[valid_indices].astype(np.float32)
            norms = np.linalg.norm(H, axis=1, keepdims=True)
            H = H / np.maximum(norms, 1e-8)
            sim_hidden = np.clip(H @ H.T, -1.0, 1.0)
        elif corr_mode == "hidden_cosine":
            corr_mode = "ngram_jaccard"

    if corr_mode in ("ngram_jaccard", "hybrid"):
        ngrams = [_extract_token_ngrams(rollout_data.texts[i], n=ngram_n) for i in valid_indices]
        sim_ngram = np.eye(gv, dtype=np.float32)
        for a in range(gv):
            sa = ngrams[a]
            la = len(sa)
            for b in range(a + 1, gv):
                sb = ngrams[b]
                if la == 0 and len(sb) == 0:
                    jac = 1.0
                elif la == 0 or len(sb) == 0:
                    jac = 0.0
                else:
                    inter = len(sa.intersection(sb))
                    union = la + len(sb) - inter
                    jac = inter / max(union, 1)
                sim_ngram[a, b] = jac
                sim_ngram[b, a] = jac

    if sim_hidden is not None and sim_ngram is not None:
        return 0.5 * sim_hidden + 0.5 * sim_ngram
    return sim_hidden if sim_hidden is not None else sim_ngram


def compute_kish_effective_counts(
    rollout_data: PromptRolloutData,
    cluster_members: List[List[int]],
    rollout_to_cluster: List[int],
    corr_mode: str,
    gamma_corr: float,
    ngram_n: int = 3,
    corr_style: str = "hinged_log",
    corr_hinge: float = 0.30,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute raw counts n_k, within-cluster excess similarity rho_bar_k, and effective counts n_tilde_k."""
    K = len(cluster_members)
    raw_counts = np.array([len(m) for m in cluster_members], dtype=np.float64)
    within_corrs = np.zeros(K, dtype=np.float64)

    if corr_mode == "none" or gamma_corr <= 0.0 or K == 0:
        return raw_counts, within_corrs, raw_counts.copy()

    valid_indices = [i for i, cid in enumerate(rollout_to_cluster) if cid >= 0]
    gv = len(valid_indices)
    if gv < 2:
        return raw_counts, within_corrs, raw_counts.copy()

    if rollout_data.cached_excess is not None:
        if corr_mode != "ngram_jaccard" or ngram_n != 3:
            raise ValueError("The compact pool contains only trigram similarities")
        rho = np.array(rollout_data.cached_excess, dtype=float)
        if rho.shape != raw_counts.shape or not np.all((0 <= rho) & (rho <= 1)):
            raise ValueError("Invalid cached cluster similarities")
        return raw_counts, rho, discount_counts(raw_counts, rho, gamma_corr, corr_style, corr_hinge)
    S = _compute_similarity_matrix(rollout_data, valid_indices, corr_mode=corr_mode, ngram_n=ngram_n)
    if S is None:
        return raw_counts, within_corrs, raw_counts.copy()

    pos_map = {orig_idx: pos for pos, orig_idx in enumerate(valid_indices)}
    cids = np.array([rollout_to_cluster[i] for i in valid_indices], dtype=np.int32)

    diff_mask = cids[:, None] != cids[None, :]
    if np.any(diff_mask):
        rho_base = float(np.median(S[diff_mask]))
    else:
        rho_base = 0.50 if corr_mode == "hidden_cosine" else 0.15

    denom = max(1.0 - rho_base, 1e-4)
    eff_counts = raw_counts.copy()

    for k, members in enumerate(cluster_members):
        nk = len(members)
        if nk < 2:
            within_corrs[k] = 0.0
            eff_counts[k] = float(nk)
            continue
        pos = [pos_map[i] for i in members]
        sub = S[np.ix_(pos, pos)]
        iu = np.triu_indices(nk, k=1)
        pair_sims = sub[iu]
        excess = np.clip((pair_sims - rho_base) / denom, 0.0, 1.0)
        rho_k = float(np.mean(excess))
        within_corrs[k] = rho_k

    return raw_counts, within_corrs, discount_counts(raw_counts, within_corrs, gamma_corr, corr_style, corr_hinge)


def discount_counts(n, rho, gamma, style, hinge):
    if style == "kish":
        return n / (1 + gamma * (n - 1) * rho)
    hinged = np.maximum(rho - hinge, 0.) / max(1. - hinge, 1e-4)
    return n / (1 + gamma * hinged * np.log(n))


def compute_count_log_bfs_and_prior(
    eff_counts: np.ndarray,
    task_type: str,
    num_choices: int,
    cfg: BayesPosteriorConfig,
) -> Tuple[np.ndarray, float, np.ndarray, float]:
    """Compute per-cluster log Bayes factors (relative to perp), log_prior_perp, and count-only posteriors."""
    K = len(eff_counts)
    Gt = float(np.sum(eff_counts))
    if K == 0 or Gt <= 0.0:
        return np.zeros(0, dtype=np.float64), 0.0, np.zeros(0, dtype=np.float64), 1.0

    ptype = cfg.prior_type
    if ptype == "beta_pyp_eppf":
        lbf = np.zeros(K, dtype=np.float64)
        lb0 = _log_beta(cfg.a_theta, cfg.b_theta + Gt)
        if task_type == "mcq" and num_choices > 1:
            if K > num_choices:
                raise ValueError("More distinct answers than choices")
            C = float(num_choices)
            a_err = cfg.alpha_e / max(C - 1.0, 1.0)
            for k in range(K):
                nk = float(eff_counts[k])
                lb_k = _log_beta(cfg.a_theta + nk, cfg.b_theta + Gt - nk) - lb0
                eppf_diff = (
                    (gammaln(cfg.alpha_e + Gt) - gammaln(cfg.alpha_e + Gt - nk))
                    - (gammaln(a_err + nk) - gammaln(a_err))
                )
                lbf[k] = cfg.temper_bf * (lb_k + eppf_diff)
            # Each observed candidate was scored relative to ONE unseen option.
            # Uniform prior over the C options gives multiplicity C-K, even
            # when individual likelihood ratios are subsequently tempered.
            if cfg.legacy_mcq:
                log_p_perp = cfg.log_prior_perp + math.log(max((C - K) / C, .05))
            else:
                log_p_perp = math.log(C - K) if K < C else -math.inf
        else:
            for k in range(K):
                nk = float(eff_counts[k])
                lb_k = _log_beta(cfg.a_theta + nk, cfg.b_theta + Gt - nk) - lb0
                eppf_diff = (
                    (gammaln(cfg.alpha_e + Gt) - gammaln(cfg.alpha_e + Gt - nk))
                    - math.log(max(cfg.alpha_e + (K - 1) * cfg.d_e, 1e-6))
                    - (gammaln(max(nk - cfg.d_e, 1e-4)) - gammaln(1.0 - cfg.d_e))
                )
                lbf[k] = cfg.temper_bf * (lb_k + eppf_diff)
            log_p_perp = cfg.log_prior_perp

        ml = max(float(np.max(lbf)), log_p_perp)
        uk = np.exp(lbf - ml)
        up = math.exp(log_p_perp - ml)
        Z = float(np.sum(uk)) + up
        return lbf, log_p_perp, uk / Z, up / Z

    # Legacy predictive priors (M0, M1, predictive PYP)
    if ptype == "auto":
        ptype = "dirichlet_mcq" if (task_type == "mcq" and num_choices > 0) else "pyp"

    if ptype == "raw_mv":
        probs = eff_counts / Gt
        perp = 0.0
    elif ptype == "dirichlet_closed":
        alpha_k = cfg.pyp_alpha / max(K, 1)
        probs = (eff_counts + alpha_k) / (Gt + cfg.pyp_alpha)
        perp = 0.0
    elif ptype == "dirichlet_mcq":
        C = max(num_choices, K)
        a_per = cfg.mcq_alpha / float(C)
        denom = Gt + cfg.mcq_alpha
        probs = (eff_counts + a_per) / denom
        perp = max(0.0, float(C - K) * a_per / denom)
        tot = float(np.sum(probs)) + perp
        probs, perp = probs / tot, perp / tot
    else:
        alpha = max(cfg.pyp_alpha, 1e-6)
        d = float(np.clip(cfg.pyp_d, 0.0, 0.95))
        num = np.maximum(eff_counts - d, 1e-6)
        perp_num = alpha + K * d
        denom = float(np.sum(num)) + perp_num
        probs, perp = num / denom, perp_num / denom

    lbf = np.log(np.maximum(probs, 1e-12))
    log_p_perp = math.log(max(perp, 1e-12)) if perp > 0.0 else -1e18
    return lbf, log_p_perp, probs, perp


def _raw_quality_vector(rd: PromptRolloutData, signal: str) -> np.ndarray:
    if signal == "neg_entropy":
        return -np.asarray(rd.mean_entropies, dtype=np.float64)
    if signal == "self_certainty":
        sc = np.asarray(rd.self_certainties, dtype=np.float64)
        # Guard against any pre-fix negative KL pools
        return -sc if float(np.mean(sc)) < 0.0 else sc
    if signal == "mean_logprob":
        return np.asarray(rd.mean_logprobs, dtype=np.float64)
    if signal == "hybrid":
        sc = np.asarray(rd.self_certainties, dtype=np.float64)
        if float(np.mean(sc)) < 0.0:
            sc = -sc
        return 0.5 * sc - 0.5 * np.asarray(rd.mean_entropies, dtype=np.float64)
    raise ValueError(f"Unknown quality_signal: {signal}")


def _standardize_batch_qualities(
    batch: Sequence[PromptRolloutData],
    valid_masks: Sequence[np.ndarray],
    cfg: BayesPosteriorConfig,
) -> List[np.ndarray]:
    if cfg.quality_signal == "hybrid":
        sc_raw = []
        for rd in batch:
            sc = np.asarray(rd.self_certainties, dtype=np.float64)
            if float(np.mean(sc)) < 0.0:
                sc = -sc
            sc_raw.append(sc)
        ne_raw = [-np.asarray(rd.mean_entropies, dtype=np.float64) for rd in batch]
        sc_all = np.concatenate([x[m] for x, m in zip(sc_raw, valid_masks) if np.any(m)]) if any(np.any(m) for m in valid_masks) else np.zeros(1)
        ne_all = np.concatenate([x[m] for x, m in zip(ne_raw, valid_masks) if np.any(m)]) if any(np.any(m) for m in valid_masks) else np.zeros(1)
        sc_m, sc_s = float(np.mean(sc_all)), float(np.std(sc_all)) + 1e-6
        ne_m, ne_s = float(np.mean(ne_all)), float(np.std(ne_all)) + 1e-6
        raw_list = [0.5 * ((sc - sc_m) / sc_s) + 0.5 * ((ne - ne_m) / ne_s) for sc, ne in zip(sc_raw, ne_raw)]
    else:
        raw_list = [_raw_quality_vector(rd, cfg.quality_signal) for rd in batch]

    all_valid = [r[m] for r, m in zip(raw_list, valid_masks) if np.any(m)]
    if all_valid:
        cat = np.concatenate(all_valid)
        g_mean = float(np.mean(cat))
        g_std = float(np.std(cat)) + 1e-6
    else:
        g_mean, g_std = 0.0, 1.0

    out: List[np.ndarray] = []
    for r, m in zip(raw_list, valid_masks):
        s_glob = np.clip((r - g_mean) / g_std, -4.0, 4.0)
        if cfg.quality_norm == "global":
            s = s_glob
        elif cfg.quality_norm == "prompt":
            if np.sum(m) >= 2:
                pm = float(np.mean(r[m]))
                ps = float(np.std(r[m])) + 1e-6
                s = np.clip((r - pm) / ps, -4.0, 4.0)
            else:
                s = np.zeros_like(r)
        elif cfg.quality_norm == "both":
            if np.sum(m) >= 2:
                pm = float(np.mean(r[m]))
                ps = float(np.std(r[m])) + 1e-6
                s_p = np.clip((r - pm) / ps, -4.0, 4.0)
            else:
                s_p = np.zeros_like(r)
            s = 0.5 * s_glob + 0.5 * s_p
        else:
            raise ValueError(f"Unknown quality_norm: {cfg.quality_norm}")
        out.append(s)
    return out


def _normal_llr(s: np.ndarray, mu1: float, var1: float, mu0: float, var0: float) -> np.ndarray:
    lp1 = -0.5 * (math.log(2.0 * math.pi * var1) + ((s - mu1) ** 2) / var1)
    lp0 = -0.5 * (math.log(2.0 * math.pi * var0) + ((s - mu0) ** 2) / var0)
    return lp1 - lp0


def infer_batch_posteriors(
    batch: Sequence[PromptRolloutData],
    cfg: BayesPosteriorConfig,
    init_em_state: Optional[EMState] = None,
) -> Tuple[List[PromptPosteriorResult], EMState]:
    """Collapsed count inference with optional power scores and empirical-Bayes quality."""
    B = len(batch)
    precomp = []
    valid_masks: List[np.ndarray] = []

    for rd in batch:
        if rd.cached_clusters is not None:
            canonical, r2c, members = rd.cached_clusters
        else:
            canonical, r2c, members = cluster_answers(rd.extracted_answers, task_type=rd.task_type)
            rd.cached_clusters = (canonical, r2c, members)
        vmask = np.array([c >= 0 for c in r2c], dtype=bool)
        valid_masks.append(vmask)

        raw_counts, within_corrs, eff_counts = compute_kish_effective_counts(
            rd,
            members,
            r2c,
            corr_mode=cfg.corr_mode,
            gamma_corr=cfg.gamma_corr,
            ngram_n=cfg.ngram_n,
            corr_style=cfg.corr_style,
            corr_hinge=cfg.corr_hinge,
        )
        lbf, log_p_perp, prior_probs, prior_perp = compute_count_log_bfs_and_prior(
            eff_counts, task_type=rd.task_type, num_choices=rd.num_choices, cfg=cfg
        )
        precomp.append((canonical, r2c, members, raw_counts, within_corrs, eff_counts, lbf, log_p_perp, prior_probs, prior_perp))

    em_state = (
        EMState(init_em_state.mu1, init_em_state.var1, init_em_state.mu0, init_em_state.var0)
        if init_em_state is not None
        else EMState(cfg.mu1_prior, cfg.sigma0_sq, cfg.mu0_prior, cfg.sigma0_sq)
    )

    if not cfg.use_quality_likelihood or cfg.tau_likelihood <= 0.0:
        results: List[PromptPosteriorResult] = []
        for idx, rd in enumerate(batch):
            canonical, r2c, members, raw_counts, within_corrs, eff_counts, _, _, prior_probs, prior_perp = precomp[idx]
            G = len(rd.extracted_answers)
            r_probs = np.zeros(G, dtype=np.float64)
            for i, cid in enumerate(r2c):
                if cid >= 0:
                    r_probs[i] = prior_probs[cid]
            if len(canonical) > 0:
                best_k = int(np.argmax(prior_probs))
                top_ans = canonical[best_k]
                top_p = float(prior_probs[best_k])
            else:
                top_ans = INVALID_ANSWER
                top_p = 0.0
            results.append(
                PromptPosteriorResult(
                    uid=rd.uid,
                    canonical_answers=canonical,
                    rollout_to_cluster=r2c,
                    cluster_members=members,
                    raw_counts=raw_counts,
                    eff_counts=eff_counts,
                    within_corrs=within_corrs,
                    prior_probs=prior_probs,
                    prior_perp=prior_perp,
                    cluster_llrs=np.zeros(len(canonical), dtype=np.float64),
                    post_probs=prior_probs.copy(),
                    post_perp=prior_perp,
                    rollout_post_probs=r_probs,
                    valid_mask=valid_masks[idx],
                    top_answer=top_ans,
                    top_prob=top_p,
                    log_marginal_evidence=0.0,
                )
            )
        return results, em_state

    s_list = _standardize_batch_qualities(batch, valid_masks, cfg)
    cur_post_probs = [p[8].copy() for p in precomp]
    cur_post_perp = [p[9] for p in precomp]
    cur_cluster_llrs = [np.zeros(len(p[0]), dtype=np.float64) for p in precomp]
    cur_log_Z = [0.0] * B

    alpha_ig0 = 0.5 * cfg.nu0
    beta_ig0 = 0.5 * cfg.nu0 * cfg.sigma0_sq

    def _e_step(state: EMState):
        for idx in range(B):
            canonical, r2c, members, raw_counts, within_corrs, eff_counts, lbf, log_p_perp, _, prior_perp = precomp[idx]
            K = len(canonical)
            if K == 0:
                cur_post_probs[idx] = np.zeros(0, dtype=np.float64)
                cur_post_perp[idx] = 1.0
                cur_cluster_llrs[idx] = np.zeros(0, dtype=np.float64)
                cur_log_Z[idx] = 0.0
                continue

            s_vec = s_list[idx]
            llrs_i = _normal_llr(s_vec, state.mu1, state.var1, state.mu0, state.var0)
            cluster_llrs = np.zeros(K, dtype=np.float64)
            for k, mem in enumerate(members):
                nk_eff = float(eff_counts[k])
                psi_k = nk_eff / (1.0 + cfg.rho_prompt_quality * max(nk_eff - 1.0, 0.0))
                mean_llr_k = float(np.mean(llrs_i[mem]))
                cluster_llrs[k] = float(np.clip(psi_k * mean_llr_k, -cfg.max_llr_clip, cfg.max_llr_clip))

            log_terms = lbf + cfg.tau_likelihood * cluster_llrs
            has_perp = (prior_perp > 0.0) and (log_p_perp > -1e12)
            max_log = max(float(np.max(log_terms)), log_p_perp) if has_perp else float(np.max(log_terms))

            unnorm_k = np.exp(log_terms - max_log)
            unnorm_perp = math.exp(log_p_perp - max_log) if has_perp else 0.0
            Z_shift = float(np.sum(unnorm_k)) + unnorm_perp

            cur_post_probs[idx] = unnorm_k / Z_shift
            cur_post_perp[idx] = unnorm_perp / Z_shift
            cur_cluster_llrs[idx] = cluster_llrs
            cur_log_Z[idx] = max_log + math.log(max(Z_shift, 1e-12))

    for _ in range(max(cfg.em_iters, 1)):
        w1_list, w0_list, s_valid_list = [], [], []
        for idx in range(B):
            _, r2c, _, raw_counts, _, eff_counts, _, _, _, _ = precomp[idx]
            q_k = cur_post_probs[idx]
            s_vec = s_list[idx]
            for i, cid in enumerate(r2c):
                if cid < 0:
                    continue
                corr_w = float(eff_counts[cid] / max(raw_counts[cid], 1.0))
                p_corr = float(q_k[cid])
                w1_list.append(corr_w * p_corr)
                w0_list.append(corr_w * (1.0 - p_corr))
                s_valid_list.append(float(s_vec[i]))

        if len(s_valid_list) >= 4:
            s_arr = np.asarray(s_valid_list, dtype=np.float64)
            w1 = np.asarray(w1_list, dtype=np.float64)
            w0 = np.asarray(w0_list, dtype=np.float64)

            N1 = float(np.sum(w1))
            N0 = float(np.sum(w0))
            mean1 = float(np.sum(w1 * s_arr) / max(N1, 1e-6))
            mean0 = float(np.sum(w0 * s_arr) / max(N0, 1e-6))
            S1 = float(np.sum(w1 * ((s_arr - mean1) ** 2)))
            S0 = float(np.sum(w0 * ((s_arr - mean0) ** 2)))

            mu1_post = (cfg.kappa0 * cfg.mu1_prior + N1 * mean1) / (cfg.kappa0 + N1)
            mu0_post = (cfg.kappa0 * cfg.mu0_prior + N0 * mean0) / (cfg.kappa0 + N0)

            var1_post = (
                beta_ig0 + 0.5 * S1 + 0.5 * (cfg.kappa0 * N1 / (cfg.kappa0 + N1)) * ((mean1 - cfg.mu1_prior) ** 2)
            ) / (alpha_ig0 + 0.5 * N1 + 1.0)
            var0_post = (
                beta_ig0 + 0.5 * S0 + 0.5 * (cfg.kappa0 * N0 / (cfg.kappa0 + N0)) * ((mean0 - cfg.mu0_prior) ** 2)
            ) / (alpha_ig0 + 0.5 * N0 + 1.0)

            if mu1_post < mu0_post + cfg.min_mu_gap:
                mid = 0.5 * (mu1_post + mu0_post)
                mu1_post = mid + 0.5 * cfg.min_mu_gap
                mu0_post = mid - 0.5 * cfg.min_mu_gap

            em_state.mu1 = float(np.clip(mu1_post, -2.0, 3.0))
            em_state.mu0 = float(np.clip(mu0_post, -3.0, 2.0))
            em_state.var1 = float(np.clip(var1_post, 0.25, 4.0))
            em_state.var0 = float(np.clip(var0_post, 0.25, 4.0))

        _e_step(em_state)

    results = []
    for idx, rd in enumerate(batch):
        canonical, r2c, members, raw_counts, within_corrs, eff_counts, _, _, prior_probs, prior_perp = precomp[idx]
        q_k = cur_post_probs[idx]
        q_perp = cur_post_perp[idx]
        G = len(rd.extracted_answers)
        r_probs = np.zeros(G, dtype=np.float64)
        for i, cid in enumerate(r2c):
            if cid >= 0:
                r_probs[i] = q_k[cid]
        if len(canonical) > 0:
            best_k = int(np.argmax(q_k))
            top_ans = canonical[best_k]
            top_p = float(q_k[best_k])
        else:
            top_ans = INVALID_ANSWER
            top_p = 0.0

        results.append(
            PromptPosteriorResult(
                uid=rd.uid,
                canonical_answers=canonical,
                rollout_to_cluster=r2c,
                cluster_members=members,
                raw_counts=raw_counts,
                eff_counts=eff_counts,
                within_corrs=within_corrs,
                prior_probs=prior_probs,
                prior_perp=prior_perp,
                cluster_llrs=cur_cluster_llrs[idx],
                post_probs=q_k,
                post_perp=q_perp,
                rollout_post_probs=r_probs,
                valid_mask=valid_masks[idx],
                top_answer=top_ans,
                top_prob=top_p,
                log_marginal_evidence=cur_log_Z[idx],
            )
        )

    return results, em_state


def make_nested_model_config(model_id: str, **overrides) -> BayesPosteriorConfig:
    """Factory for Experiment 1's nested probabilistic models M0..M4."""
    mid = model_id.upper()
    if mid == "M0":
        cfg = BayesPosteriorConfig(
            prior_type="raw_mv",
            corr_mode="none",
            gamma_corr=0.0,
            use_quality_likelihood=False,
            tau_likelihood=0.0,
        )
    elif mid == "M1":
        cfg = BayesPosteriorConfig(
            prior_type="dirichlet_closed",
            pyp_alpha=2.0,
            corr_mode="none",
            gamma_corr=0.0,
            use_quality_likelihood=False,
            tau_likelihood=0.0,
        )
    elif mid == "M2":
        cfg = BayesPosteriorConfig(
            prior_type="beta_pyp_eppf",
            a_theta=1.0,
            b_theta=1.5,
            alpha_e=2.0,
            d_e=0.50,
            temper_bf=0.70,
            log_prior_perp=1.0,
            corr_mode="none",
            gamma_corr=0.0,
            use_quality_likelihood=False,
            tau_likelihood=0.0,
        )
    elif mid == "M3":
        cfg = BayesPosteriorConfig(
            prior_type="beta_pyp_eppf",
            a_theta=1.0,
            b_theta=1.5,
            alpha_e=2.0,
            d_e=0.50,
            temper_bf=0.70,
            log_prior_perp=1.0,
            corr_mode="ngram_jaccard",
            corr_style="hinged_log",
            gamma_corr=0.40,
            corr_hinge=0.30,
            use_quality_likelihood=False,
            tau_likelihood=0.0,
        )
    elif mid == "M4":
        cfg = BayesPosteriorConfig(
            prior_type="beta_pyp_eppf",
            a_theta=1.0,
            b_theta=1.5,
            alpha_e=2.0,
            d_e=0.50,
            temper_bf=0.70,
            log_prior_perp=1.0,
            corr_mode="ngram_jaccard",
            corr_style="hinged_log",
            gamma_corr=0.40,
            corr_hinge=0.30,
            use_quality_likelihood=True,
            quality_signal="neg_entropy",
            quality_norm="global",
            tau_likelihood=0.35,
        )
    else:
        raise ValueError(f"Unknown nested model id: {model_id}")

    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise ValueError(f"Unknown BayesPosteriorConfig field: {k}")
        setattr(cfg, k, v)
    return cfg
