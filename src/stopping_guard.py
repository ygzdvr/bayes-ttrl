"""Label-free posterior-vote agreement and ensemble disagreement.

Historical class and JSON field names with 'preq' are kept for log compatibility.
These scores reuse the same batch. They are not predictive log likelihoods.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .bayes_posterior import PromptPosteriorResult
from .metrics import compute_bald_decomposition


@dataclass
class EpochPrequentialStats:
    epoch: int
    preq_log_evidence: float
    raw_predictive_loglik: float
    mean_kl_to_base: float
    mean_h_total: float
    mean_h_aleatoric: float
    mean_bald_mi: float
    epistemic_ratio: float
    flip_rate: float
    mean_perp_prob: float
    should_stop: bool = False
    stop_reason: str = ""


class PrequentialStoppingGuard:
    """Tracks within-batch agreement and ensemble disagreement."""

    def __init__(
        self,
        beta_kl: float = 0.01,
        patience: int = 3,
        min_epochs: int = 2,
        er_rise_patience: int = 2,
        er_min_delta: float = 0.015,
        evidence_tol: float = 1e-3,
        max_flip_surge: float = 0.25,
    ):
        self.beta_kl = beta_kl
        self.patience = patience
        self.min_epochs = min_epochs
        self.er_rise_patience = er_rise_patience
        self.er_min_delta = er_min_delta
        self.evidence_tol = evidence_tol
        self.max_flip_surge = max_flip_surge

        self.history: List[EpochPrequentialStats] = []
        self.best_epoch: int = 0
        self.best_evidence: float = -1e18
        self.no_improve_count: int = 0
        self.er_diverge_count: int = 0
        self.min_flip_rate: float = 1.0
        self._prev_epoch_top_answers: Dict[str, str] = {}

        # Per-epoch running accumulators (collected BEFORE updates on each mini-batch)
        self._reset_accumulators()

    def _reset_accumulators(self):
        self._logliks: List[float] = []
        self._kls: List[float] = []
        self._h_totals: List[float] = []
        self._h_aleas: List[float] = []
        self._bald_mis: List[float] = []
        self._perps: List[float] = []
        self._cur_top_answers: Dict[str, str] = {}

    def observe_batch_pre_update(
        self,
        posteriors: Sequence[PromptPosteriorResult],
        particle_ids_list: Sequence[Optional[np.ndarray]],
        num_particles: int,
        batch_mean_kl: float,
    ) -> None:
        """Accumulate pre-update observations for a mini-batch."""
        self._kls.append(float(batch_mean_kl))
        for pr, pids in zip(posteriors, particle_ids_list):
            K = len(pr.post_probs)
            self._perps.append(float(pr.post_perp))
            self._cur_top_answers[pr.uid] = pr.top_answer

            if K > 0:
                p_emp = pr.raw_counts / max(float(np.sum(pr.raw_counts)), 1.0)
                # Within-batch overlap sum_k q(a_k) * p_bar(a_k)
                pred_overlap = float(np.sum(pr.post_probs * p_emp))
                self._logliks.append(math.log(max(pred_overlap, 1e-6)))
            else:
                self._logliks.append(math.log(1e-6))

            if pids is not None:
                ht, ha, mi = compute_bald_decomposition(pr.rollout_to_cluster, K, pids, num_particles)
            else:
                ht, ha, mi = compute_bald_decomposition(pr.rollout_to_cluster, K, [0] * len(pr.rollout_to_cluster), 1)
            self._h_totals.append(ht)
            self._h_aleas.append(ha)
            self._bald_mis.append(mi)

    def end_epoch(self, epoch: int) -> EpochPrequentialStats:
        """Finalize epoch diagnostics, update best checkpoint tracker, and check stop triggers."""
        raw_ll = float(np.mean(self._logliks)) if self._logliks else -10.0
        mean_kl = float(np.mean(self._kls)) if self._kls else 0.0
        preq_ev = raw_ll - self.beta_kl * mean_kl

        h_tot = float(np.mean(self._h_totals)) if self._h_totals else 0.0
        h_alea = float(np.mean(self._h_aleas)) if self._h_aleas else 0.0
        mi = float(np.mean(self._bald_mis)) if self._bald_mis else 0.0
        er = float(mi / (h_tot + 1e-6))
        mean_perp = float(np.mean(self._perps)) if self._perps else 1.0

        # Cross-epoch majority flip rate
        if self._prev_epoch_top_answers:
            shared = [uid for uid in self._cur_top_answers if uid in self._prev_epoch_top_answers]
            flips = sum(1 for uid in shared if self._cur_top_answers[uid] != self._prev_epoch_top_answers[uid])
            flip_rate = float(flips / max(len(shared), 1))
        else:
            flip_rate = 0.0

        prev_stats = self.history[-1] if self.history else None
        if preq_ev > self.best_evidence + self.evidence_tol:
            self.best_evidence = preq_ev
            self.best_epoch = epoch
            self.no_improve_count = 0
        else:
            self.no_improve_count += 1

        # Detect epistemic divergence: ER rising while aleatoric entropy drops (conflicting lock-in)
        if prev_stats is not None:
            er_rose = (er - prev_stats.epistemic_ratio) > self.er_min_delta
            alea_fell = h_alea < prev_stats.mean_h_aleatoric - 1e-3
            if er_rose and alea_fell:
                self.er_diverge_count += 1
            else:
                self.er_diverge_count = 0

        if epoch >= 2 and flip_rate < self.min_flip_rate:
            self.min_flip_rate = flip_rate

        should_stop = False
        reason = ""
        if epoch >= self.min_epochs:
            if self.no_improve_count >= self.patience:
                should_stop = True
                reason = f"agreement_plateau(patience={self.patience}, best_epoch={self.best_epoch})"
            elif self.er_diverge_count >= self.er_rise_patience:
                should_stop = True
                reason = f"epistemic_divergence(ER_rise_streak={self.er_diverge_count}, best_epoch={self.best_epoch})"
            elif (
                epoch >= self.min_epochs + 2
                and self.no_improve_count >= 2
                and (flip_rate - self.min_flip_rate) > self.max_flip_surge
            ):
                should_stop = True
                reason = f"forgetting_flip_surge(flip={flip_rate:.3f}, min={self.min_flip_rate:.3f}, best_epoch={self.best_epoch})"

        stats = EpochPrequentialStats(
            epoch=epoch,
            preq_log_evidence=preq_ev,
            raw_predictive_loglik=raw_ll,
            mean_kl_to_base=mean_kl,
            mean_h_total=h_tot,
            mean_h_aleatoric=h_alea,
            mean_bald_mi=mi,
            epistemic_ratio=er,
            flip_rate=flip_rate,
            mean_perp_prob=mean_perp,
            should_stop=should_stop,
            stop_reason=reason,
        )
        self.history.append(stats)
        self._prev_epoch_top_answers = dict(self._cur_top_answers)
        self._reset_accumulators()
        return stats
