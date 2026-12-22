"""Collapsed open-answer model and label-free competence prior sensitivity."""

from itertools import product

import numpy as np
from scipy.special import betaln, gammaln, logsumexp, softmax

# One competence distribution per pool. The grid was chosen for sensitivity
# analysis, with neither labels nor validation loss entering inference.
GRID = list(product((0.125, 0.25, 0.5, 1.0, 2.0, 4.0), (0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0)))


def log_components(counts, grid=GRID, alpha=2.0, discount=0.5):
    """Log joint weights for each (a,b) vs. partition of all errors.

    The first K entries correspond to a marked correct block. The last
    corresponds to the empty correct block. Partition members are indexed,
    so no binomial coefficients are needed.
    """
    n = np.asarray(counts, dtype=float)
    if np.any(n <= 0) or np.any(n != n.astype(int)):
        raise ValueError("Expected integer block sizes")
    a, b = np.asarray(grid).T[:, :, None]
    m, k = n.sum(), len(n)
    if not k:
        return np.zeros((len(grid), 1))
    factor = (
        gammaln(alpha + m)
        - gammaln(alpha + m - n)
        - np.log(alpha + (k - 1) * discount)
        + gammaln(1 - discount)
        - gammaln(n - discount)
    )
    sizes = np.r_[n, 0.0]
    return betaln(a + sizes, b + m - sizes) - betaln(a, b) + np.r_[factor, 0.0]


def competence_sensitivity(all_counts):
    """LOO empirical Bayes, discrete hyperprior, and a zero-competence stress test.

    In the hierarchical model each question updates the LOO predictive
    distribution over hyperparameters once, via its partition likelihood.
    """
    joints = [log_components(n) for n in all_counts]
    loglik = np.array([logsumexp(t, axis=1) for t in joints])
    loo = loglik.sum(axis=0) - loglik
    base_idx = GRID.index((1.0, 1.5))
    nodes, weights = np.polynomial.legendre.leggauss(128)
    pi = (nodes + 1) / 2
    regular = np.exp(loglik[:, base_idx])
    mixture = np.log(pi[None, :] + regular[:, None] * (1 - pi[None, :]))
    loo_pi = softmax(mixture.sum(0) - mixture + np.log(weights), axis=1) @ pi
    result = []
    for joint, lp, spike in zip(joints, loo, loo_pi):
        exact = softmax(joint[base_idx])
        empirical = softmax(joint[np.argmax(lp)])
        hierarchical = softmax(logsumexp(lp[:, None] + joint, axis=0))
        mass = np.exp(joint[base_idx]) * (1 - spike)
        mass[-1] += spike
        result.append(
            {
                "Exact": exact,
                "GridEB": empirical,
                "Hierarchical": hierarchical,
                "Spike": mass / mass.sum(),
            }
        )
    return result
