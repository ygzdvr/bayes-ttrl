"""Unit tests for Bayes-TTRL mathematical invariants, parsers, rewards, BALD MI, and guard."""

import math
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.answer_parser import (
    INVALID_ANSWER,
    cluster_answers,
    extract_answer,
    grade_answer,
    math_answers_equivalent,
)
from src.bayes_posterior import (
    BayesPosteriorConfig,
    PromptRolloutData,
    infer_batch_posteriors,
    make_nested_model_config,
)
from src.metrics import compute_bald_decomposition, compute_aurc, compute_ece, evaluate_posteriors_against_gold
from src.rewards_baselines import compute_batch_advantages
from src.stopping_guard import PrequentialStoppingGuard


def test_parsers_and_clustering():
    assert extract_answer("Therefore the value is \\boxed{\\frac{1}{2}}.", "math") == "\\frac{1}{2}"
    assert extract_answer("No boxed answer here, truncated...", "math") == INVALID_ANSWER
    assert extract_answer("So option B is right. \\boxed{B}", "mcq", num_choices=10) == "B"
    assert extract_answer("The answer is (D).", "mcq", num_choices=4) == "D"
    assert extract_answer("The answer is (E).", "mcq", num_choices=4) == INVALID_ANSWER

    assert math_answers_equivalent("1/2", "\\frac{1}{2}")
    assert math_answers_equivalent("0.5", "\\frac{1}{2}")
    assert grade_answer("\\dfrac{2}{4}", "0.5", "math")

    ans = ["\\frac{1}{2}", "0.5", "1/2", "3", "3", INVALID_ANSWER]
    canon, r2c, members = cluster_answers(ans, "math")
    assert len(canon) == 2, f"Expected 2 clusters, got {canon}"
    assert len(members[0]) == 3 and len(members[1]) == 2
    assert r2c[-1] == -1
    print("[PASS] test_parsers_and_clustering")


def test_pyp_and_kish_discounting():
    # 10 near-identical copies of wrong answer "7" + 4 diverse derivations of right answer "42"
    G = 14
    D = 16
    rng = np.random.default_rng(0)

    v_copy = np.ones(D, dtype=np.float32)
    v_copy /= np.linalg.norm(v_copy)
    hids = np.zeros((G, D), dtype=np.float32)
    texts = []
    exts = []
    # 10 copy-paste traces for "7"
    for i in range(10):
        noise = rng.normal(0, 0.01, size=D).astype(np.float32)
        v = v_copy + noise
        hids[i] = v / np.linalg.norm(v)
        texts.append("First compute 3 + 4 = 7 by simple addition. So \\boxed{7}.")
        exts.append("7")
    # 4 orthogonal diverse derivations for "42"
    for j in range(4):
        v = np.zeros(D, dtype=np.float32)
        v[j * 3 : j * 3 + 3] = 1.0
        hids[10 + j] = v / np.linalg.norm(v)
        texts.append(f"Method {j}: using theorem {j*17+3} and algebraic step {j*99} gives \\boxed{{42}}.")
        exts.append("42")

    rd = PromptRolloutData(
        uid="p_corr",
        task_type="math",
        num_choices=0,
        texts=texts,
        extracted_answers=exts,
        mean_entropies=np.array([0.8] * 10 + [0.1] * 4, dtype=np.float32),
        self_certainties=np.array([2.0] * 10 + [7.5] * 4, dtype=np.float32),
        mean_logprobs=np.array([-0.8] * 10 + [-0.1] * 4, dtype=np.float32),
        hidden_states=hids,
    )

    # M2 (no corr, no quality) should pick "7"
    res_m2, _ = infer_batch_posteriors([rd], make_nested_model_config("M2"))
    assert abs(float(np.sum(res_m2[0].post_probs)) + res_m2[0].post_perp - 1.0) < 1e-10
    assert res_m2[0].top_answer == "7"

    # M3 (Kish corr discount, gamma=1.0) should collapse 10 copy-paste votes down near ~1.1 and flip to "42"!
    res_m3, _ = infer_batch_posteriors([rd], make_nested_model_config("M3", corr_mode="hidden_cosine", corr_style="kish", gamma_corr=1.0))
    assert abs(float(np.sum(res_m3[0].post_probs)) + res_m3[0].post_perp - 1.0) < 1e-10
    assert res_m3[0].eff_counts[0] < 1.5, f"Expected copy-paste cluster discounted <1.5, got {res_m3[0].eff_counts[0]}"
    assert res_m3[0].eff_counts[1] > 3.5, f"Expected diverse cluster kept >3.5, got {res_m3[0].eff_counts[1]}"
    assert res_m3[0].top_answer == "42", f"Expected M3 to flip to diverse 42, got {res_m3[0].top_answer}"

    # M4 (with Empirical-Bayes CoT quality) should further strengthen "42"
    res_m4, em = infer_batch_posteriors([rd], make_nested_model_config("M4", corr_mode="hidden_cosine", corr_style="kish", gamma_corr=1.0))
    assert abs(float(np.sum(res_m4[0].post_probs)) + res_m4[0].post_perp - 1.0) < 1e-10
    assert res_m4[0].top_answer == "42"
    assert res_m4[0].top_prob > res_m3[0].top_prob
    assert em.mu1 >= em.mu0 + 0.05
    print(
        f"[PASS] test_pyp_and_kish_discounting: raw=(10,4) -> eff=({res_m3[0].eff_counts[0]:.2f}, {res_m3[0].eff_counts[1]:.2f}), "
        f"M2={res_m2[0].top_answer}({res_m2[0].top_prob:.2f}) -> M3={res_m3[0].top_answer}({res_m3[0].top_prob:.2f}) -> M4={res_m4[0].top_answer}({res_m4[0].top_prob:.2f})"
    )


def test_advantages_and_grpo_blowup():
    # Dispersed prompt: 16 unique answers, top answer has count 2/18 (weak false plurality!)
    exts = ["wrong_plur", "wrong_plur"] + [f"ans_{i}" for i in range(16)]
    G = len(exts)
    rd = PromptRolloutData(
        uid="p_disp",
        task_type="math",
        num_choices=0,
        texts=[f"step \\boxed{{{a}}}" for a in exts],
        extracted_answers=exts,
        mean_entropies=np.full(G, 0.7, dtype=np.float32),
        self_certainties=np.full(G, 2.0, dtype=np.float32),
        mean_logprobs=np.full(G, -0.7, dtype=np.float32),
    )
    res_m2, _ = infer_batch_posteriors([rd], make_nested_model_config("M2", pyp_alpha=2.0, pyp_d=0.2))
    out_van = compute_batch_advantages("vanilla_ttrl", [rd], res_m2, gold_answers=["true_unseen"])
    out_bayes = compute_batch_advantages("bayes_ttrl", [rd], res_m2, gold_answers=["true_unseen"])
    out_a1 = compute_batch_advantages("bayes_ttrl", [rd], res_m2, gold_answers=["true_unseen"], ablate_std_div=True)

    van_max = float(np.max(out_van.advantages[0]))
    bayes_max = float(np.max(out_bayes.advantages[0]))
    a1_max = float(np.max(out_a1.advantages[0]))

    assert van_max > 2.5, f"Expected GRPO blowup > 2.5 on 2/18 plurality, got {van_max}"
    assert bayes_max < 0.25, f"Expected Bayes-TTRL strong attenuation < 0.25, got {bayes_max}"
    assert a1_max > 2.5, f"Expected Ablation A1 (+std-div) to restore blowup > 2.5, got {a1_max}"
    print(f"[PASS] test_advantages_and_grpo_blowup: Vanilla={van_max:.2f}, A1(+std)={a1_max:.2f}, Bayes-TTRL={bayes_max:.3f} (q_perp={res_m2[0].post_perp:.2f})")


def test_bald_and_stopping_guard():
    # 4 particles: 2 say cluster 0 deterministically, 2 say cluster 1 deterministically -> H_alea=0, BALD MI = ln(2)!
    r2c = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    pids = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    ht, ha, mi = compute_bald_decomposition(r2c, 2, pids, 4)
    assert abs(ha) < 1e-12
    assert abs(ht - math.log(2.0)) < 1e-10
    assert abs(mi - math.log(2.0)) < 1e-10

    # All 4 particles have identical 50/50 split -> H_alea = ln(2), BALD MI = 0!
    r2c_same = [0, 0, 1, 1] * 4
    ht2, ha2, mi2 = compute_bald_decomposition(r2c_same, 2, pids, 4)
    assert abs(mi2) < 1e-12
    assert abs(ha2 - math.log(2.0)) < 1e-10

    # Test guard triggers on epistemic divergence
    guard = PrequentialStoppingGuard(beta_kl=0.01, patience=5, min_epochs=2, er_rise_patience=2)
    # Construct synthetic posteriors where particles gradually lock into conflicting modes
    rd1 = PromptRolloutData("u1", "math", 0, ["\\boxed{1}"] * 8 + ["\\boxed{2}"] * 8, ["1"] * 8 + ["2"] * 8, np.zeros(16), np.ones(16), np.zeros(16))
    pr1, _ = infer_batch_posteriors([rd1], make_nested_model_config("M2"))
    # Epoch 1: mixed (MI=0)
    guard.observe_batch_pre_update(pr1, [np.array([0, 1, 2, 3] * 4)], 4, 0.01)
    s1 = guard.end_epoch(1)
    # Epoch 2: partial split
    guard.observe_batch_pre_update(pr1, [np.array([0, 0, 0, 1, 1, 1, 2, 3, 2, 2, 2, 3, 3, 3, 0, 1])], 4, 0.02)
    s2 = guard.end_epoch(2)
    # Epoch 3: complete conflicting lock-in (MI = ln2, ER = 1.0)
    guard.observe_batch_pre_update(pr1, [np.array([0] * 4 + [1] * 4 + [2] * 4 + [3] * 4)], 4, 0.03)
    s3 = guard.end_epoch(3)
    assert s3.should_stop and "epistemic_divergence" in s3.stop_reason, f"Expected epistemic_divergence stop, got {s3}"
    print(f"[PASS] test_bald_and_stopping_guard: ER trajectory = {s1.epistemic_ratio:.2f} -> {s2.epistemic_ratio:.2f} -> {s3.epistemic_ratio:.2f} ({s3.stop_reason})")


def test_mcq_dirichlet():
    exts = ["A", "A", "A", "B", "B", "C", INVALID_ANSWER, INVALID_ANSWER]
    rd = PromptRolloutData("mcq1", "mcq", 4, [f"\\boxed{{{a}}}" for a in exts], exts, np.zeros(8), np.ones(8), np.zeros(8))
    res, _ = infer_batch_posteriors([rd], make_nested_model_config("M2", prior_type="dirichlet_mcq", mcq_alpha=2.0))
    assert abs(float(np.sum(res[0].post_probs)) + res[0].post_perp - 1.0) < 1e-10
    # 1 unseen option (D) out of 4 with alpha=2.0 -> 0.5 / (6 + 2) = 0.0625
    assert abs(res[0].post_perp - 0.5 / 8.0) < 1e-10
    res_eppf, _ = infer_batch_posteriors([rd], make_nested_model_config("M2"))
    assert abs(float(np.sum(res_eppf[0].post_probs)) + res_eppf[0].post_perp - 1.0) < 1e-10
    print(f"[PASS] test_mcq_dirichlet: dir={np.round(res[0].post_probs, 4)}, eppf={np.round(res_eppf[0].post_probs, 4)} (perp={res_eppf[0].post_perp:.4f})")


if __name__ == "__main__":
    test_parsers_and_clustering()
    test_pyp_and_kish_discounting()
    test_advantages_and_grpo_blowup()
    test_bald_and_stopping_guard()
    test_mcq_dirichlet()
    print("\nALL BAYES-TTRL CORE UNIT TESTS PASSED!")
