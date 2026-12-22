"""Empirical feature-level diagnostic audit on Experiment 1 pools.
Measures rollout-level AUROC, top-1 correctness AUROC, unseen-answer AUROC, and
Stratum-B (gold minority vs wrong majority) win rates for every candidate intrinsic feature.
"""

import glob
import json
import os
import sys
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.answer_parser import INVALID_ANSWER, cluster_answers, grade_answer
from src.bayes_posterior import PromptRolloutData, compute_kish_effective_counts


def auc(y, s):
    if len(set(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def main():
    pools = sorted(
        d for d in glob.glob("results/exp1_pools/*")
        if os.path.exists(os.path.join(d, "features.npz"))
    )
    print(f"Found {len(pools)} completed pools.")

    for pdir in pools:
        recs = [json.loads(l) for l in open(os.path.join(pdir, "rollouts.jsonl"))]
        f = np.load(os.path.join(pdir, "features.npz"))
        ents = f["mean_entropies"]
        scs = f["self_certainties"]
        mlps = f["mean_logprobs"]
        hids = f["hidden_states"].astype(np.float32)

        y_r, f_ent, f_sc, f_mlp, f_len = [], [], [], [], []
        # Within-prompt rollout correctness (z-scored within prompt!)
        z_ent, z_sc, z_mlp, z_len = [], [], [], []

        b_diffs = {"neg_ent": [], "sc": [], "mlp": [], "neg_len": [], "hid_sim": [], "ng_sim": []}
        p_y, p_kappa, p_k, p_ent_top, p_sc_top, p_mlp_top, p_len_top = [], [], [], [], [], [], []
        p_hidsim_top, p_ngsim_top, p_valid_frac = [], [], []
        u_y, u_kappa, u_k, u_ent_mean, u_sc_mean, u_mlp_mean, u_len_mean = [], [], [], [], [], [], []

        for i, rec in enumerate(recs):
            gold, tt = rec["gold_answer"], rec["task_type"]
            ext = rec["extracted_answers"]
            canon, r2c, mems = cluster_answers(ext, tt)
            lens = np.array([max(len(t), 1) for t in rec["texts"]], dtype=np.float64)
            log_lens = np.log(lens)

            vmask = np.array([a != INVALID_ANSWER for a in ext], dtype=bool)
            gv = int(np.sum(vmask))
            if gv >= 2:
                e_v, sc_v, m_v, l_v = -ents[i, vmask], scs[i, vmask], mlps[i, vmask], -log_lens[vmask]
                ze = (e_v - e_v.mean()) / (e_v.std() + 1e-6)
                zsc = (sc_v - sc_v.mean()) / (sc_v.std() + 1e-6)
                zm = (m_v - m_v.mean()) / (m_v.std() + 1e-6)
                zl = (l_v - l_v.mean()) / (l_v.std() + 1e-6)
                vi = 0
                for g, a in enumerate(ext):
                    if a == INVALID_ANSWER:
                        continue
                    ok = 1 if grade_answer(a, gold, tt) else 0
                    y_r.append(ok)
                    f_ent.append(-ents[i, g])
                    f_sc.append(scs[i, g])
                    f_mlp.append(mlps[i, g])
                    f_len.append(-log_lens[g])
                    z_ent.append(ze[vi])
                    z_sc.append(zsc[vi])
                    z_mlp.append(zm[vi])
                    z_len.append(zl[vi])
                    vi += 1

            is_unseen = 1 if not any(grade_answer(a, gold, tt) for a in canon) else 0
            u_y.append(is_unseen)
            u_kappa.append(-(len(mems[0]) / max(gv, 1)) if mems else 0.0)
            u_k.append(len(canon) / max(gv, 1))
            u_ent_mean.append(float(np.mean(ents[i])))
            u_sc_mean.append(-float(np.mean(scs[i])))
            u_mlp_mean.append(-float(np.mean(mlps[i])))
            u_len_mean.append(float(np.mean(log_lens)))

            if not canon:
                continue
            rd = PromptRolloutData(rec["uid"], tt, rec["num_choices"], rec["texts"], ext, ents[i], scs[i], mlps[i], hids[i])
            _, h_corrs, _ = compute_kish_effective_counts(rd, mems, r2c, "hidden_cosine", 1.0)
            _, n_corrs, _ = compute_kish_effective_counts(rd, mems, r2c, "ngram_jaccard", 1.0)
            top_ok = int(grade_answer(canon[0], gold, tt))
            p_y.append(top_ok)
            p_kappa.append(len(mems[0]) / max(gv, 1))
            p_k.append(-len(canon))
            p_valid_frac.append(gv / max(len(ext), 1))
            p_ent_top.append(-float(np.mean(ents[i, mems[0]])))
            p_sc_top.append(float(np.mean(scs[i, mems[0]])))
            p_mlp_top.append(float(np.mean(mlps[i, mems[0]])))
            p_len_top.append(-float(np.mean(log_lens[mems[0]])))
            p_hidsim_top.append(float(h_corrs[0]))
            p_ngsim_top.append(float(n_corrs[0]))

            if not top_ok:
                g_cid = next((c for c, a in enumerate(canon) if grade_answer(a, gold, tt)), -1)
                if g_cid > 0:
                    m_g, m_w = mems[g_cid], mems[0]
                    b_diffs["neg_ent"].append(float(-np.mean(ents[i, m_g]) - (-np.mean(ents[i, m_w]))))
                    b_diffs["sc"].append(float(np.mean(scs[i, m_g]) - np.mean(scs[i, m_w])))
                    b_diffs["mlp"].append(float(np.mean(mlps[i, m_g]) - np.mean(mlps[i, m_w])))
                    b_diffs["neg_len"].append(float(-np.mean(log_lens[m_g]) - (-np.mean(log_lens[m_w]))))
                    b_diffs["hid_sim"].append(float(h_corrs[g_cid] - h_corrs[0]))
                    b_diffs["ng_sim"].append(float(n_corrs[g_cid] - n_corrs[0]))

        nb = len(b_diffs["neg_ent"])
        print(f"\n=== {os.path.basename(pdir)} (N={len(recs)}, MajAcc={np.mean(p_y)*100:.1f}%, Unseen={np.mean(u_y)*100:.1f}%, StratumB={nb}) ===")
        print(f"  Rollout AUROC (raw)   : -ent={auc(y_r,f_ent):.3f} | sc={auc(y_r,f_sc):.3f} | mlp={auc(y_r,f_mlp):.3f} | -loglen={auc(y_r,f_len):.3f}")
        print(f"  Rollout AUROC (within): -ent={auc(y_r,z_ent):.3f} | sc={auc(y_r,z_sc):.3f} | mlp={auc(y_r,z_mlp):.3f} | -loglen={auc(y_r,z_len):.3f}")
        print(f"  Top-1 Correct AUROC   : kappa={auc(p_y,p_kappa):.3f} | -K={auc(p_y,p_k):.3f} | vfrac={auc(p_y,p_valid_frac):.3f} | -ent={auc(p_y,p_ent_top):.3f} | sc={auc(p_y,p_sc_top):.3f} | mlp={auc(p_y,p_mlp_top):.3f} | -len={auc(p_y,p_len_top):.3f} | h_sim={auc(p_y,p_hidsim_top):.3f} | n_sim={auc(p_y,p_ngsim_top):.3f}")
        print(f"  Unseen-Truth AUROC    : -kappa={auc(u_y,u_kappa):.3f} | K/Gv={auc(u_y,u_k):.3f} | +ent={auc(u_y,u_ent_mean):.3f} | -sc={auc(u_y,u_sc_mean):.3f} | -mlp={auc(u_y,u_mlp_mean):.3f} | +len={auc(u_y,u_len_mean):.3f}")
        if nb > 0:
            sb = {k: f"{np.mean([v > 0 for v in vals]):.2f} ({np.mean(vals):+.3f})" for k, vals in b_diffs.items()}
            print(f"  Stratum-B (gold > wrong_maj): {sb}")


if __name__ == "__main__":
    main()
