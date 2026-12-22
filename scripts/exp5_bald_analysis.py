"""Experiment 5 Analyzer: Uncertainty Calibration, Failure Detection, and OOD Shift Detection.

Compares 4 uncertainty signals across ID (MATH-500) and zero-shot OOD (AMC23, Minerva, AIME24, GPQA-D):
  1. Mean CoT token entropy (h_bar)
  2. Raw majority-vote uncertainty (1 - kappa)
  3. Total predictive answer entropy H(p_bar)
  4. Bayes-TTRL posterior uncertainty: (1 - q_T(a_hat)) and unseen mass q_T(perp)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from typing import Dict, List

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import compute_aurc, compute_ece


def _load_jsonl(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f]


def _entropy_from_counts(counts: List[float]) -> float:
    arr = np.asarray(counts, dtype=np.float64)
    tot = float(arr.sum())
    if tot <= 0:
        return 0.0
    p = arr / tot
    return float(-np.sum(p[p > 0] * np.log(p[p > 0])))


def analyze_eval_file(path: str, is_bayes: bool) -> Dict[str, float]:
    rows = _load_jsonl(path)
    y_err = np.array([1 - int(r["bayes_correct"] if is_bayes else r["maj_correct"]) for r in rows], dtype=np.int32)
    y_acc = 1.0 - y_err

    u_ent = np.array([float(r["mean_entropy"]) for r in rows])
    u_kappa = np.array([1.0 - float(r["raw_kappa"]) for r in rows])
    u_hp = np.array([_entropy_from_counts(r["raw_counts"]) for r in rows])
    u_bayes = np.array([1.0 - float(r["top_prob"]) for r in rows])
    u_perp = np.array([float(r["post_perp"]) for r in rows])
    u_bald = np.array([float(r.get("bald_mi", 0.0)) for r in rows])

    def auc(scores):
        return float(roc_auc_score(y_err, scores)) if len(set(y_err)) == 2 else float("nan")

    conf = (1.0 - u_bayes) if is_bayes else (1.0 - u_kappa)
    aurc, rdict = compute_aurc(conf, y_acc)

    return {
        "n": float(len(rows)),
        "acc": float(np.mean(y_acc)),
        "pass@1": float(np.mean([r["n_correct"] / max(r["G"], 1) for r in rows])),
        "pass@G": float(np.mean([1.0 if r["n_correct"] > 0 else 0.0 for r in rows])),
        "ece_15": compute_ece(conf, y_acc, n_bins=15),
        "aurc": aurc,
        "risk@60": rdict["risk@60"],
        "risk@80": rdict["risk@80"],
        "fail_auroc_token_ent": auc(u_ent),
        "fail_auroc_1_minus_kappa": auc(u_kappa),
        "fail_auroc_ans_entropy": auc(u_hp),
        "fail_auroc_bayes_1_minus_q": auc(u_bayes),
        "fail_auroc_perp": auc(u_perp),
        "fail_auroc_bald_mi": auc(u_bald),
        "mean_perp": float(np.mean(u_perp)),
        "mean_bald_mi": float(np.mean(u_bald)),
    }


def compute_ood_detection_auroc(id_path: str, ood_path: str) -> Dict[str, float]:
    id_rows = _load_jsonl(id_path)
    ood_rows = _load_jsonl(ood_path)
    y = np.array([0] * len(id_rows) + [1] * len(ood_rows), dtype=np.int32)
    rows = id_rows + ood_rows

    def auc(scores):
        return float(roc_auc_score(y, scores))

    return {
        "ood_auroc_token_ent": auc([float(r["mean_entropy"]) for r in rows]),
        "ood_auroc_1_minus_kappa": auc([1.0 - float(r["raw_kappa"]) for r in rows]),
        "ood_auroc_ans_entropy": auc([_entropy_from_counts(r["raw_counts"]) for r in rows]),
        "ood_auroc_bayes_1_minus_q": auc([1.0 - float(r["top_prob"]) for r in rows]),
        "ood_auroc_perp": auc([float(r["post_perp"]) for r in rows]),
        "ood_auroc_bald_mi": auc([float(r.get("bald_mi", 0.0)) for r in rows]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--math500_root", type=str, default="results/exp2/q15b/math500")
    parser.add_argument("--output_json", type=str, default="results/exp5_calibration_ood.json")
    args = parser.parse_args()

    out = {}
    for meth_dir in sorted(glob.glob(os.path.join(args.math500_root, "*"))):
        meth = os.path.basename(meth_dir)
        s42 = os.path.join(meth_dir, "s42")
        if not os.path.isdir(s42):
            continue
        is_b = (meth == "bayes_ttrl")
        # Find final ID eval jsonl
        id_files = sorted(glob.glob(os.path.join(s42, "eval_epoch*.jsonl")))
        id_file = [p for p in id_files if not p.endswith("eval_epoch0.jsonl")]
        if not id_file:
            continue
        id_path = id_file[-1]
        out[meth] = {"ID_math500": analyze_eval_file(id_path, is_b), "OOD": {}}
        for ood_f in sorted(glob.glob(os.path.join(s42, "eval_ood_*.jsonl"))):
            ds = os.path.basename(ood_f).replace("eval_ood_", "").replace(".jsonl", "")
            m_ood = analyze_eval_file(ood_f, is_b)
            m_ood.update(compute_ood_detection_auroc(id_path, ood_f))
            out[meth]["OOD"][ds] = m_ood

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
