"""Experiment 1 Collector: Generate G rollouts + exact token entropy, self-certainty,
mean log-prob, and response hidden states from a frozen base model and cache to disk.

Caching raw rollout tensors enables instant offline Bayesian model comparison (M0 -> M4),
signal diagnostics (hidden cosine vs n-gram Jaccard; entropy vs self-certainty vs logprob),
and strictly label-free prequential log-evidence calibration on CPU!
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_benchmark
from src.rollout_engine import VLLMRolloutEngine, collect_and_score_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--datasets", type=str, nargs="+", required=True)
    parser.add_argument("--num_rollouts", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--vllm_gpu_mem_util", type=float, default=0.45)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--score_micro_batch_size", type=int, default=8)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_root", type=str, default="results/exp1_pools")
    args = parser.parse_args()

    os.makedirs(args.output_root, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_slug = args.model_name.replace("/", "__")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    rollout_engine = VLLMRolloutEngine(
        model_name=args.model_name,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.vllm_gpu_mem_util,
        enable_lora=False,
        dtype="bfloat16",
        seed=args.seed,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device)
    base_model.eval()

    try:
        for ds_name in args.datasets:
            t0 = time.time()
            out_dir = os.path.join(args.output_root, f"{model_slug}__{ds_name}__G{args.num_rollouts}")
            os.makedirs(out_dir, exist_ok=True)
            meta_path = os.path.join(out_dir, "rollouts.jsonl")
            npz_path = os.path.join(out_dir, "features.npz")

            if os.path.exists(meta_path) and os.path.exists(npz_path):
                print(f"[SKIP] Already collected {out_dir}", flush=True)
                continue

            items = load_benchmark(ds_name, max_samples=args.max_samples, seed=42)
            print(f"[Exp1 Collect] {args.model_name} on {ds_name} ({len(items)} prompts, G={args.num_rollouts})...", flush=True)

            all_ent = []
            all_sc = []
            all_mlp = []
            all_hid = []
            records = []

            for s0 in range(0, len(items), args.batch_size):
                chunk = items[s0 : s0 + args.batch_size]
                scored = collect_and_score_batch(
                    items=chunk,
                    tokenizer=tokenizer,
                    model_name=args.model_name,
                    rollout_engine=rollout_engine,
                    peft_model=base_model,
                    device=device,
                    num_samples=args.num_rollouts,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    compute_ref_logprobs=False,
                    score_micro_batch_size=args.score_micro_batch_size,
                    seed=args.seed + s0,
                )
                for it, rd in zip(chunk, scored.prompt_data):
                    records.append({
                        "uid": it.uid,
                        "dataset": it.dataset,
                        "task_type": it.task_type,
                        "num_choices": it.num_choices,
                        "gold_answer": it.gold_answer,
                        "level": it.level,
                        "subject": it.subject,
                        "texts": rd.texts,
                        "extracted_answers": rd.extracted_answers,
                    })
                    all_ent.append(rd.mean_entropies)
                    all_sc.append(rd.self_certainties)
                    all_mlp.append(rd.mean_logprobs)
                    all_hid.append(rd.hidden_states.astype(np.float16))

                print(f"  processed {min(s0 + args.batch_size, len(items))}/{len(items)} ({time.time() - t0:.1f}s)", flush=True)

            with open(meta_path, "w") as f:
                for rec in records:
                    f.write(json.dumps(rec) + "\n")

            np.savez_compressed(
                npz_path,
                mean_entropies=np.stack(all_ent, axis=0),
                self_certainties=np.stack(all_sc, axis=0),
                mean_logprobs=np.stack(all_mlp, axis=0),
                hidden_states=np.stack(all_hid, axis=0),
            )
            print(f"[DONE] Saved {out_dir} in {time.time() - t0:.1f}s", flush=True)
    finally:
        rollout_engine.cleanup_tmp()


if __name__ == "__main__":
    main()
