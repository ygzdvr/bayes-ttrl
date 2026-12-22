"""Exercise the real optimizer on tiny randomly initialized weights. No downloads or benchmark data."""

from pathlib import Path
import sys
import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.lora_ensemble import LoRAEnsembleConfig, AnchoredLoRAEnsemble
from src.rollout_engine import ScoredRolloutBatch
from src.bayes_posterior import PromptRolloutData, make_nested_model_config, infer_batch_posteriors
from src.rewards_baselines import compute_batch_advantages


def main():
    torch.manual_seed(1)
    torch.set_num_threads(1)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = Qwen2ForCausalLM(cfg)
    actor = AnchoredLoRAEnsemble(
        model,
        LoRAEnsembleConfig(
            num_particles=4,
            rank=4,
            lora_alpha=8,
            lr=0.015,
            train_micro_batch_size=4,
            use_rolling_ref=True,
            use_grad_checkpointing=False,
        ),
        seed=427,
    )
    obs = [
        PromptRolloutData(
            str(i), "mcq", 4, [""] * 8, list(answers), np.zeros(8), np.zeros(8), np.zeros(8)
        )
        for i, answers in enumerate(["AAAAABBC", "ABBCDCCC"])
    ]
    posts, _ = infer_batch_posteriors(obs, make_nested_model_config("M2"))
    batch = ScoredRolloutBatch(
        obs,
        [[1, 2, 3], [1, 4, 5]],
        [[[i + 3, j + 8, 2] for j in range(8)] for i in range(2)],
        [[None] * 8 for _ in obs],
        [[None] * 8 for _ in obs],
        [np.repeat(np.arange(4), 2)] * 2,
    )
    before = actor.snapshot_to_cpu()
    rng = np.random.default_rng(62)
    for t, rule in enumerate(["posterior", "matched", "unit", "frequency"]):
        adv = compute_batch_advantages("bayes_ttrl", obs, posts, reinforcement=rule)
        stats = actor.rl_update_step(batch, adv.advantages, 0, torch.device("cpu"), rng)
        assert np.isfinite(list(stats.values())).all()
        if t == 0:
            assert abs(stats["kl_loss"]) < 1e-7
        else:
            assert stats["kl_loss"] > 1e-7
        print(rule, stats)
    after = actor.snapshot_to_cpu()
    for adapter in after:
        assert any(not torch.equal(p, before[adapter][n]) for n, p in after[adapter].items())
    actor.restore_from_cpu(before)
    for adapter, weights in actor.snapshot_to_cpu().items():
        assert all(torch.equal(p, before[adapter][n]) for n, p in weights.items())
    print("All four adapters changed and were restored exactly.")


if __name__ == "__main__":
    main()
