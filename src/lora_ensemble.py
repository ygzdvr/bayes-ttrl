"""Anchored Randomized-MAP LoRA Particle Ensemble (float32 master weights).

Implements:
  - M independent LoRA adapters attached to ONE frozen bfloat16 backbone via PEFT multi-adapter API.
  - Strictly float32 LoRA master weights & optimizer states (eliminating Hwang et al. Nov '26 bf16 rounding drift!).
  - Randomized-MAP prior anchoring: small Gaussian anchor DeltaW_0^(m) with rank-scaled precision
    lambda_W = lambda_w_base * sqrt(r / 16) (Kuśmierczyk et al., Oct 2026) and Bayesian bootstrap
    prompt weights w_x^(m) ~ Exp(1).
  - Differentiable clipped PPO/GRPO policy gradient with exact Schulman k3 KL to FIXED pi_0
    (or rolling pi_{t-1} for Ablation A5) and online PC-Dr.DPO update (Wang et al., Nov 2026).
  - CPU snapshots for checkpoint selection.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model

from .rollout_engine import ScoredRolloutBatch, _get_backbone_and_lm_head


LORA_ALL_LINEAR_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass
class LoRAEnsembleConfig:
    num_particles: int = 4
    rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lr: float = 5e-5
    weight_decay: float = 0.0
    beta_kl: float = 0.01
    use_rolling_ref: bool = False        # False = fixed pi_0 anchor; True = rolling pi_{t-1} (Ablation A5 / PC-Dr.DPO)
    lambda_w_base: float = 1e-4          # rank-scaled randomized-MAP prior precision
    anchor_noise_std: float = 1e-3       # randomized-MAP anchor perturbation std on lora_A
    use_bootstrap_weights: bool = True   # w_x^(m) ~ Exp(1) Bayesian bootstrap
    clip_eps: float = 0.2
    max_grad_norm: float = 1.0
    train_micro_batch_size: int = 12
    ppo_epochs: int = 1
    use_grad_checkpointing: bool = True


class AnchoredLoRAEnsemble:
    """Manages M float32 LoRA particle adapters over a single frozen bfloat16 CausalLM."""

    def __init__(
        self,
        base_model: torch.nn.Module,
        cfg: LoRAEnsembleConfig,
        seed: int = 42,
    ):
        self.cfg = cfg
        self.M = cfg.num_particles
        self._lagged = None
        self.adapter_names = [f"p{m}" for m in range(self.M)]
        self.rank_scaled_lambda_w = cfg.lambda_w_base * math.sqrt(float(cfg.rank) / 16.0)

        # Enable gradient checkpointing for memory safety when requested
        if cfg.use_grad_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(base_model, "config"):
            base_model.config.use_cache = False

        # Freeze all base parameters explicitly
        for p in base_model.parameters():
            p.requires_grad = False

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=cfg.rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=LORA_ALL_LINEAR_TARGETS,
            bias="none",
        )

        # Attach particle 0 then add particles 1..M-1 with distinct seeds
        torch.manual_seed(seed)
        self.model = get_peft_model(base_model, lora_cfg, adapter_name="p0")
        for m in range(1, self.M):
            torch.manual_seed(seed + 1009 * m)
            self.model.add_adapter(f"p{m}", lora_cfg)

        # CRITICAL (Hwang et al. Nov '26): Keep ALL LoRA master weights strictly in float32!
        self._cast_lora_to_fp32()

        # Build independent randomized-MAP anchors DeltaW_0^(m) and optimizers
        self.anchors: Dict[str, Dict[str, torch.Tensor]] = {}
        self.optimizers: Dict[str, torch.optim.AdamW] = {}

        rng_gen = torch.Generator(device="cpu")
        rng_gen.manual_seed(seed + 7777)

        for m, aname in enumerate(self.adapter_names):
            params = self._adapter_params(aname)
            anc: Dict[str, torch.Tensor] = {}
            for name, p in params:
                # Anchor near init: lora_A anchored around init + small Gaussian draw, lora_B around 0
                if "lora_A" in name and cfg.anchor_noise_std > 0.0 and self.M > 1:
                    noise = torch.randn(p.shape, generator=rng_gen, dtype=torch.float32) * cfg.anchor_noise_std
                    anc[name] = (p.detach().clone().float() + noise.to(p.device))
                else:
                    anc[name] = p.detach().clone().float()
            self.anchors[aname] = anc
            self.optimizers[aname] = torch.optim.AdamW(
                [p for _, p in params],
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                betas=(0.9, 0.999),
            )

        self.model.set_adapter("p0")
        self.step_count = 0

    def _cast_lora_to_fp32(self):
        for name, p in self.model.named_parameters():
            if "lora_" in name:
                p.data = p.data.float()

    def _adapter_params(self, adapter_name: str) -> List[Tuple[str, torch.nn.Parameter]]:
        tag = f".{adapter_name}."
        return [(n, p) for n, p in self.model.named_parameters() if tag in n and "lora_" in n]

    def set_trainable_adapter(self, adapter_name: str):
        self.model.set_adapter(adapter_name)
        tag = f".{adapter_name}."
        for n, p in self.model.named_parameters():
            p.requires_grad = (tag in n and "lora_" in n)

    def export_adapters_to_dir(self, base_dir: str, tag: str) -> List[str]:
        """Export all M LoRA adapters cleanly to disk for vLLM Multi-LoRA serving."""
        step_dir = os.path.join(base_dir, tag)
        os.makedirs(step_dir, exist_ok=True)
        paths: List[str] = []
        for aname in self.adapter_names:
            out_dir = os.path.join(step_dir, aname)
            self.model.save_pretrained(out_dir, selected_adapters=[aname])
            # PEFT saves selected_adapters into <out_dir>/<aname> if multiple or directly in <out_dir>
            nested = os.path.join(out_dir, aname)
            if os.path.exists(os.path.join(nested, "adapter_config.json")):
                paths.append(nested)
            else:
                paths.append(out_dir)
        return paths

    def snapshot_to_cpu(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """Fast in-RAM snapshot of all M LoRA float32 weights (~40MB/particle)."""
        snap: Dict[str, Dict[str, torch.Tensor]] = {}
        for aname in self.adapter_names:
            snap[aname] = {n: p.detach().cpu().clone() for n, p in self._adapter_params(aname)}
        return snap

    def restore_from_cpu(self, snap: Dict[str, Dict[str, torch.Tensor]]):
        """Instant rollback of all M LoRA weights from in-RAM snapshot."""
        for aname in self.adapter_names:
            params_dict = dict(self._adapter_params(aname))
            for n, tensor_cpu in snap[aname].items():
                params_dict[n].data.copy_(tensor_cpu.to(params_dict[n].device, dtype=torch.float32))

    def save_final_adapters(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        for aname in self.adapter_names:
            self.model.save_pretrained(os.path.join(save_dir, aname), selected_adapters=[aname])

    def _forward_response_logprobs(
        self,
        prompt_ids_batch: Sequence[List[int]],
        resp_ids_batch: Sequence[List[int]],
        pad_token_id: int,
        device: torch.device,
    ) -> List[torch.Tensor]:
        """Differentiable per-token response log-probs using chunked lm_head."""
        backbone, lm_head = _get_backbone_and_lm_head(self.model)
        bs = len(resp_ids_batch)
        seqs = [prompt_ids_batch[i] + resp_ids_batch[i] for i in range(bs)]
        p_lens = [len(prompt_ids_batch[i]) for i in range(bs)]
        r_lens = [len(resp_ids_batch[i]) for i in range(bs)]
        max_len = max(len(s) for s in seqs)

        input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[bi, : len(s)] = 1

        out = backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        h_all = out.last_hidden_state

        # Fuse lm_head across all response tokens in the micro-batch (chunked at 2048 tokens)
        flat_h_parts = []
        flat_t_parts = []
        spans = []
        offset = 0
        for bi in range(bs):
            pl = p_lens[bi]
            rl = r_lens[bi]
            flat_h_parts.append(h_all[bi, pl - 1 : pl + rl - 1, :])
            flat_t_parts.append(input_ids[bi, pl : pl + rl])
            spans.append((offset, offset + rl))
            offset += rl

        flat_h = torch.cat(flat_h_parts, dim=0)
        flat_t = torch.cat(flat_t_parts, dim=0)
        T_tot = flat_h.shape[0]
        if T_tot <= 1024:
            logits = lm_head(flat_h).float()
            lse = torch.logsumexp(logits, dim=-1)
            tgt = logits.gather(dim=-1, index=flat_t.unsqueeze(-1)).squeeze(-1)
            flat_lp = tgt - lse
        else:
            lp_chunks = []
            for t0 in range(0, T_tot, 1024):
                t1 = min(t0 + 1024, T_tot)
                logits = lm_head(flat_h[t0:t1]).float()
                lse = torch.logsumexp(logits, dim=-1)
                tgt = logits.gather(dim=-1, index=flat_t[t0:t1].unsqueeze(-1)).squeeze(-1)
                lp_chunks.append(tgt - lse)
            flat_lp = torch.cat(lp_chunks, dim=0)

        return [flat_lp[s0:s1] for s0, s1 in spans]

    @torch.no_grad()
    def _score_lagged(self, batch, pad_token_id, device):
        current = self.snapshot_to_cpu()
        self.model.eval()
        try:
            if self._lagged is not None:
                self.restore_from_cpu(self._lagged)
            for m, name in enumerate(self.adapter_names):
                self.model.set_adapter(name)
                coords = [(b, g) for b, ids in enumerate(batch.particle_ids)
                          for g, pid in enumerate(ids) if int(pid) == m]
                step = self.cfg.train_micro_batch_size
                for start in range(0, len(coords), step):
                    chunk = coords[start:start+step]
                    lp = self._forward_response_logprobs(
                        [batch.prompt_token_ids[b] for b, _ in chunk],
                        [batch.response_token_ids[b][g] for b, g in chunk], pad_token_id, device)
                    for (b, g), val in zip(chunk, lp):
                        batch.ref_logprobs[b][g] = val.cpu().clone()
        finally:
            self.restore_from_cpu(current)
        self._lagged = current

    def rl_update_step(
        self,
        scored_batch: ScoredRolloutBatch,
        advantages: Sequence[np.ndarray],
        pad_token_id: int,
        device: torch.device,
        rng: np.random.Generator,
    ) -> Dict[str, float]:
        """One policy step with a fixed base or one-step-lagged reference."""
        if self.cfg.use_rolling_ref:
            self._score_lagged(scored_batch, pad_token_id, device)
        self.model.train()
        B = len(scored_batch.prompt_data)
        G = len(scored_batch.response_token_ids[0])
        eps = self.cfg.clip_eps

        total_pg_loss = 0.0
        total_kl_val = 0.0
        total_prior_loss = 0.0
        total_grad_norm = 0.0
        n_updated = 0

        for m, aname in enumerate(self.adapter_names):
            # Bayesian bootstrap prompt weights w_x^(m) ~ Exp(1), normalized to mean 1
            if self.cfg.use_bootstrap_weights and self.M > 1:
                w_prompts = rng.exponential(scale=1.0, size=B)
                w_prompts = w_prompts / max(float(np.mean(w_prompts)), 1e-6)
            else:
                w_prompts = np.ones(B, dtype=np.float64)

            # Collect rollouts belonging to particle m with non-negligible advantage (or any KL term)
            samples = []
            for b in range(B):
                wb = float(w_prompts[b])
                for g in range(G):
                    if int(scored_batch.particle_ids[b][g]) != m:
                        continue
                    adv_val = float(advantages[b][g])
                    # Keep all particle rollouts if beta_kl > 0 (to anchor KL), or skip zero-adv if beta_kl==0
                    if abs(adv_val) < 1e-7 and self.cfg.beta_kl <= 0.0:
                        continue
                    samples.append((b, g, adv_val, wb))

            if not samples:
                continue

            self.set_trainable_adapter(aname)
            opt = self.optimizers[aname]
            params = [p for _, p in self._adapter_params(aname)]

            # Sort by sequence length to minimize padding in micro-batches
            samples.sort(
                key=lambda x: len(scored_batch.prompt_token_ids[x[0]]) + len(scored_batch.response_token_ids[x[0]][x[1]])
            )
            n_s = len(samples)

            for _ in range(self.cfg.ppo_epochs):
                opt.zero_grad(set_to_none=True)
                mb_pg_sum = 0.0
                mb_kl_sum = 0.0

                for s0 in range(0, n_s, self.cfg.train_micro_batch_size):
                    chunk = samples[s0 : s0 + self.cfg.train_micro_batch_size]
                    p_ids = [scored_batch.prompt_token_ids[b] for b, _, _, _ in chunk]
                    r_ids = [scored_batch.response_token_ids[b][g] for b, g, _, _ in chunk]

                    cur_lps = self._forward_response_logprobs(p_ids, r_ids, pad_token_id, device)
                    mb_loss = torch.tensor(0.0, device=device, dtype=torch.float32)

                    for ci, (b, g, adv_val, wb) in enumerate(chunk):
                        cur_lp = cur_lps[ci]
                        if scored_batch.old_logprobs[b][g] is not None:
                            old_lp = scored_batch.old_logprobs[b][g].to(device=device, dtype=torch.float32)
                        else:
                            # On-policy ppo_epochs==1 fast path: ratio == 1.0 identically!
                            old_lp = cur_lp.detach()
                        ref = scored_batch.ref_logprobs[b][g]
                        ref_lp = (ref.to(device=device, dtype=torch.float32)
                                  if ref is not None else cur_lp.detach())

                        log_ratio = torch.clamp(cur_lp - old_lp, -10.0, 10.0)
                        ratio = torch.exp(log_ratio)
                        surr1 = ratio * adv_val
                        surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv_val
                        pg_i = -torch.minimum(surr1, surr2).mean()

                        # Unbiased non-negative Schulman k3 KL estimator: E[exp(r_ref - r_cur) - (r_ref - r_cur) - 1]
                        diff_ref = torch.clamp(ref_lp - cur_lp, -10.0, 10.0)
                        kl_i = (torch.exp(diff_ref) - diff_ref - 1.0).mean()

                        loss_i = wb * (pg_i + self.cfg.beta_kl * kl_i) / float(n_s)
                        mb_loss = mb_loss + loss_i
                        mb_pg_sum += float(pg_i.detach().item()) / float(n_s)
                        mb_kl_sum += float(kl_i.detach().item()) / float(n_s)

                    mb_loss.backward()

                # Rank-scaled Randomized-MAP Gaussian prior penalty on LoRA weights
                prior_val = 0.0
                if self.rank_scaled_lambda_w > 0.0:
                    prior_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
                    anc_map = self.anchors[aname]
                    for pname, p in self._adapter_params(aname):
                        diff = p - anc_map[pname]
                        prior_loss = prior_loss + 0.5 * self.rank_scaled_lambda_w * torch.sum(diff * diff)
                    prior_loss.backward()
                    prior_val = float(prior_loss.detach().item())

                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, self.cfg.max_grad_norm).item())
                opt.step()

                total_pg_loss += mb_pg_sum
                total_kl_val += mb_kl_sum
                total_prior_loss += prior_val
                total_grad_norm += grad_norm
                n_updated += 1

        self.step_count += 1
        denom = max(n_updated, 1)
        return {
            "pg_loss": total_pg_loss / denom,
            "kl_loss": total_kl_val / denom,
            "prior_loss": total_prior_loss / denom,
            "grad_norm": total_grad_norm / denom,
        }

    def pc_drdpo_update_step(
        self,
        scored_batch: ScoredRolloutBatch,
        pairs_per_prompt: Sequence[Tuple[List[Tuple[int, int]], float, Optional[int]]],
        unanimous_cache: List[Tuple[List[int], List[int]]],
        pad_token_id: int,
        device: torch.device,
        dpo_tau: float = 0.1,
        nll_weight: float = 0.25,
    ) -> Dict[str, float]:
        """Historical confidence-scaled pairwise DPO variant on particle 0:
          - Online DPO with confidence scaling beta_x = 2 * kappa(x) and rolling ref pi_{t-1}
          - Unanimous prompt NLL replay cache
        """
        self.model.train()
        aname = self.adapter_names[0]
        self.set_trainable_adapter(aname)
        opt = self.optimizers[aname]
        params = [p for _, p in self._adapter_params(aname)]
        opt.zero_grad(set_to_none=True)

        # Build flat pair list & update unanimous cache
        flat_pairs = []
        for b, (pairs, kappa, unan_idx) in enumerate(pairs_per_prompt):
            if unan_idx is not None:
                unanimous_cache.append((scored_batch.prompt_token_ids[b], scored_batch.response_token_ids[b][unan_idx]))
                if len(unanimous_cache) > 256:
                    unanimous_cache.pop(0)
            beta_x = max(2.0 * kappa, 0.1)
            for w_idx, l_idx in pairs:
                flat_pairs.append((b, w_idx, l_idx, beta_x))

        dpo_loss_sum = 0.0
        nll_loss_sum = 0.0
        n_pairs = len(flat_pairs)

        if n_pairs > 0:
            mb = max(1, self.cfg.train_micro_batch_size // 2)
            for s0 in range(0, n_pairs, mb):
                chunk = flat_pairs[s0 : s0 + mb]
                p_ids = []
                r_ids = []
                for b, w_i, l_i, _ in chunk:
                    p_ids.append(scored_batch.prompt_token_ids[b])
                    r_ids.append(scored_batch.response_token_ids[b][w_i])
                    p_ids.append(scored_batch.prompt_token_ids[b])
                    r_ids.append(scored_batch.response_token_ids[b][l_i])

                cur_lps = self._forward_response_logprobs(p_ids, r_ids, pad_token_id, device)
                loss_chunk = torch.tensor(0.0, device=device, dtype=torch.float32)

                for ci, (b, w_i, l_i, beta_x) in enumerate(chunk):
                    cur_w = cur_lps[2 * ci].mean()
                    cur_l = cur_lps[2 * ci + 1].mean()
                    # Rolling pi_{t-1} reference (matches Wang et al. Sec. 4!)
                    ref_w = scored_batch.old_logprobs[b][w_i].to(device=device, dtype=torch.float32).mean()
                    ref_l = scored_batch.old_logprobs[b][l_i].to(device=device, dtype=torch.float32).mean()

                    margin = dpo_tau * beta_x * ((cur_w - ref_w) - (cur_l - ref_l))
                    # Clamp for numerical stability
                    dpo_i = -F.logsigmoid(torch.clamp(margin, -20.0, 20.0))
                    loss_chunk = loss_chunk + dpo_i / float(n_pairs)
                    dpo_loss_sum += float(dpo_i.detach().item()) / float(n_pairs)

                loss_chunk.backward()

        # Unanimous NLL replay cache (4 replay samples per step)
        if len(unanimous_cache) > 0 and nll_weight > 0.0:
            n_rep = min(4, len(unanimous_cache))
            sel = unanimous_cache[-n_rep:]
            p_ids = [x[0] for x in sel]
            r_ids = [x[1] for x in sel]
            cur_lps = self._forward_response_logprobs(p_ids, r_ids, pad_token_id, device)
            nll_loss = torch.stack([-lp.mean() for lp in cur_lps]).mean() * nll_weight
            nll_loss.backward()
            nll_loss_sum = float(nll_loss.detach().item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, self.cfg.max_grad_norm).item())
        opt.step()
        self.step_count += 1
        return {
            "pg_loss": dpo_loss_sum,
            "kl_loss": nll_loss_sum,
            "prior_loss": 0.0,
            "grad_norm": grad_norm,
        }
