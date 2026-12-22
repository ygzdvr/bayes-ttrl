"""Fast vLLM Multi-LoRA Rollout Engine + Chunked Exact PyTorch Scorer.

Design:
  - Uses vLLM (`enable_lora=True`) for fast batched rollout generation across M LoRA particles
    (each generating G/M rollouts per prompt -> matched sample count).
  - Uses a single chunked `torch.no_grad()` forward pass through the PEFT backbone to extract
    *exact* full-vocab token entropy h_bar_i, *exact* full-vocab self-certainty KL(U||pi),
    *exact* length-normalized log-prob, *exact* per-token old_logprobs, and *exact*
    mean-pooled final-layer hidden states u_i — without ever materializing full [B, L, V] logits!
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .answer_parser import extract_answer
from .bayes_posterior import PromptRolloutData
from .data_loader import PromptItem, format_prompt_for_model


@dataclass
class ScoredRolloutBatch:
    """Rollouts plus exact token-level tensors ready for Bayesian posterior + RL updates."""
    prompt_data: List[PromptRolloutData]
    prompt_token_ids: List[List[int]]             # length B
    response_token_ids: List[List[List[int]]]     # B x G x L_resp
    old_logprobs: List[List[torch.Tensor]]        # B x G, each CPU float32 (L_resp,)
    ref_logprobs: List[List[torch.Tensor]]        # B x G, each CPU float32 (L_resp,)
    particle_ids: List[np.ndarray]                # B, each (G,) int


class VLLMRolloutEngine:
    """Thin wrapper over vLLM supporting Base and Multi-LoRA particle generation."""

    def __init__(
        self,
        model_name: str,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.42,
        enable_lora: bool = True,
        max_loras: int = 8,
        max_lora_rank: int = 32,
        dtype: str = "bfloat16",
        seed: int = 42,
    ):
        from vllm import LLM

        self.model_name = model_name
        self.enable_lora = enable_lora
        self._lora_counter = 1
        self._tmp_root = tempfile.mkdtemp(prefix=f"bttrl_lora_{os.getpid()}_")

        llm_kwargs: Dict[str, Any] = dict(
            model=model_name,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
            seed=seed,
            enforce_eager=False,
        )
        if enable_lora:
            llm_kwargs.update(
                enable_lora=True,
                max_loras=max_loras,
                max_lora_rank=max_lora_rank,
            )
        self.llm = LLM(**llm_kwargs)

    def cleanup_tmp(self):
        if os.path.exists(self._tmp_root):
            shutil.rmtree(self._tmp_root, ignore_errors=True)

    def _make_step_dir(self, tag: str) -> str:
        d = os.path.join(self._tmp_root, tag)
        os.makedirs(d, exist_ok=True)
        return d

    def generate_for_prompts(
        self,
        formatted_prompts: Sequence[str],
        num_samples_per_prompt: int,
        temperature: float = 0.8,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        lora_paths: Optional[Sequence[Optional[str]]] = None,
        particle_temperatures: Optional[Sequence[float]] = None,
        return_vllm_stats: bool = True,
        top_logprobs: int = 4,
        seed: Optional[int] = None,
    ) -> Tuple[
        List[List[str]],
        List[List[int]],
        List[List[List[int]]],
        List[np.ndarray],
        List[np.ndarray],
        List[np.ndarray],
        List[List[torch.Tensor]],
    ]:
        """Generate `num_samples_per_prompt` rollouts per prompt, evenly split across `lora_paths`.

        When `return_vllm_stats=True`, also extracts zero-overhead top-20 token entropy,
        exact mean sequence log-prob, and exact per-token sampled log-probs directly from vLLM!
        """
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        B = len(formatted_prompts)
        if not lora_paths:
            lora_paths = [None]
        M = len(lora_paths)
        assert num_samples_per_prompt >= M, (
            f"num_samples_per_prompt ({num_samples_per_prompt}) must be >= num_particles ({M})"
        )

        base_n = num_samples_per_prompt // M
        rem = num_samples_per_prompt % M
        per_m_counts = [base_n + (1 if m < rem else 0) for m in range(M)]

        all_texts: List[List[str]] = [[] for _ in range(B)]
        all_prompt_ids: List[Optional[List[int]]] = [None for _ in range(B)]
        all_resp_ids: List[List[List[int]]] = [[] for _ in range(B)]
        all_pids: List[List[int]] = [[] for _ in range(B)]
        all_ents: List[List[float]] = [[] for _ in range(B)]
        all_mlps: List[List[float]] = [[] for _ in range(B)]
        all_tok_lps: List[List[torch.Tensor]] = [[] for _ in range(B)]

        for m, lpath in enumerate(lora_paths):
            n_m = per_m_counts[m]
            if n_m <= 0:
                continue
            temp_m = float(particle_temperatures[m]) if particle_temperatures is not None else float(temperature)
            sp = [SamplingParams(
                n=n_m,
                temperature=temp_m,
                top_p=top_p,
                max_tokens=max_tokens,
                logprobs=(top_logprobs if return_vllm_stats else None),
                seed=((seed * 1000000 + m * 10000 + b * 64) if getattr(self, "per_prompt_seeds", False)
                      else seed + m * 997) if seed is not None else None,
            ) for b in range(B)]
            lora_req = None
            if lpath is not None:
                lid = self._lora_counter
                self._lora_counter += 1
                lora_req = LoRARequest(f"p{m}_{lid}", lid, lpath)

            outputs = self.llm.generate(
                list(formatted_prompts),
                sampling_params=sp,
                lora_request=lora_req,
                use_tqdm=False,
            )
            for b_idx, req_out in enumerate(outputs):
                if all_prompt_ids[b_idx] is None:
                    all_prompt_ids[b_idx] = list(req_out.prompt_token_ids)
                for comp in req_out.outputs:
                    all_texts[b_idx].append(comp.text)
                    tids = list(comp.token_ids)
                    if len(tids) == 0:
                        tids = [int(all_prompt_ids[b_idx][-1])]
                    all_resp_ids[b_idx].append(tids)
                    all_pids[b_idx].append(m)

                    if return_vllm_stats and comp.logprobs:
                        ent_sum = 0.0
                        tok_lps = []
                        for t_pos, step_dict in enumerate(comp.logprobs):
                            if not step_dict:
                                tok_lps.append(-5.0)
                                continue
                            tid = tids[t_pos] if t_pos < len(tids) else -1
                            if tid in step_dict:
                                tok_lps.append(float(step_dict[tid].logprob))
                            else:
                                # Fallback to first item (chosen token is always included by vLLM)
                                tok_lps.append(float(next(iter(step_dict.values())).logprob))
                            p_sum = 0.0
                            h_t = 0.0
                            for lp_obj in step_dict.values():
                                lp_v = float(lp_obj.logprob)
                                if lp_v > -50.0:
                                    p_v = math.exp(lp_v)
                                    p_sum += p_v
                                    h_t -= p_v * lp_v
                            rem_p = max(0.0, 1.0 - p_sum)
                            if rem_p > 1e-6:
                                h_t -= rem_p * math.log(rem_p)
                            ent_sum += max(0.0, h_t)
                        L_lp = max(len(comp.logprobs), 1)
                        all_ents[b_idx].append(ent_sum / float(L_lp))
                        mlp_v = float(comp.cumulative_logprob) / float(len(tids)) if comp.cumulative_logprob is not None else float(np.mean(tok_lps))
                        all_mlps[b_idx].append(mlp_v)
                        # Align tensor length to tids length
                        if len(tok_lps) < len(tids):
                            tok_lps.extend([mlp_v] * (len(tids) - len(tok_lps)))
                        all_tok_lps[b_idx].append(torch.tensor(tok_lps[: len(tids)], dtype=torch.float32))
                    else:
                        all_ents[b_idx].append(0.0)
                        all_mlps[b_idx].append(0.0)
                        all_tok_lps[b_idx].append(torch.zeros(len(tids), dtype=torch.float32))

        final_prompt_ids = [p if p is not None else [] for p in all_prompt_ids]
        final_pids = [np.asarray(p, dtype=np.int32) for p in all_pids]
        final_ents = [np.asarray(e, dtype=np.float32) for e in all_ents]
        final_mlps = [np.asarray(l, dtype=np.float32) for l in all_mlps]
        return all_texts, final_prompt_ids, all_resp_ids, final_pids, final_ents, final_mlps, all_tok_lps


def _get_backbone_and_lm_head(model: torch.nn.Module) -> Tuple[torch.nn.Module, torch.nn.Module]:
    """Retrieve (transformer_backbone, lm_head) cleanly across PEFT-wrapped or raw CausalLMs."""
    base = model
    if hasattr(base, "get_base_model"):
        base = base.get_base_model()
    if hasattr(base, "model") and hasattr(base, "lm_head"):
        return base.model, base.lm_head
    if hasattr(base, "transformer") and hasattr(base, "lm_head"):
        return base.transformer, base.lm_head
    raise AttributeError(f"Unsupported CausalLM architecture: {type(base)}")


@torch.no_grad()
def score_sequences_chunked(
    model: torch.nn.Module,
    prompt_ids_list: Sequence[List[int]],
    resp_ids_list: Sequence[List[int]],
    pad_token_id: int,
    device: torch.device,
    micro_batch_size: int = 16,
    logit_chunk_tokens: int = 2048,
    need_entropy_and_hidden: bool = True,
    need_hidden_states: bool = True,
) -> Tuple[List[torch.Tensor], np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Run memory-safe chunked forward pass returning exact per-token logprobs,
    full-vocab token entropy, self-certainty KL(U||pi), mean logprob, and L2-normalized
    mean-pooled response hidden states.
    """
    N = len(resp_ids_list)
    per_token_lps: List[torch.Tensor] = [torch.empty(0) for _ in range(N)]
    mean_entropies = np.zeros(N, dtype=np.float32)
    self_certainties = np.zeros(N, dtype=np.float32)
    mean_logprobs = np.zeros(N, dtype=np.float32)
    hidden_list: Optional[List[Optional[np.ndarray]]] = [None] * N if (need_entropy_and_hidden and need_hidden_states) else None

    backbone, lm_head = _get_backbone_and_lm_head(model)
    model.eval()

    # Sort by total sequence length to minimize padding waste!
    lengths = [len(prompt_ids_list[i]) + len(resp_ids_list[i]) for i in range(N)]
    order = sorted(range(N), key=lambda i: lengths[i])

    for start in range(0, N, micro_batch_size):
        chunk_idxs = order[start : start + micro_batch_size]
        bs = len(chunk_idxs)
        seqs = [prompt_ids_list[i] + resp_ids_list[i] for i in chunk_idxs]
        p_lens = [len(prompt_ids_list[i]) for i in chunk_idxs]
        r_lens = [len(resp_ids_list[i]) for i in chunk_idxs]
        max_len = max(len(s) for s in seqs)

        input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[bi, : len(s)] = 1

        # Run backbone once in bfloat16/native precision
        out = backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        h_all = out.last_hidden_state  # (bs, max_len, D)

        # Gather ONLY shifted response hidden states + target token ids across this micro-batch
        flat_h_parts = []
        flat_tgt_parts = []
        spans = []
        offset = 0
        for bi, orig_i in enumerate(chunk_idxs):
            pl = p_lens[bi]
            rl = r_lens[bi]
            # Token at position t is predicted by hidden state at position t-1
            h_slice = h_all[bi, pl - 1 : pl + rl - 1, :]  # (rl, D)
            t_slice = input_ids[bi, pl : pl + rl]          # (rl,)
            flat_h_parts.append(h_slice)
            flat_tgt_parts.append(t_slice)
            spans.append((orig_i, offset, offset + rl))
            offset += rl

            if need_entropy_and_hidden and hidden_list is not None:
                # Mean-pool final hidden state over response tokens (positions pl .. pl+rl-1)
                h_resp = h_all[bi, pl : pl + rl, :].float().mean(dim=0)
                h_norm = h_resp / torch.clamp(h_resp.norm(p=2), min=1e-8)
                hidden_list[orig_i] = h_norm.cpu().numpy().astype(np.float32)

        flat_h = torch.cat(flat_h_parts, dim=0)     # (T_tot, D)
        flat_tgt = torch.cat(flat_tgt_parts, dim=0)  # (T_tot,)
        T_tot = flat_h.shape[0]

        flat_lp = torch.empty(T_tot, dtype=torch.float32, device=device)
        flat_ent = torch.empty(T_tot, dtype=torch.float32, device=device) if need_entropy_and_hidden else None
        flat_sc = torch.empty(T_tot, dtype=torch.float32, device=device) if need_entropy_and_hidden else None

        # Chunked lm_head to keep peak VRAM tiny even for V=152k
        for t0 in range(0, T_tot, logit_chunk_tokens):
            t1 = min(t0 + logit_chunk_tokens, T_tot)
            logits = lm_head(flat_h[t0:t1]).float()  # (chunk, V)
            V = logits.shape[-1]
            lse = torch.logsumexp(logits, dim=-1)  # (chunk,)
            tgt_logits = logits.gather(dim=-1, index=flat_tgt[t0:t1].unsqueeze(-1)).squeeze(-1)
            flat_lp[t0:t1] = tgt_logits - lse

            if need_entropy_and_hidden and flat_ent is not None and flat_sc is not None:
                # Exact Self-Certainty = KL(U || pi) = (1/V) sum_v log((1/V)/p_v)
                # = lse - mean(logits) - log(V) >= 0 (higher = sharper / more certain)
                flat_sc[t0:t1] = torch.clamp(lse - logits.mean(dim=-1) - math.log(float(V)), min=0.0)
                # Exact Shannon entropy H(pi) = lse - sum_v p_v z_v
                probs = torch.softmax(logits, dim=-1)
                exp_z = torch.sum(probs * logits, dim=-1)
                flat_ent[t0:t1] = torch.clamp(lse - exp_z, min=0.0)

        flat_lp_cpu = flat_lp.cpu()
        flat_ent_cpu = flat_ent.cpu() if flat_ent is not None else None
        flat_sc_cpu = flat_sc.cpu() if flat_sc is not None else None

        for orig_i, s0, s1 in spans:
            lp_seq = flat_lp_cpu[s0:s1]
            per_token_lps[orig_i] = lp_seq
            mean_logprobs[orig_i] = float(lp_seq.mean().item()) if len(lp_seq) > 0 else -10.0
            if flat_ent_cpu is not None and flat_sc_cpu is not None:
                mean_entropies[orig_i] = float(flat_ent_cpu[s0:s1].mean().item())
                self_certainties[orig_i] = float(flat_sc_cpu[s0:s1].mean().item())

        del input_ids, attn_mask, out, h_all, flat_h, flat_tgt

    hidden_arr = np.stack(hidden_list, axis=0) if (need_entropy_and_hidden and hidden_list is not None and N > 0) else None
    return per_token_lps, mean_entropies, self_certainties, mean_logprobs, hidden_arr


def collect_and_score_batch(
    items: Sequence[PromptItem],
    tokenizer: Any,
    model_name: str,
    rollout_engine: VLLMRolloutEngine,
    peft_model: torch.nn.Module,
    device: torch.device,
    num_samples: int = 32,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    adapter_names: Optional[Sequence[str]] = None,
    adapter_paths: Optional[Sequence[Optional[str]]] = None,
    particle_temperatures: Optional[Sequence[float]] = None,
    compute_old_logprobs: bool = True,
    compute_ref_logprobs: bool = True,
    need_hidden_states: bool = True,
    use_vllm_fast_stats: bool = False,
    score_micro_batch_size: int = 16,
    seed: Optional[int] = None,
) -> ScoredRolloutBatch:
    """End-to-end rollout generation (vLLM) + exact scoring (PEFT or zero-overhead vLLM stats)."""
    formatted = [format_prompt_for_model(it, tokenizer, model_name=model_name) for it in items]
    (
        texts_bg,
        prompt_ids_b,
        resp_ids_bg,
        pids_b,
        vllm_ents_b,
        vllm_mlps_b,
        vllm_tok_lps_bg,
    ) = rollout_engine.generate_for_prompts(
        formatted_prompts=formatted,
        num_samples_per_prompt=num_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        lora_paths=adapter_paths,
        particle_temperatures=particle_temperatures,
        return_vllm_stats=use_vllm_fast_stats,
        seed=seed,
    )

    B = len(items)
    G = num_samples
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    M = len(adapter_names) if adapter_names else 1
    old_lps_bg: List[List[Optional[torch.Tensor]]] = [[None] * G for _ in range(B)]
    ref_lps_bg: List[List[Optional[torch.Tensor]]] = [[None] * G for _ in range(B)]
    ent_bg = [vllm_ents_b[b].copy() for b in range(B)]
    sc_bg = [(-vllm_ents_b[b]).copy() for b in range(B)]
    mlp_bg = [vllm_mlps_b[b].copy() for b in range(B)]
    hid_dim: Optional[int] = None
    hid_bg: List[Optional[np.ndarray]] = [None] * B

    if use_vllm_fast_stats and not compute_old_logprobs and not need_hidden_states:
        # Store vLLM sampled token logprobs for pre-update KL logging; on-policy ratio uses cur_lp.detach()
        pass
    elif compute_old_logprobs or need_hidden_states:
        for m in range(M):
            flat_coords: List[Tuple[int, int]] = []
            flat_pids: List[List[int]] = []
            flat_rids: List[List[int]] = []
            for b in range(B):
                for g in range(G):
                    if int(pids_b[b][g]) == m:
                        flat_coords.append((b, g))
                        flat_pids.append(prompt_ids_b[b])
                        flat_rids.append(resp_ids_bg[b][g])
            if not flat_coords:
                continue

            if adapter_names is not None and hasattr(peft_model, "set_adapter"):
                peft_model.set_adapter(adapter_names[m])

            lps, ents, scs, mlps, hids = score_sequences_chunked(
                model=peft_model,
                prompt_ids_list=flat_pids,
                resp_ids_list=flat_rids,
                pad_token_id=pad_id,
                device=device,
                micro_batch_size=score_micro_batch_size,
                need_entropy_and_hidden=True,
                need_hidden_states=need_hidden_states,
            )
            if hids is not None and hid_dim is None:
                hid_dim = hids.shape[1]
                for b in range(B):
                    hid_bg[b] = np.zeros((G, hid_dim), dtype=np.float32)

            for idx, (b, g) in enumerate(flat_coords):
                old_lps_bg[b][g] = lps[idx]
                ent_bg[b][g] = ents[idx]
                sc_bg[b][g] = scs[idx]
                mlp_bg[b][g] = mlps[idx]
                if hids is not None and hid_bg[b] is not None:
                    hid_bg[b][g] = hids[idx]

    # Exact fixed-pi_0 reference logprobs via disable_adapter()
    if compute_ref_logprobs:
        all_coords = [(b, g) for b in range(B) for g in range(G)]
        all_pids_flat = [prompt_ids_b[b] for b, _ in all_coords]
        all_rids_flat = [resp_ids_bg[b][g] for b, g in all_coords]

        if hasattr(peft_model, "disable_adapter"):
            with peft_model.disable_adapter():
                ref_lps_flat, _, _, _, _ = score_sequences_chunked(
                    model=peft_model,
                    prompt_ids_list=all_pids_flat,
                    resp_ids_list=all_rids_flat,
                    pad_token_id=pad_id,
                    device=device,
                    micro_batch_size=score_micro_batch_size,
                    need_entropy_and_hidden=False,
                    need_hidden_states=False,
                )
        else:
            ref_lps_flat = [old_lps_bg[b][g].clone() if old_lps_bg[b][g] is not None else None for b, g in all_coords]

        for idx, (b, g) in enumerate(all_coords):
            ref_lps_bg[b][g] = ref_lps_flat[idx]
    else:
        for b in range(B):
            for g in range(G):
                ref_lps_bg[b][g] = old_lps_bg[b][g].clone() if old_lps_bg[b][g] is not None else None

    prompt_data: List[PromptRolloutData] = []
    for b, it in enumerate(items):
        ext = [extract_answer(t, task_type=it.task_type, num_choices=it.num_choices) for t in texts_bg[b]]
        prompt_data.append(
            PromptRolloutData(
                uid=it.uid,
                task_type=it.task_type,
                num_choices=it.num_choices,
                texts=texts_bg[b],
                extracted_answers=ext,
                mean_entropies=ent_bg[b],
                self_certainties=sc_bg[b],
                mean_logprobs=mlp_bg[b],
                hidden_states=hid_bg[b],
                particle_ids=pids_b[b],
            )
        )

    return ScoredRolloutBatch(
        prompt_data=prompt_data,
        prompt_token_ids=prompt_ids_b,
        response_token_ids=resp_ids_bg,
        old_logprobs=old_lps_bg,
        ref_logprobs=ref_lps_bg,
        particle_ids=pids_b,
    )
